"""A first look on the graphics card, before any training: each base model's memory and speed on a
phone screen at three sizes, how well it reads the synthetic chat screens, and whether a training
step fits in the card.

    bash scripts/lab.sh python -m cavescribe.firstlook runs/first-look Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B
    bash scripts/lab.sh --cpu python -m cavescribe.firstlook --rescore runs/first-look

The screens and their truth come from `python -m synth.screens` (the recording container). The 4B
model is loaded in 4 bits. Results: results/first-look.json, written after each model.
"""

import gc
import json
import re
import statistics
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from .answers import parse  # noqa: F401  (kept here for the older imports)
from .settings import BASES, RESULTS, ROOT, SETTINGS

PROMPT = (
    "Read this chat screenshot. Messages on the right are mine, on the left theirs. List every "
    "message that is wholly visible, top to bottom, one JSON object per line: "
    '{"side": "me" or "them", "text": the exact text, "time": the time shown}. '
    "Skip pictures and day separators. Write nothing else."
)
GB = 2**30


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def score(predicted: list[dict], items: list[dict]) -> dict:
    """Each true message is looked for once among the predicted ones, by its exact text."""
    truth = [i for i in items if i["kind"] == "message"]
    pool = [(norm(p.get("text", "")), str(p.get("side", "")).lower(), str(p.get("time", ""))) for p in predicted]
    used, text_ok, side_ok, time_ok = set(), 0, 0, 0
    for t in truth:
        for k, (text, side, clock) in enumerate(pool):
            if k not in used and text == norm(t["text"]):
                used.add(k)
                text_ok += 1
                side_ok += side == t["side"]
                time_ok += clock == t["time"]
                break
    return {"messages": len(truth), "text_exact": text_ok, "side_right": side_ok, "time_right": time_ok, "predicted": len(pool)}


def answer_of(items: list[dict]) -> str:
    """The answer a trained model should give for a screen: its messages as JSON lines."""
    return "\n".join(json.dumps({"side": i["side"], "text": i["text"], "time": i["time"]}, ensure_ascii=False)
                     for i in items if i["kind"] == "message")


def inputs(proc, image: Image.Image, answer: str | None = None):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    text = prompt if answer is None else prompt + answer + "<|im_end|>\n"
    return proc(text=[text], images=[image], return_tensors="pt").to("cuda")


def load(name: str, four_bit: bool):
    options = {"revision": BASES[name], "dtype": torch.bfloat16, "device_map": "cuda"}
    if four_bit:
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(name, **options)
    model.eval()
    return model, AutoProcessor.from_pretrained(name, revision=BASES[name])


def measure(name: str, folder: Path, rows: list[dict]) -> dict:
    four_bit = name.endswith("4B")
    torch.cuda.empty_cache()
    start = time.time()
    model, proc = load(name, four_bit)
    report = {"four_bit": four_bit, "load_seconds": round(time.time() - start, 1),
              "weights_gb": round(torch.cuda.memory_allocated() / GB, 2)}
    first = Image.open(folder / "screens" / rows[0]["screen"]).convert("RGB")

    # Speed and memory: the same screen at three sizes, 128 new tokens each.
    for w, h in SETTINGS["probe"]["screens"]:
        x = inputs(proc, first.resize((w, h)))
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            model.generate(**x, max_new_tokens=128, min_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()
        report[f"screen_{w}x{h}"] = {"prompt_tokens": int(x["input_ids"].shape[1]),
                                     "seconds_for_128_tokens": round(time.time() - start, 2),
                                     "peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2)}
        print(name, w, h, report[f"screen_{w}x{h}"], flush=True)

    # Reading: the twelve screens at their own size (720 x 1600).
    detail, seconds = [], []
    for row in rows:
        x = inputs(proc, Image.open(folder / "screens" / row["screen"]).convert("RGB"))
        start = time.time()
        with torch.no_grad():
            out = model.generate(**x, max_new_tokens=900, do_sample=False)
        seconds.append(time.time() - start)
        answer = proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        s = score(parse(answer), row["items"])
        detail.append({"screen": row["screen"], **s, "answer": answer[:2000]})
        print(name, row["screen"], {k: s[k] for k in ("messages", "text_exact", "side_right", "time_right", "predicted")}, flush=True)
    total = {k: sum(d[k] for d in detail) for k in ("messages", "text_exact", "side_right", "time_right", "predicted")}
    report["reading"] = {**total, "seconds_per_screen": round(statistics.mean(seconds), 1)}
    report["reading_detail"] = detail

    # Training: does one step fit (LoRA on the language part, the picture part frozen)?
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                            target_modules="all-linear", exclude_modules=r".*visual.*"))
    lora.train()
    answer = answer_of(rows[0]["items"])
    for w, h in ((540, 1200), (720, 1600)):
        try:
            prompt_len = int(inputs(proc, first.resize((w, h)))["input_ids"].shape[1])
            x = inputs(proc, first.resize((w, h)), answer)
            labels = x["input_ids"].clone()
            labels[:, :prompt_len] = -100
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            loss = lora(**x, labels=labels).loss
            loss.backward()
            torch.cuda.synchronize()
            report[f"train_step_{w}x{h}"] = {"fits": True, "tokens": int(x["input_ids"].shape[1]),
                                             "seconds": round(time.time() - start, 2),
                                             "peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
                                             "loss": round(float(loss), 3)}
        except torch.cuda.OutOfMemoryError:
            report[f"train_step_{w}x{h}"] = {"fits": False}
        lora.zero_grad(set_to_none=True)
        print(name, "train", w, h, report[f"train_step_{w}x{h}"], flush=True)
    del lora, model
    gc.collect()
    torch.cuda.empty_cache()
    return report


def rescore(folder: Path) -> None:
    """Scores the answers kept in results/first-look.json again (their first 2,000 characters), after
    a change to parse or score: no graphics card needed."""
    path = RESULTS / "first-look.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    rows = {json.loads(line)["screen"]: json.loads(line) for line in open(folder / "truth.jsonl", encoding="utf-8")}
    keys = ("messages", "text_exact", "side_right", "time_right", "predicted")
    for name, report in results.items():
        if name.startswith("_") or "reading_detail" not in report:
            continue
        for d in report["reading_detail"]:
            d.update(score(parse(d["answer"]), rows[d["screen"]]["items"]))
        report["reading"].update({k: sum(d[k] for d in report["reading_detail"]) for k in keys})
        report["reading"]["scored_again"] = "from the kept answers (their first 2,000 characters)"
        print(name, {k: report["reading"][k] for k in keys})
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    if sys.argv[1] == "--rescore":
        rescore(ROOT / sys.argv[2])
        return
    folder = ROOT / sys.argv[1]
    names = sys.argv[2:] or list(BASES)
    rows = [json.loads(line) for line in open(folder / "truth.jsonl", encoding="utf-8")]
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "first-look.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results["_card"] = {"name": torch.cuda.get_device_name(0), "total_gb": round(torch.cuda.get_device_properties(0).total_memory / GB, 2)}
    for name in names:
        try:
            results[name] = measure(name, folder, rows)
        except Exception as problem:  # one model's failure is a result too
            results[name] = {"failed": f"{type(problem).__name__}: {str(problem)[:500]}"}
            print(name, "FAILED", results[name]["failed"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    main()
