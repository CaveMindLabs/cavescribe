"""Trains the reader: LoRA on the language part of a small Qwen3.5, the picture part frozen, the loss
on the answer's tokens only. Every choice in settings.toml, [train].

    bash scripts/lab.sh python -m cavescribe.train --name first                      # the graphics card
    bash scripts/lab.sh python -m cavescribe.train --name first --resume             # goes on where it stopped
    bash scripts/lab.sh --cpu python -m cavescribe.train --name smoke --device cpu --examples 2 --max-pixels 60000

The run lives in /store/runs/<name>: the adapter (saved every few hundred examples, so a run that
stopped goes on with --resume), log.jsonl, state.json.
"""

import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import get_cosine_schedule_with_warmup

from .run_model import image_of, inputs, load, rows
from .settings import RUNS, SETTINGS

GB = 2**30


def examples(cfg: dict, seed: int) -> list[dict]:
    chosen = rows("chats", "train", cfg["chats"]) + rows("letters", "train", cfg["letters"])
    order = []
    for epoch in range(cfg["epochs"]):
        batch = chosen[:]
        random.Random(seed + epoch).shuffle(batch)
        order += batch
    return order


def loss_of(lora, x, labels) -> torch.Tensor:
    """The language model's last layer applied only where an answer token is predicted: the full
    vocabulary over every image token would cost more memory than the card has to spare."""
    outer = lora.get_base_model()
    hidden = outer.model(**x).last_hidden_state
    targets = labels[:, 1:]
    where = targets != -100
    logits = outer.lm_head(hidden[:, :-1][where]).float()
    return torch.nn.functional.cross_entropy(logits, targets[where])


def main() -> None:
    cfg = dict(SETTINGS["train"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--examples", type=int, help="stop after this many (a smoke test)")
    ap.add_argument("--max-pixels", type=int, default=cfg["max_pixels"])
    ap.add_argument("--change", action="append", default=[], help="a setting of [train] for this run, NAME=VALUE")
    a = ap.parse_args()
    for change in a.change:
        name, value = change.split("=", 1)
        cfg[name] = type(cfg[name])(value) if name in cfg else value
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])

    model, proc = load(cfg["base"], None, a.device, torch.bfloat16 if a.device == "cuda" else torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                                            target_modules="all-linear", exclude_modules=r".*visual.*"))
    lora.print_trainable_parameters()
    order = examples(cfg, cfg["seed"])
    if a.examples:
        order = order[: a.examples]
    done = 0
    if a.resume and (run / "state.json").exists():
        done = json.loads((run / "state.json").read_text())["examples_done"]
        set_peft_model_state_dict(lora, load_file(run / "adapter" / "adapter_model.safetensors"))
        print(f"resumed after {done} examples", flush=True)
    steps = len(order) // cfg["accumulate"]
    optimizer = torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0)
    schedule = get_cosine_schedule_with_warmup(optimizer, int(steps * cfg["warmup"]), max(1, steps))
    for _ in range(done // cfg["accumulate"]):
        schedule.step()
    lora.train()
    log = open(run / "log.jsonl", "a", encoding="utf-8")
    window, start = [], time.time()
    for k in range(done, len(order)):
        row = order[k]
        x, labels = inputs(proc, row, image_of(row, a.max_pixels), True, a.device)
        loss = loss_of(lora, x, labels)
        (loss / cfg["accumulate"]).backward()
        window.append(loss.item())
        if (k + 1) % cfg["accumulate"] == 0 or k + 1 == len(order):
            torch.nn.utils.clip_grad_norm_([p for p in lora.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
        if (k + 1) % cfg["log_every"] == 0 or k + 1 == len(order):
            entry = {"examples": k + 1, "of": len(order), "loss": round(sum(window) / len(window), 4),
                     "lr": schedule.get_last_lr()[0], "seconds_each": round((time.time() - start) / len(window), 2),
                     "peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2) if a.device == "cuda" else None}
            print(entry, flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            window, start = [], time.time()
        if (k + 1) % cfg["save_every"] == 0 or k + 1 == len(order):
            lora.save_pretrained(run / "adapter")
            (run / "state.json").write_text(json.dumps({"examples_done": k + 1, "of": len(order), "settings": cfg,
                                                        "max_pixels": a.max_pixels}, indent=1))
    print("done:", run / "adapter", flush=True)


if __name__ == "__main__":
    main()
