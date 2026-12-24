"""Measures a model on the test part (or the dev part): chats and letters, every answer scored.

    bash scripts/lab.sh python -m cavescribe.evaluate base                 # the base model, as it is
    bash scripts/lab.sh python -m cavescribe.evaluate ours runs/<run>      # the base with a trained adapter
    ... --split dev --count 50 --max-pixels 648000 --device cpu            # any of these

Writes results/<label>.json: the totals, and each answer (cut at 3,000 characters).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from factory.chat import CHAT_PROMPT_FULL

from .firstlook import PROMPT as FIRST_LOOK_PROMPT

from .run_model import answer, load, rows
from .score import score_chat, score_letter, total
from .settings import RESULTS, SETTINGS, STORE


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["base", "ours"])
    ap.add_argument("run", nargs="?", help="the run folder under /store, for ours")
    ap.add_argument("--base", default=SETTINGS["train"]["base"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--count", type=int, default=SETTINGS["evaluate"]["count"])
    ap.add_argument("--max-pixels", type=int, default=SETTINGS["train"]["max_pixels"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--label")
    ap.add_argument("--prompt", choices=["short", "full", "messages"], default="short",
                    help="full: the chat prompt names the keys and gives an example; messages: the first look's "
                         "prompt, messages alone (the base model's fair baseline for the messages)")
    a = ap.parse_args()
    adapter = STORE / a.run / "adapter" if a.which == "ours" else None
    model, proc = load(a.base, adapter, a.device)
    label = a.label or (f"{a.which}-{a.base.split('/')[-1]}-{a.split}" + (f"-{Path(a.run).name}" if a.run else "")
                        + (f"-{a.prompt}-prompt" if a.prompt != "short" else ""))
    report = {"prompt": a.prompt, "model": a.base, "adapter": str(adapter) if adapter else None, "split": a.split, "max_pixels": a.max_pixels,
              "device": torch.cuda.get_device_name(0) if a.device == "cuda" else a.device}
    for kind in ("chats", "letters"):
        scored, seconds = [], []
        for row in rows(kind, a.split, a.count):
            if a.prompt != "short" and kind == "chats":
                row = {**row, "prompt": CHAT_PROMPT_FULL if a.prompt == "full" else FIRST_LOOK_PROMPT}
            start = time.time()
            text = answer(model, proc, row, a.max_pixels, a.device)
            seconds.append(time.time() - start)
            s = score_chat(text, row["truth"]) if kind == "chats" else score_letter(text, row["truth"])
            scored.append({"id": row["id"], "language": row["language"], "style": row["style"], **s, "answer": text[:3000]})
            if len(scored) % 25 == 0:
                print(kind, len(scored), total(scored, kind[:-1])["%"], flush=True)
        by_language = {lang: total([r for r in scored if r["language"] == lang], kind[:-1])["%"]
                       for lang in sorted({r["language"] for r in scored})}
        report[kind] = {"total": total(scored, kind[:-1]), "by_language": by_language,
                        "seconds_each": round(statistics.mean(seconds), 2), "detail": scored}
        print(kind, report[kind]["total"]["%"], by_language, flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", RESULTS / f"{label}.json")


if __name__ == "__main__":
    main()
