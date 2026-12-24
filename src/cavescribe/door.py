"""The recording door, measured: each synthetic recording's screens (cut by the cutter) read by the
model, joined into one conversation, and compared with the conversation the recording shows.

    bash scripts/door.sh                                          # no card: recordings, screens, truths
    bash scripts/lab.sh python -m cavescribe.door runs/published  # the card: read, join, measure

Writes results/door-<run>.json: per recording, the screens, the seconds, the scores of the joined
conversation (the same scoring as a single screen), and the joined conversation itself.
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image

from factory.chat import CHAT_PROMPT

from .answers import parse
from .join import join
from .run_model import inputs, load
from .score import score_chat, total
from .settings import RESULTS, SETTINGS, STORE

DOOR = Path("/data/runs/door")
DEVICE = os.environ.get("CAVESCRIBE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def read(model, proc, image: Image.Image) -> str:
    row = {"prompt": CHAT_PROMPT, "answer": ""}
    x, _ = inputs(proc, row, image, False, DEVICE)
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=SETTINGS["evaluate"]["new_tokens"]["chat"], do_sample=False)
    return proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def main() -> None:
    run = sys.argv[1]
    model, proc = load(SETTINGS["train"]["base"], STORE / run / "adapter", DEVICE,
                       torch.bfloat16 if DEVICE == "cuda" else torch.float32)
    report, rows = {"run": run, "recordings": {}}, []
    for folder in sorted(p for p in DOOR.iterdir() if (p / "conversation.json").exists() and (p / "cut" / "manifest.json").exists()):
        truth = json.loads((folder / "conversation.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "cut" / "manifest.json").read_text(encoding="utf-8"))
        screens, seconds = [], []
        for page in manifest["pages"]:
            start = time.time()
            screens.append(parse(read(model, proc, Image.open(folder / "cut" / page["file"]).convert("RGB"))))
            seconds.append(time.time() - start)
        joined = [i for i in join(screens) if i.get("type") != "chat"]
        s = score_chat("\n".join(json.dumps(i, ensure_ascii=False) for i in joined), truth)
        s.pop("title_right", None)
        report["recordings"][folder.name] = {"screens": len(screens), "seconds": round(sum(seconds), 1), **s,
                                             "gaps": sum(i.get("type") == "gap" for i in joined), "joined": joined,
                                             "screens_read": screens}
        rows.append(s)
        print(folder.name, {k: s[k] for k in ("messages", "predicted_messages", "text_exact", "side_right")},
              f"{len(screens)} screens, {sum(seconds):.0f} s", flush=True)
    report["total"] = total(rows, "chat")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"door-{Path(run).name}{'' if DEVICE == 'cuda' else '-' + DEVICE}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("total", report["total"]["%"])


if __name__ == "__main__":
    main()
