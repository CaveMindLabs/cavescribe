"""Phone screens cut from synthetic chat pages, each with its truth: the items wholly on it.

    python -m synth.screens -o /repo/runs/first-look --count 12 --width 720 --height 1600

Writes screens/NNN.png and truth.jsonl (one line per screen: its seed, theme, top, and the
day separators, messages and pictures wholly visible, top to bottom). The first seed of the chat
factory: every right answer is known because the page was drawn from it.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from PIL import Image

from .page import _chat_items, render_chat

CJK = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")


def truth(items: list[dict], top: int, height: int) -> list[dict]:
    seen = []
    for it in items:
        if it["y"] < top or it["y"] + it["h"] > top + height:
            continue
        if it["kind"] == "day":
            seen.append({"kind": "day", "text": it["text"]})
        elif it["kind"] == "image":
            seen.append({"kind": "picture", "side": "me" if it["side"] == "out" else "them", "time": it["stamp"]})
        else:
            joiner = "" if CJK.search("".join(it["lines"])) else " "
            seen.append({"kind": "message", "side": "me" if it["side"] == "out" else "them",
                         "text": joiner.join(it["lines"]), "time": it["stamp"]})
    return seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=1600)
    ap.add_argument("--first-seed", type=int, default=1000)
    a = ap.parse_args()
    (a.out / "screens").mkdir(parents=True, exist_ok=True)
    with open(a.out / "truth.jsonl", "w", encoding="utf-8") as out:
        for k in range(a.count):
            seed, theme = a.first_seed + k, ("light", "dark")[k % 2]
            page = render_chat(a.width, a.height * 2, seed, theme)
            items, _ = _chat_items(random.Random(seed), a.width, a.height * 2)
            top = random.Random(seed + 7).randrange(0, page.shape[0] - a.height)
            Image.fromarray(page[top:top + a.height]).save(a.out / "screens" / f"{k:03d}.png")
            row = {"screen": f"{k:03d}.png", "seed": seed, "theme": theme, "top": top, "items": truth(items, top, a.height)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{a.count} screens of {a.width}x{a.height} in {a.out}")


if __name__ == "__main__":
    main()
