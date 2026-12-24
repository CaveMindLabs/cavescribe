"""The conversation a synthetic chat recording shows, as the reader should write it once its screens are
joined: every item wholly visible at some moment of the recording, top to bottom.

    python -m synth.conversation /data/runs/door/chat-slow/chat-slow.truth.json

Writes conversation.json next to it (Cavescribe's format: label, message, picture). Single-scene chat
recordings only: the page is drawn again from the scenario exactly as `record` drew it.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from . import scenario as scenarios
from .page import _chat_items
from .trajectory import Trajectory

CJK = re.compile(r"[　-鿿＀-￯]")


def items_of(item: dict) -> dict:
    if item["kind"] == "day":
        return {"type": "label", "text": item["text"]}
    side = "me" if item["side"] == "out" else "them"
    if item["kind"] == "image":
        return {"type": "picture", "side": side, "time": item["stamp"]}
    joiner = "" if CJK.search("".join(item["lines"])) else " "
    return {"type": "message", "side": side, "text": joiner.join(item["lines"]), "time": item["stamp"]}


def conversation(truth_path: Path) -> list[dict]:
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    sc = scenarios.load(truth["scenario"])
    if len(sc.scenes) != 1 or sc.scenes[0].app != "chat":
        raise SystemExit(f"{sc.name}: a single chat scene only")
    scene = sc.scenes[0]
    lo, hi = Trajectory(scene.trajectory).span()
    b = scene.bars
    region = sc.height - b.status - b.header - b.input - b.nav
    items, _ = _chat_items(random.Random(scene.seed), sc.width, int(hi - lo) + region + 320)
    seen_from, seen_to = truth["scenes"][0]["visited"]
    seen_to += region
    return [items_of(it) for it in items if it["y"] >= seen_from and it["y"] + it["h"] <= seen_to]


def main() -> None:
    path = Path(sys.argv[1])
    found = conversation(path)
    (path.parent / "conversation.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(found)} items, {sum(i['type'] == 'message' for i in found)} messages: {path.parent / 'conversation.json'}")


if __name__ == "__main__":
    main()
