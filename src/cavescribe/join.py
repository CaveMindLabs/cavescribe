"""Joins the screens of one recording into one conversation: each screen's items (as the reader wrote
them, top to bottom) overlap the next screen's; every message is kept once, in order.

Scrolling down, the end of what is joined so far is the start of the next screen; scrolling up, the
end of the next screen is the start of what is joined. The longest such overlap wins; a message that
legitimately repeats ("ok", "ok") is kept twice because the overlap is found as a whole block, never
message by message. With no overlap at all, the next screen simply follows: consecutive screens often
share no whole message (the cutter overlaps them by 8 to 20%), so that is no sign of a missing part;
only the cutter knows when a part of the recording was missed (its "gaps").

Measured 2026-12-21 on the same 50 readings of the 9 synthetic recordings: matching messages exactly
(kind, side, text, time) joins 226 of 252 messages right; a tolerant match (texts 85% alike, the time
ignored) 222, merging different messages on the upward scroll. Exact it stays.
"""

import json
import re


def key(item: dict) -> str:
    """What two readings of the same item share: its kind, side, text and time (the name is shown only
    on a run's first message, so it may appear on one screen and not on the next)."""
    return json.dumps([item.get("type"), item.get("side"), re.sub(r"\s+", " ", str(item.get("text", ""))).strip(),
                       item.get("time")], ensure_ascii=False)


def overlap(before: list[dict], after: list[dict]) -> int:
    """The longest k such that the last k items of before are the first k of after."""
    have, new = [key(i) for i in before], [key(i) for i in after]
    for k in range(min(len(have), len(new)), 0, -1):
        if have[-k:] == new[:k]:
            return k
    return 0


def join(screens: list[list[dict]]) -> list[dict]:
    joined: list[dict] = []
    title = None
    for screen in screens:
        items = [i for i in screen if i.get("type") != "chat"]
        title = title or next((i.get("title") for i in screen if i.get("type") == "chat"), None)
        if not joined:
            joined = items[:]
            continue
        down, up = overlap(joined, items), overlap(items, joined)
        if down >= up:
            for k, item in enumerate(items[:down]):  # a name shown on one screen and not the other
                if "name" in item and "name" not in joined[len(joined) - down + k]:
                    joined[len(joined) - down + k]["name"] = item["name"]
            joined += items[down:]
        else:
            joined = items[: len(items) - up] + joined
    return ([{"type": "chat", "title": title}] if title else []) + joined
