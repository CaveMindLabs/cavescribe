"""How an answer is read and scored, for chats and for letters. No figure is typed by hand: every
result comes from these functions over the test part."""

import difflib
import json
import re

from .answers import parse


def norm(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def letter_answer(answer: str) -> dict | None:
    """The first JSON object of the answer, or None when there is none."""
    found = parse(answer)
    return found[0] if found else None


def score_chat(answer: str, truth: list[dict]) -> dict:
    """Messages are matched in order by their text (an aligner, so a skipped or an invented message
    does not shift the others); then their side, time and name are compared."""
    predicted = parse(answer)
    want = [t for t in truth if t["type"] == "message"]
    got = [p for p in predicted if p.get("type", "message") == "message" and "text" in p]
    matcher = difflib.SequenceMatcher(a=[norm(t["text"]) for t in want], b=[norm(p.get("text", "")) for p in got], autojunk=False)
    pairs = [(want[i + k], got[j + k]) for i, j, n in matcher.get_matching_blocks() for k in range(n)]
    with_time = [t for t in want if "time" in t]
    with_name = [t for t in want if "name" in t]
    labels = [norm(t["text"]) for t in truth if t["type"] == "label"]
    got_labels = [norm(p.get("text", "")) for p in predicted if p.get("type") == "label"]
    title = next((t["title"] for t in truth if t["type"] == "chat"), None)
    got_title = next((p.get("title") for p in predicted if p.get("type") == "chat"), None)
    return {
        "messages": len(want), "predicted_messages": len(got), "text_exact": len(pairs),
        "side_right": sum(p.get("side") == t["side"] for t, p in pairs),
        "with_time": len(with_time), "time_right": sum(p.get("time") == t["time"] for t, p in pairs if "time" in t),
        "with_name": len(with_name), "name_right": sum(p.get("name") == t["name"] for t, p in pairs if "name" in t),
        "labels": len(labels), "labels_right": sum(min(labels.count(x), got_labels.count(x)) for x in set(labels)),
        "pictures": sum(t["type"] == "picture" for t in truth),
        "pictures_found": sum(p.get("type") == "picture" for p in predicted),
        "title_right": int(norm(got_title or "") == norm(title or "")),
        "screen_exact": int([json.dumps(p, ensure_ascii=False, sort_keys=True) for p in predicted]
                            == [json.dumps(t, ensure_ascii=False, sort_keys=True) for t in truth]),
        "valid": int(bool(predicted)),
    }


def score_letter(answer: str, truth: dict) -> dict:
    predicted = letter_answer(answer) or {}
    right = {k: int(norm(predicted.get(k, "")) == norm(v)) for k, v in truth.items()}
    invented = [k for k, v in predicted.items() if k not in truth and norm(v)]
    return {"fields": len(truth), "fields_right": sum(right.values()), **{f"right_{k}": v for k, v in right.items()},
            "invented_fields": len(invented), "letter_exact": int(sum(right.values()) == len(truth) and not invented),
            "valid": int(bool(predicted))}


def total(rows: list[dict], kind: str) -> dict:
    """Sums, then the shares a reader looks at first."""
    sums: dict = {}
    for row in rows:
        for k, v in row.items():
            if isinstance(v, (int, float)):
                sums[k] = sums.get(k, 0) + v
    n = len(rows)
    share = lambda a, b: round(100 * a / b, 1) if b else None
    if kind == "chat":
        sums["%"] = {"text_exact": share(sums["text_exact"], sums["messages"]),
                     "side_right": share(sums["side_right"], sums["messages"]),
                     "time_right": share(sums["time_right"], sums["with_time"]),
                     "name_right": share(sums["name_right"], sums["with_name"]),
                     "invented": share(max(0, sums["predicted_messages"] - sums["text_exact"]), sums["predicted_messages"]),
                     "screen_exact": share(sums["screen_exact"], n), "valid": share(sums["valid"], n)}
    else:
        sums["%"] = {"fields_right": share(sums["fields_right"], sums["fields"]), "letter_exact": share(sums["letter_exact"], n),
                     "valid": share(sums["valid"], n),
                     **{k: share(sums[f"right_{k}"], sum(1 for r in rows if f"right_{k}" in r))
                        for k in ("from", "to", "date", "subject", "reference", "amount", "due", "phone")
                        if any(f"right_{k}" in r for r in rows)}}
    sums["examples"] = n
    return sums
