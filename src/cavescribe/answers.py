"""Reading a model's answer: light enough for the front (no model, no torch)."""

import json
import re


def parse(answer: str) -> list[dict]:
    """The messages a model wrote: every JSON object in its answer, whatever the layout (lines, a
    list, one object over several lines, a code fence), and the items of a "messages" list."""
    body = re.sub(r"```(?:json)?", "", answer)
    decoder, out, at = json.JSONDecoder(), [], 0
    while (at := body.find("{", at)) >= 0:
        try:
            item, end = decoder.raw_decode(body, at)
        except json.JSONDecodeError:
            at += 1
            continue
        if isinstance(item, dict) and isinstance(item.get("messages"), list):
            out.extend(m for m in item["messages"] if isinstance(m, dict))
        elif isinstance(item, dict):
            out.append(item)
        at = end
    return out
