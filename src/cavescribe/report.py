"""Writes the tables of README.md and cards/MODEL_CARD.md from results/*.json: no figure in a table is
typed by hand. Each table sits between its own marks, <!-- compare --> ... <!-- end --> for example.

    bash scripts/lab.sh --cpu python -m cavescribe.report
"""

import json
import re

from .settings import RESULTS, ROOT

BEFORE, AFTER = "base-Qwen3.5-0.8B-test-messages-prompt", "ours-Qwen3.5-0.8B-test-second"
LANGUAGES = {"en": "English", "fr": "French", "zh": "Traditional Chinese"}
# The base model's fair prompt asks for the messages alone, so it is not judged on names and whole screens.
ROWS = [("chats", "text_exact", "Chat messages read exactly", True), ("chats", "side_right", "Sender right (me or them)", True),
        ("chats", "time_right", "Time right, where shown", True), ("chats", "name_right", "Sender's name right, in groups", False),
        ("chats", "screen_exact", "Whole screens right, to the last character", False),
        ("letters", "fields_right", "Letter details read exactly", True), ("letters", "amount", "Amounts right", True),
        ("letters", "due", "Due dates right", True), ("letters", "letter_exact", "Whole letters right, to the last character", True)]


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def compare() -> str:
    before, after = read(BEFORE), read(AFTER)
    share = lambda report, kind, key: f"{report[kind]['total']['%'][key]}%"  # noqa: E731
    return table(["", "Before: the base model", "After the training"],
                 [[label, share(before, kind, key) if asked else "not asked", f"**{share(after, kind, key)}**"]
                  for kind, key, label, asked in ROWS])


def languages() -> str:
    after = read(AFTER)
    keep = [row for row in ROWS if row[1] in ("text_exact", "screen_exact", "fields_right", "letter_exact")]
    return table(["After the training"] + list(LANGUAGES.values()),
                 [[label] + [f"{after[kind]['by_language'][lang][key]}%" for lang in LANGUAGES] for kind, key, label, _ in keep])


def recordings() -> str:
    rows = []
    for name, where in (("door-second", "On the graphics card"), ("door-second-cpu", "On the processor")):
        report = read(name)
        total, each = report["total"], report["recordings"].values()
        rows.append([where, str(len(each)), str(sum(r["screens"] for r in each)), str(total["messages"]),
                     f"{total['text_exact']} ({total['%']['text_exact']}%)"])
    return table(["", "Recordings", "Screens cut from them", "Messages they show", "Read exactly, once each"], rows)


def speed() -> str:
    def screen(name: str) -> str:
        each = read(name)["recordings"].values()
        return f"{sum(r['seconds'] for r in each) / sum(r['screens'] for r in each):.0f} s"
    letter = json.loads((ROOT / "front" / "demo-files" / "letter.json").read_text(encoding="utf-8"))
    return table(["", "Graphics card (RTX 4060, 8 GB)", "Processor"],
                 [["A letter", f"{read(AFTER)['letters']['seconds_each']:.0f} s", f"{letter['seconds']['total']:.0f} s"],
                  ["One screen of a recording", screen("door-second"), screen("door-second-cpu")]])


def main() -> None:
    made = {"compare": compare(), "languages": languages(), "recordings": recordings(), "speed": speed()}
    for page in (ROOT / "README.md", ROOT / "cards" / "MODEL_CARD.md"):
        text = page.read_text(encoding="utf-8")
        for name, lines in made.items():
            text = re.sub(rf"(<!-- {name} -->\n).*?(\n<!-- end -->)", lambda m: f"{m[1]}\n{lines}\n{m[2]}", text, flags=re.S)
        page.write_text(text, encoding="utf-8", newline="\n")
        print("written", page.relative_to(ROOT))


if __name__ == "__main__":
    main()
