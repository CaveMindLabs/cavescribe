"""A chat screen, drawn: the phone's status bar, the chat's header, the messages, the input bar; and
its truth, everything the reader must write, top to bottom.

The looks are made to resemble the common chat apps (bubbles on each side, times inside or beside
them, names in groups, avatars, day labels) without any logo or brand name. Drawn at the phone's own
size (1080 pixels wide and more), then reduced to 720 pixels wide, as a screenshot would be.
"""

import datetime
import json
import random
import re
import zlib
from dataclasses import dataclass, field
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .text import Writer

SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
TC = 3  # the Traditional Chinese face of each Noto CJK collection (JP, KR, SC, TC, HK)
SAVED_WIDTH = 720
CHAT_PROMPT = ("Read this chat screenshot. Messages on the right are mine, on the left theirs. Write one JSON "
               "object per line, top to bottom: the chat's title, then every label, message and picture that "
               "is wholly visible.")

# For a fair "before": the base model is told the keys, with an example (the trained model gets the short prompt).
CHAT_PROMPT_FULL = (CHAT_PROMPT + " Use exactly these keys, one object per line: first {\"type\": \"chat\", \"title\": "
                    "the chat's title as shown}; for a day label {\"type\": \"label\", \"text\": ...}; for a message "
                    "{\"type\": \"message\", \"side\": \"me\" or \"them\", \"name\": the sender's name only if shown, "
                    "\"text\": the exact text, \"time\": the time only if shown}; for a photo {\"type\": \"picture\", "
                    "\"side\": ..., \"time\": only if shown}. Leave out anything only partly visible. Example:\n"
                    '{"type": "chat", "title": "Léa"}\n{"type": "label", "text": "Today"}\n'
                    '{"type": "message", "side": "them", "text": "On mange où ?", "time": "18:02"}\n'
                    '{"type": "message", "side": "me", "text": "Chez moi à 19h", "time": "18:03"}\n'
                    '{"type": "picture", "side": "them", "time": "18:05"}')

CJK = re.compile(r"[⺀-鿿　-〿＀-￯]")
CLOSING = set("，。！？、）」』：；…,.!?)")
TOKENS = re.compile(r"[⺀-鿿　-〿＀-￯]|[^\s⺀-鿿　-〿＀-￯]+\s*|\s+")

STYLES = {
    # Green bubbles on the right, times inside the bubbles, names inside in groups.
    "green": {"bg": {"light": (236, 229, 221), "dark": (11, 20, 26)}, "out": {"light": (217, 253, 211), "dark": (0, 92, 75)},
              "in": {"light": (255, 255, 255), "dark": (32, 44, 51)}, "head": {"light": (0, 128, 105), "dark": (32, 44, 51)},
              "time": "inside", "names": "inside", "avatar": False, "read": False, "radius": 20, "ratio": 0.78},
    # Green on the right, white on the left, times beside the bubbles, avatars and names outside.
    "beside": {"bg": {"light": (140, 171, 216), "dark": (34, 36, 43)}, "out": {"light": (160, 232, 117), "dark": (67, 160, 71)},
               "in": {"light": (255, 255, 255), "dark": (53, 56, 66)}, "head": {"light": (255, 255, 255), "dark": (24, 25, 30)},
               "time": "outside", "names": "outside", "avatar": True, "read": True, "radius": 26, "ratio": 0.70},
    # Blue on the right, grey on the left, no time on each message, small avatars.
    "blue": {"bg": {"light": (255, 255, 255), "dark": (0, 0, 0)}, "out": {"light": (0, 132, 255), "dark": (0, 122, 255)},
             "in": {"light": (233, 233, 235), "dark": (38, 38, 41)}, "head": {"light": (255, 255, 255), "dark": (18, 18, 18)},
             "time": "none", "names": "outside", "avatar": True, "read": False, "radius": 36, "ratio": 0.72},
    # Pale green on the right over a tinted background, times inside.
    "pale": {"bg": {"light": (204, 219, 173), "dark": (14, 22, 33)}, "out": {"light": (238, 255, 222), "dark": (43, 82, 120)},
             "in": {"light": (255, 255, 255), "dark": (24, 37, 51)}, "head": {"light": (81, 125, 162), "dark": (23, 33, 43)},
             "time": "inside", "names": "inside", "avatar": True, "read": False, "radius": 22, "ratio": 0.76},
}
NAME_COLOURS = [(229, 57, 53), (30, 136, 229), (67, 160, 71), (251, 140, 0), (142, 36, 170), (0, 137, 123), (216, 27, 96)]
GROUPS = {"en": ["Family", "Weekend hike", "Team lunch", "Roommates", "Trip planning", "Book club", "Basketball"],
          "fr": ["Famille", "Rando du week-end", "Déj d'équipe", "Colocs", "Voyage", "Club de lecture", "Foot du jeudi"],
          "zh": ["家人", "週末爬山團", "公司午餐", "室友", "旅遊群組", "大學同學", "籃球隊"]}
PLACEHOLDER = {"en": ["Message", "Type a message", "Aa"], "fr": ["Message", "Écrire un message", "Aa"],
               "zh": ["輸入訊息", "訊息", "Aa"]}
STATUS = {"en": ["online", "last seen today at 9:41", "typing…"], "fr": ["en ligne", "vu aujourd'hui à 09:41"],
          "zh": ["線上", "上次上線：今天 09:41"]}
WEEKDAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            "fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"],
            "zh": ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]}
MONTHS = {"en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                 "November", "December"],
          "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
                 "novembre", "décembre"]}


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(SANS_BOLD if bold else SANS, size, index=TC)


def wrap(text: str, fnt: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Lines no wider than width: Latin words kept whole when they fit, Chinese broken anywhere."""
    tokens = []
    for token in TOKENS.findall(text):  # closing punctuation stays with what it closes
        if tokens and token in CLOSING:
            tokens[-1] += token
        else:
            tokens.append(token)
    lines, line = [], ""
    for token in tokens:
        if fnt.getlength((line + token).rstrip()) <= width or not line.strip():
            line += token
        else:
            lines.append(line.rstrip())
            line = token.lstrip()
        while fnt.getlength(line.rstrip()) > width and len(line) > 1:  # a word longer than a line
            cut = len(line)
            while cut > 1 and fnt.getlength(line[:cut]) > width:
                cut -= 1
            lines.append(line[:cut])
            line = line[cut:]
    if line.strip():
        lines.append(line.rstrip())
    return lines or [""]


@dataclass
class Item:
    kind: str                      # "label", "message", "picture"
    side: str = ""                 # "me" or "them"
    sender: str = ""               # who wrote it (their side)
    name: str = ""                 # the sender's name as shown, if it is shown
    text: str = ""
    time: str = ""                 # the time shown, if any
    y: int = 0
    h: int = 0
    draw: dict = field(default_factory=dict)

    def truth(self) -> dict:
        if self.kind == "label":
            return {"type": "label", "text": self.text}
        out = {"type": self.kind, "side": self.side}
        if self.name:
            out["name"] = self.name
        if self.kind == "message":
            out["text"] = self.text
        if self.time:
            out["time"] = self.time
        return out


class Screen:
    """One chat screen: its look, its people, its messages, laid out on a tall page, then a window."""

    def __init__(self, rng: random.Random, split: str, lang: str | None = None):
        self.rng = rng
        self.lang = lang or rng.choice(["en", "fr", "zh"])
        self.second = rng.choice([l for l in ("en", "fr", "zh") if l != self.lang]) if rng.random() < 0.15 else None
        self.writers = {l: Writer(l, split, rng) for l in {self.lang, self.second} if l}
        self.style_name = rng.choice(list(STYLES))
        self.style = STYLES[self.style_name]
        self.theme = "dark" if rng.random() < 0.35 else "light"
        self.width, self.height = rng.choice([(1080, 2400), (1080, 2340), (1170, 2532), (1080, 1920), (1440, 3120)])
        self.s = self.width / 1080
        self.size = rng.randrange(38, 48)
        self.group = rng.random() < 0.35
        w = self.writers[self.lang]
        self.people = w.names(rng.randrange(2, 6)) if self.group else w.names(1)
        self.title = (rng.choice(GROUPS[self.lang]) if self.group else self.people[0])
        self.clock12 = self.lang == "en" and rng.random() < 0.6
        self.zh_noon = self.lang == "zh" and rng.random() < 0.5

    # Text of the screen ---------------------------------------------------------------------------
    def stamp(self, minute: int) -> str:
        h, m = minute // 60 % 24, minute % 60
        if self.clock12:
            return f"{h % 12 or 12}:{m:02d} {'PM' if h >= 12 else 'AM'}"
        if self.zh_noon:
            return f"{'下午' if h >= 12 else '上午'}{h % 12 or 12}:{m:02d}"
        return f"{h:02d}:{m:02d}"

    def label(self, day: datetime.date, today: datetime.date) -> str:
        gap = (today - day).days
        if self.lang == "zh":
            if gap == 0 and self.rng.random() < 0.7:
                return "今天"
            if gap == 1 and self.rng.random() < 0.7:
                return "昨天"
            return self.rng.choice([f"{day.month}月{day.day}日", f"{day.month}/{day.day}({WEEKDAYS['zh'][day.weekday()][-1]})"])
        if gap == 0 and self.rng.random() < 0.7:
            return {"en": "Today", "fr": "Aujourd'hui"}[self.lang]
        if gap == 1 and self.rng.random() < 0.7:
            return {"en": "Yesterday", "fr": "Hier"}[self.lang]
        week, month = WEEKDAYS[self.lang][day.weekday()], MONTHS[self.lang][day.month - 1]
        if self.lang == "en":
            return self.rng.choice([week, f"{month} {day.day}", f"{week[:3]}, {month[:3]} {day.day}"])
        return self.rng.choice([week.capitalize(), f"{day.day} {month}", f"{week} {day.day} {month}"])

    def items(self) -> list[Item]:
        rng, out = self.rng, []
        today = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randrange(0, 700))
        day = today - datetime.timedelta(days=rng.randrange(0, 4))
        minute = rng.randrange(7 * 60, 20 * 60)
        out.append(Item("label", text=self.label(day, today)))
        side, sender = "them", self.people[0]
        for _ in range(rng.randrange(20, 34)):
            if rng.random() < 0.05 and day < today:
                day += datetime.timedelta(days=1)
                minute = rng.randrange(7 * 60, 12 * 60)
                out.append(Item("label", text=self.label(day, today)))
            if rng.random() < 0.5:
                side = "me" if rng.random() < 0.45 else "them"
                sender = rng.choice(self.people)
            minute = min(minute + rng.choice([0, 0, 1, 1, 2, 3, 5, 9, 17]), 23 * 60 + 59)
            lang = self.second if self.second and rng.random() < 0.4 else self.lang
            kind = "picture" if rng.random() < 0.07 else "message"
            text = self.writers[lang].message() if kind == "message" else ""
            out.append(Item(kind, side=side, sender=sender if side == "them" else "", text=text, time=self.stamp(minute)))
        return out

    # Layout ---------------------------------------------------------------------------------------
    def layout(self, items: list[Item]) -> int:
        s, st, rng = self.s, self.style, self.rng
        body, meta, small = font(round(self.size * s)), font(round(28 * s)), font(round(30 * s), True)
        pad_x, pad_y, margin = round(28 * s), round(16 * s), round(22 * s)
        avatar = round(76 * s) if st["avatar"] else 0
        y, previous = round(20 * s), None
        for it in items:
            if it.kind == "label":
                f = font(round(30 * s))
                w = round(f.getlength(it.text)) + round(44 * s)
                it.y, it.h = y + round(10 * s), round(56 * s)
                it.draw = {"w": w, "font": f}
                y = it.y + it.h + round(18 * s)
                previous = None
                continue
            run_start = previous is None or previous.side != it.side or previous.sender != it.sender
            show_name = self.group and it.side == "them" and run_start
            shown_name = it.sender if show_name else ""
            time_w = round(meta.getlength(it.time)) if st["time"] != "none" else 0
            max_text = round(self.width * st["ratio"]) - 2 * pad_x - avatar
            if it.kind == "message":
                lines = wrap(it.text, body, max_text)
                line_h = round(self.size * s * 1.32)
                widths = [round(body.getlength(l)) for l in lines]
                inner_w, inner_h = max(widths), line_h * len(lines)
                if st["time"] == "inside":
                    if widths[-1] + time_w + round(20 * s) <= max_text:
                        inner_w = max(inner_w, widths[-1] + time_w + round(20 * s))
                    else:
                        inner_h += round(34 * s)
                        inner_w = max(inner_w, time_w)
            else:
                lines, line_h = [], 0
                inner_w = round(self.width * rng.uniform(0.5, 0.62))
                inner_h = round(inner_w * rng.uniform(0.6, 1.1))
            name_inside = shown_name and st["names"] == "inside"
            if name_inside:
                inner_w = max(inner_w, round(small.getlength(shown_name)))
                inner_h += round(40 * s)
            bubble_w, bubble_h = inner_w + 2 * pad_x, inner_h + 2 * pad_y
            name_above = round(40 * s) if shown_name and st["names"] == "outside" else 0
            gap = round(8 * s) if not run_start else round(22 * s)
            it.y = y + gap
            it.h = name_above + bubble_h
            if it.side == "me":
                x = self.width - margin - bubble_w
            else:
                x = margin + (avatar + round(14 * s) if avatar else 0)
            it.name = shown_name
            if st["time"] == "none":
                it.time = ""
            it.draw = {"x": x, "bw": bubble_w, "bh": bubble_h, "lines": lines, "line_h": line_h, "pad_x": pad_x,
                       "pad_y": pad_y, "name_above": name_above, "name_inside": bool(name_inside),
                       "avatar": avatar if (avatar and it.side == "them" and run_start) else 0,
                       "colour": NAME_COLOURS[zlib.crc32(it.sender.encode()) % len(NAME_COLOURS)] if it.sender else None,
                       "seed": rng.random()}
            y = it.y + it.h
            previous = it
        return y + round(30 * s)

    # Drawing --------------------------------------------------------------------------------------
    def colour(self, key: str):
        return self.style[key][self.theme]

    def ink(self, background) -> tuple:
        return (20, 24, 28) if sum(background) > 382 else (236, 238, 240)

    def draw_items(self, d: ImageDraw.ImageDraw, page: Image.Image, items: list[Item], top: int, height: int) -> None:
        s, st = self.s, self.style
        meta, small = font(round(28 * s)), font(round(30 * s), True)
        body = font(round(self.size * s))
        bg = self.colour("bg")
        for it in items:
            if it.y + it.h < top or it.y > top + height:
                continue
            y0 = it.y - top
            if it.kind == "label":
                w, x = it.draw["w"], (self.width - it.draw["w"]) // 2
                pill = tuple(min(255, c + 22) for c in bg) if self.theme == "dark" else tuple(max(0, c - 18) for c in bg)
                d.rounded_rectangle((x, y0, x + w, y0 + it.h), radius=round(16 * s), fill=pill)
                d.text((self.width // 2, y0 + it.h // 2), it.text, font=it.draw["font"], fill=self.ink(pill), anchor="mm")
                continue
            g = it.draw
            x, by = g["x"], y0 + g["name_above"]
            if g["name_above"]:
                nx = x if it.side == "them" else x + g["bw"]
                d.text((nx, y0 + round(30 * s)), it.name, font=meta, fill=self.ink(bg), anchor="ls" if it.side == "them" else "rs")
            fill = self.colour("out" if it.side == "me" else "in")
            d.rounded_rectangle((x, by, x + g["bw"], by + g["bh"]), radius=round(st["radius"] * s), fill=fill)
            if g["avatar"]:
                r, cx, cy = g["avatar"] // 2, round(22 * s) + g["avatar"] // 2, by + g["avatar"] // 2
                c = g["colour"] or (120, 144, 156)
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
                d.text((cx, cy), it.sender[:1] or "•", font=font(round(34 * s), True), fill=(255, 255, 255), anchor="mm")
            ty = by + g["pad_y"]
            fg = (255, 255, 255) if (self.style_name == "blue" and it.side == "me") else self.ink(fill)
            if g["name_inside"]:
                d.text((x + g["pad_x"], ty), it.name, font=small, fill=g["colour"], anchor="la")
                ty += round(40 * s)
            if it.kind == "message":
                for k, line in enumerate(g["lines"]):
                    d.text((x + g["pad_x"], ty + k * g["line_h"]), line, font=body, fill=fg, anchor="la")
            else:
                inner = (x + g["pad_x"] // 2, ty, x + g["bw"] - g["pad_x"] // 2, by + g["bh"] - g["pad_y"])
                picture(d, inner, random.Random(g["seed"]))
            meta_fill = tuple((a + b) // 2 for a, b in zip(fg, fill))
            if it.time and st["time"] == "inside":
                d.text((x + g["bw"] - g["pad_x"], by + g["bh"] - round(10 * s)), it.time, font=meta, fill=meta_fill, anchor="rs")
            elif it.time and st["time"] == "outside":
                tx = x - round(10 * s) if it.side == "me" else x + g["bw"] + round(10 * s)
                anchor = "rs" if it.side == "me" else "ls"
                d.text((tx, by + g["bh"]), it.time, font=meta, fill=self.ink(bg), anchor=anchor)
                if st["read"] and it.side == "me":
                    read = {"en": "Read", "fr": "Lu", "zh": "已讀"}[self.lang]
                    d.text((tx, by + g["bh"] - round(34 * s)), read, font=meta, fill=self.ink(bg), anchor=anchor)

    def chrome(self, d: ImageDraw.ImageDraw, status_h: int, head_h: int, bar_h: int, title: str, rng: random.Random) -> None:
        s, w, h = self.s, self.width, self.height
        head = self.colour("head")
        fg = self.ink(head)
        d.rectangle((0, 0, w, status_h + head_h), fill=head)
        clock = f"{rng.randrange(7, 23)}:{rng.randrange(60):02d}"
        d.text((round(40 * s), status_h // 2), clock, font=font(round(32 * s), True), fill=fg, anchor="lm")
        bx = w - round(110 * s)
        d.rounded_rectangle((bx, status_h // 2 - round(14 * s), bx + round(54 * s), status_h // 2 + round(14 * s)),
                            radius=round(5 * s), outline=fg, width=max(1, round(3 * s)))
        level = rng.uniform(0.2, 1)
        d.rectangle((bx + round(5 * s), status_h // 2 - round(9 * s), bx + round(5 * s) + round(44 * s * level),
                     status_h // 2 + round(9 * s)), fill=fg)
        for k in range(4):
            x = w - round(200 * s) + k * round(14 * s)
            d.rectangle((x, status_h // 2 + round(12 * s) - k * round(7 * s), x + round(8 * s), status_h // 2 + round(14 * s)), fill=fg)
        cy = status_h + head_h // 2
        d.line((round(34 * s), cy, round(58 * s), cy - round(24 * s)), fill=fg, width=round(5 * s))
        d.line((round(34 * s), cy, round(58 * s), cy + round(24 * s)), fill=fg, width=round(5 * s))
        tx = round(96 * s)
        if rng.random() < 0.7:
            r = round(42 * s)
            d.ellipse((tx, cy - r, tx + 2 * r, cy + r), fill=NAME_COLOURS[rng.randrange(len(NAME_COLOURS))])
            d.text((tx + r, cy), self.title[:1], font=font(round(36 * s), True), fill=(255, 255, 255), anchor="mm")
            tx += 2 * r + round(22 * s)
        sub = None if self.group or rng.random() < 0.4 else rng.choice(STATUS[self.lang])
        d.text((tx, cy - (round(18 * s) if sub else 0)), title, font=font(round(40 * s), True), fill=fg, anchor="lm")
        if sub:
            d.text((tx, cy + round(30 * s)), sub, font=font(round(28 * s)), fill=fg, anchor="lm")
        bar = self.colour("head") if self.style_name != "green" else self.colour("bg")
        d.rectangle((0, h - bar_h, w, h), fill=bar)
        field_fill = tuple(min(255, c + 30) for c in bar) if self.theme == "dark" else (
            (240, 240, 242) if sum(bar) > 740 else (255, 255, 255))
        d.rounded_rectangle((round(30 * s), h - bar_h + round(22 * s), w - round(150 * s), h - round(42 * s)),
                            radius=round(40 * s), fill=field_fill)
        d.text((round(70 * s), h - bar_h // 2 - round(10 * s)), rng.choice(PLACEHOLDER[self.lang]), font=font(round(36 * s)),
               fill=(140, 146, 150), anchor="lm")
        r = round(44 * s)
        cx = w - round(80 * s)
        d.ellipse((cx - r, h - bar_h // 2 - r - round(10 * s), cx + r, h - bar_h // 2 + r - round(10 * s)),
                  fill=self.colour("out"))

    def render(self) -> tuple[Image.Image, list[dict]]:
        rng = self.rng
        items = self.items()
        total = self.layout(items)
        s = self.s
        status_h, head_h, bar_h = round(80 * s), round(150 * s), round(160 * s)
        view = self.height - status_h - head_h - bar_h
        if total <= view:
            top = 0
        elif rng.random() < 0.5:
            top = total - view
        else:
            top = rng.randrange(0, total - view)
        page = Image.new("RGB", (self.width, view), self.colour("bg"))
        self.draw_items(ImageDraw.Draw(page), page, items, top, view)
        screen = Image.new("RGB", (self.width, self.height), self.colour("bg"))
        screen.paste(page, (0, status_h + head_h))
        title = self.title + (f" ({len(self.people) + 1})" if self.group and rng.random() < 0.5 else "")
        self.chrome(ImageDraw.Draw(screen), status_h, head_h, bar_h, title, rng)
        truth = [{"type": "chat", "title": title}]
        truth += [it.truth() for it in items if it.y >= top and it.y + it.h <= top + view]
        out = screen.resize((SAVED_WIDTH, round(self.height * SAVED_WIDTH / self.width)), Image.LANCZOS)
        return out, truth


def picture(d: ImageDraw.ImageDraw, box: tuple, rng: random.Random) -> None:
    """A photo in a message: soft colour fields and shapes, nothing to read."""
    x0, y0, x1, y1 = box
    top, bottom = [tuple(rng.randrange(40, 230) for _ in range(3)) for _ in range(2)]
    for k in range(y1 - y0):
        t = k / max(1, y1 - y0 - 1)
        d.line((x0, y0 + k, x1, y0 + k), fill=tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)))
    for _ in range(rng.randrange(3, 7)):
        w, h = rng.randrange(20, max(21, (x1 - x0) // 2)), rng.randrange(20, max(21, (y1 - y0) // 2))
        px, py = rng.randrange(x0, max(x0 + 1, x1 - w)), rng.randrange(y0, max(y0 + 1, y1 - h))
        shape = d.ellipse if rng.random() < 0.5 else d.rectangle
        shape((px, py, px + w, py + h), fill=tuple(rng.randrange(256) for _ in range(3)))


def answer(truth: list[dict]) -> str:
    return "\n".join(json.dumps(t, ensure_ascii=False) for t in truth)


def make(seed: int, split: str, lang: str | None = None) -> dict:
    rng = random.Random(seed)
    screen = Screen(rng, split, lang)
    image, truth = screen.render()
    return {"image": image, "truth": truth, "answer": answer(truth), "prompt": CHAT_PROMPT, "language": screen.lang,
            "mixed": screen.second, "style": f"{screen.style_name}-{screen.theme}", "group": screen.group,
            "screen": f"{screen.width}x{screen.height}"}
