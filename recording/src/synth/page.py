"""Render a tall chat-like page: bubbles left and right, text in English, French and Traditional Chinese, image blocks, day separators.

Every page is deterministic for a given seed, width, theme and app. The
phrases are invented for the tests; nothing comes from any real
conversation.
"""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
TC_INDEX = 3  # Noto Sans CJK TC in the collection (checked in the container)

PHRASES = {
    "en": [
        "Did you see the results from yesterday's run?",
        "The new model is about twice as fast on the small board.",
        "Let's meet at the station around seven.",
        "I pushed the fix, can you check the logs when you have a minute?",
        "That sounds good to me.",
        "Can you send me the slides before the meeting?",
        "The battery lasted the whole trip, which surprised me.",
        "We should test it on a real phone first.",
        "No rush, tomorrow morning is fine.",
        "I will bring the cables and the spare charger.",
    ],
    "fr": [
        "Est-ce que tu as reçu mon message d'hier soir ?",
        "Le train arrive à dix-huit heures, je t'appelle en arrivant.",
        "C'est déjà prêt, il reste juste à vérifier les réglages.",
        "On se retrouve devant la gare à sept heures.",
        "Très bien, merci beaucoup pour ton aide !",
        "Je t'envoie les photos dès que possible.",
        "Ça marche, à demain alors.",
        "Il faudra prévoir un peu plus de temps pour les essais.",
    ],
    "zh": [
        "你昨天看到那個結果了嗎？",
        "我們明天早上九點在車站見面。",
        "這個版本的速度快了很多，真的不錯。",
        "謝謝你的幫忙，真的很感謝！",
        "我等一下再傳照片給你。",
        "晚上要不要一起吃飯？",
        "新竹今天的天氣很好，風也不大。",
        "會議改到下午三點，記得帶筆電。",
    ],
}
DAYS = ["Yesterday", "Aujourd'hui", "今天", "Monday", "Mardi", "星期三"]

THEMES = {
    "light": {
        "bg": (236, 229, 221),
        "in": (255, 255, 255),
        "out": (217, 253, 211),
        "text": (17, 27, 33),
        "meta": (102, 119, 129),
        "pill": (225, 242, 251),
    },
    "dark": {
        "bg": (11, 20, 26),
        "in": (32, 44, 51),
        "out": (0, 92, 75),
        "text": (233, 237, 239),
        "meta": (134, 150, 160),
        "pill": (24, 34, 41),
    },
}
# A second app (a browser-like article) gets its own colours, so a switch
# between apps changes the whole look, as on a phone.
ARTICLE = {
    "light": {"bg": (255, 255, 255), "text": (32, 33, 36), "meta": (95, 99, 104), "rule": (218, 220, 224)},
    "dark": {"bg": (32, 33, 36), "text": (232, 234, 237), "meta": (154, 160, 166), "rule": (60, 64, 67)},
}


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(CJK, size, index=TC_INDEX)


def _tokens(text: str) -> list[str]:
    """Words for Latin text (each with its trailing space), single characters for CJK."""
    out, word = [], ""
    for ch in text:
        if ord(ch) > 0x2E80:  # CJK and full-width punctuation break anywhere
            if word:
                out.append(word)
                word = ""
            out.append(ch)
        else:
            word += ch
            if ch == " ":
                out.append(word)
                word = ""
    if word:
        out.append(word)
    return out


def wrap(text: str, fnt: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines, line = [], ""
    for tok in _tokens(text):
        if line and fnt.getlength(line + tok) > max_width:
            lines.append(line.rstrip())
            line = tok.lstrip()
        else:
            line += tok
    if line.strip():
        lines.append(line.rstrip())
    return lines


def _image_block(rng: random.Random, w: int, h: int) -> Image.Image:
    """A photo-like block: a gradient with a few shapes (texture for the motion measure)."""
    c1 = [rng.randrange(40, 220) for _ in range(3)]
    c2 = [rng.randrange(40, 220) for _ in range(3)]
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    arr = (np.array(c1, np.float32) * (1 - t) + np.array(c2, np.float32) * t) * np.ones((1, w, 1), np.float32)
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    for _ in range(rng.randrange(3, 7)):
        x0, y0 = rng.randrange(0, w - 20), rng.randrange(0, h - 20)
        x1, y1 = x0 + rng.randrange(15, w // 2), y0 + rng.randrange(15, h // 2)
        fill = tuple(rng.randrange(0, 256) for _ in range(3))
        (d.ellipse if rng.random() < 0.5 else d.rectangle)((x0, y0, x1, y1), fill=fill)
    return img


def _chat_items(rng: random.Random, width: int, min_height: int):
    """Lay out chat items (their kind, side, lines, height) until the page reaches min_height."""
    body, meta = font(21), font(14)
    max_text = int(width * 0.72) - 24
    items, y, since_day = [], 16, 0
    langs = ["en", "fr", "zh"]
    clock = 9 * 60 + 2
    while y < min_height:
        if since_day == 0 or (since_day > 9 and rng.random() < 0.15):
            items.append({"kind": "day", "y": y, "text": rng.choice(DAYS), "h": 34})
            y += 34 + 14
            since_day = 1
            continue
        since_day += 1
        side = "out" if rng.random() < 0.45 else "in"
        clock += rng.randrange(0, 4)
        stamp = f"{clock // 60 % 24:02d}:{clock % 60:02d}"
        if rng.random() < 0.14:
            iw, ih = int(width * 0.6), rng.randrange(150, 230)
            items.append({"kind": "image", "side": side, "y": y, "w": iw, "h": ih + 16, "seed": rng.random(), "stamp": stamp})
            y += ih + 16 + 10
            continue
        lang = rng.choice(langs)
        text = " ".join(rng.choice(PHRASES[lang]) for _ in range(rng.choice([1, 1, 1, 2, 3])))
        if lang == "zh":
            text = text.replace(" ", "")
        lines = wrap(text, body, max_text)
        w = int(max(body.getlength(line) for line in lines)) + 24
        w = max(w, int(meta.getlength(stamp)) + 40)
        h = 30 * len(lines) + 12 + 18
        items.append({"kind": "text", "side": side, "y": y, "w": w, "h": h, "lines": lines, "stamp": stamp})
        y += h + (6 if rng.random() < 0.5 else 14)
    return items, y + 16


def render_chat(width: int, min_height: int, seed: int, theme: str = "light") -> np.ndarray:
    """A chat page at least min_height pixels tall, as an RGB array."""
    rng = random.Random(seed)
    colours = THEMES[theme]
    items, height = _chat_items(rng, width, min_height)
    img = Image.new("RGB", (width, height), colours["bg"])
    d = ImageDraw.Draw(img)
    body, meta, pill = font(21), font(14), font(16)
    for it in items:
        if it["kind"] == "day":
            tw = int(pill.getlength(it["text"])) + 28
            x0 = (width - tw) // 2
            d.rounded_rectangle((x0, it["y"], x0 + tw, it["y"] + it["h"]), radius=10, fill=colours["pill"])
            d.text((width // 2, it["y"] + it["h"] // 2), it["text"], font=pill, fill=colours["meta"], anchor="mm")
            continue
        x0 = width - 14 - it["w"] if it["side"] == "out" else 14
        box = (x0, it["y"], x0 + it["w"], it["y"] + it["h"])
        d.rounded_rectangle(box, radius=14, fill=colours[it["side"]])
        if it["kind"] == "image":
            block = _image_block(random.Random(it["seed"]), it["w"] - 16, it["h"] - 16)
            img.paste(block, (x0 + 8, it["y"] + 8))
            d.text((box[2] - 12, box[3] - 12), it["stamp"], font=meta, fill=(255, 255, 255), anchor="rs")
            continue
        for k, line in enumerate(it["lines"]):
            d.text((x0 + 12, it["y"] + 8 + 30 * k), line, font=body, fill=colours["text"])
        d.text((box[2] - 10, box[3] - 6), it["stamp"], font=meta, fill=colours["meta"], anchor="rs")
    return np.asarray(img)


def render_article(width: int, min_height: int, seed: int, theme: str = "light") -> np.ndarray:
    """A browser-like article page (another app's look), at least min_height tall."""
    rng = random.Random(seed)
    c = ARTICLE[theme]
    body, title = font(20), font(30)
    margin, y = 22, 20
    blocks = []
    while y < min_height:
        if rng.random() < 0.18:
            h = rng.randrange(180, 260)
            blocks.append(("image", y, h))
            y += h + 22
            continue
        if rng.random() < 0.15:
            blocks.append(("title", y, wrap(rng.choice(PHRASES["en"]), title, width - 2 * margin)))
            y += 42 * len(blocks[-1][2]) + 12
            continue
        lang = rng.choice(["en", "fr", "zh"])
        text = " ".join(rng.choice(PHRASES[lang]) for _ in range(4))
        if lang == "zh":
            text = text.replace(" ", "")
        lines = wrap(text, body, width - 2 * margin)
        blocks.append(("para", y, lines))
        y += 31 * len(lines) + 18
    height = y + 20
    img = Image.new("RGB", (width, height), c["bg"])
    d = ImageDraw.Draw(img)
    for kind, top, data in blocks:
        if kind == "image":
            img.paste(_image_block(random.Random(top * 7 + seed), width - 2 * margin, data), (margin, top))
        elif kind == "title":
            for k, line in enumerate(data):
                d.text((margin, top + 42 * k), line, font=title, fill=c["text"])
        else:
            for k, line in enumerate(data):
                d.text((margin, top + 31 * k), line, font=body, fill=c["text"])
            d.line((margin, top + 31 * len(data) + 8, width - margin, top + 31 * len(data) + 8), fill=c["rule"], width=1)
    return np.asarray(img)


def render(app: str, width: int, min_height: int, seed: int, theme: str) -> np.ndarray:
    if app == "chat":
        return render_chat(width, min_height, seed, theme)
    if app == "article":
        return render_article(width, min_height, seed, theme)
    raise ValueError(f"unknown app {app!r}")
