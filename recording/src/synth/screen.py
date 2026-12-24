"""A phone-shaped screen: fixed bars (status, app header, input, navigation) around a scrolling region, and floating overlays on top."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .page import font
from .scenario import Overlay, Scene

LOOKS = {
    ("chat", "light"): {"status": (0, 94, 80), "header": (0, 128, 105), "title": (255, 255, 255), "input_bg": (236, 229, 221), "field": (255, 255, 255), "nav": (0, 0, 0)},
    ("chat", "dark"): {"status": (17, 27, 33), "header": (32, 44, 51), "title": (233, 237, 239), "input_bg": (11, 20, 26), "field": (32, 44, 51), "nav": (0, 0, 0)},
    ("article", "light"): {"status": (241, 243, 244), "header": (241, 243, 244), "title": (32, 33, 36), "input_bg": (255, 255, 255), "field": (241, 243, 244), "nav": (241, 243, 244)},
    ("article", "dark"): {"status": (32, 33, 36), "header": (53, 54, 58), "title": (232, 234, 237), "input_bg": (32, 33, 36), "field": (53, 54, 58), "nav": (32, 33, 36)},
}


def _bar(width: int, height: int, colour) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), colour)
    return img, ImageDraw.Draw(img)


def shade_panel(width: int, height: int) -> np.ndarray:
    """A notification shade covering the whole screen: quick settings and a few notification cards."""
    img = Image.new("RGB", (width, height), (32, 33, 36))
    d = ImageDraw.Draw(img)
    d.text((20, 24), "09:41  Sat 29 Nov", font=font(18), fill=(232, 234, 237))
    for k in range(6):
        cx = 50 + k * (width - 100) // 5
        d.ellipse((cx - 26, 70, cx + 26, 122), fill=(138, 180, 248) if k % 2 == 0 else (60, 64, 67))
    cards = [("Messages", "Camille: on se voit demain ?"), ("Calendar", "會議 15:00 - Room 3"), ("Updates", "3 apps updated")]
    y = 160
    for title, body in cards:
        d.rounded_rectangle((14, y, width - 14, y + 92), radius=18, fill=(48, 49, 52))
        d.text((32, y + 16), title, font=font(16), fill=(154, 160, 166))
        d.text((32, y + 46), body, font=font(19), fill=(232, 234, 237))
        y += 106
    d.rounded_rectangle((width // 2 - 30, height - 24, width // 2 + 30, height - 18), radius=3, fill=(154, 160, 166))
    return np.asarray(img)


class Screen:
    """Composes the frames of one scene: the bars are drawn once, the scroll region is a crop of the page."""

    def __init__(self, scene: Scene, width: int, height: int, page: np.ndarray):
        self.scene, self.width, self.height, self.page = scene, width, height, page
        b = scene.bars
        self.top = b.status + b.header
        self.bottom = height - b.input - b.nav  # exclusive
        self.region_height = self.bottom - self.top
        look = LOOKS[(scene.app, scene.theme)]
        light_icons = scene.app == "chat" or scene.theme == "dark"
        ink = (255, 255, 255) if light_icons else (60, 64, 67)
        self.status = [self._status(b.status, look["status"], ink, clock) for clock in ("09:41", "09:42")]
        self.header = self._header(b.header, look, scene.app)
        self.input = self._input(b.input, look, scene.app)
        self.nav = self._nav(b.nav, look["nav"], ink)
        self.overlays = [self._overlay(o) for o in scene.overlays]

    def _status(self, h, colour, ink, clock):
        img, d = _bar(self.width, h, colour)
        d.text((18, h // 2), clock, font=font(17), fill=ink, anchor="lm")
        x = self.width - 18
        d.rectangle((x - 26, h // 2 - 7, x, h // 2 + 7), outline=ink, width=2)  # battery
        d.rectangle((x - 23, h // 2 - 4, x - 8, h // 2 + 4), fill=ink)
        for k in range(4):  # signal bars
            d.rectangle((x - 70 + 7 * k, h // 2 + 6 - 3 * k, x - 66 + 7 * k, h // 2 + 7), fill=ink)
        d.ellipse((x - 100, h // 2 - 6, x - 88, h // 2 + 6), outline=ink, width=2)  # a notification icon
        return np.asarray(img)

    def _header(self, h, look, app):
        img, d = _bar(self.width, h, look["header"])
        if app == "chat":
            d.line((22, h // 2, 38, h // 2 - 12), fill=look["title"], width=3)
            d.line((22, h // 2, 38, h // 2 + 12), fill=look["title"], width=3)
            d.ellipse((52, h // 2 - 22, 96, h // 2 + 22), fill=(120, 144, 156))
            d.text((110, h // 2 - 12), "Camille 小陳", font=font(22), fill=look["title"], anchor="lm")
            d.text((110, h // 2 + 16), "online", font=font(14), fill=look["title"], anchor="lm")
        else:
            d.rounded_rectangle((16, h // 2 - 22, self.width - 16, h // 2 + 22), radius=22, fill=look["field"], outline=(200, 200, 200))
            d.text((40, h // 2), "example.org/notes/edge-inference", font=font(17), fill=look["title"], anchor="lm")
        return np.asarray(img)

    def _input(self, h, look, app):
        img, d = _bar(self.width, h, look["input_bg"])
        if app == "chat":
            d.rounded_rectangle((10, 14, self.width - 74, h - 14), radius=(h - 28) // 2, fill=look["field"])
            d.text((34, h // 2), "Message", font=font(19), fill=(134, 150, 160), anchor="lm")
            d.ellipse((self.width - 64, 14, self.width - 10, h - 14), fill=(0, 168, 132))
        else:
            for k, x in enumerate(range(40, self.width, self.width // 5)):
                d.rectangle((x - 12, h // 2 - 10, x + 12, h // 2 + 10), outline=look["title"], width=2)
        return np.asarray(img)

    def _nav(self, h, colour, ink):
        img, d = _bar(self.width, h, colour)
        cx, cy = self.width // 2, h // 2
        d.rectangle((cx - 120 - 9, cy - 9, cx - 120 + 9, cy + 9), outline=ink, width=2)
        d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), outline=ink, width=2)
        d.line((cx + 112, cy, cx + 128, cy - 9), fill=ink, width=2)
        d.line((cx + 112, cy, cx + 128, cy + 9), fill=ink, width=2)
        return np.asarray(img)

    def _overlay(self, o: Overlay):
        """A textured floating control: its pixels and its mask, at its fixed screen place."""
        img = Image.new("RGB", (o.w, o.h), (0, 0, 0))
        mask = Image.new("L", (o.w, o.h), 0)
        d, m = ImageDraw.Draw(img), ImageDraw.Draw(mask)
        if o.shape == "circle":
            d.ellipse((0, 0, o.w - 1, o.h - 1), fill=o.color)
            m.ellipse((0, 0, o.w - 1, o.h - 1), fill=255)
            d.polygon([(o.w * 0.38, o.h * 0.3), (o.w * 0.38, o.h * 0.7), (o.w * 0.72, o.h * 0.5)], fill=(255, 255, 255))
        else:
            d.rounded_rectangle((0, 0, o.w - 1, o.h - 1), radius=o.h // 2, fill=o.color)
            m.rounded_rectangle((0, 0, o.w - 1, o.h - 1), radius=o.h // 2, fill=255)
            d.text((o.w // 2, o.h // 2), "↓ 3", font=font(16), fill=(255, 255, 255), anchor="mm")
        return o, np.asarray(img), np.asarray(mask) > 127

    def region(self, y: int, blur_px: float) -> np.ndarray:
        """The scroll region showing page rows y .. y + region_height, smeared over blur_px rows when moving."""
        h = self.region_height
        if blur_px < 1.0:
            return self.page[y : y + h]
        n = int(min(9, max(2, round(blur_px) + 1)))
        offsets = np.round(np.linspace(-blur_px / 2, blur_px / 2, n)).astype(int)
        lo, hi = 0, self.page.shape[0] - h
        acc = np.zeros((h, self.width, 3), np.float32)
        for off in offsets:
            yy = int(min(max(y + off, lo), hi))
            acc += self.page[yy : yy + h]
        return (acc / n + 0.5).astype(np.uint8)

    def frame(self, y: int, clock: int = 0, blur_px: float = 0.0, overlays: bool = True) -> np.ndarray:
        b = self.scene.bars
        out = np.empty((self.height, self.width, 3), np.uint8)
        out[: b.status] = self.status[clock]
        out[b.status : self.top] = self.header
        out[self.top : self.bottom] = self.region(y, blur_px)
        out[self.bottom : self.bottom + b.input] = self.input
        out[self.bottom + b.input :] = self.nav
        if overlays:
            for o, pix, mask in self.overlays:
                patch = out[o.y : o.y + o.h, o.x : o.x + o.w]
                patch[mask] = pix[mask]
        return out
