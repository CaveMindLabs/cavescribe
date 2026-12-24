"""A page as a phone would photograph it (on a table, at an angle, in uneven light, a little soft), or
as a scanner would give it."""

import random

import numpy as np
from PIL import Image, ImageFilter

LONG_SIDE = 1280
TABLES = [(118, 84, 58), (160, 122, 88), (92, 92, 98), (200, 198, 190), (58, 60, 66), (230, 224, 212), (140, 150, 160)]


def coefficients(source: list, target: list) -> list:
    """PIL's perspective transform maps each output point back to its input point: these solve it."""
    rows = []
    for (x, y), (u, v) in zip(target, source):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    return np.linalg.solve(np.array(rows, dtype=float), np.array(source, dtype=float).reshape(8)).tolist()


def table(width: int, height: int, rng: random.Random) -> Image.Image:
    base = np.array(rng.choice(TABLES), dtype=np.float32)
    noise = np.random.default_rng(rng.randrange(2**31))
    grain = noise.normal(0, rng.uniform(3, 10), (height, 1, 1)) + noise.normal(0, 3, (height, width, 1))
    arr = np.clip(base + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(np.broadcast_to(arr, (height, width, 3)).copy())


def photograph(page: Image.Image, rng: random.Random) -> Image.Image:
    w, h = page.size
    W, H = int(w * 1.3), int(h * 1.22)
    canvas = table(W, H, rng)
    scale = rng.uniform(0.80, 0.94)
    cx, cy = W / 2 + rng.uniform(-0.04, 0.04) * W, H / 2 + rng.uniform(-0.03, 0.03) * H
    hw, hh = w * scale / 2, h * scale / 2
    angle = np.radians(rng.uniform(-4, 4))
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        x, y = sx * hw + rng.uniform(-0.04, 0.04) * w * scale, sy * hh + rng.uniform(-0.03, 0.03) * h * scale
        corners.append((cx + x * np.cos(angle) - y * np.sin(angle), cy + x * np.sin(angle) + y * np.cos(angle)))
    coeffs = coefficients([(0, 0), (w, 0), (w, h), (0, h)], corners)
    warped = page.transform((W, H), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    mask = Image.new("L", (w, h), 255).transform((W, H), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    canvas.paste(warped, (0, 0), mask)
    arr = np.asarray(canvas).astype(np.float32)
    gx = np.linspace(rng.uniform(0.72, 1.02), rng.uniform(0.85, 1.1), W, dtype=np.float32)
    gy = np.linspace(rng.uniform(0.75, 1.05), rng.uniform(0.85, 1.1), H, dtype=np.float32)
    arr *= np.outer(gy, gx)[..., None]
    if rng.random() < 0.4:  # the shadow of a hand or a phone across a corner
        yy, xx = np.mgrid[0:H, 0:W]
        a, b = rng.uniform(-1, 1), rng.uniform(0.2, 0.8) * H
        arr *= np.where(yy > a * xx + b, rng.uniform(0.6, 0.85), 1.0).astype(np.float32)[..., None]
    arr += np.random.default_rng(rng.randrange(2**31)).normal(0, rng.uniform(1, 6), arr.shape).astype(np.float32)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.3)))
    xs, ys = [p[0] for p in corners], [p[1] for p in corners]
    box = (max(0, min(xs) - rng.uniform(15, 110)), max(0, min(ys) - rng.uniform(15, 110)),
           min(W, max(xs) + rng.uniform(15, 110)), min(H, max(ys) + rng.uniform(15, 110)))
    image = image.crop(tuple(round(v) for v in box))
    image.thumbnail((LONG_SIDE, LONG_SIDE), Image.LANCZOS)
    return image


def scan(page: Image.Image, rng: random.Random) -> Image.Image:
    image = page.rotate(rng.uniform(-1, 1), resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    arr = np.asarray(image).astype(np.float32)
    arr += np.random.default_rng(rng.randrange(2**31)).normal(0, rng.uniform(0.5, 3), arr.shape).astype(np.float32)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    image.thumbnail((LONG_SIDE, LONG_SIDE), Image.LANCZOS)
    return image
