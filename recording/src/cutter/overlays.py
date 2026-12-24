"""Overlays on the content (step 11): small areas that stay still on the screen while the content scrolls beneath them.

Found per segment on the analysis crops: over the pairs that moved at least
3 pixels, a block (8 x 8) that is textured, unchanged at its place, and NOT
explained by the content's shift is static over moving content. A block
static in at least 80 percent of those pairs belongs to an overlay; the
blocks are grouped into boxes. `fill` repaints a box on a page from another
frame where the same content was visible elsewhere on the screen (the
content scrolls, so what the overlay hides at one moment is seen at
another, shifted).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BLOCK = 8


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int  # screen pixels, end exclusive

    def scaled(self, s: float, dy: int = 0) -> "Box":
        return Box(int(np.floor(self.x0 * s)), int(np.floor((self.y0 + dy) * s)), int(np.ceil(self.x1 * s)), int(np.ceil((self.y1 + dy) * s)))


def _blocks(img: np.ndarray, fn) -> np.ndarray:
    h, w = img.shape
    nby, nbx = h // BLOCK, w // BLOCK
    v = img[: nby * BLOCK, : nbx * BLOCK].reshape(nby, BLOCK, nbx, BLOCK)
    return fn(v, axis=(1, 3))


def detect(crops: list[np.ndarray], pos: np.ndarray, min_pairs: int = 6) -> list[Box]:
    """Overlay boxes in crop coordinates (analysis pixels), largest first."""
    n = len(crops)
    if n < 2:
        return []
    h, w = crops[0].shape
    nby, nbx = h // BLOCK, w // BLOCK
    static = np.zeros((nby, nbx))
    count = 0
    for i in range(1, n):
        k = int(round(pos[i] - pos[i - 1]))
        if abs(k) < 3 or abs(k) > h // 2:
            continue
        a, b = crops[i - 1].astype(np.int16), crops[i].astype(np.int16)
        d0 = _blocks(np.abs(b - a), np.mean)
        tex = _blocks(b, np.std)
        shifted = np.full((h, w), 255, np.int16)  # b against the content's shift
        if k > 0:
            shifted[: h - k] = np.abs(b[: h - k] - a[k:])
        else:
            shifted[-k:] = np.abs(b[-k:] - a[: h + k])
        ds = _blocks(shifted, np.mean)
        static += (d0 < 4) & (tex > 8) & (ds > d0 + 4)
        count += 1
    if count < min_pairs:
        return []
    # The first and last block rows straddle the region's edges, where a
    # still bar meets moving content: they would look like overlays.
    static[0, :] = 0
    static[-1, :] = 0
    mask = ((static / count) >= 0.8).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for c in range(1, num):
        x, y, bw, bh, area = stats[c]
        if area < 2:
            continue
        # Only an overlay's textured edge is seen (its flat inside is not):
        # two blocks of margin on every side. Repainting a little too much
        # costs nothing, the source shows the same content there.
        boxes.append(Box(max(0, (x - 2) * BLOCK), max(0, (y - 2) * BLOCK), min(w, (x + bw + 2) * BLOCK), min(h, (y + bh + 2) * BLOCK)))
    return sorted(boxes, key=lambda b: -(b.x1 - b.x0) * (b.y1 - b.y0))


def source_for(box: Box, page_pos: float, top: int, bottom: int, candidates: list[tuple[int, float, int]], margin: int = 8) -> tuple[int, float] | None:
    """A frame (its key and position) where the content under the box shows outside the box.

    `candidates` are (key, position, rank), rank 0 for the best frames
    (settled and sharp) and higher for worse ones; the lowest rank wins,
    then the nearest in content. `box` and `top`/`bottom` are
    full-resolution screen rows; positions are full pixels. In the source
    frame the content moves by d = page_pos - source_pos rows: the box's
    content shows at rows y0 + d .. y1 + d, which must lie inside the
    scrolling region and clear of the box itself.
    """
    best, best_key = None, None
    for key, sp, rank in candidates:
        d = page_pos - sp
        y0, y1 = box.y0 + d, box.y1 + d
        if y0 < top or y1 > bottom:
            continue
        if not (y1 <= box.y0 - margin or y0 >= box.y1 + margin):
            continue
        k = (rank, round(abs(d)), key)
        if best_key is None or k < best_key:
            best, best_key = (key, sp), k
    return best


def fill(page: np.ndarray, source: np.ndarray, box: Box, d: float, search: int = 4) -> tuple[np.ndarray, int]:
    """Repaint box on page from source shifted by d rows, aligned on the rows just above and below the box."""
    out = page.copy()
    g_page = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY).astype(np.int16)
    g_src = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.int16)
    h = page.shape[0]
    band = 12
    rows = [r for r in list(range(box.y0 - band, box.y0)) + list(range(box.y1, box.y1 + band)) if 0 <= r < h]
    best_k, best_err = int(round(d)), np.inf
    for k in range(int(round(d)) - search, int(round(d)) + search + 1):
        rr = [r for r in rows if 0 <= r + k < h]
        if not rr:
            continue
        err = float(np.abs(g_page[rr, box.x0 : box.x1] - g_src[[r + k for r in rr], box.x0 : box.x1]).mean())
        if err < best_err:
            best_k, best_err = k, err
    y0, y1 = box.y0 + best_k, box.y1 + best_k
    if 0 <= y0 and y1 <= h:
        out[box.y0 : box.y1, box.x0 : box.x1] = source[y0:y1, box.x0 : box.x1]
    return out, best_k
