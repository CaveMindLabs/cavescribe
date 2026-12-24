"""Settled and sharp frames (step 6) and the pages of a segment (step 8).

The visited content of a segment, from its lowest position to its highest
plus one region height H, is tiled by pages of height H. Consecutive pages
are between prev + H (1 - overlap_max) and prev + H (1 - overlap_min)
apart; the first page is at the top of the visited content, the last at
its bottom (a larger overlap allowed there).

Not a greedy choice: the
pages are a shortest path over the candidate frames (dynamic
programming), each page costing PAGE, plus MOVING if it is not settled,
plus BLURRED if it is not sharp, plus the distance of its overlap from the
target. Greedy from the top could only take the frames that happened to
lie in each window: on the slow synthetic chat (a pause every 1,500
pixels, a window every 806) it took moving frames for 5 of 7 pages; the
path lands on the pauses whenever the bounds allow it. When no frame lies
in the window, the frame nearest the target within prev + H is taken
(flagged, no gap); with none at all (a fling jumped past), the next frame
after the hole is taken and the hole is reported as a GAP. Content
scrolled over several times is covered once, because pages tile
positions, not time. Ties are broken by position and frame index, so the
same input always gives the same pages.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import cv2
import numpy as np

from .params import Params

SHARP = 0.75  # sharpness relative to the segment's sharpest, above which a frame counts as sharp

# Costs of the path (a page is worth more than any preference, so the
# count stays near the minimum the bounds allow).
PAGE = 10.0
MOVING = 6.0
BLURRED = 3.0
DEVIATION = 10.0  # per unit of overlap away from the target (0.08 away costs 0.8)
LAST_ABOVE_MAX = 1.0
OUT_OF_BOUNDS = 20.0
GAP = 1000.0


@dataclass
class Choice:
    local: int  # index within the segment's frames
    flags: list[str] = field(default_factory=list)


@dataclass
class Gap:
    start: float  # content position (full pixels) where the missing content starts
    end: float  # where the next page starts


def settled(pos: np.ndarray, ok: np.ndarray, settle_px: float) -> np.ndarray:
    """A frame is settled when it and its neighbours moved less than settle_px (analysis pixels)."""
    n = len(pos)
    d = np.abs(np.diff(pos)) if n > 1 else np.zeros(0)
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        left = d[i - 1] if i > 0 else 0.0
        right = d[i] if i < n - 1 else 0.0
        out[i] = ok[i] and left < settle_px and right < settle_px
    return out


def sharpness(crops: list[np.ndarray]) -> np.ndarray:
    """The variance of the Laplacian of each crop (blurred frames score low)."""
    return np.array([cv2.Laplacian(c, cv2.CV_64F).var() for c in crops])


def local_sharpness(pos: np.ndarray, sharp: np.ndarray, ok: np.ndarray, H: float) -> np.ndarray:
    """Each frame's sharpness relative to the sharpest frame showing nearly the same content (within H / 10).

    The Laplacian's variance also depends on what is in view (a screen of
    text scores higher than a screen of photos), so a frame is only
    compared with frames at nearly the same position.
    """
    rel = np.zeros(len(pos))
    good = np.flatnonzero(ok)
    for i in range(len(pos)):
        near = good[np.abs(pos[good] - pos[i]) <= H / 10]
        top = float(sharp[near].max()) if len(near) else float(sharp[i])
        rel[i] = sharp[i] / max(top, 1e-9)
    return rel


def choose(pos: np.ndarray, H: float, still: np.ndarray, sharp: np.ndarray, ok: np.ndarray, p: Params) -> tuple[list[Choice], list[Gap]]:
    """The pages of one segment (positions in full pixels), in content order, and the gaps."""
    idx = [i for i in range(len(pos)) if ok[i]]
    if not idx:
        return [], []
    rel = local_sharpness(pos, sharp, ok, H)
    lo = min(pos[i] for i in idx)
    hi = max(pos[i] for i in idx)
    eps = max(1.0, 0.01 * H)

    def klass(i: int) -> int:
        return (0 if still[i] else 2) + (0 if rel[i] >= SHARP else 1)

    def best(cands: list[int], target: float) -> int:
        return min(cands, key=lambda i: (klass(i), round(abs(pos[i] - target)), -round(float(rel[i]), 2), i))

    def flags_for(i: int) -> list[str]:
        f = []
        if not still[i]:
            f.append("moving")
        if rel[i] < SHARP:
            f.append("blurred")
        return f

    # One node per position (rounded to a pixel): the best frame there.
    best_at: dict[int, int] = {}
    for i in idx:
        x = int(round(pos[i]))
        cur = best_at.get(x)
        if cur is None or (klass(i), -round(float(rel[i]), 2), i) < (klass(cur), -round(float(rel[cur]), 2), cur):
            best_at[x] = i
    xs = sorted(best_at)
    nodes = [best_at[x] for x in xs]
    m = len(xs)

    def page_cost(k: int) -> float:
        i = nodes[k]
        return PAGE + (0.0 if still[i] else MOVING) + (0.0 if rel[i] >= SHARP else BLURRED)

    INF = float("inf")
    cost = [INF] * m
    back = [-1] * m
    edge_flags: list[list[str]] = [[] for _ in range(m)]
    # The first page sits on the top of the visited content and the last on
    # its bottom, exactly (positions are rounded to a pixel): a page a few
    # pixels short would leave those rows unseen.
    top_edge, bottom_edge = int(round(lo)), int(round(hi))
    for k in range(m):
        if xs[k] <= top_edge:
            cost[k] = page_cost(k)

    target_step = H * (1 - p.overlap)
    for j in range(m):
        if cost[j] == INF or xs[j] >= bottom_edge:
            continue
        x = xs[j]
        wlo, whi = x + H * (1 - p.overlap_max), x + H * (1 - p.overlap_min)
        edges: list[tuple[int, float, list[str]]] = []
        for k in range(bisect.bisect_left(xs, wlo), bisect.bisect_right(xs, whi)):
            edges.append((k, DEVIATION * abs((xs[k] - x) - target_step) / H, []))
        if bottom_edge <= whi:
            for k in range(bisect.bisect_left(xs, bottom_edge), m):
                if xs[k] > x and xs[k] < wlo:
                    edges.append((k, LAST_ABOVE_MAX, ["last page (larger overlap)"]))
        if not edges:
            within = range(bisect.bisect_right(xs, x + eps), bisect.bisect_right(xs, x + H))
            if len(within):
                k = min(within, key=lambda k: (round(abs(xs[k] - x - target_step)), klass(nodes[k]), nodes[k]))
                edges.append((k, OUT_OF_BOUNDS, ["overlap outside its bounds"]))
            else:
                k = bisect.bisect_right(xs, x + H)
                if k < m:
                    edges.append((k, GAP, ["after a gap"]))
        for k, pen, fl in edges:
            c = cost[j] + page_cost(k) + pen
            if c < cost[k] - 1e-9:
                cost[k], back[k], edge_flags[k] = c, j, fl

    ends = [k for k in range(m) if xs[k] >= bottom_edge and cost[k] < INF]
    if not ends:
        return [], []
    k = min(ends, key=lambda k: (round(cost[k], 6), nodes[k]))
    path = []
    while k != -1:
        path.append(k)
        k = back[k]
    path.reverse()

    pages, gaps = [], []
    for n, k in enumerate(path):
        fl = flags_for(nodes[k]) + edge_flags[k]
        if "after a gap" in edge_flags[k]:
            gaps.append(Gap(round(xs[path[n - 1]] + H, 1), round(float(xs[k]), 1)))
        pages.append(Choice(nodes[k], fl))
    return pages, gaps
