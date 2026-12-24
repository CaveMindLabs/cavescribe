"""Vertical motion between frames (step 4) and content positions (step 5).

The shift between two crops of the scrolling region is measured by phase
correlation (OpenCV), then refined on the residual: the mean absolute
difference left after shifting by an integer near it, with a parabola for
the sub-pixel part. A pure scroll leaves almost nothing; a large residual
means "not a scroll". When phase correlation cannot see the shift (too
large, too little texture), a search over row profiles takes over.

Convention: a positive shift means the content moved UP on the screen (the
reader went down the page): frame b's row r shows what frame a showed at
row r + s.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Match:
    shift: float  # content shift, analysis pixels (positive: content moved up)
    residual: float  # mean absolute difference after the shift (0-255)
    dx: float  # horizontal shift found by phase correlation (a scroll has none)
    zero: float  # mean absolute difference with no shift at all

    def is_scroll(self, max_residual: float) -> bool:
        """A vertical scroll explains the change: no horizontal motion, and a small residual, or one the shift at least halved.

        The ratio keeps a motion-blurred frame (a fling) in its scene: its
        residual is not small, but the shift still explains most of the
        change, which no shift does between two different screens.
        """
        if abs(self.dx) > 1.5:
            return False
        return self.residual <= max_residual or self.residual <= 0.5 * self.zero


def residual(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Mean absolute difference between b and a shifted by k rows (b[r] vs a[r + k]) over their overlap."""
    h = a.shape[0]
    if abs(k) >= h - 4:
        return 255.0
    if k >= 0:
        d = np.abs(a[k:].astype(np.int16) - b[: h - k].astype(np.int16))
    else:
        d = np.abs(a[: h + k].astype(np.int16) - b[-k:].astype(np.int16))
    return float(d.mean())


def _refine(a: np.ndarray, b: np.ndarray, guess: float, radius: int = 2) -> tuple[float, float]:
    """The integer shift with the least residual near guess, with a parabolic sub-pixel step."""
    centre = int(round(guess))
    ks = range(centre - radius, centre + radius + 1)
    res = {k: residual(a, b, k) for k in ks}
    k0 = min(res, key=lambda k: (res[k], abs(k - guess)))
    r0 = res[k0]
    rm = res.get(k0 - 1, residual(a, b, k0 - 1))
    rp = res.get(k0 + 1, residual(a, b, k0 + 1))
    denom = rm - 2 * r0 + rp
    delta = 0.5 * (rm - rp) / denom if denom > 1e-9 else 0.0
    return k0 + float(np.clip(delta, -0.5, 0.5)), r0


def _profiles(img: np.ndarray, groups: int = 8) -> np.ndarray:
    """Row profiles: the mean of each row over `groups` vertical strips (h x groups)."""
    h, w = img.shape
    strips = np.array_split(img.astype(np.float32), groups, axis=1)
    return np.stack([s.mean(axis=1) for s in strips], axis=1)


def _profile_search(a: np.ndarray, b: np.ndarray, min_overlap: float = 0.3) -> float:
    """The shift that best aligns the row profiles, over every shift leaving min_overlap of the height."""
    pa, pb = _profiles(a), _profiles(b)
    h = a.shape[0]
    limit = int(h * (1 - min_overlap))
    best, best_k = np.inf, 0
    for k in range(-limit, limit + 1):
        if k >= 0:
            d = np.abs(pa[k:] - pb[: h - k]).mean()
        else:
            d = np.abs(pa[: h + k] - pb[-k:]).mean()
        if d < best:
            best, best_k = d, k
    return float(best_k)


class Matcher:
    """Measures shifts between crops of one fixed size (one scrolling region)."""

    def __init__(self, height: int, width: int):
        self.window = cv2.createHanningWindow((width, height), cv2.CV_32F)

    def match(self, a: np.ndarray, b: np.ndarray, max_residual: float) -> Match:
        (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), self.window)
        guess = -dy  # phaseCorrelate reports how b is displaced from a; content moving up is negative dy
        shift, res = _refine(a, b, guess)
        zero = residual(a, b, 0)
        if res > max_residual or abs(dx) > 1.5:
            alt = _profile_search(a, b)
            s2, r2 = _refine(a, b, alt)
            if r2 < res:
                return Match(s2, r2, 0.0, zero)
        return Match(shift, res, float(dx), zero)


def track(crops: list[np.ndarray], max_residual: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Content positions of a run of crops (the first at 0), with each frame's residual and an ok flag.

    Each frame is matched against a keyframe rather than its predecessor,
    so the small errors of each measure do not pile up frame after frame;
    the keyframe moves on once the content has travelled a quarter of the
    region (or when a match against it fails).
    """
    n = len(crops)
    pos = np.zeros(n)
    res = np.zeros(n)
    ok = np.ones(n, dtype=bool)
    if n == 0:
        return pos, res, ok
    h, w = crops[0].shape
    m = Matcher(h, w)
    key = 0
    for i in range(1, n):
        mk = m.match(crops[key], crops[i], max_residual)
        if mk.is_scroll(max_residual) and abs(mk.shift) < 0.7 * h:
            pos[i], res[i] = pos[key] + mk.shift, mk.residual
        else:
            mp = m.match(crops[i - 1], crops[i], max_residual)
            if mp.is_scroll(max_residual):
                pos[i], res[i] = pos[i - 1] + mp.shift, mp.residual
            else:
                pos[i], res[i], ok[i] = pos[i - 1], mp.residual, False
            key = i
            continue
        if abs(pos[i] - pos[key]) > 0.25 * h:
            key = i
    return pos, res, ok
