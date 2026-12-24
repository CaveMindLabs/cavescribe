"""Events and segments (step 7): a change that no vertical scroll explains (an app switch, a slide, a cut) separates segments.

Each pair of consecutive analysis frames is compared on the central band of
the screen (25 to 75 percent of its height, inside the scrolling region of
any app): unchanged, or explained by a vertical shift with a small
residual, means the same scene. The frames between two scenes are
transition frames and are dropped. A run shorter than
`min_segment_frames` is part of a transition. Two segments separated only
by a short glitch, whose ends still match as a scroll, are one segment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .decode import Sample
from .motion import Matcher
from .params import Params

MAX_GLITCH = 3  # dropped frames between two runs that still match: one segment


@dataclass
class Segment:
    samples: list[int] = field(default_factory=list)  # indices into the sample list, in time order


@dataclass
class Event:
    kind: str
    start: float  # seconds
    end: float
    frames_dropped: int


def _band(g: np.ndarray) -> np.ndarray:
    h = g.shape[0]
    return g[int(h * 0.25) : int(h * 0.75)]


def same_scene(a: np.ndarray, b: np.ndarray, m: Matcher, params: Params) -> bool:
    """The two frames show the same scene: unchanged, or a vertical scroll of it.

    Compared on smoothed bands (Gaussian, sigma 2.5): the smoothing makes
    motion blur and compression noise small while two different screens
    stay different (calibrated 2026-11-29 on the synthetic scenarios: scroll
    pairs at most 1.9 smoothed, flings explained by the shift).
    """
    A, B = _band(a), _band(b)
    if float(np.abs(A.astype(np.int16) - B.astype(np.int16)).mean()) < 1.0:
        return True
    A, B = cv2.GaussianBlur(A, (0, 0), 2.5), cv2.GaussianBlur(B, (0, 0), 2.5)
    return m.match(A, B, params.scene_residual).is_scroll(params.scene_residual)


STRIP = 0.05  # share of the height at the top and at the bottom: the phone's own bars
STRIP_STILL = 1.5  # a strip this unchanged (smoothed mean difference) counts as still
STRIP_CHANGE = 4.0  # a strip that was still and changes this much: a cover (the shade), a dialog, another app
STRIP_STABLE_PAIRS = 5  # how many still pairs make a strip "stable"


def _strip_change(a: np.ndarray, b: np.ndarray) -> float:
    """The larger change of the top and bottom strips at no shift (smoothed): the bars, which a scroll never moves."""
    h = a.shape[0]
    k = max(2, int(h * STRIP))
    out = 0.0
    for sa, sb in ((a[:k], b[:k]), (a[-k:], b[-k:])):
        sa, sb = cv2.GaussianBlur(sa, (0, 0), 1.5), cv2.GaussianBlur(sb, (0, 0), 1.5)
        out = max(out, float(np.abs(sa.astype(np.int16) - sb.astype(np.int16)).mean()))
    return out


def split(samples: list[Sample], params: Params) -> tuple[list[Segment], list[Event]]:
    """Segments and transition events.

    A pair of frames changes scene when the central band is not explained by
    a vertical scroll, or when a strip at the top or bottom of the screen,
    still for the last few pairs, changes (as built: a notification shade
    slides in gradually and its panel moves rigidly, which the band alone
    reads as a scroll; it covers the status bar first). Requiring the strip
    to have been still keeps the test harmless for apps whose top scrolls
    away with the content.
    """
    n = len(samples)
    if n == 0:
        return [], []
    band = _band(samples[0].gray)
    m = Matcher(*band.shape)
    runs, start, stable, covering = [], 0, 0, False
    for i in range(1, n):
        a, b = samples[i - 1].gray, samples[i].gray
        same = same_scene(a, b, m, params)
        strip = _strip_change(a, b)
        if strip < STRIP_STILL:
            stable += 1
            if stable >= 2:
                covering = False  # the bars are still again: the screen has settled
        else:
            # A stable strip that changes starts a cover; until the strip is
            # still again, every frame is a transition frame.
            if covering or (stable >= STRIP_STABLE_PAIRS and strip > STRIP_CHANGE):
                same, covering = False, True
            stable = 0
        if not same:
            runs.append(list(range(start, i)))
            start = i
    runs.append(list(range(start, n)))

    segments: list[Segment] = []
    for run in runs:
        if len(run) < params.min_segment_frames:
            continue
        if segments:
            prev = segments[-1]
            gap = run[0] - prev.samples[-1] - 1
            last = samples[prev.samples[-1]].gray
            if gap <= MAX_GLITCH and any(
                _strip_change(last, samples[j].gray) < STRIP_CHANGE and same_scene(last, samples[j].gray, m, params) for j in run[:3]
            ):
                prev.samples.extend(run)
                continue
        segments.append(Segment(list(run)))

    events: list[Event] = []
    kept = {i for s in segments for i in s.samples}
    i = 0
    while i < n:
        if i in kept:
            i += 1
            continue
        j = i
        while j < n and j not in kept:
            j += 1
        a = samples[i - 1].time if i > 0 else samples[i].time
        b = samples[j].time if j < n else samples[j - 1].time
        events.append(Event("transition", round(a, 3), round(b, 3), j - i))
        i = j
    return segments, events
