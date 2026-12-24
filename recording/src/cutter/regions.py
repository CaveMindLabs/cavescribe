"""Fixed regions (step 3): the bars that stay still while the content scrolls (status bar, app header, input bar, navigation bar).

Per row, the activity is the absolute difference between consecutive
frames, taken over the pairs where the screen's middle moved. The median
over those pairs (not the mean) ignores a row that changed once, such as
the status bar's clock. The scrolling region runs from the first to the
last active row; above it is the fixed top, below it the fixed bottom.
Computed per segment: each app has its own bars.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    top: int  # first row of the scrolling region (analysis pixels)
    bottom: int  # one past its last row
    level: float  # the typical activity of a scrolling row (for the report)


def scrolling_region(grays: list[np.ndarray], min_pairs: int = 2) -> Region | None:
    """The scrolling region of a run of frames, or None when nothing moved (a still screen)."""
    if len(grays) < 2:
        return None
    h = grays[0].shape[0]
    rows = []
    for a, b in zip(grays, grays[1:]):
        d = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=1)
        if d[h // 4 : 3 * h // 4].mean() > 1.0:
            rows.append(d)
    if len(rows) < min_pairs:
        return None
    act = np.median(np.stack(rows), axis=0)
    act = np.convolve(act, np.ones(3) / 3, mode="same")
    level = float(np.median(act[int(h * 0.3) : int(h * 0.7)]))
    if level < 0.5:
        return None
    active = np.flatnonzero(act > max(0.5, 0.15 * level))
    top, bottom = int(active[0]), int(active[-1]) + 1
    if bottom - top < h // 4:
        return None
    return Region(top, bottom, round(level, 2))
