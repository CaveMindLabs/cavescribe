"""The same content met again: segments that show one content are linked into one content group (step 7, as built).

After a notification shade, a dialog or a visit to another app, the screen
comes back to the same chat: a new segment, whose positions start at zero
again. Paged on its own, its content would be paged twice ("nothing
repeated" broken). A later segment with the same layout (the same
scrolling region within 4 pixels) is matched against the earlier group's
frames with the motion measure; a match with a small raw residual places
its positions in the group's coordinate, and the group's pages tile both
parts once. A still screen between two parts of one group (the shade held
open, a dialog) is an interruption: left out of the pages, reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .motion import Matcher

SAME_LAYOUT_PX = 4  # analysis pixels: two regions this close are one layout


@dataclass
class Part:
    """One segment's tracked frames."""

    samples: list[int]  # indices into the sample list
    grays: list[np.ndarray] = field(repr=False)  # whole analysis frames
    pos: np.ndarray  # analysis pixels, the segment's own coordinate
    ok: np.ndarray
    top: int  # analysis rows of its scrolling region
    bottom: int


@dataclass
class Group:
    parts: list[int]  # indices of the parts (segments) in this group
    offsets: list[float]  # each part's offset into the group's coordinate (analysis pixels)


def _match_ok(m, max_residual: float) -> bool:
    """A content match, not a mere resemblance: small residual, and the shift explains the difference (or nothing differed)."""
    if abs(m.dx) > 1.5 or m.residual > max_residual:
        return False
    return m.residual <= 0.4 * m.zero or m.zero <= max_residual


def _probe(part: Part) -> list[int]:
    """Up to three frames of a part to look for in earlier content: its first, middle and last good frames."""
    good = [i for i in range(len(part.samples)) if part.ok[i]]
    if not good:
        return []
    picks = [good[0], good[len(good) // 2], good[-1]]
    return sorted(set(picks))


def offset_into(earlier: list[tuple[Part, float]], part: Part, top: int, bottom: int, max_residual: float) -> float | None:
    """Where `part` lies in the coordinate of the earlier parts (each with its offset), or None if its content is not theirs.

    Both frames are cut to the group's region (rows top to bottom): two
    parts of one layout may differ by a row or two in their own regions.
    """
    h, w = bottom - top, part.grays[0].shape[1]
    m = Matcher(h, w)
    for b in _probe(part):
        crop_b = part.grays[b][top:bottom]
        for other, off in earlier:
            for a in range(0, len(other.samples), 2):
                if not other.ok[a]:
                    continue
                r = m.match(other.grays[a][top:bottom], crop_b, max_residual)
                if abs(r.shift) < 0.7 * h and _match_ok(r, max_residual):
                    return float(off + other.pos[a] + r.shift - part.pos[b])
    return None


def group(parts: list[Part | None], max_residual: float) -> tuple[list[Group], list[int | None]]:
    """Content groups over the parts (None for a still segment), and each segment's group index (None when still)."""
    groups: list[Group] = []
    of: list[int | None] = []
    for j, part in enumerate(parts):
        if part is None:
            of.append(None)
            continue
        placed = None
        for g, grp in enumerate(groups):
            first = parts[grp.parts[0]]
            if abs(first.top - part.top) > SAME_LAYOUT_PX or abs(first.bottom - part.bottom) > SAME_LAYOUT_PX:
                continue
            if first.grays[0].shape != part.grays[0].shape:
                continue
            off = offset_into([(parts[k], o) for k, o in zip(grp.parts, grp.offsets)], part, first.top, first.bottom, max_residual)
            if off is not None:
                grp.parts.append(j)
                grp.offsets.append(off)
                placed = g
                break
        if placed is None:
            groups.append(Group([j], [0.0]))
            placed = len(groups) - 1
        of.append(placed)
    return groups, of


def interruptions(of: list[int | None]) -> list[int]:
    """Still segments between two parts of one group: the shade held open, a dialog."""
    out = []
    for i, g in enumerate(of):
        if g is not None:
            continue
        before = next((of[k] for k in range(i - 1, -1, -1) if of[k] is not None), None)
        after = next((of[k] for k in range(i + 1, len(of)) if of[k] is not None), None)
        if before is not None and before == after:
            out.append(i)
    return out
