"""Scroll trajectories: the content offset over time, built from pauses, smooth scrolls and flings.

Offsets are in content pixels, positive when the content moves up on the
screen (reading down a chat). Pieces:
  {"pause": seconds}
  {"scroll": distance, "speed": px_per_s}  a finger scroll, ramped in and out (0.15 s)
  {"fling": v0, "tau": seconds}            a release at v0 px/s, decaying as exp(-t/tau)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

RAMP = 0.15  # seconds to reach a scroll's speed, and to stop
FLING_IN = 0.08  # seconds of finger drag before a fling's release
V_STOP = 20.0  # px/s: a fling has stopped below this speed


@dataclass(frozen=True)
class Piece:
    start: float
    duration: float
    kind: str
    params: tuple

    def offset(self, t: float) -> float:
        """Distance covered within this piece after t seconds (0 <= t <= duration)."""
        t = min(max(t, 0.0), self.duration)
        if self.kind == "pause":
            return 0.0
        if self.kind == "scroll":
            distance, v, r = self.params
            sign = 1.0 if distance >= 0 else -1.0
            T = self.duration
            if t < r:
                s = v * t * t / (2 * r)
            elif t <= T - r:
                s = v * r / 2 + v * (t - r)
            else:
                s = abs(distance) - v * (T - t) ** 2 / (2 * r)
            return sign * s
        v0, tau = self.params
        if t < FLING_IN:
            return v0 * t * t / (2 * FLING_IN)
        u = t - FLING_IN
        return v0 * FLING_IN / 2 + v0 * tau * (1 - math.exp(-u / tau))

    def velocity(self, t: float) -> float:
        t = min(max(t, 0.0), self.duration)
        if self.kind == "pause":
            return 0.0
        if self.kind == "scroll":
            distance, v, r = self.params
            sign = 1.0 if distance >= 0 else -1.0
            T = self.duration
            if t < r:
                return sign * v * t / r
            if t <= T - r:
                return sign * v
            return sign * v * (T - t) / r
        v0, tau = self.params
        if t < FLING_IN:
            return v0 * t / FLING_IN
        return v0 * math.exp(-(t - FLING_IN) / tau)


class Trajectory:
    def __init__(self, pieces: tuple[dict, ...]):
        self.pieces: list[Piece] = []
        t = 0.0
        for raw in pieces:
            if "pause" in raw:
                p = Piece(t, float(raw["pause"]), "pause", ())
            elif "scroll" in raw:
                d, v = float(raw["scroll"]), float(raw["speed"])
                r = min(RAMP, abs(d) / v / 2)
                p = Piece(t, abs(d) / v + r, "scroll", (d, v, r))
            elif "fling" in raw:
                v0, tau = float(raw["fling"]), float(raw.get("tau", 0.35))
                p = Piece(t, FLING_IN + tau * math.log(abs(v0) / V_STOP), "fling", (v0, tau))
            else:
                raise ValueError(f"unknown trajectory piece {raw}")
            self.pieces.append(p)
            t += p.duration
        self.duration = t
        self._base = []
        acc = 0.0
        for p in self.pieces:
            self._base.append(acc)
            acc += p.offset(p.duration)

    def _piece(self, t: float) -> int:
        for k, p in enumerate(self.pieces):
            if t < p.start + p.duration:
                return k
        return len(self.pieces) - 1

    def offset(self, t: float) -> float:
        if not self.pieces:
            return 0.0
        k = self._piece(t)
        return self._base[k] + self.pieces[k].offset(t - self.pieces[k].start)

    def velocity(self, t: float) -> float:
        if not self.pieces:
            return 0.0
        k = self._piece(t)
        return self.pieces[k].velocity(t - self.pieces[k].start)

    def span(self, step: float = 0.002) -> tuple[float, float]:
        """The lowest and highest offsets reached."""
        n = max(1, int(self.duration / step))
        values = [self.offset(i * step) for i in range(n + 1)]
        return min(values), max(values)
