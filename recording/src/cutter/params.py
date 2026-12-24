"""The cutter's parameters and their defaults, all adjustable."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Params:
    fps: float = 15.0  # frames sampled per second (0 = every frame)
    analysis_width: int = 360  # analysis frames are grayscale at this width
    overlap: float = 0.12  # target overlap between consecutive pages, share of the scroll region's height
    overlap_min: float = 0.08
    overlap_max: float = 0.20
    settle_px: float = 1.5  # a frame is settled when its neighbours moved less than this (analysis pixels)
    order: str = "content"  # "content" (top to bottom) or "time"
    crop_status_bar: bool = False
    remove_overlays: bool = False
    # Segments: a change no vertical scroll explains starts a transition;
    # a segment needs this many consecutive explained frames.
    min_segment_frames: int = 3
    scroll_residual: float = 7.0  # tracking: mean absolute difference (0-255) left after the best shift, above which (unless the shift halved it) a change is "not a scroll"
    scene_residual: float = 4.0  # segments: the same on smoothed bands (sigma 2.5)

    def as_dict(self) -> dict:
        return asdict(self)
