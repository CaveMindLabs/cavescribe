"""Decode a recording with exact timestamps (step 1) into small grayscale analysis frames (step 2); grab full-resolution frames later.

Screen recordings are often variable frame rate, so every frame's time is
its presentation time from the container, never its index divided by a
rate. The analysis pass keeps only small grayscale frames; the frames that
become pages are decoded again at full resolution (`grab`), which keeps the
memory bounded for long 1080p recordings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np


@dataclass
class Sample:
    index: int  # the frame's position in decode order, over the whole stream
    time: float  # presentation time, seconds
    gray: np.ndarray = field(repr=False)  # analysis frame, uint8


@dataclass
class Info:
    width: int
    height: int
    duration: float
    frames_decoded: int
    frames_sampled: int
    codec: str
    analysis_height: int


def _time(frame: av.VideoFrame, i: int, rate: float) -> float:
    if frame.pts is not None and frame.time_base is not None:
        return float(frame.pts * frame.time_base)
    return i / rate if rate else float(i)


def sample(path: Path, fps: float, width: int) -> tuple[list[Sample], Info]:
    """The analysis frames: every frame at least 1/fps after the previous one kept (fps 0 keeps all)."""
    samples: list[Sample] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or 30)
        step = 1.0 / fps if fps > 0 else 0.0
        next_t = None
        n = 0
        W = H = Ha = 0
        last_t = 0.0
        for i, frame in enumerate(container.decode(stream)):
            n += 1
            t = _time(frame, i, rate)
            last_t = max(last_t, t)
            if next_t is not None and t < next_t - 1e-3:
                continue
            W, H = frame.width, frame.height
            Ha = int(round(H * width / W))
            gray = frame.reformat(width=width, height=Ha, format="gray", interpolation="AREA").to_ndarray()
            samples.append(Sample(i, t, gray))
            next_t = t + step
        codec = stream.codec_context.name
    duration = last_t + (1.0 / rate if rate else 0.0)
    return samples, Info(W, H, round(duration, 3), n, len(samples), codec, Ha)


def grab(path: Path, indices: set[int]) -> dict[int, np.ndarray]:
    """Full-resolution RGB frames for the given decode-order indices."""
    out: dict[int, np.ndarray] = {}
    if not indices:
        return out
    last = max(indices)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i in indices:
                out[i] = frame.to_ndarray(format="rgb24")
            if i >= last:
                break
    return out
