"""Render a scenario's frames, encode them as an H.264 MP4 (as a phone's recorder does), and return the truth."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from .page import render
from .scenario import Scenario
from .screen import Screen, shade_panel
from .trajectory import Trajectory

MS = Fraction(1, 1000)
VFR_KEEPALIVE = 0.5  # seconds: a variable-frame-rate recorder still writes a frame this often


@dataclass
class Recording:
    path: Path
    truth: dict
    pages: list[np.ndarray]  # each scene's content page, without overlays
    screens: list[Screen]


def _ease(p: float) -> float:
    return p * p * (3 - 2 * p)


class _Encoder:
    def __init__(self, path: Path, scenario: Scenario):
        self.container = av.open(str(path), mode="w")
        s = self.container.add_stream("libx264", rate=int(round(scenario.fps)))
        s.width, s.height, s.pix_fmt = scenario.width, scenario.height, "yuv420p"
        s.codec_context.time_base = MS
        s.codec_context.thread_count = 1  # one thread: the same bytes on every run
        s.codec_context.options = {"crf": str(scenario.crf), "preset": "veryfast"}
        self.stream = s

    def add(self, rgb: np.ndarray, t: float) -> None:
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts, frame.time_base = int(round(t * 1000)), MS
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def record(scenario: Scenario, out_dir: Path) -> Recording:
    """Write <out_dir>/<name>.mp4 and <name>.truth.json; return the recording with its truth."""
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = scenario.width, scenario.height

    trajectories = [Trajectory(scene.trajectory) for scene in scenario.scenes]
    # The range each page must hold, relative to its first scene's start: a
    # scene that continues an earlier one adds its own range from where that
    # one ended.
    ranges = {k: list(t.span()) for k, t in enumerate(trajectories)}
    for k, scene in enumerate(scenario.scenes):
        if scene.continues is not None:
            base = scene.continues
            if scenario.scenes[base].start != "top" or base >= k:
                raise ValueError(f"{scenario.name}: scene {k} must continue an earlier scene that starts at the top")
            end = trajectories[base].offset(trajectories[base].duration)
            lo, hi = trajectories[k].span()
            ranges[base] = [min(ranges[base][0], end + lo), max(ranges[base][1], end + hi)]

    screens, starts = [], []
    for k, scene in enumerate(scenario.scenes):
        b = scene.bars
        region = H - b.status - b.header - b.input - b.nav
        if scene.continues is not None:
            base = scene.continues
            screens.append(Screen(scene, W, H, screens[base].page))
            starts.append(starts[base] + trajectories[base].offset(trajectories[base].duration))
            continue
        lo, hi = ranges[k]
        page = render(scene.app, W, int(hi - lo) + region + 320, scene.seed, scene.theme)
        starts.append(-lo if scene.start == "top" else page.shape[0] - region - hi)
        screens.append(Screen(scene, W, H, page))
    shade = shade_panel(W, H) if any(s.shade for s in scenario.scenes) else None

    def shade_cover(scene, u: float) -> float:
        """How much of the screen the shade covers at scene time u (0 to 1)."""
        s = scene.shade
        if not s:
            return 0.0
        a, dn, hold, up = s["at"], s["down"], s["hold"], s["up"]
        if u < a or u >= a + dn + hold + up:
            return 0.0
        if u < a + dn:
            return _ease((u - a) / dn)
        if u < a + dn + hold:
            return 1.0
        return 1.0 - _ease((u - a - dn - hold) / up)

    # The timeline: scene 0, transition 0, scene 1, ...
    spans, t = [], 0.0
    for k, traj in enumerate(trajectories):
        spans.append(("scene", k, t, t + traj.duration))
        t += traj.duration
        if k < len(scenario.transitions):
            tr = scenario.transitions[k]
            if tr.kind == "slide" and tr.duration > 0:
                spans.append(("slide", k, t, t + tr.duration))
                t += tr.duration
    total = t

    def on_screen(tt: float):
        for kind, k, a, b in spans:
            if tt < b or (kind, k, a, b) == spans[-1]:
                u = tt - a
                if kind == "scene":
                    traj = trajectories[k]
                    y = int(round(starts[k] + traj.offset(u)))
                    blur = abs(traj.velocity(u)) * scenario.blur / scenario.fps
                    return ("scene", k, y, blur, shade_cover(scenario.scenes[k], u))
                return ("slide", k, _ease(min(1.0, u / (b - a))), 0.0, 0.0)
        raise AssertionError("time outside the timeline")

    path = out_dir / f"{scenario.name}.mp4"
    enc = _Encoder(path, scenario)
    frames, last_key, last_t = [], None, -1.0
    n = int(np.floor(total * scenario.fps)) + 1
    for i in range(n):
        tt = i / scenario.fps
        clock = 1 if scenario.clock_change_at is not None and tt >= scenario.clock_change_at else 0
        kind, k, a, blur, cover = on_screen(tt)
        key = (kind, k, a, clock, round(cover, 3))
        if scenario.vfr and kind == "scene" and key == last_key and tt - last_t < VFR_KEEPALIVE:
            continue  # nothing changed on screen: a variable-frame-rate recorder writes no frame
        if kind == "scene" and cover > 0:
            rgb = screens[k].frame(a, clock, blur)
            rows = int(round(cover * H))
            if rows:
                rgb[:rows] = shade[H - rows :]
            frames.append({"i": len(frames), "t": round(tt, 4), "scene": None, "y": None, "event": "shade"})
        elif kind == "scene":
            rgb = screens[k].frame(a, clock, blur)
            frames.append({"i": len(frames), "t": round(tt, 4), "scene": k, "y": a})
        else:
            out_screen, in_screen = screens[k], screens[k + 1]
            outgoing = out_screen.frame(int(round(starts[k] + trajectories[k].offset(trajectories[k].duration))), clock)
            incoming = in_screen.frame(int(round(starts[k + 1])), clock)
            shift = int(round(a * W))
            rgb = np.concatenate([outgoing[:, shift:], incoming[:, :shift]], axis=1)
            frames.append({"i": len(frames), "t": round(tt, 4), "scene": None, "y": None})
        enc.add(rgb, tt)
        last_key, last_t = key, tt
    enc.close()

    scenes = []
    for k, (scene, screen) in enumerate(zip(scenario.scenes, screens)):
        ys = [f["y"] for f in frames if f["scene"] == k]
        times = [f["t"] for f in frames if f["scene"] == k]
        scenes.append({
            "app": scene.app,
            "theme": scene.theme,
            "continues": scene.continues,
            "fixed_top": screen.top,
            "fixed_bottom": H - screen.bottom,
            "region": [screen.top, screen.bottom],
            "page_height": int(screen.page.shape[0]),
            "visited": [min(ys), max(ys)],
            "start_s": min(times),
            "end_s": max(times),
            "overlays": [{"x": o.x, "y": o.y, "w": o.w, "h": o.h} for o in scene.overlays],
        })
    truth = {
        "scenario": scenario.name,
        "width": W,
        "height": H,
        "fps": scenario.fps,
        "vfr": scenario.vfr,
        "duration_s": round(total, 4),
        "scenes": scenes,
        "frames": frames,
    }
    (out_dir / f"{scenario.name}.truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return Recording(path=path, truth=truth, pages=[s.page for s in screens], screens=screens)
