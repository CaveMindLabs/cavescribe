"""Segments, scrolling regions and content positions agree with the synthetic truth, on every scenario."""

from __future__ import annotations

import numpy as np
import pytest

from cutter import decode, motion, regions, segments
from cutter.params import Params
from synth import scenario as scenarios

ALL = scenarios.names()


@pytest.mark.parametrize("name", ALL)
def test_segments_regions_and_positions_match_the_truth(lab, name):
    rec = lab.recording(name)
    p = Params()
    samples, info = decode.sample(rec.path, p.fps, p.analysis_width)
    segs, _ = segments.split(samples, p)
    scenes = rec.truth["scenes"]
    # The truth's runs: consecutive sampled frames of one scene (a held
    # shade splits a scene in two; its own still frames make a segment
    # of their own, left out later as an interruption).
    runs = []
    for s in samples:
        scene = rec.truth["frames"][s.index]["scene"]
        if scene is not None and (not runs or runs[-1] != scene or last is None):
            runs.append(scene)
        last = scene
    content = []
    for seg in segs:
        found = {rec.truth["frames"][samples[i].index]["scene"] for i in seg.samples}
        assert len(found) == 1, "a segment holds one scene, or only covered frames, never a mix"
        if found != {None}:
            content.append((seg, found.pop()))
    assert [k for _, k in content] == runs, "one segment per run of a scene"
    sy = info.height / info.analysis_height
    for seg, k in content:
        sc = scenes[k]
        frames = [rec.truth["frames"][samples[i].index] for i in seg.samples]
        grays = [samples[i].gray for i in seg.samples]
        reg = regions.scrolling_region(grays)
        assert reg is not None
        assert abs(reg.top * sy - sc["region"][0]) <= 3
        assert abs(reg.bottom * sy - sc["region"][1]) <= 3
        pos, _, ok = motion.track([g[reg.top : reg.bottom] for g in grays], p.scroll_residual)
        assert ok.all(), "every frame of a scene is explained by a scroll"
        ys = np.array([f["y"] for f in frames], dtype=float)
        error = pos * sy - (ys - ys[0])
        assert np.abs(error).max() <= 3.0, f"position error up to {np.abs(error).max():.2f} px"


def test_the_slides_between_apps_are_transitions(lab):
    rec = lab.recording("chat-to-article")
    p = Params()
    samples, _ = decode.sample(rec.path, p.fps, p.analysis_width)
    _, events = segments.split(samples, p)
    slides = []
    frames = rec.truth["frames"]
    for f in frames:
        if f["scene"] is None and (not slides or f["t"] - slides[-1][1] > 0.1):
            slides.append([f["t"], f["t"]])
        elif f["scene"] is None:
            slides[-1][1] = f["t"]
    assert len(events) == len(slides) == 2
    for e, (a, b) in zip(events, slides):
        assert e.start <= a and b <= e.end, "every slide frame lies inside a transition"


def test_the_motion_sign_convention():
    # Frame b shows what frame a showed 7 rows lower: the content moved up by 7.
    rng = np.random.default_rng(0)
    page = (rng.random((400, 120)) * 255).astype(np.uint8)
    a, b = page[50:250], page[57:257]
    m = motion.Matcher(200, 120).match(a, b, 7.0)
    assert m.is_scroll(7.0)
    assert abs(m.shift - 7) < 0.2
