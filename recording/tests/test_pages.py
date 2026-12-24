"""The pages: nothing missing, nothing repeated, overlaps in bounds, real frames, the same output for the same input."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from PIL import Image

from conftest import GOLDEN
from cutter import decode
from cutter.params import Params
from cutter.pipeline import cut
from cutter.select import choose
from synth import scenario as scenarios

ALL = scenarios.names()
SLACK = 0.02  # measured overlaps may stray this far (share of H) beyond the bounds the positions were chosen with


def _truth_y(rec, page) -> int:
    y = rec.truth["frames"][page["frame"]]["y"]
    assert y is not None, f"{page['file']} shows no content (a transition or the shade)"
    return y


def _units(truth: dict) -> list[list[int]]:
    """The content groups the truth expects: each scene, joined by the scenes that continue it."""
    units: list[list[int]] = []
    for k, sc in enumerate(truth["scenes"]):
        if sc["continues"] is None:
            units.append([k])
        else:
            next(u for u in units if u[0] == sc["continues"]).append(k)
    return units


@pytest.mark.parametrize("name", ALL)
def test_pages_cover_the_visited_content_without_gap(lab, name):
    m, out = lab.run(name)
    rec = lab.recording(name)
    p = Params()
    assert m["gaps"] == []
    units = _units(rec.truth)
    assert len(m["segments"]) == len(units), "one segment per content (a return to the same content joins it)"
    for k, unit in enumerate(units, 1):
        pages = [q for q in m["pages"] if q["segment"] == k]
        sc = rec.truth["scenes"][unit[0]]
        H = sc["region"][1] - sc["region"][0]
        lo = min(rec.truth["scenes"][j]["visited"][0] for j in unit)
        hi = max(rec.truth["scenes"][j]["visited"][1] for j in unit)
        ys = [_truth_y(rec, q) for q in pages]
        assert ys == sorted(ys), "content order: top to bottom"
        assert abs(ys[0] - lo) <= 1 and abs(ys[-1] - hi) <= 1, "the first page shows the top, the last the bottom"
        for a, b in zip(ys, ys[1:]):
            assert 0 < b - a < H, "every next page adds content and overlaps the one before it"
        for q, y in zip(pages, ys):
            assert abs(q["position_px"] - (y - lo)) <= 3, "the reported position is the true one"
        for q in pages[1:-1]:
            share = q["overlap_px"] / H
            assert p.overlap_min - SLACK <= share <= p.overlap_max + SLACK, f"{q['file']}: overlap {share:.3f}"


def test_the_slow_chat_uses_its_pauses(lab):
    # The pauses (content positions 0, 1500, 3000, 4200) are reachable within the bounds: settled frames there win.
    m, _ = lab.run("chat-slow")
    rec = lab.recording("chat-slow")
    ys = {_truth_y(rec, q) for q in m["pages"]}
    assert {0, 1500, 3000, 4200} <= ys
    assert all(q["settled"] for q in m["pages"] if _truth_y(rec, q) in {0, 1500, 3000, 4200})


def test_the_shade_gives_no_page_and_is_reported(lab):
    m, _ = lab.run("chat-shade")
    rec = lab.recording("chat-shade")
    covered = [f["t"] for f in rec.truth["frames"] if f.get("event") == "shade"]
    for q in m["pages"]:
        assert rec.truth["frames"][q["frame"]].get("event") != "shade"
    held = [e for e in m["events"] if e["kind"].startswith("interruption")]
    assert len(held) == 1 and held[0]["from_s"] >= min(covered) and held[0]["to_s"] <= max(covered)
    assert len(m["segments"]) == 1 and len(m["segments"][0]["parts"]) == 2


def test_a_return_to_the_same_chat_is_paged_once(lab):
    # The chat, then an article, then the same chat again: one chat segment, its pages from both visits.
    m, _ = lab.run("chat-return")
    chat = [q for q in m["pages"] if q["segment"] == 1]
    article_start = m["segments"][1]["start_s"]
    assert len(m["segments"]) == 2 and len(m["segments"][0]["parts"]) == 2
    assert any(q["time_s"] < article_start for q in chat) and any(q["time_s"] > m["segments"][1]["end_s"] for q in chat)


def test_a_chat_read_upward_still_comes_out_oldest_first(lab):
    m, _ = lab.run("chat-upward")
    times = [q["time_s"] for q in m["pages"]]
    assert times == sorted(times, reverse=True), "read upward: the top of the content was seen last"
    m_time, _ = lab.run("chat-upward", order="time")
    assert [q["time_s"] for q in m_time["pages"]] == sorted(times)


def test_pages_are_real_frames_at_full_resolution(lab):
    m, out = lab.run("chat-slow")
    rec = lab.recording("chat-slow")
    frames = decode.grab(rec.path, {q["frame"] for q in m["pages"]})
    for q in m["pages"]:
        page = np.asarray(Image.open(out / q["file"]))
        assert page.shape == (rec.truth["height"], rec.truth["width"], 3)
        assert np.array_equal(page, frames[q["frame"]]), f"{q['file']} is not the decoded frame"


def test_the_outputs_are_written(lab):
    m, out = lab.run("chat-to-article")
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# Run report")
    preview = (out / "preview.html").read_text(encoding="utf-8")
    for q in m["pages"]:
        assert q["file"] in preview
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8")) == m


def test_the_same_recording_gives_the_same_output(lab, tmp_path):
    rec = lab.recording("chat-flings")
    cut(rec.path, tmp_path / "a", Params())
    cut(rec.path, tmp_path / "b", Params())
    assert (tmp_path / "a" / "manifest.json").read_bytes() == (tmp_path / "b" / "manifest.json").read_bytes()
    for page in sorted((tmp_path / "a" / "pages").iterdir()):
        assert page.read_bytes() == (tmp_path / "b" / "pages" / page.name).read_bytes()


def test_the_floating_button_is_found_in_place(lab):
    # The box must hold the whole button (what removal needs) and stay small.
    m, _ = lab.run("chat-overlay")
    o = lab.recording("chat-overlay").truth["scenes"][0]["overlays"][0]
    assert len(m["overlays"]) == 1
    f = m["overlays"][0]
    assert f["x0"] <= o["x"] and f["y0"] <= o["y"] and f["x1"] >= o["x"] + o["w"] and f["y1"] >= o["y"] + o["h"]
    assert (f["x1"] - f["x0"]) * (f["y1"] - f["y0"]) <= 4 * o["w"] * o["h"]


@pytest.mark.parametrize("name", [n for n in ALL if n != "chat-overlay"])
def test_no_overlay_is_reported_where_there_is_none(lab, name):
    assert lab.run(name)[0]["overlays"] == []


def test_a_removed_overlay_shows_the_content_beneath(lab):
    """Each page's button is repainted with the content beneath it, in place.

    Compared after a light smoothing (Gaussian, sigma 2): when the content
    under the button was only ever seen clear of it in moving frames, the
    patch is the right content but blurred differently from the clean frame
    (chat-overlay's third page: 12.9 left of 81.1 unsmoothed, 2026-11-29).
    """
    m, out = lab.run("chat-overlay", remove_overlays=True)
    rec = lab.recording("chat-overlay")
    o = rec.truth["scenes"][0]["overlays"][0]
    box = (slice(o["y"], o["y"] + o["h"]), slice(o["x"], o["x"] + o["w"]))
    smooth = lambda img: cv2.GaussianBlur(img, (0, 0), 2.0)[box].astype(np.int16)  # noqa: E731
    assert m["warnings"] == []
    for q in m["pages"]:
        y = _truth_y(rec, q)
        clean = smooth(rec.screens[0].frame(y, overlays=False))
        with_button = smooth(rec.screens[0].frame(y, overlays=True))
        page = smooth(np.asarray(Image.open(out / q["file"])))
        after = np.abs(page - clean).mean()
        before = np.abs(with_button - clean).mean()
        assert after < 8 and after < 0.2 * before, f"{q['file']}: {after:.1f} left of {before:.1f}"


def test_a_hole_in_the_positions_is_reported_as_a_gap():
    # Frames at 0 and 100, then nothing until 2000: content 1014 to 2000 was never seen whole.
    pos = np.array([0.0, 0.0, 100.0, 2000.0, 2000.0, 2100.0])
    still = np.array([True, True, False, True, True, True])
    sharp = np.ones(6)
    ok = np.ones(6, dtype=bool)
    pages, gaps = choose(pos, 914.0, still, sharp, ok, Params())
    assert [(g.start, g.end) for g in gaps] == [(1014.0, 2000.0)]
    assert any("after a gap" in c.flags for c in pages)


def test_settled_frames_are_preferred_within_the_bounds():
    # A continuous scroll (a frame every 15 px, moving) with pauses at 760 and 1520.
    pos = np.concatenate([np.arange(0, 2300, 15.0), [760.0] * 5, [1520.0] * 5])
    still = np.concatenate([np.zeros(len(np.arange(0, 2300, 15.0)), bool), np.ones(10, bool)])
    still[0] = True
    order = np.argsort(pos, kind="stable")
    pos, still = pos[order], still[order]
    pages, _ = choose(pos, 914.0, still, np.ones(len(pos)), np.ones(len(pos), bool), Params())
    chosen = [pos[c.local] for c in pages]
    assert 760.0 in chosen and 1520.0 in chosen


def _reduced(m: dict) -> dict:
    return {
        "segments": [{k: s[k] for k in ("region_height_px", "visited_px", "pages")} for s in m["segments"]],
        "pages": [{k: q[k] for k in ("segment", "index", "position_px", "overlap_px", "settled")} for q in m["pages"]],
        "gaps": len(m["gaps"]),
        "overlays": len(m["overlays"]),
    }


@pytest.mark.parametrize("name", ALL)
def test_golden_manifest(lab, name, request):
    """The approved output of each scenario (testdata/golden/), the contract the Rust engine will meet."""
    got = _reduced(lab.run(name)[0])
    path = GOLDEN / f"{name}.json"
    if request.config.getoption("--update-golden"):
        path.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
        return
    want = json.loads(path.read_text(encoding="utf-8"))
    assert [s["pages"] for s in got["segments"]] == [s["pages"] for s in want["segments"]]
    assert (got["gaps"], got["overlays"]) == (want["gaps"], want["overlays"])
    for g, w in zip(got["segments"], want["segments"]):
        assert abs(g["region_height_px"] - w["region_height_px"]) <= 2
        assert abs(g["visited_px"] - w["visited_px"]) <= 3
    for g, w in zip(got["pages"], want["pages"]):
        assert (g["segment"], g["index"], g["settled"]) == (w["segment"], w["index"], w["settled"])
        assert abs(g["position_px"] - w["position_px"]) <= 3
        assert (g["overlap_px"] is None) == (w["overlap_px"] is None)
        if g["overlap_px"] is not None:
            assert abs(g["overlap_px"] - w["overlap_px"]) <= 3
