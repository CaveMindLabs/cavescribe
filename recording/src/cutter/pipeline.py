"""The whole cut: decode, segments, regions, motion, content groups, pages, overlays, then the outputs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import __version__, decode, export, link, motion, overlays, regions, segments, select
from .params import Params


@dataclass
class _Plan:
    """One unit of pages: a content group (one or more linked segments) or a still screen."""

    number: int
    samples: list[int]  # indices into the sample list, part after part
    top: int  # full-resolution rows of the scrolling region
    bottom: int
    pos: np.ndarray  # full pixels, in the group's coordinate
    still: np.ndarray
    rel_sharp: np.ndarray
    choices: list[select.Choice]
    gaps: list[select.Gap]
    boxes: list[overlays.Box]  # full-resolution screen coordinates
    spans: list[tuple[float, float]] = field(default_factory=list)  # each part's first and last time


def _measure_offset(prev: np.ndarray, nxt: np.ndarray, top: int, bottom: int, expected: float) -> float | None:
    """The real content offset between two pages at full resolution: the next page's first rows found in the previous page."""
    H = bottom - top
    overlap = H - expected
    t = int(min(48, overlap - 6))
    if t < 10:
        return None
    g_prev = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    g_next = cv2.cvtColor(nxt, cv2.COLOR_RGB2GRAY)
    templ = g_next[top : top + t]
    if float(templ.std()) < 4.0:
        return None
    e = int(round(expected))
    s0 = max(top, top + e - 12)
    s1 = min(bottom, top + e + 12 + t)
    search = g_prev[s0:s1]
    if search.shape[0] < t + 1:
        return None
    res = cv2.matchTemplate(search, templ, cv2.TM_SQDIFF_NORMED)
    _, _, loc, _ = cv2.minMaxLoc(res)
    return float(s0 + loc[1] - top)


def _status_bar_height(rgb: np.ndarray, fixed_top: int) -> int | None:
    """The first strong colour boundary inside the fixed top (status bar against app header), or None."""
    limit = min(fixed_top, int(rgb.shape[0] * 0.08))
    if limit < 4:
        return None
    rows = rgb[:limit].astype(np.float32).mean(axis=1)
    jumps = np.abs(np.diff(rows, axis=0)).sum(axis=1)
    r = int(np.argmax(jumps[1:])) + 2
    return r if jumps[r - 1] > 12.0 else None


def _merge_boxes(boxes: list[overlays.Box]) -> list[overlays.Box]:
    """One box per overlay: boxes that touch (the same overlay seen in two parts) become their union."""
    out: list[overlays.Box] = []
    for b in boxes:
        for k, o in enumerate(out):
            if b.x0 <= o.x1 and o.x0 <= b.x1 and b.y0 <= o.y1 and o.y0 <= b.y1:
                out[k] = overlays.Box(min(b.x0, o.x0), min(b.y0, o.y0), max(b.x1, o.x1), max(b.y1, o.y1))
                break
        else:
            out.append(b)
    return out


def _plan(p: Params, samples, segs, info, warnings, events) -> list[_Plan]:
    sy = info.height / info.analysis_height
    sx = info.width / p.analysis_width

    # 1. Each segment tracked on its own.
    parts: list[link.Part | None] = []
    for number, seg in enumerate(segs, 1):
        grays = [samples[i].gray for i in seg.samples]
        reg = regions.scrolling_region(grays)
        if reg is None:
            parts.append(None)
            continue
        pos, _, ok = motion.track([g[reg.top : reg.bottom] for g in grays], p.scroll_residual)
        if not ok.all():
            warnings.append(f"segment {number}: {int((~ok).sum())} frames not explained by a scroll were left out")
        parts.append(link.Part(seg.samples, grays, pos, ok, reg.top, reg.bottom))

    # 2. The same content met again: linked into content groups.
    groups, of = link.group(parts, p.scroll_residual)
    dropped = set(link.interruptions(of))
    for i in sorted(dropped):
        seg = segs[i]
        events.append(segments.Event("interruption (a still screen between two parts of the same content)",
                                     round(samples[seg.samples[0]].time, 3), round(samples[seg.samples[-1]].time, 3), len(seg.samples)))
    events.sort(key=lambda e: e.start)

    # 3. The units, in order of first appearance.
    units, seen = [], set()
    for i, g in enumerate(of):
        if g is None and i not in dropped:
            units.append(("still", i))
        elif g is not None and g not in seen:
            seen.add(g)
            units.append(("group", g))

    plans: list[_Plan] = []
    for number, (kind, ref) in enumerate(units, 1):
        if kind == "still":
            seg = segs[ref]
            grays = [samples[i].gray for i in seg.samples]
            sharp = select.sharpness(grays)
            j = int(np.argmax(sharp))
            n = len(grays)
            plans.append(_Plan(number, seg.samples, 0, info.height, np.zeros(n), np.ones(n, bool), sharp / max(sharp.max(), 1e-9),
                               [select.Choice(j, ["still screen"])], [], [],
                               [(samples[seg.samples[0]].time, samples[seg.samples[-1]].time)]))
            continue
        grp = groups[ref]
        first = parts[grp.parts[0]]
        top, bottom = int(round(first.top * sy)), int(round(first.bottom * sy))
        smp, pos, ok, still, sharp, boxes, spans = [], [], [], [], [], [], []
        for k, off in zip(grp.parts, grp.offsets):
            part = parts[k]
            smp += part.samples
            pos.append((part.pos + off) * sy)
            ok.append(part.ok)
            still.append(select.settled(part.pos, part.ok, p.settle_px))
            sharp.append(select.sharpness([g[first.top : first.bottom] for g in part.grays]))
            for b in overlays.detect([g[part.top : part.bottom] for g in part.grays], part.pos):
                boxes.append(overlays.Box(int(b.x0 * sx), int((b.y0 + part.top) * sy),
                                          int(np.ceil(b.x1 * sx)), int(np.ceil((b.y1 + part.top) * sy))))
            spans.append((samples[part.samples[0]].time, samples[part.samples[-1]].time))
        pos_a, ok_a, still_a, sharp_a = np.concatenate(pos), np.concatenate(ok), np.concatenate(still), np.concatenate(sharp)
        choices, gaps = select.choose(pos_a, bottom - top, still_a, sharp_a, ok_a, p)
        rel = select.local_sharpness(pos_a, sharp_a, ok_a, bottom - top)
        plans.append(_Plan(number, smp, top, bottom, pos_a, still_a, rel, choices, gaps, _merge_boxes(boxes), spans))
    return plans


def cut(recording: Path, out: Path, p: Params) -> dict:
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name] = now - clock
        clock = now

    samples, info = decode.sample(recording, p.fps, p.analysis_width)
    lap("decode, analysis frames")
    segs, events = segments.split(samples, p)
    lap("segments")
    warnings: list[str] = []
    plans = _plan(p, samples, segs, info, warnings, events)
    lap("regions, motion, content groups, pages")

    # The full-resolution frames: every page, plus the frames that repaint overlays.
    wanted = {samples[pl.samples[c.local]].index for pl in plans for c in pl.choices}
    fill_from: dict[tuple[int, int, int], tuple[int, float]] = {}
    if p.remove_overlays:
        for pl in plans:
            cands = [
                (samples[pl.samples[i]].index, float(pl.pos[i]), (0 if pl.still[i] else 2) + (0 if pl.rel_sharp[i] >= select.SHARP else 1))
                for i in range(len(pl.samples))
            ]
            for b, box in enumerate(pl.boxes):
                missing = 0
                for c in pl.choices:
                    src = overlays.source_for(box, float(pl.pos[c.local]), pl.top, pl.bottom, cands)
                    if src is None:
                        missing += 1
                        continue
                    fill_from[(pl.number, c.local, b)] = src
                    wanted.add(src[0])
                if missing:
                    warnings.append(f"segment {pl.number}: overlay {b + 1} kept on {missing} page(s): no frame shows the content under it")
    full = decode.grab(recording, wanted)
    lap("full-resolution frames")

    status_px = None
    if p.crop_status_bar:
        first = next((pl for pl in plans if pl.top > 0), None)
        if first is not None:
            status_px = _status_bar_height(full[samples[first.samples[first.choices[0].local]].index], first.top)
        if status_px is None:
            warnings.append("--crop-status-bar: no status bar boundary found; pages left whole")

    pages, gaps_out, overlays_out, seg_out = [], [], [], []
    for pl in plans:
        ordered = list(pl.choices)
        if p.order == "time":
            ordered.sort(key=lambda c: samples[pl.samples[c.local]].time)
        lo = min((float(pl.pos[c.local]) for c in pl.choices), default=0.0)
        content_rank = {id(c): k for k, c in enumerate(pl.choices)}
        for n, c in enumerate(ordered, 1):
            s = samples[pl.samples[c.local]]
            rgb = full[s.index]
            flags = list(c.flags)
            k = content_rank[id(c)]
            overlap_px = overlap_pct = None
            if k > 0 and pl.top > 0:
                before = pl.choices[k - 1]
                prev_rgb = full[samples[pl.samples[before.local]].index]
                expected = float(pl.pos[c.local] - pl.pos[before.local])
                measured = _measure_offset(prev_rgb, rgb, pl.top, pl.bottom, expected)
                offset = expected if measured is None else measured
                if measured is None:
                    flags.append("overlap estimated, not measured")
                elif abs(measured - expected) > 6:
                    flags.append(f"overlap measured {abs(measured - expected):.0f} px from its estimate")
                H = pl.bottom - pl.top
                overlap_px = int(round(H - offset))
                overlap_pct = round(100.0 * overlap_px / H, 1)
            if p.remove_overlays:
                for b, box in enumerate(pl.boxes):
                    src = fill_from.get((pl.number, c.local, b))
                    if src is not None:
                        rgb, _ = overlays.fill(rgb, full[src[0]], box, float(pl.pos[c.local]) - src[1])
            if status_px:
                rgb = rgb[status_px:]
            name = f"pages/s{pl.number:02d}-p{n:03d}.png"
            export.write_page(out / name, rgb)
            pages.append({
                "file": name,
                "segment": pl.number,
                "index": n,
                "frame": s.index,
                "time_s": round(s.time, 3),
                "position_px": int(round(float(pl.pos[c.local]) - lo)),
                "region_top_px": pl.top - (status_px or 0),
                "overlap_px": overlap_px,
                "overlap_pct": overlap_pct,
                "sharpness": round(float(pl.rel_sharp[c.local]), 3),
                "settled": bool(pl.still[c.local]),
                "flags": flags,
            })
        for g in pl.gaps:
            gaps_out.append({"segment": pl.number, "from_px": int(round(g.start - lo)), "to_px": int(round(g.end - lo)),
                             "before_page": next((q["file"] for q in pages if q["segment"] == pl.number and q["position_px"] == int(round(g.end - lo))), None)})
        for b in pl.boxes:
            overlays_out.append({"segment": pl.number, "x0": b.x0, "y0": b.y0, "x1": b.x1, "y1": b.y1, "removed": bool(p.remove_overlays)})
        span = [float(x) for x in pl.pos]
        seg_out.append({
            "segment": pl.number,
            "start_s": round(pl.spans[0][0], 3),
            "end_s": round(pl.spans[-1][1], 3),
            "parts": [[round(a, 3), round(b, 3)] for a, b in pl.spans],
            "fixed_top_px": pl.top,
            "fixed_bottom_px": info.height - pl.bottom,
            "region_height_px": pl.bottom - pl.top,
            "visited_px": int(round(max(span) - min(span) + (pl.bottom - pl.top))),
            "pages": len(pl.choices),
        })
    lap("pages written")

    manifest = {
        "tool": f"cutter {__version__}",
        "recording": {
            "file": recording.name,
            "width": info.width,
            "height": info.height,
            "duration_s": info.duration,
            "codec": info.codec,
            "frames_decoded": info.frames_decoded,
            "frames_analysed": info.frames_sampled,
        },
        "parameters": p.as_dict(),
        "status_bar_cropped_px": status_px,
        "segments": seg_out,
        "pages": pages,
        "gaps": gaps_out,
        "events": [{"kind": e.kind, "from_s": e.start, "to_s": e.end, "frames_dropped": e.frames_dropped} for e in events],
        "overlays": overlays_out,
        "warnings": warnings,
    }
    out.mkdir(parents=True, exist_ok=True)
    export.write_manifest(out, manifest)
    export.write_preview(out, manifest)
    lap("manifest, preview")
    export.write_report(out, manifest, timings)
    return manifest
