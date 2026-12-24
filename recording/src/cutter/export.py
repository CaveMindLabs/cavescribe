"""The outputs of a run: pages/, manifest.json, report.md, preview.html.

The manifest holds only what the input determines (no run time, no
timings), so the same recording always gives the same manifest, byte for
byte; the timings go to the report.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image


def write_page(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG", compress_level=6)


def write_manifest(out: Path, manifest: dict) -> None:
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def write_report(out: Path, m: dict, timings: dict[str, float]) -> None:
    r = m["recording"]
    lines = [
        f"# Run report: {r['file']}",
        "",
        f"- Recording: {r['width']} x {r['height']}, {r['duration_s']} s, codec {r['codec']}, "
        f"{r['frames_decoded']} frames decoded, {r['frames_analysed']} analysed",
        f"- Segments: {len(m['segments'])}; pages: {len(m['pages'])}; gaps: {len(m['gaps'])}; "
        f"overlays: {len(m['overlays'])}; warnings: {len(m['warnings'])}",
        f"- Parameters: {', '.join(f'{k} {v}' for k, v in m['parameters'].items())}",
        "",
        "## Segments",
        "",
        "| Segment | From (s) | To (s) | Fixed top (px) | Fixed bottom (px) | Scroll region height (px) | Visited (px) | Pages |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in m["segments"]:
        lines.append(
            f"| {s['segment']} | {s['start_s']} | {s['end_s']} | {s['fixed_top_px']} | {s['fixed_bottom_px']} "
            f"| {s['region_height_px']} | {s['visited_px']} | {s['pages']} |"
        )
    lines += ["", "## Pages", "", "| Page | Time (s) | Position (px) | Overlap (px, %) | Sharpness | Settled | Flags |", "|---|---|---|---|---|---|---|"]
    for p in m["pages"]:
        ov = "" if p["overlap_px"] is None else f"{p['overlap_px']} ({p['overlap_pct']} %)"
        lines.append(
            f"| {Path(p['file']).name} | {p['time_s']} | {p['position_px']} | {ov} | {p['sharpness']} | "
            f"{'yes' if p['settled'] else 'no'} | {', '.join(p['flags'])} |"
        )
    lines += ["", "## Gaps (content never seen whole)", ""]
    lines += [f"- Segment {g['segment']}: content {g['from_px']} to {g['to_px']} px, before {g['before_page']}" for g in m["gaps"]] or ["None."]
    lines += ["", "## Events (frames left out)", ""]
    lines += [f"- {e['kind']}: {e['from_s']} to {e['to_s']} s, {e['frames_dropped']} analysed frames dropped" for e in m["events"]] or ["None."]
    lines += ["", "## Overlays (still over moving content)", ""]
    lines += [
        f"- Segment {o['segment']}: x {o['x0']} to {o['x1']}, y {o['y0']} to {o['y1']} px ({'removed' if o['removed'] else 'kept'})"
        for o in m["overlays"]
    ] or ["None."]
    lines += ["", "## Warnings", ""]
    lines += [f"- {w}" for w in m["warnings"]] or ["None."]
    lines += ["", "## Timings", "", "| Step | Seconds |", "|---|---|"]
    lines += [f"| {k} | {v:.2f} |" for k, v in timings.items()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_preview(out: Path, m: dict) -> None:
    """The pages side by side, the band each shares with the page before it marked, to review in a browser (file:///)."""
    H = m["recording"]["height"]
    cards = []
    for p in m["pages"]:
        band = ""
        if p["overlap_px"]:
            top = p["region_top_px"] / H * 100
            height = p["overlap_px"] / H * 100
            band = f'<div class="band" style="top:{top:.3f}%;height:{height:.3f}%"></div>'
        cap = f"{html.escape(Path(p['file']).name)} &middot; {p['time_s']} s"
        if p["overlap_px"] is not None:
            cap += f" &middot; overlap {p['overlap_px']} px ({p['overlap_pct']} %)"
        if p["flags"]:
            cap += f" &middot; <b>{html.escape(', '.join(p['flags']))}</b>"
        cards.append(f'<figure><div class="frame"><img src="{html.escape(p["file"])}" alt="">{band}</div><figcaption>{cap}</figcaption></figure>')
    r = m["recording"]
    summary = (
        f"{html.escape(r['file'])}: {len(m['pages'])} pages, {len(m['segments'])} segment(s), "
        f"{len(m['gaps'])} gap(s), {len(m['warnings'])} warning(s)"
    )
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pages preview</title>
<style>
:root {{ --bg: #f4f4f5; --fg: #18181b; --band: rgba(245, 158, 11, .32); --edge: #f59e0b; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #18181b; --fg: #e4e4e7; }} }}
body {{ margin: 0; padding: 16px; background: var(--bg); color: var(--fg); font: 14px/1.4 system-ui, sans-serif; }}
.strip {{ display: flex; gap: 16px; overflow-x: auto; align-items: flex-start; padding-bottom: 12px; }}
figure {{ margin: 0; flex: none; }}
.frame {{ position: relative; }}
img {{ display: block; height: 80vh; width: auto; box-shadow: 0 1px 4px rgba(0,0,0,.25); }}
.band {{ position: absolute; left: 0; right: 0; background: var(--band); border-top: 2px solid var(--edge); border-bottom: 2px solid var(--edge); }}
figcaption {{ max-width: 40vh; margin-top: 6px; font-size: 12px; }}
</style></head>
<body><p>{summary}. The orange band on a page is the part it shares with the page before it.</p>
<div class="strip">{''.join(cards)}</div></body></html>
"""
    (out / "preview.html").write_text(doc, encoding="utf-8")
