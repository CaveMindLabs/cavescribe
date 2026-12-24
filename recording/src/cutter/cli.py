"""The command line: cutter cut <recording> -o <folder> [options]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .params import Params
from .pipeline import cut


def main(argv: list[str] | None = None) -> int:
    d = Params()
    ap = argparse.ArgumentParser(prog="cutter", description="Cut a screen recording into the normal-size screenshots you would have taken.")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cut", help="cut a recording into pages")
    c.add_argument("recording", type=Path)
    c.add_argument("-o", "--out", type=Path, required=True, help="the run's folder (created)")
    c.add_argument("--fps", type=float, default=d.fps, help=f"frames analysed per second, 0 for every frame (default {d.fps})")
    c.add_argument("--overlap", type=float, default=d.overlap, help=f"target overlap between pages, share of the region (default {d.overlap})")
    c.add_argument("--order", choices=("content", "time"), default=d.order, help="pages in content order (top to bottom) or in recording order")
    c.add_argument("--crop-status-bar", action="store_true", help="leave the status bar out of the pages")
    c.add_argument("--remove-overlays", action="store_true", help="repaint controls that stay still over moving content")
    args = ap.parse_args(argv)

    if not args.recording.is_file():
        print(f"cutter: no such recording: {args.recording}", file=sys.stderr)
        return 2
    p = Params(fps=args.fps, overlap=args.overlap, order=args.order, crop_status_bar=args.crop_status_bar, remove_overlays=args.remove_overlays)
    m = cut(args.recording, args.out, p)
    print(f"{len(m['pages'])} pages in {len(m['segments'])} segment(s), {len(m['gaps'])} gap(s), "
          f"{len(m['overlays'])} overlay(s), {len(m['warnings'])} warning(s): {args.out}")
    return 0
