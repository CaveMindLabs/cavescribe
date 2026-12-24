"""python -m synth <scenario> -o <folder>: write a synthetic recording and its truth."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from . import scenario as scenarios
from .record import record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="synth", description=__doc__)
    ap.add_argument("scenario", nargs="?", help="a name from testdata/scenarios/, or a path; omit to list them")
    ap.add_argument("-o", "--out", type=Path, default=Path("/data/runs/synth"))
    ap.add_argument("--pages", action="store_true", help="also save each scene's content page as PNG")
    args = ap.parse_args(argv)
    if not args.scenario:
        print("\n".join(scenarios.names()))
        return 0
    rec = record(scenarios.load(args.scenario), args.out)
    t = rec.truth
    print(f"{rec.path}: {len(t['frames'])} frames, {t['duration_s']} s, {len(t['scenes'])} scene(s)")
    if args.pages:
        for k, page in enumerate(rec.pages):
            Image.fromarray(page).save(args.out / f"{t['scenario']}.scene{k}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
