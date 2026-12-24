"""Load a synthetic scenario (testdata/scenarios/<name>.json) into plain dataclasses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# testdata/ sits at the repository's root.
SCENARIOS = Path(__file__).resolve().parents[3] / "testdata" / "scenarios"


@dataclass(frozen=True)
class Bars:
    """The fixed bars of a phone screen, heights in pixels, top to bottom."""

    status: int = 36
    header: int = 92
    input: int = 84
    nav: int = 44


@dataclass(frozen=True)
class Overlay:
    """A floating control drawn at a fixed screen position over the content."""

    x: int
    y: int
    w: int
    h: int
    shape: str = "circle"  # "circle" or "pill"
    color: tuple[int, int, int] = (37, 211, 102)


@dataclass(frozen=True)
class Scene:
    """One app on screen: its page, bars, theme, trajectory and overlays."""

    app: str = "chat"
    theme: str = "light"
    seed: int = 1
    bars: Bars = field(default_factory=Bars)
    start: str = "top"  # "top" or "bottom" of the visited content
    trajectory: tuple[dict, ...] = ()
    overlays: tuple[Overlay, ...] = ()
    # The index of an earlier scene whose page this scene returns to, from
    # where that scene ended (a return to the same chat after another app).
    continues: int | None = None
    # A notification shade pulled over the screen: {"at": s, "down": s, "hold": s, "up": s},
    # times in this scene's own clock (place it during a pause).
    shade: dict | None = None


@dataclass(frozen=True)
class Transition:
    """How one scene gives way to the next: an instant cut or a slide."""

    kind: str = "cut"  # "cut" or "slide"
    duration: float = 0.0


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    width: int
    height: int
    fps: float
    vfr: bool
    blur: float
    crf: int
    scenes: tuple[Scene, ...]
    transitions: tuple[Transition, ...]
    clock_change_at: float | None


def _scene(raw: dict, defaults: dict) -> Scene:
    merged = {**defaults, **raw}
    return Scene(
        app=merged.get("app", "chat"),
        theme=merged.get("theme", "light"),
        seed=int(merged.get("seed", 1)),
        bars=Bars(**merged.get("bars", {})),
        start=merged.get("start", "top"),
        trajectory=tuple(merged.get("trajectory", ())),
        overlays=tuple(
            Overlay(**{**o, "color": tuple(o.get("color", (37, 211, 102)))}) for o in merged.get("overlays", ())
        ),
        continues=raw.get("continues"),  # a scene's own, never a default
        shade=merged.get("shade"),
    )


def load(name_or_path: str | Path) -> Scenario:
    """A scenario by its name (testdata/scenarios/<name>.json) or by a path."""
    path = Path(name_or_path)
    if not path.suffix:
        path = SCENARIOS / f"{path}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    viewport = raw.get("viewport", {})
    scene_keys = ("app", "theme", "seed", "bars", "start", "trajectory", "overlays", "shade")
    defaults = {k: raw[k] for k in scene_keys if k in raw}
    scenes = tuple(_scene(s, defaults) for s in raw.get("scenes", [{}]))
    transitions = tuple(Transition(**t) for t in raw.get("transitions", ()))
    if len(transitions) != len(scenes) - 1:
        raise ValueError(f"{path.name}: {len(scenes)} scenes need {len(scenes) - 1} transitions")
    return Scenario(
        name=raw.get("name", path.stem),
        description=raw.get("description", ""),
        width=int(viewport.get("width", 540)),
        height=int(viewport.get("height", 1170)),
        fps=float(raw.get("fps", 30)),
        vfr=bool(raw.get("vfr", False)),
        # Smear over this share of a frame's time: a phone's recorder captures
        # sharp frames, its blur comes from compression; 0.25 is a stress test.
        blur=float(raw.get("blur", 0.25)),
        crf=int(raw.get("crf", 26)),
        scenes=scenes,
        transitions=transitions,
        clock_change_at=raw.get("clock_change_at"),
    )


def names() -> list[str]:
    """Every scenario defined in testdata/scenarios/."""
    return sorted(p.stem for p in SCENARIOS.glob("*.json"))
