"""Shared fixtures: each synthetic recording is generated once per test session, each run cut once per set of parameters."""

from __future__ import annotations

from pathlib import Path

import pytest

from cutter.params import Params
from cutter.pipeline import cut
from synth import scenario as scenarios
from synth.record import Recording, record

GOLDEN = Path(__file__).resolve().parents[2] / "testdata" / "golden"


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="rewrite testdata/golden/ from this run (on purpose only)")


class Lab:
    """Generates the scenarios and cuts them, each once, under a session temporary folder (never in the repository)."""

    def __init__(self, root: Path):
        self.root = root
        self._recs: dict[str, Recording] = {}
        self._runs: dict[tuple, tuple[dict, Path]] = {}

    def recording(self, name: str) -> Recording:
        if name not in self._recs:
            self._recs[name] = record(scenarios.load(name), self.root / "recordings")
        return self._recs[name]

    def run(self, name: str, **params) -> tuple[dict, Path]:
        key = (name, tuple(sorted(params.items())))
        if key not in self._runs:
            out = self.root / "runs" / f"{name}-{len(self._runs)}"
            self._runs[key] = (cut(self.recording(name).path, out, Params(**params)), out)
        return self._runs[key]


@pytest.fixture(scope="session")
def lab(tmp_path_factory) -> Lab:
    return Lab(tmp_path_factory.mktemp("lab"))
