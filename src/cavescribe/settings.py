"""Paths and settings. The heavy files never sit in this folder: /store is a Docker volume or a folder
named in .env (compose.yml)."""

import os
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SETTINGS = tomllib.loads((ROOT / "settings.toml").read_text(encoding="utf-8"))
STORE = pathlib.Path(os.environ.get("STORE", "/store"))
DATA, RUNS, RELEASE = STORE / "data", STORE / "runs", STORE / "release"
RESULTS = ROOT / "results"
BASES = {c["name"]: c["revision"] for c in SETTINGS["base"]["candidates"]}
