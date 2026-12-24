"""Brings the models' files into /store, each at a fixed version (settings.toml).

    bash scripts/lab.sh --cpu python -m cavescribe.fetch            # what the reader needs: Qwen3.5-0.8B and
                                                                    # the trained adapter, about 1.8 GB
    bash scripts/lab.sh --cpu python -m cavescribe.fetch --bases    # every candidate base model (the first look)
"""

import sys
import time

from huggingface_hub import snapshot_download

from .settings import BASES, RUNS, SETTINGS

FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt"]


def base(name: str) -> None:
    start = time.time()
    path = snapshot_download(name, revision=BASES[name], allow_patterns=FILES)
    print(f"{name} at {BASES[name][:8]}: {path} ({time.time() - start:.0f} s)", flush=True)


def adapter() -> None:
    """The published adapter, as a run like any other: runs/published."""
    published = SETTINGS["publish"]
    name = f"{published['owner']}/{published['model']}"
    path = snapshot_download(name, revision=published["revision"], local_dir=RUNS / "published" / "adapter",
                             allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    print(f"{name} at {published['revision'][:8]}: {path}", flush=True)


if __name__ == "__main__":
    if "--bases" in sys.argv:
        for candidate in BASES:
            base(candidate)
    else:
        base(SETTINGS["train"]["base"])
        adapter()
