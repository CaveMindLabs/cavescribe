"""Publishes a trained reader to Hugging Face: the adapter, its page (cards/MODEL_CARD.md), the license,
two generated examples and the demo video's picture.

    bash scripts/lab.sh --cpu python -m cavescribe.publish runs/<run>
    bash scripts/lab.sh --cpu python -m cavescribe.publish            # the page alone, the adapter untouched

HF_TOKEN in .env: a key that can write to the account named in settings.toml, [publish]. A new repository
starts private; making it public is a choice made on its own page.
"""

import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # the older way of sending, the one a slow connection finishes

from huggingface_hub import CommitOperationAdd, HfApi  # noqa: E402

from .settings import ROOT, SETTINGS, STORE  # noqa: E402

PAGE = {"README.md": "cards/MODEL_CARD.md", "LICENSE.md": "LICENSE.md", "examples/letter.jpg": "docs/examples/letter.jpg",
        "examples/chat.png": "front/demo-files/screen.png", "examples/video.jpg": "docs/shots/video.jpg"}


def main() -> None:
    name = f"{SETTINGS['publish']['owner']}/{SETTINGS['publish']['model']}"
    api = HfApi()
    api.create_repo(name, private=True, exist_ok=True)
    files = {there: str(ROOT / here) for there, here in PAGE.items()}
    if len(sys.argv) > 1:
        folder = STORE / sys.argv[1] / "adapter"
        # The Hub wants the task named in the configuration; training leaves it empty.
        config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8")) | {"task_type": "CAUSAL_LM"}
        files |= {"adapter_config.json": json.dumps(config, indent=2).encode(), "adapter_model.safetensors": str(folder / "adapter_model.safetensors")}
    done = api.create_commit(repo_id=name, operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()],
                             commit_message="The adapter, its page, its license, two examples" if len(sys.argv) > 1 else "The model's page")
    print("published:", name, done.oid)


if __name__ == "__main__":
    main()
