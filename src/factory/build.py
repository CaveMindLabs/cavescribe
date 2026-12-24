"""Writes the examples: each image, and one line of its answer in a JSON-lines file per split.

    bash scripts/lab.sh --cpu python -m factory.build samples          # a few of each, to look at
    bash scripts/lab.sh --cpu python -m factory.build all              # every split, the counts of settings.toml
    bash scripts/lab.sh --cpu python -m factory.build chats train 100  # one kind, one split

Into /store/data/<kind>/<split>/ and /store/data/<kind>/<split>.jsonl. The seed of each example is
fixed by its kind, its split and its number: the same command draws the same images.
"""

import json
import os
import sys
from multiprocessing import Pool

from PIL import Image

from cavescribe.settings import DATA, ROOT, SETTINGS

from . import chat, letter

KINDS = {"chats": (chat.make, "png"), "letters": (letter.make, "jpg")}
BASE = {"train": 1_000_000, "dev": 2_000_000, "test": 3_000_000, "samples": 9_000_000}
OFFSET = {"chats": 0, "letters": 500_000}


def one(job: tuple) -> dict:
    kind, split, index = job
    make, ext = KINDS[kind]
    seed = BASE[split] + OFFSET[kind] + index
    example = make(seed, "train" if split == "samples" else split)
    name = f"{index:06d}.{ext}"
    folder = DATA / kind / split
    if ext == "jpg":
        example["image"].save(folder / name, quality=example.pop("quality"))
    else:
        example["image"].save(folder / name)
    row = {"id": f"{kind}-{split}-{index:06d}", "image": f"{kind}/{split}/{name}", "kind": kind[:-1], "split": split,
           "seed": seed, **{k: v for k, v in example.items() if k not in ("image", "quality")}}
    return row


def build(kind: str, split: str, count: int) -> None:
    (DATA / kind / split).mkdir(parents=True, exist_ok=True)
    jobs = [(kind, split, i) for i in range(count)]
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool, open(DATA / kind / f"{split}.jsonl", "w", encoding="utf-8") as out:
        for k, row in enumerate(pool.imap(one, jobs, chunksize=4), 1):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 500 == 0 or k == count:
                print(f"{kind} {split}: {k} of {count}", flush=True)


def sheet() -> None:
    """The samples side by side, small, in one picture: runs/samples.jpg (outside git)."""
    tiles = []
    for kind in KINDS:
        for line in open(DATA / kind / "samples.jsonl", encoding="utf-8"):
            image = Image.open(DATA / json.loads(line)["image"]).convert("RGB")
            image.thumbnail((360, 800))
            tiles.append(image)
    columns, w, h = 7, 370, 810
    rows = (len(tiles) + columns - 1) // columns
    out = Image.new("RGB", (columns * w, rows * h), (255, 255, 255))
    for k, tile in enumerate(tiles):
        out.paste(tile, ((k % columns) * w + 5, (k // columns) * h + 5))
    (ROOT / "runs").mkdir(exist_ok=True)
    out.save(ROOT / "runs" / "samples.jpg", quality=88)
    print("runs/samples.jpg", out.size)


if __name__ == "__main__":
    what = sys.argv[1]
    counts = SETTINGS["factory"]
    if what == "samples":
        build("chats", "samples", 8)
        build("letters", "samples", 6)
        sheet()
    elif what == "all":
        for kind in KINDS:
            for split, count in counts[kind].items():
                build(kind, split, count)
    else:
        build(what, sys.argv[2], int(sys.argv[3]))
