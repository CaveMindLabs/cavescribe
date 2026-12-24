"""Loading a model (a base, or a base with its trained adapter), shaping an example into its inputs,
and asking for an answer: shared by training and evaluation."""

import json
import math
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .settings import BASES, DATA, SETTINGS

END = "<|im_end|>\n"


def fit(image: Image.Image, max_pixels: int) -> Image.Image:
    """The image reduced (never enlarged) until width x height <= max_pixels, as the model will see it."""
    w, h = image.size
    if w * h <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / (w * h))
    return image.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.LANCZOS)


def rows(kind: str, split: str, count: int | None = None) -> list[dict]:
    """The examples of a kind ("chats", "letters") and split, the first count of them."""
    out = []
    with open(DATA / kind / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if count and len(out) >= count:
                break
    return out


def image_of(row: dict, max_pixels: int) -> Image.Image:
    return fit(Image.open(DATA / row["image"]).convert("RGB"), max_pixels)


def inputs(proc, row: dict, image: Image.Image, with_answer: bool, device: str):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]}]
    prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    text = prompt + row["answer"] + END if with_answer else prompt
    x = proc(text=[text], images=[image], return_tensors="pt").to(device)
    if not with_answer:
        return x, None
    start = proc(text=[prompt], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = x["input_ids"].clone()
    labels[:, :start] = -100
    return x, labels


def load(base: str, adapter: Path | None = None, device: str = "cuda", dtype=torch.bfloat16):
    model = AutoModelForImageTextToText.from_pretrained(base, revision=BASES[base], dtype=dtype,
                                                        device_map=device if device != "cpu" else None)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, AutoProcessor.from_pretrained(base, revision=BASES[base])


@torch.no_grad()
def answer(model, proc, row: dict, max_pixels: int, device: str = "cuda") -> str:
    x, _ = inputs(proc, row, image_of(row, max_pixels), False, device)
    limit = SETTINGS["evaluate"]["new_tokens"][row["kind"]]
    out = model.generate(**x, max_new_tokens=limit, do_sample=False)
    return proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
