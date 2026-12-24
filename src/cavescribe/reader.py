"""The reader: the model alone, behind a small web interface that only the front calls, with its key. On
the processor or on a graphics card, beside the front or on another machine.

Every reading is a job, started by one short request and followed by others: a reading on a processor
can last longer than a proxy lets one request last (Cloudflare: 100 seconds), or wait behind another
visitor's.

    POST /jobs/image  (multipart: file, kind = letter | screen)  ->  {"job", "ahead"}
    POST /jobs/ask    (json: question, context)                 ->  {"job", "ahead"}
    GET  /jobs/{job}  ->  {"state": waiting | reading | done | failed, "ahead"?, "result"?, "seconds"?}
    GET  /health      ->  {"device", "model", "run"}

Nothing is kept: each image is read in memory and dropped; a finished job is forgotten after 30 minutes.
"""

import hmac
import io
import os
import queue
import threading
import time
import uuid
from typing import Callable

import torch
from fastapi import FastAPI, Form, Header, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from factory.chat import CHAT_PROMPT
from factory.letter import LETTER_PROMPT

from .answers import parse
from .run_model import fit, inputs, load
from .settings import SETTINGS, STORE

DEVICE = os.environ.get("CAVESCRIBE_DEVICE", "cpu")
RUN = os.environ.get("CAVESCRIBE_RUN", "runs/published")
KEY = os.environ.get("READER_KEY", "")
MAX_PIXELS = SETTINGS["train"]["max_pixels"]
LIMIT = SETTINGS["evaluate"]["new_tokens"]
HELPER = ("You help someone with a conversation or a letter read from their own screen. Answer briefly, in "
          "the language of the question, using only the text given.")

model, proc = load(SETTINGS["train"]["base"], STORE / RUN / "adapter", DEVICE,
                   torch.bfloat16 if DEVICE == "cuda" else torch.float32)
app = FastAPI(title="Cavescribe reader")
GPU_LOCK = threading.Lock()  # one reading at a time; /health stays free to answer meanwhile


def allowed(key: str | None) -> None:
    if KEY and not hmac.compare_digest((key or "").encode(), KEY.encode()):
        raise HTTPException(401, "a key is needed")


def generate(image: Image.Image, prompt: str, limit: int) -> str:
    x, _ = inputs(proc, {"prompt": prompt, "answer": ""}, fit(image, MAX_PIXELS), False, DEVICE)
    with GPU_LOCK, torch.no_grad():
        out = model.generate(**x, max_new_tokens=limit, do_sample=False)
    return proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]


@app.get("/health")
def health():
    return {"device": DEVICE, "model": SETTINGS["train"]["base"], "run": RUN}


class Question(BaseModel):
    question: str
    context: str


JOBS: dict[str, dict] = {}
WORK: "queue.Queue[tuple[str, Callable[[], object]]]" = queue.Queue()
KEEP_S, MAX_WAITING = 1800, 12


def worker() -> None:
    """One reading at a time, in the order they came."""
    while True:
        job_id, task = WORK.get()
        job = JOBS.get(job_id)
        if job is None:
            continue
        job["state"], start = "reading", time.time()
        try:
            job["result"], job["state"] = task(), "done"
        except Exception as error:  # noqa: BLE001  the front shows the failure, the reader goes on
            job["error"], job["state"] = type(error).__name__, "failed"
        job["seconds"] = round(time.time() - start, 1)


threading.Thread(target=worker, daemon=True).start()


def ahead_of(job: dict) -> int:
    return sum(1 for j in list(JOBS.values()) if j["state"] in ("waiting", "reading") and j["created"] < job["created"])


def start_job(task: Callable[[], object]) -> dict:
    now = time.time()
    for old in [k for k, j in JOBS.items() if now - j["created"] > KEEP_S]:
        JOBS.pop(old, None)
    if sum(1 for j in JOBS.values() if j["state"] == "waiting") >= MAX_WAITING:
        raise HTTPException(503, "busy")
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"state": "waiting", "created": now}
    WORK.put((job_id, task))
    return {"job": job_id, "ahead": ahead_of(JOBS[job_id])}


def read_image(picture: Image.Image, kind: str):
    if kind == "letter":
        found = parse(generate(picture, LETTER_PROMPT, LIMIT["letter"]))
        return found[0] if found else {}
    return parse(generate(picture, CHAT_PROMPT, LIMIT["chat"]))


@app.post("/jobs/image")
async def start_image(file: UploadFile, kind: str = Form(...), x_reader_key: str | None = Header(None)):
    allowed(x_reader_key)
    if kind not in ("letter", "screen"):
        raise HTTPException(400, "kind: letter or screen")
    try:
        picture = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "not an image")
    return start_job(lambda: read_image(picture, kind))


@app.post("/jobs/ask")
async def start_ask(q: Question, x_reader_key: str | None = Header(None)):
    allowed(x_reader_key)
    return start_job(lambda: answer_question(q))


@app.get("/jobs/{job_id}")
async def job(job_id: str, x_reader_key: str | None = Header(None)):
    allowed(x_reader_key)
    found = JOBS.get(job_id)
    if found is None:
        raise HTTPException(404, "no such job")
    out = {k: found[k] for k in ("state", "result", "seconds", "error") if k in found}
    if found["state"] == "waiting":
        out["ahead"] = ahead_of(found)
    return out


def answer_question(q: Question) -> str:
    messages = [{"role": "system", "content": HELPER},
                {"role": "user", "content": f"{q.context[:12000]}\n\nQuestion: {q.question[:500]}"}]
    prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    x = proc(text=[prompt], return_tensors="pt").to(DEVICE)
    with GPU_LOCK, torch.no_grad(), model.disable_adapter():
        out = model.generate(**x, max_new_tokens=300, do_sample=False)
    return proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
