"""The front: the page, the uploads, the cutting of a recording into screens, the joining; no model and
no graphics card, so it runs on a small server. It asks the reader (the model, on this machine or on
another one) for each image; when the reader is not connected, it still cuts and shows the screens, then
says that the reading is on demand, and how to reach out.

    READER_URL  where the reader answers (http://reader:8361 beside it, or the tunnel's address)
    READER_KEY  the key the reader asks for
    CONTACT     where a visitor writes to have the model brought online (empty: no address is shown)
    DEMO_URL    the full demo, always on (Hugging Face), linked when the reader is not connected

Every reading is a job: the page sends the file (POST /read, or /ask) and gets a job number at once,
then asks how it is going (GET /job/{job}) every two seconds. A recording read on a processor lasts
minutes, longer than many proxies let one request last (Cloudflare: 100 seconds).

A recording's screens are shown as soon as they are cut, and its conversation grows on the page as each
screen is read. Three demo files (generated, like every training example) let a visitor try it
without a file of their own; when the model is offline, the reading the model made
of each one on 2026-12-21 is shown instead, said to be recorded. The page's measured figures are read
from the evaluation's own result files, never typed.

Nothing is kept: an upload lives in memory, or in a temporary folder deleted when its job ends; a
finished job is forgotten after 30 minutes.
"""

import asyncio
import base64
import html
import io
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps
from pydantic import BaseModel

from .join import join

READER_URL = os.environ.get("READER_URL", "http://reader:8361").rstrip("/")
READER_KEY = os.environ.get("READER_KEY", "")
CONTACT = os.environ.get("CONTACT", "")
DEMO_URL = os.environ.get("DEMO_URL", "")
MAX_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))  # Cloudflare's free plan stops a request at 100 MB
CUTTING = asyncio.Semaphore(1)  # one recording cut at a time: it is the front's only heavy work
OFFLINE = ("The reading model on this page runs on demand, and it is not online right now."
           + (" The full demo is always on, on Hugging Face." if DEMO_URL else "")
           + (f" To have this one brought online, or to learn more, write to {CONTACT}." if CONTACT else ""))
PAGE = Path(__file__).with_name("page.html")
app = FastAPI(title="Cavescribe", docs_url=None, redoc_url=None, openapi_url=None)


def beside(name: str, in_repository: str) -> Path:
    """A folder next to this file in the image, or its place in the repository when run from there."""
    here = Path(__file__).with_name(name)
    return here if here.exists() else Path(__file__).resolve().parents[2] / in_repository


DEMO = beside("demo-files", "front/demo-files")  # generated examples and the readings made of them
DEMO_FILES = {"letter": ("letter.jpg", "image/jpeg"), "screen": ("screen.png", "image/png"),
              "recording": ("recording.mp4", "video/mp4")}
RESULTS = beside("results", "results")
STATIC = beside("static", "front/static")  # the link preview's picture and the home-screen icon
PAGE_HTML = PAGE.read_text(encoding="utf-8")
OURS, BASE = "ours-Qwen3.5-0.8B-test-second.json", "base-Qwen3.5-0.8B-test-messages-prompt.json"


def measured() -> dict | None:
    """The test part's headline figures, from the evaluation's own files: the base model told the format
    in its prompt (before), and the fine-tuned one (after)."""
    try:
        ours, base = (json.loads((RESULTS / name).read_text(encoding="utf-8")) for name in (OURS, BASE))
        share = lambda r, kind, key: r[kind]["total"]["%"][key]  # noqa: E731
        return {"chats": {"before": share(base, "chats", "text_exact"), "after": share(ours, "chats", "text_exact"),
                          "screens": ours["chats"]["total"]["examples"], "messages": ours["chats"]["total"]["messages"]},
                "letters": {"before": share(base, "letters", "fields_right"),
                            "after": share(ours, "letters", "fields_right"),
                            "letters": ours["letters"]["total"]["examples"], "fields": ours["letters"]["total"]["fields"]}}
    except (OSError, ValueError, KeyError, TypeError):
        return None


MEASURED = measured()

ACCESS_ID = os.environ.get("CF_ACCESS_CLIENT_ID", "")
ACCESS_SECRET = os.environ.get("CF_ACCESS_CLIENT_SECRET", "")

JOBS: dict[str, dict] = {}
TASKS: set[asyncio.Task] = set()  # kept here so that a running job is never collected
KEEP_S, MAX_ACTIVE, POLL_S, READ_LIMIT_S = 1800, 6, 2.0, 900
BUSY = "Several readings are already running on this page. Please try again in a minute."


class ReaderGone(Exception):
    """The reader stopped answering, or lost the job (restarted), or failed it."""


def headers() -> dict:
    """The reader's key, and Cloudflare Access's service token when the reader sits behind it."""
    out = {"X-Reader-Key": READER_KEY} if READER_KEY else {}
    if ACCESS_ID and ACCESS_SECRET:
        out |= {"CF-Access-Client-Id": ACCESS_ID, "CF-Access-Client-Secret": ACCESS_SECRET}
    return out


async def reader_health() -> dict | None:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{READER_URL}/health", headers=headers())
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


async def through_reader(client: httpx.AsyncClient, job: dict, path: str, **request) -> dict:
    """Starts a job on the reader and follows it to its end, in short requests."""
    try:
        r = await client.post(f"{READER_URL}{path}", headers=headers(), **request)
        r.raise_for_status()
        reader_job, deadline = r.json()["job"], time.time() + READ_LIMIT_S
        while time.time() < deadline:
            await asyncio.sleep(POLL_S)
            r = await client.get(f"{READER_URL}/jobs/{reader_job}", headers=headers())
            r.raise_for_status()
            state = r.json()
            job["ahead"] = state.get("ahead", 0)
            if state["state"] == "done":
                return state
            if state["state"] == "failed":
                raise ReaderGone(state.get("error"))
    except (httpx.HTTPError, KeyError, ValueError) as error:
        raise ReaderGone(type(error).__name__) from error
    raise ReaderGone("too long")


def thumbnail(path: Path) -> str:
    image = Image.open(path).convert("RGB")
    image.thumbnail((360, 780))  # sharp at the strip's height on a phone, and readable when opened
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def redrawn(data: bytes) -> bytes:
    """A visitor's picture drawn again as a plain PNG, upright (the phone's rotation applied) and at most
    2400 pixels on a side (the model sees about 650,000 pixels): the reader never opens a file a visitor
    sent, only pixels the front wrote."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image.thumbnail((2400, 2400), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def offline(job: dict) -> None:
    """The model is not online (or went away): what was done without it stays, the screens and any part
    already read."""
    job.update(state="done", reader="offline", message=OFFLINE, demo=DEMO_URL or None)


def new_job(kind: str) -> tuple[str, dict]:
    now = time.time()
    for old in [k for k, j in JOBS.items() if now - j["started"] > KEEP_S]:
        JOBS.pop(old, None)
    if sum(1 for j in JOBS.values() if j["state"] not in ("done", "failed")) >= MAX_ACTIVE:
        raise HTTPException(503, BUSY)
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"kind": kind, "state": "waiting", "started": now}
    return job_id, JOBS[job_id]


def launch(job: dict, work) -> None:
    async def run():
        try:
            await work
        except Exception as error:  # noqa: BLE001  shown to the visitor as a failure, never a crash
            job.update(state="failed", error=type(error).__name__)
        finally:
            job.setdefault("seconds", {})["total"] = round(time.time() - job["started"], 1)
    task = asyncio.create_task(run())
    TASKS.add(task)
    task.add_done_callback(TASKS.discard)


async def read_recording(job: dict, folder: Path) -> None:
    from cutter.params import Params
    from cutter.pipeline import cut
    try:
        job["state"] = "cutting"
        async with CUTTING:
            manifest = await asyncio.to_thread(cut, folder / "recording.mp4", folder / "cut", Params())
        pages = [folder / "cut" / p["file"] for p in manifest["pages"]]
        job["thumbnails"] = await asyncio.to_thread(lambda: [thumbnail(p) for p in pages])  # shown at once
        job.update(state="cut", screens=len(pages), skipped=len(manifest.get("gaps", [])),  # parts not followed
                   seconds={"cut": round(time.time() - job["started"], 1)})
        health = await reader_health()
        if not health:
            return offline(job)
        job.update(state="reading", read=0, device=health.get("device"))
        screens, read_start = [], time.time()
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                for p in pages:
                    state = await through_reader(client, job, "/jobs/image", data={"kind": "screen"},
                                                 files={"file": ("image.png", p.read_bytes(), "image/png")})
                    screens.append(state["result"])
                    job.update(read=len(screens), partial=join(screens))  # the conversation so far
        except ReaderGone:  # the reader went away while reading: the screens are still shown
            return offline(job)
        read_s = round(time.time() - read_start, 1)
        job["seconds"] |= {"read": read_s, "per_screen": round(read_s / max(1, len(screens)), 1)}
        job.update(state="done", reader="online", conversation=join(screens))
        job.pop("partial", None)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


async def read_one(job: dict, data: bytes, kind: str) -> None:
    health = await reader_health()
    if not health:
        return offline(job)
    job.update(state="reading", device=health.get("device"), screens=1)
    picture = await asyncio.to_thread(redrawn, data)
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            state = await through_reader(client, job, "/jobs/image", data={"kind": kind},
                                         files={"file": ("image.png", picture, "image/png")})
    except ReaderGone:
        return offline(job)
    job.update({"state": "done", "reader": "online", "fields" if kind == "letter" else "conversation": state["result"]})


@app.get("/")
def page(request: Request):
    """The page, its link preview pointing at this very address (a preview's picture needs a full address)."""
    host = request.headers.get("host", "")
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
    origin = f"{scheme}://{host}" if re.fullmatch(r"[A-Za-z0-9.-]+(:\d+)?", host) and scheme in ("http", "https") else ""
    return HTMLResponse(PAGE_HTML.replace("__ORIGIN__", html.escape(origin, quote=True)))


@app.get("/og.png")
def preview_picture():
    return FileResponse(STATIC / "og.png", media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/icon.png")
def icon():
    return FileResponse(STATIC / "icon.png", media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/status")
async def status():
    health = await reader_health()
    return {"reader": "online" if health else "offline", "device": (health or {}).get("device"),
            "model": (health or {}).get("model"), "message": None if health else OFFLINE, "demo": DEMO_URL or None,
            "contact": CONTACT, "max_mb": MAX_MB, "measured": MEASURED,
            "examples": sorted(k for k, (name, _) in DEMO_FILES.items() if (DEMO / name).exists())}


@app.get("/example/{kind}")
def example(kind: str):
    """A generated example to try the page with (like every training example: no real person's file)."""
    if kind not in DEMO_FILES or not (DEMO / DEMO_FILES[kind][0]).exists():
        raise HTTPException(404, "No such example.")
    name, media = DEMO_FILES[kind]
    return FileResponse(DEMO / name, media_type=media, filename=name)


@app.get("/example/{kind}/reading")
def example_reading(kind: str):
    """The reading the model made of that example on 2026-12-21 (on a laptop's processor), shown when the
    model is offline and said to be recorded."""
    path = DEMO / f"{kind}.json"
    if kind not in DEMO_FILES or not path.exists():
        raise HTTPException(404, "No such reading.")
    return FileResponse(path, media_type="application/json")


@app.post("/read")
async def read(file: UploadFile, kind: str = Form(...)):
    if kind not in ("letter", "screen", "recording"):
        raise HTTPException(400, "kind: letter, screen or recording")
    data = await file.read(MAX_MB * 2**20 + 1)
    if len(data) > MAX_MB * 2**20:
        raise HTTPException(413, f"files up to {MAX_MB} MB")
    if kind != "recording":
        try:
            Image.open(io.BytesIO(data)).verify()
        except Exception:
            raise HTTPException(400, "This file is not a picture.")
    job_id, job = new_job(kind)
    if kind == "recording":
        folder = Path(tempfile.mkdtemp(prefix="cavescribe-"))
        (folder / "recording.mp4").write_bytes(data)
        launch(job, read_recording(job, folder))
    else:
        launch(job, read_one(job, data, kind))
    return {"job": job_id}


@app.get("/job/{job_id}")
async def follow(job_id: str, thumbnails: int = 1):
    """How a job is going: a recording's small pictures as soon as it is cut (the page then asks without
    them, `thumbnails=0`), the conversation read so far, then the reading at its end."""
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "This reading is no longer here (the page was restarted). Please send it again.")
    return {k: v for k, v in job.items() if k != "started" and (thumbnails or k != "thumbnails")}


class Question(BaseModel):
    question: str
    context: str


@app.post("/ask")
async def ask(q: Question):
    job_id, job = new_job("ask")

    async def work():
        if not await reader_health():
            return job.update(state="done", reader="offline", answer=OFFLINE)
        job["state"] = "reading"
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                state = await through_reader(client, job, "/jobs/ask", json=q.model_dump())
        except ReaderGone:
            return job.update(state="done", reader="offline", answer=OFFLINE)
        job.update(state="done", reader="online", answer=state["result"], seconds={"answer": state.get("seconds")})
    launch(job, work())
    return {"job": job_id}
