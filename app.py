"""MenuSnap web app (FastAPI). Cloud Run entrypoint: uvicorn app:app --host 0.0.0.0 --port $PORT

Users always get the production pipeline (mode C: estimate + RAG, optimizer, generator,
tool-assisted critic, deterministic verification). Modes A and B exist only inside
menusnap/pipeline.py for the ablation study in eval/run_live.py; the public API cannot select them.
"""

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from menusnap.agents import researcher
from menusnap.llm import LLM, MODEL, VertexEmbedder
from menusnap.pipeline import run
from menusnap.schemas import Goals

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"}
MEAL_STYLES = {"any", "solo", "sharing", "light"}
PORTION_PROFILES = {"small", "regular", "large"}
PRODUCTION_MODE = "C"  # fixed: a "mode" field sent by a client is ignored

log = logging.getLogger("menusnap")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # litellm takes a few seconds to import; do it before the first request needs it.
    threading.Thread(target=lambda: __import__("litellm"), daemon=True).start()
    # One non-blocking researcher call so the first user request finds a warm process (errors ignored).
    if os.environ.get("MENUSNAP_WARMUP", "1") != "0":
        threading.Thread(target=lambda: researcher.warm_up(llm), daemon=True).start()
    yield


app = FastAPI(title="MenuSnap", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

# Swapped for fakes in tests.
llm = LLM()
embedder = VertexEmbedder()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "model": MODEL}


@app.get("/api/sample")
def sample() -> dict:
    return {"menu_text": (STATIC / "sample_menu.txt").read_text(encoding="utf-8"),
            "goals": {"max_kcal": 900, "min_protein_g": 35, "budget": 30, "preferences": "no peanuts", "meal_style": "any",
                      "portion_profile": "regular"}}


def _number(value: str | None, name: str, low: float, high: float) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        x = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number.")
    if not low <= x <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}.")
    return x


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"status": "error", "message": message}, status_code=status)


@app.post("/api/recommend")
async def recommend(
    menu_text: str = Form(""),
    max_kcal: str = Form(""),
    min_protein_g: str = Form(""),
    budget: str = Form(""),
    preferences: str = Form(""),
    meal_style: str = Form("any"),
    portion_profile: str = Form("regular"),
    use_demo_image: str = Form(""),
    image: UploadFile | None = File(None),
):
    if portion_profile not in PORTION_PROFILES:
        return _error(400, "portion_profile must be small, regular or large.")
    try:
        goals = Goals(
            max_kcal=_number(max_kcal, "Max kcal", 50, 10000),
            min_protein_g=_number(min_protein_g, "Min protein", 1, 500),
            budget=_number(budget, "Budget", 0.5, 100000),
            preferences=[p.strip() for p in preferences.replace("，", ",").split(",") if p.strip()][:10],
            meal_style=meal_style if meal_style in MEAL_STYLES else "any",
            portion_profile=portion_profile,
        )
    except ValueError as e:
        return _error(400, str(e))

    image_bytes, mime = None, "image/png"
    if use_demo_image:
        image_bytes = (STATIC / "demo_menu.png").read_bytes()
    elif image is not None and image.filename:
        mime = (image.content_type or "").lower()
        if mime not in IMAGE_TYPES:
            return _error(400, "Upload a PNG, JPEG, WEBP or HEIC photo.")
        image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
        if len(image_bytes) > MAX_IMAGE_BYTES:
            return _error(413, "The photo is larger than 8 MB.")
    text = menu_text.strip()[:6000] or None
    if not image_bytes and not text:
        return _error(400, "Upload a menu photo or type a few dishes.")

    try:
        # Plain function; FastAPI runs it in a worker thread so the event loop stays free.
        from starlette.concurrency import run_in_threadpool
        result = await run_in_threadpool(run, llm, embedder, goals, PRODUCTION_MODE, text, image_bytes, mime)
    except Exception:
        log.exception("pipeline failed")
        return _error(500, "Something went wrong while building your recommendation. Please try again.")
    return JSONResponse(result)


if __name__ == "__main__":
    # Local shortcut: `uv run python app.py`. Cloud Run uses `uvicorn app:app --host 0.0.0.0 --port $PORT`.
    import os

    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"MenuSnap running at http://localhost:{port}")
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)
