"""Local CPU demo and API. Start with python -m uvicorn service.app:app."""
from contextlib import asynccontextmanager
from pathlib import Path
import base64
import io
import os
import time
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from minecd.serve import Detector

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 2048 * 2048
state = {}

@asynccontextmanager
async def lifespan(app):
    model_path = Path(os.environ.get("MODEL", str(ROOT / "artifacts/model.onnx")))
    try:
        state["detector"] = Detector(model_path, threads=int(os.environ.get("ORT_THREADS", "2")))
    except Exception:
        # Never substitute a fallback predictor or return fabricated outputs.
        state["detector"] = None
    yield
    state.clear()

app = FastAPI(title="Mine Change Detection", version="1.0", lifespan=lifespan)
app.mount("/samples", StaticFiles(directory=ROOT / "service/samples"), name="samples")

def read_image(upload):
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB.")
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as img:
            if img.width * img.height > MAX_PIXELS or max(img.size) > 2048:
                raise HTTPException(413, "Maximum image dimensions: 2048 × 2048.")
            return np.array(img.convert("RGB"))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Upload a readable PNG or JPEG image.")

def png(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()

@app.get("/health")
def health():
    detector = state.get("detector")
    if detector is None:
        return {"ok": False, "message": "Trained model unavailable. Place model.onnx and model.json in artifacts/ and restart."}
    return {"ok": True, "model": detector.card}

@app.post("/predict")
def predict(before: UploadFile = File(...), after: UploadFile = File(...),
            metres_per_pixel: float = Form(1.2, gt=0, le=30)):
    detector = state.get("detector")
    if detector is None:
        raise HTTPException(503, "Trained model unavailable. Download the ONNX weights and restart.")
    a, b = read_image(before), read_image(after)
    if a.shape != b.shape:
        raise HTTPException(422, "Both images must have identical dimensions.")
    if min(a.shape[:2]) < 64:
        raise HTTPException(422, "Images must be at least 64 pixels on each side.")
    start = time.perf_counter()
    mask, numbers = detector.report(a, b, metres_per_pixel)
    # Do not present the original unvalidated excess-green heuristic as a result.
    numbers.pop("plants_lost_ha", None)
    numbers.pop("plants_gained_ha", None)
    numbers.update(milliseconds=round(1000 * (time.perf_counter() - start), 1),
                   changed_pixels=int(mask.sum()), total_pixels=int(mask.size),
                   metres_per_pixel=metres_per_pixel,
                   width=int(mask.shape[1]), height=int(mask.shape[0]))
    return dict(numbers, mask_png=png((mask * 255).astype(np.uint8)))

@app.get("/", response_class=HTMLResponse)
def page():
    return (ROOT / "service/demo.html").read_text(encoding="utf-8")
