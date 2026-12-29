"""API for the web demo, used by the Next.js frontend.

Run from web/backend:  uvicorn main:app --reload --port 8000
"""
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from inference import predict
from labels import CLASS_INFO, CLASSES, MODEL_INFO

APP_DIR = Path(__file__).parent
RESULTS = json.loads((APP_DIR / "results.json").read_text())

app = FastAPI(title="NEU Steel Defect Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo only, the Next.js dev server can run on any port
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/meta")
def meta():
    return {
        "classes": CLASSES,
        "class_info": CLASS_INFO,
        "models": [{"id": k, **v} for k, v in MODEL_INFO.items()],
        "results": RESULTS,
    }


@app.post("/api/predict")
async def predict_endpoint(file: UploadFile = File(...), model: str = Form("custom_cnn")):
    if model not in MODEL_INFO:
        raise HTTPException(400, f"unknown model: {model}")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    try:
        result = predict(data, model)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"could not process image: {exc}") from exc
    return JSONResponse(result)


@app.get("/api/health")
def health():
    return {"status": "ok"}

