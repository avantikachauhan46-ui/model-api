"""
main.py
FastAPI application that wraps a trained scikit-learn model
(Iris species classifier) and exposes it via REST endpoints.

Endpoints:
    GET  /health        -> liveness / model status check
    GET  /              -> basic API info
    POST /predict        -> run inference on one or more samples
"""

import logging
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import (
    PredictRequest,
    PredictResponse,
    Prediction,
    HealthResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("model-api")

MODEL_PATH = Path(__file__).parent / "model.joblib"

app = FastAPI(
    title="Iris Classifier API",
    description="A simple ML inference API serving a scikit-learn RandomForest model.",
    version="1.0.0",
)

# Allow browser-based clients to call this API (adjust origins for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Loaded once at startup, reused across requests
_artifact = None


@app.on_event("startup")
def load_model():
    global _artifact
    if not MODEL_PATH.exists():
        logger.error(f"Model file not found at {MODEL_PATH}")
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Run train_model.py first."
        )
    _artifact = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully.")


@app.get("/", tags=["meta"])
def root():
    return {
        "service": "Iris Classifier API",
        "docs": "/docs",
        "health": "/health",
        "predict_endpoint": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return HealthResponse(status="ok", model_loaded=_artifact is not None)


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest):
    if _artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    model = _artifact["model"]
    target_names = _artifact["target_names"]

    try:
        X = np.array(
            [
                [
                    sample.sepal_length,
                    sample.sepal_width,
                    sample.petal_length,
                    sample.petal_width,
                ]
                for sample in request.instances
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input data: {e}")

    if X.shape[0] == 0:
        raise HTTPException(status_code=400, detail="No instances provided.")

    preds = model.predict(X)
    probas = model.predict_proba(X)

    results = []
    for pred_idx, proba_row in zip(preds, probas):
        prob_dict = {
            target_names[i]: round(float(p), 4) for i, p in enumerate(proba_row)
        }
        results.append(
            Prediction(
                predicted_class=target_names[pred_idx],
                predicted_class_index=int(pred_idx),
                probabilities=prob_dict,
            )
        )

    return PredictResponse(predictions=results)
