"""FastAPI wrapper around the fake-review detector.

Run from the project root:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import DEFAULT_MODEL
from src.predict import FakeReviewDetector

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.detector = FakeReviewDetector(MODEL_PATH)
        app.state.load_error = None
    except Exception as exc:  # keep the server up so /health can report it
        app.state.detector = None
        app.state.load_error = str(exc)
    yield


app = FastAPI(
    title="Fake Review Detector",
    description="Scores a product/hotel review as likely genuine or likely fake.",
    version="1.0.0",
    lifespan=lifespan,
)


class ReviewIn(BaseModel):
    text: Annotated[str, Field(min_length=5, max_length=10_000)]
    top_k: Annotated[int, Field(ge=0, le=30)] = 8


class FeatureOut(BaseModel):
    feature: str
    contribution: float
    direction: str


class PredictionOut(BaseModel):
    label: str
    is_fake: bool
    band: str
    probability_fake: float
    confidence: float
    threshold: float
    top_features: list[FeatureOut]
    stylometrics: dict


@app.get("/health")
def health() -> dict:
    loaded = getattr(app.state, "detector", None) is not None
    return {
        "status": "ok" if loaded else "model_not_loaded",
        "model_path": str(MODEL_PATH),
        "error": getattr(app.state, "load_error", None),
    }


@app.post("/predict", response_model=PredictionOut)
def predict(payload: ReviewIn) -> dict:
    detector = getattr(app.state, "detector", None)
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not loaded. Train one with "
                "`py -m src.train --data data/raw/reviews.csv` "
                f"or set MODEL_PATH. ({getattr(app.state, 'load_error', '')})"
            ),
        )
    return detector.predict(payload.text, top_k=payload.top_k).to_dict()
