from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.model_handler import ModelHandler


MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")

app = FastAPI(
    title="SberAuto Conversion Prediction API",
    description="API for predicting target action probability for SberAuto website visits.",
    version="1.0.0",
)

handler: Optional[ModelHandler] = None


class PredictRequest(BaseModel):
    data: Dict[str, Any] = Field(
        ...,
        description="One website visit in the format close to ga_sessions",
    )


@app.on_event("startup")
def load_model() -> None:
    global handler
    handler = ModelHandler(MODEL_PATH)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": handler is not None,
        "model_path": MODEL_PATH,
        "feature_count": len(handler.features) if handler else 0,
    }


@app.post("/predict")
def predict(request: PredictRequest) -> Dict[str, Any]:
    if handler is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    return handler.predict_one(request.data)
