from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import joblib

from app.preprocessing import prepare_features


class ModelHandler:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}. "
                "Put the saved joblib artifact into models/model.pkl."
            )

        artifact = joblib.load(self.model_path)

        if isinstance(artifact, dict):
            self.model = artifact["model"]
            self.features = artifact["features"]
            self.threshold = artifact.get("threshold", 0.5)
            self.metrics = artifact.get("metrics", {})
        else:
            raise ValueError(
                "Unsupported model artifact. Expected dict with keys: "
                "model, features, threshold."
            )

    def predict_one(self, data: Dict[str, Any]) -> Dict[str, Any]:
        features_df = prepare_features(data, self.features)
        probability = float(self.model.predict_proba(features_df)[:, 1][0])
        prediction = int(probability >= self.threshold)
        return {
            "prediction": prediction,
            "probability": round(probability, 6),
            "threshold": self.threshold,
        }

    def predict_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        features_df = prepare_features(items, self.features)
        probabilities = self.model.predict_proba(features_df)[:, 1]
        return [
            {
                "prediction": int(prob >= self.threshold),
                "probability": round(float(prob), 6),
                "threshold": self.threshold,
            }
            for prob in probabilities
        ]
