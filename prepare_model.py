"""
Utility script.

Run it after exporting the model artifact from the notebook.
It copies your saved LightGBM artifact to the path expected by the API.

Expected notebook artifact format:
{
    "model": best_model_lgb,
    "features": X_train.columns.tolist(),
    "threshold": 0.5
}
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import joblib


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="Path to best_model_lgb.pkl from the notebook")
    parser.add_argument("--target", default="models/model.pkl", help="Target path for API model")
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.target)
    if not source.exists():
        raise FileNotFoundError(f"Source model not found: {source}")

    artifact = joblib.load(source)
    if not isinstance(artifact, dict) or "model" not in artifact or "features" not in artifact:
        raise ValueError("Model file must be a dict with keys: model, features, threshold")

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    print(f"Model copied to {target}")
    print(f"Feature count: {len(artifact['features'])}")


if __name__ == "__main__":
    main()
