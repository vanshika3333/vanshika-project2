from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/liver_model.pkl")


def load_model_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} was not found. Run `python src/train_model.py` first."
        )

    return joblib.load(MODEL_PATH)


def predict_liver_risk(patient_data: dict) -> dict:
    bundle = load_model_bundle()
    model = bundle["model"]
    feature_names = bundle["feature_names"]

    patient_df = pd.DataFrame([patient_data], columns=feature_names)
    prediction = int(model.predict(patient_df)[0])
    probability = float(model.predict_proba(patient_df)[0][1])

    return {
        "prediction": prediction,
        "risk_probability": probability,
        "label": "Liver disease risk" if prediction == 1 else "Lower liver disease risk",
        "best_model_name": bundle["best_model_name"],
    }
