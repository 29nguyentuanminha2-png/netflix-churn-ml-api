from pathlib import Path
import joblib
import pandas as pd

# netflix-churn-ml/
# ├─ inference/
# │   └─ predictor.py
# ├─ models/
# │   └─ model.joblib

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

_model = None


def load_model():
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

        _model = joblib.load(MODEL_PATH)
        print(type(_model))
        print(_model)

    return _model


def predict(input_data: dict):
    model = load_model()

    df = pd.DataFrame([input_data])

    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0][1]

    return {
        "prediction": int(pred),
        "churn_probability": float(proba)
    }