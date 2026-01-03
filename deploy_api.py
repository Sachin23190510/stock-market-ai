from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
from pathlib import Path

# -----------------------------------------------------------------------------
# App initialization
# -----------------------------------------------------------------------------
app = FastAPI(title="Stock Market AI – Cross Sectional Model")

# -----------------------------------------------------------------------------
# Model loading (at startup)
# -----------------------------------------------------------------------------
MODEL_PATH = Path("models/cross_sectional_gbm_joblib.joblib")

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model file not found at {MODEL_PATH.resolve()}. "
        "Ensure the training step has been executed before deployment."
    )

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model: {e}")

# -----------------------------------------------------------------------------
# Health check
# -----------------------------------------------------------------------------
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_type": type(model).__name__
    }

# -----------------------------------------------------------------------------
# Prediction endpoint
# -----------------------------------------------------------------------------
@app.post("/predict")
def predict(features: list[float]):
    """
    Expects a flat list of numerical features in the same order
    used during model training.
    """

    try:
        X = np.array(features, dtype=float).reshape(1, -1)
        probability = model.predict_proba(X)[0, 1]

        return {
            "prediction": int(probability >= 0.5),
            "probability": float(probability)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
