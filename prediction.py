import joblib
import pandas as pd
from pathlib import Path

from src.data_processing import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "failure_pipeline.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train it first.")
    return joblib.load(MODEL_PATH)


def predict_failure(machine_data):
    model = load_model()
    input_data = pd.DataFrame([machine_data], columns=FEATURE_COLUMNS)

    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]
    failure_index = list(model.classes_).index(1)

    return {
        "prediction": prediction,
        "status": (
            "Potential Failure Detected"
            if prediction == 1
            else "No Failure Detected"
        ),
        "failure_probability": float(probabilities[failure_index])
    }
