
import joblib
import pandas as pd
from pathlib import Path

from src.data_processing import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "failure_pipeline_v3.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Please train the model first."
        )

    saved_data = joblib.load(MODEL_PATH)

    return (
        saved_data["model"],
        saved_data["threshold"],
        saved_data["model_name"]
    )


def predict_failure(machine_data):
    model, threshold, model_name = load_model()

    input_data = pd.DataFrame(
        [machine_data],
        columns=FEATURE_COLUMNS
    )

    probabilities = model.predict_proba(input_data)[0]

    failure_index = list(model.classes_).index(1)
    failure_probability = float(probabilities[failure_index])

    prediction = int(failure_probability >= threshold)

    return {
        "prediction": prediction,
        "status": (
            "Potential Failure Detected"
            if prediction == 1
            else "No Failure Detected"
        ),
        "failure_probability": failure_probability,
        "threshold": threshold,
        "model_name": model_name
    }
