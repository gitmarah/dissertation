"""Inference script called by the prototype server.

Usage:  python predict.py <image_path>
Prints one JSON object to stdout, e.g.
    {"success": true, "prediction": "a", "confidence": 0.88}
    {"success": false, "message": "No hand was detected in the image."}

The confidence is the forest's mean class probability for the predicted
letter, not a calibrated probability.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from landmarks import extract_landmark

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "asl_random_forest.pkl")

# The model was fitted on a DataFrame with columns f1..f42.
FEATURE_NAMES = [f"f{i}" for i in range(1, 43)]


def predict_image(image_path):
    features = extract_landmark(image_path)

    if features is None:
        return {
            "success": False,
            "message": "No hand was detected in the image.",
        }

    sample = pd.DataFrame([features], columns=FEATURE_NAMES)
    probabilities = model.predict_proba(sample)[0]
    best = probabilities.argmax()

    return {
        "success": True,
        "prediction": str(model.classes_[best]),
        "confidence": round(float(probabilities[best]), 4),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        sys.exit(2)

    print(json.dumps(predict_image(sys.argv[1])))
