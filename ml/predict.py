import sys
import json
import math
import joblib
import pandas as pd
from pathlib import Path
from landmarks import extract_landmark, to_features

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "asl_random_forest.pkl")


def validate_hint(points):
    """Browser landmarks [[x, y], ...] (21 pixel points) as tuples, or None."""
    try:
        hint = [(float(x), float(y)) for x, y in points]
    except (ValueError, TypeError):
        return None
    if len(hint) != 21 or not all(map(math.isfinite, sum(hint, ()))):
        return None
    return hint


def parse_hint(text):
    """validate_hint for a JSON string."""
    try:
        return validate_hint(json.loads(text))
    except ValueError:
        return None


def predict_image(image_path, hint=None):
    """Classify the hand in the image.

    `hint` is the browser's live-tracked landmarks for this frame (21 (x, y)
    pixel points). When given, they are the main source of the features and
    the image is not searched; detection on the image is the fallback.
    """
    if hint is not None:
        features, source = to_features(hint), "browser"
    else:
        features, source = extract_landmark(image_path), "image"

    if features is None:
        return {
            "success": False,
            "message": "No hand was detected in the image.",
            "features": features
        }

    # Match the column names the model was trained with (silences the warning)
    if hasattr(model, "feature_names_in_"):
        X = pd.DataFrame([features], columns=model.feature_names_in_)
    else:
        X = [features]

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = max(probabilities)

    return {
        "success": True,
        "prediction": str(prediction),   # numpy types aren't JSON-serialisable
        "confidence": round(float(confidence), 4),
        "landmark_source": source,
        "features": [float(f) for f in features]
    }


if __name__ == "__main__":
    # Usage: python predict.py IMAGE [--hint-stdin]
    # With --hint-stdin, browser landmarks are read as JSON from stdin.
    image_path = sys.argv[1]
    hint = parse_hint(sys.stdin.read()) if "--hint-stdin" in sys.argv else None
    result = predict_image(image_path, hint)
    print(json.dumps(result))
