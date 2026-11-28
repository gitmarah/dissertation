import sys
import json
import joblib
import pandas as pd
from pathlib import Path
from landmarks import extract_landmark

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "asl_random_forest.pkl")


def predict_image(image_path):
    features = extract_landmark(image_path)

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
        "features": [float(f) for f in features]
    }


if __name__ == "__main__":
    image_path = sys.argv[1]
    result = predict_image(image_path)
    print(json.dumps(result))
