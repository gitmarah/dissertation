import sys
import json
import joblib
from pathlib import Path
from landmarks import extract_landmark

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "asl_random_forest.pkl")


# def predict_image(image_path):
#     features = extract_landmark(image_path)

#     print("Number of features:", len(features), file=sys.stderr)
#     print("Features:", features, file=sys.stderr)

#     if isinstance(features, str):
#         return {
#             "success": False,
#             "message": "No hand was detected in the image."
#         }

#     prediction = model.predict([features])[0]

#     probabilities = model.predict_proba([features])[0]

#     classes = model.classes_

#     confidence = max(probabilities)

#     return {
#         "success": True,
#         "prediction": prediction,
#         "confidence": round(float(confidence), 4)
#     }

def predict_image(image_path):
    features = extract_landmark(image_path)

    if isinstance(features, str):
        return {
            "success": False,
            "message": "No hand was detected in the image."
        }

    prediction = model.predict([features])[0]
    probabilities = model.predict_proba([features])[0]
    confidence = max(probabilities)

    return {
        "success": True,
        "prediction": prediction,
        "confidence": round(float(confidence), 4),
        "features": features
    }


if __name__ == "__main__":
    image_path = sys.argv[1]

    result = predict_image(image_path)

    print(json.dumps(result))
