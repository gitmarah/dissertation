"""Recognise the letter signed by the hand in one image.

The server uses predict_image through worker.py. To try it by hand:
  python ml/inference/predict.py IMAGE
  python ml/inference/predict.py IMAGE --landmarks-stdin
With --landmarks-stdin, browser landmarks are read as JSON from stdin.
"""
import json
import math
import sys
from pathlib import Path

# Make the ml/ folder importable when this file is run directly as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from pipeline.landmarks import extract_landmark, to_features  # noqa: E402
from pipeline.paths import MODELS_DIR  # noqa: E402

NUM_LANDMARKS = 21


def build_mlp(n_classes):
    """The network trained in train_mlp.ipynb (the layers must match it)."""
    return nn.Sequential(
        nn.Linear(42, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, n_classes),
    )


# The trained model is loaded once, when this file is first imported
checkpoint = torch.load(MODELS_DIR / "asl_mlp.pt", weights_only=True)
CLASSES = checkpoint["classes"]
model = build_mlp(len(CLASSES))
model.load_state_dict(checkpoint["state_dict"])
model.eval()  # batch normalisation uses its saved statistics; dropout is off


def validate_landmarks(points):
    """Check landmarks sent by the browser.

    Returns them as a list of 21 (x, y) number pairs, or None if they are not
    21 pairs of finite numbers.
    """
    try:
        landmarks = [(float(x), float(y)) for x, y in points]
    except (ValueError, TypeError):
        return None
    if len(landmarks) != NUM_LANDMARKS:
        return None
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in landmarks):
        return None
    return landmarks


def parse_landmarks(text):
    """validate_landmarks for a JSON string."""
    try:
        return validate_landmarks(json.loads(text))
    except ValueError:
        return None


def classify(features):
    """Return (letter, confidence) for one hand's 42 features.

    The confidence is the largest softmax output. It is not calibrated, so it
    is not the probability that the answer is correct.
    """
    with torch.no_grad():
        scores = model(torch.tensor([features], dtype=torch.float32))
        probabilities = torch.softmax(scores, dim=1)[0]
    confidence, index = probabilities.max(dim=0)
    return CLASSES[int(index)], float(confidence)


def predict_image(image_path, browser_landmarks=None):
    """Classify the hand in the image.

    `browser_landmarks` are the landmarks the browser tracked for this frame
    (21 (x, y) pixel points). When given, they are the main source of the
    features and the image is not searched; detection on the image is the
    fallback.
    """
    if browser_landmarks is not None:
        features, source = to_features(browser_landmarks), "browser"
    else:
        features, source = extract_landmark(image_path), "image"

    if features is None:
        return {
            "success": False,
            "message": "No hand was detected in the image.",
            "features": None
        }

    letter, confidence = classify(features)
    return {
        "success": True,
        "prediction": letter,
        "confidence": round(confidence, 4),
        "landmark_source": source,
        "features": [float(value) for value in features]
    }


def main():
    image_path = sys.argv[1]
    browser_landmarks = None
    if "--landmarks-stdin" in sys.argv:
        browser_landmarks = parse_landmarks(sys.stdin.read())
    print(json.dumps(predict_image(image_path, browser_landmarks)))


if __name__ == "__main__":
    main()
