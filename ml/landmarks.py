"""Hand landmark extraction and normalisation (Section 3.5).

Each image -> MediaPipe Hand Landmarker (num_hands=1, min confidence 0.3)
-> 21 (x, y) landmarks -> wrist-relative -> divided by the largest wrist
distance -> flat 42-value feature vector [x0, y0, x1, y1, ..., x20, y20].
"""

import math
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent

base_options = python.BaseOptions(
    model_asset_path=str(BASE_DIR / "hand_landmarker.task")
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3,
)
detector = vision.HandLandmarker.create_from_options(options)


def wrist_relativity(hand_landmarks):
    """Translate every landmark so the wrist (landmark 0) is at (0, 0)."""
    wrist = hand_landmarks[0]
    return [(lm.x - wrist.x, lm.y - wrist.y) for lm in hand_landmarks]


def normalization(wrist_relative):
    """Scale by the largest Euclidean distance of any landmark from the wrist."""
    d_max = max(math.hypot(x, y) for x, y in wrist_relative)
    return [(x / d_max, y / d_max) for x, y in wrist_relative]


def feature_conversion(normalized_landmarks):
    """Flatten [(x, y), ...] into [x0, y0, x1, y1, ...] (f1..f42)."""
    return [value for landmark in normalized_landmarks for value in landmark]


def extract_landmark(image_path):
    """Return the 42-value feature vector, or None if no hand is detected."""
    image = mp.Image.create_from_file(str(image_path))
    detection_result = detector.detect(image)

    if not detection_result.hand_landmarks:
        return None

    hand_landmarks = detection_result.hand_landmarks[0]
    wrist_relative = wrist_relativity(hand_landmarks)
    normalized_landmarks = normalization(wrist_relative)
    return feature_conversion(normalized_landmarks)
