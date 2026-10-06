import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

base_options = python.BaseOptions(
    model_asset_path=str(BASE_DIR / "hand_landmarker.task")
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3)
detector = vision.HandLandmarker.create_from_options(options)


def normalization(wrist_relative):
    euclidean_calc = []
    for landmark in wrist_relative:
        euclidean_calc.append(math.hypot(landmark[0], landmark[1]))
    d_max = max(euclidean_calc)
    normalized_landmarks = []
    for landmark in wrist_relative:
        normalized_landmarks.append((landmark[0] / d_max, landmark[1] / d_max))
    return normalized_landmarks


def wrist_relativity(hand_landmarks):
    wrist_relative = []
    for landmark in hand_landmarks:
        wrist_relative.append((landmark.x - hand_landmarks[0].x,
                               landmark.y - hand_landmarks[0].y))
    return wrist_relative


def feature_conversion(normalized_landmarks):
    feature_vector = []
    for landmark in normalized_landmarks:
        for item in landmark:
            feature_vector.append(item)
    return feature_vector


def extract_landmark(image_path):
    image = mp.Image.create_from_file(image_path)
    detection_result = detector.detect(image)

    if len(detection_result.hand_landmarks) > 0:
        hand_landmarks = detection_result.hand_landmarks[0]

        wrist_relative = wrist_relativity(hand_landmarks)
        normalized_landmarks = normalization(wrist_relative)
        feature_vector = feature_conversion(normalized_landmarks)

        return feature_vector

    return str(image_path)
