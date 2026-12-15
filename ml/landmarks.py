import mediapipe as mp
import math
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent

base_options = python.BaseOptions(
    model_asset_path=str(BASE_DIR / "hand_landmarker.task")
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3)
detector = vision.HandLandmarker.create_from_options(options)

# The dataset images are tightly cropped hands on a black background, with the
# fingers touching the frame edges. MediaPipe's palm detector misses most of
# these, so each image is first padded with a black border (a fraction of its
# size on every side) to give the hand some surrounding space. The paddings are
# tried in order until a hand is found; 0.0 means the unpadded image.
# Webcam frames are handled by detect_hand's second, cropped pass.
PADDINGS = (0.5, 1.0, 0.25, 0.0)


def pad_image(pixels, fraction):
    if fraction == 0:
        return pixels
    border = int(max(pixels.shape[:2]) * fraction)
    return np.pad(pixels, ((border, border), (border, border), (0, 0)))


def detect_once(pixels, fraction):
    """One detection attempt on the image padded by `fraction`.

    Returns the 21 landmarks as (x, y) pixel coordinates in the unpadded
    image, or None. Pixel coordinates keep x and y on the same scale, so
    non-square images (webcam frames) are not distorted.
    """
    padded = pad_image(pixels, fraction)
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=np.ascontiguousarray(padded))
    detection_result = detector.detect(image)
    if len(detection_result.hand_landmarks) == 0:
        return None
    height, width = padded.shape[:2]
    border = (height - pixels.shape[0]) // 2
    return [(landmark.x * width - border, landmark.y * height - border)
            for landmark in detection_result.hand_landmarks[0]]


def detect_padded(pixels):
    for fraction in PADDINGS:
        hand_landmarks = detect_once(pixels, fraction)
        if hand_landmarks is not None:
            return hand_landmarks
    return None


# Margin around the hand's landmark box when cropping, as a fraction of the
# box's longer side on each side.
CROP_MARGIN = 0.1


def crop_around(pixels, hand_landmarks):
    """Square crop around the landmarks; returns the crop and its offset."""
    xs = [x for x, _ in hand_landmarks]
    ys = [y for _, y in hand_landmarks]
    center_x = (min(xs) + max(xs)) / 2
    center_y = (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys))
    half = side * (0.5 + CROP_MARGIN) + 10
    height, width = pixels.shape[:2]
    x0, y0 = int(max(0, center_x - half)), int(max(0, center_y - half))
    x1, y1 = int(min(width, center_x + half)), int(min(height, center_y + half))
    return pixels[y0:y1, x0:x1], x0, y0


def detect_hand(pixels):
    """Return the 21 landmarks as (x, y) pixel coordinates, or None.

    Two passes: find the hand anywhere in the image, then crop tightly around
    it and detect again. The crop makes a webcam frame (small hand, cluttered
    room) look like the tightly cropped training images, which gives landmarks
    much closer to what the model was trained on. For the dataset images the
    crop is close to the whole image, so little changes.
    """
    first = detect_padded(pixels)
    if first is None:
        return None
    crop, x0, y0 = crop_around(pixels, first)
    refined = detect_padded(crop)
    if refined is None:
        return first
    return [(x + x0, y + y0) for x, y in refined]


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
    wrist_x, wrist_y = hand_landmarks[0]
    wrist_relative = []
    for x, y in hand_landmarks:
        wrist_relative.append((x - wrist_x, y - wrist_y))
    return wrist_relative


def feature_conversion(normalized_landmarks):
    feature_vector = []
    for landmark in normalized_landmarks:
        for item in landmark:
            feature_vector.append(item)
    return feature_vector


def load_rgb(image_path):
    # Decoded with Pillow: on borderline images it gave detections where
    # mp.Image.create_from_file's decoder did not (12 images in the dataset).
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"))


def to_features(hand_landmarks):
    wrist_relative = wrist_relativity(hand_landmarks)
    normalized_landmarks = normalization(wrist_relative)
    return feature_conversion(normalized_landmarks)


def extract_landmark(image_path):
    """Feature vector for the hand in the image, or None."""
    hand_landmarks = detect_hand(load_rgb(image_path))
    if hand_landmarks is None:
        return None
    return to_features(hand_landmarks)
