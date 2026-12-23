"""Find a hand in an image and turn it into the 42 numbers the models use.

This file is shared by training and by the running app, so both always
prepare their data in exactly the same way. The steps are:

  1. detect_hand   find the 21 MediaPipe hand landmarks, as (x, y) pixels
  2. to_features   convert those landmarks into 42 position- and size-free
                   numbers

extract_landmark runs both steps on an image file.
"""
import math

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image

from pipeline.paths import MODELS_DIR

# The dataset images are tightly cropped hands on a black background, with the
# fingers touching the frame edges. MediaPipe's palm detector misses most of
# these, so each image is first padded with a black border (a fraction of its
# size on every side) to give the hand some surrounding space. The paddings are
# tried in order until a hand is found; 0.0 means the unpadded image.
# Webcam frames are handled by detect_hand's second, cropped pass.
PADDINGS = (0.5, 1.0, 0.25, 0.0)

# Space left around the hand when cropping to it: a fraction of the hand's
# longer side, plus a few fixed pixels, on each side.
CROP_MARGIN = 0.1
CROP_EXTRA_PIXELS = 10

# The MediaPipe model is loaded once, when this file is first imported.
detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODELS_DIR / "hand_landmarker.task")
        ),
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )
)


# ------------------------------------------------ step 1: finding the hand

def load_rgb(image_path):
    """Read an image file as an RGB pixel array."""
    # Decoded with Pillow: on borderline images it gave detections where
    # mp.Image.create_from_file's decoder did not (12 images in the dataset).
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"))


def pad_image(pixels, fraction):
    """Add a black border, `fraction` of the longer side, on every side."""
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
    detected_hands = detector.detect(image).hand_landmarks
    if len(detected_hands) == 0:
        return None

    # MediaPipe gives positions as fractions of the padded image. Convert them
    # to pixels, then subtract the border to get back to the original image.
    height, width = padded.shape[:2]
    border = (height - pixels.shape[0]) // 2
    return [(landmark.x * width - border, landmark.y * height - border)
            for landmark in detected_hands[0]]


def detect_padded(pixels):
    """Try each padding in turn; return the first hand found, or None."""
    for fraction in PADDINGS:
        hand_landmarks = detect_once(pixels, fraction)
        if hand_landmarks is not None:
            return hand_landmarks
    return None


def crop_around(pixels, hand_landmarks):
    """Square crop around the hand (cut off at the image edges).

    Returns the crop and the (left, top) position it was taken from.
    """
    xs = [x for x, _ in hand_landmarks]
    ys = [y for _, y in hand_landmarks]
    center_x = (min(xs) + max(xs)) / 2
    center_y = (min(ys) + max(ys)) / 2
    hand_size = max(max(xs) - min(xs), max(ys) - min(ys))
    half_side = hand_size * (0.5 + CROP_MARGIN) + CROP_EXTRA_PIXELS

    height, width = pixels.shape[:2]
    left = int(max(0, center_x - half_side))
    top = int(max(0, center_y - half_side))
    right = int(min(width, center_x + half_side))
    bottom = int(min(height, center_y + half_side))
    return pixels[top:bottom, left:right], left, top


def detect_hand(pixels):
    """Return the 21 landmarks as (x, y) pixel coordinates, or None.

    Two passes: find the hand anywhere in the image, then crop tightly around
    it and detect again. The crop makes a webcam frame (small hand, cluttered
    room) look like the tightly cropped training images, which gives landmarks
    much closer to what the model was trained on. For the dataset images the
    crop is close to the whole image, so little changes.
    """
    first_pass = detect_padded(pixels)
    if first_pass is None:
        return None

    crop, left, top = crop_around(pixels, first_pass)
    second_pass = detect_padded(crop)
    if second_pass is None:
        return first_pass

    # Move the landmarks from crop positions back to full-image positions
    return [(x + left, y + top) for x, y in second_pass]


# ------------------------------------ step 2: landmarks to the 42 features

def make_wrist_relative(hand_landmarks):
    """Measure every landmark from the wrist (landmark 0).

    This removes the hand's position in the image.
    """
    wrist_x, wrist_y = hand_landmarks[0]
    return [(x - wrist_x, y - wrist_y) for x, y in hand_landmarks]


def scale_to_unit_size(wrist_relative):
    """Divide by the distance from the wrist to its farthest landmark.

    This removes the hand's size, i.e. how close it is to the camera.
    """
    farthest = max(math.hypot(x, y) for x, y in wrist_relative)
    return [(x / farthest, y / farthest) for x, y in wrist_relative]


def to_features(hand_landmarks):
    """The 42 model inputs: x0, y0, x1, y1, ..., x20, y20."""
    normalized = scale_to_unit_size(make_wrist_relative(hand_landmarks))
    return [coordinate for point in normalized for coordinate in point]


def extract_landmark(image_path):
    """The 42 features of the hand in an image file, or None if no hand."""
    hand_landmarks = detect_hand(load_rgb(image_path))
    if hand_landmarks is None:
        return None
    return to_features(hand_landmarks)
