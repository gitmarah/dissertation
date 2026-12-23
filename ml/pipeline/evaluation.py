"""Shared data split, augmentation and tests for comparing models.

train.ipynb (Random Forest), train_mlp.ipynb (neural network on landmarks) and
train_cnn.ipynb (CNN on raw images) are compared on the same images and judged
by the same tests, which are defined here.

Several functions take a `predict` argument: any function that receives an
array of features (one row per hand) and returns the predicted letters. This
lets the same test run on every kind of model.
"""
import json
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# MODELS_DIR is not used here; the notebooks read it from this module
from pipeline.paths import DATA_DIR, MODELS_DIR, RESULTS_DIR  # noqa: F401

NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 2  # an x and a y for each landmark
FEATURES = [f"f{i}" for i in range(1, NUM_FEATURES + 1)]  # f1 ... f42

# Rotation augmentation (same settings as the saved Random Forest)
MAX_ROTATION = 35  # degrees, either way
COPIES = 5         # rotated copies of each training sample

# Angles, in degrees, at which the tilt test is run
TILT_ANGLES = [0, 10, 20, 30, 45]

# Cluttered-background test images
FRAME_SIZE = 480               # width and height of the background, in pixels
HAND_SIZE_RANGE = (220, 340)   # pasted hand size, in pixels
BLACK_THRESHOLD = 18           # darker pixels count as the black background


# ---------------------------------------------------------------- data

def load_data():
    """Landmark features, labels, signer groups and image paths, row-aligned.

    dataset.csv and image_mapping.csv are written together by main.py, so row
    i of both describes the same image. Every image has a landmark row (all
    1,675 were detected), so the landmark models and the image model see the
    same samples.
    """
    data = pd.read_csv(DATA_DIR / "dataset.csv", header=None,
                       names=FEATURES + ["label"])
    mapping = pd.read_csv(DATA_DIR / "image_mapping.csv")
    assert len(data) == len(mapping), "dataset.csv and image_mapping.csv differ"

    relative_paths = mapping["image_path"].str.replace("\\", "/", regex=False)
    signers = relative_paths.str.extract(r"(hand\d)")[0]  # hand1 ... hand5
    full_paths = relative_paths.map(lambda path: str(DATA_DIR / path))
    return data[FEATURES], data["label"], signers, full_paths


def split_indices(labels):
    """Row numbers of the stratified 80:20 split: (train, test).

    This is the split used in train.ipynb (random_state=42).
    train_test_split's shuffle depends only on the number of samples, the
    labels and the seed, so splitting row numbers gives the same partition
    as splitting the features and labels directly.
    """
    return train_test_split(np.arange(len(labels)), test_size=0.2,
                            random_state=42, stratify=labels)


def signer_folds(labels, signers):
    """5 folds in which no signer (hand1..hand5) is in both train and test."""
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    # The splitter needs a feature array only for its length, so zeros will do
    placeholder = np.zeros(len(labels))
    return list(folds.split(placeholder, labels, signers))


# ------------------------------------------------- landmark augmentation

def rotate_features(features, degrees):
    """Rotate wrist-relative landmarks about the wrist by `degrees`.

    The features are wrist-relative and scale-normalised, so this gives the
    features of the same hand tilted by that angle. `degrees` is a number
    or one angle per sample.
    """
    features = np.asarray(features, dtype=float)
    num_samples = len(features)
    angles = np.radians(np.broadcast_to(degrees, num_samples)).reshape(-1, 1)
    cos, sin = np.cos(angles), np.sin(angles)

    points = features.reshape(num_samples, NUM_LANDMARKS, 2)
    x, y = points[..., 0], points[..., 1]
    rotated = np.stack([x * cos - y * sin, x * sin + y * cos], axis=-1)
    return rotated.reshape(num_samples, NUM_FEATURES)


def augment_rotations(features, labels, seed=42):
    """Originals plus COPIES copies rotated by up to +-MAX_ROTATION degrees."""
    rng = np.random.default_rng(seed)
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)

    feature_sets, label_sets = [features], [labels]
    for _ in range(COPIES):
        angles = rng.uniform(-MAX_ROTATION, MAX_ROTATION, len(features))
        feature_sets.append(rotate_features(features, angles))
        label_sets.append(labels)
    return np.vstack(feature_sets), np.concatenate(label_sets)


# -------------------------------------------------------------- tilt test

def landmark_tilt_accuracy(predict, X_test, y_test):
    """{angle: accuracy} with test hands tilted both ways (averaged)."""
    y_test = np.asarray(y_test)

    def accuracy_at(angle):
        return np.mean(predict(rotate_features(X_test, angle)) == y_test)

    return {angle: float(np.mean([accuracy_at(angle), accuracy_at(-angle)]))
            for angle in TILT_ANGLES}


# ------------------------------------------------ cluttered background test

def cluttered_background(path, seed):
    """The dataset hand, shrunk and pasted on a cluttered 480x480 background.

    The dataset hands are all cut out on black; webcam frames have a room
    behind the hand. This tests how much each model depends on the black
    background. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)

    # Background: small random colour noise, enlarged and blurred into blobs
    noise = (rng.random((60, 60, 3)) * 255).astype(np.uint8)
    frame = (Image.fromarray(noise)
             .resize((FRAME_SIZE, FRAME_SIZE), Image.BICUBIC)
             .filter(ImageFilter.GaussianBlur(6)))

    # Hand: a random size, with a mask that leaves out its black background
    size = int(rng.integers(*HAND_SIZE_RANGE))
    hand = Image.open(path).convert("RGB").resize((size, size))
    mask = (hand.convert("L")
            .point(lambda value: 255 if value > BLACK_THRESHOLD else 0)
            .filter(ImageFilter.MaxFilter(3)))

    # Paste the hand at a random position that keeps it inside the frame
    left, top = (int(v) for v in rng.integers(0, FRAME_SIZE - size, 2))
    frame.paste(hand, (left, top), mask)
    return frame


def background_test_images(paths, test_idx):
    """The cluttered version of every test image."""
    return [cluttered_background(paths.iloc[i], seed=int(i)) for i in test_idx]


def background_test_landmarks(paths, test_idx):
    """Landmark features of the cluttered test images (cached).

    Returns (features, found): rows for images where MediaPipe found no hand
    are NaN and found is False; these count as errors for landmark models.
    """
    cache = RESULTS_DIR / "background_test_landmarks.npz"
    if cache.exists():
        saved = np.load(cache)
        if np.array_equal(saved["test_idx"], test_idx):
            return saved["features"], saved["found"]

    # Imported here because it loads MediaPipe, which is slow and only needed
    # when there is no cache
    from pipeline.landmarks import detect_hand, to_features

    features = np.full((len(test_idx), NUM_FEATURES), np.nan)
    found = np.zeros(len(test_idx), dtype=bool)
    for row, image in enumerate(background_test_images(paths, test_idx)):
        hand_landmarks = detect_hand(np.asarray(image))
        if hand_landmarks is not None:
            features[row] = to_features(hand_landmarks)
            found[row] = True

    RESULTS_DIR.mkdir(exist_ok=True)
    np.savez(cache, test_idx=test_idx, features=features, found=found)
    return features, found


def landmark_background_accuracy(predict, paths, test_idx, y_test):
    """(accuracy, share of images with a hand found) on cluttered images.

    An image in which no hand was found counts as a wrong answer.
    """
    features, found = background_test_landmarks(paths, test_idx)
    y_test = np.asarray(y_test)
    correct = np.zeros(len(y_test), dtype=bool)
    if found.any():
        correct[found] = predict(features[found]) == y_test[found]
    return float(correct.mean()), float(found.mean())


# ----------------------------------------------------------------- results

def time_per_sample(predict, X, repeats=200):
    """Milliseconds to classify one sample (median over `repeats` calls)."""
    sample = X[:1]
    predict(sample)  # warm-up call, not timed
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(sample)
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def save_results(name, results):
    """Write a model's metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Saved results/{name}.json")


def load_results():
    """Every saved metrics file, as {model name: metrics}."""
    return {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(RESULTS_DIR.glob("*.json"))}
