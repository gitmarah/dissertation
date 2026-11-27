"""Stage 1: convert the ASL image dataset into normalised landmark features.

Reads   asl_dataset/<letter>/*.jpeg   (24 static letters; J and Z excluded)
Writes  dataset.csv         1,119 rows x 43 columns (f1..f42, label), no header
        image_mapping.csv   dataset.csv row index -> source image (error analysis)
        failed-dataset.csv  images in which MediaPipe detected no hand

Run from anywhere:  python ml/main.py
"""

import csv
from pathlib import Path

from landmarks import extract_landmark

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "asl_dataset"

# J and Z require motion, so only the 24 static letters are used.
CLASSES = list("abcdefghiklmnopqrstuvwxy")


def main():
    features = []
    image_paths = []
    failed_images = []

    for label in CLASSES:
        success = failed = 0
        for image in sorted((DATASET_DIR / label).iterdir()):
            feature_vector = extract_landmark(str(image))
            relative_path = image.relative_to(BASE_DIR).as_posix()
            if feature_vector is None:
                failed_images.append([label, relative_path])
                failed += 1
            else:
                features.append([*feature_vector, label])
                image_paths.append(relative_path)
                success += 1
        print(f"{label.upper()}: {success + failed} total | "
              f"{success} success | {failed} failed")

    print(f"Success: {len(features)}\nFailure: {len(failed_images)}")

    with open(BASE_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(features)

    with open(BASE_DIR / "image_mapping.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index", "image_path"])
        writer.writerows(enumerate(image_paths))

    with open(BASE_DIR / "failed-dataset.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "image_path"])
        writer.writerows(failed_images)


if __name__ == "__main__":
    main()
