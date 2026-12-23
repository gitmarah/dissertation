"""Build the training dataset from the images in data/asl_dataset/.

Finds the hand in every image and writes three files to data/:
  dataset.csv         one row per image: its 42 features, then its letter
  image_mapping.csv   which image each row of dataset.csv came from
  failed-dataset.csv  images in which no hand was found

Run it with: python ml/pipeline/main.py
"""
import csv
import sys
from pathlib import Path

# Make the ml/ folder importable when this file is run directly as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.landmarks import extract_landmark  # noqa: E402
from pipeline.paths import DATA_DIR, DATASET_DIR  # noqa: E402

# The alphabet without J and Z, which are signed with movement and so cannot
# be recognised from a single image
LETTERS = "abcdefghiklmnopqrstuvwxy"


def process_letter(letter):
    """Extract the features of every image of one letter.

    Returns (rows, image_paths, failed_paths). rows and image_paths have one
    entry per detected hand, in the same order.
    """
    rows, image_paths, failed_paths = [], [], []
    # sorted() so the row order (and image_mapping.csv) is reproducible
    for image in sorted((DATASET_DIR / letter).iterdir()):
        relative_path = str(image.relative_to(DATA_DIR))
        features = extract_landmark(image)
        if features is None:
            failed_paths.append(relative_path)
        else:
            rows.append([*features, letter])
            image_paths.append(relative_path)
    return rows, image_paths, failed_paths


def write_csv(filename, rows):
    """Write rows to a CSV file in the data folder."""
    with open(DATA_DIR / filename, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)


def main():
    all_rows, all_image_paths, all_failed_paths = [], [], []
    for letter in LETTERS:
        rows, image_paths, failed_paths = process_letter(letter)
        all_rows += rows
        all_image_paths += image_paths
        all_failed_paths += failed_paths
        print(f"{letter.upper()}: {len(rows) + len(failed_paths)} total | "
              f"{len(rows)} success | {len(failed_paths)} failed")
    print(f"Success: {len(all_rows)}\nFailure: {len(all_failed_paths)}")

    write_csv("dataset.csv", all_rows)
    # One path per row, matching dataset.csv row-for-row (used in train.ipynb)
    write_csv("image_mapping.csv",
              [["row_index", "image_path"], *enumerate(all_image_paths)])
    write_csv("failed-dataset.csv", [[path] for path in all_failed_paths])


if __name__ == "__main__":
    main()
