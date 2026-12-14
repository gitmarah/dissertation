import csv
from pathlib import Path
from landmarks import extract_landmark

classes = [
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
]


BASE_DIR = Path(__file__).resolve().parent


def main():
    features = []
    image_paths = []
    failed_images = []
    for label in classes:
        failed = 0
        success = 0
        total = 0
        path = BASE_DIR / "asl_dataset" / label
        # sorted() so the row order (and image_mapping.csv) is reproducible
        for image in sorted(path.iterdir()):
            total += 1
            relative = image.relative_to(BASE_DIR)
            feature_vector = extract_landmark(image)
            if feature_vector is None:
                failed_images.append(str(relative))
                failed += 1
            else:
                features.append([*feature_vector, label])
                image_paths.append(str(relative))
                success += 1
        print(f"{label.upper()}: {total} total | {success} success | {failed} failed")
    print(f"Success: {len(features)}\nFailure: {len(failed_images)}")
    with open(BASE_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(features)
    # One path per row, matching dataset.csv row-for-row (used in train.ipynb)
    with open(BASE_DIR / "image_mapping.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row_index", "image_path"])
        writer.writerows(enumerate(image_paths))
    with open(BASE_DIR / "failed-dataset.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows([path] for path in failed_images)


if __name__ == "__main__":
    main()
