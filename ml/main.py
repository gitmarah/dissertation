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


def main():
    features = []
    failed_images = []
    for label in classes:
        failed = 0
        success = 0
        total = 0
        path = Path(f"asl_dataset/{label.upper()}")
        for image in path.iterdir():
            total += 1
            feature_vector = extract_landmark(f"{image}")
            if feature_vector is None:
                failed_images.append(str(image))
                failed += 1
            else:
                features.append([*feature_vector, label])
                success += 1
        print(f"{label.upper()}: {total} total | {success} success | {failed} failed")
    print(f"Success: {len(features)}\nFailure: {len(failed_images)}")
    with open("dataset.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(features)
    with open("failed-dataset.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(failed_images)
# def main():
#     features = []
#     failed_images = []
#     for label in classes:
#         failed = 0
#         success = 0
#         total = 0
#         path = Path(f"asl_dataset/{label.upper()}")
#         for image in path.iterdir():
#             total += 1
#             feature_vector = extract_landmark(f"{image}")
#             if feature_vector is None:
#                 failed_images.append(str(image))
#                 failed += 1
#             else:
#                 features.append([*feature_vector, label])
#                 success += 1
#         print(f"{label.upper()}: {total} total | {success} success | {failed} failed")
#     print(f"Success: {len(features)}\nFailure: {len(failed_images)}")
#     with open("dataset.csv", "w", newline="", encoding="utf-8") as file:
#         writer = csv.writer(file)
#         writer.writerows(features)
#     with open("failed-dataset.csv", "w", newline="", encoding="utf-8") as file:
#         writer = csv.writer(file)
#         writer.writerows(failed_images)


if __name__ == "__main__":
    main()
