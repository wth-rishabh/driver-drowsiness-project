"""Build metadata and an inspection report for the MRL eye image ZIP.

This script reads images inside the ZIP. It never extracts or changes them.
Run it from any folder with: python src/preprocess_mrl.py
"""

from collections import Counter
from pathlib import Path
import re
import zipfile

from PIL import Image


# Find the project folder from this script's location, so the working folder
# does not matter when you run the script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "mrlEyes_2018_01.zip"
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "mrl_metadata.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "preprocessing_report.txt"

# Expected basename, split by underscores:
# s0001_00001_0_0_0_0_0_01.png
# subject, image, eye state, gender, glasses, reflections, lighting, sensor.
FILENAME_PATTERN = re.compile(
    r"^(?P<subject>s\d{4})_(?P<image>\d+)_"
    r"(?P<eye>[01])_(?P<gender>[01])_(?P<glasses>[01])_"
    r"(?P<reflections>[012])_(?P<lighting>[01])_"
    r"(?P<sensor>01|02|03)\.png$",
    re.IGNORECASE,
)

CSV_COLUMNS = [
    "image_path", "subject_id", "image_id", "gender", "glasses",
    "eye_state", "reflections", "lighting", "sensor_id",
    "gender_label", "glasses_label", "eye_state_label",
    "reflections_label", "lighting_label", "sensor_label",
    "eye_state_numeric", "gender_numeric", "glasses_numeric",
    "reflections_numeric", "lighting_numeric", "sensor_id_numeric",
    "width", "height", "readable", "image_error", "label_error",
]


def describe_labels(labels):
    """Convert numeric filename values into words a person can read."""
    eye = {"0": "closed", "1": "open"}
    gender = {"0": "man", "1": "woman"}
    glasses = {"0": "no", "1": "yes"}
    reflections = {"0": "none", "1": "small", "2": "big"}
    lighting = {"0": "bad", "1": "good"}
    sensors = {"01": "RealSense", "02": "IDS", "03": "Aptina"}
    return {
        "eye_state": eye[labels["eye"]],
        "gender": gender[labels["gender"]],
        "glasses": glasses[labels["glasses"]],
        "reflections": reflections[labels["reflections"]],
        "lighting": lighting[labels["lighting"]],
        "sensor": sensors[labels["sensor"]],
    }


def main():
    """Read each PNG, write one metadata row, then summarize the results."""
    import csv

    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset ZIP was not found: {ZIP_PATH}")

    # Stop before making folders or opening anything if a previous run's
    # results are present. The user can move or review those files first.
    existing_outputs = [path for path in (CSV_PATH, REPORT_PATH) if path.exists()]
    if existing_outputs:
        paths = "\n".join(f"  {path}" for path in existing_outputs)
        raise FileExistsError(
            "Refusing to overwrite existing output file(s):\n"
            f"{paths}\nMove or rename them before running again."
        )

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    image_count = 0
    parsed_count = 0
    missing_or_invalid = []
    image_errors = []
    class_counts = Counter()
    dimensions = Counter()
    path_counts = Counter()

    # newline='' lets Python's CSV writer handle line endings consistently.
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        # Verify the expected format against actual names before making rows.
        examples = [
            info.filename for info in archive.infolist()
            if not info.is_dir() and info.filename.lower().endswith(".png")
        ][:5]
        if not examples:
            raise ValueError("No PNG images were found in the ZIP archive.")
        matching_examples = [
            example for example in examples
            if FILENAME_PATTERN.fullmatch(Path(example).name) is not None
        ]
        if not matching_examples:
            raise ValueError(
                "None of the first real ZIP filenames matched the expected "
                f"MRL pattern: {examples!r}. No CSV was written."
            )

        # Exclusive mode is a second guard against accidental overwrites.
        with CSV_PATH.open("x", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()

            for info in archive.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".png"):
                    continue

                image_count += 1
                path_counts[info.filename] += 1
                basename = Path(info.filename).name
                match = FILENAME_PATTERN.fullmatch(basename)
                row = {column: "" for column in CSV_COLUMNS}
                row["image_path"] = info.filename
                row["readable"] = "no"

                if match is None:
                    message = f"Filename does not match the expected MRL labels: {basename}"
                    row["label_error"] = message
                    missing_or_invalid.append(f"{info.filename}: {message}")
                else:
                    labels = match.groupdict()
                    words = describe_labels(labels)
                    parsed_count += 1
                    class_counts[words["eye_state"]] += 1
                    row.update({
                        "subject_id": labels["subject"],
                        "image_id": labels["image"],
                        "gender": words["gender"],
                        "glasses": words["glasses"],
                        "eye_state": words["eye_state"],
                        "reflections": words["reflections"],
                        "lighting": words["lighting"],
                        "sensor_id": words["sensor"],
                        "gender_label": words["gender"],
                        "glasses_label": words["glasses"],
                        "eye_state_label": words["eye_state"],
                        "reflections_label": words["reflections"],
                        "lighting_label": words["lighting"],
                        "sensor_label": words["sensor"],
                        "eye_state_numeric": labels["eye"],
                        "gender_numeric": labels["gender"],
                        "glasses_numeric": labels["glasses"],
                        "reflections_numeric": labels["reflections"],
                        "lighting_numeric": labels["lighting"],
                        "sensor_id_numeric": labels["sensor"],
                    })

                # Open the member directly from the ZIP and force a decode.
                # No image file is written to disk or changed.
                try:
                    with archive.open(info, "r") as image_stream:
                        with Image.open(image_stream) as image:
                            image.load()
                            row["width"], row["height"] = image.size
                            dimensions[image.size] += 1
                    row["readable"] = "yes"
                except Exception as error:  # Keep processing other images.
                    message = f"{type(error).__name__}: {error}"
                    row["image_error"] = message
                    image_errors.append(f"{info.filename}: {message}")

                writer.writerow(row)

    duplicates = {path: count for path, count in path_counts.items() if count > 1}
    valid_label_total = sum(class_counts.values())

    report_lines = [
        "MRL Eye Dataset Preprocessing Report",
        "",
        f"Archive: {ZIP_PATH.relative_to(PROJECT_ROOT)}",
        "Original ZIP modified: No",
        "Images extracted or transformed: No",
        f"PNG image entries: {image_count}",
        f"Rows with valid filename labels: {parsed_count}",
        f"Missing or invalid label entries: {len(missing_or_invalid)}",
        "",
        "Eye state classes (from valid filename labels):",
    ]
    for label in ("open", "closed"):
        count = class_counts[label]
        percentage = (100 * count / valid_label_total) if valid_label_total else 0
        report_lines.append(f"  {label}: {count} ({percentage:.2f}%)")
    report_lines.extend([
        "",
        f"Unreadable images: {len(image_errors)}",
        "Image dimensions among readable files:",
    ])
    if dimensions:
        for size, count in sorted(dimensions.items()):
            report_lines.append(f"  {size[0]} x {size[1]} pixels: {count}")
    else:
        report_lines.append("  No readable images were found.")
    report_lines.extend([
        "",
        "Repeated ZIP paths (the same path listed multiple times): "
        f"{len(duplicates)}",
        "Identical image content: Not checked. This script does not compare "
        "image hashes or pixels.",
    ])
    if duplicates:
        for path, count in sorted(duplicates.items()):
            report_lines.append(f"  {path}: listed {count} times")
    report_lines.extend(["", "Missing or invalid label details:"])
    report_lines.extend(f"  {item}" for item in missing_or_invalid)
    report_lines.extend(["", "Unreadable image details:"])
    report_lines.extend(f"  {item}" for item in image_errors)
    report_lines.extend([
        "",
        "This script only creates the metadata CSV and this report. It does not",
        "resize, normalize, augment, rebalance, move, or delete any images.",
    ])
    # Exclusive mode keeps the report safe if a file appears during the run.
    with REPORT_PATH.open("x", encoding="utf-8") as report_file:
        report_file.write("\n".join(report_lines) + "\n")

    print(f"Metadata CSV saved to: {CSV_PATH}")
    print(f"Inspection report saved to: {REPORT_PATH}")
    print(f"PNG images: {image_count}; open: {class_counts['open']}; "
          f"closed: {class_counts['closed']}")
    print(f"Unreadable images: {len(image_errors)}; duplicate paths: {len(duplicates)}")


if __name__ == "__main__":
    main()
