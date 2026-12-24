"""Inspect six MRL eye images directly from the ZIP archive.

Run from any folder with:
    python src/inspect_mrl_samples.py

The script reads the ZIP and existing metadata only. It does not extract
images or modify the ZIP, metadata, or reports.
"""

import csv
import random
import zipfile
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "mrlEyes_2018_01.zip"
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "mrl_metadata.csv"

SAMPLES_PER_STATE = 3
RANDOM_SEED = 42
STATE_NAMES = {"0": "Closed", "1": "Open"}


def select_samples():
    """Choose three metadata rows for each filename eye-state value."""
    rows_by_state = {"0": [], "1": []}

    with CSV_PATH.open("r", newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            state = row.get("eye_state_numeric", "").strip()
            image_path = row.get("image_path", "").strip()

            if state in rows_by_state and image_path:
                rows_by_state[state].append(row)

    for state, rows in rows_by_state.items():
        if len(rows) < SAMPLES_PER_STATE:
            raise ValueError(
                f"Need {SAMPLES_PER_STATE} {STATE_NAMES[state].lower()}-eye "
                f"images, but metadata contains only {len(rows)}."
            )

    rng = random.Random(RANDOM_SEED)
    return [
        (state, row)
        for state in ("1", "0")
        for row in rng.sample(rows_by_state[state], SAMPLES_PER_STATE)
    ]


def main():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset ZIP was not found: {ZIP_PATH}")
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Metadata CSV was not found: {CSV_PATH}")

    samples = select_samples()
    images = []

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive_names = set(archive.namelist())

        for state, row in samples:
            filename = row["image_path"]

            if filename not in archive_names:
                raise FileNotFoundError(
                    f"Metadata image path was not found in the ZIP: {filename}"
                )

            # Read and decode the image in memory; no member is extracted.
            with archive.open(filename, "r") as image_stream:
                with Image.open(image_stream) as image:
                    image.load()
                    size = image.size
                    mode = image.mode
                    image_format = image.format
                    display_image = image.copy()

            print(
                f"{STATE_NAMES[state]} | {filename} | "
                f"{size[0]}x{size[1]} | mode={mode} | format={image_format}"
            )
            images.append((state, filename, display_image))

    figure, axes = plt.subplots(2, SAMPLES_PER_STATE, figsize=(12, 7))
    next_column = {"1": 0, "0": 0}

    for state, filename, image in images:
        row_index = 0 if state == "1" else 1
        column = next_column[state]
        next_column[state] += 1

        axis = axes[row_index, column]
        axis.imshow(
            image,
            cmap="gray" if image.mode in ("1", "L", "I", "F") else None,
        )
        axis.set_title(f"{STATE_NAMES[state]} eye\n{Path(filename).name}")
        axis.axis("off")

    figure.suptitle("MRL eye image samples")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
