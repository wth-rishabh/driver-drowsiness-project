"""Preprocess NTHU-DDD images using the verified subject-wise split.

Run from any working directory with:
    python src/preprocess_nthu_ddd.py

Requires Pillow. Original images are read only. All outputs are built and
validated in a temporary sibling directory before publication.
"""

from __future__ import annotations

import csv
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = PROJECT_ROOT / "data" / "original" / "nthu-ddd" / "archive" / "NTHU-DDD"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "nthu_ddd"

SPLIT_SUBJECTS = {
    "train": ("001", "002"),
    "val": ("005",),
    "test": ("006",),
}
EXPECTED_CLASS_COUNTS = {
    "train": {"drowsy": 5016, "notdrowsy": 5189},
    "val": {"drowsy": 3284, "notdrowsy": 2669},
    "test": {"drowsy": 700, "notdrowsy": 1142},
}
CLASS_LABELS = {"notdrowsy": 0, "drowsy": 1}
EXPECTED_SUBJECTS = {"001", "002", "005", "006"}
EXPECTED_TOTAL = 18000
TARGET_SIZE = (224, 224)
JPEG_QUALITY = 95
BACKGROUND_RGB = (0, 0, 0)
FILENAME_PATTERN = re.compile(
    r"^(?P<subject>\d+)_(?P<scenario>.+)_(?P<frame>\d+)_(?P<class>drowsy|notdrowsy)\.jpg$"
)
MANIFEST_COLUMNS = [
    "source_path",
    "processed_path",
    "original_filename",
    "subject_id",
    "scenario",
    "original_class",
    "label",
    "split",
    "original_width",
    "original_height",
    "output_width",
    "output_height",
]


def relative_project_path(path: Path) -> str:
    """Return a stable project-relative path for manifests."""
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def discover_sources() -> list[dict[str, object]]:
    """Validate every source filename/folder and assign it by subject."""
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(f"NTHU-DDD source folder was not found: {SOURCE_ROOT}")

    found_class_folders = {
        path.name for path in SOURCE_ROOT.iterdir() if path.is_dir()
    }
    if found_class_folders != set(CLASS_LABELS):
        raise ValueError(
            f"Expected source folders {sorted(CLASS_LABELS)}, found {sorted(found_class_folders)}"
        )

    records: list[dict[str, object]] = []
    seen_sources: set[Path] = set()
    for class_name in CLASS_LABELS:
        class_dir = SOURCE_ROOT / class_name
        for path in sorted(class_dir.iterdir()):
            if not path.is_file():
                raise ValueError(f"Unexpected subdirectory or non-file in source class: {path}")
            if path.suffix.lower() != ".jpg":
                raise ValueError(f"Unexpected non-JPG source file: {path}")
            resolved = path.resolve()
            if resolved in seen_sources:
                raise ValueError(f"Duplicate source path discovered: {path}")
            seen_sources.add(resolved)

            match = FILENAME_PATTERN.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Filename does not match the verified pattern: {path.name}")
            fields = match.groupdict()
            subject = fields["subject"]
            original_class = fields["class"]
            if subject not in EXPECTED_SUBJECTS:
                raise ValueError(f"Unexpected subject ID {subject!r}: {path.name}")
            if original_class != class_name:
                raise ValueError(
                    f"Filename class {original_class!r} does not match parent folder "
                    f"{class_name!r}: {path}"
                )

            split_matches = [
                split for split, subjects in SPLIT_SUBJECTS.items() if subject in subjects
            ]
            if len(split_matches) != 1:
                raise ValueError(f"Subject {subject} is not assigned to exactly one split")
            records.append({
                "source": path,
                "source_path": relative_project_path(path),
                "original_filename": path.name,
                "subject_id": subject,
                "scenario": fields["scenario"],
                "original_class": original_class,
                "label": CLASS_LABELS[original_class],
                "split": split_matches[0],
            })

    if len(records) != EXPECTED_TOTAL:
        raise ValueError(f"Found {len(records)} source images; expected {EXPECTED_TOTAL}")
    found_subjects = {str(record["subject_id"]) for record in records}
    if found_subjects != EXPECTED_SUBJECTS:
        raise ValueError(f"Found subject IDs {sorted(found_subjects)}; expected {sorted(EXPECTED_SUBJECTS)}")

    source_counts = {
        split: Counter(str(record["original_class"]) for record in records if record["split"] == split)
        for split in SPLIT_SUBJECTS
    }
    for split, expected in EXPECTED_CLASS_COUNTS.items():
        if dict(source_counts[split]) != expected:
            raise ValueError(
                f"Source count mismatch for {split}: found {dict(source_counts[split])}, "
                f"expected {expected}"
            )
    return records


def prepare_image(source_path: Path, destination: Path) -> tuple[int, int]:
    """Create a centered, aspect-preserving 224x224 RGB JPEG."""
    with Image.open(source_path) as source:
        source.load()
        original_width, original_height = source.size
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail(TARGET_SIZE, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", TARGET_SIZE, BACKGROUND_RGB)
        left = (TARGET_SIZE[0] - image.width) // 2
        top = (TARGET_SIZE[1] - image.height) // 2
        canvas.paste(image, (left, top))
        canvas.save(destination, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return original_width, original_height


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def validate_staging(
    staging_root: Path,
    expected_sources: list[dict[str, object]],
    manifest_rows: dict[str, list[dict[str, object]]],
) -> None:
    """Validate manifests and fully decode every staged output JPEG."""
    if len(expected_sources) != EXPECTED_TOTAL:
        raise ValueError("Internal source inventory changed before validation")

    source_assignments: Counter[str] = Counter()
    processed_assignments: Counter[str] = Counter()
    subjects_by_split: dict[str, set[str]] = {split: set() for split in SPLIT_SUBJECTS}
    all_manifest_rows: list[dict[str, object]] = []

    for split in SPLIT_SUBJECTS:
        manifest_path = staging_root / "manifests" / f"{split}.csv"
        with manifest_path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames != MANIFEST_COLUMNS:
                raise ValueError(f"Unexpected columns in manifest: {manifest_path}")
            rows = list(reader)
        if len(rows) != len(manifest_rows[split]):
            raise ValueError(f"Manifest row count mismatch in {split}: {len(rows)}")

        class_counts: Counter[str] = Counter()
        for row in rows:
            if row["split"] != split:
                raise ValueError(f"Manifest row has wrong split in {manifest_path}")
            source_path = row["source_path"]
            processed_path = row["processed_path"]
            source_assignments[source_path] += 1
            processed_assignments[processed_path] += 1
            class_name = row["original_class"]
            class_counts[class_name] += 1
            if row["label"] != str(CLASS_LABELS.get(class_name, -1)):
                raise ValueError(f"Label does not match original class for {source_path}")
            source = PROJECT_ROOT / Path(source_path)
            if not source.is_file() or source.parent.name != class_name:
                raise ValueError(f"Source missing or parent class disagrees with manifest: {source}")
            match = FILENAME_PATTERN.fullmatch(row["original_filename"])
            if match is None:
                raise ValueError(f"Invalid original filename in manifest: {row['original_filename']}")
            fields = match.groupdict()
            if (
                fields["subject"] != row["subject_id"]
                or fields["scenario"] != row["scenario"]
                or fields["class"] != class_name
                or Path(source_path).name != row["original_filename"]
            ):
                raise ValueError(f"Manifest metadata does not match source filename: {source_path}")

            subject = row["subject_id"]
            if subject not in SPLIT_SUBJECTS[split]:
                raise ValueError(f"Subject {subject} is assigned to the wrong split {split}")
            subjects_by_split[split].add(subject)

            expected_processed = (
                OUTPUT_ROOT / "images" / split / class_name / row["original_filename"]
            )
            if processed_path != relative_project_path(expected_processed):
                raise ValueError(f"Processed path does not match manifest: {processed_path}")
            staged_processed = staging_root / "images" / split / class_name / row["original_filename"]
            if not staged_processed.is_file():
                raise FileNotFoundError(f"Processed image missing: {staged_processed}")
            with Image.open(staged_processed) as image:
                image.load()
                if image.format != "JPEG":
                    raise ValueError(f"Output is not JPEG: {staged_processed}")
                if image.mode != "RGB" or image.size != TARGET_SIZE:
                    raise ValueError(
                        f"Output must be RGB {TARGET_SIZE}; found {image.mode} {image.size}: "
                        f"{staged_processed}"
                    )
            all_manifest_rows.append(row)

        if dict(class_counts) != EXPECTED_CLASS_COUNTS[split]:
            raise ValueError(
                f"Manifest class counts for {split} are {dict(class_counts)}, "
                f"expected {EXPECTED_CLASS_COUNTS[split]}"
            )
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest was not created: {manifest_path}")

    expected_source_paths = {str(record["source_path"]) for record in expected_sources}
    if len(source_assignments) != EXPECTED_TOTAL or any(count != 1 for count in source_assignments.values()):
        raise ValueError("A source image is duplicated or missing across manifests")
    if set(source_assignments) != expected_source_paths:
        raise ValueError("Manifest source paths do not exactly match discovered source images")
    if len(processed_assignments) != EXPECTED_TOTAL or any(
        count != 1 for count in processed_assignments.values()
    ):
        raise ValueError("A processed path is duplicated or missing across manifests")
    if len({str(row["source_path"]) for row in all_manifest_rows}) != EXPECTED_TOTAL:
        raise ValueError("Duplicate source paths found in manifests")
    if len({str(row["processed_path"]) for row in all_manifest_rows}) != EXPECTED_TOTAL:
        raise ValueError("Duplicate processed paths found in manifests")

    for split, expected_subjects in SPLIT_SUBJECTS.items():
        if subjects_by_split[split] != set(expected_subjects):
            raise ValueError(
                f"Subjects in {split} are {sorted(subjects_by_split[split])}; "
                f"expected {sorted(expected_subjects)}"
            )
    split_sets = list(subjects_by_split.values())
    for index, subjects in enumerate(split_sets):
        if any(subjects & other for other in split_sets[index + 1 :]):
            raise ValueError("A subject occurs across multiple splits")

    output_images = list((staging_root / "images").rglob("*.jpg"))
    if len(output_images) != EXPECTED_TOTAL:
        raise ValueError(f"Found {len(output_images)} staged output JPEGs; expected {EXPECTED_TOTAL}")
    for required in (
        staging_root / "manifests" / "train.csv",
        staging_root / "manifests" / "val.csv",
        staging_root / "manifests" / "test.csv",
        staging_root / "README_preprocessing.txt",
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Required output is missing: {required}")


def write_readme(path: Path) -> None:
    lines = [
        "NTHU-DDD preprocessing output",
        "",
        f"Source: {SOURCE_ROOT.relative_to(PROJECT_ROOT).as_posix()}/",
        "Subject-wise assignment: train=001,002; val=005; test=006.",
        "Images were assigned by the subject ID in each filename; no random image split was used.",
        "",
        "Label mapping: notdrowsy=0; drowsy=1.",
        "Image processing: RGB conversion; aspect-preserving LANCZOS resize to fit within 224x224;",
        "centered on a black 224x224 canvas; JPEG quality 95 with optimization.",
        "No augmentation or pixel normalization was applied.",
        "Original source images and filenames were preserved.",
        "",
        "Counts:",
    ]
    for split, classes in EXPECTED_CLASS_COUNTS.items():
        lines.append(
            f"  {split}: drowsy={classes['drowsy']}, notdrowsy={classes['notdrowsy']}, "
            f"total={sum(classes.values())}"
        )
    lines.append(f"  total: {EXPECTED_TOTAL}")
    lines.extend([
        "",
        "Each output JPEG was reopened and fully decoded after writing.",
        "Manifest paths are project-relative. Output image paths are under images/<split>/<class>/.",
    ])
    with path.open("x", encoding="utf-8", newline="\n") as readme:
        readme.write("\n".join(lines) + "\n")


def main() -> None:
    """Build into a staging folder, validate fully, then publish atomically."""
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT_ROOT}"
        )

    source_records = discover_sources()
    OUTPUT_ROOT.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".nthu_ddd_staging_", dir=OUTPUT_ROOT.parent))
    print(f"Staging outputs in: {staging_root}")
    try:
        (staging_root / "images").mkdir()
        (staging_root / "manifests").mkdir()
        rows_by_split: dict[str, list[dict[str, object]]] = {
            split: [] for split in SPLIT_SUBJECTS
        }

        for record in source_records:
            split = str(record["split"])
            class_name = str(record["original_class"])
            filename = str(record["original_filename"])
            staged_image = staging_root / "images" / split / class_name / filename
            staged_image.parent.mkdir(parents=True, exist_ok=True)
            original_width, original_height = prepare_image(Path(record["source"]), staged_image)
            processed_path = OUTPUT_ROOT / "images" / split / class_name / filename
            rows_by_split[split].append({
                "source_path": record["source_path"],
                "processed_path": relative_project_path(processed_path),
                "original_filename": filename,
                "subject_id": record["subject_id"],
                "scenario": record["scenario"],
                "original_class": class_name,
                "label": record["label"],
                "split": split,
                "original_width": original_width,
                "original_height": original_height,
                "output_width": TARGET_SIZE[0],
                "output_height": TARGET_SIZE[1],
            })

        for split in SPLIT_SUBJECTS:
            write_manifest(staging_root / "manifests" / f"{split}.csv", rows_by_split[split])
        write_readme(staging_root / "README_preprocessing.txt")
        validate_staging(staging_root, source_records, rows_by_split)

        # A second guard handles an output directory created after initial check.
        if OUTPUT_ROOT.exists():
            raise FileExistsError(
                f"Output directory appeared during processing; refusing to overwrite: {OUTPUT_ROOT}"
            )
        os.rename(staging_root, OUTPUT_ROOT)
    except Exception:
        print(f"Processing or validation failed; staging contents preserved at: {staging_root}")
        raise

    print(f"Published validated NTHU-DDD outputs to: {OUTPUT_ROOT}")
    print(f"Total output images: {EXPECTED_TOTAL}")


if __name__ == "__main__":
    main()
