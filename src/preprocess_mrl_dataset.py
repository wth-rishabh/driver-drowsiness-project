"""Create the subject-wise MRL Eye training dataset from the original ZIP.

Run from any working directory with:
    python src/preprocess_mrl_dataset.py

Requires Pillow. The source ZIP is read in place and is never extracted or
modified. Results are staged, validated, and published only if the destination
does not already exist.
"""

from __future__ import annotations

import csv
import os
import re
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "mrlEyes_2018_01.zip"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "mrl_metadata.csv"
DUPLICATE_REPORT_PATH = PROJECT_ROOT / "reports" / "duplicate_image_report.txt"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "mrl_eye"

SPLIT_SUBJECTS = {
    "train": (
        "s0001", "s0002", "s0003", "s0004", "s0006", "s0012", "s0014",
        "s0015", "s0017", "s0019", "s0021", "s0022", "s0023", "s0024",
        "s0026", "s0029", "s0030", "s0032", "s0033", "s0034", "s0037",
    ),
    "val": (
        "s0008", "s0010", "s0016", "s0018", "s0020", "s0025", "s0027",
        "s0028", "s0031",
    ),
    "test": (
        "s0005", "s0007", "s0009", "s0011", "s0013", "s0035", "s0036",
    ),
}
EXPECTED_CLASS_COUNTS = {
    "train": {"open": 11905, "closed": 46283},
    "val": {"open": 3627, "closed": 9248},
    "test": {"open": 6193, "closed": 7642},
}
EXPECTED_TOTAL_CLASS_COUNTS = {"open": 21725, "closed": 63173}
EXPECTED_TOTAL = 84898
CLASS_LABELS = {"closed": 0, "open": 1}
TARGET_SIZE = (224, 224)
JPEG_QUALITY = 95
BACKGROUND_RGB = (0, 0, 0)
EXPECTED_DUPLICATE_GROUPS = 38
EXPECTED_DUPLICATE_PATHS = 76
MANIFEST_COLUMNS = [
    "source_path",
    "processed_path",
    "original_filename",
    "subject_id",
    "eye_state",
    "label",
    "split",
    "original_width",
    "original_height",
    "output_width",
    "output_height",
]
REQUIRED_METADATA_COLUMNS = {"image_path", "subject_id", "eye_state", "eye_state_numeric", "readable"}
MRL_FILENAME_PATTERN = re.compile(
    r"^(?P<subject>s\d{4})_(?P<image>\d+)_(?P<eye>[01])_"
    r"(?P<gender>[01])_(?P<glasses>[01])_(?P<reflections>[012])_"
    r"(?P<lighting>[01])_(?P<sensor>01|02|03)\.png$",
    re.IGNORECASE,
)
GROUP_HEADER_PATTERN = re.compile(r"^Group\s+\d+\s+\(\d+ files\)$")


def split_by_subject() -> dict[str, str]:
    """Build and validate the one-to-one subject-to-split lookup."""
    lookup: dict[str, str] = {}
    for split, subjects in SPLIT_SUBJECTS.items():
        for subject in subjects:
            if subject in lookup:
                raise ValueError(f"Subject occurs in more than one split: {subject}")
            lookup[subject] = split
    if len(lookup) != 37:
        raise ValueError(f"Expected 37 unique assigned subjects; found {len(lookup)}")
    return lookup


def load_duplicate_groups(metadata_by_path: dict[str, dict[str, object]]) -> list[list[str]]:
    """Read reported duplicate groups and verify they fit the subject split."""
    if not DUPLICATE_REPORT_PATH.is_file():
        raise FileNotFoundError(f"Duplicate audit report is missing: {DUPLICATE_REPORT_PATH}")

    groups: list[list[str]] = []
    current: list[str] | None = None
    for line in DUPLICATE_REPORT_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if GROUP_HEADER_PATTERN.fullmatch(stripped):
            if current is not None:
                groups.append(current)
            current = []
        elif current is not None and stripped.startswith("mrlEyes_2018_01/") and stripped.lower().endswith(".png"):
            current.append(stripped.replace("\\", "/"))
    if current is not None:
        groups.append(current)

    if len(groups) != EXPECTED_DUPLICATE_GROUPS:
        raise ValueError(
            f"Duplicate report contains {len(groups)} groups; expected {EXPECTED_DUPLICATE_GROUPS}"
        )
    flattened = [path for group in groups for path in group]
    if len(flattened) != EXPECTED_DUPLICATE_PATHS or len(set(flattened)) != len(flattened):
        raise ValueError("Duplicate report does not contain 76 unique member paths")

    for group_number, group in enumerate(groups, start=1):
        if len(group) < 2:
            raise ValueError(f"Duplicate group {group_number} contains fewer than two paths")
        missing = [path for path in group if path not in metadata_by_path]
        if missing:
            raise ValueError(f"Duplicate paths are missing from metadata: {missing}")
        subjects = {str(metadata_by_path[path]["subject_id"]) for path in group}
        states = {str(metadata_by_path[path]["eye_state"]) for path in group}
        splits = {str(metadata_by_path[path]["split"]) for path in group}
        if len(subjects) != 1:
            raise ValueError(f"Duplicate group {group_number} contains multiple subjects")
        if len(states) != 1:
            raise ValueError(f"Duplicate group {group_number} has conflicting eye-state labels")
        if len(splits) != 1:
            raise ValueError(f"Duplicate group {group_number} crosses split boundaries")
    return groups


def load_metadata() -> tuple[list[dict[str, object]], dict[str, dict[str, object]], dict[str, str]]:
    """Read metadata, validate labels and assignments, and calculate counts."""
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata CSV is missing: {METADATA_PATH}")
    subject_split = split_by_subject()
    records: list[dict[str, object]] = []
    metadata_by_path: dict[str, dict[str, object]] = {}
    counts = {split: Counter() for split in SPLIT_SUBJECTS}
    total_counts: Counter[str] = Counter()

    with METADATA_PATH.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not REQUIRED_METADATA_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(
                "Metadata CSV is missing required columns: "
                f"{sorted(REQUIRED_METADATA_COLUMNS)}"
            )
        for line_number, row in enumerate(reader, start=2):
            raw_path = (row.get("image_path") or "").strip()
            source_path = raw_path.replace("\\", "/")
            parts = PurePosixPath(source_path).parts
            if (
                not source_path
                or source_path != raw_path.replace("\\", "/")
                or PurePosixPath(source_path).is_absolute()
                or ".." in parts
                or PurePosixPath(source_path).suffix.lower() != ".png"
            ):
                raise ValueError(f"Invalid ZIP member path in metadata row {line_number}: {raw_path!r}")
            if source_path in metadata_by_path:
                raise ValueError(f"Duplicate metadata source path at row {line_number}: {source_path}")

            subject = (row.get("subject_id") or "").strip().lower()
            eye_state = (row.get("eye_state") or "").strip().lower()
            numeric_state = (row.get("eye_state_numeric") or "").strip()
            if subject not in subject_split:
                raise ValueError(f"Unknown or missing subject ID in metadata row {line_number}: {subject!r}")
            if eye_state not in CLASS_LABELS:
                raise ValueError(f"Invalid eye_state in metadata row {line_number}: {eye_state!r}")
            if numeric_state != str(CLASS_LABELS[eye_state]):
                raise ValueError(
                    f"eye_state and eye_state_numeric disagree in metadata row {line_number}: {source_path}"
                )
            if (row.get("readable") or "").strip().lower() != "yes":
                raise ValueError(f"Metadata does not mark source readable at row {line_number}: {source_path}")

            filename = PurePosixPath(source_path).name
            match = MRL_FILENAME_PATTERN.fullmatch(filename)
            if match is None:
                raise ValueError(f"Invalid MRL filename in metadata row {line_number}: {filename}")
            fields = match.groupdict()
            filename_state = "open" if fields["eye"] == "1" else "closed"
            if fields["subject"].lower() != subject or filename_state != eye_state:
                raise ValueError(f"Filename and metadata subject/eye-state disagree: {source_path}")

            split = subject_split[subject]
            record: dict[str, object] = {
                "source_path": source_path,
                "original_filename": filename,
                "subject_id": subject,
                "eye_state": eye_state,
                "label": CLASS_LABELS[eye_state],
                "split": split,
            }
            records.append(record)
            metadata_by_path[source_path] = record
            counts[split][eye_state] += 1
            total_counts[eye_state] += 1

    if len(records) != EXPECTED_TOTAL:
        raise ValueError(f"Metadata has {len(records)} rows; expected {EXPECTED_TOTAL}")
    if dict(total_counts) != EXPECTED_TOTAL_CLASS_COUNTS:
        raise ValueError(
            f"Metadata class totals are {dict(total_counts)}; expected {EXPECTED_TOTAL_CLASS_COUNTS}"
        )
    for split, expected in EXPECTED_CLASS_COUNTS.items():
        if dict(counts[split]) != expected:
            raise ValueError(
                f"Metadata counts for {split} are {dict(counts[split])}; expected {expected}"
            )

    load_duplicate_groups(metadata_by_path)
    return records, metadata_by_path, subject_split


def validate_zip_inventory(
    archive: zipfile.ZipFile, metadata_by_path: dict[str, dict[str, object]]
) -> dict[str, zipfile.ZipInfo]:
    """Confirm every metadata path exists once and matches the ZIP PNG inventory."""
    zip_images: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".png"):
            continue
        normalized = info.filename.replace("\\", "/")
        if normalized in zip_images:
            raise ValueError(f"Repeated image path in ZIP archive: {normalized}")
        zip_images[normalized] = info

    if len(zip_images) != EXPECTED_TOTAL:
        raise ValueError(f"ZIP has {len(zip_images)} PNG entries; expected {EXPECTED_TOTAL}")
    metadata_paths = set(metadata_by_path)
    zip_paths = set(zip_images)
    missing = metadata_paths - zip_paths
    unlisted = zip_paths - metadata_paths
    if missing:
        raise FileNotFoundError(f"Metadata paths not found in ZIP (first five): {sorted(missing)[:5]}")
    if unlisted:
        raise ValueError(f"ZIP contains PNG paths absent from metadata (first five): {sorted(unlisted)[:5]}")
    return zip_images


def prepare_image(archive: zipfile.ZipFile, member: zipfile.ZipInfo, destination: Path) -> tuple[int, int]:
    """Decode one ZIP image and write its centered, aspect-preserving JPEG."""
    with archive.open(member, "r") as image_stream:
        with Image.open(image_stream) as source:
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
    """Create one split manifest without replacing an existing file."""
    with path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_readme(path: Path) -> None:
    """Write a concise record of the split, label map, and image transforms."""
    lines = [
        "MRL Eye preprocessing output",
        "",
        f"Source ZIP: {ZIP_PATH.relative_to(PROJECT_ROOT).as_posix()}",
        f"Metadata: {METADATA_PATH.relative_to(PROJECT_ROOT).as_posix()}",
        "Subject-wise assignment: train, val, and test subjects are fixed in preprocess_mrl_dataset.py.",
        "All images were assigned by metadata subject_id; no individual-image random split was used.",
        "Duplicate groups were retained in full and checked to remain within one split.",
        "",
        "Label mapping: closed=0; open=1.",
        "Image processing: apply EXIF orientation, convert to RGB, fit within 224x224 using LANCZOS,",
        "center on a black 224x224 RGB canvas, then save as optimized JPEG quality 95.",
        "No augmentation, normalization, rebalancing, or duplicate removal was applied.",
        "",
        "Counts:",
    ]
    for split, counts in EXPECTED_CLASS_COUNTS.items():
        lines.append(
            f"  {split}: open={counts['open']}, closed={counts['closed']}, "
            f"total={sum(counts.values())}"
        )
    lines.append(f"  total: {EXPECTED_TOTAL}")
    lines.extend([
        "",
        "Every output image was reopened and fully decoded during staging validation.",
        "Manifest paths are project-relative; source_path is the original ZIP member path.",
    ])
    with path.open("x", encoding="utf-8", newline="\n") as readme:
        readme.write("\n".join(lines) + "\n")


def validate_staging(
    staging_root: Path,
    source_records: list[dict[str, object]],
    rows_by_split: dict[str, list[dict[str, object]]],
    duplicate_groups: list[list[str]],
) -> None:
    """Validate manifest coverage, split integrity, duplicates, and every JPEG."""
    expected_sources = {str(record["source_path"]): record for record in source_records}
    source_assignments: Counter[str] = Counter()
    processed_assignments: Counter[str] = Counter()
    split_subjects: dict[str, set[str]] = {split: set() for split in SPLIT_SUBJECTS}
    manifest_rows: list[dict[str, str]] = []

    for split, expected_class_counts in EXPECTED_CLASS_COUNTS.items():
        manifest_path = staging_root / "manifests" / f"{split}.csv"
        with manifest_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames != MANIFEST_COLUMNS:
                raise ValueError(f"Unexpected manifest columns: {manifest_path}")
            rows = list(reader)
        if len(rows) != sum(expected_class_counts.values()):
            raise ValueError(
                f"{split} manifest has {len(rows)} rows; expected {sum(expected_class_counts.values())}"
            )
        if len(rows) != len(rows_by_split[split]):
            raise ValueError(f"{split} manifest row count differs from generated records")

        generated_by_source = {
            str(record["source_path"]): record for record in rows_by_split[split]
        }
        if len(generated_by_source) != len(rows_by_split[split]):
            raise ValueError(f"Generated records contain duplicate sources in {split}")
        class_counts: Counter[str] = Counter()
        expected_subject_set = set(SPLIT_SUBJECTS[split])
        for row in rows:
            source_path = row["source_path"]
            processed_path = row["processed_path"]
            if source_path not in expected_sources:
                raise ValueError(f"Manifest source is not in metadata: {source_path}")
            generated = generated_by_source.get(source_path)
            if generated is None or any(
                row[column] != str(generated[column]) for column in MANIFEST_COLUMNS
            ):
                raise ValueError(f"Manifest row differs from generated record: {source_path}")
            source_assignments[source_path] += 1
            processed_assignments[processed_path] += 1
            record = expected_sources[source_path]
            if row["split"] != split or row["subject_id"] not in expected_subject_set:
                raise ValueError(f"Subject/split mismatch in manifest for {source_path}")
            for column in ("original_filename", "subject_id", "eye_state", "label", "split"):
                if row[column] != str(record[column]):
                    raise ValueError(f"Manifest {column} differs from metadata for {source_path}")
            class_name = row["eye_state"]
            if class_name not in CLASS_LABELS or row["label"] != str(CLASS_LABELS[class_name]):
                raise ValueError(f"Label does not match metadata eye_state for {source_path}")
            try:
                original_width = int(row["original_width"])
                original_height = int(row["original_height"])
                output_width = int(row["output_width"])
                output_height = int(row["output_height"])
            except ValueError as error:
                raise ValueError(f"Invalid dimension field in manifest for {source_path}") from error
            if original_width <= 0 or original_height <= 0:
                raise ValueError(f"Invalid original dimensions in manifest for {source_path}")
            if (output_width, output_height) != TARGET_SIZE:
                raise ValueError(f"Manifest output dimensions are not {TARGET_SIZE}: {source_path}")
            class_counts[class_name] += 1
            split_subjects[split].add(row["subject_id"])

            processed_filename = Path(row["original_filename"]).with_suffix(".jpg").name
            expected_output = (
                OUTPUT_ROOT / "images" / split / class_name / processed_filename
            ).resolve().relative_to(PROJECT_ROOT).as_posix()
            if processed_path != expected_output:
                raise ValueError(f"Processed path does not match expected path: {processed_path}")
            staged_image = staging_root / "images" / split / class_name / processed_filename
            if not staged_image.is_file():
                raise FileNotFoundError(f"Processed image is missing: {staged_image}")
            with Image.open(staged_image) as image:
                image.load()
                if image.format != "JPEG" or image.mode != "RGB" or image.size != TARGET_SIZE:
                    raise ValueError(
                        f"Output must be a valid RGB JPEG of size {TARGET_SIZE}; found "
                        f"format={image.format}, mode={image.mode}, size={image.size}: {staged_image}"
                    )
            manifest_rows.append(row)

        if dict(class_counts) != expected_class_counts:
            raise ValueError(
                f"Manifest class counts for {split} are {dict(class_counts)}; "
                f"expected {expected_class_counts}"
            )

    expected_paths = set(expected_sources)
    if len(source_assignments) != EXPECTED_TOTAL or any(n != 1 for n in source_assignments.values()):
        raise ValueError("A source image is duplicated or missing across manifests")
    if set(source_assignments) != expected_paths:
        raise ValueError("Manifest sources do not exactly cover all metadata paths")
    if len(processed_assignments) != EXPECTED_TOTAL or any(n != 1 for n in processed_assignments.values()):
        raise ValueError("A processed path is duplicated or missing across manifests")
    if len({row["source_path"] for row in manifest_rows}) != EXPECTED_TOTAL:
        raise ValueError("Duplicate source paths occur in the manifests")
    if len({row["processed_path"] for row in manifest_rows}) != EXPECTED_TOTAL:
        raise ValueError("Duplicate processed paths occur in the manifests")

    for split, expected_subjects in SPLIT_SUBJECTS.items():
        if split_subjects[split] != set(expected_subjects):
            raise ValueError(f"Subject coverage is incorrect for split {split}")
    all_split_sets = list(split_subjects.values())
    for index, subjects in enumerate(all_split_sets):
        if any(subjects & other for other in all_split_sets[index + 1 :]):
            raise ValueError("A subject occurs in more than one split")

    record_by_path = {str(record["source_path"]): record for record in source_records}
    for group_number, group in enumerate(duplicate_groups, start=1):
        member_splits = {str(record_by_path[path]["split"]) for path in group}
        if len(member_splits) != 1:
            raise ValueError(f"Duplicate group {group_number} crosses split boundaries")

    output_images = list((staging_root / "images").rglob("*.jpg"))
    if len(output_images) != EXPECTED_TOTAL:
        raise ValueError(f"Found {len(output_images)} output images; expected {EXPECTED_TOTAL}")
    for required in (
        staging_root / "manifests" / "train.csv",
        staging_root / "manifests" / "val.csv",
        staging_root / "manifests" / "test.csv",
        staging_root / "README_preprocessing.txt",
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Required staged output is missing: {required}")


def main() -> None:
    """Read metadata and ZIP, build outputs in staging, validate, then publish."""
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {OUTPUT_ROOT}")
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Source ZIP is missing: {ZIP_PATH}")

    source_records, metadata_by_path, _ = load_metadata()
    OUTPUT_ROOT.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(prefix=".mrl_eye_staging_", dir=OUTPUT_ROOT.parent)
    )
    print(f"Staging outputs in: {staging_root}")
    try:
        (staging_root / "images").mkdir()
        (staging_root / "manifests").mkdir()
        rows_by_split: dict[str, list[dict[str, object]]] = {
            split: [] for split in SPLIT_SUBJECTS
        }

        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            zip_images = validate_zip_inventory(archive, metadata_by_path)
            decoded_count = 0
            for record in source_records:
                source_path = str(record["source_path"])
                split = str(record["split"])
                eye_state = str(record["eye_state"])
                filename = str(record["original_filename"])
                processed_filename = Path(filename).with_suffix(".jpg").name
                staged_image = staging_root / "images" / split / eye_state / processed_filename
                staged_image.parent.mkdir(parents=True, exist_ok=True)
                try:
                    original_width, original_height = prepare_image(
                        archive, zip_images[source_path], staged_image
                    )
                except Exception as error:
                    raise ValueError(f"Could not fully decode/process source {source_path}: {error}") from error
                decoded_count += 1
                processed_path = (
                    OUTPUT_ROOT / "images" / split / eye_state / processed_filename
                ).resolve().relative_to(PROJECT_ROOT).as_posix()
                rows_by_split[split].append({
                    "source_path": source_path,
                    "processed_path": processed_path,
                    "original_filename": filename,
                    "subject_id": record["subject_id"],
                    "eye_state": eye_state,
                    "label": record["label"],
                    "split": split,
                    "original_width": original_width,
                    "original_height": original_height,
                    "output_width": TARGET_SIZE[0],
                    "output_height": TARGET_SIZE[1],
                })
            if decoded_count != EXPECTED_TOTAL:
                raise ValueError(f"Decoded {decoded_count} ZIP images; expected {EXPECTED_TOTAL}")

        for split in SPLIT_SUBJECTS:
            write_manifest(staging_root / "manifests" / f"{split}.csv", rows_by_split[split])
        write_readme(staging_root / "README_preprocessing.txt")
        duplicate_groups = load_duplicate_groups(metadata_by_path)
        validate_staging(staging_root, source_records, rows_by_split, duplicate_groups)

        # Recheck immediately before publication to avoid replacing a new target.
        if OUTPUT_ROOT.exists():
            raise FileExistsError(
                f"Output directory appeared during processing; refusing to overwrite: {OUTPUT_ROOT}"
            )
        os.rename(staging_root, OUTPUT_ROOT)
    except Exception:
        print(f"Processing or validation failed; staging contents preserved at: {staging_root}")
        raise

    print(f"Published validated MRL Eye dataset to: {OUTPUT_ROOT}")
    print(f"Total output images: {EXPECTED_TOTAL}")


if __name__ == "__main__":
    main()
