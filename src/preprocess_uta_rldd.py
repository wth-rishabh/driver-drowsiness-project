"""Preprocess listed UTA-RLDD images into a split-preserving image dataset.

This script reads the original ZIP without extracting or changing it. It writes
processed JPEGs and manifests under data/processed/uta_rldd/. The output root
must not exist; existing files and directories are never overwritten.

Run from any working directory with:
    python src/preprocess_uta_rldd.py

Requires Pillow.
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "uta-rldd" / "archive (1).zip"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "uta_rldd"

SPLITS = ("train", "val", "test")
CLASSES = ("active", "fatigue")
FOLDER_LABELS = {"active": 0, "fatigue": 1}
EXPECTED_COUNTS = {"train": 6384, "val": 1715, "test": 909}
UNLISTED_COUNTS = {"train": 2670, "val": 109, "test": 0}
TARGET_SIZE = (224, 224)
JPEG_QUALITY = 95
BACKGROUND_RGB = (0, 0, 0)
MANIFEST_COLUMNS = [
    "dataset",
    "split",
    "image_id",
    "source_path",
    "processed_path",
    "class_folder",
    "label",
    "label_name",
    "source_label_raw",
    "folder_label_raw",
    "label_disagreement",
    "label_list_status",
    "width_original",
    "height_original",
    "width_processed",
    "height_processed",
    "source_format",
    "processed_format",
    "color_mode",
    "readable",
    "preprocessing_version",
]
UNLISTED_COLUMNS = [
    "dataset",
    "source_path",
    "split_folder",
    "class_folder",
    "label_list_status",
    "assigned_split",
    "source_label_raw",
]


def parse_label_lists(archive: zipfile.ZipFile) -> tuple[dict[str, list[dict]], set[str]]:
    """Read and validate the three official lists without changing their data."""
    archive_names = {info.filename for info in archive.infolist() if not info.is_dir()}
    records_by_split: dict[str, list[dict]] = {}
    all_listed_paths: set[str] = set()

    for split in SPLITS:
        list_path = f"{split}.txt"
        if list_path not in archive_names:
            raise FileNotFoundError(f"Required root-level label list is missing: {list_path}")

        try:
            text = archive.read(list_path).decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"Could not decode {list_path} as UTF-8: {error}") from error

        records: list[dict] = []
        seen_in_split: set[str] = set()
        for line_number, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(
                    f"Malformed {list_path} line {line_number}: expected path and one numeric label"
                )

            source_path, raw_label = fields
            normalized_path = source_path.replace("\\", "/")
            parts = PurePosixPath(normalized_path).parts
            if (
                normalized_path != source_path
                or len(parts) != 3
                or parts[0] != split
                or parts[1] not in CLASSES
                or PurePosixPath(parts[2]).suffix.lower() != ".jpg"
            ):
                raise ValueError(
                    f"Unexpected path in {list_path} line {line_number}: {source_path}"
                )
            if raw_label not in ("0", "1"):
                raise ValueError(
                    f"Non-binary raw label in {list_path} line {line_number}: {raw_label}"
                )
            if normalized_path in seen_in_split:
                raise ValueError(f"Duplicate path in {list_path}: {normalized_path}")
            if normalized_path in all_listed_paths:
                raise ValueError(f"Source image appears in more than one split: {normalized_path}")
            if normalized_path not in archive_names:
                raise FileNotFoundError(
                    f"Listed source image is missing from the ZIP: {normalized_path}"
                )

            class_folder = parts[1]
            folder_label = FOLDER_LABELS[class_folder]
            records.append({
                "split": split,
                "source_path": normalized_path,
                "class_folder": class_folder,
                "label": folder_label,
                "source_label_raw": raw_label,
                "folder_label_raw": str(folder_label),
                "label_disagreement": str(int(int(raw_label) != folder_label)).lower(),
                "list_path": list_path,
            })
            seen_in_split.add(normalized_path)
            all_listed_paths.add(normalized_path)

        expected_count = EXPECTED_COUNTS[split]
        if len(records) != expected_count:
            raise ValueError(
                f"{list_path} has {len(records)} valid records; expected {expected_count}"
            )
        records_by_split[split] = records

    if len(all_listed_paths) != sum(EXPECTED_COUNTS.values()):
        raise ValueError("The combined official lists do not contain exactly 9,008 unique paths")
    return records_by_split, all_listed_paths


def find_unlisted_images(
    archive: zipfile.ZipFile, listed_paths: set[str]
) -> dict[str, list[dict]]:
    """Inventory archive images absent from lists, without assigning them."""
    unlisted: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for info in archive.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".jpg"):
            continue
        parts = PurePosixPath(info.filename).parts
        if len(parts) != 3 or parts[0] not in SPLITS or parts[1] not in CLASSES:
            raise ValueError(f"Unexpected JPG path in archive: {info.filename}")
        if info.filename not in listed_paths:
            unlisted[parts[0]].append({
                "source_path": info.filename,
                "split_folder": parts[0],
                "class_folder": parts[1],
                "label_list_status": "unlisted",
                "assigned_split": "unassigned",
                "source_label_raw": "",
            })

    for split in SPLITS:
        found = len(unlisted[split])
        expected = UNLISTED_COUNTS[split]
        if found != expected:
            raise ValueError(f"Found {found} unlisted {split} images; expected {expected}")
    return unlisted


def prepare_image(source_bytes: bytes) -> tuple[bytes, tuple[int, int]]:
    """Return JPEG bytes after RGB conversion, LANCZOS fit, and centered padding."""
    with Image.open(io.BytesIO(source_bytes)) as source:
        source.load()
        original_size = source.size
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail(TARGET_SIZE, Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", TARGET_SIZE, BACKGROUND_RGB)
        left = (TARGET_SIZE[0] - image.width) // 2
        top = (TARGET_SIZE[1] - image.height) // 2
        canvas.paste(image, (left, top))

        output = io.BytesIO()
        canvas.save(output, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        return output.getvalue(), original_size


def write_csv_exclusive(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Write a UTF-8 CSV using exclusive creation, never replacing a file."""
    with path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_readme(
    path: Path,
    mismatch_counts: Counter,
    class_counts: dict[str, Counter],
    unlisted: dict[str, list[dict]],
) -> None:
    lines = [
        "UTA-RLDD preprocessing README",
        "",
        f"Source archive: {ZIP_PATH.relative_to(PROJECT_ROOT)}",
        "Official split assignments were copied from the root train.txt, val.txt, and test.txt lists.",
        "Only images listed in those files were processed.",
        "Unlisted train/validation images are inventoried as unassigned and were not processed.",
        "",
        "Label decisions:",
        "  Folder class active maps to project label 0 (active).",
        "  Folder class fatigue maps to project label 1 (fatigue).",
        "  Original numeric list value is retained separately as source_label_raw.",
        "  label_disagreement is true when the numeric value differs from the folder mapping.",
        "  Folder class is the class source; the original numeric value is not overwritten.",
        "",
        "Image transformations:",
        "  Decode source JPG; apply EXIF orientation; convert to RGB.",
        "  Fit within 224x224 while preserving aspect ratio, using LANCZOS resampling.",
        "  Center on a 224x224 black RGB canvas (centered padding; no stretching).",
        "  Save as JPEG, quality 95, optimized encoding.",
        "  No augmentation, normalization, or rebalancing is applied.",
        "",
        "Output counts:",
    ]
    for split in SPLITS:
        lines.append(
            f"  {split}: {sum(class_counts[split].values())} processed "
            f"(active={class_counts[split]['active']}, fatigue={class_counts[split]['fatigue']})"
        )
    lines.append(f"  Total processed: {sum(EXPECTED_COUNTS.values())}")
    lines.append("")
    lines.append("Folder/numeric label disagreements among listed images:")
    for split in SPLITS:
        lines.append(f"  {split}: {mismatch_counts[split]}")
    lines.append(f"  Total: {sum(mismatch_counts.values())}")
    lines.append("")
    lines.append("Unlisted images left unassigned (not processed):")
    for split in SPLITS:
        lines.append(f"  {split}: {len(unlisted[split])}")
    lines.extend([
        "",
        "Each processed JPEG was reopened and fully decoded after writing.",
        "Original and processed dimensions are recorded in the split manifests.",
        "Output paths preserve each source split/class/filename beneath images/.",
    ])
    with path.open("x", encoding="utf-8", newline="\n") as readme:
        readme.write("\n".join(lines) + "\n")


def validate_staging_directory(staging_root: Path) -> None:
    """Check staged manifests and image files before publishing the dataset."""
    expected_image_paths: set[str] = set()
    all_source_paths: set[str] = set()
    split_counts: dict[str, int] = {}

    for split in SPLITS:
        manifest_path = staging_root / "manifests" / f"{split}.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Staged manifest is missing: {manifest_path}")
        with manifest_path.open("r", newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))

        expected_count = EXPECTED_COUNTS[split]
        if len(rows) != expected_count:
            raise RuntimeError(
                f"Staged {split}.csv has {len(rows)} rows; expected {expected_count}"
            )
        split_counts[split] = len(rows)
        split_sources: set[str] = set()
        split_output_paths: set[str] = set()
        for row in rows:
            source_path = row["source_path"]
            row_split = row["split"]
            class_folder = row["class_folder"]
            if row_split not in SPLITS:
                raise RuntimeError(f"Invalid split in {manifest_path}: {row_split!r}")
            if row_split != split:
                raise RuntimeError(
                    f"Manifest split mismatch in {manifest_path}: {source_path}"
                )
            if class_folder not in CLASSES:
                raise RuntimeError(
                    f"Invalid class_folder in {manifest_path}: {class_folder!r}"
                )

            expected_label = FOLDER_LABELS[class_folder]
            if row["label"] != str(expected_label) or row["label_name"] != class_folder:
                raise RuntimeError(
                    f"Label/class mismatch in {manifest_path}: {source_path} "
                    f"(class={class_folder}, label={row['label']!r}, "
                    f"label_name={row['label_name']!r})"
                )
            if row["source_label_raw"] not in ("0", "1"):
                raise RuntimeError(
                    f"Invalid source_label_raw in {manifest_path}: "
                    f"{source_path} ({row['source_label_raw']!r})"
                )
            if row["folder_label_raw"] != str(expected_label):
                raise RuntimeError(
                    f"folder_label_raw does not match class_folder in {manifest_path}: "
                    f"{source_path}"
                )
            expected_disagreement = str(
                int(row["source_label_raw"] != row["folder_label_raw"])
            )
            if row["label_disagreement"] != expected_disagreement:
                raise RuntimeError(
                    f"Incorrect label_disagreement in {manifest_path}: {source_path}"
                )

            if source_path in split_sources or source_path in all_source_paths:
                raise RuntimeError(f"Source image occurs more than once or crosses splits: {source_path}")
            split_sources.add(source_path)
            all_source_paths.add(source_path)

            processed_path = PurePosixPath(row["processed_path"])
            expected_prefix = ("data", "processed", "uta_rldd", "images")
            if processed_path.parts[:4] != expected_prefix:
                raise RuntimeError(f"Manifest processed_path is outside the output tree: {processed_path}")
            if (
                len(processed_path.parts) != 7
                or processed_path.parts[4] != row_split
                or processed_path.parts[5] != class_folder
                or PurePosixPath(processed_path.parts[6]).suffix.lower() != ".jpg"
            ):
                raise RuntimeError(
                    f"processed_path does not match row split/class in {manifest_path}: "
                    f"{processed_path}"
                )
            relative_image_path = Path(*processed_path.parts[4:]).as_posix()
            if relative_image_path in split_output_paths:
                raise RuntimeError(f"Duplicate processed path in {split}.csv: {relative_image_path}")
            split_output_paths.add(relative_image_path)
            expected_image_paths.add(relative_image_path)

        if len(split_sources) != expected_count:
            raise RuntimeError(f"{split} manifest source-path count is incorrect")

        unlisted_path = staging_root / "manifests" / f"unlisted_{split}.csv"
        if split in ("train", "val"):
            if not unlisted_path.is_file():
                raise FileNotFoundError(f"Unlisted-image manifest is missing: {unlisted_path}")
            with unlisted_path.open("r", newline="", encoding="utf-8") as csv_file:
                unlisted_rows = list(csv.DictReader(csv_file))
            if len(unlisted_rows) != UNLISTED_COUNTS[split]:
                raise RuntimeError(
                    f"{unlisted_path.name} has {len(unlisted_rows)} rows; "
                    f"expected {UNLISTED_COUNTS[split]}"
                )
            if any(row["assigned_split"] != "unassigned" for row in unlisted_rows):
                raise RuntimeError(f"Unlisted records were assigned a split in {unlisted_path.name}")

    total_manifest_rows = sum(split_counts.values())
    if total_manifest_rows != 9008:
        raise RuntimeError(f"Staged manifests contain {total_manifest_rows} rows; expected 9,008")

    images_root = staging_root / "images"
    actual_files = [path for path in images_root.rglob("*") if path.is_file()]
    if any(path.suffix.lower() != ".jpg" for path in actual_files):
        raise RuntimeError("Staged images directory contains a non-JPEG file")
    actual_image_paths = {path.relative_to(images_root).as_posix() for path in actual_files}
    if len(actual_files) != 9008 or actual_image_paths != expected_image_paths:
        raise RuntimeError(
            "Staged image files do not match manifest paths/counts "
            f"(files={len(actual_files)}, manifest_paths={len(expected_image_paths)})"
        )

    # Reopen and fully decode every output image as the final integrity check.
    for path in actual_files:
        with Image.open(path) as image:
            image.load()
            if image.format != "JPEG" or image.mode != "RGB" or image.size != TARGET_SIZE:
                raise RuntimeError(
                    f"Staged image failed final JPEG/RGB/224x224 validation: {path} "
                    f"({image.format}, {image.mode}, {image.size})"
                )

    readme_path = staging_root / "README_preprocessing.txt"
    if not readme_path.is_file():
        raise FileNotFoundError(f"Staged preprocessing README is missing: {readme_path}")


def main() -> None:
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"UTA-RLDD archive was not found: {ZIP_PATH}")
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT_ROOT}"
        )

    staging_root: Path | None = None
    try:
        staging_root = Path(tempfile.mkdtemp(
            prefix=".uta_rldd_staging_",
            dir=OUTPUT_ROOT.parent,
        ))

        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            records_by_split, listed_paths = parse_label_lists(archive)
            unlisted_by_split = find_unlisted_images(archive, listed_paths)

            # Validate all source images before writing processed outputs.
            for split in SPLITS:
                for record in records_by_split[split]:
                    try:
                        with archive.open(record["source_path"], "r") as stream:
                            with Image.open(stream) as image:
                                image.load()
                    except Exception as error:
                        raise OSError(
                            f"Listed source image cannot be decoded: {record['source_path']}: {error}"
                        ) from error

            class_counts = {split: Counter() for split in SPLITS}
            mismatch_counts: Counter = Counter()
            manifests: dict[str, list[dict]] = {split: [] for split in SPLITS}
            (staging_root / "images").mkdir()
            (staging_root / "manifests").mkdir()

            for split in SPLITS:
                for record in records_by_split[split]:
                    source_path = record["source_path"]
                    output_relative = Path("images") / split / record["class_folder"] / Path(source_path).name
                    output_path = staging_root / output_relative
                    output_path.parent.mkdir(parents=True, exist_ok=True)

                    with archive.open(source_path, "r") as stream:
                        source_bytes = stream.read()
                    jpeg_bytes, original_size = prepare_image(source_bytes)

                    # Exclusive file creation also guards against any filename collision.
                    with output_path.open("xb") as output_file:
                        output_file.write(jpeg_bytes)

                    try:
                        with Image.open(output_path) as check_image:
                            check_image.load()
                            if check_image.format != "JPEG" or check_image.mode != "RGB":
                                raise ValueError(
                                    f"Unexpected processed image format/mode: "
                                    f"{check_image.format}/{check_image.mode}"
                                )
                            processed_size = check_image.size
                            if processed_size != TARGET_SIZE:
                                raise ValueError(
                                    f"Unexpected processed dimensions: {processed_size}"
                                )
                    except Exception as error:
                        raise OSError(
                            f"Processed image failed validation: {output_path}: {error}"
                        ) from error

                    disagreement = record["label_disagreement"] == "true"
                    mismatch_counts[split] += int(disagreement)
                    class_counts[split][record["class_folder"]] += 1
                    manifests[split].append({
                        "dataset": "UTA-RLDD",
                        "split": split,
                        "image_id": Path(source_path).stem,
                        "source_path": source_path,
                        "processed_path": (Path("data/processed/uta_rldd") / output_relative).as_posix(),
                        "class_folder": record["class_folder"],
                        "label": record["label"],
                        "label_name": record["class_folder"],
                        "source_label_raw": record["source_label_raw"],
                        "folder_label_raw": record["folder_label_raw"],
                        "label_disagreement": record["label_disagreement"],
                        "label_list_status": "listed",
                        "width_original": original_size[0],
                        "height_original": original_size[1],
                        "width_processed": processed_size[0],
                        "height_processed": processed_size[1],
                        "source_format": "JPEG",
                        "processed_format": "JPEG",
                        "color_mode": "RGB",
                        "readable": "true",
                        "preprocessing_version": "uta_rldd_v1",
                    })

            for split in SPLITS:
                actual_count = len(manifests[split])
                if actual_count != EXPECTED_COUNTS[split]:
                    raise RuntimeError(
                        f"Processed {actual_count} {split} images; expected {EXPECTED_COUNTS[split]}"
                    )
                manifest_path = staging_root / "manifests" / f"{split}.csv"
                write_csv_exclusive(manifest_path, MANIFEST_COLUMNS, manifests[split])

            for split in ("train", "val"):
                write_csv_exclusive(
                    staging_root / "manifests" / f"unlisted_{split}.csv",
                    UNLISTED_COLUMNS,
                    [
                        {
                            "dataset": "UTA-RLDD",
                            "source_path": row["source_path"],
                            "split_folder": row["split_folder"],
                            "class_folder": row["class_folder"],
                            "label_list_status": row["label_list_status"],
                            "assigned_split": row["assigned_split"],
                            "source_label_raw": row["source_label_raw"],
                        }
                        for row in unlisted_by_split[split]
                    ],
                )

            if sum(len(rows) for rows in manifests.values()) != 9008:
                raise RuntimeError("Final processed manifest total is not 9,008")
            write_readme(
                staging_root / "README_preprocessing.txt",
                mismatch_counts,
                class_counts,
                unlisted_by_split,
            )

        validate_staging_directory(staging_root)
        if OUTPUT_ROOT.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output directory: {OUTPUT_ROOT}"
            )
        # Staging and final paths share a parent, so this is a same-filesystem publish.
        os.rename(staging_root, OUTPUT_ROOT)

        print(f"UTA-RLDD preprocessing completed: {OUTPUT_ROOT}")
        print("Processed counts: train=6384, val=1715, test=909, total=9008")
        print(
            "Unassigned files: train=2670, val=109; folder/list label disagreements: "
            f"{sum(mismatch_counts.values())}"
        )
    except Exception:
        if staging_root is not None and staging_root.exists():
            print(
                "Processing failed; final output was not published. "
                f"Staging contents were preserved at: {staging_root}"
            )
        raise


if __name__ == "__main__":
    main()
