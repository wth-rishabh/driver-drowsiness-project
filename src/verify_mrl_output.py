"""Verify the completed MRL Eye preprocessing output without changing files.

Run from any working directory with:
    python src/verify_mrl_output.py

Requires Pillow to fully decode and inspect each processed JPEG.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "mrl_eye"
MANIFEST_ROOT = OUTPUT_ROOT / "manifests"
IMAGE_ROOT = OUTPUT_ROOT / "images"
EXPECTED_TOTAL = 84898
TARGET_SIZE = (224, 224)
SPLIT_SUBJECTS = {
    "train": {
        "s0001", "s0002", "s0003", "s0004", "s0006", "s0012", "s0014",
        "s0015", "s0017", "s0019", "s0021", "s0022", "s0023", "s0024",
        "s0026", "s0029", "s0030", "s0032", "s0033", "s0034", "s0037",
    },
    "val": {
        "s0008", "s0010", "s0016", "s0018", "s0020", "s0025", "s0027",
        "s0028", "s0031",
    },
    "test": {
        "s0005", "s0007", "s0009", "s0011", "s0013", "s0035", "s0036",
    },
}
EXPECTED_COUNTS = {
    "train": {"rows": 58188, "open": 11905, "closed": 46283},
    "val": {"rows": 12875, "open": 3627, "closed": 9248},
    "test": {"rows": 13835, "open": 6193, "closed": 7642},
}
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


def normalized_key(path_text: str) -> str:
    """Normalize manifest paths for duplicate detection on Windows."""
    return path_text.strip().replace("\\", "/").casefold()


def resolve_processed_path(path_text: str) -> Path | None:
    """Resolve a manifest output path and reject paths outside the dataset root."""
    if not path_text.strip():
        return None
    candidate = Path(path_text.strip())
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(OUTPUT_ROOT.resolve())
    except ValueError:
        return None
    return resolved


def main() -> None:
    """Check manifests, image files, subject isolation, and README presence."""
    checks: list[tuple[str, bool, str]] = []

    def report(name: str, passed: bool, detail: str) -> None:
        checks.append((name, passed, detail))

    rows_by_split: dict[str, list[dict[str, str]]] = {}
    manifest_headers_ok = True
    manifest_read_errors: list[str] = []

    for split in ("train", "val", "test"):
        manifest_path = MANIFEST_ROOT / f"{split}.csv"
        try:
            with manifest_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
                reader = csv.DictReader(csv_file)
                if reader.fieldnames != MANIFEST_COLUMNS:
                    manifest_headers_ok = False
                    manifest_read_errors.append(
                        f"{manifest_path.name}: unexpected columns {reader.fieldnames!r}"
                    )
                rows_by_split[split] = list(reader)
        except (OSError, csv.Error) as error:
            rows_by_split[split] = []
            manifest_read_errors.append(f"{manifest_path.name}: {type(error).__name__}: {error}")

    header_detail = "All manifests have the expected columns."
    if manifest_read_errors:
        header_detail = "; ".join(manifest_read_errors[:5])
    report("Manifest files readable and columns valid", manifest_headers_ok and not manifest_read_errors, header_detail)

    for split, expected in EXPECTED_COUNTS.items():
        rows = rows_by_split[split]
        report(
            f"{split} manifest row count",
            len(rows) == expected["rows"],
            f"found {len(rows):,}; expected {expected['rows']:,}",
        )
        class_counts = Counter(row.get("eye_state", "") for row in rows)
        classes_ok = (
            class_counts.get("open", 0) == expected["open"]
            and class_counts.get("closed", 0) == expected["closed"]
            and sum(class_counts.values()) == expected["rows"]
        )
        report(
            f"{split} class counts",
            classes_ok,
            f"open={class_counts.get('open', 0):,} (expected {expected['open']:,}), "
            f"closed={class_counts.get('closed', 0):,} (expected {expected['closed']:,})",
        )

    all_rows = [row for split in ("train", "val", "test") for row in rows_by_split[split]]
    report(
        "Total manifest row count",
        len(all_rows) == EXPECTED_TOTAL,
        f"found {len(all_rows):,}; expected {EXPECTED_TOTAL:,}",
    )

    source_occurrences: dict[str, list[tuple[str, int]]] = defaultdict(list)
    processed_occurrences: dict[str, list[tuple[str, int]]] = defaultdict(list)
    subject_splits: dict[str, set[str]] = defaultdict(set)
    subjects_by_split: dict[str, set[str]] = {split: set() for split in EXPECTED_COUNTS}
    image_path_entries: list[tuple[str, Path | None]] = []

    for split, rows in rows_by_split.items():
        for row_number, row in enumerate(rows, start=2):
            source_path = row.get("source_path", "") or ""
            processed_path_text = row.get("processed_path", "") or ""
            subject_id = (row.get("subject_id", "") or "").strip()
            row_split = (row.get("split", "") or "").strip()
            if source_path.strip():
                source_occurrences[normalized_key(source_path)].append((split, row_number))
            if processed_path_text.strip():
                processed_occurrences[normalized_key(processed_path_text)].append((split, row_number))
            if subject_id:
                subject_splits[subject_id].add(split)
                subjects_by_split[split].add(subject_id)
            if row_split != split:
                # Count split-field errors as an assignment inconsistency below.
                subject_splits[f"<split-field-error:{split}:{row_number}>"] = {split, row_split}
            image_path_entries.append((processed_path_text, resolve_processed_path(processed_path_text)))

    duplicate_sources = {
        path: occurrences for path, occurrences in source_occurrences.items() if len(occurrences) > 1
    }
    report(
        "No duplicate source paths across manifests",
        not duplicate_sources and len(source_occurrences) == len(all_rows),
        f"unique source paths={len(source_occurrences):,}; duplicate paths={len(duplicate_sources):,}",
    )
    duplicate_processed = {
        path: occurrences for path, occurrences in processed_occurrences.items() if len(occurrences) > 1
    }
    report(
        "No duplicate processed paths across manifests",
        not duplicate_processed and len(processed_occurrences) == len(all_rows),
        f"unique processed paths={len(processed_occurrences):,}; duplicate paths={len(duplicate_processed):,}",
    )

    split_conflicts = {subject: splits for subject, splits in subject_splits.items() if len(splits) > 1}
    report(
        "No subject occurs in more than one split; row split fields agree",
        not split_conflicts,
        f"subjects crossing splits or split-field errors={len(split_conflicts)}",
    )
    subject_coverage_ok = True
    subject_coverage_details: list[str] = []
    for split, expected_subjects in SPLIT_SUBJECTS.items():
        missing = expected_subjects - subjects_by_split[split]
        unexpected = subjects_by_split[split] - expected_subjects
        if missing or unexpected:
            subject_coverage_ok = False
            subject_coverage_details.append(
                f"{split}: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
    represented_subjects = set().union(*subjects_by_split.values())
    if len(represented_subjects) != 37:
        subject_coverage_ok = False
        subject_coverage_details.append(f"union has {len(represented_subjects)} subjects, expected 37")
    report(
        "All 37 expected subjects appear in their assigned splits",
        subject_coverage_ok,
        "; ".join(subject_coverage_details) if subject_coverage_details else "All expected subjects are present exactly in their assigned split.",
    )

    existing_path_count = 0
    outside_root_count = 0
    missing_path_examples: list[str] = []
    for path_text, resolved_path in image_path_entries:
        if resolved_path is None:
            outside_root_count += 1
            if len(missing_path_examples) < 5:
                missing_path_examples.append(f"invalid/outside output root: {path_text!r}")
        elif resolved_path.is_file():
            existing_path_count += 1
        elif len(missing_path_examples) < 5:
            missing_path_examples.append(str(resolved_path))
    all_paths_exist = len(image_path_entries) == EXPECTED_TOTAL and existing_path_count == EXPECTED_TOTAL
    exists_detail = f"existing manifest paths={existing_path_count:,}/{len(image_path_entries):,}; outside-root paths={outside_root_count}"
    if missing_path_examples:
        exists_detail += "; examples=" + ", ".join(missing_path_examples)
    report("All processed image paths exist", all_paths_exist, exists_detail)

    valid_image_count = 0
    invalid_image_examples: list[str] = []
    for path_text, resolved_path in image_path_entries:
        if resolved_path is None or not resolved_path.is_file():
            continue
        try:
            with Image.open(resolved_path) as image:
                image.load()
                if image.format == "JPEG" and image.mode == "RGB" and image.size == TARGET_SIZE:
                    valid_image_count += 1
                elif len(invalid_image_examples) < 5:
                    invalid_image_examples.append(
                        f"{path_text}: format={image.format}, mode={image.mode}, size={image.size}"
                    )
        except Exception as error:
            if len(invalid_image_examples) < 5:
                invalid_image_examples.append(f"{path_text}: {type(error).__name__}: {error}")
    images_valid = len(image_path_entries) == EXPECTED_TOTAL and valid_image_count == EXPECTED_TOTAL
    image_detail = f"valid RGB JPEGs at 224x224={valid_image_count:,}/{len(image_path_entries):,}"
    if invalid_image_examples:
        image_detail += "; examples=" + "; ".join(invalid_image_examples)
    report("Every processed image fully decodes as RGB JPEG 224x224", images_valid, image_detail)

    disk_image_counts: dict[str, int] = {}
    for split in EXPECTED_COUNTS:
        split_image_root = IMAGE_ROOT / split
        try:
            disk_image_counts[split] = sum(
                1
                for path in split_image_root.rglob("*")
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
            )
        except OSError:
            disk_image_counts[split] = 0
    disk_total = sum(disk_image_counts.values())
    disk_counts_ok = disk_total == EXPECTED_TOTAL and all(
        disk_image_counts[split] == EXPECTED_COUNTS[split]["rows"]
        for split in EXPECTED_COUNTS
    )
    disk_detail = ", ".join(f"{split}={count:,}" for split, count in disk_image_counts.items())
    report("Processed image files on disk match split totals", disk_counts_ok, f"{disk_detail}; total={disk_total:,}")

    readme_path = OUTPUT_ROOT / "README_preprocessing.txt"
    report(
        "README_preprocessing.txt exists",
        readme_path.is_file(),
        str(readme_path),
    )

    print("\nMRL EYE OUTPUT VERIFICATION")
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")

    print("\nFINAL IMAGE COUNTS")
    for split, count in disk_image_counts.items():
        print(f"{split}: {count:,} image files; {len(rows_by_split[split]):,} manifest rows")
    print(f"Total: {disk_total:,} image files; {len(all_rows):,} manifest rows")

    failed_checks = sum(not passed for _, passed, _ in checks)
    print(f"\nRESULT: {'PASS' if failed_checks == 0 else 'FAIL'} ({failed_checks} failed checks)")
    if failed_checks:
        sys.exit(1)


if __name__ == "__main__":
    main()
