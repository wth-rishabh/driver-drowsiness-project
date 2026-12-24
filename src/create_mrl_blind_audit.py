"""Create a reproducible, blinded MRL Eye image audit sample.

Run from any working directory with::

    python src/create_mrl_blind_audit.py

This script samples existing processed images and writes them to a new audit
directory. It never modifies the source manifests or dataset images, and it
does not classify images or train a model. Requires pandas, NumPy, and Pillow.
"""

from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "processed" / "mrl_eye"
MANIFEST_PATHS = {
    split: DATASET_ROOT / "manifests" / f"{split}.csv"
    for split in ("train", "val", "test")
}
AUDIT_ROOT = PROJECT_ROOT / "data" / "audits" / "mrl_eye_blind"
INTERNAL_MAPPING_PATH = (
    PROJECT_ROOT / "data" / "audits" / "internal" / "mrl_eye_internal_mapping.csv"
)
SAMPLE_PER_CLASS = 100
RANDOM_SEED = 42
EXPECTED_STATES = ("open", "closed")
REQUIRED_MANIFEST_COLUMNS = {
    "processed_path",
    "eye_state",
    "label",
    "subject_id",
    "split",
}
REVIEWER_COLUMNS = ["audit_id", "observed_state", "comments"]
REVIEWER_MATERIAL_FILES = (
    "audit_manifest.csv",
    "reviewer_1.csv",
    "reviewer_2.csv",
    "reviewer_instructions.txt",
)
FORMAT_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "BMP": ".bmp",
    "WEBP": ".webp",
    "TIFF": ".tif",
}


class AuditCreationError(RuntimeError):
    """Raised when the audit cannot be safely created or validated."""


def read_manifests() -> pd.DataFrame:
    """Load and combine manifests, checking required fields and split values."""
    frames: list[pd.DataFrame] = []
    errors: list[str] = []

    for split, manifest_path in MANIFEST_PATHS.items():
        if not manifest_path.is_file():
            errors.append(f"Missing manifest: {manifest_path}")
            continue
        try:
            frame = pd.read_csv(manifest_path, dtype={"subject_id": "string"})
        except (
            OSError,
            UnicodeDecodeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as error:
            errors.append(
                f"Could not read {manifest_path}: {type(error).__name__}: {error}"
            )
            continue

        missing = sorted(REQUIRED_MANIFEST_COLUMNS - set(frame.columns))
        if missing:
            errors.append(f"{manifest_path.name} is missing columns: {missing}")
            continue

        frame = frame.copy()
        frame["split"] = frame["split"].astype("string").str.strip().str.casefold()
        unexpected_splits = sorted(
            str(value)
            for value in frame["split"].dropna().unique()
            if value != split
        )
        if unexpected_splits or frame["split"].isna().any():
            errors.append(
                f"Split values in {manifest_path.name} do not match {split!r}: "
                f"unexpected={unexpected_splits}, missing={int(frame['split'].isna().sum())}"
            )
            continue

        frame["eye_state"] = (
            frame["eye_state"].astype("string").str.strip().str.casefold()
        )
        frames.append(frame)

    if errors:
        raise AuditCreationError("Manifest validation failed:\n- " + "\n- ".join(errors))
    if not frames:
        raise AuditCreationError("No usable manifests were loaded.")

    combined = pd.concat(frames, ignore_index=True)
    unexpected_states = sorted(
        str(value)
        for value in combined["eye_state"].dropna().unique()
        if value not in EXPECTED_STATES
    )
    if combined["eye_state"].isna().any() or unexpected_states:
        raise AuditCreationError(
            "Manifest eye_state values must be open or closed; "
            f"missing={int(combined['eye_state'].isna().sum())}, "
            f"unexpected={unexpected_states}."
        )
    if combined["processed_path"].isna().any() or combined["processed_path"].astype("string").str.strip().eq("").any():
        raise AuditCreationError("A manifest row has a missing or blank processed_path.")
    if combined["subject_id"].isna().any() or combined["subject_id"].astype("string").str.strip().eq("").any():
        raise AuditCreationError("A manifest row has a missing or blank subject_id.")
    if combined["label"].isna().any() or combined["label"].astype("string").str.strip().eq("").any():
        raise AuditCreationError("A manifest row has a missing or blank original label.")
    return combined


def resolve_processed_image(value: Any) -> Path:
    """Resolve a manifest path and ensure it points inside the processed dataset."""
    raw = str(value).strip()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(DATASET_ROOT.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise AuditCreationError(
            f"Invalid or out-of-dataset processed_path: {raw!r} ({error})"
        ) from error
    if not resolved.is_file():
        raise AuditCreationError(f"Processed image is not a file: {resolved}")
    return resolved


def unique_manifest_images(manifests: pd.DataFrame) -> pd.DataFrame:
    """Normalize and deduplicate paths, rejecting conflicting duplicate rows."""
    data = manifests.copy()
    data["_normalized_path"] = (
        data["processed_path"]
        .astype("string")
        .str.strip()
        .str.replace("\\", "/", regex=False)
        .str.casefold()
    )
    duplicate_rows = data.loc[data["_normalized_path"].duplicated(keep=False)]
    for path_key, group in duplicate_rows.groupby("_normalized_path", sort=False):
        for field in ("eye_state", "label", "subject_id", "split"):
            if group[field].astype("string").nunique(dropna=False) > 1:
                raise AuditCreationError(
                    f"Duplicate processed_path has conflicting {field} values: {path_key}"
                )
    # Repeated identical manifest entries represent one image and must not
    # increase its chance of selection.
    return data.drop_duplicates(subset="_normalized_path", keep="first").copy()


def choose_sample(manifests: pd.DataFrame) -> pd.DataFrame:
    """Select by subject in seeded round-robin order, then shuffle the sample."""
    data = unique_manifest_images(manifests)

    counts = data["eye_state"].value_counts().to_dict()
    for state in EXPECTED_STATES:
        if int(counts.get(state, 0)) < SAMPLE_PER_CLASS:
            raise AuditCreationError(
                f"Not enough {state!r} images to sample {SAMPLE_PER_CLASS}; "
                f"found {int(counts.get(state, 0))}."
            )

    rng = np.random.default_rng(RANDOM_SEED)
    selected_parts: list[pd.DataFrame] = []
    for state in EXPECTED_STATES:
        candidates = data.loc[data["eye_state"].eq(state)].copy()
        candidates["_subject_key"] = (
            candidates["subject_id"].astype("string").str.strip().str.casefold()
        )
        subject_groups: dict[str, pd.DataFrame] = {
            str(subject): group.iloc[rng.permutation(len(group))].copy()
            for subject, group in candidates.groupby("_subject_key", sort=True)
        }
        subject_order = list(subject_groups)
        rng.shuffle(subject_order)
        offsets = {subject: 0 for subject in subject_order}
        class_rows: list[pd.Series] = []

        # Round-robin through subjects, taking no second image from a subject
        # until every other subject with an available image has had a turn.
        while len(class_rows) < SAMPLE_PER_CLASS:
            made_progress = False
            for subject in subject_order:
                offset = offsets[subject]
                group = subject_groups[subject]
                if offset < len(group):
                    class_rows.append(group.iloc[offset])
                    offsets[subject] += 1
                    made_progress = True
                    if len(class_rows) == SAMPLE_PER_CLASS:
                        break
            if not made_progress:
                raise AuditCreationError(
                    f"Could not select {SAMPLE_PER_CLASS} unique {state} images."
                )

        selected_parts.append(pd.DataFrame(class_rows).drop(columns="_subject_key"))

    selected = pd.concat(selected_parts, ignore_index=True)
    order = rng.permutation(len(selected))
    selected = selected.iloc[order].reset_index(drop=True)
    selected = selected.drop(columns="_normalized_path", errors="ignore")
    # Assign anonymous IDs only after class sampling and final-order randomization.
    selected.insert(
        0,
        "audit_id",
        [f"AUDIT_{number:04d}" for number in range(1, len(selected) + 1)],
    )
    return selected


def image_extension(image_path: Path) -> str:
    """Decode an image and return an extension based on its actual format."""
    try:
        with Image.open(image_path) as image:
            image.load()
            image_format = image.format
    except Exception as error:
        raise AuditCreationError(
            f"Selected source image cannot be decoded: {image_path} "
            f"({type(error).__name__}: {error})"
        ) from error
    extension = FORMAT_EXTENSIONS.get(str(image_format).upper())
    if extension is None:
        raise AuditCreationError(
            f"Unsupported image format {image_format!r} for {image_path}."
        )
    return extension


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a UTF-8 CSV with a stable header and line endings."""
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def reviewer_instructions() -> str:
    """Return the blinded reviewer guidance text."""
    return (
        "MRL Eye Blind Visual Audit\n"
        "==========================\n\n"
        "Review the visible eye state only.\n"
        "Do not guess based on image quality or subject identity.\n"
        "Use 'uncertain' when the eye state cannot be judged confidently.\n"
        "Do not consult original labels.\n\n"
        "For each audit_id, enter one observed_state value: open, closed, or uncertain.\n"
        "Use comments only to record brief observations relevant to the visible eye state.\n"
    )


def validate_reviewer_materials(
    reviewer_root: Path,
    rows: list[dict[str, str]],
    selected: pd.DataFrame,
) -> None:
    """Check reviewer files expose only anonymous IDs and blank response fields."""
    allowed_manifest_columns = ["audit_id", "image_filename"]
    for filename in REVIEWER_MATERIAL_FILES:
        path = reviewer_root / filename
        if not path.is_file():
            raise AuditCreationError(f"Reviewer material is missing: {path}")

    with (reviewer_root / "audit_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as input_file:
        reader = csv.DictReader(input_file)
        manifest_rows = list(reader)
        if reader.fieldnames != allowed_manifest_columns:
            raise AuditCreationError(
                "Audit manifest contains unexpected columns: "
                f"{reader.fieldnames!r}."
            )
    if len(manifest_rows) != len(rows):
        raise AuditCreationError(
            f"Audit manifest has {len(manifest_rows)} rows; expected {len(rows)}."
        )

    expected_ids = {row["audit_id"] for row in rows}
    if len(expected_ids) != len(rows):
        raise AuditCreationError("Audit manifest contains duplicate anonymous IDs.")
    if {row["audit_id"] for row in manifest_rows} != expected_ids:
        raise AuditCreationError("Audit manifest IDs do not match the selected sample.")
    for row in manifest_rows:
        if row["audit_id"] not in expected_ids:
            raise AuditCreationError("Audit manifest contains an unexpected audit ID.")
        if Path(row["image_filename"]).stem != row["audit_id"]:
            raise AuditCreationError(
                "Audit manifest image filename is not anonymous: "
                f"{row['image_filename']!r}."
            )
        if Path(row["image_filename"]).suffix.lower() not in FORMAT_EXTENSIONS.values():
            raise AuditCreationError(
                f"Audit manifest has an unsupported anonymous image extension: "
                f"{row['image_filename']!r}."
            )
    for filename in ("reviewer_1.csv", "reviewer_2.csv"):
        with (reviewer_root / filename).open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            reviewer_rows = list(reader)
            if reader.fieldnames != REVIEWER_COLUMNS:
                raise AuditCreationError(
                    f"{filename} has unexpected columns: {reader.fieldnames!r}."
                )
        if {row["audit_id"] for row in reviewer_rows} != expected_ids:
            raise AuditCreationError(f"{filename} audit IDs do not match the sample.")
        if len(reviewer_rows) != len(expected_ids):
            raise AuditCreationError(f"{filename} contains duplicate or missing audit rows.")
        if any(row["observed_state"] or row["comments"] for row in reviewer_rows):
            raise AuditCreationError(f"{filename} response fields are not blank.")

    # Reviewer-facing CSVs must have the intended columns only. In particular,
    # original labels, numeric labels, subject IDs, filenames, and source paths
    # are not written into or allowed as additional columns in those files.
    reviewer_csvs = ["audit_manifest.csv", "reviewer_1.csv", "reviewer_2.csv"]
    forbidden_headers = {
        "eye_state", "eye_state_numeric", "label", "subject_id", "split",
        "original_filename", "source_path", "processed_path", "image_path",
    }
    for filename in reviewer_csvs:
        reviewer_path = reviewer_root / filename
        with reviewer_path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.reader(input_file)
            header = next(reader, [])
        if forbidden_headers.intersection(column.casefold() for column in header):
            raise AuditCreationError(
                f"{filename} exposes a forbidden original-data field."
            )
        contents = reviewer_path.read_text(encoding="utf-8").casefold()
        for subject_id in selected["subject_id"].astype("string").str.strip().unique():
            if subject_id and str(subject_id).casefold() in contents:
                raise AuditCreationError(
                    f"{filename} exposes an original subject identifier: {subject_id}."
                )
        for path_column in ("processed_path", "source_path", "original_filename"):
            if path_column in selected:
                for original_value in selected[path_column].dropna().astype(str).unique():
                    value = original_value.strip().casefold()
                    if value and value in contents:
                        raise AuditCreationError(
                            f"{filename} exposes an original {path_column} value."
                        )

    instruction_text = (reviewer_root / "reviewer_instructions.txt").read_text(
        encoding="utf-8"
    ).casefold()
    if any(
        subject_id and str(subject_id).casefold() in instruction_text
        for subject_id in selected["subject_id"].astype("string").str.strip().unique()
    ):
        raise AuditCreationError(
            "Reviewer instructions expose an original subject identifier."
        )


def build_audit(
    selected: pd.DataFrame,
    reviewer_root: Path,
    staged_mapping_path: Path,
) -> list[dict[str, str]]:
    """Create reviewer materials and stage the private mapping separately."""
    images_dir = reviewer_root / "images"
    images_dir.mkdir(parents=True)
    reviewer_manifest_rows: list[dict[str, str]] = []
    mapping_rows: list[dict[str, Any]] = []
    audit_ids: set[str] = set()

    for row in selected.to_dict(orient="records"):
        audit_id = str(row["audit_id"])
        if audit_id in audit_ids:
            raise AuditCreationError(f"Duplicate anonymous audit ID: {audit_id}")
        audit_ids.add(audit_id)

        source_path = resolve_processed_image(row["processed_path"])
        try:
            with Image.open(source_path) as source_image:
                source_image.load()
                source_format = source_image.format
                source_size = source_image.size
                source_mode = source_image.mode
                extension = FORMAT_EXTENSIONS.get(str(source_format).upper())
                if extension is None:
                    raise AuditCreationError(
                        f"Unsupported image format {source_format!r} for {source_path}."
                    )

                anonymous_filename = f"{audit_id}{extension}"
                destination = images_dir / anonymous_filename
                fresh_image = source_image.copy()
                # Keep decoded pixels, size, mode, and format while removing
                # EXIF, comments, and other metadata carried in Pillow's info.
                fresh_image.info.clear()
                fresh_image.save(destination, format=source_format)

            # Reopen the saved image and verify it fully decodes with the same
            # format, dimensions, and mode as the source image.
            with Image.open(destination) as copied_image:
                copied_image.load()
                allowed_jfif_keys = {
                    "jfif",
                    "jfif_version",
                    "jfif_unit",
                    "jfif_density",
                }
                unexpected_metadata = set(copied_image.info) - allowed_jfif_keys
                if unexpected_metadata:
                    raise AuditCreationError(
                        f"Saved image still contains metadata: {destination} "
                        f"({sorted(unexpected_metadata)})."
                    )
                if copied_image.format != source_format:
                    raise AuditCreationError(
                        f"Saved image format changed for {destination}: "
                        f"{copied_image.format!r} != {source_format!r}."
                    )
                if copied_image.size != source_size:
                    raise AuditCreationError(
                        f"Saved image dimensions changed for {destination}: "
                        f"{copied_image.size!r} != {source_size!r}."
                    )
                if copied_image.mode != source_mode:
                    raise AuditCreationError(
                        f"Saved image mode changed for {destination}: "
                        f"{copied_image.mode!r} != {source_mode!r}."
                    )
        except Exception as error:
            if isinstance(error, AuditCreationError):
                raise
            raise AuditCreationError(
                f"Could not create or validate anonymous image from {source_path} "
                f"({type(error).__name__}: {error})"
            ) from error

        reviewer_manifest_rows.append(
            {"audit_id": audit_id, "image_filename": anonymous_filename}
        )
        mapping_rows.append(
            {
                "audit_id": audit_id,
                "processed_path": row["processed_path"],
                "eye_state": row["eye_state"],
                "label": row["label"],
                "subject_id": row["subject_id"],
                "split": row["split"],
            }
        )

    write_csv(
        reviewer_root / "audit_manifest.csv",
        ["audit_id", "image_filename"],
        reviewer_manifest_rows,
    )
    blank_review_rows = [
        {"audit_id": row["audit_id"], "observed_state": "", "comments": ""}
        for row in reviewer_manifest_rows
    ]
    for reviewer_number in (1, 2):
        write_csv(
            reviewer_root / f"reviewer_{reviewer_number}.csv",
            REVIEWER_COLUMNS,
            blank_review_rows,
        )
    (reviewer_root / "reviewer_instructions.txt").write_text(
        reviewer_instructions(), encoding="utf-8", newline="\n"
    )
    write_csv(
        staged_mapping_path,
        ["audit_id", "processed_path", "eye_state", "label", "subject_id", "split"],
        mapping_rows,
    )
    validate_reviewer_materials(reviewer_root, reviewer_manifest_rows, selected)
    return reviewer_manifest_rows


def validate_mapping(mapping_path: Path, expected_rows: int = 200) -> None:
    """Validate the private mapping schema and row count."""
    expected_columns = [
        "audit_id", "processed_path", "eye_state", "label", "subject_id", "split"
    ]
    if not mapping_path.is_file():
        raise AuditCreationError(f"Internal mapping was not created: {mapping_path}")
    with mapping_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        rows = list(reader)
        if reader.fieldnames != expected_columns:
            raise AuditCreationError(
                f"Internal mapping columns are {reader.fieldnames!r}; "
                f"expected {expected_columns!r}."
            )
    if len(rows) != expected_rows:
        raise AuditCreationError(
            f"Internal mapping has {len(rows)} rows; expected {expected_rows}."
        )


def normalize_paths(series: pd.Series) -> pd.Series:
    """Normalize processed paths for duplicate detection across path styles."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace("\\", "/", regex=False)
        .str.casefold()
    )


def validate_sample(
    selected: pd.DataFrame,
    manifests: pd.DataFrame,
    reviewer_root: Path,
    staged_mapping_path: Path,
) -> list[str]:
    """Validate counts, subject spread, copies, reviewer files, and mapping."""
    failures: list[str] = []
    manifests = unique_manifest_images(manifests)
    if len(selected) != 2 * SAMPLE_PER_CLASS:
        failures.append(f"Selected {len(selected)} rows; expected 200.")

    state_counts = selected["eye_state"].value_counts().to_dict()
    for state in EXPECTED_STATES:
        actual = int(state_counts.get(state, 0))
        if actual != SAMPLE_PER_CLASS:
            failures.append(f"Selected {actual} {state} rows; expected 100.")

    ids = selected["audit_id"].astype(str)
    if ids.nunique() != len(selected):
        failures.append("Anonymous audit IDs are not unique.")
    source_paths = normalize_paths(selected["processed_path"])
    if source_paths.isna().any() or source_paths.duplicated().any():
        failures.append("Selected processed image paths are missing or duplicated.")

    selected_with_subject = selected.assign(
        _subject_key=selected["subject_id"].astype("string").str.strip().str.casefold()
    )
    selected_counts = selected_with_subject.groupby(["eye_state", "_subject_key"]).size()
    manifest_subjects = manifests.assign(
        _subject_key=manifests["subject_id"].astype("string").str.strip().str.casefold()
    )
    available_subject_counts = manifest_subjects.groupby("eye_state")["_subject_key"].nunique()
    represented_lines: list[str] = []

    for state in EXPECTED_STATES:
        class_selected = selected.loc[selected["eye_state"].eq(state)]
        represented = int(class_selected["subject_id"].nunique())
        available_subject_count = int(available_subject_counts.get(state, 0))
        maximum_represented = min(available_subject_count, SAMPLE_PER_CLASS)
        if represented != maximum_represented:
            failures.append(
                f"{state} sample represents {represented} subjects; "
                f"maximum possible is {maximum_represented}."
            )

        class_candidates = manifest_subjects.loc[
            manifest_subjects["eye_state"].eq(state)
        ]
        capacities = class_candidates.groupby("_subject_key").size()
        if state in selected_counts.index.get_level_values(0):
            state_counts_by_subject = selected_counts.loc[state]
        else:
            state_counts_by_subject = pd.Series(dtype="int64")
        for subject, count in state_counts_by_subject.items():
            capacity = int(capacities.get(subject, 0))
            if int(count) > capacity:
                failures.append(
                    f"{state} sample selects too many images for subject {subject}."
                )
            if int(count) < capacity:
                for other_subject, other_count in state_counts_by_subject.items():
                    if int(other_count) > int(count) + 1:
                        failures.append(
                            f"{state} subject distribution is not round-robin balanced: "
                            f"{other_subject}={int(other_count)}, "
                            f"{subject}={int(count)} despite remaining eligible images."
                        )
                        break
        represented_lines.append(f"{state} subjects represented: {represented}")

    with (reviewer_root / "audit_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as input_file:
        audit_rows = list(csv.DictReader(input_file))
    try:
        validate_reviewer_materials(reviewer_root, audit_rows, selected)
    except AuditCreationError as error:
        failures.append(str(error))
    image_paths = [
        reviewer_root / "images" / row["image_filename"] for row in audit_rows
    ]
    if len(image_paths) != 200:
        failures.append(f"Audit manifest has {len(image_paths)} images; expected 200.")
    missing = [path for path in image_paths if not path.is_file()]
    if missing:
        failures.append(f"Copied images missing from audit directory: {len(missing)}.")
    undecodable: list[str] = []
    for path in image_paths:
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                image.load()
        except Exception as error:
            undecodable.append(f"{path.name} ({type(error).__name__}: {error})")
    if undecodable:
        failures.append("Copied images failed decode: " + ", ".join(undecodable[:10]))

    expected_names = {
        f"{audit_id}{Path(filename).suffix}"
        for audit_id, filename in zip(
            selected["audit_id"].astype(str),
            [row["image_filename"] for row in audit_rows],
        )
    }
    image_entries = list((reviewer_root / "images").iterdir())
    actual_names = {path.name for path in image_entries if path.is_file()}
    if any(not path.is_file() for path in image_entries):
        failures.append("Image folder contains an unexpected nested directory.")
    if actual_names != expected_names:
        failures.append("Image filenames do not exactly match anonymous audit IDs.")

    if (reviewer_root / "internal_mapping.csv").exists():
        failures.append("An internal mapping file exists inside the reviewer folder.")
    expected_reviewer_items = {
        "images",
        "audit_manifest.csv",
        "reviewer_1.csv",
        "reviewer_2.csv",
        "reviewer_instructions.txt",
    }
    if {path.name for path in reviewer_root.iterdir()} != expected_reviewer_items:
        failures.append("Reviewer folder contains unexpected files or directories.")

    try:
        validate_mapping(staged_mapping_path)
    except AuditCreationError as error:
        failures.append(str(error))

    if failures:
        raise AuditCreationError("Audit validation failed:\n- " + "\n- ".join(failures))
    return [
        "Selected images: 200",
        f"Original open labels selected: {int(state_counts.get('open', 0))}",
        f"Original closed labels selected: {int(state_counts.get('closed', 0))}",
        f"Unique anonymous IDs: {ids.nunique()}",
        f"Unique selected processed paths: {source_paths.nunique()}",
        f"Copied images present and decodable: {len(image_paths)}",
        "Reviewer CSV headers and blank response fields: valid",
        "Reviewer folder contains no internal mapping or unexpected files",
        "Internal mapping columns and row count: valid",
        *represented_lines,
    ]


def ensure_directory(path: Path, created_directories: list[Path]) -> None:
    """Create a directory and record only directories created by this run."""
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    if current.exists() and not current.is_dir():
        raise AuditCreationError(f"Expected a directory but found another file: {current}")
    for directory in reversed(missing):
        try:
            directory.mkdir()
            created_directories.append(directory)
        except FileExistsError:
            if not directory.is_dir():
                raise AuditCreationError(
                    f"Cannot create directory because a file exists: {directory}"
                )


def remove_created_directories(created_directories: list[Path]) -> None:
    """Remove only tracked directories, and only when they are empty."""
    for directory in reversed(created_directories):
        try:
            directory.rmdir()
        except OSError:
            # A directory that now contains user data is deliberately retained.
            pass


def main() -> None:
    """Create and validate the audit without touching the source dataset."""
    if AUDIT_ROOT.exists():
        raise AuditCreationError(
            f"Refusing to overwrite existing audit directory: {AUDIT_ROOT}"
        )
    if INTERNAL_MAPPING_PATH.exists():
        raise AuditCreationError(
            "Refusing to overwrite existing internal mapping file: "
            f"{INTERNAL_MAPPING_PATH}"
        )

    manifests = read_manifests()
    selected = choose_sample(manifests)
    created_directories: list[Path] = []
    staging_root: Path | None = None
    mapping_published = False
    audit_published = False
    staged_mapping_identity: tuple[int, int] | None = None
    staged_audit_identity: tuple[int, int] | None = None
    try:
        ensure_directory(AUDIT_ROOT.parent, created_directories)
        staging_root = Path(
            tempfile.mkdtemp(
                prefix=".mrl_eye_blind_staging_",
                dir=AUDIT_ROOT.parent,
            )
        )
        staged_reviewer_root = staging_root / "reviewer_materials"
        staged_mapping_path = staging_root / "mrl_eye_internal_mapping.csv"
        staged_reviewer_root.mkdir()
        build_audit(selected, staged_reviewer_root, staged_mapping_path)
        validation_lines = validate_sample(
            selected,
            manifests,
            staged_reviewer_root,
            staged_mapping_path,
        )

        # The internal directory is created only after the staged outputs pass
        # validation. Both targets are checked again immediately before publish.
        ensure_directory(INTERNAL_MAPPING_PATH.parent, created_directories)
        if AUDIT_ROOT.exists():
            raise AuditCreationError(
                f"Audit directory appeared during creation; refusing to overwrite: {AUDIT_ROOT}"
            )
        if INTERNAL_MAPPING_PATH.exists():
            raise AuditCreationError(
                "Internal mapping appeared during creation; refusing to overwrite: "
                f"{INTERNAL_MAPPING_PATH}"
            )

        # A hard link publishes the already-written mapping atomically and
        # fails if the destination exists; staging and destination share a volume.
        mapping_stat = staged_mapping_path.stat()
        staged_mapping_identity = (mapping_stat.st_dev, mapping_stat.st_ino)
        os.link(staged_mapping_path, INTERNAL_MAPPING_PATH)
        mapping_published = True
        audit_stat = staged_reviewer_root.stat()
        staged_audit_identity = (audit_stat.st_dev, audit_stat.st_ino)
        os.rename(staged_reviewer_root, AUDIT_ROOT)
        audit_published = True

        # Validate the actual published locations before committing success.
        validation_lines = validate_sample(
            selected,
            manifests,
            AUDIT_ROOT,
            INTERNAL_MAPPING_PATH,
        )
        shutil.rmtree(staging_root)
        staging_root = None
        print("MRL blind audit created successfully.")
        print(f"Audit directory: {AUDIT_ROOT}")
        print("Validation:")
        for line in validation_lines:
            print(f"  PASS: {line}")
        print(f"Internal mapping: {INTERNAL_MAPPING_PATH}")
    except Exception:
        # Roll back only destinations this run successfully published.
        if audit_published and AUDIT_ROOT.exists() and staged_audit_identity is not None:
            published_stat = AUDIT_ROOT.stat()
            if (published_stat.st_dev, published_stat.st_ino) == staged_audit_identity:
                shutil.rmtree(AUDIT_ROOT)
        if mapping_published and INTERNAL_MAPPING_PATH.exists() and staged_mapping_identity is not None:
            try:
                is_our_mapping = os.path.samefile(
                    INTERNAL_MAPPING_PATH,
                    staging_root / "mrl_eye_internal_mapping.csv",
                ) if staging_root is not None and (staging_root / "mrl_eye_internal_mapping.csv").exists() else False
            except OSError:
                is_our_mapping = False
            if is_our_mapping:
                INTERNAL_MAPPING_PATH.unlink()
        if staging_root is not None and staging_root.exists():
            shutil.rmtree(staging_root)
        remove_created_directories(created_directories)
        raise


if __name__ == "__main__":
    try:
        main()
    except (AuditCreationError, OSError, ValueError, pd.errors.ParserError) as error:
        print(f"MRL blind audit creation failed: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
