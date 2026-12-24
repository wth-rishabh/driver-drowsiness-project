"""Create a concise exploratory overview from the MRL Eye manifests.

Run from any working directory with:
    python src/eda_mrl_overview.py

This script reads manifests only. It does not inspect or modify image files.
Requires pandas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "processed" / "mrl_eye"
MANIFEST_PATHS = {
    "train": DATASET_ROOT / "manifests" / "train.csv",
    "val": DATASET_ROOT / "manifests" / "val.csv",
    "test": DATASET_ROOT / "manifests" / "test.csv",
}
REPORT_PATH = PROJECT_ROOT / "reports" / "eda" / "mrl_overview.txt"
EXPECTED_COLUMNS = [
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
SPLITS = ("train", "val", "test")
EYE_STATES = ("open", "closed")


def load_manifests() -> dict[str, pd.DataFrame]:
    """Load all split CSVs and reject missing files or unexpected columns."""
    frames: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    for split, manifest_path in MANIFEST_PATHS.items():
        if not manifest_path.is_file():
            errors.append(f"Missing manifest: {manifest_path}")
            continue
        try:
            frame = pd.read_csv(manifest_path)
        except (
            OSError,
            UnicodeDecodeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as error:
            errors.append(f"Could not read {manifest_path}: {type(error).__name__}: {error}")
            continue

        actual_columns = list(frame.columns)
        missing_columns = [column for column in EXPECTED_COLUMNS if column not in actual_columns]
        unexpected_columns = [column for column in actual_columns if column not in EXPECTED_COLUMNS]
        if missing_columns or unexpected_columns or actual_columns != EXPECTED_COLUMNS:
            errors.append(
                f"Unexpected columns in {manifest_path.name}: "
                f"missing={missing_columns}, unexpected={unexpected_columns}, "
                f"order_matches={actual_columns == EXPECTED_COLUMNS}"
            )
            continue

        eye_states = frame["eye_state"].astype("string").str.strip().str.casefold()
        missing_eye_states = int(eye_states.isna().sum())
        blank_eye_states = int(eye_states.eq("").sum())
        unexpected_eye_states = sorted(
            set(eye_states.dropna().unique()) - set(EYE_STATES) - {""}
        )
        if missing_eye_states or blank_eye_states or unexpected_eye_states:
            errors.append(
                f"Unexpected eye_state values in {manifest_path.name}: "
                f"values={unexpected_eye_states}, missing={missing_eye_states}, "
                f"blank={blank_eye_states}"
            )

        split_values = frame["split"].astype("string").str.strip().str.casefold()
        split_mismatches = split_values.ne(split).fillna(True)
        if split_mismatches.any():
            mismatch_values = sorted(
                str(value) for value in split_values[split_mismatches].dropna().unique()
            )
            mismatch_rows = [int(index) + 2 for index in frame.index[split_mismatches][:5]]
            errors.append(
                f"Split values in {manifest_path.name} do not match manifest split {split!r}: "
                f"values={mismatch_values}, affected_rows={int(split_mismatches.sum())}, "
                f"example_csv_rows={mismatch_rows}"
            )

        frames[split] = frame

    if errors:
        raise ValueError("\n".join(errors))
    return frames


def normalized_path_series(series: pd.Series) -> pd.Series:
    """Normalize path strings for cross-manifest duplicate checks."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace("\\", "/", regex=False)
        .str.casefold()
    )


def duplicate_summary(combined: pd.DataFrame, column: str) -> tuple[int, int]:
    """Return duplicate path group count and extra copies beyond each first row."""
    paths = normalized_path_series(combined[column]).dropna()
    paths = paths[paths.ne("")]
    counts = paths.value_counts()
    repeated = counts[counts > 1]
    return int(len(repeated)), int((repeated - 1).sum())


def build_report(frames: dict[str, pd.DataFrame]) -> str:
    """Calculate dataset, class, subject, missing-value, and duplicate summaries."""
    combined = pd.concat([frames[split] for split in SPLITS], ignore_index=True)
    total_images = len(combined)
    unique_subjects = int(combined["subject_id"].dropna().nunique())

    lines = [
        "MRL EYE DATASET — EXPLORATORY OVERVIEW",
        "=" * 48,
        "",
        f"Total image records: {total_images:,}",
        f"Unique subjects: {unique_subjects:,}",
        "",
        "SPLIT SUMMARY",
        "-" * 48,
        f"{'Split':<14}{'Images':>12}{'Open':>12}{'Closed':>12}{'Subjects':>12}",
    ]

    total_open = 0
    total_closed = 0
    for split in SPLITS:
        frame = frames[split]
        state_counts = frame["eye_state"].astype("string").str.strip().str.casefold().value_counts()
        open_count = int(state_counts.get("open", 0))
        closed_count = int(state_counts.get("closed", 0))
        total_open += open_count
        total_closed += closed_count
        subjects = int(frame["subject_id"].dropna().nunique())
        lines.append(
            f"{split:<14}{len(frame):>12,}{open_count:>12,}{closed_count:>12,}{subjects:>12,}"
        )

    lines.extend([
        f"{'TOTAL':<14}{total_images:>12,}{total_open:>12,}{total_closed:>12,}{unique_subjects:>12,}",
        "",
        "CLASS PERCENTAGES WITHIN EACH SPLIT",
        "-" * 48,
        f"{'Split':<14}{'Open':>20}{'Closed':>20}",
    ])
    for split in SPLITS:
        frame = frames[split]
        split_total = len(frame)
        state_counts = frame["eye_state"].astype("string").str.strip().str.casefold().value_counts()
        for state in EYE_STATES:
            count = int(state_counts.get(state, 0))
            percentage = 100 * count / split_total if split_total else 0.0
            if state == "open":
                open_text = f"{count:,} ({percentage:.2f}%)"
            else:
                closed_text = f"{count:,} ({percentage:.2f}%)"
        lines.append(f"{split:<14}{open_text:>20}{closed_text:>20}")

    lines.extend([
        "",
        "MISSING VALUES BY MANIFEST COLUMN",
        "-" * 48,
        f"{'Column':<24}{'Missing':>12}",
    ])
    missing_checked = combined.replace(r"^\s*$", pd.NA, regex=True)
    for column in EXPECTED_COLUMNS:
        lines.append(f"{column:<24}{int(missing_checked[column].isna().sum()):>12,}")
    total_missing = int(missing_checked[EXPECTED_COLUMNS].isna().sum().sum())
    lines.append(f"{'TOTAL MISSING CELLS':<24}{total_missing:>12,}")

    source_groups, source_extras = duplicate_summary(combined, "source_path")
    processed_groups, processed_extras = duplicate_summary(combined, "processed_path")
    lines.extend([
        "",
        "DUPLICATE PATH CHECKS (across all manifests)",
        "-" * 48,
        f"Source paths: {source_groups:,} repeated groups; {source_extras:,} extra rows",
        f"Processed paths: {processed_groups:,} repeated groups; {processed_extras:,} extra rows",
        "",
        "CONCISE DATASET SUMMARY",
        "-" * 48,
        f"The manifests contain {total_images:,} image records across {len(SPLITS)} splits and "
        f"{unique_subjects:,} unique subjects.",
        f"Open-eye records: {total_open:,}; closed-eye records: {total_closed:,}.",
        f"Duplicate path groups found — source: {source_groups:,}; processed: {processed_groups:,}.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    """Load the manifests, print the overview, and save its text report."""
    try:
        frames = load_manifests()
        report_text = build_report(frames)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        error_text = f"MRL EYE EDA FAILED\n{type(error).__name__}: {error}\n"
        print(error_text, file=sys.stderr, end="")
        try:
            REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            REPORT_PATH.write_text(error_text, encoding="utf-8")
            print(f"Failure report saved to: {REPORT_PATH}", file=sys.stderr)
        except OSError as write_error:
            print(f"Could not save failure report: {write_error}", file=sys.stderr)
        sys.exit(1)

    print(report_text, end="")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
