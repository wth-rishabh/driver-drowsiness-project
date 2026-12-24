"""Analyze original MRL Eye image dimensions and subject class composition.

Run from any working directory with::

    python src/eda_mrl_image_analysis.py

Inputs are read only. Outputs are written under reports/eda/. Requires pandas,
NumPy, and matplotlib. The script does not open or change dataset images.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "processed" / "mrl_eye"
MANIFEST_PATHS = {
    split: DATASET_ROOT / "manifests" / f"{split}.csv"
    for split in ("train", "val", "test")
}
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "mrl_metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"
REPORT_PATH = OUTPUT_DIR / "mrl_image_analysis.txt"
DIMENSION_PLOT_PATH = OUTPUT_DIR / "mrl_dimension_distributions.png"
SUBJECT_PLOT_PATH = OUTPUT_DIR / "mrl_subject_class_counts.png"
SPLIT_SUBJECT_PLOT_PATH = OUTPUT_DIR / "mrl_subject_class_counts_by_split.png"
STATES = ("open", "closed")
SPLITS = ("train", "val", "test")
MISSING_STATE = "<missing eye_state>"


def normalize_text(series: pd.Series) -> pd.Series:
    """Trim string values while retaining missing values as pandas NA."""
    return series.astype("string").str.strip().replace("", pd.NA)


def read_csv(path: Path, issues: list[str]) -> pd.DataFrame:
    """Read one CSV, returning an empty frame and recording problems gracefully."""
    if not path.is_file():
        issues.append(f"Missing input: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        issues.append(f"Could not read {path}: {type(error).__name__}: {error}")
        return pd.DataFrame()


def load_data(issues: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load split manifests and metadata; add manifest split labels explicitly."""
    pieces: list[pd.DataFrame] = []
    required = {"subject_id", "eye_state", "original_width", "original_height"}
    for split, path in MANIFEST_PATHS.items():
        frame = read_csv(path, issues)
        if frame.empty and not len(frame.columns):
            continue
        missing = sorted(required - set(frame.columns))
        if missing:
            issues.append(f"{path.name} lacks required columns {missing}; skipped this manifest.")
            continue
        frame = frame.copy()
        frame["analysis_split"] = split
        pieces.append(frame)
    manifest = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    metadata = read_csv(METADATA_PATH, issues)
    return manifest, metadata


def prepare_manifest(frame: pd.DataFrame, issues: list[str]) -> pd.DataFrame:
    """Normalize fields and identify invalid dimensions, labels, and subjects."""
    if frame.empty:
        return frame.copy()
    data = frame.copy()
    for col in ("subject_id", "eye_state", "analysis_split"):
        data[col] = normalize_text(data[col])
    data["eye_state"] = data["eye_state"].str.casefold()
    data["width"] = pd.to_numeric(data["original_width"], errors="coerce")
    data["height"] = pd.to_numeric(data["original_height"], errors="coerce")
    invalid_dimensions = data["width"].isna() | data["height"].isna() | data["width"].le(0) | data["height"].le(0)
    if invalid_dimensions.any():
        issues.append(f"Manifest rows with missing, nonnumeric, or nonpositive dimensions: {int(invalid_dimensions.sum())}.")
    data["aspect_ratio"] = data["width"] / data["height"].where(data["height"].gt(0))
    unknown_states = sorted(str(v) for v in data["eye_state"].dropna().unique() if v not in STATES)
    if unknown_states:
        issues.append(f"Unexpected eye_state values retained in data but excluded from class summaries: {unknown_states}.")
    missing_subjects = int(data["subject_id"].isna().sum())
    if missing_subjects:
        issues.append(f"Rows with missing subject_id (excluded from subject analysis): {missing_subjects}.")
    return data


def summarize_numeric(series: pd.Series) -> str:
    """Return readable descriptive statistics for a numeric series."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return "No valid values."
    q = values.quantile([0.25, 0.5, 0.75])
    return (f"n={len(values):,}; mean={values.mean():.4f}; std={values.std():.4f}; "
            f"min={values.min():.4f}; Q1={q.loc[0.25]:.4f}; median={q.loc[0.5]:.4f}; "
            f"Q3={q.loc[0.75]:.4f}; max={values.max():.4f}")


def subject_table(data: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """Build one row per subject with open, closed, and other-state counts."""
    subset = data if split is None else data.loc[data["analysis_split"].eq(split)]
    subset = subset.loc[subset["subject_id"].notna()]
    if subset.empty:
        return pd.DataFrame(columns=["open", "closed", "other", "composition"])
    # Give missing labels an explicit category so crosstab does not drop those rows.
    labels = subset["eye_state"].fillna(MISSING_STATE)
    counts = pd.crosstab(subset["subject_id"], labels)
    for state in STATES:
        if state not in counts:
            counts[state] = 0
    other_cols = [column for column in counts.columns if column not in STATES]
    counts["other"] = counts[other_cols].sum(axis=1) if other_cols else 0
    counts = counts[["open", "closed", "other"]].astype(int)
    counts["composition"] = np.select(
        [counts["open"].gt(0) & counts["closed"].gt(0), counts["open"].gt(0) & counts["closed"].eq(0), counts["closed"].gt(0) & counts["open"].eq(0)],
        ["Both classes", "Open only", "Closed only"], default="Neither known class")
    return counts.sort_index(key=lambda idx: idx.astype(str))


def dimension_summaries(data: pd.DataFrame) -> list[str]:
    lines = ["ORIGINAL IMAGE DIMENSIONS AND ASPECT RATIO", "-" * 76]
    for field, label in (("width", "Width (pixels)"), ("height", "Height (pixels)"), ("aspect_ratio", "Aspect ratio (width / height)")):
        lines.append(f"{label}: {summarize_numeric(data[field])}")
    valid = data.dropna(subset=["width", "height"])
    pairs = valid.groupby(["width", "height"], dropna=True).size().sort_values(ascending=False)
    lines.append(f"Distinct original dimension pairs: {len(pairs):,}.")
    lines.append("Most common width x height pairs (count):")
    lines.extend([f"  {int(w)} x {int(h)}: {int(n):,}" for (w, h), n in pairs.head(15).items()] or ["  None."])
    lines.extend(["", "DIMENSIONS BY SPLIT AND EYE STATE", "-" * 76])
    lines.append("split | eye_state | rows | valid dimensions | width mean/median | height mean/median | aspect mean/median")
    for split in SPLITS:
        for state in (*STATES, "(other/missing)"):
            selection = data["eye_state"].eq(state) if state in STATES else ~data["eye_state"].isin(STATES)
            group = data.loc[data["analysis_split"].eq(split) & selection]
            valid_group = group.dropna(subset=["width", "height"])
            def pair(field: str) -> str:
                values = valid_group[field]
                return f"{values.mean():.2f}/{values.median():.2f}" if len(values) else "n/a"
            lines.append(f"{split} | {state} | {len(group):,} | {len(valid_group):,} | {pair('width')} | {pair('height')} | {pair('aspect_ratio')}")
    lines.extend(["", "IMAGE RESOLUTION AND CLASS DIFFERENCES", "-" * 76,
                  "Pixel area is width x height; summaries use valid positive dimensions."])
    valid = data.dropna(subset=["width", "height"]).copy()
    valid["pixel_area"] = valid["width"] * valid["height"]
    for state in (*STATES, "(other/missing)"):
        group = valid.loc[valid["eye_state"].eq(state)] if state in STATES else valid.loc[~valid["eye_state"].isin(STATES)]
        lines.append(f"{state}: width: {summarize_numeric(group['width'])}")
        lines.append(f"  height: {summarize_numeric(group['height'])}")
        lines.append(f"  pixel area: {summarize_numeric(group['pixel_area'])}")
    if all((valid["eye_state"] == state).any() for state in STATES):
        lines.append("Descriptive class comparison (open minus closed; no causal inference):")
        for field in ("width", "height", "aspect_ratio", "pixel_area"):
            open_values = valid.loc[valid.eye_state.eq("open"), field].dropna()
            closed_values = valid.loc[valid.eye_state.eq("closed"), field].dropna()
            if len(open_values) and len(closed_values):
                lines.append(f"  {field}: mean difference={open_values.mean()-closed_values.mean():.4f}; "
                             f"median difference={open_values.median()-closed_values.median():.4f}; "
                             f"open n={len(open_values):,}, closed n={len(closed_values):,}.")
    return lines


def subject_summaries(data: pd.DataFrame) -> list[str]:
    lines = ["SUBJECT-WISE CLASS ANALYSIS", "-" * 76]
    full = subject_table(data)
    lines.append(f"Subjects with both classes: {int(full.composition.eq('Both classes').sum()):,}")
    lines.append(f"Subjects with only open-eye images: {int(full.composition.eq('Open only').sum()):,}")
    lines.append(f"Subjects with only closed-eye images: {int(full.composition.eq('Closed only').sum()):,}")
    lines.append(f"Subjects with neither recognized class: {int(full.composition.eq('Neither known class').sum()):,}")
    lines.append("")
    lines.append("All subjects: subject_id | open | closed | other | composition")
    lines.extend([f"  {subject} | {int(row.open)} | {int(row.closed)} | {int(row.other)} | {row.composition}" for subject, row in full.iterrows()] or ["  No subject records."])
    lines.extend(["", "SUBJECT CLASS COMPOSITION BY SPLIT", "-" * 76])
    for split in SPLITS:
        table = subject_table(data, split)
        lines.append(f"{split}: subjects={len(table):,}; both={int(table.composition.eq('Both classes').sum()):,}; "
                     f"open only={int(table.composition.eq('Open only').sum()):,}; "
                     f"closed only={int(table.composition.eq('Closed only').sum()):,}; "
                     f"neither={int(table.composition.eq('Neither known class').sum()):,}")
        lines.append(f"  subject_id | open | closed | other | composition")
        lines.extend([f"  {subject} | {int(row.open)} | {int(row.closed)} | {int(row.other)} | {row.composition}" for subject, row in table.iterrows()] or ["  No subject records."])
    return lines


def metadata_comparison(manifest: pd.DataFrame, metadata: pd.DataFrame) -> list[str]:
    lines = ["METADATA CROSS-CHECK", "-" * 76]
    if manifest.empty or metadata.empty:
        lines.append("Cross-check unavailable because manifest or metadata data could not be loaded.")
        return lines
    if "source_path" not in manifest or "image_path" not in metadata:
        lines.append("Cross-check requires manifest source_path and metadata image_path; one or both columns are missing.")
        lines.append(f"Manifest columns: {list(manifest.columns)}")
        lines.append(f"Metadata columns: {list(metadata.columns)}")
        return lines
    lines.append("Join key: normalized manifest source_path to metadata image_path.")
    left = manifest[["source_path", *[c for c in ("subject_id", "eye_state") if c in manifest]]].copy()
    right = metadata[["image_path", *[c for c in ("subject_id", "eye_state") if c in metadata]]].copy()
    left["_key"] = normalize_text(left["source_path"]).str.replace("\\", "/", regex=False).str.casefold()
    right["_key"] = normalize_text(right["image_path"]).str.replace("\\", "/", regex=False).str.casefold()
    left_missing = int(left["_key"].isna().sum())
    right_missing = int(right["_key"].isna().sum())
    left = left.loc[left["_key"].notna()].copy()
    right = right.loc[right["_key"].notna()].copy()
    left_dupes = left.loc[left["_key"].duplicated(keep=False)]
    right_dupes = right.loc[right["_key"].duplicated(keep=False)]
    left_duplicate_keys = sorted(left_dupes["_key"].unique())
    right_duplicate_keys = sorted(right_dupes["_key"].unique())
    lines.append(f"Manifest duplicate join keys: {len(left_duplicate_keys):,} keys across {len(left_dupes):,} records.")
    if left_duplicate_keys:
        lines.extend(f"  Manifest duplicate: {key}" for key in left_duplicate_keys[:20])
    lines.append(f"Metadata duplicate join keys: {len(right_duplicate_keys):,} keys across {len(right_dupes):,} records.")
    if right_duplicate_keys:
        lines.extend(f"  Metadata duplicate: {key}" for key in right_duplicate_keys[:20])
    # Exclude every occurrence of a duplicate key from matching. This preserves a
    # one-to-one join and makes ambiguous records visible as unmatched below.
    left_unique = left.loc[~left["_key"].isin(left_duplicate_keys)]
    right_unique = right.loc[~right["_key"].isin(right_duplicate_keys)]
    joined = left_unique.merge(right_unique, on="_key", how="outer", suffixes=("_manifest", "_metadata"), indicator=True, validate="one_to_one")
    matched = joined["_merge"].eq("both")
    only_left = joined["_merge"].eq("left_only")
    only_right = joined["_merge"].eq("right_only")
    lines.append(f"Matched records: {int(matched.sum()):,}.")
    lines.append(f"Unmatched manifest records: {int(only_left.sum()) + len(left_dupes) + left_missing:,} (including duplicate-key records={len(left_dupes):,}, missing-key records={left_missing:,}).")
    lines.append(f"Unmatched metadata records: {int(only_right.sum()) + len(right_dupes) + right_missing:,} (including duplicate-key records={len(right_dupes):,}, missing-key records={right_missing:,}).")
    for col in ("subject_id", "eye_state"):
        a, b = f"{col}_manifest", f"{col}_metadata"
        if a in joined and b in joined:
            comparable = matched & joined[a].notna() & joined[b].notna()
            mismatch = comparable & normalize_text(joined[a]).str.casefold().ne(normalize_text(joined[b]).str.casefold())
            lines.append(f"{col} disagreements among matched nonmissing values: {int(mismatch.sum()):,}.")
        else:
            lines.append(f"{col} disagreements: unavailable (column missing on one or both sides).")
    return lines


def create_plots(data: pd.DataFrame, issues: list[str]) -> None:
    """Save dimension distributions and full/by-split subject count charts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if data.empty or not {"width", "height", "subject_id", "eye_state", "analysis_split"}.issubset(data.columns):
        issues.extend([
            "Dimension distribution plot skipped: no usable manifest records with width and height.",
            "Overall subject count plot skipped: no usable manifest records with subject and eye-state fields.",
            "Subject counts by split plot skipped: no usable manifest records with split, subject, and eye-state fields.",
        ])
        return
    valid = data.dropna(subset=["width", "height"]).copy()
    if not valid.empty:
        valid["pixel_area"] = valid.width * valid.height
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fields = [("width", "Original width (pixels)"), ("height", "Original height (pixels)"),
                  ("aspect_ratio", "Original aspect ratio (width / height)"), ("pixel_area", "Original pixel area")]
        colors = {"open": "#3478bf", "closed": "#e07a36"}
        for ax, (field, label) in zip(axes.flat, fields):
            for state in STATES:
                values = valid.loc[valid.eye_state.eq(state), field].dropna()
                if len(values):
                    ax.hist(values, bins=35, alpha=0.55, label=f"{state.title()} (n={len(values):,})", color=colors[state])
            ax.set_title(label)
            ax.set_xlabel(label)
            ax.set_ylabel("Image count")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(title="Eye state")
        fig.suptitle("MRL Eye: Original Image Dimension Distributions", fontsize=15, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(DIMENSION_PLOT_PATH, dpi=160, bbox_inches="tight")
        plt.close(fig)
    else:
        issues.append("Dimension distribution plot not created: no rows have valid positive dimensions.")

    overall = subject_table(data)
    if not overall.empty:
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(overall))
        ax.bar(x, overall.open, label="Open-eye images", color="#3478bf")
        ax.bar(x, overall.closed, bottom=overall.open, label="Closed-eye images", color="#e07a36")
        ax.bar(x, overall.other, bottom=overall.open + overall.closed, label="Other/missing state", color="#999999")
        ax.set_xticks(x, [str(value) for value in overall.index], rotation=75, ha="right")
        ax.set_xlabel("Subject ID")
        ax.set_ylabel("Image count")
        ax.set_title("MRL Eye: Open and Closed Images per Subject")
        ax.legend(title="Class")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(SUBJECT_PLOT_PATH, dpi=160, bbox_inches="tight")
        plt.close(fig)
    else:
        issues.append("Overall subject count plot not created: no valid subject IDs.")

    fig, axes = plt.subplots(3, 1, figsize=(12, 14))
    for ax, split in zip(axes, SPLITS):
        table = subject_table(data, split)
        if table.empty:
            ax.text(0.5, 0.5, "No subject data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{split.title()} split")
            continue
        x = np.arange(len(table))
        ax.bar(x, table.open, label="Open-eye images", color="#3478bf")
        ax.bar(x, table.closed, bottom=table.open, label="Closed-eye images", color="#e07a36")
        ax.bar(x, table.other, bottom=table.open + table.closed, label="Other/missing state", color="#999999")
        ax.set_xticks(x, [str(value) for value in table.index], rotation=75, ha="right")
        ax.set_xlabel("Subject ID")
        ax.set_ylabel("Image count")
        ax.set_title(f"{split.title()} split")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(title="Class")
    fig.suptitle("MRL Eye: Subject Class Counts by Split", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(SPLIT_SUBJECT_PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    issues: list[str] = []
    manifests, metadata = load_data(issues)
    data = prepare_manifest(manifests, issues)
    lines = ["MRL EYE IMAGE ANALYSIS", "=" * 76, "", f"Manifest image records loaded: {len(data):,}",
             f"Unique subjects with IDs: {data.subject_id.nunique(dropna=True) if not data.empty else 0:,}",
             f"Records with unknown/missing eye_state: {int((~data.eye_state.isin(STATES)).sum()) if not data.empty else 0:,}", ""]
    if data.empty:
        lines.append("No usable manifest records were available for analysis.")
    else:
        lines.extend(dimension_summaries(data))
        lines.extend(["", *subject_summaries(data)])
    lines.extend(["", *metadata_comparison(manifests, metadata), "", "ISSUES AND DATA QUALITY NOTES", "-" * 76])
    lines.extend([f"- {issue}" for issue in issues] or ["No missing inputs or data-quality issues were detected."])
    lines.extend(["", "OUTPUT FILES", "-" * 76,
                  f"Report: {REPORT_PATH.relative_to(PROJECT_ROOT)}",
                  f"Dimension distributions: {DIMENSION_PLOT_PATH.relative_to(PROJECT_ROOT)}",
                  f"Subject counts: {SUBJECT_PLOT_PATH.relative_to(PROJECT_ROOT)}",
                  f"Subject counts by split: {SPLIT_SUBJECT_PLOT_PATH.relative_to(PROJECT_ROOT)}",
                  "Dataset inputs are read only; this script does not modify dataset files."])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    create_plots(data, issues)
    # Rebuild the ending so plot-generation issues are included in the saved report.
    if issues:
        start = lines.index("ISSUES AND DATA QUALITY NOTES")
        end = lines.index("OUTPUT FILES")
        lines[start + 2:end] = [f"- {issue}" for issue in issues] + [""]
    text = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        print(f"MRL image analysis could not write output: {type(error).__name__}: {error}", file=sys.stderr)
        raise
