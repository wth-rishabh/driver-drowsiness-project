"""Create a reproducible visual sample overview of the preprocessed MRL Eye data.

Run from any working directory with:
    python src/eda_mrl_visualization.py

Requires pandas, matplotlib, Pillow, and NumPy. Manifests and dataset images are
read only. The figure is saved to reports/eda/mrl_sample_visualization.png.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "processed" / "mrl_eye"
MANIFEST_PATHS = {
    "train": DATASET_ROOT / "manifests" / "train.csv",
    "val": DATASET_ROOT / "manifests" / "val.csv",
    "test": DATASET_ROOT / "manifests" / "test.csv",
}
FIGURE_PATH = PROJECT_ROOT / "reports" / "eda" / "mrl_sample_visualization.png"
EXPECTED_COLUMNS = {"processed_path", "subject_id", "eye_state"}
SPLIT_TITLES = {"train": "TRAIN", "val": "VALIDATION", "test": "TEST"}
EYE_STATES = ("open", "closed")
SAMPLES_PER_CLASS = 5
RANDOM_SEED = 42


def load_manifests(issues: list[str]) -> dict[str, pd.DataFrame]:
    """Read each split manifest and report missing, unreadable, or malformed CSVs."""
    frames: dict[str, pd.DataFrame] = {}
    for split, manifest_path in MANIFEST_PATHS.items():
        if not manifest_path.is_file():
            issues.append(f"Missing manifest for {split}: {manifest_path}")
            frames[split] = pd.DataFrame(columns=sorted(EXPECTED_COLUMNS))
            continue
        try:
            frame = pd.read_csv(manifest_path)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            issues.append(
                f"Could not read manifest for {split}: "
                f"{manifest_path} ({type(error).__name__}: {error})"
            )
            frames[split] = pd.DataFrame(columns=sorted(EXPECTED_COLUMNS))
            continue

        missing_columns = EXPECTED_COLUMNS - set(frame.columns)
        if missing_columns:
            issues.append(
                f"Manifest for {split} is missing required columns: {sorted(missing_columns)}"
            )
            frames[split] = pd.DataFrame(columns=sorted(EXPECTED_COLUMNS))
            continue
        frames[split] = frame
    return frames


def image_path_from_manifest(value: Any) -> Path | None:
    """Resolve a project-relative processed_path, rejecting paths outside the dataset."""
    if pd.isna(value) or not str(value).strip():
        return None
    candidate = Path(str(value).strip())
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(DATASET_ROOT.resolve())
    except ValueError:
        return None
    return resolved


def sample_readable_images(
    frames: dict[str, pd.DataFrame], issues: list[str]
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Select up to five readable images per split and eye state reproducibly."""
    rng = np.random.default_rng(RANDOM_SEED)
    samples: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for split, frame in frames.items():
        normalized_states = frame["eye_state"].astype("string").str.strip().str.casefold()
        for eye_state in EYE_STATES:
            key = (split, eye_state)
            candidates = frame.loc[normalized_states.eq(eye_state)].reset_index(drop=True)
            order = rng.permutation(len(candidates))
            chosen: list[dict[str, Any]] = []

            for index in order:
                row = candidates.iloc[int(index)]
                raw_path = row.get("processed_path")
                source_path = row.get("source_path", "")
                path = image_path_from_manifest(raw_path)
                subject_id = row.get("subject_id")
                subject_id = "unknown" if pd.isna(subject_id) else str(subject_id).strip()

                if path is None:
                    issues.append(
                        f"Invalid or missing processed_path in {split}/{eye_state}: "
                        f"source_path={source_path!r}, processed_path={raw_path!r}"
                    )
                    continue
                if not path.is_file():
                    issues.append(f"Missing image for {split}/{eye_state}: {path}")
                    continue

                try:
                    with Image.open(path) as source:
                        source.load()
                        image = source.convert("RGB")
                except Exception as error:
                    issues.append(
                        f"Unreadable image for {split}/{eye_state}: {path} "
                        f"({type(error).__name__}: {error})"
                    )
                    continue

                chosen.append({"image": image, "subject_id": subject_id, "path": path})
                if len(chosen) == SAMPLES_PER_CLASS:
                    break

            if len(chosen) < SAMPLES_PER_CLASS:
                issues.append(
                    f"Only {len(chosen)} readable {eye_state} images found for {split}; "
                    f"expected {SAMPLES_PER_CLASS}"
                )
            samples[key] = chosen
    return samples


def create_figure(
    samples: dict[tuple[str, str], list[dict[str, Any]]], issues: list[str]
) -> plt.Figure:
    """Render three split sections with open/closed rows and subject labels."""
    figure, axes = plt.subplots(
        9,
        SAMPLES_PER_CLASS,
        figsize=(17, 20),
        gridspec_kw={"height_ratios": [0.16, 1, 1, 0.16, 1, 1, 0.16, 1, 1]},
    )
    figure.suptitle(
        "MRL Eye Dataset — Reproducible Sample Visualization",
        fontsize=17,
        fontweight="bold",
        y=0.992,
    )

    header_rows = {"train": 0, "val": 3, "test": 6}
    image_rows = {
        "train": {"open": 1, "closed": 2},
        "val": {"open": 4, "closed": 5},
        "test": {"open": 7, "closed": 8},
    }

    for split in ("train", "val", "test"):
        header_row = header_rows[split]
        for axis in axes[header_row]:
            axis.axis("off")
        axes[header_row, 0].text(
            0.0,
            0.45,
            SPLIT_TITLES[split],
            transform=axes[header_row, 0].transAxes,
            fontsize=13,
            fontweight="bold",
            va="center",
        )

        for eye_state in EYE_STATES:
            row_index = image_rows[split][eye_state]
            chosen = samples.get((split, eye_state), [])
            for sample_index in range(SAMPLES_PER_CLASS):
                axis = axes[row_index, sample_index]
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_color("#c7c7c7")
                    spine.set_linewidth(0.6)

                if sample_index < len(chosen):
                    item = chosen[sample_index]
                    axis.imshow(item["image"])
                    axis.set_title(
                        f"{eye_state.title()} eye\nSubject: {item['subject_id']}",
                        fontsize=8,
                        pad=4,
                    )
                else:
                    axis.set_facecolor("#f1f1f1")
                    axis.text(
                        0.5,
                        0.5,
                        f"{eye_state.title()} eye\nNo readable sample",
                        transform=axis.transAxes,
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#555555",
                    )
                    axis.set_title("Unavailable", fontsize=8, pad=4)

    figure.subplots_adjust(left=0.06, right=0.99, top=0.97, bottom=0.035, hspace=0.42, wspace=0.08)
    if issues:
        figure.text(
            0.01,
            0.008,
            f"Image/manifest issues encountered: {len(issues)} (see console output)",
            fontsize=8,
            color="#8a2d2d",
        )
    return figure


def main() -> None:
    """Load manifests, sample images, save the figure, and report any issues."""
    issues: list[str] = []
    try:
        frames = load_manifests(issues)
        samples = sample_readable_images(frames, issues)
        figure = create_figure(samples, issues)
        FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(figure)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Could not create MRL sample visualization: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)

    print("MRL Eye sample visualization")
    for split in ("train", "val", "test"):
        for eye_state in EYE_STATES:
            count = len(samples.get((split, eye_state), []))
            print(f"{split}/{eye_state}: {count} of {SAMPLES_PER_CLASS} samples displayed")
    if issues:
        print(f"\nIssues encountered ({len(issues)}):")
        for issue in issues:
            print(f"- {issue}")
    else:
        print("\nNo missing or unreadable sampled images were encountered.")
    print(f"\nFigure saved to: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
