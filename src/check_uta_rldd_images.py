#!/usr/bin/env python3
"""Check whether supported images in the UTA-RLDD ZIP can be fully decoded."""

from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from PIL import Image


PROJECT_ROOT = Path(
    r"C:\Users\rishabh\OneDrive\Documents\Driver_Drowsiness_Project"
)
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "uta-rldd" / "archive (1).zip"
REPORT_PATH = PROJECT_ROOT / "reports" / "uta_rldd_readability_report.txt"

EXPECTED_SPLITS = {"train", "val", "test"}
EXPECTED_CLASSES = {"active", "fatigue"}


def main() -> int:
    # Check the exact requested ZIP path before doing anything else.
    if not ZIP_PATH.is_file():
        print(f"ERROR: Dataset ZIP does not exist: {ZIP_PATH}")
        return 1

    if REPORT_PATH.exists():
        print(f"ERROR: Report already exists; refusing to overwrite: {REPORT_PATH}")
        return 1

    supported_extensions = {
        extension.lower()
        for extension in Image.registered_extensions()
    }

    total_readable = 0
    total_unreadable = 0
    malformed_paths = []
    unreadable_images = []
    counts = defaultdict(lambda: {"readable": 0, "unreadable": 0})

    try:
        with ZipFile(ZIP_PATH, "r") as archive:
            image_entries = [
                entry
                for entry in archive.infolist()
                if not entry.is_dir()
                and PurePosixPath(entry.filename).suffix.lower()
                in supported_extensions
            ]

            if not image_entries:
                print(
                    "ERROR: The ZIP archive contains zero supported image files; "
                    "no report was created."
                )
                return 1

            for entry in image_entries:
                archive_path = entry.filename
                path_parts = PurePosixPath(archive_path).parts
                if (
                    len(path_parts) == 3
                    and path_parts[0] in EXPECTED_SPLITS
                    and path_parts[1] in EXPECTED_CLASSES
                ):
                    split, class_name = path_parts[0], path_parts[1]
                    group = (split, class_name)
                else:
                    malformed_paths.append(archive_path)
                    group = ("other", "other")

                try:
                    # Open directly from the ZIP and fully decode this one image.
                    with archive.open(entry, "r") as image_file:
                        with Image.open(image_file) as image:
                            image.load()

                    total_readable += 1
                    counts[group]["readable"] += 1
                except Exception as exc:
                    total_unreadable += 1
                    counts[group]["unreadable"] += 1
                    unreadable_images.append(
                        (archive_path, f"{type(exc).__name__}: {exc}")
                    )

    except BadZipFile as exc:
        print(f"ERROR: Could not read ZIP archive: {exc}")
        return 1

    report_lines = [
        "UTA-RLDD Image Readability Report",
        f"Dataset ZIP: {ZIP_PATH}",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        f"Total readable images: {total_readable}",
        f"Total unreadable images: {total_unreadable}",
        f"Total supported image files checked: {total_readable + total_unreadable}",
        "",
        "Results by split and class:",
    ]

    for split in ("train", "val", "test"):
        for class_name in ("active", "fatigue"):
            result = counts[(split, class_name)]
            report_lines.append(
                f"  {split}/{class_name}: "
                f"{result['readable']} readable, "
                f"{result['unreadable']} unreadable"
            )

    other = counts[("other", "other")]
    report_lines.extend(
        [
            f"  other/other (malformed paths): "
            f"{other['readable']} readable, {other['unreadable']} unreadable",
            "",
            f"Image paths not matching split/class/filename structure: "
            f"{len(malformed_paths)}",
        ]
    )

    if malformed_paths:
        report_lines.extend(f"  {path}" for path in malformed_paths)

    report_lines.extend(
        [
            "",
            f"Unreadable images: {len(unreadable_images)}",
        ]
    )
    if unreadable_images:
        for archive_path, error_message in unreadable_images:
            report_lines.append(f"  {archive_path}")
            report_lines.append(f"    Error: {error_message}")

    # Exclusive creation also protects against a report appearing after the
    # initial existence check.
    try:
        with REPORT_PATH.open("x", encoding="utf-8", newline="\n") as report:
            report.write("\n".join(report_lines) + "\n")
    except FileExistsError:
        print(
            f"ERROR: Report appeared during processing; refusing to overwrite: "
            f"{REPORT_PATH}"
        )
        return 1

    print(f"Readability check complete. Report saved to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
