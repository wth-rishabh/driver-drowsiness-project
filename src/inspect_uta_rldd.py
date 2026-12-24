"""Inspect UTA-RLDD ZIP metadata and label lists without extracting files.

Run from any folder with: python src/inspect_uta_rldd.py
Only ZIP directory metadata and root-level label-list text files are read.
Image contents are not opened or decoded, and no files are extracted.
"""
from collections import Counter
from pathlib import Path, PurePosixPath
import re
import zipfile


# Resolve all paths relative to this script, not the shell's current folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "uta-rldd" / "archive (1).zip"
REPORT_PATH = PROJECT_ROOT / "reports" / "uta_rldd_inspection.txt"
LABEL_FILES = ("train.txt", "val.txt", "test.txt")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
SAMPLE_LINE_LIMIT = 5
EXPECTED_SPLITS = ("train", "val", "test")
EXPECTED_CLASSES = ("active", "fatigue")


def normalized_parts(name):
    """Split an archive path consistently, including ZIPs using backslashes."""
    return PurePosixPath(name.replace("\\", "/")).parts


def is_suspicious_path(name):
    """Return a reason if a ZIP member path is absolute or traverses upward."""
    normalized = name.replace("\\", "/")
    if normalized.startswith("/"):
        return "absolute path"
    if re.match(r"^[A-Za-z]:", normalized):
        return "drive-letter absolute path"
    if ".." in normalized_parts(normalized):
        return "parent-directory (..) path traversal"
    return None


def folder_paths(entries):
    """Collect folders implied by ZIP paths, including empty directory entries."""
    folders = set()
    for entry in entries:
        parts = normalized_parts(entry.filename)
        # A file's final path component is its filename, not a folder name.
        if not entry.is_dir() and parts:
            parts = parts[:-1]
        for depth in range(1, len(parts) + 1):
            folders.add("/".join(parts[:depth]))
    return folders


def label_file_details(archive, entry):
    """Read sample lines and count numeric final fields without extracting."""
    samples = []
    numeric_labels = Counter()
    with archive.open(entry, "r") as label_stream:
        for raw_line in label_stream:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.strip():
                continue
            if len(samples) < SAMPLE_LINE_LIMIT:
                samples.append(line)
            # Report observed numeric final fields without assigning meanings.
            final_field = line.split()[-1]
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", final_field):
                numeric_labels[final_field] += 1
    return samples, numeric_labels


def main():
    """Inspect the ZIP and save a report without replacing an existing one."""
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset ZIP was not found: {ZIP_PATH}")
    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT_PATH}. "
            "Move or rename it before running this script again."
        )

    archive_size = ZIP_PATH.stat().st_size
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        entries = archive.infolist()
        file_entries = [entry for entry in entries if not entry.is_dir()]
        extensions = Counter(
            PurePosixPath(entry.filename.replace("\\", "/")).suffix.lower()
            or "[no extension]"
            for entry in file_entries
        )
        images = [
            entry
            for entry in file_entries
            if PurePosixPath(entry.filename.replace("\\", "/")).suffix.lower()
            in IMAGE_EXTENSIONS
        ]

        # Count only paths exactly shaped as split/class/filename.
        image_counts = Counter()
        unexpected_image_paths = []
        for entry in images:
            parts = normalized_parts(entry.filename)
            if (
                len(parts) == 3
                and parts[0] in EXPECTED_SPLITS
                and parts[1] in EXPECTED_CLASSES
            ):
                image_counts[(parts[0], parts[1])] += 1
            else:
                unexpected_image_paths.append(entry.filename)

        folders = folder_paths(entries)
        top_level_folders = sorted(path for path in folders if "/" not in path)

        # Only an entry whose complete archive path is exactly label_name is
        # an expected label list. Similar names in subfolders are reported apart.
        expected_label_entries = {}
        similarly_named_label_entries = {}
        duplicate_root_label_entries = {}
        for label_name in LABEL_FILES:
            root_matches = [
                entry
                for entry in file_entries
                if normalized_parts(entry.filename) == (label_name,)
            ]
            if len(root_matches) > 1:
                duplicate_root_label_entries[label_name] = [
                    entry.filename for entry in root_matches
                ]
            expected_label_entries[label_name] = (
                root_matches[0] if len(root_matches) == 1 else None
            )
            similarly_named_label_entries[label_name] = sorted(
                (
                    entry.filename
                    for entry in file_entries
                    if PurePosixPath(entry.filename.replace("\\", "/")).name
                    == label_name
                    and normalized_parts(entry.filename) != (label_name,)
                )
            )

        if duplicate_root_label_entries:
            details = "\n".join(
                f"  {label_name}: " + ", ".join(paths)
                for label_name, paths in duplicate_root_label_entries.items()
            )
            raise ValueError(
                "Duplicate exact root-level label-list entries found; "
                "inspection stopped before writing the report:\n" + details
            )

        suspicious = [
            (entry.filename, is_suspicious_path(entry.filename))
            for entry in entries
            if is_suspicious_path(entry.filename)
        ]
        label_results = {}
        for label_name, entry in expected_label_entries.items():
            label_results[label_name] = (
                label_file_details(archive, entry) if entry is not None else None
            )

    matched_images = sum(image_counts.values())
    lines = [
        "UTA-RLDD ZIP Inspection Report",
        "",
        f"Archive: {ZIP_PATH.relative_to(PROJECT_ROOT)}",
        f"Archive size: {archive_size:,} bytes ({archive_size / 1_000_000_000:.3f} GB decimal)",
        f"Total archive entries (files and directory entries): {len(entries):,}",
        f"File entries: {len(file_entries):,}",
        f"Image files by recognized image extensions: {len(images):,}",
        "Method: ZIP listing and label-list streams only; no extraction or image decoding.",
        "",
        "File counts by extension:",
    ]
    lines.extend(
        f"  {extension}: {count:,}"
        for extension, count in sorted(extensions.items())
    )
    lines.extend(["", "Top-level folders:"])
    lines.extend(f"  {folder}/" for folder in top_level_folders)
    lines.extend(["", f"Nested folder paths ({len(folders):,} total):"])
    lines.extend(f"  {folder}/" for folder in sorted(folders))

    lines.extend(["", "Image counts for expected split/class paths:"])
    for split in EXPECTED_SPLITS:
        for class_name in EXPECTED_CLASSES:
            lines.append(
                f"  {split}/{class_name}: "
                f"{image_counts.get((split, class_name), 0):,}"
            )
    lines.append(f"  Images matching expected structure: {matched_images:,}")
    lines.append(
        f"  Images outside expected split/class structure: "
        f"{len(unexpected_image_paths):,}"
    )
    if unexpected_image_paths:
        lines.append("  Paths outside expected structure:")
        lines.extend(f"    {path}" for path in sorted(unexpected_image_paths))

    lines.extend(["", "Expected root-level label-list files:"])
    for label_name in LABEL_FILES:
        entry = expected_label_entries[label_name]
        lines.append(f"  {label_name}: {'yes' if entry is not None else 'no'}")
        result = label_results[label_name]
        if result is not None:
            samples, numeric_labels = result
            lines.append("    Sample lines:")
            if samples:
                lines.extend(f"      {sample}" for sample in samples)
            else:
                lines.append("      [no non-empty lines]")
            if numeric_labels:
                lines.append(
                    "    Observed numeric final-field labels "
                    "(meaning not inferred):"
                )
                lines.extend(
                    f"      {value}: {count:,} line(s)"
                    for value, count in sorted(
                        numeric_labels.items(), key=lambda item: item[0]
                    )
                )
            else:
                lines.append("    Observed numeric final-field labels: none")

        other_paths = similarly_named_label_entries[label_name]
        lines.append(
            f"    Similarly named files elsewhere in archive: {len(other_paths):,}"
        )
        lines.extend(f"      {path}" for path in other_paths)

    lines.extend(["", f"Suspicious paths: {len(suspicious):,}"])
    if suspicious:
        lines.extend(f"  {reason}: {name}" for name, reason in suspicious)
    else:
        lines.append("  None found.")

    # Exclusive creation is a final safeguard against accidentally replacing a report.
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("x", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines) + "\n")

    print(f"Archive entries: {len(entries):,}")
    print(f"Image files: {len(images):,}")
    print(f"Images matching expected split/class paths: {matched_images:,}")
    print(f"Images outside expected structure: {len(unexpected_image_paths):,}")
    print(f"Suspicious paths: {len(suspicious):,}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
