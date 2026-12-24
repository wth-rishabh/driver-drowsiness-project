"""Find PNG files with identical original bytes inside the MRL ZIP.

This reads ZIP members as streams. It does not extract or change any images.
Run from the project folder with: python src/check_duplicate_images.py
Only Python's standard library is required.
"""

from collections import defaultdict
import hashlib
from pathlib import Path
import zipfile


# Resolve paths from this script so it can be run from any working folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "mrlEyes_2018_01.zip"
REPORT_PATH = PROJECT_ROOT / "reports" / "duplicate_image_report.txt"
CHUNK_SIZE = 1024 * 1024  # Read up to 1 MB at a time to limit memory use.


def sha256_of_zip_member(archive, member):
    """Hash one member's original bytes without saving it to disk."""
    digest = hashlib.sha256()
    # Pass the ZipInfo object so duplicate archive paths still refer to the
    # exact member being processed.
    with archive.open(member, "r") as image_stream:
        while True:
            chunk = image_stream.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def main():
    """Scan PNG members and write groups that share the same SHA-256 hash."""
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset ZIP was not found: {ZIP_PATH}")

    # Never silently replace an earlier report. Stop before scanning the ZIP.
    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT_PATH}. "
            "Move or rename it before running this script again."
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hashes_to_paths = defaultdict(list)
    image_count = 0

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".png"):
                continue

            image_count += 1
            image_hash = sha256_of_zip_member(archive, member)
            hashes_to_paths[image_hash].append(member.filename)

    # A group is a duplicate only when at least two ZIP entries have the
    # same hash. The duplicate-file total counts copies beyond the first.
    duplicate_groups = [
        (image_hash, paths)
        for image_hash, paths in hashes_to_paths.items()
        if len(paths) > 1
    ]
    duplicate_files = sum(len(paths) - 1 for _, paths in duplicate_groups)

    lines = [
        "MRL Eye Dataset Duplicate Image Report",
        "",
        f"Archive: {ZIP_PATH.relative_to(PROJECT_ROOT)}",
        "Hash method: SHA-256 of each PNG member's original file bytes",
        "Images extracted or modified: No",
        f"PNG image entries checked: {image_count}",
        f"Distinct duplicate-content groups: {len(duplicate_groups)}",
        f"Duplicate image files beyond the first copy in each group: {duplicate_files}",
        "",
        "Duplicate groups and archive paths:",
    ]

    if not duplicate_groups:
        lines.append("  No byte-identical PNG files were found.")
    else:
        for group_number, (image_hash, paths) in enumerate(
            sorted(duplicate_groups, key=lambda item: item[0]), start=1
        ):
            lines.append("")
            lines.append(f"Group {group_number} ({len(paths)} files)")
            lines.append(f"  SHA-256: {image_hash}")
            lines.extend(f"  {path}" for path in paths)

    # Exclusive creation is a second guard against replacing a report if one
    # appeared after the earlier existence check.
    with REPORT_PATH.open("x", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines) + "\n")

    print(f"PNG image entries checked: {image_count}")
    print(f"Duplicate groups: {len(duplicate_groups)}")
    print(f"Duplicate files beyond first copies: {duplicate_files}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
