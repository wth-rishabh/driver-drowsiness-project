"""Audit UTA-RLDD split label lists against image paths in the ZIP.

Run from any folder with: python src/audit_uta_rldd_labels.py
This reads ZIP member names and label-list text only. It never extracts or
opens image contents and does not change the archive or its files.
"""
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import re
import zipfile


# Resolve paths from this script so the current working folder does not matter.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "uta-rldd" / "archive (1).zip"
REPORT_PATH = PROJECT_ROOT / "reports" / "uta_rldd_label_audit.txt"
SPLITS = ("train", "val", "test")
CLASSES = ("active", "fatigue")
LABEL_FILES = {split: f"{split}.txt" for split in SPLITS}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
DETAIL_SAMPLE_LIMIT = 20
NUMERIC_LABEL = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\Z")


def normalized_path(path_text):
    """Normalize separators and harmless leading ./ markers for comparison."""
    normalized = path_text.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def is_image_path(path_text):
    """Return whether a path has one of the image filename extensions."""
    return PurePosixPath(normalized_path(path_text)).suffix.lower() in IMAGE_EXTENSIONS


def class_from_path(path_text, split):
    """Return the class folder for split/class/file paths, else None."""
    parts = PurePosixPath(normalized_path(path_text)).parts
    if len(parts) == 3 and parts[0] == split and parts[1] in CLASSES:
        return parts[1]
    return None


def read_label_list(archive, entry, split, archive_image_paths):
    """Read one text label list and summarize its image path/label rows."""
    listed_paths = []
    numeric_by_class = {class_name: Counter() for class_name in CLASSES}
    label_by_path = defaultdict(set)
    malformed_lines = []
    non_numeric_lines = []
    unknown_class_paths = []

    with archive.open(entry, "r") as label_stream:
        for line_number, raw_line in enumerate(label_stream, start=1):
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.strip():
                continue

            fields = line.split()
            if len(fields) != 2:
                malformed_lines.append((line_number, line))
                if fields and is_image_path(fields[0]):
                    listed_paths.append(normalized_path(fields[0]))
                continue

            image_path = normalized_path(fields[0])
            label_value = fields[1]
            if not is_image_path(image_path):
                malformed_lines.append((line_number, line))
                continue

            listed_paths.append(image_path)
            if not NUMERIC_LABEL.fullmatch(label_value):
                non_numeric_lines.append((line_number, image_path, label_value))
                continue

            folder_class = class_from_path(image_path, split)
            if folder_class is None:
                unknown_class_paths.append((line_number, image_path, label_value))
            else:
                numeric_by_class[folder_class][label_value] += 1
            label_by_path[image_path].add(label_value)

    path_counts = Counter(listed_paths)
    duplicate_entries = {
        path: count for path, count in path_counts.items() if count > 1
    }
    missing_from_zip = sorted(
        path for path in path_counts if path not in archive_image_paths
    )
    listed_set = set(path_counts)
    zip_images_for_split = {
        path
        for path in archive_image_paths
        if PurePosixPath(path).parts and PurePosixPath(path).parts[0] == split
    }
    missing_from_label_list = sorted(zip_images_for_split - listed_set)

    return {
        "listed_paths": listed_paths,
        "unique_paths": listed_set,
        "duplicate_entries": duplicate_entries,
        "missing_from_zip": missing_from_zip,
        "zip_images_for_split": zip_images_for_split,
        "missing_from_label_list": missing_from_label_list,
        "numeric_by_class": numeric_by_class,
        "label_by_path": label_by_path,
        "malformed_lines": malformed_lines,
        "non_numeric_lines": non_numeric_lines,
        "unknown_class_paths": unknown_class_paths,
    }


def add_path_details(lines, heading, paths):
    """Add a total and a bounded path sample to keep the report readable."""
    lines.append(f"  {heading}: {len(paths):,}")
    if paths:
        lines.append(f"    Sample paths (up to {DETAIL_SAMPLE_LIMIT}):")
        lines.extend(f"      {path}" for path in list(paths)[:DETAIL_SAMPLE_LIMIT])
        if len(paths) > DETAIL_SAMPLE_LIMIT:
            lines.append(f"      ... {len(paths) - DETAIL_SAMPLE_LIMIT:,} more")


def main():
    """Compare the three label lists with ZIP paths and save an audit report."""
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset ZIP was not found: {ZIP_PATH}")
    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT_PATH}. "
            "Choose another report path or move the existing report first."
        )

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        entries = archive.infolist()
        file_entries = [entry for entry in entries if not entry.is_dir()]
        zip_image_path_counts = Counter(
            normalized_path(entry.filename)
            for entry in file_entries
            if is_image_path(entry.filename)
        )
        duplicate_zip_image_paths = {
            path: count
            for path, count in zip_image_path_counts.items()
            if count > 1
        }
        duplicate_zip_image_extras = sum(
            count - 1 for count in duplicate_zip_image_paths.values()
        )
        archive_image_paths = {
            normalized_path(entry.filename)
            for entry in file_entries
            if is_image_path(entry.filename)
        }

        label_entries = {}
        for split, label_name in LABEL_FILES.items():
            exact_matches = [
                entry
                for entry in file_entries
                if normalized_path(entry.filename) == label_name
            ]
            if len(exact_matches) > 1:
                duplicate_names = ", ".join(entry.filename for entry in exact_matches)
                raise ValueError(
                    f"Duplicate root-level {label_name} entries in ZIP: "
                    f"{duplicate_names}. Audit stopped without writing a report."
                )
            label_entries[split] = exact_matches[0] if exact_matches else None

        results = {}
        for split, entry in label_entries.items():
            results[split] = (
                read_label_list(archive, entry, split, archive_image_paths)
                if entry is not None
                else None
            )

    lines = [
        "UTA-RLDD Label List Audit",
        "",
        f"Archive: {ZIP_PATH.relative_to(PROJECT_ROOT)}",
        f"Total image paths in ZIP: {len(archive_image_paths):,}",
        f"Duplicate image path groups in ZIP listing: {len(duplicate_zip_image_paths):,}",
        f"Extra duplicate image entries in ZIP listing: {duplicate_zip_image_extras:,}",
        "Method: ZIP member names and label-list text only; no extraction or image decoding.",
        "Numeric label meanings are not inferred.",
    ]
    if duplicate_zip_image_paths:
        lines.append("Example duplicate ZIP image paths (up to 5):")
        for path, count in sorted(duplicate_zip_image_paths.items())[:5]:
            lines.append(f"  {path} (listed {count:,} times)")
    else:
        lines.append("Duplicate ZIP image path examples: none.")

    all_path_splits = defaultdict(set)
    for split in SPLITS:
        result = results[split]
        lines.extend(["", f"Split: {split}"])
        if result is None:
            lines.append(f"  Root-level {LABEL_FILES[split]}: missing")
            continue

        listed_count = len(result["listed_paths"])
        unique_count = len(result["unique_paths"])
        duplicate_extra_count = sum(
            count - 1 for count in result["duplicate_entries"].values()
        )
        lines.append(f"  Root-level {LABEL_FILES[split]}: present")
        lines.append(f"  Image paths listed (image-path fields): {listed_count:,}")
        lines.append(f"  Unique listed image paths: {unique_count:,}")
        lines.append(f"  Duplicate entries beyond first occurrence: {duplicate_extra_count:,}")

        duplicate_details = [
            f"{path} (listed {count:,} times)"
            for path, count in sorted(result["duplicate_entries"].items())
        ]
        add_path_details(lines, "Paths with duplicate entries", duplicate_details)
        add_path_details(lines, "Listed paths not found as image entries in ZIP", result["missing_from_zip"])
        add_path_details(lines, "ZIP images missing from this split's label list", result["missing_from_label_list"])

        lines.append("  Numeric labels grouped by path class folder:")
        for class_name in CLASSES:
            counts = result["numeric_by_class"][class_name]
            if counts:
                values = ", ".join(
                    f"{value}: {count:,}"
                    for value, count in sorted(counts.items())
                )
                lines.append(f"    {class_name}: {values}")
            else:
                lines.append(f"    {class_name}: none")

        lines.append("  Class-folder and numeric-label pattern:")
        value_classes = defaultdict(set)
        for class_name, counts in result["numeric_by_class"].items():
            for value in counts:
                value_classes[value].add(class_name)
        shared_values = {
            value: sorted(class_names)
            for value, class_names in value_classes.items()
            if len(class_names) > 1
        }
        if shared_values:
            lines.append(
                "    Numeric values observed under multiple class folders "
                "(reported as patterns, not interpreted as semantic mismatches):"
            )
            for value, class_names in sorted(shared_values.items()):
                lines.append(f"      {value}: {', '.join(class_names)}")
        else:
            lines.append(
                "    No numeric value was observed under both class folders; "
                "label meanings remain unassigned."
            )

        conflicting_paths = [
            (path, sorted(values))
            for path, values in result["label_by_path"].items()
            if len(values) > 1
        ]
        lines.append(
            f"  Paths assigned multiple numeric labels: {len(conflicting_paths):,}"
        )
        for path, values in sorted(conflicting_paths)[:DETAIL_SAMPLE_LIMIT]:
            lines.append(f"    {path}: {', '.join(values)}")
        if len(conflicting_paths) > DETAIL_SAMPLE_LIMIT:
            lines.append(
                f"    ... {len(conflicting_paths) - DETAIL_SAMPLE_LIMIT:,} more"
            )

        lines.append(f"  Malformed non-empty label lines: {len(result['malformed_lines']):,}")
        for line_number, line in result["malformed_lines"][:DETAIL_SAMPLE_LIMIT]:
            lines.append(f"    Line {line_number}: {line}")
        if len(result["malformed_lines"]) > DETAIL_SAMPLE_LIMIT:
            lines.append(
                f"    ... {len(result['malformed_lines']) - DETAIL_SAMPLE_LIMIT:,} more"
            )

        lines.append(f"  Lines with non-numeric labels: {len(result['non_numeric_lines']):,}")
        for line_number, path, value in result["non_numeric_lines"][:DETAIL_SAMPLE_LIMIT]:
            lines.append(f"    Line {line_number}: {path} -> {value}")
        if len(result["non_numeric_lines"]) > DETAIL_SAMPLE_LIMIT:
            lines.append(
                f"    ... {len(result['non_numeric_lines']) - DETAIL_SAMPLE_LIMIT:,} more"
            )

        lines.append(
            "  Listed image paths without an exact split/class/filename structure: "
            f"{len(result['unknown_class_paths']):,}"
        )
        for line_number, path, value in result["unknown_class_paths"][:DETAIL_SAMPLE_LIMIT]:
            lines.append(f"    Line {line_number}: {path} -> {value}")
        if len(result["unknown_class_paths"]) > DETAIL_SAMPLE_LIMIT:
            lines.append(
                f"    ... {len(result['unknown_class_paths']) - DETAIL_SAMPLE_LIMIT:,} more"
            )

        for path in result["unique_paths"]:
            all_path_splits[path].add(split)

    cross_split_paths = {
        path: sorted(splits)
        for path, splits in all_path_splits.items()
        if len(splits) > 1
    }
    lines.extend(["", "Paths listed in more than one split:"])
    lines.append(f"  Unique paths appearing across multiple splits: {len(cross_split_paths):,}")
    for path, splits in sorted(cross_split_paths.items())[:DETAIL_SAMPLE_LIMIT]:
        lines.append(f"  {path}: {', '.join(splits)}")
    if len(cross_split_paths) > DETAIL_SAMPLE_LIMIT:
        lines.append(f"  ... {len(cross_split_paths) - DETAIL_SAMPLE_LIMIT:,} more")

    # Exclusive creation is a final safeguard against replacing an earlier report.
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("x", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines) + "\n")

    print(f"Archive image paths: {len(archive_image_paths):,}")
    print(f"Duplicate image path groups in ZIP: {len(duplicate_zip_image_paths):,}")
    print(f"Extra duplicate image entries in ZIP: {duplicate_zip_image_extras:,}")
    print(f"Paths occurring in multiple splits: {len(cross_split_paths):,}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
