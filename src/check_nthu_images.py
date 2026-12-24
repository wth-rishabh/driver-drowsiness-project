"""Check that NTHU-DDD images can be fully decoded by Pillow.

Run from the project folder with: python src/check_nthu_images.py
The script reads images only; it does not change them.
"""
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


# Build paths from this file so the script works from any current directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = (
    PROJECT_ROOT / "data" / "original" / "nthu-ddd" / "archive" / "NTHU-DDD"
)
REPORT_PATH = PROJECT_ROOT / "reports" / "nthu_ddd_readability_report.txt"
CLASS_NAMES = ("drowsy", "notdrowsy")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def check_class(class_name):
    """Open and fully decode each supported image in one class folder."""
    class_folder = DATASET_ROOT / class_name
    result = {
        "checked": 0,
        "readable": 0,
        "unreadable": 0,
        "errors": [],
    }

    if not class_folder.is_dir():
        result["errors"].append(f"Class folder is missing: {class_folder}")
        return result

    # rglob includes images in any folders nested below the class folder.
    image_paths = sorted(
        path
        for path in class_folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in image_paths:
        result["checked"] += 1
        try:
            # Pillow opens the file first; load() forces it to decode all pixels.
            with Image.open(image_path) as image:
                image.load()
            result["readable"] += 1
        except (UnidentifiedImageError, OSError, ValueError) as error:
            result["unreadable"] += 1
            result["errors"].append(
                f"{image_path.relative_to(PROJECT_ROOT)}: "
                f"{type(error).__name__}: {error}"
            )
        except Exception as error:
            # Record unexpected problems too, so one bad file does not stop the scan.
            result["unreadable"] += 1
            result["errors"].append(
                f"{image_path.relative_to(PROJECT_ROOT)}: "
                f"{type(error).__name__}: {error}"
            )

    return result


def main():
    """Scan both classes and save a report without replacing an old report."""
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder was not found: {DATASET_ROOT}")

    # Stop before scanning if a previous report already exists.
    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT_PATH}. "
            "Move or rename it before running this script again."
        )

    results = {class_name: check_class(class_name) for class_name in CLASS_NAMES}
    total_checked = sum(item["checked"] for item in results.values())
    total_readable = sum(item["readable"] for item in results.values())
    total_unreadable = sum(item["unreadable"] for item in results.values())

    lines = [
        "NTHU-DDD Image Readability Report",
        "",
        f"Dataset folder: {DATASET_ROOT.relative_to(PROJECT_ROOT)}",
        "Image types checked: JPG, JPEG, and PNG (including nested folders)",
        "Readability check: Pillow opened each image and decoded all pixels",
        "Images modified: No",
        "",
    ]

    for class_name in CLASS_NAMES:
        result = results[class_name]
        lines.extend(
            [
                f"Class: {class_name}",
                f"  Total image files checked: {result['checked']}",
                f"  Readable images: {result['readable']}",
                f"  Unreadable images: {result['unreadable']}",
                f"  Errors recorded: {len(result['errors'])}",
            ]
        )
        if result["errors"]:
            lines.append("  Error details:")
            lines.extend(f"    {detail}" for detail in result["errors"])
        else:
            lines.append("  Error details: None")
        lines.append("")

    lines.extend(
        [
            "Overall totals",
            f"  Total image files checked: {total_checked}",
            f"  Readable images: {total_readable}",
            f"  Unreadable images: {total_unreadable}",
        ]
    )

    # Exclusive creation is a final safeguard against overwriting a report.
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("x", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines) + "\n")

    print(f"Images checked: {total_checked}")
    print(f"Readable images: {total_readable}")
    print(f"Unreadable images: {total_unreadable}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
