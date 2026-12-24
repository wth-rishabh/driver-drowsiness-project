import csv
from pathlib import Path

root = Path("data/processed/uta_rldd")

total_rows = 0
total_images = 0

print("\nUTA-RLDD DATASET VERIFICATION\n")

for split in ["train", "val", "test"]:
    manifest = root / "manifests" / f"{split}.csv"

    with manifest.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    active = sum(row["class_folder"] == "active" for row in rows)
    fatigue = sum(row["class_folder"] == "fatigue" for row in rows)

    image_count = sum(
        1 for _ in (root / "images" / split).rglob("*.jpg")
    )

    total_rows += len(rows)
    total_images += image_count

    print(f"{split.upper()}")
    print(f"Manifest rows: {len(rows)}")
    print(f"Active: {active}")
    print(f"Fatigue: {fatigue}")
    print(f"Image files: {image_count}")
    print("-" * 30)

print(f"TOTAL MANIFEST ROWS: {total_rows}")
print(f"TOTAL IMAGE FILES: {total_images}")