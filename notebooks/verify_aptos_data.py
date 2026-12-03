"""
APTOS 2019 Dataset Verification Script
--------------------------------------
Checks that every id_code in train.csv has a matching .png file
and shows the class distribution of the diagnosis column.

Does NOT modify, move, rename, or delete any files.
"""

from pathlib import Path
import pandas as pd

# -------------------------------------------------
# Paths (relative to project root)
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_dataset_paths

APTOS_DIR, CSV_PATH, _ = get_dataset_paths()

def main():
    print("=" * 60)
    print("APTOS 2019 Dataset Verification")
    print("=" * 60)
    print(f"Looking for CSV at : {CSV_PATH}")
    print(f"Looking for images in: {APTOS_DIR}\n")

    # 1. Check that the CSV exists
    if not CSV_PATH.exists():
        print("ERROR: train.csv not found!")
        return

    # 2. Read the CSV
    df = pd.read_csv(CSV_PATH)
    print(f"CSV loaded successfully.")
    print(f"Columns found     : {list(df.columns)}\n")

    # 3. Basic checks on required columns
    if "id_code" not in df.columns:
        print("ERROR: 'id_code' column not found in train.csv")
        return
    if "diagnosis" not in df.columns:
        print("ERROR: 'diagnosis' column not found in train.csv")
        return

    # 4. Get all image IDs from CSV
    csv_ids = df["id_code"].astype(str).str.strip().tolist()
    total_csv = len(csv_ids)
    print(f"Total records in train.csv : {total_csv}")

    # 5. Get all existing PNG files
    existing_pngs = {p.stem for p in APTOS_DIR.glob("*.png")} | {p.name for p in APTOS_DIR.glob("*.png")}
    total_images = len(existing_pngs) // 2 if len(existing_pngs) > 0 else 0
    print(f"Total .png files found     : {total_images}\n")

    # 6. Find matches and missing
    missing = []
    for img_id in csv_ids:
        # Check either id_code or filename
        stem = Path(img_id).stem
        if img_id not in existing_pngs and stem not in existing_pngs:
            missing.append(img_id)

    matching = total_csv - len(missing)

    # 7. Report results
    print("-" * 40)
    print("MATCHING RESULTS")
    print("-" * 40)
    print(f"Matching images            : {matching}")
    print(f"Missing images             : {len(missing)}")

    if missing:
        print("\nList of missing image IDs:")
        for mid in missing:
            print(f"  - {mid}.png")
    else:
        print("\nAll image IDs in the CSV have a corresponding .png file.")

    # 8. Class distribution
    print("\n" + "-" * 40)
    print("DIAGNOSIS CLASS DISTRIBUTION")
    print("-" * 40)
    class_counts = df["diagnosis"].value_counts().sort_index()
    for cls, count in class_counts.items():
        print(f"  Class {cls}: {count:5d} images")
    print(f"\nTotal                      : {class_counts.sum()}")

    print("\n" + "=" * 60)
    print("Verification finished.")
    print("=" * 60)

if __name__ == "__main__":
    main()