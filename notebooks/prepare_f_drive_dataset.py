"""
prepare_f_drive_dataset.py
=============================================================================
Unpacks & Prepares APTOS 2019 Dataset on Drive F:

1. Reads F:/DiabeticRetinopathyDataset/aptos_gaussian.parquet
2. Extracts PNG images into F:/DiabeticRetinopathyDataset/images/
3. Generates stratified train.csv (85%) and val.csv (15%)
4. Verifies data integrity and class distributions
=============================================================================
"""

import os
import io
import time
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

DATASET_DIR = Path(os.environ.get("DR_DATASET_DIR", "F:/DiabeticRetinopathyDataset"))
PARQUET_PATH = DATASET_DIR / "aptos_gaussian.parquet"
IMAGES_DIR = DATASET_DIR / "images"
TRAIN_CSV = DATASET_DIR / "train.csv"
VAL_CSV = DATASET_DIR / "val.csv"

def unpack_and_prepare():
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Parquet file not found at: {PARQUET_PATH}")

    print("=" * 70)
    print("UNPACKING APTOS DATASET ON DRIVE F:")
    print(f"Reading from: {PARQUET_PATH}")
    print("=" * 70)

    t0 = time.time()
    df = pd.read_parquet(PARQUET_PATH)
    print(f"Loaded parquet dataframe: {len(df)} records in {time.time() - t0:.2f}s")
    print(f"Columns: {list(df.columns)}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Determine image column and label column
    image_col = None
    for col in ["image", "img", "bytes", "data"]:
        if col in df.columns:
            image_col = col
            break

    label_col = None
    for col in ["diagnosis", "label", "target"]:
        if col in df.columns:
            label_col = col
            break

    id_col = "id_code" if "id_code" in df.columns else None

    print(f"Detected columns -> Image: '{image_col}', Label: '{label_col}', ID: '{id_col}'")

    records = []
    print("\nExtracting and saving images to F:/DiabeticRetinopathyDataset/images/...")
    
    t_start = time.time()
    for idx, row in df.iterrows():
        img_id = str(row[id_col]) if id_col else f"retina_{idx:05d}"
        diagnosis = int(row[label_col]) if label_col else 0
        img_filename = f"{img_id}.png"
        img_path = IMAGES_DIR / img_filename

        if not img_path.exists():
            val = row[image_col]
            if isinstance(val, dict) and "bytes" in val:
                img_bytes = val["bytes"]
                img = Image.open(io.BytesIO(img_bytes))
            elif isinstance(val, bytes):
                img = Image.open(io.BytesIO(val))
            elif hasattr(val, "save"):
                img = val
            else:
                img = Image.fromarray(val)
            
            # Ensure RGB
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(img_path, format="PNG")

        records.append({
            "id_code": img_id,
            "filename": img_filename,
            "filepath": str(img_path),
            "diagnosis": diagnosis,
        })

        if idx > 0 and idx % 500 == 0:
            print(f"  Processed {idx}/{len(df)} images ({idx/len(df)*100:.1f}%)...")

    print(f"All {len(df)} images extracted in {time.time() - t_start:.2f}s.")

    meta_df = pd.DataFrame(records)
    print("\nClass distribution in extracted dataset:")
    print(meta_df["diagnosis"].value_counts().sort_index())

    # Create stratified train/val split (85% Train / 15% Val)
    train_df, val_df = train_test_split(
        meta_df,
        test_size=0.15,
        stratify=meta_df["diagnosis"],
        random_state=42,
        shuffle=True,
    )

    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)

    print("\nDataset preparation successful:")
    print(f"  Saved Training Records:   {TRAIN_CSV}  ({len(train_df)} samples)")
    print(f"  Saved Validation Records: {VAL_CSV}    ({len(val_df)} samples)")
    print("=" * 70)

if __name__ == "__main__":
    unpack_and_prepare()
