"""
One-time script: Create stratified train/validation split for APTOS 2019.
Saves two small CSVs under data/processed/splits/.
Does NOT touch any images.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------- Config ----------
SEED = 42
VAL_RATIO = 0.15          # 15% validation (common & practical)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "aptos" / "train.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"

def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV)
    print(f"Total samples: {len(df)}")
    print("Original class distribution:")
    print(df["diagnosis"].value_counts().sort_index())

    # Stratified split
    train_df, val_df = train_test_split(
        df,
        test_size=VAL_RATIO,
        stratify=df["diagnosis"],
        random_state=SEED,
        shuffle=True,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    train_path = SPLITS_DIR / "train.csv"
    val_path = SPLITS_DIR / "val.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print(f"\nSaved: {train_path}  ({len(train_df)} samples)")
    print(f"Saved: {val_path}    ({len(val_df)} samples)")

    print("\nTrain class distribution:")
    print(train_df["diagnosis"].value_counts().sort_index())
    print("\nVal class distribution:")
    print(val_df["diagnosis"].value_counts().sort_index())
    print("\nDone. Raw images were never modified.")

if __name__ == "__main__":
    main()