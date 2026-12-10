"""
notebooks/create_test_split.py

Adds an independent test set to the APTOS 2019 splits.

The original project used two splits: 3,112 training and 550 validation images,
and the validation images were used both to choose the best epoch and to report
the final results. This script holds back 550 of the training images as a test
set that is never used for training or model selection:

    train.csv  2,562 images   used to fit the models
    val.csv      550 images   used only to choose the best epoch (unchanged)
    test.csv     550 images   used only once, for the final results

The split is stratified by grade with a fixed seed, so it can be reproduced.
The previous two-way split is kept in data/processed/splits/v1_two_way/.

Usage:  python notebooks/create_test_split.py
"""
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 550
SPLITS = Path(__file__).resolve().parent.parent / "data" / "processed" / "splits"


def main():
    old = SPLITS / "v1_two_way"
    if (SPLITS / "test.csv").exists():
        print("test.csv already exists; nothing to do.")
        return
    old.mkdir(exist_ok=True)
    for name in ("train.csv", "val.csv"):
        shutil.copy2(SPLITS / name, old / name)

    train = pd.read_csv(old / "train.csv")
    val = pd.read_csv(old / "val.csv")
    new_train, test = train_test_split(
        train, test_size=TEST_SIZE, stratify=train["diagnosis"], random_state=SEED
    )
    new_train = new_train.sort_values("id_code")
    test = test.sort_values("id_code")

    assert not set(new_train.id_code) & set(test.id_code)
    assert not set(val.id_code) & set(test.id_code)
    assert not set(val.id_code) & set(new_train.id_code)

    new_train.to_csv(SPLITS / "train.csv", index=False)
    test.to_csv(SPLITS / "test.csv", index=False)

    for name, df in (("train", new_train), ("val", val), ("test", test)):
        counts = df["diagnosis"].value_counts().sort_index().tolist()
        print(f"{name:5s} {len(df):5d}  grades 0-4: {counts}")


if __name__ == "__main__":
    main()
