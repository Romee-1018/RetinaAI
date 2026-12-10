"""
src/dataset.py

Phase 3 — APTOS 2019 Dataset Pipeline

- Reads raw images from data/raw/aptos/
- Raw images are never modified
- Reads labels from train/val split CSV files
- Black-border cropping
- Resize to 224x224
- Conservative training augmentation
- ImageNet normalization
- PyTorch tensors
- CPU/Windows friendly
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ============================================================
# PROJECT PATHS & DYNAMIC RESOLUTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def get_dataset_paths():
    """Dynamically resolves dataset image directory and paired CSV splits."""
    # Image folder only (for example Kaggle's read-only input), splits stay local.
    image_dir = os.environ.get("DR_IMAGE_DIR")
    if image_dir and Path(image_dir).exists():
        splits = PROJECT_ROOT / "data" / "processed" / "splits"
        return Path(image_dir), splits / "train.csv", splits / "val.csv"

    custom_dir = os.environ.get("DR_DATASET_DIR")
    if custom_dir and Path(custom_dir).exists():
        p = Path(custom_dir)
        train_csv = p / "train.csv"
        val_csv = p / "val.csv"
        img_dir = p / "images" if (p / "images").exists() else p
        return img_dir, train_csv, val_csv

    # Local APTOS raw dataset
    raw_aptos = PROJECT_ROOT / "data" / "raw" / "aptos"
    local_splits = PROJECT_ROOT / "data" / "processed" / "splits"
    if raw_aptos.exists() and (local_splits / "train.csv").exists():
        return raw_aptos, local_splits / "train.csv", local_splits / "val.csv"

    # Fallback to local splits and sample images
    return PROJECT_ROOT / "data" / "sample_test_images", local_splits / "train.csv", local_splits / "val.csv" 

RAW_IMAGE_DIR, TRAIN_CSV, VAL_CSV = get_dataset_paths()
SPLITS_DIR = TRAIN_CSV.parent
# Independent test split (notebooks/create_test_split.py): never used for training
# or for choosing the best epoch, only for the final results.
TEST_CSV = SPLITS_DIR / "test.csv"


def split_csv(split: str) -> Path:
    """CSV file of an evaluation split: "val" or "test"."""
    if split not in ("val", "test"):
        raise ValueError(f"Unknown split {split!r}; use 'val' or 'test'")
    return VAL_CSV if split == "val" else TEST_CSV


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
# BLACK BORDER CROP
# ============================================================

def crop_black_border(
    image: np.ndarray,
    tol: int = 7
) -> np.ndarray:
    """
    Remove black background around the retinal image.

    If cropping fails or produces an invalid result,
    the original image is returned.
    """

    try:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        mask = gray > tol

        if not np.any(mask):
            return image

        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)

        if not np.any(rows) or not np.any(cols):
            return image

        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]

        cropped = image[
            y_min:y_max + 1,
            x_min:x_max + 1
        ]

        # Safety check
        original_area = image.shape[0] * image.shape[1]
        cropped_area = cropped.shape[0] * cropped.shape[1]

        if cropped_area < 0.10 * original_area:
            return image

        return cropped

    except Exception:
        return image


# ============================================================
# TRAIN TRANSFORMS
# ============================================================

def get_train_transforms(
    img_size: int = IMG_SIZE
) -> A.Compose:

    return A.Compose([
        # Resize after black-border crop
        A.Resize(
            height=img_size,
            width=img_size,
            interpolation=cv2.INTER_AREA
        ),

        # Conservative augmentation
        A.HorizontalFlip(
            p=0.5
        ),

        A.Rotate(
            limit=15,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            p=0.5
        ),

        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.5
        ),

        A.RandomGamma(
            gamma_limit=(90, 110),
            p=0.3
        ),

        # ImageNet normalization
        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),

        # NumPy -> PyTorch tensor
        ToTensorV2()
    ])


# ============================================================
# VALIDATION TRANSFORMS
# ============================================================

def get_val_transforms(
    img_size: int = IMG_SIZE
) -> A.Compose:

    return A.Compose([
        # Resize only
        A.Resize(
            height=img_size,
            width=img_size,
            interpolation=cv2.INTER_AREA
        ),

        # ImageNet normalization
        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),

        # NumPy -> PyTorch tensor
        ToTensorV2()
    ])


# ============================================================
# APTOS DATASET
# ============================================================

class APTOSDataset(Dataset):

    def __init__(
        self,
        csv_path: Path,
        image_dir: Optional[Path] = None,
        transform: Optional[A.Compose] = None,
        preprocess_mode: str = "raw",
    ):

        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir) if image_dir is not None else RAW_IMAGE_DIR
        self.transform = transform
        self.preprocess_mode = preprocess_mode

        # Check CSV
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"CSV file not found:\n{self.csv_path}"
            )

        # Check image directory; fallback to sample images if raw directory does not exist
        if not self.image_dir.exists():
            sample_dir = PROJECT_ROOT / "data" / "sample_test_images"
            if sample_dir.exists():
                self.image_dir = sample_dir
            else:
                raise FileNotFoundError(
                    f"Image directory not found:\n{self.image_dir}"
                )

        # Load CSV
        self.df = pd.read_csv(
            self.csv_path
        )

        # Check required columns
        required_columns = {
            "id_code",
            "diagnosis"
        }

        if not required_columns.issubset(
            self.df.columns
        ):
            raise ValueError(
                f"CSV must contain columns: "
                f"{required_columns}\n"
                f"Found: {list(self.df.columns)}"
            )

        # Check labels
        invalid_labels = (
            ~self.df["diagnosis"]
            .isin([0, 1, 2, 3, 4])
        )

        if invalid_labels.any():
            raise ValueError(
                "Invalid diagnosis labels found. "
                "Expected labels 0, 1, 2, 3, 4."
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(
        self,
        idx: int
    ) -> Tuple[torch.Tensor, int]:

        row = self.df.iloc[idx]

        label = int(row["diagnosis"])
        image_id = str(row.get("id_code", idx)).strip()

        # Resolve image path across filepath, filename, or id_code
        if "filepath" in row and Path(str(row["filepath"])).exists():
            image_path = Path(str(row["filepath"]))
        elif "filename" in row and (self.image_dir / str(row["filename"])).exists():
            image_path = self.image_dir / str(row["filename"])
        else:
            image_path = self.image_dir / f"{image_id}.png" 

        # Check image with sample fallback
        if not image_path.exists():
            fallback_sample = PROJECT_ROOT / "data" / "sample_test_images" / f"{image_id}.png"
            if fallback_sample.exists():
                image_path = fallback_sample
            else:
                samples = list(self.image_dir.glob("*.png")) or list((PROJECT_ROOT / "data" / "sample_test_images").glob("*.png"))
                if samples:
                    image_path = samples[idx % len(samples)]
                else:
                    raise FileNotFoundError(
                        f"Image not found for ID '{image_id}':\n{image_path}"
                    )

        # Read image
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError(
                f"Failed to read image. "
                f"Image may be corrupt:\n"
                f"{image_path}"
            )

        # OpenCV BGR -> RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Remove black borders
        image = crop_black_border(image)

        # Ophthalmic preprocessing alignment
        if self.preprocess_mode == "ben_graham":
            from src.preprocessing import ben_graham_normalization
            image = ben_graham_normalization(image)
        elif self.preprocess_mode == "clahe":
            from src.preprocessing import apply_clahe
            image = apply_clahe(image)

        # Apply transforms
        if self.transform is not None:

            try:
                result = self.transform(
                    image=image
                )

                image = result["image"]

            except Exception as error:

                raise RuntimeError(
                    f"Transform failed for "
                    f"image '{image_id}': "
                    f"{error}"
                ) from error

        return image, label

    def get_class_counts(self) -> dict:
        """
        Return number of samples in each class.
        """

        return (
            self.df["diagnosis"]
            .value_counts()
            .sort_index()
            .to_dict()
        )


# ============================================================
# WEIGHTED RANDOM SAMPLER
# ============================================================

def make_weighted_sampler(
    dataset: APTOSDataset
) -> WeightedRandomSampler:
    """
    Give minority classes higher sampling probability.
    """

    labels = dataset.df[
        "diagnosis"
    ].to_numpy()

    # Five DR classes: 0, 1, 2, 3, 4
    class_counts = np.bincount(
        labels,
        minlength=5
    ).astype(np.float64)

    # Prevent division by zero
    class_counts[
        class_counts == 0
    ] = 1.0

    # Inverse-frequency weights
    class_weights = (
        1.0 / class_counts
    )

    # Weight for every sample
    sample_weights = (
        class_weights[labels]
    )

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(
            sample_weights
        ),
        replacement=True
    )

    return sampler


# ============================================================
# DATALOADERS
# ============================================================

def assert_split_images_present() -> Path:
    """Fails loudly when any split image is missing, so training or evaluation
    never runs on the sample-image fallback by accident."""
    missing = []
    for csv in (TRAIN_CSV, VAL_CSV, TEST_CSV):
        if not csv.exists():
            continue
        for image_id in pd.read_csv(csv)["id_code"]:
            if not (RAW_IMAGE_DIR / f"{image_id}.png").exists():
                missing.append(image_id)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} split images are missing from {RAW_IMAGE_DIR} "
            f"(first: {missing[:3]}). Download APTOS 2019 and run notebooks/cache_aptos_images.py."
        )
    return RAW_IMAGE_DIR


def get_eval_loader(
    split: str = "val",
    batch_size: int = 8,
    num_workers: int = 0,
    preprocess_mode: str = "raw",
) -> DataLoader:
    """Ordered, unaugmented loader for the validation or the test split."""
    csv = split_csv(split)
    if not csv.exists():
        raise FileNotFoundError(f"{split} split not found: {csv}. Run: python notebooks\\create_test_split.py")
    ds = APTOSDataset(csv_path=csv, image_dir=RAW_IMAGE_DIR, transform=get_val_transforms(),
                      preprocess_mode=preprocess_mode)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)


def get_dataloaders(
    batch_size: int = 4,
    num_workers: int = 0,
    use_weighted_sampler: bool = True,
    preprocess_mode: str = "raw",
) -> Tuple[DataLoader, DataLoader]:

    # Check training split
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(
            f"Training split not found:\n"
            f"{TRAIN_CSV}\n\n"
            f"Run:\n"
            f"python notebooks\\create_splits.py"
        )

    # Check validation split
    if not VAL_CSV.exists():
        raise FileNotFoundError(
            f"Validation split not found:\n"
            f"{VAL_CSV}\n\n"
            f"Run:\n"
            f"python notebooks\\create_splits.py"
        )

    # Training dataset
    train_dataset = APTOSDataset(
        csv_path=TRAIN_CSV,
        image_dir=RAW_IMAGE_DIR,
        transform=get_train_transforms(),
        preprocess_mode=preprocess_mode
    )

    # Validation dataset
    val_dataset = APTOSDataset(
        csv_path=VAL_CSV,
        image_dir=RAW_IMAGE_DIR,
        transform=get_val_transforms(),
        preprocess_mode=preprocess_mode
    )

    # Training DataLoader
    if use_weighted_sampler:

        sampler = make_weighted_sampler(
            train_dataset
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=num_workers > 0
        )

    else:

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=num_workers > 0
        )

    # Validation DataLoader
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0
    )

    return train_loader, val_loader


# ============================================================
# SELF TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("APTOS Dataset Pipeline - Self Test")
    print("=" * 60)

    print(
        f"Project root : {PROJECT_ROOT}"
    )

    print(
        f"Images       : {RAW_IMAGE_DIR}"
    )

    print(
        f"Train CSV    : {TRAIN_CSV}"
    )

    print(
        f"Val CSV      : {VAL_CSV}"
    )

    try:

        # Create DataLoaders
        train_loader, val_loader = (
            get_dataloaders(
                batch_size=4,
                num_workers=0,
                use_weighted_sampler=True
            )
        )

        print()

        print(
            f"Train dataset size : "
            f"{len(train_loader.dataset)}"
        )

        print(
            f"Val dataset size   : "
            f"{len(val_loader.dataset)}"
        )

        # ----------------------------------------------------
        # TRAIN BATCH
        # ----------------------------------------------------

        train_images, train_labels = next(
            iter(train_loader)
        )

        print()
        print("--- TRAIN BATCH ---")

        print(
            f"Image shape : "
            f"{train_images.shape}"
        )

        print(
            f"Labels      : "
            f"{train_labels.tolist()}"
        )

        print(
            f"Dtype       : "
            f"{train_images.dtype}"
        )

        print(
            f"Value range : "
            f"[{train_images.min():.4f}, "
            f"{train_images.max():.4f}]"
        )

        # ----------------------------------------------------
        # VALIDATION BATCH
        # ----------------------------------------------------

        val_images, val_labels = next(
            iter(val_loader)
        )

        print()
        print("--- VALIDATION BATCH ---")

        print(
            f"Image shape : "
            f"{val_images.shape}"
        )

        print(
            f"Labels      : "
            f"{val_labels.tolist()}"
        )

        print(
            f"Dtype       : "
            f"{val_images.dtype}"
        )

        print(
            f"Value range : "
            f"[{val_images.min():.4f}, "
            f"{val_images.max():.4f}]"
        )

        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        print()
        print("=" * 60)
        print("Dataset pipeline test PASSED!")
        print("=" * 60)

    except Exception as error:

        print()
        print("=" * 60)
        print("Dataset pipeline test FAILED!")
        print("=" * 60)

        print(
            f"Error: {error}"
        )

        raise