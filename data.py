"""Kaggle Histopathologic Cancer Detection data: labels, stratified split, dataset and augmentations.

Label semantics (preserved throughout the project)
---------------------------------------------------
label = 1  <=>  the central 32x32 px region of the 96x96 px patch contains at least one pixel of
                tumour tissue. Tumour in the outer ring does not influence the label.
label = 0  <=>  no tumour pixel in the central 32x32 region.

This is a patch-level classification target, not a segmentation mask: the model predicts whether
the centre region contains tumour, not where the tumour pixels are.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

PATCH_SIZE = 96
CENTER_SIZE = 32
CENTER_OFFSET = (PATCH_SIZE - CENTER_SIZE) // 2  # = 32: the label region is [32, 64) x [32, 64)


# ---------------------------------------------------------------------- labels and split
def load_labels(data_root: str | Path, labels_csv: str = "train_labels.csv") -> pd.DataFrame:
    df = pd.read_csv(Path(data_root) / labels_csv)
    df["label"] = df["label"].astype(int)
    return df


def make_split(df: pd.DataFrame, val_fraction: float, seed: int, subset: int | None = None):
    """Reproducible stratified train/validation split (optionally of a stratified subset)."""
    if subset:
        df, _ = train_test_split(df, train_size=int(subset), stratify=df["label"], random_state=seed)
    train_df, val_df = train_test_split(df, test_size=val_fraction, stratify=df["label"], random_state=seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def ids_fingerprint(ids) -> str:
    """Order-independent hash of a set of patch ids - stored in checkpoints to verify the split."""
    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()


# ---------------------------------------------------------------------- augmentation
class RandomDihedral(torch.nn.Module):
    """Random element of the dihedral group D4 (rotation by k*90 degrees, optional mirror).

    Every D4 transform maps the central 32x32 label region of a 96x96 patch exactly onto itself, so
    the label stays valid. Random crops, translations and rescaling are deliberately *not* used:
    they could move tumour pixels into or out of the labelled centre region.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1))
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=(-1,))
        return x


class PatchTransform:
    """uint8 HxWx3 numpy array -> normalised float CxHxW tensor (with augmentation if train=True)."""

    def __init__(self, train: bool, mean, std, color_jitter: dict | None = None):
        steps = []
        if train:
            steps.append(RandomDihedral())
            if color_jitter:
                steps.append(T.ColorJitter(**color_jitter))
        steps.append(T.Normalize(mean, std))
        self.pipeline = T.Compose(steps)

    def __call__(self, rgb: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0)
        return self.pipeline(x)


# ---------------------------------------------------------------------- dataset
class PatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: str | Path, transform, stain_normalizer=None):
        self.ids = df["id"].tolist()
        self.labels = df["label"].to_numpy(np.float32)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.stain_normalizer = stain_normalizer

    def __len__(self) -> int:
        return len(self.ids)

    def load_rgb(self, i: int) -> np.ndarray:
        with Image.open(self.image_dir / f"{self.ids[i]}.tif") as im:
            rgb = np.asarray(im.convert("RGB"))
        if self.stain_normalizer is not None:
            rgb = self.stain_normalizer(rgb)
        return rgb

    def __getitem__(self, i: int):
        return self.transform(self.load_rgb(i)), self.labels[i]


def build_datasets(cfg: dict, mean, std, stain_normalizer=None):
    """Return (train_ds, val_ds, train_df, val_df) built from the config."""
    dcfg = cfg["data"]
    df = load_labels(dcfg["root"], dcfg["labels_csv"])
    train_df, val_df = make_split(df, dcfg["val_fraction"], cfg["seed"], dcfg.get("subset"))
    image_dir = Path(dcfg["root"]) / dcfg["image_dir"]
    jitter = cfg.get("augmentation", {}).get("color_jitter")
    train_ds = PatchDataset(train_df, image_dir, PatchTransform(True, mean, std, jitter), stain_normalizer)
    val_ds = PatchDataset(val_df, image_dir, PatchTransform(False, mean, std), stain_normalizer)
    return train_ds, val_ds, train_df, val_df


def make_loader(ds: Dataset, batch_size: int, num_workers: int, shuffle: bool, seed: int = 0) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,  # keep the GPU fed between CPU-heavy batches
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
    )
