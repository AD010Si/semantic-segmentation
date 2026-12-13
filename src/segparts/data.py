"""Dataset loading, stratified split and augmentation."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import SIZE, Paths


def load_image(path: str) -> np.ndarray:
    """RGB image as float32 in [0, 1], shape (H, W, 3)."""
    return np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def load_label(paths: Paths, img_id: str) -> np.ndarray:
    """Label map 0..6. Never .convert('RGB') a mask: that applies its palette."""
    return np.array(Image.open(f"{paths.train_mask}/{img_id}"))


def stratified_split(meta: pd.DataFrame, val_frac: float = 0.15, seed: int = 0):
    """Split train ids keeping background material and clutter (n_parts) balanced."""
    tr = meta[meta.split == "train"].copy()
    tr["n_parts_bucket"] = pd.cut(tr["n_parts"], bins=[5, 7, 9, 11], labels=["low", "mid", "high"])
    tr["stratum"] = tr["background"].astype(str) + "_" + tr["n_parts_bucket"].astype(str)
    rng = np.random.default_rng(seed)
    val_ids = []
    for _, grp in tr.groupby("stratum", observed=True):
        ids = grp["id"].tolist()
        val_ids.extend(rng.choice(ids, max(1, round(len(ids) * val_frac)), replace=False))
    val_ids = sorted(set(val_ids))
    fit_ids = sorted(set(tr["id"]) - set(val_ids))
    return fit_ids, val_ids


def augment(img: np.ndarray, lab: np.ndarray, rng=np.random):
    """Same random flips and 90-degree rotation applied to image and mask."""
    if rng.rand() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    if rng.rand() < 0.5:
        img, lab = img[::-1, :], lab[::-1, :]
    k = rng.randint(0, 4)
    if k:
        img, lab = np.rot90(img, k), np.rot90(lab, k)
    return img.copy(), lab.copy()


class PartsDataset(Dataset):
    def __init__(self, paths: Paths, img_ids, split: str = "train", augment: bool = False):
        self.paths, self.img_ids, self.split, self.augment = paths, list(img_ids), split, augment

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_dir = self.paths.train_img if self.split == "train" else self.paths.test_img
        img = load_image(f"{img_dir}/{img_id}")
        if self.split == "train":
            lab = load_label(self.paths, img_id).astype(np.int64)
        else:
            lab = np.zeros((SIZE, SIZE), np.int64)
        if self.augment:
            img, lab = augment(img, lab)
        return torch.from_numpy(img).permute(2, 0, 1).float(), torch.from_numpy(lab).long(), img_id
