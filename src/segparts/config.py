"""Paths and constants shared by the package and scripts."""
import os
from dataclasses import dataclass

CLASSES = ["hex_nut", "washer", "bolt", "ball_bearing", "spring", "o_ring"]
CLASS_ID = {c: i + 1 for i, c in enumerate(CLASSES)}  # 0 = background
ID_CLASS = {v: k for k, v in CLASS_ID.items()}
N_CLASSES = len(CLASSES) + 1
SIZE = 384


@dataclass(frozen=True)
class Paths:
    root: str

    @property
    def train_img(self):
        return f"{self.root}/train/images"

    @property
    def train_mask(self):
        return f"{self.root}/train/masks"

    @property
    def train_csv(self):
        return f"{self.root}/train/train.csv"

    @property
    def test_img(self):
        return f"{self.root}/test/images"

    @property
    def metadata(self):
        return f"{self.root}/metadata.csv"


def default_paths() -> Paths:
    return Paths(os.environ.get("SEGMENTATION_DATA_DIR", "data"))
