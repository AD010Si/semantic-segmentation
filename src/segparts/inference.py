"""Test-time augmentation, small-blob cleanup and submission writing."""
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import CLASS_ID, CLASSES, N_CLASSES, SIZE
from .metrics import rle_decode, rle_encode, split_image_class_id

# (forward transform, inverse transform) pairs on (B, C, H, W) tensors
TTA_TRANSFORMS = [
    (lambda x: x, lambda x: x),
    (lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [3])),
    (lambda x: torch.flip(x, [2]), lambda x: torch.flip(x, [2])),
    (lambda x: torch.rot90(x, 1, [2, 3]), lambda x: torch.rot90(x, -1, [2, 3])),
    (lambda x: torch.rot90(x, 2, [2, 3]), lambda x: torch.rot90(x, -2, [2, 3])),
    (lambda x: torch.rot90(x, 3, [2, 3]), lambda x: torch.rot90(x, -3, [2, 3])),
]


@torch.no_grad()
def tta_predict(model, img_tensor):
    """Average softmax over 6 flipped/rotated views. Returns (B, N_CLASSES, H, W)."""
    model.eval()
    total = None
    for fwd, inv in TTA_TRANSFORMS:
        probs = inv(F.softmax(model(fwd(img_tensor)), dim=1))
        total = probs if total is None else total + probs
    return total / len(TTA_TRANSFORMS)


def clean_small_components(label_map: np.ndarray, min_area: int = 15) -> np.ndarray:
    """Remove connected blobs smaller than min_area pixels, class by class."""
    cleaned = label_map.copy()
    for cid in range(1, N_CLASSES):
        n, blobs, stats, _ = cv2.connectedComponentsWithStats((label_map == cid).astype(np.uint8), 8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                cleaned[blobs == i] = 0
    return cleaned


def submission_keys(test_ids) -> pd.DataFrame:
    rows = [{"ImageId_ClassId": f"{i}_{c}", "EncodedPixels": ""} for i in sorted(test_ids) for c in CLASSES]
    return pd.DataFrame(rows)


def build_submission(pred_label_by_id: dict) -> pd.DataFrame:
    sub = submission_keys(pred_label_by_id.keys())
    encoded = []
    for key in sub["ImageId_ClassId"]:
        img_id, c = split_image_class_id(key)
        m = pred_label_by_id[img_id] == CLASS_ID[c]
        encoded.append(rle_encode(m) if m.any() else "")
    sub["EncodedPixels"] = encoded
    return sub


def validate_submission(sub: pd.DataFrame, test_ids, size: int = SIZE) -> None:
    """Assert row keys, run validity (positive, in range, non-overlapping) and RLE round-trip."""
    assert list(sub["ImageId_ClassId"]) == list(submission_keys(test_ids)["ImageId_ClassId"])
    for rle in sub["EncodedPixels"]:
        if not isinstance(rle, str) or not rle.strip():
            continue
        vals = [int(x) for x in rle.split()]
        assert len(vals) % 2 == 0
        pairs = sorted((s, s + n - 1) for s, n in zip(vals[0::2], vals[1::2]))
        assert all(s >= 1 and e >= s and e <= size * size for s, e in pairs)
        assert all(s2 > e1 for (_, e1), (s2, _) in zip(pairs, pairs[1:]))
        m = rle_decode(rle, size)
        assert np.array_equal(rle_decode(rle_encode(m), size), m)
