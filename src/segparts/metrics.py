"""Competition metric (mean Dice), column-major RLE and ID parsing."""
import numpy as np

from .config import CLASSES, SIZE


def rle_encode(mask) -> str:
    """Binary mask -> RLE string, pixels numbered column by column (Fortran order)."""
    px = np.asarray(mask, np.uint8).T.flatten()
    px = np.concatenate([[0], px, [0]])
    runs = np.where(px[1:] != px[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(x)) for x in runs)


def rle_decode(rle, size: int = SIZE) -> np.ndarray:
    """RLE string -> (size, size) uint8 mask of 0/1."""
    m = np.zeros(size * size, np.uint8)
    if not isinstance(rle, str) or not rle.strip():
        return m.reshape(size, size, order="F")
    a = np.asarray(rle.split(), np.int64)
    for s, n in zip(a[0::2], a[1::2]):
        m[s - 1 : s - 1 + n] = 1
    return m.reshape(size, size, order="F")


def dice(pred, gt) -> float:
    """Dice for one class in one image; empty-vs-empty counts as 1."""
    p, g = int(np.sum(pred)), int(np.sum(gt))
    if g == 0:
        return 1.0 if p == 0 else 0.0
    if p == 0:
        return 0.0
    return 2.0 * float(np.logical_and(pred, gt).sum()) / (p + g)


def mean_dice(pred_labels, gt_labels) -> float:
    """Official metric: mean Dice over every (image, foreground class) pair."""
    scores = [
        dice(p == cid, g == cid)
        for p, g in zip(pred_labels, gt_labels)
        for cid in range(1, len(CLASSES) + 1)
    ]
    return float(np.mean(scores))


def split_image_class_id(s: str):
    """'img_00000.png_hex_nut' -> ('img_00000.png', 'hex_nut').

    Splitting on the last underscore breaks for hex_nut, ball_bearing and o_ring,
    so match against the known class names instead.
    """
    for c in CLASSES:
        if s.endswith("_" + c):
            return s[: -len(c) - 1], c
    raise ValueError(f"No known class suffix matched: {s}")
