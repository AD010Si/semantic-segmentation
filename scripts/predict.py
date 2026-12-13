"""Predict test masks with TTA + cleanup, validate and write submission.csv.

    python scripts/predict.py --data-dir data --weights outputs/unet_final.pt
"""
import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from segparts.config import Paths  # noqa: E402
from segparts.data import load_image  # noqa: E402
from segparts.inference import build_submission, clean_small_components, tta_predict, validate_submission  # noqa: E402
from segparts.model import UNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("SEGMENTATION_DATA_DIR", "data"))
    ap.add_argument("--weights", default="outputs/unet_final.pt")
    ap.add_argument("--out", default="outputs/submission.csv")
    args = ap.parse_args()

    paths = Paths(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    meta = pd.read_csv(paths.metadata)
    test_ids = sorted(meta[meta.split == "test"].id)

    preds = {}
    for img_id in test_ids:
        x = torch.from_numpy(load_image(f"{paths.test_img}/{img_id}")).permute(2, 0, 1)[None].to(device)
        pred = tta_predict(model, x).argmax(1)[0].cpu().numpy().astype("uint8")
        preds[img_id] = clean_small_components(pred)

    sub = build_submission(preds)
    validate_submission(sub, test_ids)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(sub)} rows, validated)")


if __name__ == "__main__":
    main()
