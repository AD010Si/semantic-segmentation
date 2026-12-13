"""Train the U-Net and save the best checkpoint.

    python scripts/train.py --data-dir data --epochs 25 --out outputs
"""
import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from segparts.config import Paths  # noqa: E402
from segparts.data import stratified_split  # noqa: E402
from segparts.train import train_unet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("SEGMENTATION_DATA_DIR", "data"))
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    torch.manual_seed(0)
    paths = Paths(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit_ids, val_ids = stratified_split(pd.read_csv(paths.metadata))
    print(f"device={device}  fit={len(fit_ids)}  val={len(val_ids)}")
    model, best = train_unet(paths, fit_ids, val_ids, device, args.epochs, args.batch_size, args.lr)
    os.makedirs(args.out, exist_ok=True)
    torch.save(model.state_dict(), f"{args.out}/unet_final.pt")
    print(f"best val mean Dice {best:.4f}  ->  {args.out}/unet_final.pt")


if __name__ == "__main__":
    main()
