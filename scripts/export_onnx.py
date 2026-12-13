"""Export the U-Net to ONNX and check it matches PyTorch.

    python scripts/export_onnx.py --weights outputs/unet_final.pt --out outputs/unet.onnx
Without --weights the untrained architecture is exported (useful for latency tests).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from segparts.config import SIZE  # noqa: E402
from segparts.model import UNet  # noqa: E402


def export(model, out_path, size=SIZE, opset=17):
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(model, dummy, out_path, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset,
                      dynamo=False)
    return dummy


def check_parity(model, onnx_path, x, atol=1e-3):
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"image": x.numpy()})[0]
    err = float(np.abs(ref - got).max())
    assert err < atol, f"ONNX output differs from PyTorch by {err}"
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--out", default="outputs/unet.onnx")
    args = ap.parse_args()
    model = UNet()
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    x = export(model, args.out)
    err = check_parity(model, args.out, x)
    print(f"exported {args.out}  ({os.path.getsize(args.out) / 1e6:.1f} MB), max |PyTorch - ONNX| = {err:.2e}")


if __name__ == "__main__":
    main()
