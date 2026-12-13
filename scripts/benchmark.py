"""Measure inference latency: PyTorch vs ONNX Runtime, with and without 6-view TTA.

    python scripts/benchmark.py --threads 4
Latency does not depend on the trained weights, so this runs without the dataset.
"""
import argparse
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from export_onnx import export  # noqa: E402
from segparts.config import SIZE  # noqa: E402
from segparts.model import UNet, count_parameters  # noqa: E402


def time_fn(fn, warmup=3, runs=20):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    return statistics.median(t)


def main():
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--onnx", default="outputs/unet_bench.onnx")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model = UNet().eval()
    os.makedirs(os.path.dirname(args.onnx) or ".", exist_ok=True)
    export(model, args.onnx)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])

    x1 = torch.randn(1, 3, SIZE, SIZE)
    x6 = torch.randn(6, 3, SIZE, SIZE)  # TTA = 6 views, run as one batch
    with torch.no_grad():
        pt1 = time_fn(lambda: model(x1), runs=args.runs)
        pt6 = time_fn(lambda: model(x6), runs=args.runs)
    ox1 = time_fn(lambda: sess.run(None, {"image": x1.numpy()}), runs=args.runs)
    ox6 = time_fn(lambda: sess.run(None, {"image": x6.numpy()}), runs=args.runs)

    cpu = platform.processor() or platform.machine()
    print(f"U-Net params: {count_parameters(model) / 1e6:.2f} M   input 1x3x{SIZE}x{SIZE}   CPU: {cpu}, {args.threads} threads")
    print("| Runtime | Single view (ms) | FPS | 6-view TTA (ms) |")
    print("|---|---:|---:|---:|")
    for name, a, b in (("PyTorch (eager)", pt1, pt6), ("ONNX Runtime", ox1, ox6)):
        print(f"| {name} | {a:.1f} | {1000 / a:.1f} | {b:.1f} |")


if __name__ == "__main__":
    main()
