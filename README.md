# Semantic Segmentation of Mechanical Parts (U-Net, PyTorch)

![tests](https://github.com/AD010Si/semantic-segmentation/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

Pixel-level segmentation of six kinds of mechanical parts in cluttered 384×384 RGB photos. A from-scratch U-Net reaches **0.974 mean Dice** on a held-out split. The model can be exported to ONNX for deployment.

<p align="center"><img src="results/validation_prediction.png" width="900" alt="Validation image, ground-truth mask and model prediction side by side"></p>

*Held-out validation image (left), ground truth (middle), prediction after TTA and cleanup (right).*

## Results

| Pipeline | Validation mean Dice |
|---|---:|
| U-Net | **0.9721** |
| U-Net + 6-view TTA + connected-component cleanup | **0.9740** |

Held-out set: **301 of the 2,000** labelled images, stratified by background material and clutter. Metric: mean Dice over every (image, class) pair, as defined by the competition.

## Problem

Each image contains several parts on varied backgrounds. Every pixel is one of 7 classes: background, `hex_nut`, `washer`, `bolt`, `ball_bearing`, `spring`, `o_ring`. Thin structures such as spring coils and o-ring rims are the hard cases.

## Approach

| Step | What & why |
|---|---|
| **Data checks** | Verified the column-major RLE convention with a round-trip test. Parsed `ImageId_ClassId` keys against known class names, since `hex_nut`, `ball_bearing` and `o_ring` break a naive split on the last `_`. Confirmed PNG masks match masks rebuilt from the CSV. |
| **Split** | 1,699 train / 301 validation, stratified by background material × number of parts. |
| **Augmentation** | Synchronized random horizontal/vertical flips and 90° rotations of image and mask. |
| **Model** | U-Net written from scratch: 4 encoder stages, bottleneck, 4 decoder stages, skip connections; **7.8 M parameters**. |
| **Loss** | 50/50 Cross-Entropy + Soft Dice: Dice directly rewards overlap on small and thin classes. |
| **Training** | 25 epochs, batch 16, Adam (lr 1e-3), cosine annealing, best epoch kept by validation Dice. |
| **TTA** | Average softmax over 6 views (identity, 2 flips, 3 rotations), mapped back to the original orientation. |
| **Post-processing** | Remove connected blobs under 15 px per class to suppress specks. |
| **Submission** | Column-major RLE, validated for key order, run bounds, overlap and round-trip. |

## Deployment: ONNX export and latency

`scripts/export_onnx.py` exports the network to ONNX (dynamic batch) and asserts the ONNX Runtime output matches PyTorch. `scripts/benchmark.py` measures latency. Latency depends only on the architecture, not on the trained weights, so the benchmark runs without the dataset.

Measured on a laptop CPU (Intel Core i3-6006U, 4 threads, 384×384 input, median of 15 runs):

| Runtime | Single view (ms) | FPS | 6-view TTA (ms) |
|---|---:|---:|---:|
| PyTorch (eager) | 677 | 1.5 | 4,335 |
| ONNX Runtime | 518 | 1.9 | 3,131 |

ONNX Runtime is about **1.3× faster** than eager PyTorch on the same CPU. TTA costs roughly 6× the single-view time, so it suits offline scoring rather than real-time use. A GPU and TensorRT FP16/INT8 build is the next step for real-time edge inference (see *Next steps*).

## Repository structure

```text
semantic-segmentation/
├── semantic_segmentation.ipynb   # full narrative with outputs from the original Kaggle GPU run
├── src/segparts/
│   ├── config.py      # classes, image size, dataset paths
│   ├── metrics.py     # mean Dice, column-major RLE, ImageId_ClassId parsing
│   ├── data.py        # Dataset, stratified split, augmentation
│   ├── model.py       # U-Net
│   ├── losses.py      # CE + soft Dice
│   ├── train.py       # training loop, validation
│   └── inference.py   # TTA, blob cleanup, submission writing + validation
├── scripts/
│   ├── train.py        # train and save the best checkpoint
│   ├── predict.py      # TTA inference -> validated submission.csv
│   ├── export_onnx.py  # ONNX export + PyTorch/ONNX parity check
│   └── benchmark.py    # PyTorch vs ONNX Runtime latency
├── tests/              # RLE, metric, model, TTA, cleanup, submission, ONNX parity (run in CI)
└── results/validation_prediction.png
```

## Quick start

```bash
git clone https://github.com/AD010Si/semantic-segmentation && cd semantic-segmentation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pytest

pytest -q                                          # no data or GPU needed
python scripts/benchmark.py --threads 4            # latency, no data needed

# with the competition data in data/ (layout below)
python scripts/train.py --data-dir data --epochs 25
python scripts/predict.py --data-dir data --weights outputs/unet_final.pt
python scripts/export_onnx.py --weights outputs/unet_final.pt --out outputs/unet.onnx
```

### Dataset layout

The competition dataset is **not included**. Put it in `data/` or set `SEGMENTATION_DATA_DIR`:

```text
data/
├── metadata.csv
├── train/
│   ├── train.csv
│   ├── images/
│   └── masks/
└── test/
    └── images/
```

Trained weights are not committed (generated artefact). The notebook keeps the outputs of the original GPU run on Kaggle, so its printed paths start with `/kaggle/`.

## Limitations

- Single train/validation split and a single seed. Differences of about 0.001 Dice are within run-to-run noise.
- The best epoch is chosen on the same validation set that is reported, which makes the scores slightly optimistic.
- The latency figures are CPU-only. GPU and TensorRT numbers have not been measured yet.

## Next steps

- TensorRT FP16/INT8 engine on a GPU / NVIDIA Jetson, reporting accuracy vs speed.
- A lighter encoder (e.g. MobileNet or `base=16`) to trade Dice for real-time FPS.
- K-fold training to get a variance estimate on the Dice score.

## License

MIT, see [LICENSE](LICENSE).
