import numpy as np
import pytest
import torch

from segparts.config import N_CLASSES
from segparts.data import augment
from segparts.inference import build_submission, clean_small_components, tta_predict, validate_submission
from segparts.losses import combined_loss
from segparts.model import UNet


def test_unet_output_shape():
    out = UNet(base=8)(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, N_CLASSES, 64, 64)


def test_loss_is_finite_and_backprops():
    model = UNet(base=8)
    loss = combined_loss(model(torch.randn(2, 3, 32, 32)), torch.randint(0, N_CLASSES, (2, 32, 32)))
    loss.backward()
    assert torch.isfinite(loss)


def test_tta_returns_probabilities():
    probs = tta_predict(UNet(base=8), torch.randn(1, 3, 32, 32))
    assert probs.shape == (1, N_CLASSES, 32, 32)
    assert torch.allclose(probs.sum(1), torch.ones(1, 32, 32), atol=1e-5)


def test_augment_keeps_image_and_mask_aligned():
    img = np.random.rand(8, 8, 3).astype(np.float32)
    lab = (img[..., 0] > 0.5).astype(np.int64)
    a_img, a_lab = augment(img, lab, rng=np.random.RandomState(3))
    assert np.array_equal((a_img[..., 0] > 0.5).astype(np.int64), a_lab)


def test_clean_small_components_removes_specks_only():
    lab = np.zeros((40, 40), np.uint8)
    lab[2:4, 2:4] = 1      # 4 px speck -> removed
    lab[10:20, 10:20] = 2  # 100 px part -> kept
    out = clean_small_components(lab)
    assert out[2:4, 2:4].sum() == 0
    assert (out[10:20, 10:20] == 2).all()


def test_submission_round_trip():
    lab = np.zeros((384, 384), np.uint8)
    lab[50:80, 60:90] = 1
    lab[200:220, 10:40] = 5
    sub = build_submission({"img_00001.png": lab})
    validate_submission(sub, ["img_00001.png"])
    assert len(sub) == 6


def test_onnx_export_matches_pytorch(tmp_path):
    pytest.importorskip("onnxruntime")
    from export_onnx import check_parity, export

    model = UNet(base=8).eval()
    path = str(tmp_path / "unet.onnx")
    x = export(model, path, size=64)
    assert check_parity(model, path, x) < 1e-3
