import numpy as np
import pytest

from segparts.metrics import dice, mean_dice, rle_decode, rle_encode, split_image_class_id


def test_rle_is_column_major():
    m = np.zeros((4, 4), np.uint8)
    m[1, 0] = m[2, 0] = 1
    assert rle_encode(m) == "2 2"


def test_rle_round_trip():
    rng = np.random.default_rng(0)
    m = (rng.random((384, 384)) > 0.7).astype(np.uint8)
    assert np.array_equal(rle_decode(rle_encode(m)), m)


def test_rle_decode_empty():
    assert rle_decode("").sum() == 0


def test_dice_edge_cases():
    z = np.zeros((4, 4), bool)
    o = np.ones((4, 4), bool)
    assert dice(z, z) == 1.0
    assert dice(o, z) == 0.0
    assert dice(z, o) == 0.0
    assert dice(o, o) == 1.0


def test_mean_dice_perfect():
    lab = np.random.default_rng(1).integers(0, 7, (16, 16))
    assert mean_dice([lab], [lab]) == 1.0


@pytest.mark.parametrize("key,expected", [
    ("img_00000.png_hex_nut", ("img_00000.png", "hex_nut")),
    ("img_00000.png_washer", ("img_00000.png", "washer")),
    ("img_00012.png_ball_bearing", ("img_00012.png", "ball_bearing")),
    ("img_00012.png_o_ring", ("img_00012.png", "o_ring")),
])
def test_split_image_class_id(key, expected):
    assert split_image_class_id(key) == expected
