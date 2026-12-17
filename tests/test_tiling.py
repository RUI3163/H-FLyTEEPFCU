import numpy as np
import pytest
from vlnav.tiling import make_tiles


def test_tile_count_names_and_shapes():
    img = np.zeros((480, 640, 3), np.uint8)
    t = make_tiles(img, grid=2, frac=0.6)
    names = [n for n, _ in t]
    assert names == ["full", "t00", "t01", "t10", "t11", "band"]
    assert t[0][1].shape == img.shape
    assert t[1][1].shape == (288, 384, 3)
    assert t[5][1].shape == (240, 384, 3)


def test_tiles_overlap_and_cover_frame_corners():
    img = np.arange(100 * 100, dtype=np.uint32).reshape(100, 100)
    t = dict(make_tiles(img, grid=2, frac=0.6, road_band=False))
    assert t["t00"][0, 0] == img[0, 0] and t["t11"][-1, -1] == img[-1, -1]     # corners covered
    assert t["t00"].shape[1] + t["t01"].shape[1] > 100                          # tiles overlap horizontally


def test_bad_params_rejected():
    img = np.zeros((10, 10, 3), np.uint8)
    with pytest.raises(ValueError):
        make_tiles(img, frac=0.05)
    with pytest.raises(ValueError):
        make_tiles(None)
