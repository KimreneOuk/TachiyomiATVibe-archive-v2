"""Renders: 300% nearest-neighbor crops, bounded coordinates, strips."""
import numpy as np
import pytest

from sandbox.frozen_store import Crop
from sandbox.render_crops import (CROP_ZOOM, STRIP_HEIGHT, encode_png,
                                  render_crop, render_crop_strip,
                                  render_full_strip)


def test_crop_is_exact_300_percent_nearest():
    scan = np.zeros((64, 80, 3), np.uint8)
    scan[20:30, 10:20] = (7, 8, 9)  # one colored patch inside the crop window
    crop = Crop(label="c", x=8, y=12, w=16, h=12)
    out = render_crop(scan, crop)
    assert out.shape == (12 * CROP_ZOOM, 16 * CROP_ZOOM, 3)
    block = out[(20 - 12) * 3:(30 - 12) * 3, (10 - 8) * 3:(20 - 8) * 3]
    assert np.all(block == (7, 8, 9))     # nearest-neighbor: solid block
    assert out[0, 0, 0] == 0              # no ringing outside the patch


def test_crop_out_of_bounds_refused():
    scan = np.zeros((32, 32, 3), np.uint8)
    with pytest.raises(ValueError, match="pages.json"):
        render_crop(scan, Crop(label="oob", x=24, y=24, w=16, h=16))


def test_crop_strip_contains_scan_plus_every_variant():
    scan = np.full((32, 32, 3), 200, np.uint8)
    variants = {f"V{i}": np.full((32, 32, 3), 100 + i, np.uint8) for i in range(7)}
    strip = render_crop_strip(scan, variants, Crop(label="c", x=0, y=0, w=8, h=8))
    assert strip.shape == (8 * CROP_ZOOM, 8 * CROP_ZOOM * 8, 3)


def test_full_strip_normalizes_height():
    scan = np.full((480, 300, 3), 200, np.uint8)
    variants = {f"V{i}": np.full((240, 150, 3), 100 + i, np.uint8) for i in range(7)}
    strip = render_full_strip(scan, variants)
    assert strip.shape[0] == STRIP_HEIGHT
    assert strip.shape[1] > 0


def test_encode_png_roundtrip():
    data = encode_png(np.zeros((4, 4, 3), np.uint8))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
