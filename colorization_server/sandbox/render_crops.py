"""Report renders: full-page variant strips and 300% nearest-neighbor crops.

Crops come only from pages.json coordinates; anything outside the page
bounds is an error. Zoom is nearest-neighbor so the reader sees true
pixels, no smoothing.
"""
from __future__ import annotations

import cv2
import numpy as np

from sandbox.frozen_store import Crop

STRIP_HEIGHT = 480   # full pages are height-normalized for side-by-side viewing
CROP_ZOOM = 3        # the requested 300%


def _resize_h(bgr: np.ndarray, target_h: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if h == target_h:
        return bgr
    scale = target_h / h
    return cv2.resize(bgr, (max(1, round(w * scale)), target_h),
                      interpolation=cv2.INTER_AREA)


def render_crop(scan_bgr: np.ndarray, crop: Crop, zoom: int = CROP_ZOOM) -> np.ndarray:
    h, w = scan_bgr.shape[:2]
    x2, y2 = crop.x + crop.w, crop.y + crop.h
    if x2 > w or y2 > h:
        raise ValueError(
            f"crop {crop.label!r} ({crop.x},{crop.y},{crop.w}x{crop.h}) "
            f"exceeds page {w}x{h} — coordinates must come from pages.json within bounds")
    patch = scan_bgr[crop.y:y2, crop.x:x2]
    return cv2.resize(patch, (crop.w * zoom, crop.h * zoom),
                      interpolation=cv2.INTER_NEAREST)


def render_crop_strip(scan_bgr: np.ndarray, variants: dict[str, np.ndarray],
                      crop: Crop, zoom: int = CROP_ZOOM) -> np.ndarray:
    """One crop from the scan + the same crop from every variant, left to
    right, 300% nearest-neighbor."""
    tiles = [render_crop(scan_bgr, crop, zoom)]
    for vid in sorted(variants):
        tiles.append(render_crop(variants[vid], crop, zoom))
    return np.hstack(tiles)


def render_full_strip(scan_bgr: np.ndarray, variants: dict[str, np.ndarray],
                      target_h: int = STRIP_HEIGHT) -> np.ndarray:
    """Scan + every variant side by side, height-normalized."""
    tiles = [_resize_h(scan_bgr, target_h)]
    for vid in sorted(variants):
        tiles.append(_resize_h(variants[vid], target_h))
    return np.hstack(tiles)


def encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()
