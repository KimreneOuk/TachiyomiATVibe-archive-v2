"""Shared PNG codec for engines that work in BGR arrays."""
import cv2
import numpy as np


def encode_png_bgr(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()
