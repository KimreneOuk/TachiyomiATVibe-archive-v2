"""Shared image ops for engines that work in BGR arrays."""
import cv2
import numpy as np


def decode_bgr(image_bytes: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("image could not be decoded")
    return bgr


def encode_png_bgr(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


def scale_chroma(bgr: np.ndarray, keep) -> np.ndarray:
    """Scale a/b chroma in LAB by ``keep``: a float, or an H×W map of them."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 1] = 128.0 + (lab[:, :, 1] - 128.0) * keep
    lab[:, :, 2] = 128.0 + (lab[:, :, 2] - 128.0) * keep
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
