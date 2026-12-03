"""Distilled UNet-ResNet18 stroke-mask wrapper for cinderella233/comic-text-mask-distill."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def letterbox_square(rgb_u8: np.ndarray, size: int = 256) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Resize preserving aspect ratio and zero-pad into a (size, size, 3) uint8 canvas."""
    h, w = rgb_u8.shape[:2]
    scale = min(size / float(max(1, h)), size / float(max(1, w)))
    nh = max(1, min(size, int(round(h * scale))))
    nw = max(1, min(size, int(round(w * scale))))
    top = (size - nh) // 2
    left = (size - nw) // 2
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb_u8, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, (top, left, nh, nw)


def _pad_to_min_side(
    rgb_u8: np.ndarray, min_side: int = 32
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Symmetrically pad small crops to at least min_side using corner median paper."""
    h, w = rgb_u8.shape[:2]
    if h >= min_side and w >= min_side:
        return rgb_u8, (0, 0, h, w)
    pad_h = max(0, min_side - h)
    pad_w = max(0, min_side - w)
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    corners = np.stack((rgb_u8[0, 0], rgb_u8[0, -1], rgb_u8[-1, 0], rgb_u8[-1, -1]))
    bg = tuple(float(v) for v in np.median(corners, axis=0))
    padded = cv2.copyMakeBorder(
        rgb_u8, top, bottom, left, right, cv2.BORDER_CONSTANT, value=bg
    )
    return padded, (top, left, h, w)


def _tile_spans(length: int, tile_len: int, overlap: int) -> list[tuple[int, int]]:
    """Generate overlapping [start, end) spans covering [0, length)."""
    if length <= tile_len:
        return [(0, length)]
    step = max(1, tile_len - overlap)
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos + tile_len < length:
        spans.append((pos, pos + tile_len))
        pos += step
    spans.append((max(0, length - tile_len), length))
    return spans


class DistillTextMaskOnnxPy:
    """ONNXRuntime wrapper for cinderella233/comic-text-mask-distill (256x256 INT8 UNet-ResNet18)."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 256,
        intra_threads: int = 4,
        inter_threads: int = 1,
        device: str = "cpu",
        session: Any = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.device = device
        self.intra_threads = intra_threads if intra_threads > 0 else min(4, os.cpu_count() or 4)
        self.inter_threads = inter_threads

        if session is not None:
            self.sess = session
            self.input_name = "image"
            self.output_name = "mask"
            self.provider_label = "mock"
        else:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = self.inter_threads
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device == "cuda"
                else ["CPUExecutionProvider"]
            )
            self.sess = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=providers
            )
            self.input_name = self.sess.get_inputs()[0].name
            self.output_name = self.sess.get_outputs()[0].name
            self.provider_label = self.sess.get_providers()[0]
            self.warmup(runs=1)

    def warmup(self, runs: int = 1) -> None:
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.uint8)
        for _ in range(runs):
            self.sess.run([self.output_name], {self.input_name: dummy})

    def _infer_single(self, rgb_u8: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        h, w = rgb_u8.shape[:2]
        padded, (pt, pl, oh, ow) = _pad_to_min_side(rgb_u8, min_side=32)
        ph, pw = padded.shape[:2]
        canvas, (top, left, nh, nw) = letterbox_square(padded, size=self.input_size)
        inp = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.uint8)

        prob_canvas = self.sess.run([self.output_name], {self.input_name: inp})[0][0, 0]
        prob_content = prob_canvas[top : top + nh, left : left + nw]
        prob_padded = cv2.resize(prob_content.astype(np.float32), (pw, ph), interpolation=cv2.INTER_LINEAR)
        prob_orig = prob_padded[pt : pt + oh, pl : pl + ow]
        return (prob_orig >= threshold).astype(np.uint8) * 255

    def predict_crop(
        self,
        rgb_u8: np.ndarray,
        threshold: float = 0.5,
        split_aspect: float = 6.0,
    ) -> np.ndarray:
        """Predict a 0/255 uint8 stroke mask matching rgb_u8's height and width."""
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8 or not rgb_u8.size:
            raise ValueError("expected a nonempty HxWx3 uint8 RGB crop")

        h, w = rgb_u8.shape[:2]
        short_side = max(1, min(h, w))
        long_side = max(h, w)
        # Split extreme-aspect strips (>6:1) into overlapping windows so letterbox keeps stroke detail.
        if long_side / float(short_side) <= split_aspect:
            return self._infer_single(rgb_u8, threshold=threshold)

        tile_len = min(long_side, max(64, short_side * 4))
        overlap = max(16, tile_len // 4)
        out_mask = np.zeros((h, w), dtype=np.uint8)
        if w >= h:
            for x0, x1 in _tile_spans(w, tile_len, overlap):
                sub_mask = self._infer_single(rgb_u8[:, x0:x1], threshold=threshold)
                out_mask[:, x0:x1] = np.maximum(out_mask[:, x0:x1], sub_mask)
        else:
            for y0, y1 in _tile_spans(h, tile_len, overlap):
                sub_mask = self._infer_single(rgb_u8[y0:y1, :], threshold=threshold)
                out_mask[y0:y1, :] = np.maximum(out_mask[y0:y1, :], sub_mask)
        return out_mask


def expand_white_halo(
    rgb_u8: np.ndarray,
    mask_u8: np.ndarray,
    max_halo_px: int = 12,
    white_luma: float = 205.0,
    skip_uniform_white: bool = True,
) -> np.ndarray:
    """Grow a binary stroke mask across bounded white text outlines while blocking screentones."""
    seed = (mask_u8 > 0).astype(np.uint8)
    if max_halo_px <= 0 or not np.any(seed):
        return seed * 255

    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY) if rgb_u8.ndim == 3 else rgb_u8
    k3 = np.ones((3, 3), dtype=np.uint8)
    # 3x3 opening severs 1-2 px screentone gaps while preserving solid white font halos.
    clean_white = cv2.morphologyEx((gray >= white_luma).astype(np.uint8), cv2.MORPH_OPEN, k3)

    # Allow 1-px anti-aliased transition between dark glyph edge and solid white halo.
    bridge_k = 3 if max_halo_px == 1 else 5
    cur = np.maximum(seed, cv2.dilate(seed, np.ones((bridge_k, bridge_k), dtype=np.uint8)) & clean_white)
    domain = np.maximum(seed, clean_white)
    steps = max(0, max_halo_px - (1 if max_halo_px == 1 else 2))
    for _ in range(steps):
        nxt = cv2.dilate(cur, k3) & domain
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    cur = cv2.morphologyEx(cur, cv2.MORPH_CLOSE, k3)

    if skip_uniform_white:
        ring = (cv2.dilate(cur, np.ones((11, 11), dtype=np.uint8)) > 0) & (cur == 0)
        ring_vals = gray[ring]
        if ring_vals.size >= 16:
            clean_frac = float(np.mean(clean_white[ring]))
            if clean_frac >= 0.72 or (
                float(np.percentile(ring_vals, 20)) >= 225.0 and float(np.std(ring_vals)) <= 22.0
            ):
                return seed * 255

    return cur * 255

