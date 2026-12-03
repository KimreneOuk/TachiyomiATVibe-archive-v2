"""Native-resolution 512x512 ROI-clustering inpainter for Hayai-Inpaint Nano ONNX."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class InpaintStats:
    """Timing and ROI statistics for one full-page inpaint pass."""

    name: str
    mask_source: str
    num_rois: int
    skipped_white_rois: int
    roi_latencies_ms: list[float]
    total_ms: float
    infer_ms: float
    white_fill_ms: float
    dilated_fg_pixels: int
    roi_boxes: list[tuple[int, int, int, int]]


def dilate_binary_mask(raw_mask_u8: np.ndarray, dilate_px: int) -> np.ndarray:
    """Dilate a 0/255 binary mask using an elliptical kernel, returning 0/1 uint8."""
    mask_01 = (raw_mask_u8 > 127).astype(np.uint8)
    if dilate_px > 0 and np.any(mask_01):
        kern = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)
        )
        mask_01 = cv2.dilate(mask_01, kern)
    return mask_01


def _fast_fill_white_components(
    rgb_u8: np.ndarray,
    mask_01: np.ndarray,
    feather_px: int = 1,
    luma_floor: float = 235.0,
    std_ceiling: float = 12.0,
    chroma_ceiling: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Fill mask components sitting inside uniform plain white bubbles directly.

    Returns (updated_rgb_u8, remaining_mask_01, skipped_count, elapsed_ms).
    """
    t0 = time.perf_counter()
    h, w = rgb_u8.shape[:2]
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_01, connectivity=8)
    if n_labels <= 1:
        return rgb_u8.copy(), mask_01.copy(), 0, 0.0

    canvas = rgb_u8.copy()
    remaining = mask_01.copy()
    skipped = 0
    ring_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for cid in range(1, n_labels):
        bx, by, bw, bh, area = (int(v) for v in stats[cid])
        if area < 4:
            continue
        x0, y0 = max(0, bx - 6), max(0, by - 6)
        x1, y1 = min(w, bx + bw + 6), min(h, by + bh + 6)
        local_comp = (labels[y0:y1, x0:x1] == cid).astype(np.uint8)
        local_all_mask = mask_01[y0:y1, x0:x1]
        ring = (cv2.dilate(local_comp, ring_kern) > 0) & (local_all_mask == 0)
        if int(np.count_nonzero(ring)) < 16:
            continue

        ring_rgb = canvas[y0:y1, x0:x1][ring]
        luma = (
            0.299 * ring_rgb[:, 0].astype(np.float32)
            + 0.587 * ring_rgb[:, 1].astype(np.float32)
            + 0.114 * ring_rgb[:, 2].astype(np.float32)
        )
        p5_luma = float(np.percentile(luma, 5))
        std_luma = float(np.std(luma))
        max_chroma = float(
            np.max(np.max(ring_rgb, axis=1).astype(np.int16) - np.min(ring_rgb, axis=1).astype(np.int16))
        )
        if p5_luma >= luma_floor and std_luma <= std_ceiling and max_chroma <= chroma_ceiling:
            fill_rgb = np.median(ring_rgb, axis=0).astype(np.uint8)
            patch = canvas[y0:y1, x0:x1]
            filled_patch = np.empty_like(patch)
            filled_patch[:, :] = fill_rgb
            if feather_px > 0:
                kf = 2 * feather_px + 1
                alpha = cv2.GaussianBlur(local_comp.astype(np.float32), (kf, kf), 0)
                alpha = np.where(local_comp > 0, np.clip(alpha * 1.5, 0.0, 1.0), 0.0)[..., None]
                blended = filled_patch.astype(np.float32) * alpha + patch.astype(np.float32) * (1.0 - alpha)
                canvas[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
            else:
                comp_bool = local_comp > 0
                patch[comp_bool] = fill_rgb
            remaining[y0:y1, x0:x1][local_comp > 0] = 0
            skipped += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return canvas, remaining, skipped, elapsed_ms


def cluster_mask_components(
    mask_01: np.ndarray, crop_size: int = 512, min_context: int = 72
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Group nearby mask components so each cluster fits in a 512x512 crop with >=min_context."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_01, connectivity=8)
    if n_labels <= 1:
        return []

    max_span = crop_size - 2 * min_context
    boxes: list[list[int]] = []
    comp_ids: list[list[int]] = []
    for cid in range(1, n_labels):
        x, y, w, h, area = (int(v) for v in stats[cid])
        if area < 4:
            continue
        boxes.append([x, y, x + w, y + h])
        comp_ids.append([cid])

    merged = True
    while merged:
        merged = False
        i = 0
        while i < len(boxes):
            j = i + 1
            while j < len(boxes):
                ux0 = min(boxes[i][0], boxes[j][0])
                uy0 = min(boxes[i][1], boxes[j][1])
                ux1 = max(boxes[i][2], boxes[j][2])
                uy1 = max(boxes[i][3], boxes[j][3])
                if (ux1 - ux0) <= max_span and (uy1 - uy0) <= max_span:
                    boxes[i] = [ux0, uy0, ux1, uy1]
                    comp_ids[i].extend(comp_ids[j])
                    boxes.pop(j)
                    comp_ids.pop(j)
                    merged = True
                else:
                    j += 1
            i += 1

    clusters: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for box, cids in zip(boxes, comp_ids):
        own = np.isin(labels, cids).astype(np.uint8)
        clusters.append(((box[0], box[1], box[2], box[3]), own))
    return clusters


class HayaiInpaintOnnxPy:
    """ONNXRuntime wrapper for JustANormalTinkerer/hayai-inpaint-nano."""

    def __init__(
        self,
        model_path: Path,
        crop_size: int = 512,
        intra_threads: int = 4,
        inter_threads: int = 1,
        device: str = "cpu",
        session: Any = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.crop_size = crop_size
        self.device = device
        self.intra_threads = intra_threads if intra_threads > 0 else min(4, os.cpu_count() or 4)
        self.inter_threads = inter_threads

        if session is not None:
            self.sess = session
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
            self.provider_label = self.sess.get_providers()[0]
            self.warmup(runs=1)

    def warmup(self, runs: int = 1) -> None:
        dummy_img = np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
        dummy_m = np.zeros((self.crop_size, self.crop_size), dtype=np.uint8)
        dummy_m[self.crop_size // 4 : self.crop_size // 2, self.crop_size // 4 : self.crop_size // 2] = 1
        for _ in range(runs):
            self.infer_crop(dummy_img, dummy_m)

    def infer_crop(self, rgb_u8: np.ndarray, hole_mask_01: np.ndarray) -> tuple[np.ndarray, float]:
        """Run one [1, 3, 512, 512] forward pass. Returns (rgb_u8_out, elapsed_ms)."""
        img_f = (rgb_u8.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None]
        hm_f = hole_mask_01.astype(np.float32)[None, None]

        t0 = time.perf_counter()
        out = self.sess.run(["rgb_comp"], {"img": img_f, "hole_mask": hm_f})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0

        out_u8 = np.clip(np.round(out.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        return out_u8, ms

    def inpaint_page(
        self,
        rgb_u8: np.ndarray,
        raw_mask_u8: np.ndarray,
        mask_source: str = "coverage",
        dilate_px: int = 2,
        feather_px: int = 1,
        min_context: int = 72,
        bw_snap: bool = True,
        skip_white_bubbles: bool = False,
    ) -> tuple[np.ndarray, InpaintStats]:
        """Run native-resolution 512x512 ROI-clustered inpainting on a full page."""
        h, w = rgb_u8.shape[:2]
        cs = self.crop_size
        t_total0 = time.perf_counter()

        dilated_mask_01 = dilate_binary_mask(raw_mask_u8, dilate_px)
        dilated_fg_pixels = int(np.count_nonzero(dilated_mask_01))
        if dilated_fg_pixels == 0:
            return rgb_u8.copy(), InpaintStats(
                name="Hayai-Inpaint Nano",
                mask_source=mask_source,
                num_rois=0,
                skipped_white_rois=0,
                roi_latencies_ms=[],
                total_ms=0.0,
                infer_ms=0.0,
                white_fill_ms=0.0,
                dilated_fg_pixels=0,
                roi_boxes=[],
            )

        work_rgb = rgb_u8.copy()
        active_mask_01 = dilated_mask_01
        skipped_white = 0
        white_fill_ms = 0.0
        if skip_white_bubbles:
            work_rgb, active_mask_01, skipped_white, white_fill_ms = _fast_fill_white_components(
                work_rgb, active_mask_01, feather_px=feather_px
            )

        if not np.any(active_mask_01):
            total_ms = (time.perf_counter() - t_total0) * 1000.0
            return work_rgb, InpaintStats(
                name="Hayai-Inpaint Nano",
                mask_source=mask_source,
                num_rois=0,
                skipped_white_rois=skipped_white,
                roi_latencies_ms=[],
                total_ms=total_ms,
                infer_ms=0.0,
                white_fill_ms=white_fill_ms,
                dilated_fg_pixels=dilated_fg_pixels,
                roi_boxes=[],
            )

        is_bw_page = bool(
            np.max(np.abs(rgb_u8[:, :, 0].astype(np.int16) - rgb_u8[:, :, 2].astype(np.int16))) <= 5
        )

        pad_b = max(0, cs - h)
        pad_r = max(0, cs - w)
        if pad_b > 0 or pad_r > 0:
            canvas = cv2.copyMakeBorder(work_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
            remaining_mask = cv2.copyMakeBorder(active_mask_01, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
        else:
            canvas = work_rgb
            remaining_mask = active_mask_01.copy()

        ch, cw = canvas.shape[:2]
        clusters = cluster_mask_components(remaining_mask, crop_size=cs, min_context=min_context)
        roi_latencies: list[float] = []
        roi_boxes: list[tuple[int, int, int, int]] = []
        max_span = cs - 2 * min_context

        for (bx0, by0, bx1, by1), own_mask in clusters:
            bw, bh = bx1 - bx0, by1 - by0
            cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2

            if bw <= max_span and bh <= max_span:
                x0 = int(np.clip(cx - cs // 2, 0, cw - cs))
                y0 = int(np.clip(cy - cs // 2, 0, ch - cs))
                x1, y1 = x0 + cs, y0 + cs
                crop_img = canvas[y0:y1, x0:x1]
                crop_ctx_mask = remaining_mask[y0:y1, x0:x1]
                crop_own_mask = own_mask[y0:y1, x0:x1]
                pred_crop, ms = self.infer_crop(crop_img, crop_ctx_mask)
            else:
                side = min(max(bw, bh) + 2 * min_context, max(ch, cw))
                x0 = int(np.clip(cx - side // 2, 0, max(0, cw - side)))
                y0 = int(np.clip(cy - side // 2, 0, max(0, ch - side)))
                x1, y1 = min(cw, x0 + side), min(ch, y0 + side)
                rh, rw = y1 - y0, x1 - x0
                crop_img = canvas[y0:y1, x0:x1]
                crop_ctx_mask = remaining_mask[y0:y1, x0:x1]
                crop_own_mask = own_mask[y0:y1, x0:x1]
                sq_img = cv2.resize(crop_img, (cs, cs), interpolation=cv2.INTER_AREA)
                sq_mask = cv2.resize(crop_ctx_mask, (cs, cs), interpolation=cv2.INTER_NEAREST)
                pred_sq, ms = self.infer_crop(sq_img, sq_mask)
                pred_crop = cv2.resize(pred_sq, (rw, rh), interpolation=cv2.INTER_LANCZOS4)

            roi_latencies.append(ms)
            roi_boxes.append((max(0, x0), max(0, y0), min(w, x1), min(h, y1)))

            if bw_snap and is_bw_page:
                gray = cv2.cvtColor(pred_crop, cv2.COLOR_RGB2GRAY)
                pred_crop = np.repeat(gray[..., None], 3, axis=2)

            if feather_px > 0:
                kf = 2 * feather_px + 1
                alpha = cv2.GaussianBlur(crop_own_mask.astype(np.float32), (kf, kf), 0)
                alpha = np.where(crop_own_mask > 0, np.clip(alpha * 1.5, 0.0, 1.0), 0.0)[..., None]
                blended = pred_crop.astype(np.float32) * alpha + crop_img.astype(np.float32) * (1.0 - alpha)
                canvas[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
            else:
                m3 = crop_own_mask[..., None].astype(bool)
                canvas[y0:y1, x0:x1] = np.where(m3, pred_crop, crop_img)

            remaining_mask[y0:y1, x0:x1] = remaining_mask[y0:y1, x0:x1] & (1 - crop_own_mask)

        out_rgb = canvas[:h, :w].copy()
        # Ensure unmasked pixels outside dilated_mask_01 stay 100% bit-exact.
        outside = dilated_mask_01 == 0
        out_rgb[outside] = rgb_u8[outside]

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return out_rgb, InpaintStats(
            name="Hayai-Inpaint Nano",
            mask_source=mask_source,
            num_rois=len(clusters),
            skipped_white_rois=skipped_white,
            roi_latencies_ms=roi_latencies,
            total_ms=total_ms,
            infer_ms=float(sum(roi_latencies)),
            white_fill_ms=white_fill_ms,
            dilated_fg_pixels=dilated_fg_pixels,
            roi_boxes=roi_boxes,
        )
