"""Existing pipeline adapters for box JSON loading and optional ONNX baselines.

Mirrors the coordinate, padding, and mask conventions used by:
- OnnxPageTextDetector.kt (detector-v4-s_int8.onnx)
- PaddleOcrV6DetEngine.kt + NeuralInpaintingRegionRouter.kt + BubbleMaskBuilder.kt
- OnnxBubbleSegmenter.kt + NeuralInpaintingBubbleStage.kt
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from hayai_inpaint import (
    InpaintStats,
    _fast_fill_white_components,
    cluster_mask_components,
    dilate_binary_mask,
)

LOGGER = logging.getLogger("birefnet_eval")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Constants mirrored from OnnxPageTextDetector.kt
DETECTOR_CONFIDENCE_THRESHOLD = 0.45
DETECTOR_DEDUP_IOU = 0.75
DETECTOR_DEDUP_CONTAINMENT = 0.88
DETECTOR_DEDUP_CENTER = 0.12
DETECTOR_DEDUP_SIZE = 0.18

# Constants mirrored from NeuralInpaintingCoordinator.kt & NeuralInpaintingRegionRouter.kt
PADDLE_CROP_PAD = 12
PADDLE_THRESH = 0.15
PADDLE_BOX_THRESH = 0.24
PADDLE_UNCLIP_RATIO = 1.6
FREE_TEXT_PAD = 2
FREE_TEXT_DILATE_RADIUS = 3
BUBBLE_SEG_EROSION_RADIUS = 5


@dataclass(frozen=True)
class PageBoxes:
    """Normalized box annotations and optional baseline mask path for one page."""

    boxes: list[tuple[int, int, int, int]]
    labels: list[int | None]
    baseline_mask_path: Path | None = None


def _parse_box_entry(item: Any) -> tuple[tuple[int, int, int, int], int | None]:
    if isinstance(item, dict):
        raw = item.get("bbox") or item.get("box")
        label = item.get("label")
    else:
        raw = item
        label = None
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        raise ValueError(f"Expected [x1, y1, x2, y2] box, got {item!r}")
    x1, y1, x2, y2 = (int(round(float(raw[i]))) for i in range(4))
    return (x1, y1, x2, y2), (int(label) if label is not None else None)


def load_boxes_json(boxes_json_path: Path) -> dict[str, PageBoxes]:
    """Load exported page boxes from JSON.

    Supports:
    - List of entries: [{"page": "01.png", "boxes": [[x1, y1, x2, y2], ...]}]
    - Optional per-entry "labels" ([0, 1, 2, ...]) and "baseline_mask" path.
    - Dict keyed by page name: {"01.png": [[x1, y1, x2, y2], ...]}.
    """
    payload = json.loads(boxes_json_path.read_text(encoding="utf-8"))
    mapping: dict[str, PageBoxes] = {}

    if isinstance(payload, dict):
        entries = [
            {"page": k, **(v if isinstance(v, dict) else {"boxes": v})}
            for k, v in payload.items()
        ]
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError(f"Unsupported boxes JSON root type: {type(payload).__name__}")

    for entry in entries:
        if not isinstance(entry, dict) or "page" not in entry:
            raise ValueError(f"Each entry in {boxes_json_path} must be an object with 'page'")
        page_key = str(entry["page"])
        raw_boxes = entry.get("boxes", [])
        raw_labels = entry.get("labels")
        parsed_boxes: list[tuple[int, int, int, int]] = []
        parsed_labels: list[int | None] = []
        for idx, raw_item in enumerate(raw_boxes):
            box, item_label = _parse_box_entry(raw_item)
            if item_label is None and isinstance(raw_labels, list) and idx < len(raw_labels):
                item_label = int(raw_labels[idx]) if raw_labels[idx] is not None else None
            parsed_boxes.append(box)
            parsed_labels.append(item_label)

        baseline_raw = entry.get("baseline_mask")
        baseline_path = Path(baseline_raw) if baseline_raw else None
        if baseline_path is not None and not baseline_path.is_absolute():
            baseline_path = (boxes_json_path.parent / baseline_path).resolve()

        mapping[page_key] = PageBoxes(
            boxes=parsed_boxes,
            labels=parsed_labels,
            baseline_mask_path=baseline_path,
        )
    return mapping


def match_page_boxes(image_path: Path, boxes_map: dict[str, PageBoxes]) -> PageBoxes | None:
    """Match an image path against keys in boxes_map."""
    candidates = [
        str(image_path),
        str(image_path.resolve()),
        image_path.as_posix(),
        image_path.name,
        image_path.stem,
    ]
    for key in candidates:
        if key in boxes_map:
            return boxes_map[key]

    norm_map = {Path(k).name: v for k, v in boxes_map.items()}
    if image_path.name in norm_map:
        return norm_map[image_path.name]
    stem_map = {Path(k).stem: v for k, v in boxes_map.items()}
    if image_path.stem in stem_map:
        return stem_map[image_path.stem]
    return boxes_map.get("*")


def resolve_baseline_mask(
    image_path: Path,
    page_boxes: PageBoxes | None,
    baseline_arg: Path | None,
) -> np.ndarray | None:
    """Load an existing binary mask PNG (0/255) if provided for this page."""
    mask_path: Path | None = None
    if page_boxes and page_boxes.baseline_mask_path and page_boxes.baseline_mask_path.exists():
        mask_path = page_boxes.baseline_mask_path
    elif baseline_arg is not None:
        if baseline_arg.is_file():
            mask_path = baseline_arg
        elif baseline_arg.is_dir():
            for candidate_name in (
                image_path.name,
                f"{image_path.stem}.png",
                f"{image_path.stem}_mask.png",
            ):
                candidate = baseline_arg / candidate_name
                if candidate.is_file():
                    mask_path = candidate
                    break

    if mask_path is None:
        return None
    raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        LOGGER.warning("Could not read baseline mask at %s", mask_path)
        return None
    return (raw > 127).astype(np.uint8) * 255


def _bbox_area(box: tuple[int, int, int, int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return 0 if (ix2 <= ix1 or iy2 <= iy1) else (ix2 - ix1) * (iy2 - iy1)


def _is_geometric_duplicate(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> bool:
    inter = _intersection_area(a, b)
    a_area = _bbox_area(a)
    b_area = _bbox_area(b)
    union = a_area + b_area - inter
    if union > 0 and (inter / union) > DETECTOR_DEDUP_IOU:
        return True
    min_area = min(a_area, b_area)
    if min_area > 0 and (inter / min_area) > DETECTOR_DEDUP_CONTAINMENT:
        return True

    aw, ah = max(1, a[2] - a[0]), max(1, a[3] - a[1])
    bw, bh = max(1, b[2] - b[0]), max(1, b[3] - b[1])
    center_dx = abs((a[0] + a[2]) - (b[0] + b[2])) / 2.0
    center_dy = abs((a[1] + a[3]) - (b[1] + b[3])) / 2.0
    return (
        center_dx <= DETECTOR_DEDUP_CENTER * min(aw, bw)
        and center_dy <= DETECTOR_DEDUP_CENTER * min(ah, bh)
        and abs(aw - bw) <= DETECTOR_DEDUP_SIZE * max(aw, bw)
        and abs(ah - bh) <= DETECTOR_DEDUP_SIZE * max(ah, bh)
    )


class OnnxPageTextDetectorPy:
    """Python ONNX wrapper mirroring OnnxPageTextDetector.kt (detector-v4-s_int8.onnx)."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )

    def detect(self, rgb: np.ndarray, include_bubbles: bool = False) -> PageBoxes:
        h, w = rgb.shape[:2]
        resized = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR)
        img_tensor = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]
        sizes_tensor = np.array([[w, h]], dtype=np.int64)

        labels_out, boxes_out, scores_out = self.session.run(
            None, {"images": img_tensor, "orig_target_sizes": sizes_tensor}
        )
        labels_arr = labels_out[0]
        boxes_arr = boxes_out[0]
        scores_arr = scores_out[0]

        kept: list[tuple[tuple[int, int, int, int], int, float]] = []
        for lbl, box, score in zip(labels_arr, boxes_arr, scores_arr):
            if np.isnan(score) or float(score) < DETECTOR_CONFIDENCE_THRESHOLD:
                continue
            x1 = max(0, min(w, int(box[0])))
            y1 = max(0, min(h, int(box[1])))
            x2 = max(0, min(w, int(box[2])))
            y2 = max(0, min(h, int(box[3])))
            if x2 > x1 and y2 > y1:
                kept.append(((x1, y1, x2, y2), int(lbl), float(score)))

        # Geometric dedup for text labels {1, 2}, matching OnnxPageTextDetector.deduplicateLabels.
        deduped: list[tuple[tuple[int, int, int, int], int, float]] = []
        removed_ids: set[int] = set()
        for target_label in (1, 2):
            candidates = sorted(
                [(i, item) for i, item in enumerate(kept) if item[1] == target_label],
                key=lambda pair: pair[1][2],
                reverse=True,
            )
            accepted: list[tuple[int, int, int, int]] = []
            for idx, (box, _, _) in candidates:
                if any(_is_geometric_duplicate(box, acc) for acc in accepted):
                    removed_ids.add(idx)
                else:
                    accepted.append(box)

        for idx, item in enumerate(kept):
            if idx in removed_ids:
                continue
            if include_bubbles or item[1] in (1, 2):
                deduped.append(item)

        return PageBoxes(
            boxes=[item[0] for item in deduped],
            labels=[item[1] for item in deduped],
        )


def _disk_kernel(radius: int) -> np.ndarray:
    size = 2 * radius + 1
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy <= radius * radius).astype(np.uint8)


def _build_fixed_pill_mask(
    boxes: list[tuple[int, int, int, int]],
    width: int,
    height: int,
    pad: int = FREE_TEXT_PAD,
    dilate_radius: int = FREE_TEXT_DILATE_RADIUS,
) -> np.ndarray:
    """Mirror BubbleMaskBuilder.buildRectMask / buildFixedPillMask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        px1 = max(0, min(width, x1 - pad))
        py1 = max(0, min(height, y1 - pad))
        px2 = max(0, min(width, x2 + pad))
        py2 = max(0, min(height, y2 + pad))
        if px2 > px1 and py2 > py1:
            mask[py1:py2, px1:px2] = 255
    if dilate_radius > 0 and np.any(mask):
        mask = cv2.dilate(mask, _disk_kernel(dilate_radius))
    return mask


class PaddleDetMaskGeneratorPy:
    """Mirror of PaddleOcrV6DetEngine + NeuralInpaintingRegionRouter free-text mask."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort
        import pyclipper  # noqa: F401 - validate dependency early

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _detect_crop_lines(self, crop_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        import pyclipper

        h, w = crop_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return []
        max_dim, min_dim = max(h, w), min(h, w)
        if min_dim > 0 and max_dim / min_dim > 2:
            ratio = min(1.0, (0.75 * 960.0 * 960.0 / (h * w)) ** 0.5)
        else:
            ratio = 960.0 / max(1.0, float(max_dim))
        rh = max(32, int(round(h * ratio / 32.0) * 32))
        rw = max(32, int(round(w * ratio / 32.0) * 32))

        inp = cv2.resize(crop_bgr, (rw, rh)).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = ((inp - mean) / std).transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        pred_map = self.session.run(None, {self.input_name: tensor})[0][0, 0]

        contours, _ = cv2.findContours(
            ((pred_map > PADDLE_THRESH) * 255).astype(np.uint8),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        lines: list[tuple[int, int, int, int]] = []
        mh, mw = pred_map.shape[:2]
        for cnt in contours:
            pts = cnt.squeeze(1)
            if pts.ndim != 2 or pts.shape[0] < 4:
                continue
            b = pts.astype(np.int32)
            xmin, xmax = int(np.clip(b[:, 0].min(), 0, mw - 1)), int(np.clip(b[:, 0].max(), 0, mw - 1))
            ymin, ymax = int(np.clip(b[:, 1].min(), 0, mh - 1)), int(np.clip(b[:, 1].max(), 0, mh - 1))
            score_mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
            b_rel = b.copy()
            b_rel[:, 0] -= xmin
            b_rel[:, 1] -= ymin
            cv2.fillPoly(score_mask, [b_rel.reshape(-1, 2)], 1)
            if float(cv2.mean(pred_map[ymin : ymax + 1, xmin : xmax + 1], score_mask)[0]) < PADDLE_BOX_THRESH:
                continue

            x_coords, y_coords = pts[:, 0], pts[:, 1]
            area = 0.5 * abs(np.dot(x_coords, np.roll(y_coords, -1)) - np.dot(y_coords, np.roll(x_coords, -1)))
            perim = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
            if area <= 0 or perim <= 0:
                continue
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(pts.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            paths = offset.Execute(area * PADDLE_UNCLIP_RATIO / perim)
            if len(paths) != 1:
                continue
            unclipped = np.asarray(paths[0], dtype=np.float32)
            rect = cv2.minAreaRect(unclipped)
            _, (bw, bh), _ = rect
            if min(bw, bh) < 3:
                continue
            box_pts = cv2.boxPoints(rect).astype(np.float32)
            box_pts[:, 0] = np.clip(np.round(box_pts[:, 0] / rw * w), 0, w)
            box_pts[:, 1] = np.clip(np.round(box_pts[:, 1] / rh * h), 0, h)
            lx1, ly1 = int(np.floor(box_pts[:, 0].min())), int(np.floor(box_pts[:, 1].min()))
            lx2, ly2 = int(np.ceil(box_pts[:, 0].max())), int(np.ceil(box_pts[:, 1].max()))
            if lx2 > lx1 and ly2 > ly1:
                lines.append((lx1, ly1, lx2, ly2))
        return lines

    def build_mask(
        self, rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]
    ) -> np.ndarray:
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        all_lines: list[tuple[int, int, int, int]] = []
        for x1, y1, x2, y2 in boxes:
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0 or (bw > 400 and bh > 400):
                continue
            cx1 = max(0, x1 - PADDLE_CROP_PAD)
            cy1 = max(0, y1 - PADDLE_CROP_PAD)
            cx2 = min(w, x2 + PADDLE_CROP_PAD)
            cy2 = min(h, y2 + PADDLE_CROP_PAD)
            crop = bgr[cy1:cy2, cx1:cx2]
            lines = self._detect_crop_lines(crop)
            if lines:
                for lx1, ly1, lx2, ly2 in lines:
                    px1, py1 = max(0, cx1 + lx1), max(0, cy1 + ly1)
                    px2, py2 = min(w, cx1 + lx2), min(h, cy1 + ly2)
                    if px2 > px1 and py2 > py1:
                        all_lines.append((px1, py1, px2, py2))
            elif bw <= 300 and bh <= 300 and (bw * bh <= int(w * h * 0.04)):
                all_lines.append((x1, y1, x2, y2))

        return _build_fixed_pill_mask(all_lines, w, h)


class BubbleSegmenterMaskPy:
    """Mirror of OnnxBubbleSegmenter + NeuralInpaintingBubbleStage eroded mask."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def build_mask(self, rgb: np.ndarray, conf_thresh: float = 0.35, nms_thresh: float = 0.5) -> np.ndarray:
        h, w = rgb.shape[:2]
        scale = min(640.0 / w, 640.0 / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (640 - nw) // 2, (640 - nh) // 2
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        letterboxed = np.full((640, 640, 3), 114, dtype=np.uint8)
        letterboxed[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(bgr, (nw, nh))
        inp = (letterboxed.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]

        out0, out1 = self.session.run(None, {self.input_name: inp})
        preds = out0[0].T
        protos = out1[0]

        boxes, scores, coefs_list = [], [], []
        for i in range(preds.shape[0]):
            score = float(preds[i, 4])
            if score >= conf_thresh:
                cx, cy, bw, bh = preds[i, :4]
                boxes.append([int(round(cx - bw / 2)), int(round(cy - bh / 2)), int(round(bw)), int(round(bh))])
                scores.append(score)
                coefs_list.append(preds[i, 5:37])

        page_mask = np.zeros((h, w), dtype=np.uint8)
        if not boxes:
            return page_mask

        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, nms_thresh)
        if len(indices) == 0:
            return page_mask
        for idx in indices.flatten():
            bx, by, bw, bh = boxes[idx]
            mask_160 = (coefs_list[idx] @ protos.reshape(32, -1)).reshape(160, 160)
            mask_sig = 1.0 / (1.0 + np.exp(-mask_160))
            mask_640 = cv2.resize(mask_sig, (640, 640), interpolation=cv2.INTER_LINEAR)
            # Zero out detections outside bbox in 640 space before cropping
            rx1, ry1 = max(0, bx), max(0, by)
            rx2, ry2 = min(640, bx + bw), min(640, by + bh)
            clipped = np.zeros_like(mask_640)
            if rx2 > rx1 and ry2 > ry1:
                clipped[ry1:ry2, rx1:rx2] = mask_640[ry1:ry2, rx1:rx2]
            mask_crop = clipped[pad_y : pad_y + nh, pad_x : pad_x + nw]
            mask_full = cv2.resize(mask_crop, (w, h), interpolation=cv2.INTER_LINEAR)
            page_mask = np.maximum(page_mask, ((mask_full > 0.5).astype(np.uint8) * 255))

        if np.any(page_mask):
            page_mask = cv2.erode(page_mask, _disk_kernel(BUBBLE_SEG_EROSION_RADIUS))
        return page_mask


class AotOnnxInpainterPy:
    """Optional desktop AOT-GAN (ogkalu/aot-inpainting) preview runner for generated masks."""

    def __init__(self, model_path: Path, device: str = "cpu") -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=providers
        )

    def _infer_patch(self, img_rgb: np.ndarray, mask_01: np.ndarray, max_dim: int = 768) -> tuple[np.ndarray, float]:
        ch, cw = img_rgb.shape[:2]
        if max(cw, ch) > max_dim:
            scale = max_dim / float(max(cw, ch))
            sw = max(8, int(cw * scale))
            sh = max(8, int(ch * scale))
            inf_w = sw + (8 - sw % 8) % 8
            inf_h = sh + (8 - sh % 8) % 8
            img_in = cv2.resize(img_rgb, (inf_w, inf_h), interpolation=cv2.INTER_LINEAR)
            msk_in = cv2.resize(mask_01, (inf_w, inf_h), interpolation=cv2.INTER_NEAREST)
        else:
            pad_w = (8 - cw % 8) % 8
            pad_h = (8 - ch % 8) % 8
            img_in = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            msk_in = cv2.copyMakeBorder(mask_01, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

        msk_bin = (msk_in > 0).astype(np.float32)
        img_t = (img_in.astype(np.float32) / 127.5 - 1.0) * (1.0 - msk_bin[:, :, None])
        img_tensor = img_t.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        msk_tensor = msk_bin[np.newaxis, np.newaxis, ...].astype(np.float32)

        t0 = time.perf_counter()
        pred = self.session.run(None, {"image": img_tensor, "mask": msk_tensor})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0
        pred_rgb = np.clip((pred.transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)
        restored = (
            cv2.resize(pred_rgb, (cw, ch), interpolation=cv2.INTER_LINEAR)
            if max(cw, ch) > max_dim
            else pred_rgb[:ch, :cw]
        )
        return restored, ms

    def inpaint_with_stats(
        self,
        rgb: np.ndarray,
        raw_mask_u8: np.ndarray,
        mask_source: str = "coverage",
        dilate_px: int = 2,
        feather_px: int = 1,
        min_context: int = 72,
        bw_snap: bool = True,
        skip_white_bubbles: bool = False,
        crop_size: int = 512,
    ) -> tuple[np.ndarray, InpaintStats]:
        """Inpaint using identical 512x512 ROI clustering as Hayai Nano for fair comparison."""
        h, w = rgb.shape[:2]
        t_total0 = time.perf_counter()
        dilated_mask_01 = dilate_binary_mask(raw_mask_u8, dilate_px)
        dilated_fg = int(np.count_nonzero(dilated_mask_01))
        if dilated_fg == 0:
            return rgb.copy(), InpaintStats(
                name="AOT-GAN",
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

        work_rgb = rgb.copy()
        active_mask_01 = dilated_mask_01
        skipped_white = 0
        white_fill_ms = 0.0
        if skip_white_bubbles:
            work_rgb, active_mask_01, skipped_white, white_fill_ms = _fast_fill_white_components(
                work_rgb, active_mask_01, feather_px=feather_px
            )

        if not np.any(active_mask_01):
            return work_rgb, InpaintStats(
                name="AOT-GAN",
                mask_source=mask_source,
                num_rois=0,
                skipped_white_rois=skipped_white,
                roi_latencies_ms=[],
                total_ms=(time.perf_counter() - t_total0) * 1000.0,
                infer_ms=0.0,
                white_fill_ms=white_fill_ms,
                dilated_fg_pixels=dilated_fg,
                roi_boxes=[],
            )

        is_bw_page = bool(
            np.max(np.abs(rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16))) <= 5
        )
        pad_b, pad_r = max(0, crop_size - h), max(0, crop_size - w)
        if pad_b > 0 or pad_r > 0:
            canvas = cv2.copyMakeBorder(work_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
            remaining = cv2.copyMakeBorder(active_mask_01, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
        else:
            canvas = work_rgb
            remaining = active_mask_01.copy()

        ch, cw = canvas.shape[:2]
        clusters = cluster_mask_components(remaining, crop_size=crop_size, min_context=min_context)
        roi_latencies: list[float] = []
        roi_boxes: list[tuple[int, int, int, int]] = []
        max_span = crop_size - 2 * min_context

        for (bx0, by0, bx1, by1), own_mask in clusters:
            bw, bh = bx1 - bx0, by1 - by0
            cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
            if bw <= max_span and bh <= max_span:
                x0 = int(np.clip(cx - crop_size // 2, 0, cw - crop_size))
                y0 = int(np.clip(cy - crop_size // 2, 0, ch - crop_size))
                x1, y1 = x0 + crop_size, y0 + crop_size
            else:
                side = min(max(bw, bh) + 2 * min_context, max(ch, cw))
                x0 = int(np.clip(cx - side // 2, 0, max(0, cw - side)))
                y0 = int(np.clip(cy - side // 2, 0, max(0, ch - side)))
                x1, y1 = min(cw, x0 + side), min(ch, y0 + side)

            crop_img = canvas[y0:y1, x0:x1]
            crop_ctx = remaining[y0:y1, x0:x1]
            crop_own = own_mask[y0:y1, x0:x1]
            pred_crop, ms = self._infer_patch(crop_img, crop_ctx)
            roi_latencies.append(ms)
            roi_boxes.append((max(0, x0), max(0, y0), min(w, x1), min(h, y1)))

            if bw_snap and is_bw_page:
                gray = cv2.cvtColor(pred_crop, cv2.COLOR_RGB2GRAY)
                pred_crop = np.repeat(gray[..., None], 3, axis=2)

            if feather_px > 0:
                kf = 2 * feather_px + 1
                alpha = cv2.GaussianBlur(crop_own.astype(np.float32), (kf, kf), 0)
                alpha = np.where(crop_own > 0, np.clip(alpha * 1.5, 0.0, 1.0), 0.0)[..., None]
                blended = pred_crop.astype(np.float32) * alpha + crop_img.astype(np.float32) * (1.0 - alpha)
                canvas[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
            else:
                canvas[y0:y1, x0:x1] = np.where(crop_own[..., None].astype(bool), pred_crop, crop_img)

            remaining[y0:y1, x0:x1] = remaining[y0:y1, x0:x1] & (1 - crop_own)

        out_rgb = canvas[:h, :w].copy()
        outside = dilated_mask_01 == 0
        out_rgb[outside] = rgb[outside]
        return out_rgb, InpaintStats(
            name="AOT-GAN",
            mask_source=mask_source,
            num_rois=len(clusters),
            skipped_white_rois=skipped_white,
            roi_latencies_ms=roi_latencies,
            total_ms=(time.perf_counter() - t_total0) * 1000.0,
            infer_ms=float(sum(roi_latencies)),
            white_fill_ms=white_fill_ms,
            dilated_fg_pixels=dilated_fg,
            roi_boxes=roi_boxes,
        )

    def inpaint(
        self,
        rgb: np.ndarray,
        mask_u8: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        context_margin: int = 32,
        max_dim: int = 768,
    ) -> np.ndarray:
        """Inpaint masked crop regions mirroring NeuralInpaintingDynamicStage.kt."""
        h, w = rgb.shape[:2]
        out = rgb.copy()
        for x1, y1, x2, y2 in boxes:
            cx1 = max(0, x1 - context_margin)
            cy1 = max(0, y1 - context_margin)
            cx2 = min(w, x2 + context_margin + 1)
            cy2 = min(h, y2 + context_margin + 1)
            cw, ch = cx2 - cx1, cy2 - cy1
            if cw <= 0 or ch <= 0:
                continue
            crop_mask = (mask_u8[cy1:cy2, cx1:cx2] > 127).astype(np.uint8)
            if not np.any(crop_mask):
                continue
            restored, _ = self._infer_patch(out[cy1:cy2, cx1:cx2], crop_mask, max_dim=max_dim)
            fg = crop_mask > 0
            out[cy1:cy2, cx1:cx2][fg] = restored[fg]
        return out

