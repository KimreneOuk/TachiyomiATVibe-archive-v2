#!/usr/bin/env python3
"""Standalone desktop evaluation harness for muscgab/manga-text-mask-birefnet."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from distill_mask import DistillTextMaskOnnxPy
from pipeline_bridge import (
    IMAGE_EXTENSIONS,
    AotOnnxInpainterPy,
    BubbleSegmenterMaskPy,
    OnnxPageTextDetectorPy,
    PaddleDetMaskGeneratorPy,
    PageBoxes,
    load_boxes_json,
    match_page_boxes,
    resolve_baseline_mask,
)

LOGGER = logging.getLogger("birefnet_eval")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_DIR = SCRIPT_DIR / "weights"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"

COVERAGE_COLOR = (0, 255, 255)   # Cyan
GLYPH_COLOR = (255, 140, 0)      # Orange
DISTILL_COLOR = (16, 185, 129)   # Emerald
BASELINE_COLOR = (236, 72, 153)  # Magenta

VARIANT_COLORS: dict[str, tuple[int, int, int]] = {
    "coverage": COVERAGE_COLOR,
    "glyph": GLYPH_COLOR,
    "distill": DISTILL_COLOR,
}


@dataclass(frozen=True)
class CropEvalResult:
    index: int
    orig_box: tuple[int, int, int, int]
    crop_box: tuple[int, int, int, int]
    mask: np.ndarray
    tight_box_local: tuple[int, int, int, int]
    used_fallback: bool
    latency_ms: float


@dataclass
class PageVariantStats:
    page: str
    variant: str
    device: str
    crop_pad: int
    model_load_ms: float
    num_crops: int
    empty_masks: int
    latencies_ms: list[float]
    total_page_ms: float
    peak_ram_mb: float
    peak_vram_mb: float
    fg_pixels: int
    baseline_fg_pixels: int | None
    fg_area_delta_px: int | None
    fg_area_delta_pct: float | None
    pixel_iou: float | None

    def to_csv_row(self) -> dict[str, Any]:
        lats = np.array(self.latencies_ms, dtype=np.float64) if self.latencies_ms else np.array([0.0])
        return {
            "page": self.page,
            "variant": self.variant,
            "device": self.device,
            "crop_pad": self.crop_pad,
            "model_load_ms": f"{self.model_load_ms:.2f}",
            "num_crops": self.num_crops,
            "empty_masks": self.empty_masks,
            "crop_lat_min_ms": f"{float(np.min(lats)):.2f}",
            "crop_lat_median_ms": f"{float(np.median(lats)):.2f}",
            "crop_lat_p95_ms": f"{float(np.percentile(lats, 95)):.2f}",
            "crop_lat_max_ms": f"{float(np.max(lats)):.2f}",
            "total_page_ms": f"{self.total_page_ms:.2f}",
            "peak_ram_mb": f"{self.peak_ram_mb:.2f}",
            "peak_vram_mb": f"{self.peak_vram_mb:.2f}",
            "fg_pixels": self.fg_pixels,
            "baseline_fg_pixels": "" if self.baseline_fg_pixels is None else self.baseline_fg_pixels,
            "fg_area_delta_px": "" if self.fg_area_delta_px is None else self.fg_area_delta_px,
            "fg_area_delta_pct": "" if self.fg_area_delta_pct is None else f"{self.fg_area_delta_pct:.2f}",
            "pixel_iou": "" if self.pixel_iou is None else f"{self.pixel_iou:.4f}",
        }


def resolve_device(requested: str) -> str:
    if requested != "auto":
        if requested == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_predict_module(weights_dir: Path) -> ModuleType:
    """Import predict.py from weights_dir without polluting repo imports."""
    predict_path = weights_dir / "predict.py"
    if not predict_path.is_file():
        raise FileNotFoundError(
            f"Missing {predict_path}. Run `python setup_model.py` or `hf download` first."
        )
    weights_str = str(weights_dir.resolve())
    if weights_str not in sys.path:
        sys.path.insert(0, weights_str)

    spec = importlib.util.spec_from_file_location("birefnet_hf_predict", predict_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {predict_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_peak_ram_mb() -> float:
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        if peak is not None:
            return float(peak) / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        return float(rss) / divisor
    except Exception:
        pass
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def get_peak_vram_mb(device: str) -> float:
    if not device.startswith("cuda"):
        return 0.0
    try:
        import torch

        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def reset_vram_peak(device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        import torch

        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def sync_device(device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        import torch

        torch.cuda.synchronize()
    except Exception:
        pass


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(f"No images found in directory: {input_path}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def clamp_and_pad_box(
    box: tuple[int, int, int, int], width: int, height: int, crop_pad: int
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    x1, y1, x2, y2 = box
    ox1 = max(0, min(width, x1))
    oy1 = max(0, min(height, y1))
    ox2 = max(0, min(width, x2))
    oy2 = max(0, min(height, y2))
    if ox2 <= ox1 or oy2 <= oy1:
        return None
    cx1 = max(0, ox1 - crop_pad)
    cy1 = max(0, oy1 - crop_pad)
    cx2 = min(width, ox2 + crop_pad)
    cy2 = min(height, oy2 + crop_pad)
    return (ox1, oy1, ox2, oy2), (cx1, cy1, cx2, cy2)


def compute_tight_bbox_or_fallback(
    mask: np.ndarray,
    orig_box: tuple[int, int, int, int],
    crop_box: tuple[int, int, int, int],
    crop_index: int,
    page_name: str,
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    """Handle empty predict_mask outputs safely without crashing tight-bbox math."""
    ch, cw = mask.shape[:2]
    if np.count_nonzero(mask) > 0:
        ys, xs = np.nonzero(mask)
        tight = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        return (mask > 0).astype(np.uint8) * 255, tight, False

    ox1, oy1, ox2, oy2 = orig_box
    cx1, cy1, _, _ = crop_box
    lx1 = max(0, min(cw, ox1 - cx1))
    ly1 = max(0, min(ch, oy1 - cy1))
    lx2 = max(lx1 + 1, min(cw, ox2 - cx1))
    ly2 = max(ly1 + 1, min(ch, oy2 - cy1))
    fallback_mask = np.zeros((ch, cw), dtype=np.uint8)
    fallback_mask[ly1:ly2, lx1:lx2] = 255
    LOGGER.warning(
        "[%s] crop #%d box=%s returned an empty mask; falling back to detector box",
        page_name,
        crop_index,
        orig_box,
    )
    return fallback_mask, (lx1, ly1, lx2, ly2), True


def run_variant_on_page(
    rgb: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    predict_fn: Callable[[Any, np.ndarray], np.ndarray],
    model: Any,
    crop_pad: int,
    device: str,
    page_name: str,
) -> tuple[np.ndarray, list[CropEvalResult], float]:
    h, w = rgb.shape[:2]
    full_mask = np.zeros((h, w), dtype=np.uint8)
    crop_results: list[CropEvalResult] = []
    t_page_start = time.perf_counter()

    for idx, raw_box in enumerate(boxes):
        clamped = clamp_and_pad_box(raw_box, w, h, crop_pad)
        if clamped is None:
            LOGGER.warning("[%s] skipping degenerate box #%d: %s", page_name, idx, raw_box)
            continue
        orig_box, crop_box = clamped
        cx1, cy1, cx2, cy2 = crop_box
        crop_rgb = np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2], dtype=np.uint8)

        sync_device(device)
        t0 = time.perf_counter()
        raw_mask = predict_fn(model, crop_rgb)
        sync_device(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        eff_mask, tight_local, used_fallback = compute_tight_bbox_or_fallback(
            raw_mask, orig_box, crop_box, idx, page_name
        )
        full_mask[cy1:cy2, cx1:cx2] = np.maximum(full_mask[cy1:cy2, cx1:cx2], eff_mask)
        crop_results.append(
            CropEvalResult(
                index=idx,
                orig_box=orig_box,
                crop_box=crop_box,
                mask=eff_mask,
                tight_box_local=tight_local,
                used_fallback=used_fallback,
                latency_ms=lat_ms,
            )
        )

    total_page_ms = (time.perf_counter() - t_page_start) * 1000.0
    return full_mask, crop_results, total_page_ms


def blend_mask_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend a binary mask over an RGB image with crisp contour highlights."""
    out = rgb.astype(np.float32).copy()
    fg = mask > 0
    if np.any(fg):
        tint = np.array(color, dtype=np.float32)
        out[fg] = (1.0 - alpha) * out[fg] + alpha * tint
    rendered = np.clip(out, 0, 255).astype(np.uint8)
    if np.any(fg):
        contours, _ = cv2.findContours((fg.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rendered, contours, -1, color, 1)
    return rendered


def _add_panel_banner(panel_rgb: np.ndarray, title: str, border_color: tuple[int, int, int] | None = None) -> np.ndarray:
    banner_h = 22
    h, w = panel_rgb.shape[:2]
    min_w = max(w, 160)
    canvas = Image.new("RGB", (min_w, h + banner_h), (24, 28, 36))
    canvas.paste(Image.fromarray(panel_rgb), (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, min_w - 1, banner_h - 1], fill=(30, 41, 59))
    draw.text((6, 5), title, fill=(241, 245, 249), font=font)
    if border_color is not None:
        draw.rectangle([0, banner_h, min_w - 1, h + banner_h - 1], outline=border_color, width=2)
    return np.asarray(canvas)


def build_contact_sheet(
    rgb: np.ndarray,
    results_by_variant: dict[str, list[CropEvalResult]],
    baseline_mask: np.ndarray | None,
    overlay_alpha: float,
) -> np.ndarray | None:
    """Build vertical stack of [Original | Baseline (opt) | Coverage | Glyph] crop strips."""
    ref_variant = "coverage" if "coverage" in results_by_variant else next(iter(results_by_variant), None)
    if ref_variant is None or not results_by_variant[ref_variant]:
        return None

    ref_crops = results_by_variant[ref_variant]
    rows: list[np.ndarray] = []
    gap = 6

    for idx, ref_item in enumerate(ref_crops):
        cx1, cy1, cx2, cy2 = ref_item.crop_box
        ox1, oy1, ox2, oy2 = ref_item.orig_box
        crop_rgb = rgb[cy1:cy2, cx1:cx2].copy()

        orig_vis = crop_rgb.copy()
        cv2.rectangle(
            orig_vis,
            (ox1 - cx1, oy1 - cy1),
            (max(ox1 - cx1, ox2 - cx1 - 1), max(oy1 - cy1, oy2 - cy1 - 1)),
            (34, 197, 94),
            1,
        )
        panels = [
            _add_panel_banner(orig_vis, f"#{ref_item.index} Orig ({cx2 - cx1}x{cy2 - cy1})")
        ]

        if baseline_mask is not None:
            base_crop = baseline_mask[cy1:cy2, cx1:cx2]
            base_vis = blend_mask_overlay(crop_rgb, base_crop, BASELINE_COLOR, alpha=overlay_alpha)
            panels.append(_add_panel_banner(base_vis, "Current Pipeline"))

        for variant_key, variant_title in (
            ("coverage", "Coverage"),
            ("glyph", "Glyph"),
            ("distill", "Distill"),
        ):
            if variant_key in results_by_variant:
                res = results_by_variant[variant_key][idx]
                vis = blend_mask_overlay(
                    crop_rgb,
                    res.mask,
                    VARIANT_COLORS[variant_key],
                    alpha=overlay_alpha,
                )
                label = (
                    f"{variant_title} [FALLBACK]"
                    if res.used_fallback
                    else f"{variant_title} ({res.latency_ms:.0f}ms)"
                )
                border = (239, 68, 68) if res.used_fallback else None
                panels.append(_add_panel_banner(vis, label, border_color=border))

        row_h = max(p.shape[0] for p in panels)
        row_w = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
        row_canvas = np.full((row_h, row_w, 3), 15, dtype=np.uint8)
        cursor_x = 0
        for p in panels:
            ph, pw = p.shape[:2]
            row_canvas[:ph, cursor_x : cursor_x + pw] = p
            cursor_x += pw + gap
        rows.append(row_canvas)

    sheet_w = max(r.shape[1] for r in rows)
    sheet_h = sum(r.shape[0] for r in rows) + gap * (len(rows) - 1)
    sheet = np.full((sheet_h, sheet_w, 3), 15, dtype=np.uint8)
    cursor_y = 0
    for r in rows:
        rh, rw = r.shape[:2]
        sheet[cursor_y : cursor_y + rh, :rw] = r
        cursor_y += rh + gap
    return sheet


def build_full_page_overlay(
    rgb: np.ndarray,
    full_mask: np.ndarray,
    crop_results: list[CropEvalResult],
    variant: str,
    overlay_alpha: float,
) -> np.ndarray:
    color = VARIANT_COLORS.get(variant, COVERAGE_COLOR)
    vis = blend_mask_overlay(rgb, full_mask, color, alpha=overlay_alpha)
    for item in crop_results:
        ox1, oy1, ox2, oy2 = item.orig_box
        box_color = (239, 68, 68) if item.used_fallback else (34, 197, 94)
        cv2.rectangle(vis, (ox1, oy1), (max(ox1, ox2 - 1), max(oy1, oy2 - 1)), box_color, 1)
    return vis


def compute_baseline_metrics(
    pred_mask: np.ndarray, baseline_mask: np.ndarray | None
) -> tuple[int, int | None, int | None, float | None, float | None]:
    pred_fg = pred_mask > 0
    pred_count = int(np.count_nonzero(pred_fg))
    if baseline_mask is None:
        return pred_count, None, None, None, None
    base_fg = baseline_mask > 0
    base_count = int(np.count_nonzero(base_fg))
    inter = int(np.count_nonzero(pred_fg & base_fg))
    union = int(np.count_nonzero(pred_fg | base_fg))
    iou = 1.0 if union == 0 else inter / float(union)
    delta_px = pred_count - base_count
    delta_pct = (delta_px / float(base_count) * 100.0) if base_count > 0 else (0.0 if pred_count == 0 else 100.0)
    return pred_count, base_count, delta_px, delta_pct, iou


def write_metrics_csv(rows: list[PageVariantStats], csv_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].to_csv_row().keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_csv_row())


def print_summary(rows: list[PageVariantStats]) -> None:
    if not rows:
        print("No pages evaluated.")
        return
    print("\n=== BiRefNet Text-Mask Evaluation Summary ===")
    header = (
        f"{'Page':<24} {'Variant':<9} {'Dev':<5} {'Crops':>5} {'Empty':>5} "
        f"{'Med(ms)':>8} {'P95(ms)':>8} {'Page(ms)':>9} {'RAM(MB)':>8} {'VRAM(MB)':>8} {'IoU':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        lats = np.array(r.latencies_ms, dtype=np.float64) if r.latencies_ms else np.array([0.0])
        iou_str = "-" if r.pixel_iou is None else f"{r.pixel_iou:.4f}"
        print(
            f"{r.page[:24]:<24} {r.variant:<9} {r.device:<5} {r.num_crops:>5} {r.empty_masks:>5} "
            f"{float(np.median(lats)):>8.1f} {float(np.percentile(lats, 95)):>8.1f} "
            f"{r.total_page_ms:>9.1f} {r.peak_ram_mb:>8.1f} {r.peak_vram_mb:>8.1f} {iou_str:>7}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input page image or directory of pages")
    parser.add_argument("--boxes", type=Path, default=None, help="JSON file of detector bounding boxes per page")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR, help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR, help=f"Directory with downloaded weights & predict.py (default: {DEFAULT_WEIGHTS_DIR})")
    parser.add_argument("--variant", choices=("coverage", "glyph", "distill", "both", "all"), default="both", help="Model variant(s) to evaluate (default: both)")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto", help="Execution device (default: auto)")
    parser.add_argument("--crop-pad", type=int, default=8, help="Padding in pixels added around each detector box (default: 8)")
    parser.add_argument("--baseline-masks", type=Path, default=None, help="Optional file or directory of current-pipeline binary masks for IoU/delta")
    parser.add_argument("--detector-onnx", type=Path, default=None, help="Optional path to detector-v4-s_int8.onnx when --boxes is omitted")
    parser.add_argument("--auto-detect", action="store_true", help="Auto-use weights/detector-v4-s_int8.onnx when --boxes is omitted")
    parser.add_argument("--paddle-det-onnx", type=Path, default=None, help="Optional path to paddle-v6-small/det/inference.onnx for desktop baseline mask")
    parser.add_argument("--bubble-seg-onnx", type=Path, default=None, help="Optional path to manga109_bubble_int8.onnx for desktop baseline bubble mask")
    parser.add_argument("--aot-onnx", type=Path, default=None, help="Optional path to aot.onnx (ogkalu/aot-inpainting) to save inpainted previews")
    parser.add_argument("--overlay-alpha", type=float, default=0.45, help="Semi-transparent overlay opacity in [0, 1] (default: 0.45)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    weights_dir = args.weights_dir.resolve()
    detector_onnx = args.detector_onnx
    if detector_onnx is None and args.auto_detect:
        candidate = weights_dir / "detector-v4-s_int8.onnx"
        if candidate.is_file():
            detector_onnx = candidate

    if args.boxes is None and detector_onnx is None:
        print(
            "[error] Provide --boxes <boxes.json> or --detector-onnx <detector-v4-s_int8.onnx> (or --auto-detect)",
            file=sys.stderr,
        )
        return 2

    device = resolve_device(args.device)
    variant_map = {
        "both": ["coverage", "glyph"],
        "all": ["coverage", "glyph", "distill"],
    }
    variants = variant_map.get(args.variant, [args.variant])
    needs_birefnet = any(v in ("coverage", "glyph") for v in variants)
    predict_mod = load_predict_module(weights_dir) if needs_birefnet else None

    models: dict[str, Any] = {}
    predict_fns: dict[str, Callable[[Any, np.ndarray], np.ndarray]] = {}
    load_times_ms: dict[str, float] = {}
    for variant in variants:
        t_load = time.perf_counter()
        if variant == "distill":
            distill_path = weights_dir / "distill" / "comic-text-mask-distill-int8.onnx"
            if not distill_path.is_file():
                distill_path = weights_dir / "comic-text-mask-distill-int8.onnx"
            models[variant] = DistillTextMaskOnnxPy(distill_path, device=device)
            predict_fns[variant] = lambda m, crop: m.predict_crop(crop)
        else:
            models[variant] = predict_mod.load_model(variant=variant, device=device, root=weights_dir)
            predict_fns[variant] = predict_mod.predict_mask
        load_times_ms[variant] = (time.perf_counter() - t_load) * 1000.0
        LOGGER.info("Loaded variant=%s on device=%s in %.1f ms", variant, device, load_times_ms[variant])

    boxes_map = load_boxes_json(args.boxes) if args.boxes is not None else {}
    onnx_detector = OnnxPageTextDetectorPy(detector_onnx) if detector_onnx else None
    paddle_gen = PaddleDetMaskGeneratorPy(args.paddle_det_onnx) if args.paddle_det_onnx else None
    bubble_gen = BubbleSegmenterMaskPy(args.bubble_seg_onnx) if args.bubble_seg_onnx else None
    aot_inpainter = AotOnnxInpainterPy(args.aot_onnx) if args.aot_onnx else None

    image_paths = collect_images(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    detected_dump: list[dict[str, Any]] = []
    all_stats: list[PageVariantStats] = []

    for image_path in image_paths:
        with Image.open(image_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]

        page_boxes = match_page_boxes(image_path, boxes_map) if boxes_map else None
        if page_boxes is None and onnx_detector is not None:
            page_boxes = onnx_detector.detect(rgb, include_bubbles=False)
            detected_dump.append({
                "page": image_path.name,
                "boxes": [list(b) for b in page_boxes.boxes],
                "labels": page_boxes.labels,
            })
        if page_boxes is None:
            LOGGER.warning("No boxes entry matched %s; skipping", image_path.name)
            continue

        baseline_mask = resolve_baseline_mask(image_path, page_boxes, args.baseline_masks)
        if baseline_mask is not None and baseline_mask.shape[:2] != (h, w):
            LOGGER.warning(
                "[%s] resizing baseline mask from %s to (%d, %d)",
                image_path.name,
                baseline_mask.shape[:2],
                h,
                w,
            )
            baseline_mask = cv2.resize(baseline_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if baseline_mask is None and (paddle_gen is not None or bubble_gen is not None):
            baseline_mask = np.zeros((h, w), dtype=np.uint8)
            if paddle_gen is not None:
                text_boxes = [
                    box for box, lbl in zip(page_boxes.boxes, page_boxes.labels) if lbl != 0
                ]
                baseline_mask = np.maximum(baseline_mask, paddle_gen.build_mask(rgb, text_boxes))
            if bubble_gen is not None:
                baseline_mask = np.maximum(baseline_mask, bubble_gen.build_mask(rgb))

        page_out_dir = args.output / image_path.stem
        page_out_dir.mkdir(parents=True, exist_ok=True)
        results_by_variant: dict[str, list[CropEvalResult]] = {}

        for variant in variants:
            reset_vram_peak(device)
            full_mask, crop_results, total_page_ms = run_variant_on_page(
                rgb=rgb,
                boxes=page_boxes.boxes,
                predict_fn=predict_fns[variant],
                model=models[variant],
                crop_pad=args.crop_pad,
                device=device,
                page_name=image_path.name,
            )
            results_by_variant[variant] = crop_results

            Image.fromarray(full_mask).save(page_out_dir / f"mask_{variant}.png")
            full_overlay = build_full_page_overlay(
                rgb, full_mask, crop_results, variant, args.overlay_alpha
            )
            Image.fromarray(full_overlay).save(page_out_dir / f"full_overlay_{variant}.png")
            if aot_inpainter is not None:
                inpainted = aot_inpainter.inpaint(rgb, full_mask, page_boxes.boxes)
                Image.fromarray(inpainted).save(page_out_dir / f"inpainted_{variant}.png")

            fg_px, base_fg_px, delta_px, delta_pct, iou = compute_baseline_metrics(
                full_mask, baseline_mask
            )
            all_stats.append(
                PageVariantStats(
                    page=image_path.name,
                    variant=variant,
                    device=device,
                    crop_pad=args.crop_pad,
                    model_load_ms=load_times_ms[variant],
                    num_crops=len(crop_results),
                    empty_masks=sum(1 for c in crop_results if c.used_fallback),
                    latencies_ms=[c.latency_ms for c in crop_results],
                    total_page_ms=total_page_ms,
                    peak_ram_mb=get_peak_ram_mb(),
                    peak_vram_mb=get_peak_vram_mb(device),
                    fg_pixels=fg_px,
                    baseline_fg_pixels=base_fg_px,
                    fg_area_delta_px=delta_px,
                    fg_area_delta_pct=delta_pct,
                    pixel_iou=iou,
                )
            )

        sheet = build_contact_sheet(rgb, results_by_variant, baseline_mask, args.overlay_alpha)
        if sheet is not None:
            Image.fromarray(sheet).save(page_out_dir / "contact_sheet.png")
        if baseline_mask is not None:
            Image.fromarray(baseline_mask).save(page_out_dir / "mask_baseline.png")

    if detected_dump:
        (args.output / "detected_boxes.json").write_text(
            json.dumps(detected_dump, indent=2), encoding="utf-8"
        )

    metrics_path = args.output / "metrics.csv"
    write_metrics_csv(all_stats, metrics_path)
    print_summary(all_stats)
    print(f"\nSaved outputs and metrics to: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
