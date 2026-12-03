#!/usr/bin/env python3
"""Interactive local HTTP studio for random Detect -> Crop -> Mask -> Inpaint testing."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_masks  # noqa: E402
from distill_mask import DistillTextMaskOnnxPy, expand_white_halo  # noqa: E402
from hayai_inpaint import HayaiInpaintOnnxPy, InpaintStats  # noqa: E402
from pipeline_bridge import (  # noqa: E402
    AotOnnxInpainterPy,
    OnnxPageTextDetectorPy,
    PaddleDetMaskGeneratorPy,
)

DEFAULT_PORT = 8767
CLASS_NAMES = {0: "bubble", 1: "text_bubble", 2: "text_free"}
BOX_MASK_COLOR = (56, 189, 248)


def decode_image_b64(data_url: str) -> np.ndarray:
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def encode_rgb_b64(arr: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


class EvalEngineState:
    """Thread-safe lazy model cache for BiRefNet, Distill, detector, Paddle det, AOT, and Hayai."""

    def __init__(self, weights_dir: Path, device: str, intra_threads: int = 4) -> None:
        self.weights_dir = weights_dir
        self.device = device
        self.intra_threads = intra_threads
        self.lock = threading.Lock()
        self.predict_mod = None
        self.birefnet_models: dict[str, Any] = {}
        self.birefnet_load_ms: dict[str, float] = {}
        self.distill_masker: DistillTextMaskOnnxPy | None = None
        self.distill_load_ms: float = 0.0
        self.detector: OnnxPageTextDetectorPy | None = None
        self.paddle_gen: PaddleDetMaskGeneratorPy | None = None
        self.aot_inpainter: AotOnnxInpainterPy | None = None
        self.aot_load_ms: float = 0.0
        self.hayai_inpainter: HayaiInpaintOnnxPy | None = None
        self.hayai_load_ms: float = 0.0

    def _hayai_model_path(self) -> Path | None:
        for candidate in (
            self.weights_dir / "hayai" / "hayai_inpaint_nano_512.onnx",
            self.weights_dir / "hayai_inpaint_nano_512.onnx",
        ):
            if candidate.is_file():
                return candidate
        return None

    def _distill_model_path(self) -> Path | None:
        for candidate in (
            self.weights_dir / "distill" / "comic-text-mask-distill-int8.onnx",
            self.weights_dir / "comic-text-mask-distill-int8.onnx",
        ):
            if candidate.is_file():
                return candidate
        return None

    def available_weights(self) -> dict[str, bool]:
        return {
            "predict_py": (self.weights_dir / "predict.py").is_file(),
            "coverage": (self.weights_dir / "manga-text-mask-birefnet-coverage.safetensors").is_file(),
            "glyph": (self.weights_dir / "manga-text-mask-birefnet-glyph.safetensors").is_file(),
            "distill": self._distill_model_path() is not None,
            "detector": (self.weights_dir / "detector-v4-s_int8.onnx").is_file(),
            "paddle_det": (self.weights_dir / "manga_det_v0.2_fp16.onnx").is_file(),
            "aot": (self.weights_dir / "aot.onnx").is_file(),
            "hayai": self._hayai_model_path() is not None,
        }

    def get_distill(self) -> tuple[DistillTextMaskOnnxPy | None, float]:
        if self.distill_masker is None:
            path = self._distill_model_path()
            if path is not None:
                t0 = time.perf_counter()
                self.distill_masker = DistillTextMaskOnnxPy(
                    path,
                    intra_threads=self.intra_threads,
                    inter_threads=1,
                    device=self.device,
                )
                self.distill_load_ms = (time.perf_counter() - t0) * 1000.0
        return self.distill_masker, self.distill_load_ms

    def get_detector(self) -> OnnxPageTextDetectorPy:
        if self.detector is None:
            path = self.weights_dir / "detector-v4-s_int8.onnx"
            if not path.is_file():
                raise FileNotFoundError(f"Missing detector model: {path}")
            self.detector = OnnxPageTextDetectorPy(path)
        return self.detector

    def get_paddle_gen(self) -> PaddleDetMaskGeneratorPy | None:
        if self.paddle_gen is None:
            path = self.weights_dir / "manga_det_v0.2_fp16.onnx"
            if path.is_file():
                self.paddle_gen = PaddleDetMaskGeneratorPy(path)
        return self.paddle_gen

    def get_aot(self) -> tuple[AotOnnxInpainterPy | None, float]:
        if self.aot_inpainter is None:
            path = self.weights_dir / "aot.onnx"
            if path.is_file():
                t0 = time.perf_counter()
                self.aot_inpainter = AotOnnxInpainterPy(path, device=self.device)
                self.aot_load_ms = (time.perf_counter() - t0) * 1000.0
        return self.aot_inpainter, self.aot_load_ms

    def get_hayai(self) -> tuple[HayaiInpaintOnnxPy | None, float]:
        if self.hayai_inpainter is None:
            path = self._hayai_model_path()
            if path is not None:
                t0 = time.perf_counter()
                self.hayai_inpainter = HayaiInpaintOnnxPy(
                    path,
                    crop_size=512,
                    intra_threads=self.intra_threads,
                    inter_threads=1,
                    device=self.device,
                )
                self.hayai_load_ms = (time.perf_counter() - t0) * 1000.0
        return self.hayai_inpainter, self.hayai_load_ms

    def get_birefnet(self, variant: str) -> tuple[Any, Any, float]:
        if self.predict_mod is None:
            self.predict_mod = eval_masks.load_predict_module(self.weights_dir)
        if variant not in self.birefnet_models:
            t0 = time.perf_counter()
            self.birefnet_models[variant] = self.predict_mod.load_model(
                variant=variant, device=self.device, root=self.weights_dir
            )
            self.birefnet_load_ms[variant] = (time.perf_counter() - t0) * 1000.0
        return self.predict_mod, self.birefnet_models[variant], self.birefnet_load_ms[variant]


def get_sample_image() -> np.ndarray:
    sample_path = SCRIPT_DIR.parent.parent / "scratch" / "samviz_e2e" / "mcv2_ref.png"
    if sample_path.is_file():
        with Image.open(sample_path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    w, h = 720, 960
    canvas = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.rectangle(canvas, (30, 30), (690, 440), (20, 20, 20), 3)
    cv2.rectangle(canvas, (30, 470), (690, 930), (20, 20, 20), 3)
    cv2.ellipse(canvas, (220, 170), (130, 80), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(canvas, (220, 170), (130, 80), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(canvas, "WHAT?!", (135, 182), cv2.FONT_HERSHEY_DUPLEX, 1.3, (15, 15, 15), 3)
    cv2.putText(canvas, "BAM!!", (410, 650), cv2.FONT_HERSHEY_DUPLEX, 2.0, (15, 15, 15), 5)
    return canvas


def run_detect(
    state: EvalEngineState, rgb: np.ndarray, include_bubbles: bool
) -> tuple[list[dict[str, Any]], float]:
    with state.lock:
        detector = state.get_detector()
        t0 = time.perf_counter()
        detected = detector.detect(rgb, include_bubbles=include_bubbles)
        detect_ms = (time.perf_counter() - t0) * 1000.0
    items = []
    for idx, (box, lbl) in enumerate(zip(detected.boxes, detected.labels)):
        items.append(
            {
                "id": idx,
                "bbox": list(box),
                "label": lbl,
                "class_name": CLASS_NAMES.get(lbl or -1, f"class_{lbl}"),
            }
        )
    return items, detect_ms


def build_raw_box_mask(
    width: int, height: int, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Build a solid rectangular binary mask (0/255) directly from detector boxes."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        cx1 = max(0, min(width, x1))
        cy1 = max(0, min(height, y1))
        cx2 = max(0, min(width, x2))
        cy2 = max(0, min(height, y2))
        if cx2 > cx1 and cy2 > cy1:
            mask[cy1:cy2, cx1:cx2] = 255
    return mask


MASK_SOURCE_ORDER = ("distill", "coverage", "glyph", "baseline", "box")
STROKE_MASK_SOURCES = {"distill", "glyph"}


def _apply_halo_expansion_to_results(
    rgb: np.ndarray,
    crop_results: list[eval_masks.CropEvalResult],
    max_halo_px: int,
    white_luma: float,
) -> tuple[np.ndarray, list[eval_masks.CropEvalResult], float]:
    """Expand bounded white text halos per crop while keeping full_mask and metrics synced."""
    full_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    updated: list[eval_masks.CropEvalResult] = []
    halo_total_ms = 0.0
    for res in crop_results:
        cx1, cy1, cx2, cy2 = res.crop_box
        if res.used_fallback:
            expanded = res.mask
            dt_ms = 0.0
        else:
            t0 = time.perf_counter()
            expanded = expand_white_halo(
                rgb[cy1:cy2, cx1:cx2],
                res.mask,
                max_halo_px=max_halo_px,
                white_luma=white_luma,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            halo_total_ms += dt_ms
        full_mask[cy1:cy2, cx1:cx2] = np.maximum(full_mask[cy1:cy2, cx1:cx2], expanded)
        updated.append(replace(res, mask=expanded, latency_ms=res.latency_ms + dt_ms))
    return full_mask, updated, halo_total_ms


def _format_inpaint_metric(
    stats: InpaintStats, load_ms: float, dilate_px: int, halo_px: int = 0
) -> dict[str, Any]:
    lats = np.array(stats.roi_latencies_ms, dtype=np.float64) if stats.roi_latencies_ms else np.array([0.0])
    return {
        "inpainter": stats.name,
        "mask_source": stats.mask_source,
        "dilate_px": dilate_px,
        "halo_px": halo_px,
        "fg_pixels": stats.dilated_fg_pixels,
        "load_ms": round(load_ms, 1),
        "num_rois": stats.num_rois,
        "skipped_white_rois": stats.skipped_white_rois,
        "roi_lat_min_ms": round(float(np.min(lats)), 1),
        "roi_lat_median_ms": round(float(np.median(lats)), 1),
        "roi_lat_max_ms": round(float(np.max(lats)), 1),
        "total_ms": round(stats.total_ms, 1),
        "infer_ms": round(stats.infer_ms, 1),
        "white_fill_ms": round(stats.white_fill_ms, 1),
        "peak_ram_mb": round(eval_masks.get_peak_ram_mb(), 1),
    }


def _resolve_inpaint_mask(
    requested_source: str,
    full_masks_arr: dict[str, np.ndarray],
    baseline_mask: np.ndarray | None,
    box_mask: np.ndarray | None,
) -> tuple[str | None, np.ndarray | None]:
    available: dict[str, np.ndarray | None] = {
        "distill": full_masks_arr.get("distill"),
        "coverage": full_masks_arr.get("coverage"),
        "glyph": full_masks_arr.get("glyph"),
        "baseline": baseline_mask,
        "box": box_mask,
    }
    ordered_keys = [requested_source] + [k for k in MASK_SOURCE_ORDER if k != requested_source]
    for key in ordered_keys:
        mask = available.get(key)
        if mask is not None:
            return key, mask
    return None, None


def _resolve_inpaint_targets(
    req: dict[str, Any],
    full_masks_arr: dict[str, np.ndarray],
    baseline_mask: np.ndarray | None,
    box_mask: np.ndarray | None,
) -> list[tuple[str, np.ndarray]]:
    available: dict[str, np.ndarray] = {}
    for key in ("distill", "coverage", "glyph"):
        if key in full_masks_arr:
            available[key] = full_masks_arr[key]
    if baseline_mask is not None:
        available["baseline"] = baseline_mask
    if box_mask is not None and bool(req.get("include_box_mask", True)):
        available["box"] = box_mask

    requested_many = req.get("inpaint_mask_sources")
    if requested_many == "all":
        return [(k, available[k]) for k in MASK_SOURCE_ORDER if k in available]
    if isinstance(requested_many, list) and requested_many:
        if "all" in requested_many:
            return [(k, available[k]) for k in MASK_SOURCE_ORDER if k in available]
        return [(k, available[k]) for k in requested_many if k in available]

    single_source = str(req.get("inpaint_mask_source", "coverage"))
    name, mask = _resolve_inpaint_mask(single_source, full_masks_arr, baseline_mask, box_mask)
    return [(name, mask)] if (name is not None and mask is not None) else []


def _resolve_mask_variants(req: dict[str, Any]) -> list[str]:
    allowed = ("distill", "coverage", "glyph")
    raw_list = req.get("mask_variants")
    if isinstance(raw_list, list):
        variants = [v for v in raw_list if v in allowed]
        return variants
    variant_opt = req.get("variant", "both")
    mapping = {
        "none": [],
        "coverage": ["coverage"],
        "glyph": ["glyph"],
        "distill": ["distill"],
        "both": ["coverage", "glyph"],
        "all": ["distill", "coverage", "glyph"],
    }
    if variant_opt not in mapping:
        raise ValueError(f"Invalid variant: {variant_opt}")
    return mapping[variant_opt]


def _persist_latest_metrics(payload: dict[str, Any]) -> None:
    try:
        out_dir = SCRIPT_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "width": payload["width"],
            "height": payload["height"],
            "num_boxes": len(payload["boxes"]),
            "inpaint_mask_source": payload["inpaint_mask_source"],
            "inpaint_mask_sources": payload.get("inpaint_mask_sources", []),
            "metrics": payload["metrics"],
            "inpaint_metrics": payload["inpaint_metrics"],
        }
        (out_dir / "latest_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def run_pipeline(state: EvalEngineState, req: dict[str, Any]) -> dict[str, Any]:
    rgb = decode_image_b64(req["image_b64"])
    h, w = rgb.shape[:2]
    variants = _resolve_mask_variants(req)
    crop_pad = max(0, min(64, int(req.get("crop_pad", 8))))
    overlay_alpha = max(0.05, min(0.95, float(req.get("overlay_alpha", 0.45))))
    include_bubbles = bool(req.get("include_bubbles", False))
    include_baseline = bool(req.get("include_baseline", True))
    include_aot = bool(req.get("include_aot", False))
    include_hayai = bool(req.get("include_hayai", False))
    inpaint_mask_source = str(req.get("inpaint_mask_source", "coverage"))
    inpaint_dilate = max(0, min(6, int(req.get("inpaint_dilate", 2))))
    raw_stroke_dilate = req.get("stroke_dilate")
    stroke_dilate = (
        max(0, min(6, int(raw_stroke_dilate)))
        if raw_stroke_dilate is not None
        else inpaint_dilate
    )
    inpaint_feather = max(0, min(3, int(req.get("inpaint_feather", 1))))
    bw_snap = bool(req.get("bw_snap", True))
    skip_white_bubbles = bool(req.get("skip_white_bubbles", False))
    expand_halo = bool(req.get("expand_white_halo", False))
    white_halo_px = max(0, min(20, int(req.get("white_halo_px", 12))))
    white_halo_luma = max(160.0, min(250.0, float(req.get("white_halo_luma", 205.0))))

    raw_boxes = req.get("boxes")
    detect_ms = 0.0
    if raw_boxes is None or req.get("auto_detect", False):
        box_items, detect_ms = run_detect(state, rgb, include_bubbles=include_bubbles)
    else:
        box_items = [
            {
                "id": idx,
                "bbox": [int(round(v)) for v in item["bbox"][:4]],
                "label": item.get("label", 2),
                "class_name": item.get("class_name", CLASS_NAMES.get(item.get("label", 2), "custom")),
            }
            for idx, item in enumerate(raw_boxes)
        ]

    box_tuples = [tuple(item["bbox"]) for item in box_items]
    box_mask = build_raw_box_mask(w, h, box_tuples) if box_tuples else None
    inpaint_metrics: list[dict[str, Any]] = []
    inpainted_pages: dict[tuple[str, str], np.ndarray] = {}
    resolved_sources: list[str] = []
    primary_source: str | None = None

    with state.lock:
        baseline_mask: np.ndarray | None = None
        if include_baseline and box_tuples:
            paddle_gen = state.get_paddle_gen()
            if paddle_gen is not None:
                text_boxes = [
                    tuple(item["bbox"]) for item in box_items if item.get("label") != 0
                ]
                baseline_mask = paddle_gen.build_mask(rgb, text_boxes)

        results_by_variant: dict[str, list[eval_masks.CropEvalResult]] = {}
        full_masks_arr: dict[str, np.ndarray] = {}
        full_overlays_b64: dict[str, str] = {}
        full_masks_b64: dict[str, str] = {}
        metrics_rows: list[dict[str, Any]] = []

        if box_mask is not None:
            box_overlay = eval_masks.blend_mask_overlay(
                rgb, box_mask, BOX_MASK_COLOR, alpha=overlay_alpha
            )
            full_overlays_b64["box"] = encode_rgb_b64(box_overlay)
            full_masks_b64["box"] = encode_rgb_b64(box_mask)

        for variant in variants:
            if variant == "distill":
                model, load_ms = state.get_distill()
                if model is None:
                    raise FileNotFoundError(
                        "Missing comic-text-mask-distill-int8.onnx in weights/distill/"
                    )
                predict_fn = lambda m, crop: m.predict_crop(crop)
            else:
                predict_mod, model, load_ms = state.get_birefnet(variant)
                predict_fn = predict_mod.predict_mask

            eval_masks.reset_vram_peak(state.device)
            full_mask, crop_results, total_page_ms = eval_masks.run_variant_on_page(
                rgb=rgb,
                boxes=box_tuples,
                predict_fn=predict_fn,
                model=model,
                crop_pad=crop_pad,
                device=state.device,
                page_name="interactive",
            )
            applied_halo_px = 0
            if expand_halo and white_halo_px > 0 and variant in STROKE_MASK_SOURCES and crop_results:
                full_mask, crop_results, halo_ms = _apply_halo_expansion_to_results(
                    rgb=rgb,
                    crop_results=crop_results,
                    max_halo_px=white_halo_px,
                    white_luma=white_halo_luma,
                )
                total_page_ms += halo_ms
                applied_halo_px = white_halo_px
            results_by_variant[variant] = crop_results
            full_masks_arr[variant] = full_mask
            full_masks_b64[variant] = encode_rgb_b64(full_mask)
            overlay = eval_masks.build_full_page_overlay(
                rgb, full_mask, crop_results, variant, overlay_alpha
            )
            full_overlays_b64[variant] = encode_rgb_b64(overlay)

            fg_px, base_fg_px, delta_px, delta_pct, iou = eval_masks.compute_baseline_metrics(
                full_mask, baseline_mask
            )
            lats = np.array([c.latency_ms for c in crop_results], dtype=np.float64) if crop_results else np.array([0.0])
            metrics_rows.append(
                {
                    "variant": variant,
                    "halo_px": applied_halo_px,
                    "device": state.device,
                    "load_ms": round(load_ms, 1),
                    "detect_ms": round(detect_ms, 1),
                    "num_crops": len(crop_results),
                    "empty_masks": sum(1 for c in crop_results if c.used_fallback),
                    "lat_min_ms": round(float(np.min(lats)), 1),
                    "lat_median_ms": round(float(np.median(lats)), 1),
                    "lat_p95_ms": round(float(np.percentile(lats, 95)), 1),
                    "lat_max_ms": round(float(np.max(lats)), 1),
                    "total_page_ms": round(total_page_ms, 1),
                    "peak_ram_mb": round(eval_masks.get_peak_ram_mb(), 1),
                    "peak_vram_mb": round(eval_masks.get_peak_vram_mb(state.device), 1),
                    "fg_pixels": fg_px,
                    "baseline_fg_pixels": base_fg_px,
                    "fg_area_delta_px": delta_px,
                    "fg_area_delta_pct": None if delta_pct is None else round(delta_pct, 2),
                    "pixel_iou": None if iou is None else round(iou, 4),
                }
            )

        if baseline_mask is not None:
            base_overlay = eval_masks.blend_mask_overlay(
                rgb, baseline_mask, eval_masks.BASELINE_COLOR, alpha=overlay_alpha
            )
            full_overlays_b64["baseline"] = encode_rgb_b64(base_overlay)
            full_masks_b64["baseline"] = encode_rgb_b64(baseline_mask)

        if (include_aot or include_hayai) and box_tuples:
            target_masks = _resolve_inpaint_targets(
                req, full_masks_arr, baseline_mask, box_mask
            )
            resolved_sources = [src for src, _ in target_masks]
            if resolved_sources:
                primary_source = (
                    inpaint_mask_source
                    if inpaint_mask_source in resolved_sources
                    else resolved_sources[0]
                )

            aot_pair = state.get_aot() if include_aot else (None, 0.0)
            hayai_pair = state.get_hayai() if include_hayai else (None, 0.0)

            for mask_src, target_mask in target_masks:
                dilate_px = stroke_dilate if mask_src in STROKE_MASK_SOURCES else inpaint_dilate
                src_halo_px = white_halo_px if (expand_halo and mask_src in STROKE_MASK_SOURCES) else 0
                if aot_pair[0] is not None:
                    aot_rgb, aot_stats = aot_pair[0].inpaint_with_stats(
                        rgb=rgb,
                        raw_mask_u8=target_mask,
                        mask_source=mask_src,
                        dilate_px=dilate_px,
                        feather_px=inpaint_feather,
                        bw_snap=bw_snap,
                        skip_white_bubbles=skip_white_bubbles,
                    )
                    inpainted_pages[("aot", mask_src)] = aot_rgb
                    aot_b64 = encode_rgb_b64(aot_rgb)
                    full_overlays_b64[f"aot:{mask_src}"] = aot_b64
                    if mask_src == primary_source:
                        full_overlays_b64["aot"] = aot_b64
                    inpaint_metrics.append(
                        _format_inpaint_metric(aot_stats, aot_pair[1], dilate_px, halo_px=src_halo_px)
                    )

                if hayai_pair[0] is not None:
                    hayai_rgb, hayai_stats = hayai_pair[0].inpaint_page(
                        rgb_u8=rgb,
                        raw_mask_u8=target_mask,
                        mask_source=mask_src,
                        dilate_px=dilate_px,
                        feather_px=inpaint_feather,
                        bw_snap=bw_snap,
                        skip_white_bubbles=skip_white_bubbles,
                    )
                    inpainted_pages[("hayai", mask_src)] = hayai_rgb
                    hayai_b64 = encode_rgb_b64(hayai_rgb)
                    full_overlays_b64[f"hayai:{mask_src}"] = hayai_b64
                    if mask_src == primary_source:
                        full_overlays_b64["hayai"] = hayai_b64
                    inpaint_metrics.append(
                        _format_inpaint_metric(hayai_stats, hayai_pair[1], dilate_px, halo_px=src_halo_px)
                    )

    crops_payload: list[dict[str, Any]] = []
    if results_by_variant:
        ref_variant = (
            "distill"
            if "distill" in results_by_variant
            else ("coverage" if "coverage" in results_by_variant else variants[0])
        )
        crop_specs = [
            (item.index, item.orig_box, item.crop_box)
            for item in results_by_variant[ref_variant]
        ]
    else:
        crop_specs = []
        for idx, raw_box in enumerate(box_tuples):
            clamped = eval_masks.clamp_and_pad_box(raw_box, w, h, crop_pad)
            if clamped is not None:
                crop_specs.append((idx, clamped[0], clamped[1]))

    for pos_idx, (box_idx, orig_box, crop_box) in enumerate(crop_specs):
        cx1, cy1, cx2, cy2 = crop_box
        ox1, oy1, ox2, oy2 = orig_box
        crop_rgb = rgb[cy1:cy2, cx1:cx2].copy()
        orig_vis = crop_rgb.copy()
        cv2.rectangle(
            orig_vis,
            (ox1 - cx1, oy1 - cy1),
            (max(ox1 - cx1, ox2 - cx1 - 1), max(oy1 - cy1, oy2 - cy1 - 1)),
            (34, 197, 94),
            1,
        )
        entry: dict[str, Any] = {
            "index": box_idx,
            "orig_box": list(orig_box),
            "crop_box": list(crop_box),
            "width": cx2 - cx1,
            "height": cy2 - cy1,
            "orig_b64": encode_rgb_b64(orig_vis),
            "variants": {},
            "inpaints": {},
        }
        if box_mask is not None:
            box_vis = eval_masks.blend_mask_overlay(
                crop_rgb, box_mask[cy1:cy2, cx1:cx2], BOX_MASK_COLOR, alpha=overlay_alpha
            )
            entry["box_b64"] = encode_rgb_b64(box_vis)
        if baseline_mask is not None:
            base_vis = eval_masks.blend_mask_overlay(
                crop_rgb,
                baseline_mask[cy1:cy2, cx1:cx2],
                eval_masks.BASELINE_COLOR,
                alpha=overlay_alpha,
            )
            entry["baseline_b64"] = encode_rgb_b64(base_vis)

        for variant in variants:
            res = results_by_variant[variant][pos_idx]
            color = eval_masks.VARIANT_COLORS.get(variant, eval_masks.COVERAGE_COLOR)
            vis = eval_masks.blend_mask_overlay(crop_rgb, res.mask, color, alpha=overlay_alpha)
            entry["variants"][variant] = {
                "overlay_b64": encode_rgb_b64(vis),
                "latency_ms": round(res.latency_ms, 1),
                "used_fallback": res.used_fallback,
                "fg_pixels": int(np.count_nonzero(res.mask)),
            }

        for (engine_key, mask_src), page_rgb in inpainted_pages.items():
            crop_b64 = encode_rgb_b64(page_rgb[cy1:cy2, cx1:cx2])
            entry["inpaints"][f"{engine_key}:{mask_src}"] = crop_b64
            if mask_src == primary_source:
                entry[f"{engine_key}_b64"] = crop_b64

        crops_payload.append(entry)

    payload = {
        "width": w,
        "height": h,
        "boxes": box_items,
        "full_overlays": full_overlays_b64,
        "full_masks": full_masks_b64,
        "crops": crops_payload,
        "metrics": metrics_rows,
        "inpaint_metrics": inpaint_metrics,
        "inpaint_mask_source": primary_source,
        "inpaint_mask_sources": resolved_sources,
    }
    _persist_latest_metrics(payload)
    return payload


def make_handler(state: EvalEngineState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[{self.log_date_time_string()}] {fmt % args}\n")

        def _send(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status: int, body: dict[str, Any]) -> None:
            self._send(status, "application/json; charset=utf-8", json.dumps(body).encode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                html = (SCRIPT_DIR / "index.html").read_bytes()
                self._send(200, "text/html; charset=utf-8", html)
            elif path == "/api/status":
                loaded = sorted(state.birefnet_models.keys())
                if state.distill_masker is not None:
                    loaded.append("distill")
                self._json(
                    200,
                    {
                        "status": "ready",
                        "device": state.device,
                        "weights": state.available_weights(),
                        "loaded_variants": loaded,
                    },
                )
            elif path == "/api/sample":
                rgb = get_sample_image()
                h, w = rgb.shape[:2]
                self._json(
                    200,
                    {
                        "image_b64": encode_rgb_b64(rgb),
                        "width": w,
                        "height": h,
                    },
                )
            else:
                self._json(404, {"error": f"Unknown endpoint {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._json(400, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if path == "/api/detect":
                    if "image_b64" not in req:
                        self._json(400, {"error": "Missing image_b64"})
                        return
                    rgb = decode_image_b64(req["image_b64"])
                    boxes, detect_ms = run_detect(
                        state, rgb, include_bubbles=bool(req.get("include_bubbles", False))
                    )
                    self._json(200, {"boxes": boxes, "detect_ms": round(detect_ms, 1)})
                elif path == "/api/run":
                    if "image_b64" not in req:
                        self._json(400, {"error": "Missing image_b64"})
                        return
                    self._json(200, run_pipeline(state, req))
                else:
                    self._json(404, {"error": f"Unknown endpoint {path}"})
            except Exception as exc:
                self._json(500, {"error": str(exc)})

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--threads", type=int, default=4, help="ONNX intra_op_num_threads for Hayai Nano (default: 4)")
    parser.add_argument("--weights-dir", type=Path, default=SCRIPT_DIR / "weights")
    parser.add_argument("--preload", choices=("none", "coverage", "glyph", "distill", "both", "all"), default="none")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = eval_masks.resolve_device(args.device)
    state = EvalEngineState(args.weights_dir.resolve(), device=device, intra_threads=args.threads)

    if args.preload != "none":
        preload_map = {
            "both": ["coverage", "glyph"],
            "all": ["distill", "coverage", "glyph"],
        }
        variants = preload_map.get(args.preload, [args.preload])
        for v in variants:
            print(f"[preload] loading {v} on {device}...", flush=True)
            if v == "distill":
                state.get_distill()
            else:
                state.get_birefnet(v)

    url = f"http://{args.host}:{args.port}"
    print(f"BiRefNet Eval Studio listening on {url} (device={device})", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
