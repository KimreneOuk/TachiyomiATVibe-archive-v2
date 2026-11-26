"""Manga Light desktop engine with two accurately-labeled recipes.

`branch` (default) — the app's ORIGINAL+FFDNET/NONE pipeline, ported from
MangaLightHybridColorizationEngine (branch debf7319): cap source to long side
<=1200 -> FFDNet denoise at capped native res -> AreaResampler to 512x512
(the engine's SIZE) -> samRgb bilinear upsample to 1024^2 -> SAM encoder ->
generator (L_bw = luma*2-1) -> shared ink-aware Variant C combine back to the
source resolution. The device engine runs LiteRT NPU/GPU stages; desktop uses
the original ONNX pair, which upstream proves numerically equivalent.

`upstream` — the author's standalone inference.py (vendored at
engines/mangalight_upstream/, unmodified upstream code), loaded fresh per call
(grayscale -> infer_size square INTER_AREA -> SAM -> generator -> Lanczos4
upscale, no ink combine). Kept for comparison and labeled as such in the UI.
"""
import importlib.util
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import FFDNET_ONNX, MANGALIGHT_UPSTREAM, MANGALIGHT_WEIGHTS_DIR
from engines.image_codec import encode_png_bgr
from engines.mcv2_ops import area_resample, combine_with_source, cap_resolution, ffdnet_denoise

SIZE = 512  # MangaLightHybridColorizationEngine.SIZE
DENOISE_MODES = ("FFDNET", "NONE")
RECIPES = ("branch", "upstream")
INFER_SIZES = (512, 640, 768, 896, 1024)


@dataclass
class MangaLightParams:
    recipe: str = "branch"
    denoise_mode: str = "FFDNET"
    infer_size: int = 768
    use_sam: bool = True

    def errors(self) -> list[str]:
        bad = []
        if self.recipe not in RECIPES:
            bad.append(f"recipe must be one of {RECIPES}")
        if self.denoise_mode not in DENOISE_MODES:
            bad.append(f"denoise_mode must be one of {DENOISE_MODES}")
        if self.infer_size not in INFER_SIZES:
            bad.append(f"infer_size must be one of {INFER_SIZES}")
        return bad


def parse_mangalight_params(form) -> tuple[MangaLightParams, list[str]]:
    def num(name, default):
        raw = (form.get(name) or "").strip()
        if raw == "":
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    p = MangaLightParams(
        recipe=(form.get("ml_recipe") or "branch").strip().lower(),
        denoise_mode=(form.get("ml_denoise_mode") or form.get("denoise_mode") or "FFDNET").strip().upper(),
        infer_size=num("infer_size", 768),
        use_sam=(form.get("use_sam") or "true").strip().lower() not in ("false", "0", "off"),
    )
    return p, p.errors()


class MangaLightService:
    def __init__(self, models_dir: Path = MANGALIGHT_WEIGHTS_DIR,
                 ffdnet_onnx: Path = FFDNET_ONNX,
                 upstream_inference_py: Path = MANGALIGHT_UPSTREAM):
        self._models_dir = models_dir
        self._ffdnet_onnx = ffdnet_onnx
        self._upstream = upstream_inference_py
        self._gen = None
        self._sam = None
        self._ffdnet = None

    def ensure_loaded(self):
        if self._gen is not None:
            return
        import onnxruntime as ort

        t0 = time.time()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self._gen = ort.InferenceSession(str(self._models_dir / "v6_generator.onnx"), so, providers=["CPUExecutionProvider"])
        self._sam = ort.InferenceSession(str(self._models_dir / "v6_sam_encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self._ffdnet = ort.InferenceSession(str(self._ffdnet_onnx), so, providers=["CPUExecutionProvider"])
        self.last_load_secs = round(time.time() - t0, 1)

    def estimate_mb(self) -> int:
        return int((self._models_dir / "v6_generator.onnx").stat().st_size / (1024 * 1024)
                   + (self._models_dir / "v6_sam_encoder.onnx").stat().st_size / (1024 * 1024))

    def resident(self) -> bool:
        return self._gen is not None

    def unload(self):
        """Drop ORT sessions; RAM is freed when the sessions are collected."""
        self._gen = None
        self._sam = None
        self._ffdnet = None
        import gc

        gc.collect()

    def run(self, image_bytes: bytes, p: MangaLightParams, progress) -> tuple[dict, bytes]:
        self.ensure_loaded()
        if p.recipe == "upstream":
            return self._run_upstream(image_bytes, p, progress)
        return self._run_branch(image_bytes, p, progress)

    # ---------------------------------------------------- branch (app pipeline)

    def _run_branch(self, image_bytes: bytes, p: MangaLightParams, progress) -> tuple[dict, bytes]:
        t0 = time.time()
        src_bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if src_bgr is None:
            raise ValueError("unreadable image")

        progress(0, 1, "denoising" if p.denoise_mode == "FFDNET" else "resampling")
        denoise_bgr, dw, dh = cap_resolution(src_bgr)
        if p.denoise_mode == "FFDNET":
            gray = ffdnet_denoise(self._ffdnet, denoise_bgr)
        else:
            gray = cv2.cvtColor(denoise_bgr, cv2.COLOR_BGR2GRAY)
        luma = area_resample(gray, SIZE, SIZE).astype(np.float32) / 255.0

        progress(0, 1, "sam")
        rgb1024 = sam_rgb(luma)  # (1024,1024,3); the ONNX encoder wants NCHW
        sam_out = self._sam.run(None, {"rgb_input": rgb1024.transpose(2, 0, 1)[np.newaxis].astype(np.float32)})
        level0, level1 = sam_out[0], sam_out[1]  # NCHW from the ONNX encoder

        progress(0, 1, "generating")
        l_bw = (luma * 2.0 - 1.0)[np.newaxis, np.newaxis].astype(np.float32)
        wd14 = np.zeros((1, 1024), np.float32)
        pred = self._gen.run(None, {
            "L_bw": l_bw, "sam_level0": level0, "sam_level1": level1, "wd14_embedding": wd14,
        })[0]
        work = np.clip(pred[0].transpose(1, 2, 0), -1.0, 1.0) * 0.5 + 0.5

        progress(0, 1, "combining")
        merged = combine_with_source(src_bgr, work.astype(np.float32))
        return {
            "seconds": round(time.time() - t0, 1),
            "recipe": "branch (app ORIGINAL)",
            "denoise_mode": p.denoise_mode,
            "denoise_res": f"{dw}x{dh}",
            "work": f"{SIZE}x{SIZE}",
        }, encode_png_bgr(merged)

    # ------------------------------------------------- upstream (author recipe)

    def _run_upstream(self, image_bytes: bytes, p: MangaLightParams, progress) -> tuple[dict, bytes]:
        t0 = time.time()
        spec = importlib.util.spec_from_file_location("ml_inference", self._upstream)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        progress(0, 1, "generating")
        with tempfile.TemporaryDirectory(prefix="mlight_") as tmp:
            src = Path(tmp) / "input.png"
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            src.write_bytes(image_bytes)
            _, elapsed, _ = mod.process_image(
                src, self._gen, self._sam, out_dir, p.use_sam, infer_size=p.infer_size,
            )
            out_bytes = (out_dir / src.name).read_bytes()
        return {
            "seconds": round(time.time() - t0, 1),
            "recipe": "upstream (author)",
            "model_seconds": round(elapsed, 1),
            "infer_size": p.infer_size,
            "sam": p.use_sam,
        }, out_bytes


def sam_rgb(luma: np.ndarray) -> np.ndarray:
    """Exact port of MangaLightHybridColorizationEngine.samRgb: bilinear 512^2
    luma [0,1] -> (1024,1024,3) with the gray value in all three channels."""
    output = np.empty((1024 * 1024, 3), np.float32)
    ys = np.arange(1024)
    fy = (ys + 0.5) / 2.0 - 0.5
    base_y = np.floor(fy).astype(np.int64)
    y0 = np.clip(base_y, 0, SIZE - 1)
    y1 = np.clip(base_y + 1, 0, SIZE - 1)
    wy = np.clip(fy - np.floor(fy), 0.0, 1.0)
    fx = (np.arange(1024) + 0.5) / 2.0 - 0.5
    base_x = np.floor(fx).astype(np.int64)
    x0 = np.clip(base_x, 0, SIZE - 1)
    x1 = np.clip(base_x + 1, 0, SIZE - 1)
    wx = np.clip(fx - np.floor(fx), 0.0, 1.0)
    for yi in range(1024):
        top = luma[y0[yi], x0] * (1 - wx) + luma[y0[yi], x1] * wx
        bottom = luma[y1[yi], x0] * (1 - wx) + luma[y1[yi], x1] * wx
        value = top * (1 - wy[yi]) + bottom * wy[yi]
        output[yi * 1024:(yi + 1) * 1024, 0] = value
        output[yi * 1024:(yi + 1) * 1024, 1] = value
        output[yi * 1024:(yi + 1) * 1024, 2] = value
    return output.reshape(1024, 1024, 3)
