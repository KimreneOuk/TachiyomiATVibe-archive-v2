"""MCV2 official plain baseline — SAME weights as the enhanced engine.

Plain model + FFDNet denoiser pass only: no deherron, no CLIP hints, no
per-panel/tiled paths, no post chain. Comparing Enhanced vs this isolates
the PIPELINE effect (same official PyTorch weights); comparing against
mangalight additionally mixes in the different ONNX weights.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import COLORCOMIC_WEIGHTS
from engines.image_codec import encode_png_bgr
from engines.mcv2_enhanced import VRAM_NEED_BYTES

# `core.*` resolves because importing any engines module puts the vendored
# ColorComic clone on sys.path (engines/__init__.py).
from core.ml_colorizer import MangaColorizer  # noqa: E402

SIZES = (512, 576, 640, 768, 896, 1024)


@dataclass
class Mcv2OfficialParams:
    infer_size: int = 768
    denoise_sigma: int = 15       # 0 = skip FFDNet

    def errors(self) -> list[str]:
        bad = []
        if self.infer_size not in SIZES:
            bad.append(f"infer_size must be one of {SIZES}")
        if not 0 <= self.denoise_sigma <= 255:
            bad.append("denoise_sigma must be 0..255")
        return bad


def parse_mcv2official_params(form) -> tuple[Mcv2OfficialParams, list[str]]:
    def flt(name, default):
        raw = (form.get(name) or "").strip()
        try:
            return float(raw)
        except ValueError:
            return default

    p = Mcv2OfficialParams(
        infer_size=int(flt("off_infer_size", 768)),
        denoise_sigma=int(flt("off_denoise_sigma", 15)),
    )
    return p, p.errors()


class Mcv2OfficialService:
    def __init__(self, weights_dir: Path = COLORCOMIC_WEIGHTS):
        self._weights_dir = weights_dir
        self._colorizer: MangaColorizer | None = None
        self.target_device = "auto"
        self.device_note = ""
        self.last_load_secs = 0.0

    def _resolve_device(self) -> str:
        import torch

        want = self.target_device
        if want == "auto":
            want = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_note = ""
        if want == "cuda":
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            if free < VRAM_NEED_BYTES:
                want = "cpu"
                self.device_note = "generator on CPU (GPU memory busy)"
        return want

    def _ensure_colorizer(self):
        if self._colorizer is not None:
            return
        t0 = time.time()
        self._colorizer = MangaColorizer(
            device=self._resolve_device(),
            generator_path=str(self._weights_dir / "generator.zip"),
            extractor_path=str(self._weights_dir / "extractor.pth"),
            denoiser_weights_dir=str(self._weights_dir / "denoiser"),
        )
        self.last_load_secs = round(time.time() - t0, 1)

    def estimate_mb(self) -> int:
        gen = self._weights_dir / "generator.zip"
        den = self._weights_dir / "denoiser" / "net_rgb.pth"
        total = (gen.stat().st_size if gen.exists() else 130_000_000)
        total += (den.stat().st_size if den.exists() else 3_500_000)
        return int(total / (1024 * 1024))

    def resident(self) -> bool:
        return self._colorizer is not None

    def park(self, device: str):
        """Move the generator and denoiser to ``device``; nothing is forgotten."""
        if self._colorizer is not None:
            self._colorizer.to_device(device)

    def unload(self):
        if self._colorizer is not None:
            self._colorizer.unload()
        self._colorizer = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def denoise_bgr(self, bgr: np.ndarray, sigma: int) -> np.ndarray:
        """FFDNet pass with the same denoiser instance colorize() uses."""
        return self._colorizer._model.denoiser.get_denoised_image(
            bgr, sigma=sigma, max_edge=None)

    def run(self, image_bytes: bytes, p: Mcv2OfficialParams, progress,
            stage_sink=None) -> tuple[dict, bytes]:
        self._ensure_colorizer()
        t0 = time.time()
        src = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if src is None:
            raise ValueError("unreadable image")
        progress(0, 1, "colorizing")
        if stage_sink is not None and p.denoise_sigma > 0:
            # Draft-refine observability: denoise once up front (full-res) and
            # hand each pipeline stage to the sink; the model then sees sigma=0.
            progress(0, 1, "ffdnnet")
            denoised = self.denoise_bgr(src, p.denoise_sigma)
            stage_sink("ffdnnet", denoised)
            result = self._colorizer.colorize(denoised, size=p.infer_size,
                                              denoise_sigma=0)
        else:
            result = self._colorizer.colorize(src, size=p.infer_size,
                                              denoise_sigma=p.denoise_sigma)
        if stage_sink is not None:
            stage_sink("mcv2_draft", result)
        return {
            "seconds": round(time.time() - t0, 1),
            "pipeline": "official mc-v2 plain",
            "weights": "official mc-v2 PyTorch + FFDNet (upstream GDrive)",
            "infer_size": p.infer_size,
            "denoise_sigma": p.denoise_sigma,
            "post": "none (plain baseline)",
            "device": self._colorizer.device_name + (f" ({self.device_note})" if self.device_note else ""),
            "content": f"{result.shape[1]}x{result.shape[0]}",
        }, encode_png_bgr(result)
