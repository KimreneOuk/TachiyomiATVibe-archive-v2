"""MCV2 enhanced engine — ColorComic's quality pipeline for the test bench.

Runs the manga-colorization-v2 PyTorch stack from the ColorComic clone
vendored under colorcomic/ (imported in place via engines/__init__):
PyTorch generator + FFDNet denoiser, screentone pre-cleaning (deherron),
tiled / per-panel inference, CLIP zero-shot guided hint dots, the fused LAB
post-processing chain, cross-run chroma consistency + per-character
color memory, and the page quality scorer.

License note: ColorComic wrapper code is MIT; the FFDNet denoising code
it vendors is GPL-3.0 (Tassano) and the mc-v2 networks keep the upstream
license. We import from the clone's own location and distribute nothing.

Bench deltas vs upstream (each disclosed verbatim in run meta):
- saturation < 1: upstream's vibrance guard skips sub-1.0 factors, so the
  bench applies an explicit linear chroma reduction after the stock chain.
- coverage fill: upstream per-panel composites only detected panel rects,
  leaving margin art / captions gray; the bench can paste a full-page
  simple-pass result into the uncovered non-white remainder.
- tiled hints: upstream's tiled path drops hint points; the bench subclass
  remaps them per tile. Panels larger than tile_size under ultra still go
  through the upstream hintless tiled path.
- sessions are keyed per upload (chapter = same document), not global.
"""
import dataclasses
import gc
import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from config import COLORCOMIC_DIR, COLORCOMIC_WEIGHTS
from engines.image_codec import encode_png_bgr

WEIGHTS_DIR = COLORCOMIC_WEIGHTS

from core.ml_colorizer import MangaColorizer  # noqa: E402
from core.presets import get_quality, get_style  # noqa: E402
from core.quality_score import evaluate as evaluate_quality  # noqa: E402

STYLES = ("neutral", "manhwa", "webtoon", "shonen", "seinen", "watercolor", "marvel", "pulp")
QUALITIES = ("draft", "standard", "ultra")

# ColorComic reads a handful of attributes off its Config object; the test
# bench has no env-driven config, so provide the shipped defaults verbatim.
_SHIM_CONFIG = SimpleNamespace(
    LLM_DIRECTOR=False,  # text-LLM color director not ported (needs an API key)
    OPENROUTER_DIRECTOR_MODEL="",
    OPENROUTER_API_URL="http://127.0.0.1:9.invalid",
    DIRECTOR_TIMEOUT=5,
    COLOR_TRANSFER_STRENGTH=0.5,
    CHARACTER_BLEND_STRENGTH=0.55,
)

VRAM_NEED_BYTES = 1_700_000_000  # generator peak 1.0 GiB + headroom


@dataclass
class Mcv2EnhParams:
    style: str = "neutral"
    quality: str = "standard"
    hints: bool = True
    deherron: bool = True
    deherron_strength: float = 0.55
    denoise_sigma: int = -1        # -1 = style preset default
    saturation: float = 0.0        # 0 = style preset; <1 linear reduction, >1 upstream vibrance
    warm_shift: float = 0.0        # added to preset shift (yellow +)
    red_shift: float = 0.0         # added to preset shift (red +)
    cel: float = -1.0              # -1 = style preset; 0..1
    l_channel: bool = True
    guided_filter: bool = True
    hard_masks: bool = True
    neutral_preservation: bool = True
    skin_correction: bool = True
    coverage_fill: bool = True     # colorize margin art / captions outside panels
    consistency: bool = True       # cross-run chroma anchor + character memory
    chain: bool = False            # continue the most recent session (chapter pages)
    reset_session: bool = False
    ref_hints: list | None = None  # Reference character hint points [(xn, yn, (r, g, b), patch_size)]
    stage_inspection: bool = False
    single_panel: bool = False

    def errors(self) -> list[str]:
        bad = []
        if self.style not in STYLES:
            bad.append(f"style must be one of {STYLES}")
        if self.quality not in QUALITIES:
            bad.append(f"quality must be one of {QUALITIES}")
        if not 0.0 <= self.deherron_strength <= 1.0:
            bad.append("deherron_strength must be within [0, 1]")
        if self.denoise_sigma not in (-1, *range(0, 256)):
            bad.append("denoise_sigma must be -1 (preset) or 0..255")
        if not 0.0 <= self.saturation <= 2.5:
            bad.append("saturation must be 0 (preset) or 0..2.5")
        if not -20.0 <= self.warm_shift <= 20.0:
            bad.append("warm_shift must be within [-20, 20]")
        if not -20.0 <= self.red_shift <= 20.0:
            bad.append("red_shift must be within [-20, 20]")
        if not -1.0 <= self.cel <= 1.0:
            bad.append("cel must be -1 (preset) or 0..1")
        return bad


def parse_mcv2enh_params(form) -> tuple[Mcv2EnhParams, list[str]]:
    def flt(name, default):
        raw = (form.get(name) or "").strip()
        try:
            return float(raw)
        except ValueError:
            return default

    def boolean(name, default):
        """Absent field -> declared default (never silently true)."""
        raw = form.get(name)
        if raw is None:
            return default
        return str(raw).strip().lower() not in ("false", "0", "off")

    p = Mcv2EnhParams(
        style=(form.get("enh_style") or "neutral").strip().lower(),
        quality=(form.get("enh_quality") or "standard").strip().lower(),
        hints=boolean("enh_hints", True),
        deherron=boolean("enh_deherron", True),
        deherron_strength=flt("enh_deherron_strength", 0.55),
        denoise_sigma=int(flt("enh_denoise_sigma", -1)),
        saturation=flt("enh_saturation", 0.0),
        warm_shift=flt("enh_warm_shift", 0.0),
        red_shift=flt("enh_red_shift", 0.0),
        cel=flt("enh_cel", -1.0),
        l_channel=boolean("enh_l_channel", True),
        guided_filter=boolean("enh_guided_filter", True),
        hard_masks=boolean("enh_hard_masks", True),
        neutral_preservation=boolean("enh_neutral", True),
        skin_correction=boolean("enh_skin", True),
        coverage_fill=boolean("enh_fill", True),
        consistency=boolean("enh_consistency", True),
        chain=boolean("enh_chain", False),
        reset_session=boolean("enh_reset", False),
        single_panel=boolean("enh_single_panel", False),
    )
    return p, p.errors()


def _override_style(style_key: str, p: Mcv2EnhParams):
    """Style preset with per-run knob overrides applied."""
    s = get_style(style_key)
    changes = {}
    if p.saturation >= 1.0:
        changes["saturation_boost"] = p.saturation
    elif 0.0 < p.saturation < 1.0:
        # True attenuation (review fix): bypass the preset vibrance boost so
        # the bench linear reduction below works on unboosted chroma —
        # keeping the preset boost first would net 1.25*x, not x*0.6.
        changes["saturation_boost"] = 1.0
    if p.cel >= 0:
        changes["cel_flatten"] = p.cel
    if p.warm_shift:
        changes["chroma_warm_shift"] = s.chroma_warm_shift + p.warm_shift
    if p.red_shift:
        changes["chroma_red_shift"] = s.chroma_red_shift + p.red_shift
    return dataclasses.replace(s, **changes) if changes else s


def _apply_chroma_scale(image_bgr: np.ndarray, factor: float) -> np.ndarray:
    """Linear chroma reduction toward gray — the bench path for vibrance < 1
    (upstream's guard skips factors below 1.0 entirely)."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 1] = 128.0 + (lab[:, :, 1] - 128.0) * factor
    lab[:, :, 2] = 128.0 + (lab[:, :, 2] - 128.0) * factor
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


class _EnhColorizer(MangaColorizer):
    """Bench subclass of the upstream wrapper.

    Adds: (1) tiled path keeps hint points — upstream drops them (tile-local
    remap, same math as the per-panel remap); (2) per-panel coverage fill —
    upstream composites only detected panel rects, so margin art / captions
    outside panels would stay gray. Both are OFF unless this bench sets the
    instance flags, so a plain instance behaves exactly like upstream.
    """

    def __init__(self, *args, **kwargs):
        self._bench_tile_hints = None
        self._bench_fill = False
        self._fill_note = ""
        super().__init__(*args, **kwargs)

    def _colorize_at_size(self, rgb: np.ndarray, size: int,
                          denoise_sigma: int,
                          hint_points=None) -> np.ndarray:
        import torch

        with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=self._device.type == "cuda"):
            self._model.set_image(rgb, size=size,
                                  apply_denoise=denoise_sigma > 0,
                                  denoise_sigma=denoise_sigma)
            if hint_points:
                hint, mask = self._build_hint_arrays(
                    rgb.shape[0], rgb.shape[1], size, hint_points, lineart_rgb=rgb)
                self._model.update_hint(hint, mask)
            return self._model.colorize()

    @staticmethod
    def _hints_for_panel(hint_points, panel, page_w: int, page_h: int):
        """Remap page-normalized hint points (3-tuple or 4-tuple) into panel-normalized coords."""
        if not hint_points:
            return None
        from ref_character_consistency import HintPoint
        remapped = []
        for pt in hint_points:
            if len(pt) >= 4:
                xn, yn, rgb, patch_size = pt[:4]
                is_4 = True
            else:
                xn, yn, rgb = pt
                patch_size = 7
                is_4 = False
            px = xn * page_w
            py = yn * page_h
            if (panel.x <= px < panel.x + panel.width
                    and panel.y <= py < panel.y + panel.height):
                rx = (px - panel.x) / panel.width
                ry = (py - panel.y) / panel.height
                lbl = getattr(pt, "label", None)
                msk = getattr(pt, "mask", None)
                if msk is not None and isinstance(msk, np.ndarray) and msk.ndim == 2:
                    if msk.shape[:2] == (page_h, page_w):
                        panel_msk = msk[panel.y:panel.y + panel.height, panel.x:panel.x + panel.width]
                    else:
                        panel_msk = msk
                else:
                    panel_msk = None
                if is_4 or lbl is not None:
                    remapped.append(HintPoint(rx, ry, rgb, patch_size, label=lbl, mask=panel_msk))
                else:
                    remapped.append((rx, ry, rgb))
        return remapped or None

    @staticmethod
    def _build_hint_arrays(h: int, w: int, size: int, hint_points: list, lineart_rgb: np.ndarray | None = None):
        if h < w:
            ratio = h / (size * 1.5)
            rh = int(size * 1.5)
            rw = int(np.ceil(w / ratio))
            ph, pw = rh, rw + ((-rw) % 32)
        else:
            ratio = w / size
            rw = size
            rh = int(np.ceil(h / ratio))
            ph, pw = rh + ((-rh) % 32), rw

        hint = np.full((ph, pw, 3), 128, dtype=np.uint8)
        mask = np.zeros((ph, pw), dtype=np.uint8)

        # Compute ink, bubble, and gutter exclusion mask on model grid if lineart_rgb is provided
        ink_grid = None
        if lineart_rgb is not None:
            from ref_character_consistency import bubble_mask, gutter_mask
            gray_in = cv2.cvtColor(lineart_rgb, cv2.COLOR_RGB2GRAY)
            gray_grid = cv2.resize(gray_in, (rw, rh), interpolation=cv2.INTER_AREA)
            ink_m = (gray_grid < 60)  # Strong ink threshold on model grid
            bub_m = bubble_mask(gray_grid)
            gut_m = gutter_mask(gray_grid)
            ink_grid = (ink_m | bub_m | gut_m)

        for pt in hint_points:
            if len(pt) == 3:
                # Upstream legacy CLIP circle parity (no ink carving, cv2.circle radius 4)
                xn, yn, (r, g, b) = pt
                px = min(rw - 1, max(0, int(xn * rw)))
                py = min(rh - 1, max(0, int(yn * rh)))
                cv2.circle(hint, (px, py), 4, (int(r), int(g), int(b)), -1)
                cv2.circle(mask, (px, py), 4, 255, -1)
            else:
                xn, yn, (r, g, b), patch_size = pt[:4]
                rad = max(1, patch_size // 2)
                px = min(rw - 1, max(0, int(xn * rw)))
                py = min(rh - 1, max(0, int(yn * rh)))
                x0 = max(0, px - rad)
                x1 = min(rw, px + rad + 1)
                y0 = max(0, py - rad)
                y1 = min(rh, py + rad + 1)
                cy = py - y0
                cx = px - x0

                if ink_grid is not None:
                    patch_ink = ink_grid[y0:y1, x0:x1]
                    non_ink = (~patch_ink).astype(np.uint8)
                    if not non_ink.any():
                        continue
                    # 4-connectivity prevents diagonal leakage across 1px diagonal lineart
                    num_labels, labels = cv2.connectedComponents(non_ink, connectivity=4)
                    target_label = labels[cy, cx]
                    if target_label == 0:
                        # Center pixel is on ink line; find 4-way adjacent non-ink component
                        found_lbl = 0
                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < labels.shape[0] and 0 <= nx < labels.shape[1]:
                                if labels[ny, nx] > 0:
                                    found_lbl = labels[ny, nx]
                                    break
                        target_label = found_lbl
                    if target_label > 0:
                        active = (labels == target_label)
                        # If hint point carries a region mask, clip to transformed model grid region
                        pt_mask = getattr(pt, "mask", None)
                        if pt_mask is not None and isinstance(pt_mask, np.ndarray) and pt_mask.ndim == 2:
                            if pt_mask.shape[:2] != (rh, rw):
                                grid_mask = cv2.resize(pt_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
                            else:
                                grid_mask = pt_mask
                            patch_reg = (grid_mask[y0:y1, x0:x1] > 0)
                            if patch_reg.any():
                                active = active & patch_reg
                        sub_hint = hint[y0:y1, x0:x1]
                        sub_mask = mask[y0:y1, x0:x1]
                        sub_hint[active] = (int(r), int(g), int(b))
                        sub_mask[active] = 255
                        hint[y0:y1, x0:x1] = sub_hint
                        mask[y0:y1, x0:x1] = sub_mask
                else:
                    hint[y0:y1, x0:x1] = (int(r), int(g), int(b))
                    mask[y0:y1, x0:x1] = 255
        return hint, mask

    def colorize(self, image, size=576, denoise_sigma=18, *, tiled=False,
                 tile_size=768, tile_overlap=96, per_panel=False,
                 panel_style="western", deherron=False, deherron_strength=0.6,
                 hint_points=None, coverage_fill=False):
        # Thread bench flags through instance state so the overridden tile /
        # panel methods see them without copying upstream's colorize().
        self._bench_tile_hints = hint_points if (tiled and not per_panel) else None
        self._bench_fill = bool(coverage_fill and per_panel)
        self._fill_note = ""
        try:
            return super().colorize(
                image, size, denoise_sigma, tiled=tiled, tile_size=tile_size,
                tile_overlap=tile_overlap, per_panel=per_panel,
                panel_style=panel_style, deherron=deherron,
                deherron_strength=deherron_strength, hint_points=hint_points)
        finally:
            self._bench_tile_hints = None
            self._bench_fill = False

    def _colorize_tiled(self, image, *, denoise_sigma, tile_size=768, overlap=96,
                        hint_points=None):
        if hint_points is None and self._bench_tile_hints:
            hint_points = self._bench_tile_hints
        if not hint_points:
            return super()._colorize_tiled(
                image, denoise_sigma=denoise_sigma, tile_size=tile_size, overlap=overlap)

        h, w = image.shape[:2]
        tile_size = max(384, (tile_size // 32) * 32)
        overlap = max(16, min(overlap, tile_size // 4))
        if h <= tile_size and w <= tile_size:
            return self._colorize_simple(image, size=tile_size,
                                         denoise_sigma=denoise_sigma,
                                         hint_points=hint_points)
        page_h, page_w = image.shape[:2]
        stride = tile_size - overlap

        def _origins(extent):
            if extent <= tile_size:
                return [0]
            origins = list(range(0, extent - tile_size, stride))
            origins.append(extent - tile_size)
            return sorted(set(origins))

        ys, xs = _origins(h), _origins(w)
        accum = np.zeros((h, w, 3), np.float32)
        weight = np.zeros((h, w, 1), np.float32)
        feather = self._tile_feather(tile_size, tile_size, overlap)
        for y in ys:
            for x in xs:
                tile_bgr = image[y:y + tile_size, x:x + tile_size]
                ph = tile_size - tile_bgr.shape[0]
                pw = tile_size - tile_bgr.shape[1]
                if ph > 0 or pw > 0:
                    tile_bgr = cv2.copyMakeBorder(tile_bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT)
                # Hint points inside the UNPADDED tile crop, normalized to it.
                use_h, use_w = tile_size - ph, tile_size - pw
                tile_hints = []
                for pt in hint_points:
                    if len(pt) >= 4:
                        xn, yn, rgb, patch_size = pt[:4]
                        is_4 = True
                    else:
                        xn, yn, rgb = pt
                        patch_size = 7
                        is_4 = False
                    px, py = xn * page_w, yn * page_h
                    if x <= px < x + use_w and y <= py < y + use_h:
                        from ref_character_consistency import HintPoint
                        lbl = getattr(pt, "label", None)
                        msk = getattr(pt, "mask", None)
                        if msk is not None and isinstance(msk, np.ndarray) and msk.ndim == 2:
                            if msk.shape[:2] == (page_h, page_w):
                                tile_msk = msk[y:y + use_h, x:x + use_w]
                            else:
                                tile_msk = msk
                        else:
                            tile_msk = None
                        if is_4 or lbl is not None:
                            tile_hints.append(HintPoint((px - x) / use_w, (py - y) / use_h, rgb, patch_size, label=lbl, mask=tile_msk))
                        else:
                            tile_hints.append(((px - x) / use_w, (py - y) / use_h, rgb))
                tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
                with self._lock:
                    out = self._safe_colorize(tile_rgb, tile_size, denoise_sigma,
                                              hint_points=tile_hints or None)
                out_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
                out_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)[:use_h, :use_w]
                tile_alpha = feather[:use_h, :use_w]
                accum[y:y + use_h, x:x + use_w] += out_bgr.astype(np.float32) * tile_alpha
                weight[y:y + use_h, x:x + use_w] += tile_alpha
        weight = np.maximum(weight, 1e-6)
        return np.clip(accum / weight, 0, 255).astype(np.uint8)

    def _colorize_per_panel(self, image, *, size, denoise_sigma, tiled,
                            tile_size, tile_overlap, panel_style, hint_points=None):
        out = super()._colorize_per_panel(
            image, size=size, denoise_sigma=denoise_sigma, tiled=tiled,
            tile_size=tile_size, tile_overlap=tile_overlap,
            panel_style=panel_style, hint_points=hint_points)
        if not self._bench_fill:
            return out
        panels = getattr(self, "_bench_detected_panels", None)
        if panels is None:
            from core.panel_detector import detect_panels
            try:
                panels = detect_panels(image, style=panel_style)
            except Exception:
                return out
        if not panels or len(panels) <= 1:
            return out
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = image.shape[:2]
        covered = np.zeros((h, w), bool)
        for p in panels:
            covered[p.y:p.y + p.height, p.x:p.x + p.width] = True
        # Only genuinely drawn pixels get filled; paper / bubbles stay white.
        remainder = (~covered) & (gray < 240)
        frac = float(remainder.mean())
        if frac < 0.002:
            self._fill_note = "fill skipped (panels fully cover the art)"
            return out
        full = self._colorize_simple(image, size=size, denoise_sigma=denoise_sigma,
                                     hint_points=hint_points)
        m = remainder.astype(np.float32)
        m = cv2.blur(m, (11, 11))  # soft seam between panel and filled margin
        m = np.clip(m, 0.0, 1.0)[:, :, None]
        blended = out.astype(np.float32) * (1.0 - m) + full.astype(np.float32) * m
        self._fill_note = f"filled {frac * 100:.1f}% uncovered art"
        return np.clip(blended, 0, 255).astype(np.uint8)


class _Session:
    """Per-upload pipeline state — a bench 'job' equals one upstream chapter.

    Keyed by input-image hash, so unrelated uploads can never tint each
    other; consistent runs of the SAME upload share anchor + characters +
    color script, mirroring upstream per-job GuidedColorist semantics.
    """

    def __init__(self):
        self.consistency = None
        self.characters = None
        self.guided = None
        self.anchor = False


class Mcv2EnhService:
    """ColorComic auto-mode pipeline, single-page, per-upload sessions."""

    MAX_SESSIONS = 3

    def get_denoised_gray(self, src_bgr: np.ndarray, params=None) -> np.ndarray:
        """Return FFDNet-denoised grayscale image for pre-inference segmentation.

        Lazily initializes the engine colorizer once (if not already resident) under the serialized
        lifecycle so the exact FFDNet denoiser is loaded and reused across pre-inference segmentation
        and colorization without duplicate loads.
        If FFDNet denoiser is unavailable, raises an explicit RuntimeError rather than silently falling back.
        """
        import cv2
        if self._colorizer is None:
            self._ensure_colorizer()
        mc = getattr(self._colorizer, "_model", None)
        denoiser = getattr(mc, "denoiser", None)
        if denoiser is None:
            raise RuntimeError("FFDNet denoiser is unavailable on MCV2 colorizer")

        gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
        try:
            d_img = denoiser.get_denoised_image(gray, sigma=25, max_edge=None)
            out = d_img[:, :, 0] if (d_img.ndim == 3 and d_img.shape[2] >= 1) else d_img
            if out.shape[:2] != gray.shape[:2]:
                out = cv2.resize(out, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            return out
        except Exception as exc:
            raise RuntimeError(f"FFDNet denoising failed: {exc}") from exc

    def __init__(self, colorcomic_dir: Path = COLORCOMIC_DIR, weights_dir: Path = WEIGHTS_DIR):
        self._colorcomic_dir = colorcomic_dir
        self._weights_dir = weights_dir
        self._colorizer: _EnhColorizer | None = None
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._last_raw_generator = None
        self._last_clip_inspection = None
        self._last_panel_inspection = None
        self._panel_detector = None
        self.target_device = "auto"  # server overrides on /api/device
        self.device_note = ""
        self.last_load_secs = 0.0

    # -- lifecycle -----------------------------------------------------------

    def _resolve_device(self) -> str:
        import torch

        want = self.target_device
        if want == "auto":
            want = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_note = ""
        if want == "cuda":
            # Release OUR caching-allocator reservations first, then judge —
            # reserved-but-free blocks would otherwise fake a busy GPU.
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
        device = self._resolve_device()
        self._colorizer = _EnhColorizer(
            device=device,
            generator_path=str(self._weights_dir / "generator.zip"),
            extractor_path=str(self._weights_dir / "extractor.pth"),
            denoiser_weights_dir=str(self._weights_dir / "denoiser"),
        )
        self.last_load_secs = round(time.time() - t0, 1)

    def _ensure_guided(self, sess: _Session):
        if sess.guided is None:
            from core.guided_colorist import GuidedColorist

            sess.guided = GuidedColorist(_SHIM_CONFIG, use_llm=False)

    def estimate_mb(self) -> int:
        gen = self._weights_dir / "generator.zip"
        den = self._weights_dir / "denoiser" / "net_rgb.pth"
        total = (gen.stat().st_size if gen.exists() else 130_000_000)
        total += (den.stat().st_size if den.exists() else 3_500_000)
        total += 600_000_000  # CLIP ViT-B/32 (transformers cache) — both classifiers
        return int(total / (1024 * 1024))

    def resident(self) -> bool:
        return self._colorizer is not None

    def unload(self):
        """Drop generator + denoiser + CLIP + sessions; reload is lazy."""
        if self._colorizer is not None:
            self._colorizer.unload()
        self._colorizer = None
        self._panel_detector = None
        self._sessions.clear()
        self._last_raw_generator = None
        try:
            from core import region_classifier as _rc

            shared = getattr(_rc, "_shared_classifier", None)
            if shared is not None:
                shared._model = None  # drop CLIP vision+text towers
                _rc._shared_classifier = None
            from core import character_memory as _cm

            if getattr(_cm, "_CLIP_MODEL", None) is not None:
                _cm._CLIP_MODEL = None
                _cm._CLIP_PROCESSOR = None
        except Exception:
            pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -- main ---------------------------------------------------------------

    def run(self, image_bytes: bytes, p: Mcv2EnhParams, progress) -> tuple[dict, bytes]:
        self._ensure_colorizer()
        t0 = time.time()

        src_bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if src_bgr is None:
            raise ValueError("unreadable image")

        key = hashlib.sha256(image_bytes).hexdigest()[:12]
        if p.reset_session:
            self._sessions.pop(key, None)
        sess = self._sessions.get(key)
        chained = False
        if sess is None and p.chain and self._sessions:
            # Chapter mode: explicitly continue the most recent session so
            # different pages share anchor + characters + color script.
            sess = next(reversed(self._sessions.values()))
            chained = True
        if sess is None:
            sess = _Session()
            self._sessions[key] = sess
            while len(self._sessions) > self.MAX_SESSIONS:
                self._sessions.popitem(last=False)
        else:
            if chained:
                self._sessions[key] = sess  # bind under this page's hash too
            self._sessions.move_to_end(key)

        q = get_quality(p.quality)
        per_panel = q.per_panel and not p.single_panel
        s = _override_style(p.style, p)

        # 1. guided hints (CLIP zero-shot labels -> palette dots)
        self._last_clip_inspection = None
        hint_points = None
        hint_status = "off"
        if p.hints:
            progress(0, 1, "clip labeling")
            try:
                self._ensure_guided(sess)
                if sess.guided.available:
                    if p.stage_inspection:
                        def capture_clip(regions, points):
                            self._last_clip_inspection = (regions, list(points))
                        hint_points = sess.guided.hints_for_page(src_bgr, inspect=capture_clip) or None
                    else:
                        hint_points = sess.guided.hints_for_page(src_bgr) or None
                    hint_status = f"{len(hint_points)} dots"
                else:
                    hint_status = "unavailable (CLIP failed to load)"
            except Exception as exc:
                hint_points = None
                hint_status = f"failed: {type(exc).__name__}: {exc}"

        # 1b. Inject reference character hints into 5-channel MCV2 generator input
        if getattr(p, "ref_hints", None):
            if hint_points is None:
                hint_points = []
            hint_points.extend(p.ref_hints)
            hint_status = f"{len(hint_points)} dots ({len(p.ref_hints)} ref)"

        self._last_panel_inspection = None
        if per_panel or p.stage_inspection:
            if self._panel_detector is None:
                from onnx_panel_detector import OnnxPanelDetector
                model_path = self._weights_dir / "panel_detector" / "manga_panel_detector_int8.onnx"
                self._panel_detector = OnnxPanelDetector(model_path)
            if per_panel:
                self._colorizer._panel_detector = self._panel_detector.detect
                def capture_panels(panels):
                    self._colorizer._bench_detected_panels = panels
                    if p.stage_inspection:
                        role = "ONNX model; per-panel coloring" if len(panels) > 1 else "ONNX model; whole-page fallback"
                        self._last_panel_inspection = ([(x.x, x.y, x.width, x.height) for x in panels], role)
                self._colorizer._panel_observer = capture_panels
            else:
                panels = self._panel_detector.detect(src_bgr, style="western")
                self._last_panel_inspection = ([(x.x, x.y, x.width, x.height) for x in panels],
                                               "ONNX model; diagnostic only; draft uses whole-page coloring")

        # 2. colorize (screentone clean + tiled/panel paths live inside)
        try:
            progress(0, 1, "colorizing")
            result = self._colorizer.colorize(
                src_bgr,
                size=q.model_size,
                denoise_sigma=p.denoise_sigma if p.denoise_sigma >= 0 else s.denoise_sigma,
                tiled=q.tiled_inference,
                tile_size=q.tile_size,
                tile_overlap=q.tile_overlap,
                per_panel=per_panel,
                panel_style="western",
                deherron=p.deherron,
                deherron_strength=p.deherron_strength,
                hint_points=hint_points,
                coverage_fill=p.coverage_fill,
            )
        finally:
            if hasattr(self._colorizer, "_panel_observer"):
                self._colorizer._panel_observer = None
            if hasattr(self._colorizer, "_panel_detector"):
                self._colorizer._panel_detector = None
            self._colorizer._bench_detected_panels = None
        if getattr(p, "stage_inspection", False):
            self._last_raw_generator = result.copy()
        else:
            self._last_raw_generator = None
        fill_note = self._colorizer._fill_note
        if q.tiled_inference and per_panel and hint_points:
            tiled_hint_note = "panels >768px tile hintless (upstream)"
        elif q.tiled_inference and hint_points:
            tiled_hint_note = "tile-local hint remap (bench extension)"
        else:
            tiled_hint_note = ""

        # 3. fused LAB post-processing
        progress(0, 1, "post-processing")
        from core.postprocessor import PostProcessor

        pp = PostProcessor(
            l_channel=p.l_channel,
            guided_filter=p.guided_filter,
            upscale=False,  # Real-ESRGAN not ported (weights + VRAM; stage pending)
            neutral_preservation=p.neutral_preservation,
            saturation_boost=s.saturation_boost,
            guided_filter_radius=s.guided_filter_radius,
            guided_filter_eps=s.guided_filter_eps,
            hard_masks=p.hard_masks,
            skin_correction=p.skin_correction,
            style=s,
        )
        result = pp.process(result, src_bgr, style=s)

        sat_label = s.saturation_boost
        if 0.0 < p.saturation < 1.0:
            result = _apply_chroma_scale(result, p.saturation)
            sat_label = f"{p.saturation} (linear reduction, preset boost bypassed)"

        # 4. cross-run chroma anchor + per-character memory (session state)
        consistency_state = "off"
        char_status = "off"
        n_chars = 0
        if p.consistency:
            from core.character_memory import CharacterMemory
            from core.color_consistency import ColorConsistencyManager

            if sess.consistency is None:
                sess.consistency = ColorConsistencyManager()
            if sess.characters is None:
                sess.characters = CharacterMemory()

            if not sess.anchor:
                sess.consistency.set_reference(result)
                try:
                    detections = sess.characters.analyze(result)
                    sess.characters.observe(result, page_num=0, detections=detections)
                    n_chars = len(sess.characters.summary())
                    char_status = f"{n_chars} stored"
                except Exception as exc:
                    char_status = f"failed: {type(exc).__name__}"
                sess.anchor = True
                consistency_state = "anchor set"
            else:
                if sess.consistency.has_reference:
                    result = sess.consistency.apply(result, strength=_SHIM_CONFIG.COLOR_TRANSFER_STRENGTH)
                    consistency_state = "matched anchor"
                try:
                    detections = sess.characters.analyze(result)
                    if detections:
                        result = sess.characters.apply(
                            result, page_num=0, strength=_SHIM_CONFIG.CHARACTER_BLEND_STRENGTH,
                            detections=detections)
                        sess.characters.observe(result, page_num=0, detections=detections)
                    n_chars = len(sess.characters.summary())
                    char_status = f"{n_chars} stored"
                except Exception as exc:
                    char_status = f"failed: {type(exc).__name__}"

        # 5. quality score
        progress(0, 1, "scoring")
        qual = evaluate_quality(result, src_bgr)

        meta = {
            "seconds": round(time.time() - t0, 1),
            "pipeline": "enhanced (ColorComic)",
            "weights": "official mc-v2 PyTorch + FFDNet (upstream GDrive)",
            "style": p.style,
            "quality_preset": p.quality,
            "hints": hint_status,
            "deherron": f"on {p.deherron_strength}" if p.deherron else "off",
            "denoise_sigma": p.denoise_sigma if p.denoise_sigma >= 0 else s.denoise_sigma,
            "saturation": sat_label,
            "cel": s.cel_flatten,
            "coverage_fill": fill_note or ("on" if p.coverage_fill else "off"),
            "consistency": consistency_state,
            "session": key[:8] + (" reset" if p.reset_session else " chained" if chained else ""),
            "characters": char_status,
            "q_score": qual.score,
            "q_issues": ",".join(qual.issues) or "-",
            "device": self._colorizer.device_name + (f" [{self.device_note}]" if self.device_note else ""),
            "content": f"{result.shape[1]}x{result.shape[0]}",
        }
        if tiled_hint_note:
            meta["hints"] = f"{hint_status} · {tiled_hint_note}"
        return meta, encode_png_bgr(result)
