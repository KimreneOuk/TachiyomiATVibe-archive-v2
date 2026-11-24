"""Depth-to-Normal anime shading — optional, default OFF, bench extension.

Depth Anything V2 Small (HF `depth-anything/Depth-Anything-V2-Small-hf`, pinned
revision) infers relative depth from the COLORIZED page; Sobel normals drive a
cel-shadow / Blinn-Phong specular / warm-rim composite gated to art pixels
(ink and paper pixels are excluded and restored exactly).

Placement: the registry worker applies it after an engine returns its finished
composite (the centralized post-inference seam — no shared pre-mask pipeline
exists across the five engines). When disabled the bytes are never touched, so
disabled runs are bitwise identical to pre-shading output.

Lifecycle mirrors the engines: lazy first use, park-to-CPU between jobs (VRAM
freed, RAM retained), full unload on demand or idle sweep, device-coordinated
(CUDA fp16 autocast under inference_mode).

Named depth_shader.py (flat bench module) rather than core/depth_shader.py:
`core` is ColorComic's upstream package imported in place and stays pristine;
routing bench code through it would shadow/entangle the upstream package.
"""
import dataclasses
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

REPO_ID = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"  # upstream main, 2024-07-05
MAX_EDGE = 518
PATCH = 14          # DINOv2 patch size — inference dims must be multiples
VRAM_NEED_BYTES = 700 * 1024 * 1024

LIGHTS = {
    "top-left": (-0.5, -0.6, 0.6),
    "top-right": (0.5, -0.6, 0.6),
    "top": (0.0, -0.7, 0.6),
    "front": (0.0, 0.0, 1.0),
}
SPECULAR_EXP = 32
SPECULAR_STEP = 0.5  # anime threshold: hard stepped highlights
RIM_WEIGHT = 0.30    # fixed subtle warm rim (no separate slider per contract)
GRAD_SCALE = 3.0     # normal relief strength from depth gradients
# --- optional passes (default ON, reusing the SAME depth map, no new models) ---
AO_SIGMA = 9         # AO: clip(gauss(D, sigma) - D, 0, 1)
AO_STRENGTH = 0.30   # cool occlusion darkening
FOG_STD_MIN = 0.12   # fog only when depth is structurally valid
FOG_FAR_D = 0.35     # "far" threshold on normalized depth
FOG_DESAT = 0.15     # far-pixel desaturation
FOG_BLEND = 0.12     # blend toward median RGB of farthest 15% (spec 10-15%)
INK_BAND_PX = 4      # interior-ink contact band dilation (~3-4 px)
INK_DARKEN = 0.25    # band darkening factor
INK_SAT = 1.05       # slight saturation in the band
INK_BLEND = 0.45     # band blend weight
INK_RECOLOR = 0.45   # interior gray ink blended toward local art fill (~45%)
FILL_KERNEL = 9      # normalized-convolution window for nearby fill (~3-4 px reach)
INK_GRAY_MAX = 40    # channel spread below which ink counts as gray (restorable);
                     # spread >= this = colored ink -> the restoration exception
BLOOM_L = 0.85       # bloom bright threshold on luminance
BLOOM_SIGMA = 18
BLOOM_STRENGTH = 0.18
AUTO_ANCHOR = (-0.45, -0.55, 0.70)  # 60/40 auto blend anchor per contract


@dataclass
class DepthParams:
    enabled: bool = False
    strength: float = 0.35
    specular: float = 0.25
    light: str = "auto"
    ao: bool = True
    fog: bool = True
    ink_shadow: bool = True
    bloom: bool = True

    def errors(self) -> list[str]:
        bad = []
        if not 0.0 <= self.strength <= 1.0:
            bad.append("depth_shading_strength must be 0..1")
        if not 0.0 <= self.specular <= 1.0:
            bad.append("depth_specular_strength must be 0..1")
        if self.light != "auto" and self.light not in LIGHTS:
            bad.append(f"depth_light_direction must be 'auto' or one of {sorted(LIGHTS)}")
        return bad


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None or not v.strip() else v.strip()


def parse_depth_params(form: dict) -> tuple[DepthParams, list[str]]:
    """Env vars set the defaults; per-request fields override when present.

    Strength/light validation runs ONLY when shading is enabled — on
    disabled jobs those fields are inert, so they are not rejected."""

    def opt(name, env, default):
        raw = form.get(name)
        if raw is None or str(raw).strip() == "":
            return _env(env, default)
        return str(raw).strip()

    raw_enable = form.get("enable_depth_shading")
    if raw_enable is None or str(raw_enable).strip() == "":
        enable_raw = _env("ENABLE_DEPTH_SHADING", "false")
    else:
        enable_raw = str(raw_enable).strip()
    low = enable_raw.lower()
    if low in ("1", "true", "yes", "on"):
        enabled = True
    elif low in ("0", "false", "no", "off"):
        return DepthParams(enabled=False), []
    else:
        return DepthParams(), [f"enable_depth_shading: expected bool, got '{enable_raw}'"]

    def flt(name, env, default):
        raw = opt(name, env, str(default))
        try:
            return float(raw)
        except ValueError:
            return None

    strength = flt("depth_shading_strength", "DEPTH_SHADING_STRENGTH", 0.35)
    specular = flt("depth_specular_strength", "DEPTH_SPECULAR_STRENGTH", 0.25)
    if strength is None or specular is None:
        return DepthParams(), ["depth strengths must be numbers 0..1"]

    def pass_flag(name, env):
        raw = form.get(name)
        if raw is None or str(raw).strip() == "":
            raw = _env(env, "true")
        low = str(raw).strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        return None

    ao = pass_flag("enable_depth_ao", "ENABLE_DEPTH_AO")
    fog = pass_flag("enable_depth_fog", "ENABLE_DEPTH_FOG")
    ink_shadow = pass_flag("enable_depth_ink_shadow", "ENABLE_DEPTH_INK_SHADOW")
    bloom = pass_flag("enable_depth_bloom", "ENABLE_DEPTH_BLOOM")
    if None in (ao, fog, ink_shadow, bloom):
        return DepthParams(), ["depth pass flags must be booleans"]
    p = DepthParams(enabled=True, strength=strength, specular=specular,
                    light=opt("depth_light_direction", "DEPTH_LIGHT_DIRECTION", "auto"),
                    ao=bool(ao), fog=bool(fog), ink_shadow=bool(ink_shadow),
                    bloom=bool(bloom))
    return p, p.errors()


def _norm_vec(x, y, z):
    n = np.sqrt(x * x + y * y + z * z) + 1e-9
    return x / n, y / n, z / n


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _infer_dims(h: int, w: int) -> tuple[int, int]:
    """Inference dims: aspect-fit to <=518 max edge, snapped to /14 patches.

    Rounding is to the NEAREST multiple for better size utilization, then
    hard-capped at MAX_EDGE (518 = 14*37, so the cap keeps the invariant)."""
    scale = MAX_EDGE / max(h, w)
    fh, fw = (h * scale, w * scale) if scale < 1 else (float(h), float(w))
    th = min(MAX_EDGE, max(PATCH, int(round(fh / PATCH)) * PATCH))
    tw = min(MAX_EDGE, max(PATCH, int(round(fw / PATCH)) * PATCH))
    return th, tw


def _auto_light(src_gray: np.ndarray, art: np.ndarray) -> tuple[tuple, float, float]:
    """Auto light: luminance center of mass of bubble/gutter-excluded pixels,
    normalized to [-1, 1] per axis -> [cx*.75, cy*.75, .70], blended 60/40
    with the top-left anchor and normalized. Blank pages fall back to the
    anchor alone (conservative)."""
    ys, xs = np.nonzero(art)
    if xs.size == 0:
        return _norm_vec(*AUTO_ANCHOR), 0.0, 0.0
    w = src_gray[ys, xs].astype(np.float64)
    if w.sum() <= 0:  # art pixels exist but carry no luminance -> no valid vector
        return _norm_vec(*AUTO_ANCHOR), 0.0, 0.0
    cx = float((xs * w).sum() / w.sum()) / (src_gray.shape[1] - 1) * 2.0 - 1.0
    cy = float((ys * w).sum() / w.sum()) / (src_gray.shape[0] - 1) * 2.0 - 1.0
    va = (cx * 0.75, cy * 0.75, 0.70)
    L = _norm_vec(0.6 * va[0] + 0.4 * AUTO_ANCHOR[0],
                  0.6 * va[1] + 0.4 * AUTO_ANCHOR[1],
                  0.6 * va[2] + 0.4 * AUTO_ANCHOR[2])
    return L, cx, cy


def _frame_text_ink(ink: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Conservative 'frame/text-like ink' mask: elongated ink components whose
    outline borders substantial paper (text strokes, panel borders, figure
    outlines on white). Their contact bands are excluded from ink shading —
    intentionally over-inclusive rather than claiming perfect semantics.
    Bounding-box-local operations only: no per-component full-page buffers."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    excl = np.zeros_like(ink, dtype=bool)
    long_side = max(ink.shape)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3], stats[i, 4]
        elongated = cw >= 3 * ch or ch >= 3 * cw or max(cw, ch) >= 0.15 * long_side
        if not elongated and area > 2000:
            continue  # can never qualify (needs small-with-paper-ring or elongated): allocate nothing
        x0, y0 = max(x - 3, 0), max(y - 3, 0)
        x1, y1 = min(x + cw + 3, ink.shape[1]), min(y + ch + 3, ink.shape[0])
        sub = labels[y0:y1, x0:x1] == i
        ring = cv2.dilate(sub.astype(np.uint8), np.ones((7, 7), np.uint8),
                          1).astype(bool) & ~sub
        frac = (ring & paper[y0:y1, x0:x1]).sum() / max(ring.sum(), 1)
        if (elongated and frac >= 0.3) or (area <= 2000 and frac >= 0.5):
            excl[y0:y1, x0:x1] |= sub
    return excl


def derive_masks(src_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paper/bubble/gutter and ink masks from the ORIGINAL scan.

    Derived from the source, not the colorized output: in B&W source, pale
    artwork is mid-gray screentone while paper, bubbles and gutters are
    near-white — so thresholds are reliable there. 'Near-white' alone is too
    broad, so paper additionally requires LOCAL FLATNESS: screentone texture
    has high local std and stays shadeable even when its mean is light.
    Small bright components (art highlights) are dropped by area so specular
    regions in hair etc. keep receiving shading.
    """
    g = src_gray.astype(np.float32)
    ink = cv2.dilate((g < 100).astype(np.uint8), np.ones((3, 3), np.uint8), 1)
    mean = cv2.blur(g, (5, 5))
    var = cv2.blur(g * g, (5, 5)) - mean * mean
    flat = np.sqrt(np.maximum(var, 0.0)) < 6.0  # no dot texture -> paper-like
    bright = ((g > 200) & flat).astype(np.uint8)
    # 11x11 close bridges thin text strokes so bubble interiors survive as
    # single components large enough to keep (strokes themselves stay ink).
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    paper = np.zeros_like(bright)
    min_area = max(1200, int(0.002 * g.size))
    long_side = max(g.shape)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        # thin strips spanning the page are gutters even when the ink-framed
        # remnant is small; compact blobs (art highlights) need the area floor
        elongated = max(cw, ch) >= 0.25 * long_side and min(cw, ch) <= 24
        if area >= min_area or elongated:
            x0, y0 = max(x - 2, 0), max(y - 2, 0)
            x1, y1 = min(x + cw + 2, g.shape[1]), min(y + ch + 2, g.shape[0])
            sub = labels[y0:y1, x0:x1] == i
            # close() bridges highlight-speckle lattices on dark art into
            # components; true paper interiors are uniformly bright, lattice
            # interiors are mostly bridged dark gaps — reject those
            if np.mean(g[y0:y1, x0:x1][sub] > 200) >= 0.65:
                paper[labels == i] = 1
    paper = cv2.dilate(paper, np.ones((3, 3), np.uint8), 1).astype(bool)  # AA edges
    return paper, ink.astype(bool)


class DepthShaderService:
    def __init__(self):
        self.target_device = "auto"  # server overrides on /api/device
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._parked = False
        self.last_load_secs = 0.0

    # -- lifecycle -----------------------------------------------------------

    def _resolve_device(self) -> str:
        import torch

        want = self.target_device
        if want == "auto":
            want = "cuda" if torch.cuda.is_available() else "cpu"
        if want == "cuda":
            torch.cuda.empty_cache()  # our own allocator cache would fake a busy GPU
            free, _ = torch.cuda.mem_get_info()
            if free < VRAM_NEED_BYTES:
                want = "cpu"
        return want

    def _ensure(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        t0 = time.time()
        if self._model is None:
            # local_files_only: skip hub etag checks (offline bench; weights
            # resolve to the pinned revision already in the HF cache).
            try:
                self._processor = AutoImageProcessor.from_pretrained(
                    REPO_ID, revision=REVISION, local_files_only=True)
                self._model = AutoModelForDepthEstimation.from_pretrained(
                    REPO_ID, revision=REVISION, local_files_only=True)
            except OSError as exc:
                # Depth shading was requested explicitly: fail loudly with the
                # remedy rather than a raw cache-resolution traceback.
                raise RuntimeError(
                    f"depth model cache miss for {REPO_ID}@{REVISION} "
                    f"(offline-pinned): populate the HF cache (model_downloader.py) "
                    f"or point the shader at a local snapshot. Original: {exc}"
                ) from exc
            self.last_load_secs = round(time.time() - t0, 1)
        device = self._resolve_device()
        if str(next(self._model.parameters()).device).split(":")[0] != device:
            self._model.to(device)
            if device == "cuda":
                torch.cuda.empty_cache()
        self._device = device
        self._parked = False

    def park(self):
        """Idle state between jobs: weights on CPU RAM, VRAM released."""
        import torch

        if self._model is not None and not self._parked \
                and str(next(self._model.parameters()).device) != "cpu":
            self._model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._parked = True

    def unload(self):
        self._model = None
        self._processor = None
        self._parked = False
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def resident(self) -> bool:
        return self._model is not None

    def estimate_mb(self) -> int:
        return 250  # ~99MB fp32 weights + activation/ctx headroom (pinned repo size)

    # -- shading -------------------------------------------------------------

    def shade(self, bgr: np.ndarray, strength: float, specular: float,
              light_key: str, src_bgr: np.ndarray | None = None,
              depth_override: np.ndarray | None = None,
              passes: dict | None = None,
              cell_px: float | None = None) -> tuple[np.ndarray, str]:
        """Return (shaded_bgr, note). Gray ink/paper pixels are restored exactly;
        colored ink is excepted (treated as shadeable art).

        Masks are derived from src_bgr (the ORIGINAL scan) when provided —
        the registry seam always passes it; the colorized composite is only
        the fallback for direct calls without source. depth_override injects
        a synthetic depth map (test path — no model is loaded). `passes`
        toggles the four fixed-strength passes; None = all on. `cell_px` is
        the patch-cell footprint OF AN INJECTED depth map (None = injected
        depth is already full-resolution — no patch low-pass); model-derived
        depth always uses its real grid and ignores this argument."""
        H, W = bgr.shape[:2]
        src = src_bgr if src_bgr is not None else bgr
        if src.shape[:2] != (H, W):
            # Sana can return output dims different from the input scan:
            # align the mask source to the OUTPUT grid before deriving masks.
            src = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
        src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        paper, ink = derive_masks(src_gray)
        spread = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
        colored_ink = ink & (spread >= INK_GRAY_MAX)  # colored ink is shadeable art
        art = ~(ink | paper) | colored_ink

        # 1. depth from the colorized RGB (aspect-fit to <=518, /14 patches)
        if depth_override is not None:
            depth = depth_override.astype(np.float32)
            if depth.shape != (H, W):
                depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR)
            # an injected depth map has a patch grid ONLY if the caller says
            # so — defaulting it to a model-sized cell flattened genuine
            # full-resolution structure (the AO crevice regression)
            cell_px = float(cell_px) if cell_px else 0.0
        else:
            import torch

            self._ensure()
            th, tw = _infer_dims(H, W)
            cell_px = W * PATCH / tw
            rgb_small = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA),
                                     cv2.COLOR_BGR2RGB)
            inputs = self._processor(images=rgb_small, size={"height": th, "width": tw},
                                     return_tensors="pt").to(self._device)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.float16,
                                        enabled=self._device == "cuda"):
                    pred = self._model(**inputs).predicted_depth
            depth = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(th, tw), mode="bicubic", align_corners=False
            ).squeeze().float().cpu().numpy()
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR)

        # 2. cell-scale low-pass (model patch grids only), then edge-aware
        # smoothing, then normalize on the SAME array that ships: robust
        # post-pass percentiles keep tiny structured regions (paper-heavy
        # pages, injected maps) from degenerating to d01 == 0.
        if cell_px > 0.0:
            depth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0),
                                     float(np.clip(cell_px / 3.0, 6.0, 16.0)))
        lo, hi = np.percentile(depth, (1.0, 99.0))
        guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # scale-invariant guided radius: ~0.75% of the short edge (8px at
        # 1120px pages) — a fixed radius eats small features on small pages
        gr = max(3, int(round(min(H, W) * 0.0075)))
        try:
            depth = cv2.ximgproc.guidedFilter(guide, depth.astype(np.float32), gr, 1e-2)
        except AttributeError:
            depth = cv2.GaussianBlur(depth, (5, 5), 0)
        d01 = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)

        # 3. surface normals from Sobel gradients
        dx = cv2.Sobel(d01, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(d01, cv2.CV_32F, 0, 1, ksize=3)
        nx, ny, nz = _norm_vec(-dx * GRAD_SCALE, -dy * GRAD_SCALE,
                               np.ones_like(d01))
        if light_key == "auto":
            (lx, ly, lz), acx, acy = _auto_light(src_gray, art)
            light_note = f"auto(cx {acx:+.2f}, cy {acy:+.2f})"
        else:
            lx, ly, lz = _norm_vec(*LIGHTS[light_key])
            light_note = light_key
        ndl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        hx, hy, hz = _norm_vec(lx, ly, lz + 1.0)  # Blinn half-vector with V=(0,0,1)
        ndh = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)

        img = bgr.astype(np.float32) / 255.0
        gate = art.astype(np.float32)

        # 4. cool cel shadows: smoothstep ramp on dot(N,L), indigo cast
        t = _smoothstep(0.20, 0.80, ndl)
        shadow_mul = (0.45 + 0.55 * t)[..., None]
        cool = np.zeros_like(img)
        cool[..., 0] = 0.10  # BGR: +blue
        cool[..., 1] = 0.02  # +slight green
        cool[..., 2] = -0.08  # -red → subtle indigo, never muddy grey
        shadowed = img * shadow_mul + cool * (1.0 - t)[..., None]
        out = img + (shadowed - img) * (strength * gate)[..., None]

        # 5. stepped Blinn-Phong specular, screen-blended
        spec = np.power(ndh, SPECULAR_EXP)
        spec = np.where(spec > SPECULAR_STEP, spec, 0.0).astype(np.float32)
        out = 1.0 - (1.0 - out) * (1.0 - (spec * specular * gate)[..., None])

        # 6. warm rim along lit silhouettes: (1 - N.z) * max(dot(N, L), 0)
        # scaled by specular strength so 0/0 strengths leave pixels untouched
        rim = (1.0 - nz) * ndl
        warm = np.zeros_like(img)
        warm[..., 0] = 0.10  # BGR: low blue
        warm[..., 1] = 0.22
        warm[..., 2] = 0.45  # high red → warm
        out += (rim[..., None] * warm) * ((RIM_WEIGHT * specular) * gate)[..., None]

        # 7. optional passes — fixed strengths, same depth map, art-gated;
        # run before the final bubble/gutter restoration (colored-ink excepted)
        ran = []
        p = passes or {}
        if p.get("ao", True):
            ao = np.clip(cv2.GaussianBlur(d01, (0, 0), AO_SIGMA) - d01, 0.0, 1.0)
            ao_w = AO_STRENGTH * ao * gate
            out *= (1.0 - ao_w)[..., None]
            cool_ao = np.zeros_like(out)
            cool_ao[..., 0] = 0.05   # +blue
            cool_ao[..., 2] = -0.04  # -red -> cool crevices
            out += cool_ao * ao_w[..., None]
            ran.append("ao")
        fog_std = float(d01[gate > 0].std()) if (gate > 0).any() else 0.0
        if p.get("fog", True) and fog_std >= FOG_STD_MIN:
            art_d = d01[gate > 0]
            if art_d.size:
                # statistics over VALID ART depth only — paper must not skew
                # the farthest-15% percentile or the haze target color
                far15 = np.zeros_like(d01, dtype=bool)
                far15[gate > 0] = art_d <= np.percentile(art_d, 15.0)
                if far15.any():
                    med = np.median(out[far15], axis=0)
                    # smooth distance ramp: full haze at D<=.25, none at D>=.45
                    ramp = (np.clip((FOG_FAR_D + 0.10 - d01) / 0.20, 0.0, 1.0) * gate)[..., None]
                    lum = (out * np.array([0.114, 0.587, 0.299], np.float32)).sum(axis=2, keepdims=True)
                    out = out + (np.repeat(lum, 3, axis=2) - out) * (FOG_DESAT * ramp)
                    out = out + (med - out) * (FOG_BLEND * ramp)
                    ran.append(f"fog(std {fog_std:.2f})")
        recolor_final = np.zeros_like(ink)
        if p.get("ink_shadow", True):
            band = cv2.dilate(ink.astype(np.uint8),
                              np.ones((2 * INK_BAND_PX + 1,) * 2, np.uint8), 1)
            excl = _frame_text_ink(ink, paper)  # text strokes + panel frames, conservative
            excl_d = cv2.dilate(excl.astype(np.uint8),
                                np.ones((2 * INK_BAND_PX + 5,) * 2, np.uint8), 1)
            # true interior-ink recolor: blend gray ink toward LOCAL ART FILL
            # (normalized convolution, ~4px reach), fill darkened 25% + slight
            # sat, blended at 45% (spec). Text/border ink never recolors.
            fill_w = (art & ~ink).astype(np.float32)
            den = cv2.blur(fill_w, (FILL_KERNEL, FILL_KERNEL))
            fill = cv2.blur(out * fill_w[..., None], (FILL_KERNEL, FILL_KERNEL)) \
                / np.maximum(den, 1e-6)[..., None]
            target = fill * (1.0 - INK_DARKEN)
            tlum = (target * np.array([0.114, 0.587, 0.299], np.float32)).sum(axis=2, keepdims=True)
            target += (target - np.repeat(tlum, 3, axis=2)) * (INK_SAT - 1.0)
            recolor_final = (ink & ~excl & ~colored_ink & (den > 0.02))
            rw = (INK_RECOLOR * recolor_final[..., None]).astype(np.float32)
            out = out * (1.0 - rw) + target * rw
            band_w = (band.astype(bool) & ~excl_d.astype(bool) & art).astype(np.float32) * INK_BLEND
            if band_w.any():
                out *= (1.0 - INK_DARKEN * band_w)[..., None]
                lum = (out * np.array([0.114, 0.587, 0.299], np.float32)).sum(axis=2, keepdims=True)
                out += (out - np.repeat(lum, 3, axis=2)) * ((INK_SAT - 1.0) * band_w)[..., None]
            ran.append("ink" + ("+recolor" if recolor_final.any() else ""))
        if p.get("bloom", True):
            nonpaper = (~paper).astype(np.float32)  # bubbles/gutters never bloom
            lum = (out * np.array([0.114, 0.587, 0.299], np.float32)).sum(axis=2)[..., None]
            # gate the SOURCE too: bright paper must not bleed halo into art
            bright = np.clip((lum[..., 0] - BLOOM_L) / (1.0 - BLOOM_L), 0.0, 1.0) * nonpaper
            glow = cv2.GaussianBlur(out * bright[..., None], (0, 0), BLOOM_SIGMA)
            out = 1.0 - (1.0 - out) * (1.0 - BLOOM_STRENGTH * glow * nonpaper[..., None])
            ran.append("bloom")

        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        keep = paper | (ink & ~colored_ink & ~recolor_final)
        out[keep] = bgr[keep]  # restoration: paper + gray ink exact; recolored/colored ink keeps shading
        if depth_override is None:
            depth_note = f"depth {tw}x{th} @{self._device}{' parked-cpu reload' if self._parked else ''}"
        else:
            depth_note = "depth synthetic"
        note = (f"on (light {light_note}, shadow {strength}, spec {specular}; {depth_note}; "
                f"art {(gate.mean() * 100):.0f}% gated; "
                f"masks {'source' if src_bgr is not None else 'composite-fallback'}; "
                f"passes {'+'.join(ran) if ran else 'none'})")
        return out, note
