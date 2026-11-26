"""Experimental `pipeline_v1` clean Stage 6 post-processing adapter.

Isolates Stage 6 ink/chroma restoration while preserving the exact `legacy_v0`
draft pass, FLUX.2 generation pass, RunArtifacts capture contract, and
refine-only applicability (`apply_without_draft=False` by default).

Runs a single float32 CIELAB pass reusing `core.masks` and
`PostProcessor._chroma_aware_l` with parameterized guided-filter resolution
(`filter_max_edge=None` for native resolution, `guided_filter=False` to
disable) — never mutating vendored `core.postprocessor._GUIDED_FILTER_MAX_EDGE`
and never editing vendored `colorcomic/`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

# Import `engines` first so `engines/__init__.py` puts `COLORCOMIC_DIR` on sys.path.
from engines import draft_chroma as dc
from engines.draft_chroma import LINE_GRAY, PAPER_FADE, PAPER_GRAY
from core import masks
from core.postprocessor import PostProcessor
from pipeline.artifacts import PIPELINE_V1


@dataclass(frozen=True)
class RestorationConfig:
    """Parameterized Stage 6 restoration profile covering V0–V6 axes."""

    l_channel: bool = True
    l_blend_alpha: float = 1.0
    l_gamma: float = 1.0
    hard_masks: bool = True
    mask_line_low: int = 55
    mask_bubble_white: int = 234  # max(225, get_style("neutral").white_threshold)
    mask_gutter_white: int = 240
    mask_line_dilate: int = 1
    mask_blur: int = 3
    guided_filter: bool = True
    guided_filter_radius: int = 2
    guided_filter_eps: float = 0.01
    filter_max_edge: int | None = 1024  # None => native scan resolution (no downscale)
    paste_line_gray: int = LINE_GRAY
    paste_line_dilate: int = 3          # 0 => undilated mask
    soft_paste: bool = False            # True => feathered alpha
    soft_paste_blur: int = 2
    paper_fade: bool = True             # False => skip paper fade
    paper_gray: int = PAPER_GRAY
    paper_fade_width: float = PAPER_FADE
    apply_without_draft: bool = False   # False isolates Stage 6 (refine-only); True is experimental
    bypass: bool = False                # True => no Stage 6 at all: deliver the raw FLUX bytes


# Parity baseline (byte-identical to V0 / engines.draft_chroma.restore_native_ink).
SHIPPED_CONFIG = RestorationConfig(apply_without_draft=False)

# "Never undo what flux did" (user directive): unset pipeline_v1 runs deliver
# the fetched FLUX bytes verbatim. "shipped" stays selectable as the comparison
# baseline; legacy_v0 is untouched by this default — fidelity, not a quality rank.
RAW_FLUX_CONFIG = replace(SHIPPED_CONFIG, bypass=True)
V1_DEFAULT_CONFIG = RAW_FLUX_CONFIG

RESTORATION_VARIANTS: dict[str, RestorationConfig] = {
    "shipped": SHIPPED_CONFIG,
    "filter_native": replace(SHIPPED_CONFIG, filter_max_edge=None),
    "filter_off": replace(SHIPPED_CONFIG, guided_filter=False),
    "undilated_mask": replace(SHIPPED_CONFIG, paste_line_dilate=0),
    "soft_paste": replace(SHIPPED_CONFIG, soft_paste=True),
    "flux_l": replace(SHIPPED_CONFIG, l_channel=False),
    "no_paper_fade": replace(SHIPPED_CONFIG, paper_fade=False),
    # Composite of flux_l + undilated_mask + no_paper_fade: FLUX luminance,
    # undilated ink paste, no paper fade. Experimental; no quality claims.
    "flux_l_undilated_nofade": replace(SHIPPED_CONFIG, l_channel=False,
                                       paste_line_dilate=0, paper_fade=False),
    "raw_flux": RAW_FLUX_CONFIG,
}


def get_restoration_config(name: str) -> RestorationConfig:
    """Resolve a named Stage 6 restoration profile."""
    key = (name or "").strip().lower()
    if key not in RESTORATION_VARIANTS:
        raise KeyError(
            f"unknown restoration variant '{name}'; "
            f"known: {sorted(RESTORATION_VARIANTS)}"
        )
    return RESTORATION_VARIANTS[key]


def _apply_guided_filter_lab(
    lab: np.ndarray,
    gray: np.ndarray,
    *,
    radius: int,
    eps: float,
    max_edge: int | None,
) -> None:
    """Single-pass guided filter on float32 LAB a/b channels without touching
    `core.postprocessor._GUIDED_FILTER_MAX_EDGE`."""
    full_h, full_w = lab.shape[:2]
    longest = max(full_h, full_w)
    need_downscale = max_edge is not None and longest > max_edge

    if need_downscale:
        scale = max_edge / longest
        small_w = max(1, int(full_w * scale))
        small_h = max(1, int(full_h * scale))
        a_f = cv2.resize(lab[:, :, 1], (small_w, small_h),
                         interpolation=cv2.INTER_AREA) * (1.0 / 255.0)
        b_f = cv2.resize(lab[:, :, 2], (small_w, small_h),
                         interpolation=cv2.INTER_AREA) * (1.0 / 255.0)
        guide_f = cv2.resize(gray, (small_w, small_h),
                             interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    else:
        a_f = lab[:, :, 1] * (1.0 / 255.0)
        b_f = lab[:, :, 2] * (1.0 / 255.0)
        guide_f = gray.astype(np.float32) * (1.0 / 255.0)

    try:
        a_f = cv2.ximgproc.guidedFilter(guide_f, a_f, radius, eps)
        b_f = cv2.ximgproc.guidedFilter(guide_f, b_f, radius, eps)
    except AttributeError:
        a_f = cv2.bilateralFilter(a_f, 5, 0.05, 5)
        b_f = cv2.bilateralFilter(b_f, 5, 0.05, 5)

    if need_downscale:
        a_f = cv2.resize(a_f, (full_w, full_h), interpolation=cv2.INTER_CUBIC)
        b_f = cv2.resize(b_f, (full_w, full_h), interpolation=cv2.INTER_CUBIC)

    lab[:, :, 1] = a_f * 255.0
    lab[:, :, 2] = b_f * 255.0


def restore_clean(
    raw_bgr: np.ndarray,
    page_bgr: np.ndarray,
    cfg: RestorationConfig = SHIPPED_CONFIG,
) -> np.ndarray:
    """Single-LAB-pass Stage 6 restoration parameterized by `RestorationConfig`.

    At `SHIPPED_CONFIG`, produces byte-identical output to
    `engines.draft_chroma.restore_native_ink`.
    """
    if cfg.bypass:
        raise ValueError(
            "raw_flux bypasses Stage 6: run_pipeline_v1 delivers the fetched "
            "FLUX bytes verbatim; restore_clean has no bypass body")
    h, w = page_bgr.shape[:2]
    if raw_bgr.shape[:2] != (h, w):
        raw_bgr = cv2.resize(raw_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    gray = dc._gray(page_bgr)
    gray_f = gray.astype(np.float32)

    lab = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if cfg.l_channel:
        PostProcessor._chroma_aware_l(
            lab, gray_f, alpha=cfg.l_blend_alpha, gamma=cfg.l_gamma
        )

    if cfg.hard_masks:
        keep = masks.combined_neutral_mask(
            gray,
            line_low=cfg.mask_line_low,
            bubble_white=cfg.mask_bubble_white,
            gutter_white=cfg.mask_gutter_white,
            line_dilate=cfg.mask_line_dilate,
            blur=cfg.mask_blur,
        )
        lab[:, :, 1] = 128.0 + (lab[:, :, 1] - 128.0) * keep
        lab[:, :, 2] = 128.0 + (lab[:, :, 2] - 128.0) * keep

    if cfg.guided_filter:
        _apply_guided_filter_lab(
            lab,
            gray,
            radius=cfg.guided_filter_radius,
            eps=cfg.guided_filter_eps,
            max_edge=cfg.filter_max_edge,
        )

    np.clip(lab, 0, 255, out=lab)
    color = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    scan = (
        masks.lineart_mask(gray, cfg.paste_line_gray, dilate=cfg.paste_line_dilate)
        | masks.bubble_mask(gray)
        | masks.gutter_mask(gray)
    )
    if cfg.soft_paste:
        alpha = masks.softmask_from_bool(scan, blur=cfg.soft_paste_blur)[..., None]
        color = (color * (1.0 - alpha) + page_bgr * alpha).astype(np.uint8)
    else:
        color[scan] = page_bgr[scan]

    if cfg.paper_fade:
        tone = np.clip(
            (cfg.paper_gray + cfg.paper_fade_width - gray) / cfg.paper_fade_width,
            0.0,
            1.0,
        )[..., None]
        return (color * tone + page_bgr * (1.0 - tone)).astype(np.uint8)
    return color


def run_pipeline_v1(
    engine,
    image_bytes: bytes,
    params,
    progress,
    refs=None,
    *,
    config: RestorationConfig | None = None,
) -> tuple[dict, bytes]:
    """PipelineDispatcher runner for `pipeline_v1`.

    Delegates ComfyUI generation, RunArtifacts capture, panel mode, and chapter
    chaining to `engine.run`, injecting per-call `restore_fn` so `Flux2KleinEngine`
    remains stateless across runs and `legacy_v0` stays byte-identical.

    The restoration profile resolves from `params.restoration_variant` through
    the clean_post variant catalog. Unset ("" / None) resolves to raw_flux
    ("never undo what flux did"); an explicitly injected `config`
    (tests/direct callers) overrides the catalog and is recorded as variant
    "custom".
    """
    variant = (getattr(params, "restoration_variant", "") or "").strip().lower()
    if config is not None:
        applied = "custom"
        defaulted = False
    elif variant:
        config = get_restoration_config(variant)
        applied = variant
        defaulted = False
    else:
        config = V1_DEFAULT_CONFIG
        applied = "raw_flux"
        defaulted = True

    def _restore(raw_bgr: np.ndarray, page_bgr: np.ndarray, is_refine: bool) -> np.ndarray | None:
        if config.bypass:  # "never undo what flux did": nothing runs after generation
            return None
        if not is_refine and not config.apply_without_draft:
            return None
        return restore_clean(raw_bgr, page_bgr, config)

    meta, png_bytes = engine.run(
        image_bytes, params, progress, refs=refs, restore_fn=_restore
    )
    meta["pipeline"] = PIPELINE_V1
    meta["restoration_profile"] = {
        "variant": applied,
        "defaulted": defaulted,
        "bypass": config.bypass,
        "filter_max_edge": config.filter_max_edge,
        "guided_filter": config.guided_filter,
        "paste_line_dilate": config.paste_line_dilate,
        "soft_paste": config.soft_paste,
        "l_channel": config.l_channel,
        "paper_fade": config.paper_fade,
        "apply_without_draft": config.apply_without_draft,
    }
    return meta, png_bytes
