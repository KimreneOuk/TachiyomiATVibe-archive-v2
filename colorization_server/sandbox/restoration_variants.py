"""V0–V6 restoration variants: one-factor ablations of the shipped chain.

V0 delegates to ``engines.draft_chroma.restore_native_ink`` verbatim — the
parity baseline by construction. V1–V6 run ``restore_knobbed``, a
line-faithful mirror of the shipped body (same ops, same order, same
dtypes) where exactly one factor is switched:

  V1 filter native  — guided filter works at scan resolution (the 1024px
                      downscale cap is bypassed via the module constant;
                      restored after the call)
  V2 filter off     — ``guided_filter=False``
  V3 undilated mask — restore mask dilate 3 -> 0
  V4 soft paste     — scan paste via feathered alpha (softmask blur 2)
                      instead of the hard boolean paste
  V5 FLUX L         — ``l_channel=False`` (FLUX luminance kept everywhere)
  V6 no paper fade  — the near-paper chroma fade is skipped

``restore_knobbed`` at shipped knobs must be byte-identical to the repo
function; the sandbox tests pin that, so the mirror cannot drift silently.
"""
from __future__ import annotations

import cv2
import threading
import numpy as np

from dataclasses import dataclass, replace

from core import masks
from core.postprocessor import PostProcessor
from core.presets import get_style
from engines import draft_chroma as dc
from engines.draft_chroma import LINE_GRAY, restore_native_ink

# "No downscale" for the V1 knob. The shipped constant is 1024; pages at or
# below it never downscale anyway, so V1 can only differ from V0 on scans
# wider than that.
NATIVE_FILTER_MAX_EDGE = 10 ** 9


@dataclass(frozen=True)
class Knobs:
    filter_max_edge: int | None = 1024  # None = native (V1)
    filter_on: bool = True              # False = V2
    line_dilate: int = 3                # 0 = V3
    soft_paste: bool = False            # True = V4
    l_channel: bool = True              # False = V5
    paper_fade: bool = True             # False = V6


SHIPPED = Knobs()

# Guards the one module-global swap below (review Finding 6 + coordinator
# guard requirement). The vendored PostProcessor cannot be parameterized
# without editing colorcomic/, which is out of bounds for the sandbox; the
# swap is the only way to lift the guided-filter resolution cap while
# reusing the shipped code verbatim. Isolation argument: the sandbox is a
# standalone CLI process — the live server never imports it (no `import
# sandbox` outside sandbox/ and its tests) — so the swap cannot affect
# server jobs.
#
# The lock covers EVERY shipped-chain execution, not just the swap: the
# cap is read inside PostProcessor.process() by all guided-filter variants
# AND by the V0 delegation, so a concurrent V1 swap window would corrupt
# any unlocked reader. RLock because run_variant holds it and
# restore_knobbed re-enters. Derive itself is single-threaded; this guard
# is for the hypothetical concurrent-embedding case only.
_KNOB_LOCK = threading.RLock()


def restore_knobbed(raw_bgr: np.ndarray, page_bgr: np.ndarray,
                    knobs: Knobs) -> np.ndarray:
    """The shipped restore chain with one factor switched. Mirrors
    engines/draft_chroma.py restore_native_ink line for line."""
    h, w = page_bgr.shape[:2]
    if raw_bgr.shape[:2] != (h, w):
        raw_bgr = cv2.resize(raw_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    gray = dc._gray(page_bgr)

    style = replace(get_style("neutral"), l_blend_alpha=1.0, cel_flatten=0.0)
    pp = PostProcessor(
        l_channel=knobs.l_channel,
        guided_filter=knobs.filter_on,
        hard_masks=True,
        neutral_preservation=False,
        saturation_boost=1.0,
        skin_correction=False,
        style=style,
    )
    with _KNOB_LOCK:  # every process() reads the cap — protect all of them
        if knobs.filter_max_edge is None:
            import core.postprocessor as pp_mod
            old_cap = pp_mod._GUIDED_FILTER_MAX_EDGE
            pp_mod._GUIDED_FILTER_MAX_EDGE = NATIVE_FILTER_MAX_EDGE
            try:
                color = pp.process(raw_bgr, gray)
            finally:
                pp_mod._GUIDED_FILTER_MAX_EDGE = old_cap
        else:
            color = pp.process(raw_bgr, gray)

    scan = (masks.lineart_mask(gray, LINE_GRAY, dilate=knobs.line_dilate)
            | masks.bubble_mask(gray)
            | masks.gutter_mask(gray))
    if knobs.soft_paste:
        alpha = masks.softmask_from_bool(scan, blur=2)[..., None]
        color = (color * (1.0 - alpha) + page_bgr * alpha).astype(np.uint8)
    else:
        color[scan] = page_bgr[scan]

    if knobs.paper_fade:
        tone = dc._paper_fade(gray)[..., None]
        return (color * tone + page_bgr * (1.0 - tone)).astype(np.uint8)
    return color


@dataclass(frozen=True)
class VariantSpec:
    vid: str
    name: str
    factor: str          # "—" for V0; else the single factor changed vs V0
    shipped: str         # V0's value for that factor
    value: str           # this variant's value
    knobs: Knobs | None  # None for V0 (delegates to the shipped function)


def _make_knobbed(knobs: Knobs):
    def run(raw_bgr, page_bgr):
        return restore_knobbed(raw_bgr, page_bgr, knobs)
    return run


VARIANTS: dict[str, VariantSpec] = {
    "V0": VariantSpec("V0", "shipped parity baseline", "—", "—", "—", None),
    "V1": VariantSpec("V1", "filter native", "guided-filter working resolution",
                      "downscaled to max edge 1024", "no downscale",
                      replace(SHIPPED, filter_max_edge=None)),
    "V2": VariantSpec("V2", "filter off", "guided filter", "on", "off",
                      replace(SHIPPED, filter_on=False)),
    "V3": VariantSpec("V3", "undilated mask", "restore-mask dilation",
                      "lineart dilate 3 px", "dilate 0",
                      replace(SHIPPED, line_dilate=0)),
    "V4": VariantSpec("V4", "soft paste", "scan paste",
                      "hard paste (color[scan] = page[scan])",
                      "feathered alpha (softmask blur 2)",
                      replace(SHIPPED, soft_paste=True)),
    "V5": VariantSpec("V5", "FLUX L", "luminance source",
                      "chroma-aware L blend toward scan",
                      "FLUX L kept (l_channel off)",
                      replace(SHIPPED, l_channel=False)),
    "V6": VariantSpec("V6", "no paper fade", "paper fade",
                      "chroma faded to scan above gray 240", "fade skipped",
                      replace(SHIPPED, paper_fade=False)),
}

VARIANT_IDS = tuple(VARIANTS)  # ("V0", ..., "V6") in order


def run_variant(vid: str, raw_bgr: np.ndarray, page_bgr: np.ndarray) -> np.ndarray:
    spec = VARIANTS[vid]
    # The cap is process-global; the shipped chain reads it inside every
    # process() call (V0's own PostProcessor included), so every variant
    # path executes under the same lock. Re-entrant: restore_knobbed
    # acquires it again without deadlock.
    with _KNOB_LOCK:
        if spec.knobs is None:
            return restore_native_ink(raw_bgr, page_bgr)
        return restore_knobbed(raw_bgr, page_bgr, spec.knobs)


def restore_mask(page_bgr: np.ndarray, line_dilate: int = 3) -> np.ndarray:
    """The exactness claim of a hard-paste variant: lineart | bubble | gutter."""
    gray = dc._gray(page_bgr)
    return (masks.lineart_mask(gray, LINE_GRAY, dilate=line_dilate)
            | masks.bubble_mask(gray)
            | masks.gutter_mask(gray))


def mask_bundle(page_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """All derive-side masks for one page, computed from shipped thresholds
    (the capture side records "masks unavailable"; derivation lives here)."""
    gray = dc._gray(page_bgr)
    line_d3 = masks.lineart_mask(gray, LINE_GRAY, dilate=3)
    line_d0 = masks.lineart_mask(gray, LINE_GRAY, dilate=0)
    bubble = masks.bubble_mask(gray)
    gutter = masks.gutter_mask(gray)
    paper = dc._paper_fade(gray) > 0.0
    union = line_d3 | bubble | gutter
    dilated = cv2.dilate(union.astype(np.uint8),
                         np.ones((11, 11), np.uint8)).astype(bool)
    return {
        "lineart_d3": line_d3,
        "lineart_d0": line_d0,
        "bubble": bubble,
        "gutter": gutter,
        "paper": paper,
        "restore_union": union,
        "edge_ring": dilated & ~union,
    }
