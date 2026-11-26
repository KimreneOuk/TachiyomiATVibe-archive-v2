"""Chroma cleanup around FLUX.2, on the MCV2 draft and after FLUX.2.
Neutralises ink/paper before latent start; restores scan pixels afterwards.
"""
from dataclasses import replace

import cv2
import numpy as np

from core.masks import bubble_mask, gutter_mask, lineart_mask
from core.postprocessor import PostProcessor
from core.presets import get_style
from engines.image_codec import scale_chroma

CHROMA = 0.8           # chroma kept where nothing is neutralised
INK_GRAY = 35          # page gray under this is solid ink: neutral
PAPER_GRAY = 240       # page gray over this is paper: fade to neutral
PAPER_FADE = 8.0
LINE_GRAY = 60         # ink threshold of the masks restored after FLUX.2
BLUR = 3               # soft width of the neutral mask's edge, in pixels


def prep_for_refine(draft_bgr: np.ndarray, page_bgr: np.ndarray, *, chroma: float = CHROMA,
                    ink_gray: int = INK_GRAY, paper_gray: int = PAPER_GRAY) -> np.ndarray:
    """Neutralise the draft's chroma on ink, bubbles, gutters and paper; damp the rest."""
    gray = _gray(page_bgr)
    neutral = lineart_mask(gray, ink_gray) | bubble_mask(gray) | gutter_mask(gray)
    keep = cv2.GaussianBlur((~neutral).astype(np.float32), (2 * BLUR + 1, 2 * BLUR + 1), 0)
    keep[neutral] = 0.0  # the blur must not let thin lines keep a tint
    return scale_chroma(draft_bgr, keep * _paper_fade(gray, paper_gray) * chroma)


def restore_native_ink(color_bgr: np.ndarray, page_bgr: np.ndarray) -> np.ndarray:
    """Take FLUX.2's colour to the scan's size; line art, bubbles, gutters and
    paper get the scan's own pixels back, toned areas keep FLUX.2's colour."""
    h, w = page_bgr.shape[:2]
    if color_bgr.shape[:2] != (h, w):
        color_bgr = cv2.resize(color_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    gray = _gray(page_bgr)
    color_bgr = PostProcessor(
        l_channel=True, guided_filter=True, hard_masks=True,
        neutral_preservation=False, saturation_boost=1.0, skin_correction=False,
        style=replace(get_style("neutral"), l_blend_alpha=1.0, cel_flatten=0.0),
    ).process(color_bgr, gray)
    scan = lineart_mask(gray, LINE_GRAY, dilate=3) | bubble_mask(gray) | gutter_mask(gray)
    color_bgr[scan] = page_bgr[scan]
    tone = _paper_fade(gray)[..., None]
    return (color_bgr * tone + page_bgr * (1.0 - tone)).astype(np.uint8)


def _paper_fade(gray: np.ndarray, paper_gray: int = PAPER_GRAY) -> np.ndarray:
    """1 where the page has tone, fading to 0 on paper."""
    return np.clip((paper_gray + PAPER_FADE - gray) / PAPER_FADE, 0.0, 1.0)


def _gray(page_bgr: np.ndarray) -> np.ndarray:
    if page_bgr.ndim == 3 and page_bgr.shape[2] == 3:
        return cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    return page_bgr
