"""Deterministic per-page × per-variant metrics.

Every numeric step here is numpy/scipy float64 — IEEE-deterministic, with
no cv2 in the math path. cv2 5.1's float conversions and filters vary
run-to-run at ~1e-6 even with OpenCL off and one thread, which defeats
byte-reproducible metrics.json; LAB and Sobel are computed directly
instead (standard sRGB→XYZ→CIELAB, D65; separable Sobel via scipy.ndimage).
Chroma/hue units are the same as the cv2 LAB scale the shipped chain uses
(a/b centered at 0 instead of 128), so the thresholds are unchanged:
colored = chroma > 10, kept needs chroma > 5, hue tolerance 15°.

Reference semantics (review Finding 2/3):
  - Hue retention is measured against COLORED references only — the FLUX
    raw (always) and mcv2_prepared (when captured). The monochrome scan is
    never a hue reference: a true-gray scan has ~0 chroma, so any
    hue-vs-scan column is dead or noise.
  - Halo metrics are measured on the restore-boundary ring AGAINST THE
    RAW generation, never against the scan: ring_chroma_drop > 0 = the
    variant desaturated near lines vs raw (filter/blend halo);
    ring_luma_shift > 0 = a brightened fringe vs raw. Negative values
    mean chroma/brightness GAIN near the boundary (bleed), which is not
    counted as a halo.

Two derive runs over the same bundle are byte-identical; wall-clock
timings are kept OUT of metrics.json (the CLI records them in the
manifest instead).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from core import quality_score

CHROMA_COLORED = 10.0   # a pixel is "colored" above this chroma (hue basis)
CHROMA_KEPT_MIN = 5.0   # a variant pixel with less chroma has no hue: not kept
HUE_TOLERANCE_DEG = 15.0

# sRGB (BT.709 primaries, D65) → XYZ, rows R/G/B.
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
_DELTA = 6.0 / 29.0


def to_lab(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → float64 CIELAB (h, w, 3), channels L/a/b."""
    rgb = bgr[:, :, ::-1].astype(np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > _DELTA ** 3, np.cbrt(xyz), xyz / (3 * _DELTA ** 2) + 4.0 / 29.0)
    lab = np.empty_like(f)
    lab[..., 0] = 116.0 * f[..., 1] - 16.0
    lab[..., 1] = 500.0 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200.0 * (f[..., 1] - f[..., 2])
    return lab


def chroma_of(lab: np.ndarray) -> np.ndarray:
    return np.hypot(lab[..., 1], lab[..., 2])


def hue_of(lab: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0


def hue_delta(hue_a: np.ndarray, hue_b: np.ndarray) -> np.ndarray:
    """Circular |Δhue| in degrees, elementwise."""
    d = (hue_a - hue_b + 180.0) % 360.0 - 180.0
    return np.abs(d)


def restore_fidelity(out_bgr: np.ndarray, scan_bgr: np.ndarray,
                     restore_mask: np.ndarray) -> float:
    """Share of the variant's declared restore mask where output is exactly
    scan-equal (all three channels)."""
    if not restore_mask.any():
        return 1.0
    equal = np.all(out_bgr[restore_mask] == scan_bgr[restore_mask], axis=1)
    return float(equal.mean())


def hue_kept(out_bgr: np.ndarray, ref_bgr: np.ndarray) -> dict:
    """Share of reference-colored pixels (chroma > 10) whose hue is within
    15° of the variant's hue and which the variant did not gray out
    (chroma > 5). Formalizes the polish-ladder count. The reference must
    be a COLORED image (raw_flux or mcv2_prepared)."""
    lab_out, lab_ref = to_lab(out_bgr), to_lab(ref_bgr)
    ref_colored = chroma_of(lab_ref) > CHROMA_COLORED
    n = int(ref_colored.sum())
    if n == 0:
        return {"share": None, "n_ref_colored": 0}
    kept = (chroma_of(lab_out) > CHROMA_KEPT_MIN) & ref_colored \
        & (hue_delta(hue_of(lab_out), hue_of(lab_ref)) <= HUE_TOLERANCE_DEG)
    return {"share": float(kept.sum() / n), "n_ref_colored": n}


def sampling_mask(scan_bgr: np.ndarray) -> np.ndarray:
    """Non-ink non-paper sampling mask on the scan (quality_score convention)."""
    gray = scan_bgr[:, :, 0] * 0.114 + scan_bgr[:, :, 1] * 0.587 \
        + scan_bgr[:, :, 2] * 0.299  # BT.601 gray, as cv2.cvtColor computes it
    return (gray > 35) & (gray < 235)


def chroma_stats(out_bgr: np.ndarray, scan_bgr: np.ndarray, refs: dict) -> dict:
    """Chroma level of the variant on scan-sampled pixels plus signed
    saturation deltas vs the scan, the mcv2 draft and the FLUX raw (the
    colored references, when present)."""
    mask = sampling_mask(scan_bgr)
    ch_out = chroma_of(to_lab(out_bgr))[mask]
    ch_scan = chroma_of(to_lab(scan_bgr))[mask]
    out = {
        "chroma_mean": float(ch_out.mean()) if ch_out.size else 0.0,
        "chroma_std": float(ch_out.std()) if ch_out.size else 0.0,
        "sat_delta_vs_scan": float(ch_out.mean() - ch_scan.mean()) if ch_out.size else 0.0,
    }
    if ch_out.size:
        if refs.get("draft") is not None:
            ch_draft = chroma_of(to_lab(refs["draft"]))[mask]
            out["sat_delta_vs_draft"] = float(ch_out.mean() - ch_draft.mean())
        if refs.get("raw") is not None:
            ch_raw = chroma_of(to_lab(refs["raw"]))[mask]
            out["sat_delta_vs_raw"] = float(ch_out.mean() - ch_raw.mean())
    return out


def edge_halo(out_bgr: np.ndarray, raw_bgr: np.ndarray, ring: np.ndarray) -> dict:
    """Halo phenomena on the restore-boundary ring, against the RAW.

    ring: dilate(restore_union) & ~restore_union — a defined ~5 px band of
    non-pasted pixels immediately outside the paste boundary. Both values
    are signed means over that band; the monochrome scan is never an
    input (its chroma is ~0, which would reduce the metric to plain
    saturation — the defect this replaces).
    """
    if not ring.any():
        return {"ring_chroma_drop": 0.0, "ring_luma_shift": 0.0}
    lab_out, lab_raw = to_lab(out_bgr), to_lab(raw_bgr)
    return {
        "ring_chroma_drop": float(
            (chroma_of(lab_raw)[ring] - chroma_of(lab_out)[ring]).mean()),
        "ring_luma_shift": float(
            (lab_out[..., 0][ring] - lab_raw[..., 0][ring]).mean()),
    }


def _sobel(gray: np.ndarray) -> np.ndarray:
    """Separable 3×3 Sobel on float64 with cv2-style reflect-101 borders."""
    padded = np.pad(gray, 1, mode="reflect")
    kx = np.array([-1.0, 0.0, 1.0])
    gx = ndimage.correlate1d(padded, kx, axis=1, mode="nearest")
    gx = ndimage.correlate1d(gx, np.array([1.0, 2.0, 1.0]), axis=0, mode="nearest")
    gy = ndimage.correlate1d(padded, kx, axis=0, mode="nearest")
    gy = ndimage.correlate1d(gy, np.array([1.0, 2.0, 1.0]), axis=1, mode="nearest")
    return np.hypot(gx[1:-1, 1:-1], gy[1:-1, 1:-1])


def _gray_bt601(bgr: np.ndarray) -> np.ndarray:
    return bgr[:, :, 0] * 0.114 + bgr[:, :, 1] * 0.587 + bgr[:, :, 2] * 0.299


def line_sharpness(out_bgr: np.ndarray, scan_bgr: np.ndarray,
                   lineart: np.ndarray) -> float:
    """Mean Sobel gradient magnitude on ink pixels, variant over scan.
    1.0 = as sharp as the scan; < 1 = softened."""
    if not lineart.any():
        return 1.0
    m_out = _sobel(_gray_bt601(out_bgr).astype(np.float64))[lineart]
    m_scan = _sobel(_gray_bt601(scan_bgr).astype(np.float64))[lineart]
    denom = float(m_scan.mean())
    if denom <= 1e-6:
        return 1.0
    return float(m_out.mean() / denom)


def ink_bleed(out_bgr: np.ndarray, scan_bgr: np.ndarray) -> float:
    """Mean chroma on ink pixels (gray <= 50); 0.0 when fewer than 50 px.
    True-CIELAB neutrals carry ~1e-6 chroma (matrix rounding), so 'no
    bleed' reads near-zero, not exactly zero."""
    gray = _gray_bt601(scan_bgr)
    ink = gray <= 50
    if int(ink.sum()) < 50:
        return 0.0
    return float(chroma_of(to_lab(out_bgr))[ink].mean())


def evaluate_variant(vid: str, out_bgr: np.ndarray, scan_bgr: np.ndarray,
                     refs: dict, masks: dict) -> dict:
    """All supported metrics for one variant of one page.

    refs: {"raw": flux_raw (REQUIRED, aligned to scan dims),
           "draft": mcv2_raw | None, "prepared": mcv2_prepared | None} —
    every entry already aligned to the scan (see benchmark._align; the
    alignment interpolation is recorded in the bundle manifest).
    Each variant's exactness claim: V3 pastes the undilated union, every
    other variant pastes the shipped d3 union.
    """
    if vid == "V3":
        union = masks["lineart_d0"] | masks["bubble"] | masks["gutter"]
    else:
        union = masks["restore_union"]
    m: dict = {
        "restore_fidelity": restore_fidelity(out_bgr, scan_bgr, union),
        "hue_kept_raw": hue_kept(out_bgr, refs["raw"]),
        "hue_kept_prepared": (hue_kept(out_bgr, refs["prepared"])
                              if refs.get("prepared") is not None else None),
        **chroma_stats(out_bgr, scan_bgr, refs),
        "edge_halo": edge_halo(out_bgr, refs["raw"], masks["edge_ring"]),
        "line_sharpness": line_sharpness(out_bgr, scan_bgr, masks["lineart_d3"]),
        "ink_bleed": ink_bleed(out_bgr, scan_bgr),
    }
    q = quality_score.evaluate(out_bgr, scan_bgr)
    m["q_score"] = {"score": q.score, "issues": list(q.issues),
                    "skin_safety": q.skin_safety, "bleed_score": q.bleed_score}
    return m
