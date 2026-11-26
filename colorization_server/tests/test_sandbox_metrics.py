"""Sandbox metrics: small hand-built cases + determinism + the review's
positive/negative controls for halo and hue (Findings 2 and 3)."""
import json

import cv2
import numpy as np
import pytest

from sandbox import metrics as mets
from sandbox.restoration_variants import mask_bundle, run_variant
from sandbox_fixtures import synth_raw, synth_scan


def test_restore_fidelity_exact_and_broken():
    scan = synth_scan(96, 80)
    mask = np.zeros(scan.shape[:2], bool)
    mask[10:20, 10:20] = True
    assert mets.restore_fidelity(scan, scan, mask) == 1.0
    broken = scan.copy()
    broken[15, 15] = (1, 2, 3)
    assert mets.restore_fidelity(broken, scan, mask) < 1.0
    assert mets.restore_fidelity(broken, scan, np.zeros_like(mask)) == 1.0


def _colored_bgr(hue_deg: float, chroma: float = 40.0) -> np.ndarray:
    a = chroma * np.cos(np.radians(hue_deg))
    b = chroma * np.sin(np.radians(hue_deg))
    lab = np.full((16, 16, 3), 128, np.float32)
    lab[..., 0] = 160.0
    lab[..., 1] = 128.0 + a
    lab[..., 2] = 128.0 + b
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def test_hue_kept_same_and_rotated():
    ref = _colored_bgr(30.0)
    assert mets.hue_kept(ref.copy(), ref)["share"] == 1.0
    rotated = _colored_bgr(120.0)
    assert mets.hue_kept(rotated, ref)["share"] == 0.0
    assert mets.hue_kept(rotated, ref)["n_ref_colored"] > 0


def test_hue_kept_on_monochrome_reference_is_none():
    """The review's F3 premise, on a truly gray image: a monochrome
    reference has no colored pixels, so hue-vs-scan is structurally dead —
    which is why hue is measured against raw/prepared only."""
    gray = np.full((16, 16, 3), 128, np.uint8)
    assert mets.hue_kept(_colored_bgr(30.0), gray) == {"share": None,
                                                       "n_ref_colored": 0}


def test_edge_halo_controls():
    """Review Finding 2, with synthetic positive/negative controls on a
    defined ring: identity -> ~0; desaturated fringe -> positive chroma
    drop; brightened fringe -> positive luma shift; saturation GAIN is a
    negative drop, not a halo."""
    img = np.full((48, 64, 3), (90, 90, 200), np.uint8)  # BGR: saturated red field
    ring = np.zeros((48, 64), bool)
    ring[20:26, 12:52] = True

    ident = mets.edge_halo(img, img, ring)
    assert abs(ident["ring_chroma_drop"]) < 1e-6
    assert abs(ident["ring_luma_shift"]) < 1e-6

    desat = img.copy()
    gray = mets._gray_bt601(desat)
    desat[ring] = (np.stack([gray] * 3, axis=-1))[ring].astype(np.uint8)
    drop = mets.edge_halo(desat, img, ring)
    assert drop["ring_chroma_drop"] > 5.0     # positive control: halo present
    # gray substitution is not exactly luma-preserving in CIELAB (±1); the
    # control's claim is the chroma drop, not luma silence
    assert abs(drop["ring_luma_shift"]) < 2.0

    bright = np.full_like(img, (130, 130, 240))
    shift = mets.edge_halo(bright, img, ring)
    assert shift["ring_luma_shift"] > 10.0    # positive control: bright fringe
    # no chroma-neutrality claim here: uniform brightening shifts CIELAB
    # chroma slightly too; chroma claims are covered by the controls above

    sat = img.copy()
    sat[ring] = (60, 60, 240)                 # same hue, pushed further out
    gain = mets.edge_halo(sat, img, ring)
    assert gain["ring_chroma_drop"] < 0.0     # gain is signed, never a halo


def test_edge_halo_empty_ring_zero():
    scan = synth_scan(64, 64)
    raw = synth_raw(scan, scale=0.5)
    out = mets.edge_halo(raw, scan, np.zeros((64, 64), bool))
    assert out == {"ring_chroma_drop": 0.0, "ring_luma_shift": 0.0}


def test_line_sharpness_identity():
    scan = synth_scan(64, 80)
    assert mets.line_sharpness(scan, scan,
                               np.ones(scan.shape[:2], bool)) == pytest.approx(1.0)


def test_ink_bleed_pasted_vs_colored():
    scan = np.zeros((64, 64, 3), np.uint8)
    scan[:] = 20  # all ink
    pasted = scan.copy()
    # true CIELAB keeps ~1e-6 chroma on neutrals (matrix rounding) — the
    # shipped chain's cv2 LAB gave exact zeros; the metric semantics are
    # unchanged: gray ink bleeds ~nothing, tinted ink bleeds visibly.
    assert mets.ink_bleed(pasted, scan) == pytest.approx(0.0, abs=1e-4)
    tinted = scan.copy()
    tinted[..., 2] = 200  # red tint on the ink
    assert mets.ink_bleed(tinted, scan) > 0.0


def test_hue_kept_raw_control_against_v0():
    """Review F3 verification: on a synthetic colored raw, hue_kept_raw for
    the shipped baseline must be a valid, high share (> 0.9) — the metric
    the old code never computed."""
    scan = np.full((128, 128, 3), 140, np.uint8)     # flat tone: no fade
    cv2.line(scan, (0, 60), (127, 60), (20, 20, 20), 2)
    raw = np.full((128, 128, 3), (60, 60, 200)[::-1], np.uint8)  # warm red
    raw[56:64, :] = (60, 60, 60)                     # dark band over the line
    out = run_variant("V0", raw, scan)
    masks = mask_bundle(scan)
    refs = {"raw": raw, "draft": None, "prepared": None}
    entry = mets.evaluate_variant("V0", out, scan, refs, masks)
    hk = entry["hue_kept_raw"]
    assert hk is not None and hk["n_ref_colored"] > 0
    assert hk["share"] > 0.9
    assert entry["hue_kept_prepared"] is None        # honest gap when absent
    assert entry["sat_delta_vs_raw"] is not None


def test_evaluate_variant_deterministic_and_truthful():
    scan = synth_scan()
    raw = synth_raw(scan)
    # refs must arrive aligned to the scan — benchmark._align guarantees
    # that; the unit test mirrors the contract explicitly
    h, w = scan.shape[:2]
    raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LANCZOS4)
    draft = cv2.resize(synth_raw(scan), (w, h), interpolation=cv2.INTER_CUBIC)
    masks = mask_bundle(scan)
    out = run_variant("V0", synth_raw(scan), scan)
    refs = {"raw": raw, "draft": draft, "prepared": draft}
    a = mets.evaluate_variant("V0", out, scan, refs, masks)
    b = mets.evaluate_variant("V0", out, scan, refs, masks)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["restore_fidelity"] == 1.0  # the shipped baseline claims exactness truthfully
    assert a["hue_kept_raw"]["share"] is not None
    assert set(a) >= {"restore_fidelity", "hue_kept_raw", "hue_kept_prepared",
                      "chroma_mean", "chroma_std", "sat_delta_vs_scan",
                      "sat_delta_vs_raw", "edge_halo", "line_sharpness",
                      "ink_bleed", "q_score"}
