"""Sandbox V0 parity + one-factor isolation tests.

The structural isolation properties follow directly from the shipped
chain's algebra:
  V1 == V0 whenever the scan's max edge <= 1024 (the downscale cap is
       inactive), and may differ only through the guided filter otherwise;
  V3 == V0 outside xor(d3-union, d0-union) and may differ only inside it;
  V4 == V0 far from the restore union (feather alpha reaches ~2 px) and
       is never exact on the union boundary (soft trades exactness);
  V5 == V0 exactly where the L-blend weight is zero (flat white), differs
       where the ink-weight pulls L toward the scan;
  V6 == V0 wherever the paper fade tone is 1 (gray <= 240) and differs on
       unpasted paper, where V0 returns the scan but V6 keeps FLUX tone.

Synthetic pages are generated in-code (no external assets, nothing
unvetted); the scan mimics a manga page's gray structure and the raw
mimics a FLUX output: lower resolution, colored, blurred.
"""
import cv2
import dataclasses
import numpy as np
import pytest

from sandbox import metrics as mets
from sandbox.restoration_variants import (SHIPPED, VARIANT_IDS, VARIANTS,
                                          mask_bundle, restore_knobbed,
                                          restore_mask, run_variant)
from sandbox_fixtures import flat_colored, synth_raw, synth_scan


@pytest.fixture(scope="module")
def page():
    scan = synth_scan()
    return scan, synth_raw(scan)


def test_v0_delegates_and_knobbed_parity(page):
    """The knobbed mirror at shipped knobs is byte-identical to the shipped
    restore_native_ink — the guarantee that V1–V6 isolate real knobs."""
    scan, raw = page
    expected = run_variant("V0", raw, scan)  # delegates to restore_native_ink
    assert np.array_equal(restore_knobbed(raw, scan, SHIPPED), expected)


def test_v0_parity_with_odd_sizes():
    scan = synth_scan(200, 260)
    for scale in (0.5, 1.0):
        raw = synth_raw(scan, scale=scale)
        expected = run_variant("V0", raw, scan)
        assert np.array_equal(restore_knobbed(raw, scan, SHIPPED), expected)


def test_all_variants_shape_and_dtype(page):
    scan, raw = page
    for vid in VARIANT_IDS:
        out = run_variant(vid, raw, scan)
        assert out.shape == scan.shape and out.dtype == np.uint8, vid


def test_v1_equals_v0_when_cap_inactive(page):
    scan, raw = page  # 256x200: max edge <= 1024, no downscale either way
    assert np.array_equal(run_variant("V1", raw, scan), run_variant("V0", raw, scan))


def test_v1_may_differ_when_native_matters():
    scan = np.full((64, 1100, 3), 140, dtype=np.uint8)  # flat mid gray
    raw = np.zeros((64, 1100, 3), dtype=np.uint8)
    raw[:, :550] = (60, 60, 200)   # strong blue half
    raw[:, 550:] = (200, 60, 60)   # strong red half
    assert not np.array_equal(run_variant("V1", raw, scan), run_variant("V0", raw, scan))


def test_v2_differs_where_filter_matters(page):
    scan, raw = page
    v0, v2 = run_variant("V0", raw, scan), run_variant("V2", raw, scan)
    assert not np.array_equal(v0, v2)
    union = restore_mask(scan)
    # paste + fade are identical, so any difference must come from the filter
    assert np.array_equal(v2[union], v0[union])


def test_v3_isolation_xor_dilate(page):
    scan, raw = page
    v0, v3 = run_variant("V0", raw, scan), run_variant("V3", raw, scan)
    d3 = restore_mask(scan, line_dilate=3)
    d0 = restore_mask(scan, line_dilate=0)
    xor = d3 ^ d0
    assert xor.any(), "test page must have a dilation ring"
    same = v0 == v3
    assert np.all(same[~xor]), "V3/V0 must agree wherever the masks agree"
    assert np.any(~same[xor]), "V3/V0 must differ on the dilated ring"


def test_v4_soft_paste_isolation(page):
    scan, raw = page
    v0, v4 = run_variant("V0", raw, scan), run_variant("V4", raw, scan)
    union = restore_mask(scan)
    dist = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 3)
    assert np.array_equal(v4[dist > 4], v0[dist > 4])
    assert not np.array_equal(v4, v0)


def test_v4_fidelity_trades_exactness(page):
    scan, raw = page
    masks = mask_bundle(scan)
    f0 = mets.restore_fidelity(run_variant("V0", raw, scan), scan,
                               masks["restore_union"])
    f4 = mets.restore_fidelity(run_variant("V4", raw, scan), scan,
                               masks["restore_union"])
    assert f0 == 1.0
    assert f4 < f0


def test_v5_flux_l_isolation():
    """Where the L-blend weight is zero (flat white) V5 == V0; on a flat
    mid-gray page the ink-weight pulls V0's L toward the scan (paper fade
    is inactive at gray 100, isolating the L blend)."""
    white_scan, white_raw = flat_colored(128, 96, (120, 150, 180), gray_value=255)
    assert np.array_equal(run_variant("V5", white_raw, white_scan),
                          run_variant("V0", white_raw, white_scan))
    gray_scan, gray_raw = flat_colored(128, 96, (90, 90, 200), gray_value=100)
    assert not np.array_equal(run_variant("V5", gray_raw, gray_scan),
                              run_variant("V0", gray_raw, gray_scan))


def test_v6_no_fade_isolation(page):
    scan, raw = page
    v0, v6 = run_variant("V0", raw, scan), run_variant("V6", raw, scan)
    gray = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(v6[gray <= 240], v0[gray <= 240])
    unpasted_paper = (gray > 240) & (~restore_mask(scan))
    assert unpasted_paper.any()
    assert not np.array_equal(v6[unpasted_paper], v0[unpasted_paper])


def test_factor_matrix_is_one_factor_each():
    base = dataclasses.asdict(SHIPPED)
    expected_single = {
        "V1": ["filter_max_edge"], "V2": ["filter_on"], "V3": ["line_dilate"],
        "V4": ["soft_paste"], "V5": ["l_channel"], "V6": ["paper_fade"],
    }
    for vid, expected in expected_single.items():
        knobs = dataclasses.asdict(VARIANTS[vid].knobs)
        diffs = [k for k in base if knobs[k] != base[k]]
        assert diffs == expected, f"{vid} must isolate exactly one factor, got {diffs}"


def test_knob_lock_is_reentrant_and_guards_every_variant_path():
    """All shipped-chain executions (V0's own PostProcessor included) read
    the same process-global cap, so every variant path runs under one
    re-entrant lock; concurrent variants must reproduce sequential results
    exactly (coordinator guard requirement)."""
    import threading

    from sandbox import restoration_variants as rv

    assert isinstance(rv._KNOB_LOCK, type(threading.RLock()))
    scan, raw = synth_scan(), synth_raw(scan0 := synth_scan(), scale=0.5)
    expected = {vid: run_variant(vid, raw, scan) for vid in ("V0", "V1", "V5")}
    failures: list[str] = []

    def worker(vid: str):
        try:
            for _ in range(3):
                assert np.array_equal(run_variant(vid, raw, scan), expected[vid]), vid
        except AssertionError as exc:
            failures.append(str(exc))

    threads = [threading.Thread(target=worker, args=(vid,))
               for vid in ("V0", "V1", "V5", "V1", "V0")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures, failures
