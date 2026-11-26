"""CPU-only proofs for the pipeline_v2 schedule seams (pipeline/schedule.py
mirrors of ComfyUI's scheduling math)."""
import pytest

from pipeline.schedule import (
    LEGACY_V0_BACKBONE,
    LEGACY_V0_TAIL,
    get_schedule,
    grid_tail_walk,
    model_sampling_flux_sigmas,
    native_full_walk,
    refine_tail_schedule,
    rescaled_walk,
    scaled_dims,
    seq_len_for_image,
    split_sigmas_denoise,
)

PAGE = (1400, 2000)
SEQ_REFINE = seq_len_for_image(*PAGE, 0.8)   # 3276 for 766x1095
SEQ_PLAIN = seq_len_for_image(*PAGE, 1.0)    # 4098 for 857x1224


def test_scaled_dims_match_the_real_node_math():
    assert scaled_dims(1400, 2000, 0.8) == (766, 1095)
    assert scaled_dims(1400, 2000, 1.0) == (857, 1224)
    assert scaled_dims(1024, 1024, 1.0) == (1024, 1024)


def test_schedule_shape_invariants():
    s = get_schedule(8, SEQ_REFINE)
    assert s[0] == 1.0 and s[-1] == 0.0
    assert all(a > b for a, b in zip(s, s[1:]))
    assert len(s) == 9


def test_native_full_walk_exact_counts_and_draft_elimination():
    for n in range(1, 5):
        w = native_full_walk(n, SEQ_REFINE)
        assert w["evaluations"] == n
        assert w["taxonomy"] == "native"
        assert w["start_sigma"] == 1.0
        assert w["draft_weight"] == 0.0   # exact: x0 = 1.0*noise + 0.0*latent
        assert len(w["walk_sigmas"]) == n + 1
    with pytest.raises(ValueError):
        native_full_walk(5, SEQ_REFINE)


def test_draft_weight_is_exact_in_every_mode():
    """x0 = sigma*noise + (1-sigma)*latent (CONST.noise_scaling): the draft
    latent's weight is exactly 1 - start_sigma. Shipped v0 carries the draft
    at only 6.25%."""
    for e in range(1, 5):
        for backbone in range(e + 1, 9):
            w = grid_tail_walk(e, backbone, SEQ_REFINE)
            assert w["evaluations"] == e
            assert w["draft_weight"] == pytest.approx(1.0 - w["start_sigma"], abs=1e-7)
    r = rescaled_walk(4, 0.5, SEQ_REFINE)
    assert r["draft_weight"] == pytest.approx(0.5, abs=1e-7)
    v0 = refine_tail_schedule(LEGACY_V0_BACKBONE, LEGACY_V0_TAIL, SEQ_REFINE)
    assert v0["draft_weight"] == pytest.approx(0.0625, abs=5e-4)


def test_strength_ladders_are_monotone_and_pinned():
    ladder_heads = {
        1: [0.9033, 0.8227, 0.7546, 0.6962, 0.6456, 0.6014, 0.5624],
        2: [0.9489, 0.9022, 0.8594, 0.8200, 0.7836, 0.7499],
        3: [0.9651, 0.9322, 0.9011, 0.8716, 0.8437],
        4: [0.9734, 0.9480, 0.9235, 0.9000],
    }
    for e, heads in ladder_heads.items():
        starts = [grid_tail_walk(e, b, SEQ_REFINE)["start_sigma"]
                  for b in range(e + 1, 9)]
        assert [round(s, 4) for s in starts] == heads
        assert [1.0] + starts == sorted([1.0] + starts, reverse=True)
    with pytest.raises(ValueError):
        grid_tail_walk(5, 8, SEQ_REFINE)   # v2 envelope rejects; v0 seam owns (8,5)


def test_rescaled_walk_keeps_count_exact_and_stays_monotone():
    w = rescaled_walk(4, 0.5, SEQ_REFINE)
    assert w["evaluations"] == 4 and w["taxonomy"] == "experimental_rescaled"
    walk = w["walk_sigmas"]
    assert walk[-1] == 0.0
    assert all(a > b for a, b in zip(walk, walk[1:]))
    native = native_full_walk(4, SEQ_REFINE)["walk_sigmas"]
    assert walk[1] == pytest.approx(0.5 * native[1], abs=5e-4)
    with pytest.raises(ValueError):
        rescaled_walk(4, 0.0, SEQ_REFINE)


def test_set_first_sigma_injection_is_a_monotonicity_trap():
    s4 = get_schedule(4, SEQ_REFINE)
    injected = [0.5] + s4[1:]
    assert not all(a > b for a, b in zip(injected, injected[1:]))
    ok = [0.97] + s4[1:]
    assert all(a > b for a, b in zip(ok, ok[1:]))


def test_native_vs_tail_non_nesting():
    s8 = get_schedule(8, SEQ_REFINE)
    native3 = get_schedule(3, SEQ_REFINE)
    tail3 = s8[5:]
    assert native3[0] == 1.0 and tail3[0] == pytest.approx(0.8437, abs=5e-4)
    assert native3 != tail3


def test_split_sigmas_denoise_quirks_at_small_n():
    s = get_schedule(2, SEQ_REFINE)
    noop = split_sigmas_denoise(s, 0.25)
    assert noop["evaluations"] == 0 and noop["walk_sigmas"] == [0.0]
    full = split_sigmas_denoise(s, 0.75)
    assert full["evaluations"] == 2 and full["start_sigma"] == 1.0
    s3 = get_schedule(3, SEQ_REFINE)
    assert split_sigmas_denoise(s3, 0.5)["evaluations"] == \
        split_sigmas_denoise(s3, 0.75)["evaluations"] == 2


def test_model_sampling_flux_space_is_not_native():
    ms = model_sampling_flux_sigmas(4)
    native = get_schedule(4, SEQ_REFINE)
    assert ms[1] == pytest.approx(0.8584, abs=5e-4)
    assert native[1] == pytest.approx(0.9651, abs=5e-4)
    assert ms != native


def test_start_sigma_is_resolution_dependent():
    a = grid_tail_walk(2, 3, seq_len_for_image(1000, 1400, 0.8))["start_sigma"]
    b = grid_tail_walk(2, 3, seq_len_for_image(1200, 1700, 0.8))["start_sigma"]
    assert a != b


def test_legacy_v0_tail_mechanism_unchanged():
    s = refine_tail_schedule(LEGACY_V0_BACKBONE, LEGACY_V0_TAIL, SEQ_REFINE)
    assert s["split_step"] == 3
    assert round(s["start_sigma"], 2) == 0.94
    with pytest.raises(ValueError):
        refine_tail_schedule(8, 8, SEQ_REFINE)
