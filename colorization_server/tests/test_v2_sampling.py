"""Tests for the v2 parameterization layer (pipeline/v2_sampling.py): exact
counts, separate strength, honest meta, workflow patches against the REAL
templates."""
import copy
import json
from pathlib import Path

import pytest

import config
from pipeline.v2_sampling import (
    SamplingSpec,
    apply_refine_patches,
    effective_meta,
    legacy_v0_refine_patch,
    parse_strength,
    resolve,
    validate,
)

WF_DIR = Path(config.PACKAGE_DIR) / "workflows"
SEQ = 3276  # 0.8MP on the representative 1400x2000 page


@pytest.fixture
def refine_wf():
    return json.loads((WF_DIR / "workflow_api_refine.json").read_text(encoding="utf-8"))


@pytest.fixture
def plain_wf():
    return json.loads((WF_DIR / "workflow_api_img2img.json").read_text(encoding="utf-8"))


# --- strength parsing -------------------------------------------------------

def test_parse_strength_modes():
    assert parse_strength("native") == ("native", None)
    assert parse_strength("NATIVE_GRID:8") == ("native_grid", 8)
    assert parse_strength(" sigma:0.5 ") == ("sigma", 0.5)


@pytest.mark.parametrize("raw", ["denoise:0.5", "grid:8", "", "native_grid",
                                 "sigma:.5", "native:"])
def test_parse_strength_rejects_unknown_forms(raw):
    with pytest.raises(ValueError, match="strength must be"):
        parse_strength(raw)


# --- validation (bounds are caller-supplied, wording references envelope) ---

def test_validate_rejects_counts_outside_advertised_envelope():
    assert any("evaluations must be 1..4" in e
               for e in validate(SamplingSpec(5, "native", 0.8)))
    assert validate(SamplingSpec(0, "native", 0.8))


def test_validate_native_grid_bounds_derive_from_evaluations():
    assert validate(SamplingSpec(2, "native_grid:8", 0.8)) == []
    assert validate(SamplingSpec(2, "native_grid:2", 0.8))
    assert validate(SamplingSpec(2, "native_grid:9", 0.8))
    assert any("must be 5..8" in e for e in validate(SamplingSpec(4, "native_grid:4", 0.8)))


def test_validate_sigma_and_chroma_bounds():
    assert validate(SamplingSpec(4, "sigma:1.0", 0.8)) == []
    assert validate(SamplingSpec(4, "sigma:0.0", 0.8))
    assert validate(SamplingSpec(4, "sigma:1.5", 0.8))
    assert validate(SamplingSpec(4, "native", 1.5))
    assert validate(SamplingSpec(4, "native", -0.1))


# --- resolve + effective meta ------------------------------------------------

@pytest.mark.parametrize("spec", [
    SamplingSpec(4, "native", 0.8),
    SamplingSpec(2, "native_grid:8", 0.8),
    SamplingSpec(3, "sigma:0.5", 1.0),
])
def test_every_mode_reports_exact_recomputed_counts(spec):
    facts = resolve(spec, SEQ)
    meta = effective_meta(spec, facts)
    assert meta["evaluations"] == spec.evaluations
    assert meta["evaluations"] == len(meta["walk_sigmas"]) - 1
    assert meta["draft_weight"] == pytest.approx(1.0 - meta["start_sigma"], abs=1e-3)
    assert meta["walk_sigmas"][-1] == 0.0
    assert meta["requested"] == spec.requested()


def test_effective_meta_language_is_truthful():
    """Honesty guard: no calibration/quality language may enter run meta."""
    spec = SamplingSpec(2, "native_grid:8", 0.8)
    text = json.dumps(effective_meta(spec, resolve(spec, SEQ))).lower()
    for banned in ("calibrat", "valid", "improv", "better", "quality"):
        assert banned not in text


# --- workflow patches against the REAL templates -----------------------------

def test_native_mode_patches_existing_nodes_only(refine_wf):
    original_steps = refine_wf[config.NODE_STEPS]["inputs"]["steps"]
    wf, facts = apply_refine_patches(refine_wf, SamplingSpec(2, "native", 0.8),
                                     seq_len=SEQ)
    assert wf[config.NODE_STEPS]["inputs"]["steps"] == 2
    assert wf[config.NODE_SIGMA_SPLIT]["inputs"]["step"] == 0
    assert facts["evaluations"] == 2
    assert refine_wf[config.NODE_STEPS]["inputs"]["steps"] == original_steps == 8


def test_native_grid_matches_prior_session_values(refine_wf):
    """E=2/N=8 lands on split 6, sigma 0.7499 -- the exact combination the
    prior session's results.json recorded for p007/p014/p029 steps=2."""
    wf, facts = apply_refine_patches(refine_wf, SamplingSpec(2, "native_grid:8", 0.8),
                                     seq_len=SEQ)
    assert wf[config.NODE_STEPS]["inputs"]["steps"] == 8
    assert wf[config.NODE_SIGMA_SPLIT]["inputs"]["step"] == 6
    assert round(facts["start_sigma"], 4) == 0.7499


def test_sigma_mode_requires_the_v2_template_variant(refine_wf):
    with pytest.raises(ValueError, match="workflow_api_refine_v2"):
        apply_refine_patches(refine_wf, SamplingSpec(4, "sigma:0.5", 0.8),
                             seq_len=SEQ)


def test_sigma_mode_fills_manual_sigmas_and_checks_wiring(refine_wf):
    variant = copy.deepcopy(refine_wf)
    variant[config.NODE_MANUAL_SIGMAS] = {"class_type": "ManualSigmas",
                                          "inputs": {"sigmas": "1, 0.5"}}
    variant[config.NODE_SAMPLER]["inputs"]["sigmas"] = [config.NODE_MANUAL_SIGMAS, 0]
    wf, facts = apply_refine_patches(
        variant, SamplingSpec(4, "sigma:0.5", 0.8), seq_len=SEQ,
        node_manual_sigmas=config.NODE_MANUAL_SIGMAS)
    sigmas = [float(x) for x in wf[config.NODE_MANUAL_SIGMAS]["inputs"]["sigmas"].split(",")]
    assert len(sigmas) == 5 and sigmas[0] == 0.5 and sigmas[-1] == 0.0
    assert wf[config.NODE_SAMPLER]["inputs"]["sigmas"] == [config.NODE_MANUAL_SIGMAS, 0]
    bad = copy.deepcopy(refine_wf)
    bad[config.NODE_MANUAL_SIGMAS] = {"class_type": "ManualSigmas",
                                      "inputs": {"sigmas": "1, 0.5"}}
    with pytest.raises(ValueError, match="must wire the sampler"):
        apply_refine_patches(bad, SamplingSpec(4, "sigma:0.5", 0.8),
                             seq_len=SEQ, node_manual_sigmas=config.NODE_MANUAL_SIGMAS)


def test_refine_patches_refuse_the_plain_template(plain_wf):
    """The plain pass has no SplitSigmas; v2 refine patches must not be
    applicable to it (mode confusion guard)."""
    with pytest.raises(KeyError):
        apply_refine_patches(plain_wf, SamplingSpec(2, "native", 0.8),
                             seq_len=4098)


def test_legacy_v0_patch_is_byte_equivalent_to_the_shipped_wiring(refine_wf):
    wf = legacy_v0_refine_patch(refine_wf, backbone=8, tail=5)
    assert wf[config.NODE_STEPS]["inputs"]["steps"] == 8
    assert wf[config.NODE_SIGMA_SPLIT]["inputs"]["step"] == 3
    expected = json.loads(json.dumps(refine_wf))
    expected[config.NODE_STEPS]["inputs"]["steps"] = 8
    expected[config.NODE_SIGMA_SPLIT]["inputs"]["step"] = 3
    assert wf == expected


def test_v2_template_variant_exists_and_is_wired():
    """The sigma mode's template ships with the mechanism (additive file)."""
    wf = json.loads((WF_DIR / "workflow_api_refine_v2.json").read_text(encoding="utf-8"))
    assert wf[config.NODE_MANUAL_SIGMAS]["class_type"] == "ManualSigmas"
    assert wf[config.NODE_SAMPLER]["inputs"]["sigmas"] == [config.NODE_MANUAL_SIGMAS, 0]
    assert config.V2_REFINE_WORKFLOW_FILE.exists()
