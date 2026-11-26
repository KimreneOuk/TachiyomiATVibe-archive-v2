"""Integration-contract tests: pin the exact interfaces the v2 integration
extends. If any of these fail, the v2 wiring has drifted from the engine."""
import json
from pathlib import Path

import config
import engines.flux2_klein as fk
from pipeline.artifacts import get_pipeline

from pipeline.v2_sampling import legacy_v0_refine_patch


def test_node_id_defaults_match_live_config():
    assert config.NODE_STEPS == fk.NODE_STEPS
    assert config.NODE_SIGMA_SPLIT == fk.NODE_SIGMA_SPLIT
    assert config.NODE_MAIN == "76" and config.NODE_REF == "81"
    assert config.NODE_SAMPLER == "92:64"
    assert config.NODE_MANUAL_SIGMAS == "92:90"
    assert config.COMFY_PORT == 8188


def test_engine_constants_pin_the_v0_contract():
    assert fk.REFINE_SCHEDULE_STEPS == 8
    assert fk.REFINE_STEPS == 5
    assert fk.REFINE_SCHEDULE_STEPS - fk.REFINE_STEPS == 3


def test_current_params_interface_shape():
    p = fk.Flux2KleinParams()
    assert p.steps == 2 and p.megapixels == 1.0 and p.pipeline == "legacy_v0"
    assert p.errors() == []                      # shipped defaults are valid
    p5 = fk.Flux2KleinParams(steps=5)
    assert "steps must be 1-4" in p5.errors()    # plain-pass bound v2 must not touch


def test_parse_flux2_params_defaults_and_rejection():
    p, bad = fk.parse_flux2_params({})
    assert bad == [] and p.steps == 2
    p, bad = fk.parse_flux2_params({"f2_steps": "99"})
    assert any("steps must be 1-4" in e for e in bad)


def test_pipeline_v2_is_registered_unavailable_today():
    """The dispatch gate the coordinator will later flip: unknown/unavailable
    reject explicitly (never silent fallback)."""
    spec = get_pipeline("pipeline_v2")
    assert not spec.available
    p = fk.Flux2KleinParams(pipeline="pipeline_v2")
    assert any("unavailable" in e for e in p.errors())
    p = fk.Flux2KleinParams(pipeline="pipeline_nope")
    assert any("unknown pipeline" in e for e in p.errors())


def test_legacy_v0_patch_matches_engine_behavior_on_real_template():
    wf = json.loads((Path(config.PACKAGE_DIR) / "workflows"
                     / "workflow_api_refine.json").read_text(encoding="utf-8"))
    patched = legacy_v0_refine_patch(
        wf, backbone=fk.REFINE_SCHEDULE_STEPS, tail=fk.REFINE_STEPS,
        node_steps=config.NODE_STEPS, node_sigma_split=config.NODE_SIGMA_SPLIT)
    # replicate the shipped lines (flux2_klein.py _queue_prompt refine branch)
    assert patched[config.NODE_STEPS]["inputs"]["steps"] == fk.REFINE_SCHEDULE_STEPS
    assert patched[config.NODE_SIGMA_SPLIT]["inputs"]["step"] == \
        fk.REFINE_SCHEDULE_STEPS - fk.REFINE_STEPS
    assert wf[config.NODE_STEPS]["inputs"]["steps"] == 8   # caller untouched


def test_sampler_node_id_pin():
    wf = json.loads((Path(config.PACKAGE_DIR) / "workflows"
                     / "workflow_api_refine.json").read_text(encoding="utf-8"))
    assert wf[config.NODE_SAMPLER]["class_type"] == "SamplerCustomAdvanced"
    assert wf[config.NODE_SAMPLER]["inputs"]["sigmas"] == [
        config.NODE_SIGMA_SPLIT, 1]
