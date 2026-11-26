"""Engine-level v2 gating tests: pipeline_v2 fields are explicit-only,
rejected on other pipelines, and the registry gate stays closed until the
coordinator enables it. legacy_v0/v1 behavior is untouched."""
from pipeline.artifacts import PIPELINE_V2, get_pipeline, pipelines_catalog
from engines.flux2_klein import Flux2KleinParams, parse_flux2_params


def test_defaults_carry_no_v2_fields():
    p = Flux2KleinParams()
    assert p.evaluations is None and p.strength is None and p.draft_chroma is None
    assert p.errors() == []


def test_v2_fields_on_other_pipelines_are_rejected_not_ignored():
    p = Flux2KleinParams(evaluations=2)
    assert any("require pipeline 'pipeline_v2'" in e for e in p.errors())
    p = Flux2KleinParams(strength="native")
    assert any("require pipeline 'pipeline_v2'" in e for e in p.errors())
    p = Flux2KleinParams(draft_chroma=0.9)
    assert any("require pipeline 'pipeline_v2'" in e for e in p.errors())


def test_v2_requires_explicit_values_no_defaults():
    p = Flux2KleinParams(pipeline=PIPELINE_V2)
    bad = p.errors()
    assert any("ships no defaults" in e for e in bad)
    assert any("unavailable" in e for e in bad)   # registry gate still closed


def test_v2_valid_spec_passes_field_validation_gate_still_closed():
    p = Flux2KleinParams(pipeline=PIPELINE_V2, evaluations=2,
                         strength="native_grid:8", draft_chroma=0.8,
                         draft_refine=True)
    bad = p.errors()
    assert bad == ["pipeline 'pipeline_v2' unavailable: implemented in this "
                   "build; experimental — availability gated on baseline "
                   "approval (no unmeasured defaults)"]


def test_v2_field_validation_bounds():
    p = Flux2KleinParams(pipeline=PIPELINE_V2, evaluations=5,
                         strength="native", draft_chroma=0.8)
    assert any("evaluations must be 1..4" in e for e in p.errors())
    p = Flux2KleinParams(pipeline=PIPELINE_V2, evaluations=2,
                         strength="native_grid:2", draft_chroma=0.8)
    assert any("backbone must be 3..8" in e for e in p.errors())
    p = Flux2KleinParams(pipeline=PIPELINE_V2, evaluations=4,
                         strength="sigma:1.5", draft_chroma=0.8)
    assert any("sigma strength must be in (0.0, 1.0]" in e for e in p.errors())
    p = Flux2KleinParams(pipeline=PIPELINE_V2, evaluations=4,
                         strength="native", draft_chroma=1.5)
    assert any("draft_chroma must be 0.0-1.0" in e for e in p.errors())


def test_sigma_mode_template_requirement_is_satisfied_in_this_build():
    p = Flux2KleinParams(pipeline=PIPELINE_V2, evaluations=4,
                         strength="sigma:0.5", draft_chroma=0.8)
    assert not any("workflow_api_refine_v2" in e for e in p.errors())


def test_parser_reads_v2_fields_and_defaults_to_none():
    p, bad = parse_flux2_params({})
    assert bad == []
    assert p.evaluations is None and p.strength is None and p.draft_chroma is None
    # v2 fields on the default pipeline are REJECTED, not silently ignored
    p, bad = parse_flux2_params({"f2_evaluations": "2", "f2_strength": "native_grid:8",
                                 "f2_draft_chroma": "0.9"})
    assert any("require pipeline 'pipeline_v2'" in e for e in bad)
    assert p.evaluations == 2 and p.strength == "native_grid:8"
    assert p.draft_chroma == 0.9


def test_catalog_exposes_sampling_capabilities_for_v2_only():
    cat = pipelines_catalog()
    v2 = [e for e in cat if e["id"] == PIPELINE_V2][0]
    assert "sampling_capabilities" in v2
    caps = v2["sampling_capabilities"]
    assert caps["refine_pass_v2"]["evaluations_bounds"] == [1, 4]
    for entry in cat:
        if entry["id"] != PIPELINE_V2:
            assert "sampling_capabilities" not in entry


def test_registry_v2_gate_is_closed_and_truthful():
    spec = get_pipeline(PIPELINE_V2)
    assert spec.available is False
    assert spec.experimental is True
    assert "gated on baseline approval" in spec.unavailable_reason
    assert "not implemented" not in spec.unavailable_reason
