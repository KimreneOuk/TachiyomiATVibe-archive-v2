"""Regression pin for QUEUED CORRECTION Q-1 (PATCHES-v2.md).

Coordinator finding: "selecting it is rejected, the shipped stages run
instead" contradicts itself — the second clause implies a silent fallback
the dispatch seam never performs. The corrected wording must state only
that selection is rejected; copying this test into tests/ verifies the fix.
"""
from pipeline.artifacts import PIPELINE_REGISTRY


def test_stage_differences_rejects_without_implying_fallback():
    for pid in ("pipeline_v2", "pipeline_v3"):
        spec = PIPELINE_REGISTRY[pid]
        text = spec.stage_differences.lower()
        assert "rejected" in text                      # selection is refused
        assert "run instead" not in text               # no fallback implication
        assert "shipped stages run" not in text        # no fallback implication
        assert spec.summary.lower() in text            # intent stays the user's words


def test_pipeline_v1_wording_experimental_without_quality_claims():
    spec = PIPELINE_REGISTRY["pipeline_v1"]
    text = spec.stage_differences.lower()
    assert spec.available is True and spec.experimental is True
    assert "experimental" in text
    assert "raw_flux" in text                       # unset resolves to raw_flux
    assert "user-directed" in text                  # fidelity default, honest provenance
    assert "no quality claims" in text
    # stale copy regression pins: shipped is no longer the served default claim
    assert "unset selects the shipped profile" not in text
    assert "stays the default" not in text
    assert "baseline comparison gate" not in text   # default changed by directive
    assert "run instead" not in text
