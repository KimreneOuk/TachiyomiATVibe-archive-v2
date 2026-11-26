"""Pipeline dispatch seam: explicit reject, load-bearing registration,
default legacy_v0, experimental pipeline_v1, truthful manifest id, parser-level rejection.
"""
import pytest

from conftest import make_png

from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, parse_flux2_params
from pipeline.artifacts import PIPELINE_REGISTRY
from pipeline.dispatch import PipelineDispatcher, PipelineUnavailable


class FakeComfy:
    server_address = "fake:8188"

    def is_healthy(self, timeout=5.0):
        return True

    def upload_bytes(self, data, name_hint="input.png"):
        return "in.png"

    def queue_prompt(self, workflow):
        return "pid"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        return {"filename": "out.png", "type": "output"}

    def fetch_image(self, img):
        return make_png(color=(90, 200, 120))

    def free_memory(self):
        pass


def noop(*_a, **_k):
    pass


def test_legacy_v0_dispatches_to_registered_runner():
    d = PipelineDispatcher()
    seen = {}

    def runner(image_bytes, params, progress, refs=None):
        seen["image"] = image_bytes
        return {"engine": "x"}, b"png"

    d.register("legacy_v0", runner)
    meta, png = d.run(b"page", Flux2KleinParams(), noop)
    assert (meta, png) == ({"engine": "x"}, b"png") and seen["image"] == b"page"


def test_pipeline_v1_dispatches_to_registered_runner():
    d = PipelineDispatcher()
    seen = {}

    def v1_runner(image_bytes, params, progress, refs=None):
        seen["pipeline"] = params.pipeline
        return {"pipeline": "pipeline_v1"}, b"v1png"

    d.register("legacy_v0", lambda *a, **k: ({"pipeline": "legacy_v0"}, b"v0png"))
    d.register("pipeline_v1", v1_runner)
    meta, png = d.run(b"page", Flux2KleinParams(pipeline="pipeline_v1"), noop)
    assert (meta, png) == ({"pipeline": "pipeline_v1"}, b"v1png")
    assert seen["pipeline"] == "pipeline_v1"


def test_unknown_pipeline_rejected_not_fallback():
    d = PipelineDispatcher()
    d.register("legacy_v0", lambda *a, **k: ({"ok": True}, b""))
    with pytest.raises(PipelineUnavailable, match="unknown pipeline 'nope'"):
        d.resolve("nope")


def test_unavailable_pipelines_rejected_with_reason():
    d = PipelineDispatcher()
    d.register("legacy_v0", lambda *a, **k: ({"ok": True}, b""))
    with pytest.raises(PipelineUnavailable, match="gated on baseline approval"):
        d.run(b"page", Flux2KleinParams(pipeline="pipeline_v2"), noop)
    with pytest.raises(PipelineUnavailable, match="not implemented in this build"):
        d.run(b"page", Flux2KleinParams(pipeline="pipeline_v3"), noop)


def test_available_pipeline_without_runner_is_hard_error():
    """Load-bearing proof: an available id with no registration fails loudly
    instead of falling back to any engine path."""
    d = PipelineDispatcher()  # nothing registered
    with pytest.raises(PipelineUnavailable, match="no registered runner"):
        d.resolve("legacy_v0")
    with pytest.raises(PipelineUnavailable, match="no registered runner"):
        d.resolve("pipeline_v1")


def test_registering_unavailable_pipeline_is_config_error():
    d = PipelineDispatcher()
    with pytest.raises(ValueError, match="unavailable pipeline"):
        d.register("pipeline_v3", lambda *a, **k: None)


def test_params_without_pipeline_field_default_legacy_v0():
    class LegacyParams:  # old callers' duck-typed params
        pass

    d = PipelineDispatcher()
    d.register("legacy_v0", lambda *a, **k: ({"ok": True}, b""))
    meta, _ = d.run(b"page", LegacyParams(), noop)
    assert meta == {"ok": True}


def test_parser_rejects_unknown_and_unavailable_before_queue():
    p, errors = parse_flux2_params({"f2_pipeline": "pipeline_v2"})
    assert p.pipeline == "pipeline_v2"
    assert any("unavailable" in e for e in errors)

    p, errors = parse_flux2_params({"f2_pipeline": "pipeline_v1"})
    assert p.pipeline == "pipeline_v1" and errors == []

    p, errors = parse_flux2_params({"f2_pipeline": "nope"})
    assert any("unknown pipeline" in e for e in errors)

    p, errors = parse_flux2_params({})
    assert p.pipeline == "legacy_v0" and errors == []


def test_registry_ids_names_and_user_descriptions():
    assert set(PIPELINE_REGISTRY) == {"legacy_v0", "pipeline_v1", "pipeline_v2", "pipeline_v3"}
    assert PIPELINE_REGISTRY["pipeline_v1"].summary == "Clean post-processing pipeline."
    assert PIPELINE_REGISTRY["pipeline_v2"].summary == "Decoupled FLUX pipeline."
    assert PIPELINE_REGISTRY["pipeline_v3"].summary == "MAGIv2 cast pipeline."
    assert PIPELINE_REGISTRY["legacy_v0"].available is True
    assert PIPELINE_REGISTRY["legacy_v0"].experimental is False
    assert PIPELINE_REGISTRY["pipeline_v1"].available is True
    assert PIPELINE_REGISTRY["pipeline_v1"].experimental is True
    assert "raw_flux" in PIPELINE_REGISTRY["pipeline_v1"].stage_differences.lower()
    assert "unset delivers the fetched flux bytes verbatim" in \
        PIPELINE_REGISTRY["pipeline_v1"].stage_differences.lower()
    # Studio UI contract: display names always present, planned specs carry
    # only the user's explicit descriptions and never imply fallback.
    for pid in ("legacy_v0", "pipeline_v1", "pipeline_v2", "pipeline_v3"):
        spec = PIPELINE_REGISTRY[pid]
        assert spec.name
        if not spec.available:
            assert "User-described intent" in spec.stage_differences
        # pipeline_v2 is implemented-but-gated; pipeline_v3 is still a plan
    expected_reason = {
        "pipeline_v2": "implemented in this build; experimental — availability "
                       "gated on baseline approval (no unmeasured defaults)",
        "pipeline_v3": "not implemented in this build",
    }
    for pid, reason in expected_reason.items():
        assert PIPELINE_REGISTRY[pid].unavailable_reason == reason


def test_manifest_pipeline_id_truthful(tmp_path):
    eng = Flux2KleinEngine(FakeComfy(), artifacts_runs_dir=tmp_path)
    meta, _ = eng.run(make_png(), Flux2KleinParams(), noop)
    assert meta["artifacts"]["pipeline"] == "legacy_v0"  # == requested id
