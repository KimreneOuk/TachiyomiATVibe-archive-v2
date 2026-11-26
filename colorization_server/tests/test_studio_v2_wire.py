"""Studio v2 wire contract: the UI's exact form field names bind to the
studio endpoint's declared unprefixed Form fields, and the admission snapshot
carries the same unprefixed keys. Gated selections reject 400 before any
upload persists or a stream starts; f2_* aliases stay bench/phone-only."""
import inspect

from conftest import make_png
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.studio_api import StudioApi
from engines.flux2_klein import Flux2KleinParams
from pipeline.artifacts import V2
from pipeline.dispatch import PipelineUnavailable
from pipeline.run_snapshot import make_snapshot

STUDIO_V2_FIELDS = ("evaluations", "strength", "draft_chroma")
ALIAS_FIELDS = ("f2_evaluations", "f2_strength", "f2_draft_chroma")


class FakeComfy:
    is_healthy = True
    server_address = "127.0.0.1:8188"


class GatedDispatcher:
    """Duck-typed dispatcher mirroring the real registry's availability."""

    def resolve(self, pipeline_id):
        if pipeline_id == V2.id:
            raise PipelineUnavailable(
                f"pipeline '{V2.id}' unavailable: {V2.unavailable_reason}")
        if pipeline_id != "legacy_v0":
            raise KeyError(f"unknown pipeline '{pipeline_id}'")

    def run(self, image_bytes, params, progress, refs=None):
        return {}, b""


def _client() -> TestClient:
    api = StudioApi(GatedDispatcher(), FakeComfy())
    app = FastAPI()
    api.register(app)
    return TestClient(app)


def test_endpoint_declares_unprefixed_v2_form_fields_only():
    params = inspect.signature(StudioApi.generate_batch_endpoint).parameters
    for name in STUDIO_V2_FIELDS:
        assert name in params, f"studio wire field '{name}' missing from endpoint"
    for name in ALIAS_FIELDS:
        assert name not in params, f"bench alias '{name}' must stay off the studio wire"


def test_malformed_unprefixed_number_binds_and_rejects_400():
    # The unprefixed name must reach the declared Form field: a malformed
    # number is caught by preflight even while the gate is closed.
    resp = _client().post(
        "/api/generate",
        data={"pipeline": "pipeline_v2", "evaluations": "abc",
              "strength": "", "draft_chroma": ""},
    )
    assert resp.status_code == 400
    assert "must be a number" in resp.json()["error"]


def test_f2_aliases_are_not_studio_wire_names():
    # With ONLY alias names sent, preflight sees no v2 fields at all: the
    # failure is the gate, never a malformed-number error on those values.
    resp = _client().post(
        "/api/generate",
        data={"pipeline": "pipeline_v2", "f2_evaluations": "abc",
              "f2_strength": "native", "f2_draft_chroma": "0.5"},
    )
    assert resp.status_code == 400
    body = resp.json()["error"]
    assert "must be a number" not in body
    assert "unavailable" in body


def test_gated_complete_spec_rejected_400_before_stream():
    resp = _client().post(
        "/api/generate",
        data={"pipeline": "pipeline_v2", "evaluations": "2",
              "strength": "native", "draft_chroma": "0.5"},
    )
    assert resp.status_code == 400
    assert "unavailable" in resp.json()["error"]


def test_submitted_snapshot_carries_unprefixed_keys_with_set_values():
    # batch_session builds submitted from dict(vars(params), ...): the exact
    # roundtrip the UI restores and compares against.
    params = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2,
                              strength="native", draft_chroma=0.5)
    submitted = dict(vars(params), use_ref=True, auto_ref=False, ref_path="")
    for name in STUDIO_V2_FIELDS:
        assert name in submitted
    for name in ALIAS_FIELDS:
        assert name not in submitted
    assert (submitted["evaluations"], submitted["strength"],
            submitted["draft_chroma"]) == (2, "native", 0.5)

    snap = make_snapshot(run_id="wiretest", pipeline=params.pipeline,
                         submitted=submitted, image_bytes=make_png(),
                         ref_bytes=None)
    assert snap["submitted"]["evaluations"] == 2
    assert snap["submitted"]["strength"] == "native"
    assert snap["submitted"]["draft_chroma"] == 0.5


def test_unset_v2_fields_serialize_as_null_for_legacy_runs():
    params = Flux2KleinParams()  # legacy_v0: v2 fields unset
    submitted = dict(vars(params), use_ref=True, auto_ref=False, ref_path="")
    assert submitted["evaluations"] is None
    assert submitted["strength"] is None
    assert submitted["draft_chroma"] is None
    snap = make_snapshot(run_id="wiretest", pipeline=params.pipeline,
                         submitted=submitted, image_bytes=make_png(),
                         ref_bytes=None)
    assert snap["submitted"]["evaluations"] is None
