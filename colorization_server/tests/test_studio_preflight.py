"""Studio preflight: rejection happens before any page is read or any run
starts — handler-level HTTP 400 plus defense in depth inside batch_process."""
from conftest import make_png

from studio.batch_session import batch_process, studio_preflight


class FakeDispatcher:
    """Duck-typed dispatcher whose resolve rejects the pipeline."""

    def __init__(self, fail=True):
        self.fail = fail
        self.run_calls = 0

    def resolve(self, pipeline_id):
        if self.fail:
            raise KeyError(f"unknown pipeline '{pipeline_id}'")

    def run(self, image_bytes, params, progress, refs=None):
        self.run_calls += 1
        return {}, b""


def test_preflight_rejects_unknown_pipeline_before_any_page(tmp_path):
    eng = FakeDispatcher(fail=True)
    errors = studio_preflight(eng, pipeline="nope", seed="", steps=2, cfg=1.0,
                              megapixels=1.0, unet_name=None, encoder_name=None,
                              draft_source="mcv2enh", draft_style="neutral")
    assert errors and "pipeline" in errors[0]


def test_preflight_rejects_invalid_seed_and_settings():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="legacy_v0", seed="abc", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral")
    assert any("seed must be an integer" in e for e in errors)
    errors = studio_preflight(eng, pipeline="legacy_v0", seed="9" * 20,
                              steps=99, cfg=1.0, megapixels=9.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral")
    joined = "; ".join(errors)
    assert "seed must be within 0..10^14" in joined
    assert "steps must be 1-4" in joined
    assert "megapixels must be 0.25-2.0" in joined


def test_preflight_accepts_the_shipped_defaults():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="legacy_v0", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral")
    assert errors == []


def test_batch_process_rejects_before_any_page_read_or_run(tmp_path):
    """Defense in depth: even a bypassed handler fails with exactly one
    error event, zero engine runs — and the page file below is CORRUPT, so
    reaching it at all would mean the preflight did not fire first."""
    page = tmp_path / "corrupt.png"
    page.write_bytes(b"this is not a png")
    eng = FakeDispatcher(fail=True)
    events = list(batch_process(
        eng, list_of_images=[type("F", (), {"name": str(page)})()],
        ref_image_input=None, prompt_text="colour", use_ref=False,
        folder_name_input="s", steps=2, auto_ref_switch=False,
        pipeline="nope"))
    assert len(events) == 1
    gallery, msg, last_saved, stats = events[0]
    assert "Rechazo previo" in msg and "nope" in msg
    assert gallery == [] and eng.run_calls == 0
    assert stats.get("stage") == "Error"

import hashlib
import io
import json
import urllib.parse
from pathlib import Path
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api.studio_api import StudioApi


def test_autorefs_chain_sse_gallery_payload_integrity(tmp_path, monkeypatch):
    """Auto-reference chaining across page 1 and page 2:
    - Page 1 has no predecessor reference; refs_sha256 is empty, reference locator is empty.
    - Before state advances to page 2, page 1's saved output becomes page 2's reference.
    - Page 2's SSE gallery event carries the exact reference_path, reference_url,
      and refs_sha256 reflecting the exact consumed bytes before engine execution.
    - Avoids live GPU via duck-typed fake engine.
    """
    out_dir = tmp_path / "Colored Manga"
    temp_dir = tmp_path / "temp_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("studio.batch_session.OUTPUT_BASE_DIR", out_dir)
    monkeypatch.setattr("api.studio_api.TEMP_INPUTS_DIR", temp_dir)
    # Batch-end history bookkeeping writes the repo-shared history JSON;
    # isolate it so concurrent suite runs cannot race the atomic replace.
    monkeypatch.setattr("studio.library_manager.HISTORY_FILE",
                        tmp_path / "history.json")

    page1_bytes = make_png(color=(10, 20, 30))
    page2_bytes = make_png(color=(40, 50, 60))
    out1_bytes = make_png(color=(100, 110, 120))
    out2_bytes = make_png(color=(200, 210, 220))

    engine_runs = []

    class FakeAutoRefEngine:
        def resolve(self, pipeline_id):
            pass

        def run(self, image_bytes, params, progress, refs=None):
            engine_runs.append({
                "image_bytes": image_bytes,
                "refs": refs,
                "params": params,
            })
            out = out1_bytes if len(engine_runs) == 1 else out2_bytes
            return {"draft": {"stages": []}, "artifacts": {"seed": 42}}, out

    class FakeComfyClient:
        def is_healthy(self):
            return True

        @property
        def server_address(self):
            return "127.0.0.1:8188"

    engine = FakeAutoRefEngine()
    studio_api = StudioApi(engine, FakeComfyClient())
    app = FastAPI()
    studio_api.register(app)

    client = TestClient(app)
    files = [
        ("files", ("01_first.png", io.BytesIO(page1_bytes), "image/png")),
        ("files", ("02_second.png", io.BytesIO(page2_bytes), "image/png")),
    ]
    data = {
        "prompt": "studio auto-chain test",
        "use_ref": "true",
        "auto_ref": "true",
        "steps": "2",
        "cfg": "1.0",
        "megapixels": "1.0",
        "pipeline": "legacy_v0",
        "use_folder_mode": "false",
        "watermark": "false",
    }

    events = []
    with client.stream("POST", "/api/generate", data=data, files=files) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line and line.startswith("data: "):
                payload = json.loads(line[len("data: "):])
                events.append(payload)

    # Must have completed generation with 2 engine runs
    assert len(engine_runs) == 2, f"Expected 2 engine runs, got {len(engine_runs)}"

    # Check Engine Run 1 (First page):
    # Consumed no reference art
    assert engine_runs[0]["refs"] is None

    # Final event carries both gallery items
    final_event = events[-1]
    gallery = final_event.get("gallery", [])
    assert len(gallery) == 2, f"Expected 2 gallery items, got {len(gallery)}"

    p1_item = gallery[0]
    p2_item = gallery[1]

    # Verify Page 1 payload
    assert p1_item["name"] == "01_first.png"
    assert p1_item["run"]["refs_sha256"] == []
    assert p1_item["reference_path"] == ""
    assert p1_item["reference_url"] == ""
    p1_saved_path = p1_item["full_path"]
    assert Path(p1_saved_path).exists()
    p1_saved_bytes = Path(p1_saved_path).read_bytes()
    expected_ref_sha = hashlib.sha256(p1_saved_bytes).hexdigest()

    # Check Engine Run 2 (Second page):
    # Exact consumed bytes passed to engine.run match page 1's saved output bytes
    assert engine_runs[1]["refs"] is not None
    assert len(engine_runs[1]["refs"]) == 1
    assert engine_runs[1]["refs"][0] == p1_saved_bytes

    # Verify Page 2 payload integrity:
    # 1. reference_path matches page 1's output path exactly
    assert p2_item["reference_path"] == p1_saved_path
    # 2. reference_url resolves to the encoded media route
    assert p2_item["reference_url"] == f"/api/media?path={urllib.parse.quote(p1_saved_path)}"
    # 3. run snapshot refs_sha256 contains the exact sha256 hash of page 1's bytes before execution
    assert p2_item["run"]["refs_sha256"] == [expected_ref_sha]
    assert p2_item["run"]["submitted"]["ref_path"] == p1_saved_path
    assert p2_item["run"]["submitted"]["auto_ref"] is True
    assert p2_item["run"]["submitted"]["use_ref"] is True


# --- v2 threading: admission-time rejection + snapshot surfacing ------------


class SilentEngine:
    """Duck-typed engine: resolve accepts anything; run must never fire on
    a rejected request."""

    def __init__(self):
        self.run_calls = 0

    def resolve(self, pipeline_id):
        pass

    def run(self, image_bytes, params, progress, refs=None):
        self.run_calls += 1
        return {}, b""


class _FakeComfy:
    def is_healthy(self):
        return True

    @property
    def server_address(self):
        return "127.0.0.1:8188"


def _studio_client(monkeypatch, tmp_path, engine):
    out_dir = tmp_path / "Colored Manga"
    temp_dir = tmp_path / "temp_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("studio.batch_session.OUTPUT_BASE_DIR", out_dir)
    monkeypatch.setattr("api.studio_api.TEMP_INPUTS_DIR", temp_dir)
    # Same isolation as the auto-ref test: keep history bookkeeping off the
    # repo-shared JSON.
    monkeypatch.setattr("studio.library_manager.HISTORY_FILE",
                        tmp_path / "history.json")
    studio_api = StudioApi(engine, _FakeComfy())
    app = FastAPI()
    studio_api.register(app)
    return TestClient(app), temp_dir


def test_preflight_v2_incomplete_spec_hits_gate_and_no_defaults_errors():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="pipeline_v2", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral")
    joined = "; ".join(errors)
    assert "ships no defaults" in joined
    assert "unavailable" in joined        # gate closed until baselines


def test_preflight_v2_fields_on_legacy_pipeline_rejected_not_ignored():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="legacy_v0", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral", evaluations="2")
    assert any("require pipeline 'pipeline_v2'" in e for e in errors)


def test_preflight_v2_valid_spec_leaves_only_the_gate_error():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="pipeline_v2", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral", draft_refine=True,
                              evaluations="2",
                              strength="native_grid:8", draft_chroma="0.8")
    assert errors == ["pipeline 'pipeline_v2' unavailable: implemented in this "
                      "build; experimental — availability gated on baseline "
                      "approval (no unmeasured defaults)"]


def test_preflight_rejects_malformed_v2_numbers():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="pipeline_v2", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral", evaluations="abc",
                              strength="native", draft_chroma="later")
    joined = "; ".join(errors)
    assert "evaluations must be a number" in joined
    assert "draft_chroma must be a number" in joined


def test_batch_process_rejects_gated_v2_before_any_page(tmp_path):
    page = tmp_path / "corrupt.png"
    page.write_bytes(b"this is not a png")
    eng = FakeDispatcher(fail=False)
    events = list(batch_process(
        eng, list_of_images=[type("F", (), {"name": str(page)})()],
        ref_image_input=None, prompt_text="colour", use_ref=False,
        folder_name_input="s", steps=2, auto_ref_switch=False,
        pipeline="pipeline_v2", evaluations="2", strength="native",
        draft_chroma="0.8"))
    assert len(events) == 1 and eng.run_calls == 0
    assert "Rechazo previo" in events[0][1] and "unavailable" in events[0][1]


def test_generate_endpoint_400_on_gated_v2_before_stream_or_upload(tmp_path, monkeypatch):
    engine = SilentEngine()
    client, temp_dir = _studio_client(monkeypatch, tmp_path, engine)
    files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    data = {"pipeline": "pipeline_v2", "evaluations": "2",
            "strength": "native_grid:8", "draft_chroma": "0.8",
            "use_folder_mode": "false", "watermark": "false"}
    resp = client.post("/api/generate", data=data, files=files)
    assert resp.status_code == 400
    assert "unavailable" in resp.json()["error"]
    assert engine.run_calls == 0
    assert not any(temp_dir.iterdir())   # rejected before any upload persisted


def test_generate_endpoint_400_on_v2_fields_without_v2_pipeline(tmp_path, monkeypatch):
    engine = SilentEngine()
    client, _temp = _studio_client(monkeypatch, tmp_path, engine)
    files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    data = {"pipeline": "legacy_v0", "evaluations": "2", "strength": "native",
            "draft_chroma": "0.8", "use_folder_mode": "false", "watermark": "false"}
    resp = client.post("/api/generate", data=data, files=files)
    assert resp.status_code == 400
    assert "require pipeline 'pipeline_v2'" in resp.json()["error"]
    assert engine.run_calls == 0


def test_sse_snapshot_surfaces_v2_sampling_block_and_seed_zero(tmp_path, monkeypatch):
    """When a run's meta carries the recomputed sampling block, the immutable
    snapshot surfaces it as run.sampling — the same path the v2 engine uses
    once the gate lifts. seed 0 is a valid seed, never read as absent."""
    out1 = make_png(color=(100, 110, 120))

    class SamplingEngine(SilentEngine):
        def run(self, image_bytes, params, progress, refs=None):
            self.run_calls += 1
            return {"sampling": {"taxonomy": "native", "evaluations": 2,
                                 "start_sigma": 1.0, "draft_weight": 0.0},
                    "seed": 0, "draft": {"stages": []}}, out1

    engine = SamplingEngine()
    client, _temp = _studio_client(monkeypatch, tmp_path, engine)
    files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    data = {"pipeline": "legacy_v0", "seed": "0", "use_folder_mode": "false",
            "watermark": "false"}
    events = []
    with client.stream("POST", "/api/generate", data=data, files=files) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line and line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    gallery = events[-1]["gallery"]
    assert len(gallery) == 1
    run = gallery[0]["run"]
    assert run["sampling"]["evaluations"] == 2
    assert run["sampling"]["draft_weight"] == 0.0
    assert run["seed"] == 0
    assert run["submitted"]["seed"] == 0
    # the unset v2 fields ride along as explicit nulls (truth-at-send)
    assert run["submitted"]["evaluations"] is None
    assert engine.run_calls == 1


def test_preflight_restoration_variant_happy_v1_is_clean_and_normalizes():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="pipeline_v1", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral",
                              restoration_variant="Filter_Native")
    assert errors == []


def test_preflight_restoration_variant_unknown_rejected_with_known_list():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="pipeline_v1", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral", restoration_variant="nope")
    assert any("unknown restoration variant 'nope'" in e and "known:" in e
               for e in errors)


def test_preflight_restoration_variant_on_legacy_v0_rejected_not_ignored():
    eng = FakeDispatcher(fail=False)
    errors = studio_preflight(eng, pipeline="legacy_v0", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None,
                              encoder_name=None, draft_source="mcv2enh",
                              draft_style="neutral", restoration_variant="shipped")
    assert any("restoration_variant requires pipeline 'pipeline_v1'" in e
               for e in errors)


def test_generate_endpoint_400_on_v2_plain_pass(tmp_path, monkeypatch):
    engine = SilentEngine()
    client, _temp = _studio_client(monkeypatch, tmp_path, engine)
    files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    data = {"pipeline": "pipeline_v2", "evaluations": "2", "strength": "native",
            "draft_chroma": "0.8", "draft_refine": "false",
            "use_folder_mode": "false", "watermark": "false"}
    resp = client.post("/api/generate", data=data, files=files)
    assert resp.status_code == 400
    assert "draft-refine" in resp.json()["error"]
    assert engine.run_calls == 0


def test_generate_endpoint_400_on_v2_template_drift_not_500(tmp_path, monkeypatch):
    """F7 at the HTTP surface: capability drift yields the bounded 400
    rejection — never an uncaught RuntimeError / 500."""
    def drifted():
        raise RuntimeError("refine template: SplitSigmas moved")

    monkeypatch.setattr("engines.flux2_klein.sampling_capabilities", drifted)
    engine = SilentEngine()
    client, _temp = _studio_client(monkeypatch, tmp_path, engine)
    files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    data = {"pipeline": "pipeline_v2", "evaluations": "2", "strength": "native",
            "draft_chroma": "0.8", "draft_refine": "true",
            "use_folder_mode": "false", "watermark": "false"}
    resp = client.post("/api/generate", data=data, files=files)
    assert resp.status_code == 400
    assert "capability check failed" in resp.json()["error"]
    assert "SplitSigmas" in resp.json()["error"]
    assert engine.run_calls == 0


def test_generate_endpoint_400_on_restoration_variant_outside_v1(tmp_path, monkeypatch):
    engine = SilentEngine()
    client, _temp = _studio_client(monkeypatch, tmp_path, engine)
    files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    data = {"pipeline": "legacy_v0", "restoration_variant": "shipped",
            "use_folder_mode": "false", "watermark": "false"}
    resp = client.post("/api/generate", data=data, files=files)
    assert resp.status_code == 400
    assert "restoration_variant requires pipeline 'pipeline_v1'" in resp.json()["error"]
    assert engine.run_calls == 0


def test_sse_v1_run_threads_restoration_variant_and_echoes_submitted(tmp_path, monkeypatch):
    out1 = make_png(color=(60, 70, 80))

    class EchoEngine(SilentEngine):
        def run(self, image_bytes, params, progress, refs=None):
            self.run_calls += 1
            assert params.restoration_variant == "flux_l"   # normalized form
            return {"seed": 1}, out1

    engine = EchoEngine()
    client, _temp = _studio_client(monkeypatch, tmp_path, engine)
    files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    data = {"pipeline": "pipeline_v1", "restoration_variant": "Flux_L",
            "use_folder_mode": "false", "watermark": "false"}
    events = []
    with client.stream("POST", "/api/generate", data=data, files=files) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line and line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    run = events[-1]["gallery"][0]["run"]
    assert run["submitted"]["restoration_variant"] == "flux_l"
    assert run["submitted"]["pipeline"] == "pipeline_v1"
    assert engine.run_calls == 1
