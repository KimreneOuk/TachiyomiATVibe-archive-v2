"""Seed telemetry is capture-independent and zero-safe (re-review fix).

Coordinator requirements:
- the ACTUAL generated seed(s) are recorded independently of the optional
  artifact capture — random draws included (they only exist after the
  workflow is built), not just pinned inputs;
- seed=0 is a valid pinned seed and must survive every hop: engine meta,
  manifest, snapshot finalize, phone status run block;
- panel seeds stay accurate per panel, capture on and off;
- failed runs fabricate nothing: no seed reaches their snapshots.

Sandbox contract note: RunArtifacts.record_seed and the manifest's
seed/panel_seeds fields stay EXACTLY as-is (sandbox/capture.py reads them);
this pass adds capture-independent meta recording alongside.
"""
import json
import time

import pytest

from conftest import make_png

from api.jobs import JobStore
from engines.mock import MockParams
from engines.registry import EngineRegistry
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams
from pipeline.artifacts import PIPELINE_LEGACY_V0
from pipeline.dispatch import PipelineDispatcher
from pipeline.run_snapshot import finalize_snapshot, make_snapshot

PAGE = make_png(color=(255, 255, 255), size=(64, 64))
OUT_PNG = make_png(color=(90, 200, 120))

STRIP_PANELS = {"panels": [{"x": 0, "y": 0, "width": 64, "height": 16},
                           {"x": 0, "y": 32, "width": 64, "height": 16}]}


class RecordingComfy:
    """Fake ComfyUI that keeps the queued workflows (to read the ACTUAL
    noise seed) and can be told to fail mid-run."""

    server_address = "fake:8188"

    def __init__(self, fail_at_output=False):
        self.workflows = []
        self._n = 0
        self.fail_at_output = fail_at_output

    def is_healthy(self, timeout=5.0):
        return True

    def upload_bytes(self, data, name_hint="input.png"):
        self._n += 1
        return f"in_{self._n}.png"

    def queue_prompt(self, workflow):
        self.workflows.append(json.loads(json.dumps(workflow)))
        return "pid"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        if self.fail_at_output:
            raise RuntimeError("comfy exploded mid-sampling")
        return {"filename": "out.png", "type": "output"}

    def fetch_image(self, img):
        return OUT_PNG

    def free_memory(self):
        pass


def noise_seed(workflow):
    return next(n["inputs"]["noise_seed"] for n in workflow.values()
                if n.get("class_type") == "RandomNoise")


def noop(*_a, **_k):
    pass


def wait_terminal(store, job_id, status, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = store.job(job_id) or {}
        if rec.get("status") == status:
            return rec
        time.sleep(0.02)
    raise AssertionError(f"job never reached {status}: {store.job(job_id)}")


def test_pinned_seed_recorded_with_capture_off(tmp_path):
    comfy = RecordingComfy()
    eng = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(seed=123, capture_raw=False), noop)
    assert meta["seed"] == 123                       # meta truth, capture off
    assert noise_seed(comfy.workflows[-1]) == 123    # matches the actual workflow
    assert "artifacts" not in meta                   # capture truly off
    assert list(tmp_path.iterdir()) == []            # and nothing written


def test_random_seed_recorded_with_capture_off(tmp_path):
    """A random draw exists only inside _queue_prompt; it must still reach
    meta verbatim — the whole point of capture-independent telemetry."""
    comfy = RecordingComfy()
    eng = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(capture_raw=False), noop)
    actual = noise_seed(comfy.workflows[-1])
    assert 1 <= actual <= 10 ** 14
    assert meta["seed"] == actual                    # the drawn seed, not a claim


def test_seed_zero_is_valid_and_survives_every_hop(tmp_path):
    comfy = RecordingComfy()
    eng = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(seed=0), noop)
    assert meta["seed"] == 0                          # engine meta: zero kept
    assert meta["artifacts"]["seed"] == 0             # manifest: zero kept
    snap = make_snapshot(run_id="j", pipeline=PIPELINE_LEGACY_V0,
                         submitted={"seed": 0}, image_bytes=PAGE, ref_bytes=None)
    out = finalize_snapshot(snap, meta=meta, terminal_status="done")
    assert out["seed"] == 0                           # snapshot: zero kept
    assert out["effective"]["seed"] == 0              # effective config: zero kept


def test_panel_seeds_accurate_and_capture_independent(tmp_path):
    for capture in (True, False):
        comfy = RecordingComfy()
        eng = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
        eng._panel_detector = lambda _img: STRIP_PANELS
        meta, _ = eng.run(PAGE, Flux2KleinParams(panel_mode=True, seed=7,
                                                 capture_raw=capture), noop)
        assert meta["panel_seeds"] == {"1": 7, "2": 7}      # meta, both modes
        assert [noise_seed(wf) for wf in comfy.workflows] == [7, 7]
        if capture:
            assert meta["artifacts"]["panel_seeds"] == {"1": 7, "2": 7}
        else:
            assert "artifacts" not in meta


def test_random_panel_seeds_recorded_individually(tmp_path):
    comfy = RecordingComfy()
    eng = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
    eng._panel_detector = lambda _img: STRIP_PANELS
    meta, _ = eng.run(PAGE, Flux2KleinParams(panel_mode=True, capture_raw=False), noop)
    drawn = [noise_seed(wf) for wf in comfy.workflows]
    assert meta["panel_seeds"] == {"1": drawn[0], "2": drawn[1]}  # actual draws
    assert "seed" not in meta  # panel mode has no single full-page seed


def test_panel_fallback_reports_full_pass_seed(tmp_path):
    comfy = RecordingComfy()
    eng = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
    eng._panel_detector = lambda _img: {"panels": []}   # nothing detected
    meta, _ = eng.run(PAGE, Flux2KleinParams(panel_mode=True, seed=5,
                                             capture_raw=False), noop)
    assert meta["panel_fallback"] is True
    assert meta["seed"] == 5                  # one full-pass generation
    assert "panel_seeds" not in meta          # none fabricated


def test_zero_panel_seeds_survive_snapshot():
    snap = make_snapshot(run_id="j", pipeline=PIPELINE_LEGACY_V0,
                         submitted={}, image_bytes=b"p", ref_bytes=None)
    meta = {"panel_seeds": {"1": 0, "2": 7}}
    out = finalize_snapshot(snap, meta=meta, terminal_status="done")
    assert out["panel_seeds"] == {"1": 0, "2": 7}   # zeros are facts, not absence


def test_snapshot_seed_falls_back_to_manifest_for_older_meta():
    snap = make_snapshot(run_id="j", pipeline=PIPELINE_LEGACY_V0,
                         submitted={}, image_bytes=b"p", ref_bytes=None)
    out = finalize_snapshot(snap, meta={"artifacts": {"seed": 42}}, terminal_status="done")
    assert out["seed"] == 42
    out = finalize_snapshot(snap, meta={}, terminal_status="done")
    assert "seed" not in out and "panel_seeds" not in out  # unknown stays absent


def test_failed_run_snapshot_carries_no_seed(tmp_path):
    """A run that dies mid-sampling never returns meta — its snapshot must
    not grow a seed it never reported (fabrication guard)."""
    def boom(*_a, **_k):
        raise RuntimeError("boom")

    dispatcher = PipelineDispatcher()
    registry = EngineRegistry({"stub": {"run": dispatcher.run,
                                        "rebuild": lambda d: MockParams(**d),
                                        "resident": lambda: False,
                                        "estimate_mb": lambda: 0}})
    dispatcher.register(
        PIPELINE_LEGACY_V0,
        lambda img, p, prog, refs=None: registry.run_serialized(
            boom, img, p, prog, refs=refs))
    store = JobStore(runs_dir=tmp_path, registry=registry)
    job_id = store.submit("stub", PAGE, MockParams(pipeline=PIPELINE_LEGACY_V0),
                          {"model": "stub", "pipeline": PIPELINE_LEGACY_V0})
    rec = wait_terminal(store, job_id, "error")
    snap = rec["snapshot"]
    assert snap["terminal_status"] == "error"
    assert "seed" not in snap and "panel_seeds" not in snap
    assert snap["fingerprints"].keys() == {"submitted_config"}


def test_jobstore_zero_seed_flows_to_snapshot(tmp_path):
    """Full-chain zero check: engine meta seed=0 -> JobStore finalize ->
    snapshot seed=0 (what the phone run block then serves verbatim)."""
    def zero_seed_run(*_a, **_k):
        return {"seed": 0, "effective": {"seed": 0}}, OUT_PNG

    dispatcher = PipelineDispatcher()
    registry = EngineRegistry({"stub": {"run": dispatcher.run,
                                        "rebuild": lambda d: MockParams(**d),
                                        "resident": lambda: False,
                                        "estimate_mb": lambda: 0}})
    dispatcher.register(
        PIPELINE_LEGACY_V0,
        lambda img, p, prog, refs=None: registry.run_serialized(
            zero_seed_run, img, p, prog, refs=refs))
    store = JobStore(runs_dir=tmp_path, registry=registry)
    job_id = store.submit("stub", PAGE, MockParams(pipeline=PIPELINE_LEGACY_V0),
                          {"model": "stub", "pipeline": PIPELINE_LEGACY_V0})
    rec = wait_terminal(store, job_id, "done")
    snap = rec["snapshot"]
    assert snap["seed"] == 0 and snap["effective"]["seed"] == 0


def test_phone_run_block_serves_seed_zero(tmp_path):
    """The additive phone status run block is key-presence filtered, so a
    valid zero passes while a missing seed stays absent."""
    snap = finalize_snapshot(make_snapshot(run_id="j", pipeline=PIPELINE_LEGACY_V0,
                                           submitted={}, image_bytes=b"p", ref_bytes=None),
                             meta={"seed": 0}, terminal_status="done")
    keys = ("id", "pipeline", "seed", "panel_seeds", "wall_secs",
            "terminal_status", "error")
    run_block = {k: snap[k] for k in keys if k in snap}
    assert run_block["seed"] == 0
    absent = finalize_snapshot(make_snapshot(run_id="k", pipeline=PIPELINE_LEGACY_V0,
                                             submitted={}, image_bytes=b"p", ref_bytes=None),
                               terminal_status="error", error="boom")
    run_block = {k: absent[k] for k in keys if k in absent}
    assert "seed" not in run_block


def test_capture_on_still_records_identical_seeds(tmp_path):
    """Capture on: meta and manifest agree, and both match the workflow —
    one generation, one seed, three honest mirrors of it."""
    comfy = RecordingComfy()
    eng = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(seed=9), noop)
    actual = noise_seed(comfy.workflows[-1])
    assert actual == 9
    assert meta["seed"] == 9 == meta["artifacts"]["seed"]
