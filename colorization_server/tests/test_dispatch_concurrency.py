"""Concurrency + failure semantics of the dispatch seam and capture.

Deterministic proofs for the reviewer findings:
- dispatch serialization is ENFORCED via the registry exec lock, not assumed;
- per-run capture state cannot bleed across truly concurrent runs;
- failed runs retain no capture state (no cross-run contamination after an
  exception);
- panel pinned seeds repeat (observed legacy semantics — documented, not a
  derived-seed policy);
- input_page is captured verbatim; seed range, effective config completeness
  and the capture opt-out behave as contracted.
"""
import threading
import time
from types import SimpleNamespace

import pytest

from conftest import make_png

from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, parse_flux2_params
from engines.registry import EngineRegistry
from pipeline.artifacts import STAGE_FLUX_RAW, STAGE_INPUT_PAGE
from pipeline.dispatch import PipelineDispatcher

PAGE = make_png(color=(255, 255, 255))
OUT_A = make_png(color=(10, 20, 30))
OUT_B = make_png(color=(200, 40, 20))


def noop(*_a, **_k):
    pass


def draft_provider(png):
    def provider(image_bytes, progress, params, palette):
        return png, {"stages": []}
    return provider


class TaggedComfy:
    """Fake ComfyUI whose fetch returns a per-instance output; the barrier
    forces both concurrent runs to be inside generation at once."""

    server_address = "fake:8188"

    def __init__(self, out, barrier=None):
        self.out = out
        self.barrier = barrier
        self.reached_fetch = threading.Event()

    def is_healthy(self, timeout=5.0):
        return True

    def upload_bytes(self, data, name_hint="input.png"):
        return "in.png"

    def queue_prompt(self, workflow):
        return "pid"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        return {"filename": "out.png"}

    def fetch_image(self, img):
        self.reached_fetch.set()
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        return self.out

    def free_memory(self):
        pass


def test_serialization_is_enforced_not_assumed():
    """The legacy_v0 runner is wired through registry.run_serialized: two
    concurrent dispatches must never overlap, measurably."""
    registry = EngineRegistry({"stub": {"run": lambda *a, **k: ({}, b""),
                                        "rebuild": lambda d: None,
                                        "resident": lambda: False,
                                        "estimate_mb": lambda: 0}})
    state = {"active": 0, "max_active": 0}

    def runner(image_bytes, params, progress, refs=None):
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(0.05)  # invite overlap; the lock must prevent it
        state["active"] -= 1
        return {}, b""

    dispatcher = PipelineDispatcher()
    dispatcher.register(
        "legacy_v0",
        lambda img, p, prog, refs=None: registry.run_serialized(runner, img, p, prog, refs=refs))
    params = SimpleNamespace(pipeline="legacy_v0")
    threads = [threading.Thread(target=lambda: dispatcher.run(b"x", params, noop))
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert state["max_active"] == 1  # overlap attempted (4x0.05s runners), lock held


def test_concurrent_runs_cannot_clobber_captures(tmp_path):
    """The reviewer's critical finding, proven fixed: two runs genuinely
    overlap inside _generate; each manifest carries ONLY its own raw bytes.
    (Per-call sink: the design has no instance-level capture state, so
    concurrency cannot cross wires.)"""
    barrier = threading.Barrier(2)
    comfy_a = TaggedComfy(OUT_A, barrier)
    comfy_b = TaggedComfy(OUT_B, barrier)
    results = {}

    def run(tag, comfy):
        local = Flux2KleinEngine(comfy, artifacts_runs_dir=tmp_path)
        meta, _ = local.run(PAGE, Flux2KleinParams(), noop)
        results[tag] = meta["artifacts"]

    t1 = threading.Thread(target=lambda: run("a", comfy_a))
    t2 = threading.Thread(target=lambda: run("b", comfy_b))
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert comfy_a.reached_fetch.is_set() and comfy_b.reached_fetch.is_set()  # overlap proven
    raw_a = [e for e in results["a"]["captured"] if e["stage"] == STAGE_FLUX_RAW][0]
    raw_b = [e for e in results["b"]["captured"] if e["stage"] == STAGE_FLUX_RAW][0]
    assert (tmp_path / raw_a["url"].rsplit("/", 1)[-1]).read_bytes() == OUT_A
    assert (tmp_path / raw_b["url"].rsplit("/", 1)[-1]).read_bytes() == OUT_B


def test_failed_run_retains_no_capture_state(tmp_path):
    class UnreachableComfy(TaggedComfy):
        def is_healthy(self, timeout=5.0):
            return False

    eng = Flux2KleinEngine(UnreachableComfy(OUT_A), artifacts_runs_dir=tmp_path)
    with pytest.raises(RuntimeError, match="not reachable"):
        eng.run(PAGE, Flux2KleinParams(), noop)
    # no retained per-run state: a later direct generation cannot leak into a
    # stale sink, and the engine exposes no capture attribute at all
    assert not hasattr(eng, "_capture")
    comfy = TaggedComfy(OUT_A)
    eng._comfy = comfy
    meta, _ = eng.run(PAGE, Flux2KleinParams(), noop)
    stages = [e["stage"] for e in meta["artifacts"]["captured"]]
    assert stages == [STAGE_INPUT_PAGE, STAGE_FLUX_RAW]  # only this run's facts


def test_input_page_captured_verbatim(tmp_path):
    eng = Flux2KleinEngine(TaggedComfy(OUT_A), artifacts_runs_dir=tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(), noop)
    entry = [e for e in meta["artifacts"]["captured"] if e["stage"] == STAGE_INPUT_PAGE][0]
    assert (tmp_path / entry["url"].rsplit("/", 1)[-1]).read_bytes() == PAGE


def test_panel_pinned_seed_repeats_observed_legacy_semantics(tmp_path):
    """Same pinned seed for every panel: documented observed behavior — no
    derived-seed policy is promised or implemented."""
    eng = Flux2KleinEngine(TaggedComfy(OUT_A), artifacts_runs_dir=tmp_path)
    # stacked horizontal strips: far enough apart that merge rules keep both
    eng._panel_detector = lambda _img: {"panels": [
        {"x": 0, "y": 0, "width": 64, "height": 16},
        {"x": 0, "y": 32, "width": 64, "height": 16}]}
    meta, _ = eng.run(PAGE, Flux2KleinParams(panel_mode=True, seed=7), noop)
    assert meta["artifacts"]["panel_seeds"] == {"1": 7, "2": 7}


def test_seed_range_pinned_to_shipped_random_space():
    _, errors = parse_flux2_params({"f2_seed": "10" + "0" * 15})  # > 10^14
    assert any("seed" in e for e in errors)
    _, errors = parse_flux2_params({"f2_seed": "-1"})
    assert errors
    p, errors = parse_flux2_params({"f2_seed": "10" + "0" * 13})  # == 10^14, valid
    assert p.seed == 10 ** 14 and errors == []


def test_effective_configuration_is_complete(tmp_path):
    """meta.effective mirrors the full post-clamp param set, not a subset."""
    eng = Flux2KleinEngine(TaggedComfy(OUT_A), artifacts_runs_dir=tmp_path)
    eng._draft_providers = {"mcv2enh": draft_provider(OUT_A)}
    eng._panel_detector = lambda _img: {"panels": [  # stacked strips: no merge
        {"x": 0, "y": 0, "width": 64, "height": 16},
        {"x": 0, "y": 32, "width": 64, "height": 16}]}
    meta, _ = eng.run(PAGE, Flux2KleinParams(draft_refine=True, panel_mode=True,
                                             seed=3), noop)
    effective = meta["effective"]
    for key in ("engine", "encoder", "prompt", "steps", "megapixels", "cfg",
                "chapter_id", "chain_reset", "panel_mode", "panel_upscale",
                "draft_refine", "draft_source", "draft_style", "kv_cache",
                "seed", "capture_raw", "pipeline"):
        assert key in effective
    assert effective["seed"] == 3  # the pinned seed, as actually used
    assert len(meta["workflow_sha256s"]) == 2  # one fingerprint per panel generation


def test_capture_opt_out_reachable_and_honest(tmp_path):
    eng = Flux2KleinEngine(TaggedComfy(OUT_A), artifacts_runs_dir=tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(capture_raw=False), noop)
    assert "artifacts" not in meta  # opt-out stays fully off, nothing fabricated
    assert list(tmp_path.iterdir()) == []  # opt-out writes zero raw files
    assert not hasattr(eng, "_capture")  # and leaves no shared capture state
