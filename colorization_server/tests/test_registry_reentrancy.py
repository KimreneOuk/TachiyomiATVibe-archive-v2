"""Registry reentrancy + busy/idle cleanup through the dispatch seam.

Condition from review: JobStore already wraps every queued job in
registry.run_serialized (api/jobs.py) and sets/clears the busy flag around
it. The dispatcher's legacy_v0 runner wraps engine.run in
registry.run_serialized AGAIN. That nested acquisition is safe only because
EngineRegistry uses threading.RLock — reentrant within a thread, exclusive
across threads. These tests prove both properties at full integration level
(real JobStore, real registry, dispatcher wired exactly as run.py does),
plus busy-flag cleanup after success AND failure.
"""
import threading
import time

import pytest

from conftest import make_png

from api.jobs import JobStore
from engines.mock import MockParams
from engines.registry import EngineRegistry
from pipeline.artifacts import PIPELINE_LEGACY_V0
from pipeline.dispatch import PipelineDispatcher

PAGE = make_png(color=(255, 255, 255))
OUT = make_png(color=(30, 60, 90))


def noop(*_a, **_k):
    pass


def wired_store(tmp_path, run_fn):
    """Registry + JobStore wired exactly as run.py post-patch: the engines
    dict exposes dispatcher.run; the dispatcher's legacy_v0 runner
    re-enters registry.run_serialized around the raw engine run."""
    dispatcher = PipelineDispatcher()
    registry = EngineRegistry({"stub": {"run": dispatcher.run,
                                        "rebuild": lambda d: MockParams(**d),
                                        "resident": lambda: False,
                                        "estimate_mb": lambda: 0}})
    dispatcher.register(
        PIPELINE_LEGACY_V0,
        lambda img, p, prog, refs=None: registry.run_serialized(
            run_fn, img, p, prog, refs=refs))
    return JobStore(runs_dir=tmp_path, registry=registry), registry, dispatcher


def wait_for(store, job_id, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = store.job(job_id) or {}
        if rec.get("status") in ("done", "error", "cancelled"):
            return rec
        time.sleep(0.02)
    raise AssertionError(f"job never finished: {store.job(job_id)}")


def test_nested_serialization_is_reentrant_not_deadlocked(tmp_path):
    """JobStore worker (inside run_serialized) -> dispatcher.run ->
    run_serialized(engine.run): same-thread re-entry must complete. With a
    plain Lock this deadlocks; the RLock makes it correct."""
    def run_fn(image_bytes, params, progress, refs=None):
        return {"engine": "stub"}, OUT

    store, registry, _ = wired_store(tmp_path, run_fn)
    job_id = store.submit("stub", PAGE, MockParams(pipeline="legacy_v0"),
                          {"model": "stub", "pipeline": "legacy_v0"})
    rec = wait_for(store, job_id)
    assert rec["status"] == "done"
    assert rec["result"]["engine"] == "stub"
    assert registry.busy is False  # busy/idle cleanup after success


def test_failed_job_releases_lock_and_busy_flag(tmp_path):
    """A run that raises inside the nested lock must not wedge the registry:
    busy flag reset (jobs.py finally), lock released, next job proceeds."""
    state = {"calls": 0}

    def flaky(image_bytes, params, progress, refs=None):
        state["calls"] += 1
        if state["calls"] == 1:
            raise RuntimeError("boom mid-run")
        return {"engine": "stub"}, OUT

    store, registry, _ = wired_store(tmp_path, flaky)
    bad = store.submit("stub", PAGE, MockParams(pipeline="legacy_v0"),
                       {"model": "stub", "pipeline": "legacy_v0"})
    rec = wait_for(store, bad)
    assert rec["status"] == "error" and "boom mid-run" in rec["error"]
    assert registry.busy is False  # cleanup ran despite the exception

    good = store.submit("stub", PAGE, MockParams(pipeline="legacy_v0"),
                        {"model": "stub", "pipeline": "legacy_v0", "attempt": 2})
    rec = wait_for(store, good)
    assert rec["status"] == "done"  # lock was released by the failed run
    assert rec["id"] != bad  # distinct job: the retry was really re-executed
    assert state["calls"] == 2


def test_cross_thread_dispatches_remain_exclusive(tmp_path):
    """RLock is reentrant per-thread only: a studio-style direct dispatch on
    another thread must still serialize behind the JobStore worker's run
    (max_active == 1 at all times)."""
    gate = threading.Event()
    state = {"active": 0, "max_active": 0}

    def run_fn(image_bytes, params, progress, refs=None):
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        gate.wait(timeout=5)
        state["active"] -= 1
        return {"engine": "stub"}, OUT

    store, registry, dispatcher = wired_store(tmp_path, run_fn)
    job_id = store.submit("stub", PAGE, MockParams(pipeline="legacy_v0"),
                          {"model": "stub", "pipeline": "legacy_v0"})
    deadline = time.time() + 5
    while time.time() < deadline and state["active"] == 0:
        time.sleep(0.01)
    assert state["active"] == 1  # JobStore worker inside the gated run

    done = {}

    def studio_style_direct():
        # mirrors studio/batch_session.py's direct engine.run call shape,
        # now routed through the dispatcher (which takes the exec lock)
        meta, _ = dispatcher.run(PAGE, MockParams(pipeline="legacy_v0"), noop)
        done["meta"] = meta

    t = threading.Thread(target=studio_style_direct, name="studio-direct")
    t.start()
    time.sleep(0.2)
    assert state["active"] == 1 and "meta" not in done  # blocked by the lock
    gate.set()
    t.join(timeout=10)
    rec = wait_for(store, job_id)
    assert rec["status"] == "done"
    assert state["max_active"] == 1  # the two never overlapped


def test_unload_refused_while_busy_allowed_when_idle():
    """Busy/idle cleanup contract: unload is refused while jobs run and
    permitted once the registry reports idle."""
    registry = EngineRegistry({"stub": {"run": lambda *a, **k: ({}, b""),
                                        "rebuild": lambda d: MockParams(**d),
                                        "resident": lambda: False,
                                        "estimate_mb": lambda: 0,
                                        "unload": lambda: None}})
    registry.set_busy(True)
    with pytest.raises(RuntimeError, match="unload refused"):
        registry.unload_engine("stub")
    registry.set_busy(False)
    assert registry.unload_engine("stub") == {"unloaded": "stub"}
