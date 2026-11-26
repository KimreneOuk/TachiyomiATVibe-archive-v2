"""Studio single-flight guard tests: one active batch, per-run cancel, honest busy.

Server-side contract for queue resume after an unconfirmed stop:
- /api/generate rejects a second batch with 409 BEFORE uploads persist;
- /api/status carries studio_busy, set at admission and cleared when the
  run's generator finishes or its client disconnects;
- /api/cancel targets the active run only and says so when none is running.
"""
import io
import json
import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient

from conftest import make_png

from api.studio_api import StudioApi
from studio import batch_session
from studio.batch_session import (
    admit_studio_run,
    batch_process,
    release_studio_run,
    request_cancel,
    studio_busy,
)


class FakeEngine:
    def __init__(self, outputs=1, hold=None):
        self.run_calls = 0
        self._outputs = outputs
        self._hold = hold

    def resolve(self, pipeline_id):
        pass

    def run(self, image_bytes, params, progress, refs=None):
        self.run_calls += 1
        if self._hold is not None:
            self._hold.wait(timeout=5)
        if self.run_calls > self._outputs:
            raise AssertionError("engine ran more often than the batch size")
        return {"draft": {"stages": []}, "artifacts": {"seed": 42}}, make_png()


def _batch(engine, tmp_path):
    page = tmp_path / "p.png"
    page.write_bytes(make_png())
    return batch_process(
        engine, list_of_images=[type("F", (), {"name": str(page)})()],
        ref_image_input=None, prompt_text="colour", use_ref=False,
        folder_name_input="s", steps=2, auto_ref_switch=False,
        pipeline="legacy_v0")


def test_admit_release_and_busy_lifecycle():
    assert studio_busy() is False
    event = admit_studio_run()
    assert event is not None and studio_busy() is True
    assert admit_studio_run() is None          # single-flight: no second run
    release_studio_run(threading.Event())      # foreign event must not clear the slot
    assert studio_busy() is True
    release_studio_run(event)
    assert studio_busy() is False
    event2 = admit_studio_run()
    assert event2 is not None                  # runnable again after release
    release_studio_run(event2)
    assert studio_busy() is False


def test_request_cancel_targets_active_run_only():
    assert "No hay generación activa" in request_cancel()
    event = admit_studio_run()
    assert not event.is_set()
    assert "Cancelando" in request_cancel()
    assert event.is_set()
    release_studio_run(event)
    assert "No hay generación activa" in request_cancel()


def test_batch_process_rejects_a_second_batch_while_one_is_active(tmp_path):
    engine = FakeEngine()
    gen1 = _batch(engine, tmp_path)
    first = next(gen1)                          # admitted, "Procesando" event
    assert studio_busy() is True
    events2 = list(_batch(engine, tmp_path))    # second batch: rejected, one event
    assert len(events2) == 1
    gallery, msg, last_saved, stats = events2[0]
    assert "Ya hay una generación en curso" in msg
    assert gallery == [] and stats.get("stage") == "Error"
    list(gen1)                                  # finish run 1: release in finally
    assert studio_busy() is False
    assert engine.run_calls == 1
    # The released guard admits again and the run completes normally
    events3 = list(_batch(engine, tmp_path))
    assert "COMPLETADO" in events3[-1][1] or "Guardado" in events3[-2][1]
    assert studio_busy() is False


def test_batch_process_release_happens_on_generator_close(tmp_path):
    engine = FakeEngine(outputs=1, hold=threading.Event())
    gen = _batch(engine, tmp_path)
    next(gen)
    assert studio_busy() is True
    gen.close()                                 # client-disconnect equivalent
    assert studio_busy() is False


def test_cancel_mid_batch_yields_cancelled_and_releases(tmp_path):
    engine = FakeEngine()
    gen = _batch(engine, tmp_path)
    next(gen)
    assert "Cancelando" in request_cancel()
    events = list(gen)
    assert any("CANCELADO" in e[1] for e in events)
    assert studio_busy() is False
    assert "No hay generación activa" in request_cancel()


class _FakeComfy:
    def is_healthy(self):
        return True

    @property
    def server_address(self):
        return "127.0.0.1:8188"


def _app_with_engine(monkeypatch, tmp_path):
    out_dir = tmp_path / "Colored Manga"
    temp_dir = tmp_path / "temp_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("studio.batch_session.OUTPUT_BASE_DIR", out_dir)
    monkeypatch.setattr("api.studio_api.TEMP_INPUTS_DIR", temp_dir)
    monkeypatch.setattr("studio.library_manager.HISTORY_FILE", tmp_path / "history.json")
    app = FastAPI()
    StudioApi(FakeEngine(), _FakeComfy()).register(app)
    return app, temp_dir


def test_endpoint_returns_409_and_persists_nothing_while_busy(monkeypatch, tmp_path):
    app, temp_dir = _app_with_engine(monkeypatch, tmp_path)
    client = TestClient(app)
    held = admit_studio_run()                   # simulate an in-flight run
    try:
        assert studio_busy() is True
        resp = client.post("/api/generate", data={"prompt": "x", "use_ref": "false"},
                           files=[("files", ("p.png", io.BytesIO(make_png()), "image/png"))])
        assert resp.status_code == 409
        assert "Ya hay una generación en curso" in resp.json()["error"]
        assert list(temp_dir.iterdir()) == []   # nothing persisted on rejection
        status = client.get("/api/status").json()
        assert status["studio_busy"] is True
    finally:
        release_studio_run(held)


def test_endpoint_reports_busy_only_for_the_run_duration(monkeypatch, tmp_path):
    app, temp_dir = _app_with_engine(monkeypatch, tmp_path)
    client = TestClient(app)
    assert client.get("/api/status").json()["studio_busy"] is False
    resp = client.post("/api/generate", data={"prompt": "x", "use_ref": "false"},
                       files=[("files", ("p.png", io.BytesIO(make_png()), "image/png"))])
    assert resp.status_code == 200
    events = [json.loads(line[len("data: "):]) for line in resp.text.splitlines()
              if line.startswith("data: ")]
    assert events and "COMPLETADO" in events[-1]["status"]
    assert "terminal_error" not in events[-1]      # per-page events carry no marker
    assert client.get("/api/status").json()["studio_busy"] is False
    assert "No hay generación activa" in request_cancel()


def test_stream_fatal_error_carries_terminal_marker_and_releases(monkeypatch, tmp_path):
    """Contract shared with the studio UI (sse_parser.js isTerminalSseError):
    only the stream-fatal exception event sets terminal_error=true; per-page
    failures ("❌ Error en …") never do. The run slot releases in the finally."""
    app, temp_dir = _app_with_engine(monkeypatch, tmp_path)
    client = TestClient(app)

    def exploding_batch(*args, **kwargs):
        yield [], "Procesando", None, {"stage": "Generando"}
        raise RuntimeError("disk vanished")

    monkeypatch.setattr("api.studio_api.batch_process", exploding_batch)
    resp = client.post("/api/generate", data={"prompt": "x", "use_ref": "false"},
                       files=[("files", ("p.png", io.BytesIO(make_png()), "image/png"))])
    assert resp.status_code == 200
    events = [json.loads(line[len("data: "):]) for line in resp.text.splitlines()
              if line.startswith("data: ")]
    terminal = events[-1]
    assert "❌ Error:" in terminal["status"]
    assert terminal["terminal_error"] is True
    assert "terminal_error" not in events[0]       # the healthy event stays clean
    assert client.get("/api/status").json()["studio_busy"] is False


def test_module_state_does_not_leak_across_tests():
    assert studio_busy() is False


def test_health_busy_covers_studio_runs(monkeypatch):
    """/api/health busy must span every generation surface: a studio SSE
    batch holds the run guard (not registry.busy, not JobStore) — phone and
    bench clients polling health during a studio run must see busy=True."""
    monkeypatch.setenv("CS_MOCK_ENGINES", "1")
    import run

    app, _ = run.build()
    client = TestClient(app)
    assert client.get("/api/health").json()["busy"] is False
    held = admit_studio_run()
    try:
        assert client.get("/api/health").json()["busy"] is True
    finally:
        release_studio_run(held)
    assert client.get("/api/health").json()["busy"] is False
