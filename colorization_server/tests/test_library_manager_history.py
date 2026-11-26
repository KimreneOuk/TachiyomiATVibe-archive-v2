import json
import multiprocessing
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_png
from studio import batch_session, library_manager


def _write_history_entries(history_path, prefix, count, start_event, delay):
    from studio import library_manager as worker_library_manager

    worker_library_manager.HISTORY_FILE = Path(history_path)
    if not start_event.wait(15):
        raise TimeoutError("history writer start signal timed out")
    for index in range(count):
        worker_library_manager.add_history_entry(
            session_name=f"{prefix}-{index}", input_source="test",
            output_folder="test", num_images=1)
        if delay:
            time.sleep(delay)


def _run_concurrent_writers(history_path, workers, entries_per_worker, delay=0.0):
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    processes = [
        context.Process(
            target=_write_history_entries,
            args=(str(history_path), f"writer-{index}", entries_per_worker,
                  start_event, delay),
        )
        for index in range(workers)
    ]
    try:
        for process in processes:
            process.start()
        start_event.set()
        deadline = time.monotonic() + 30
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        alive = [process for process in processes if process.is_alive()]
        if alive:
            for process in alive:
                process.terminate()
                process.join()
            raise AssertionError("history writer process timed out")
        assert [process.exitcode for process in processes] == [0] * workers
    finally:
        start_event.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()

    return {
        f"writer-{worker}-{index}"
        for worker in range(workers)
        for index in range(entries_per_worker)
    }


def test_concurrent_history_writers_do_not_lose_updates(tmp_path, monkeypatch):
    history_path = tmp_path / "history.json"
    monkeypatch.setattr(library_manager, "HISTORY_FILE", history_path)

    expected = _run_concurrent_writers(history_path, workers=4,
                                       entries_per_worker=12, delay=0.002)

    history = library_manager.load_history()
    assert len(history) == 48
    assert {entry["session_name"] for entry in history} == expected


def test_history_readers_observe_complete_snapshots_during_writes(tmp_path, monkeypatch):
    history_path = tmp_path / "history.json"
    monkeypatch.setattr(library_manager, "HISTORY_FILE", history_path)
    stop_reading = threading.Event()
    snapshots = []
    read_errors = []

    def read_history():
        while not stop_reading.is_set():
            try:
                history = library_manager.load_history()
                snapshots.append([entry["session_name"] for entry in history])
            except Exception as exc:
                read_errors.append(exc)
                return
            time.sleep(0.001)

    reader = threading.Thread(target=read_history, daemon=True)
    reader.start()
    expected = _run_concurrent_writers(history_path, workers=3,
                                       entries_per_worker=10, delay=0.003)
    stop_reading.set()
    reader.join(timeout=5)

    assert not reader.is_alive()
    assert not read_errors
    assert snapshots
    sizes = [len(snapshot) for snapshot in snapshots]
    assert sizes == sorted(sizes)
    assert all(set(snapshot) <= expected for snapshot in snapshots)
    assert {entry["session_name"] for entry in library_manager.load_history()} == expected


def test_history_read_or_append_does_not_replace_corrupt_json(tmp_path, monkeypatch):
    history_path = tmp_path / "history.json"
    monkeypatch.setattr(library_manager, "HISTORY_FILE", history_path)
    history_path.write_text("{", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        library_manager.add_history_entry("new", "test", "test", 1)

    assert history_path.read_text(encoding="utf-8") == "{"


@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_json_replace_retries_transient_windows_sharing_errors(
        tmp_path, monkeypatch, winerror):
    history_path = tmp_path / "history.json"
    real_replace = library_manager.os.replace
    calls = []

    def transient_replace(source, destination):
        calls.append((source, destination))
        if len(calls) <= 2:
            error = PermissionError("sharing violation")
            error.winerror = winerror
            raise error
        return real_replace(source, destination)

    monkeypatch.setattr(library_manager.os, "replace", transient_replace)
    monkeypatch.setattr(library_manager.time, "sleep", lambda _delay: None)

    library_manager._save_json(history_path, [{"session_name": "kept"}])

    assert len(calls) == 3
    assert json.loads(history_path.read_text(encoding="utf-8")) == [
        {"session_name": "kept"}]
    assert not list(tmp_path.glob(".history.json.*.tmp"))


def test_json_replace_propagates_persistent_sharing_error_and_keeps_old_file(
        tmp_path, monkeypatch):
    history_path = tmp_path / "history.json"
    old_data = [{"session_name": "old"}]
    history_path.write_text(json.dumps(old_data), encoding="utf-8")
    calls = []

    def blocked_replace(_source, _destination):
        calls.append(1)
        error = PermissionError("sharing violation")
        error.winerror = 32
        raise error

    monkeypatch.setattr(library_manager.os, "replace", blocked_replace)
    monkeypatch.setattr(library_manager.time, "sleep", lambda _delay: None)

    with pytest.raises(PermissionError, match="sharing violation"):
        library_manager._save_json(history_path, [{"session_name": "new"}])

    assert len(calls) == 5
    assert json.loads(history_path.read_text(encoding="utf-8")) == old_data
    assert not list(tmp_path.glob(".history.json.*.tmp"))


def test_batch_reports_history_write_failure_without_dropping_gallery(
        tmp_path, monkeypatch):
    image_path = tmp_path / "input.png"
    image_path.write_bytes(make_png())
    monkeypatch.setattr(batch_session, "OUTPUT_BASE_DIR", tmp_path / "outputs")
    monkeypatch.setattr(library_manager, "HISTORY_FILE", tmp_path / "history.json")

    def fail_history_write(**_kwargs):
        raise PermissionError("sharing violation")

    class FakeEngine:
        def resolve(self, _pipeline_id):
            pass

        def run(self, _image_bytes, _params, _progress, refs=None):
            return {}, make_png()

    monkeypatch.setattr(library_manager, "add_history_entry", fail_history_write)
    events = list(batch_session.batch_process(
        FakeEngine(), list_of_images=[SimpleNamespace(name=str(image_path),
                                                      orig_name="input.png")],
        ref_image_input=None, prompt_text="test", use_ref=False,
        folder_name_input="history-test", steps=2, auto_ref_switch=False,
        use_folder_mode=False))

    gallery, final_status, *_ = events[-1]
    assert len(gallery) == 1
    assert "historial no guardado" in final_status
    assert "sharing violation" in final_status
