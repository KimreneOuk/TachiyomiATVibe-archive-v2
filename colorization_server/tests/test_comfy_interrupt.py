"""ComfyUI waiter-abort tests: an exiting waiter must stop only ITS OWN prompt.

Phone/bench cancellation surfaces as the progress callback raising inside
wait_for_output. The abort is state-aware: /interrupt only while OUR prompt
holds the running slot (a global endpoint — a pending prompt behind another
job's run must never trigger it), targeted POST /queue delete while pending,
no-op once finished, and a failed state fetch aborts nothing.
"""
import requests
import pytest

from comfy.client import ComfyCancelled, ComfyError, ComfyUIClient


class _Resp:
    def __init__(self, body, ok=True):
        self._body = body
        self.ok = ok

    def json(self):
        return self._body


class FakeSession:
    """Serves /queue from flags, empty history otherwise, and counts the
    abort verbs: interrupt posts, targeted delete posts, queue GETs."""

    def __init__(self, running=True, pending=False, queue_error=False,
                 delete_error=False, finished_output=False):
        self.running = running
        self.pending = pending
        self.queue_error = queue_error
        self.delete_error = delete_error
        self.finished_output = finished_output
        self.interrupts = 0
        self.deletes = 0
        self.queue_gets = 0

    def get(self, url, timeout=None):
        if url.endswith("/queue"):
            self.queue_gets += 1
            if self.queue_error:
                raise requests.RequestException("queue fetch failed")
            return _Resp({"queue_running": [[7, "pid"]] if self.running else [],
                          "queue_pending": [[9, "pid"]] if self.pending else []})
        if url.endswith("/history/pid") and self.finished_output:
            return _Resp({"pid": {"status": {"status_str": "success"},
                                  "outputs": {"n": {"images": [
                                      {"filename": "out.png", "type": "output"}]}}}})
        return _Resp({})

    def post(self, url, json=None, timeout=None):
        if url.endswith("/interrupt"):
            self.interrupts += 1
        elif url.endswith("/queue"):
            if isinstance(json, dict) and "delete" in json:
                if self.delete_error:
                    raise requests.RequestException("delete failed")
                self.deletes += 1
        return _Resp({}, ok=True)


class WaiterAborted(Exception):
    pass


def _client(session):
    client = ComfyUIClient(server_address="127.0.0.1:1")
    client.session = session
    return client


def _boom(*_a):
    raise WaiterAborted()


def test_progress_failure_interrupts_own_running_prompt():
    session = FakeSession(running=True)
    with pytest.raises(WaiterAborted):
        _client(session).wait_for_output("pid", progress=_boom)
    assert session.interrupts == 1 and session.deletes == 0


def test_pending_prompt_is_deleted_never_interrupted():
    # HIGH regression pin: ours queued behind another surface's run — the
    # global /interrupt would kill the unrelated runner, so: delete only.
    session = FakeSession(running=False, pending=True)
    with pytest.raises(WaiterAborted):
        _client(session).wait_for_output("pid", progress=_boom)
    assert session.deletes == 1 and session.interrupts == 0


def test_cancel_check_deletes_a_pending_prompt():
    session = FakeSession(running=False, pending=True)
    with pytest.raises(ComfyCancelled):
        _client(session).wait_for_output("pid", cancel_check=lambda: True)
    assert session.deletes == 1 and session.interrupts == 0


def test_cancel_check_path_still_interrupts_own_running_prompt():
    session = FakeSession(running=True)
    with pytest.raises(ComfyCancelled):
        _client(session).wait_for_output("pid", cancel_check=lambda: True)
    assert session.interrupts == 1 and session.deletes == 0


def test_completed_prompt_is_a_no_op():
    session = FakeSession(running=False, pending=False)
    with pytest.raises(WaiterAborted):
        _client(session).wait_for_output("pid", progress=_boom)
    assert session.interrupts == 0 and session.deletes == 0


def test_queue_fetch_failure_aborts_nothing():
    # Fail closed: without queue state we cannot know whose prompt runs, so
    # no global interrupt may fire on a guess.
    session = FakeSession(running=True, queue_error=True)
    with pytest.raises(WaiterAborted):
        _client(session).wait_for_output("pid", progress=_boom)
    assert session.interrupts == 0 and session.deletes == 0


def test_failed_delete_post_is_swallowed():
    session = FakeSession(running=False, pending=True, delete_error=True)
    with pytest.raises(WaiterAborted):
        _client(session).wait_for_output("pid", progress=_boom)
    assert session.deletes == 0 and session.interrupts == 0


def test_timeout_exit_aborts_own_running_prompt(monkeypatch):
    import comfy.client as mod
    monkeypatch.setattr(mod, "RUN_TIMEOUT_SECS", 0.0)
    session = FakeSession(running=True)
    with pytest.raises(ComfyError, match="timed out"):
        _client(session).wait_for_output("pid")
    assert session.interrupts == 1


def test_abort_decides_from_one_queue_snapshot():
    # The gate reads exactly one queue snapshot; a prompt finishing inside
    # the decision-to-interrupt round trip can still receive the interrupt
    # (documented residual TOCTOU — not fixable client-side). Pinned here as
    # snapshot semantics: one GET per abort decision.
    session = FakeSession(running=True)
    client = _client(session)
    client._abort_prompt("pid")
    assert session.queue_gets == 1
    assert session.interrupts == 1 and session.deletes == 0


def test_poll_success_never_interrupts():
    session = FakeSession(finished_output=True)
    img = _client(session).wait_for_output("pid")
    assert img["filename"] == "out.png"
    assert session.interrupts == 0 and session.deletes == 0
