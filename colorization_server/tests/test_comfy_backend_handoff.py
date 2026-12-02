from threading import RLock

import pytest
import requests

from comfy.backend_handoff import ComfyBackendHandoff
from comfy.client import ComfyError, ComfyUIClient


class FakeResponse:
    def __init__(self, payload=None, accepted=True):
        self.payload = payload
        self.accepted = accepted

    def raise_for_status(self):
        if not self.accepted:
            raise requests.HTTPError("test error")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, calls, address):
        self.calls = calls
        self.address = address
        self.queue = {"queue_running": [], "queue_pending": []}
        self.accept_release = True
        self.queue_after_release = None

    def get(self, url, *, timeout):
        assert url.endswith("/queue")
        self.calls.append(("queue", self.address))
        return FakeResponse(self.queue)

    def post(self, url, *, json, timeout):
        assert url.endswith("/free")
        assert json == {"unload_models": True, "free_memory": True}
        self.calls.append(("free", self.address))
        if self.queue_after_release is not None:
            self.queue = self.queue_after_release
        return FakeResponse(accepted=self.accept_release)


@pytest.fixture
def setup_handoff():
    calls = []
    ports = ("8188", "8189")
    clients = [ComfyUIClient(port) for port in ports]
    for client, port in zip(clients, ports, strict=True):
        client.session = FakeSession(calls, port)
    handoff = ComfyBackendHandoff(RLock(), {
        port: (client, client.free_idle_memory) for port, client in zip(ports, clients, strict=True)
    })

    def run(port):
        return handoff.run(port, lambda: calls.append(("run", port)))

    return calls, [client.session for client in clients], run


def test_repeated_runs_keep_the_current_backend_warm(setup_handoff):
    calls, _, run = setup_handoff
    run("8188")
    run("8188")
    assert calls == [("run", "8188"), ("run", "8188")]


def test_switch_requires_idle_queues_and_releases_only_departing_backend(setup_handoff):
    calls, _, run = setup_handoff
    run("8188")
    run("8189")
    run("8189")
    run("8188")
    assert calls == [
        ("run", "8188"),
        ("queue", "8189"), ("queue", "8188"), ("free", "8188"), ("queue", "8188"),
        ("run", "8189"), ("run", "8189"),
        ("queue", "8188"), ("queue", "8189"), ("free", "8189"), ("queue", "8189"),
        ("run", "8188"),
    ]


@pytest.mark.parametrize("index,queue", [
    (0, {"queue_running": ["active"], "queue_pending": []}),
    (0, {"queue_running": [], "queue_pending": ["waiting"]}),
    (0, {"unexpected": []}),
    (1, {"queue_running": [], "queue_pending": ["waiting"]}),
])
def test_busy_or_unknown_queue_refuses_switch_before_any_unload(setup_handoff, index, queue):
    calls, sessions, run = setup_handoff
    run("8188")
    sessions[index].queue = queue
    with pytest.raises(ComfyError, match="Cannot switch ComfyUI from 8188 to 8189"):
        run("8189")
    assert ("free", "8188") not in calls
    assert ("run", "8189") not in calls


def test_rejected_release_refuses_switch_and_can_be_retried(setup_handoff):
    calls, sessions, run = setup_handoff
    run("8188")
    sessions[0].accept_release = False
    with pytest.raises(ComfyError, match="did not accept the memory release"):
        run("8189")
    assert ("run", "8189") not in calls
    sessions[0].accept_release = True
    run("8189")
    assert calls[-1] == ("run", "8189")


def test_new_work_on_departing_backend_blocks_destination_inference(setup_handoff):
    calls, sessions, run = setup_handoff
    run("8188")
    sessions[0].queue_after_release = {"queue_running": [], "queue_pending": ["new work"]}
    with pytest.raises(ComfyError, match="running or queued work"):
        run("8189")
    assert ("free", "8188") in calls
    assert ("run", "8189") not in calls
