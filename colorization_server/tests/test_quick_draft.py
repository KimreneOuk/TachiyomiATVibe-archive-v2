"""Quick draft tool: saving names, previews and the queue's GPU/CPU parking (no model needed)."""
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from quick_draft import downloads
from quick_draft.draft_queue import DraftQueue
from quick_draft.store import ItemStore, SessionFull


def page(color=(40, 200, 120)):
    ok, buf = cv2.imencode(".png", np.full((64, 48, 3), color, np.uint8))
    assert ok
    return buf.tobytes()


class FakeDrafter:
    """Stands in for the model: answers with a flat page, from wherever it was last parked."""

    need_bytes = 10

    def __init__(self, fail=False, start="cuda"):
        self.fail = fail
        self.parks = []
        self.device = start

    def draft(self, image_bytes):
        if self.fail:
            raise RuntimeError("weights missing")
        return {"seconds": 0.25, "device": self.device}, page((220, 40, 40))

    def park(self, device):
        self.parks.append(device)
        self.device = device


def wait_until(condition, seconds=5):
    deadline = time.time() + seconds
    while not condition() and time.time() < deadline:
        time.sleep(0.02)
    assert condition()


def drain(store, fake, has_room=lambda _: True):
    queue = DraftQueue(store, drafter_factory=lambda: fake, gpu_has_room=has_room)
    queue.start()
    wait_until(lambda: not store.busy())
    queue.stop()


def statuses(store):
    return [item["status"] for item in store.public()]


@pytest.mark.parametrize("saturation, name", [
    (0.5, "028-mcv2-s50.png"), (1.0, "028-mcv2.png"), (0.995, "028-mcv2.png"),
    (0.0, "028-mcv2-s0.png"), (0.257, "028-mcv2-s26.png"),
])
def test_draft_filename_carries_saturation(saturation, name):
    assert downloads.draft_filename("028", saturation) == name


def test_save_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "downloads_folder", lambda: tmp_path)
    first = downloads.save(b"a", "028", 0.5, "quick draft")
    second = downloads.save(b"b", "028", 0.5, "quick draft")
    assert [p.name for p in (first, second)] == ["028-mcv2-s50.png", "028-mcv2-s50 (2).png"]
    assert [p.read_bytes() for p in (first, second)] == [b"a", b"b"]


def lab_of(png):
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(float)


def test_half_saturation_halves_chroma_and_keeps_lightness():
    store = ItemStore(saturation=0.5)
    item = store.add("x.png", page())
    store.finish(item, page(), {"seconds": 1.0, "device": "cuda"})
    full, half = lab_of(item.draft_png), lab_of(store.final_png(item))
    chroma = lambda lab: np.abs(lab[:, :, 1:] - 128).mean()
    assert chroma(full) > 20
    assert abs(chroma(half) / chroma(full) - 0.5) < 0.02
    assert np.abs(half[:, :, 0] - full[:, :, 0]).mean() < 1.0


def test_full_saturation_returns_the_models_own_file():
    store = ItemStore(saturation=1.0)
    draft = page()
    item = store.add("x.png", page())
    store.finish(item, draft, {})
    assert store.final_png(item) is draft


def test_session_limit_and_removal_rules():
    store = ItemStore(max_items=2)
    first, second = store.add("a.png", page()), store.add("b.png", page())
    with pytest.raises(SessionFull):
        store.add("c.png", page())
    assert store.next_queued() is first and first.status == "running"
    assert not store.remove(first.id)          # never pull a page out from under the worker
    assert store.remove(second.id) and store.get(second.id) is None
    store.fail(first, "boom")
    assert store.clear_finished() == 1 and len(store) == 0


def test_queue_drafts_every_page_in_order():
    store = ItemStore()
    for name in ("a.png", "b.png", "c.png"):
        store.add(name, page())
    fake = FakeDrafter()
    drain(store, fake)
    assert statuses(store) == ["done", "done", "done"]
    assert [item["name"] for item in store.public()] == ["a.png", "b.png", "c.png"]
    assert fake.parks == []


def test_queue_reports_a_failing_page_and_continues():
    store = ItemStore()
    store.add("a.png", page())
    store.add("b.png", page())
    drain(store, FakeDrafter(fail=True))
    assert statuses(store) == ["error", "error"]
    assert all("weights missing" in item["error"] for item in store.public())


def test_queue_returns_to_the_gpu_when_room_appears_then_parks_when_idle(monkeypatch):
    monkeypatch.setattr("quick_draft.draft_queue.IDLE_PARK_SECS", 0)
    store, room = ItemStore(), {"free": False}
    fake = FakeDrafter(start="cpu")            # the model loaded on the CPU because the GPU was busy
    queue = DraftQueue(store, drafter_factory=lambda: fake, gpu_has_room=lambda _: room["free"])
    queue.start()
    try:
        store.add("a.png", page())
        wait_until(lambda: statuses(store) == ["done"])
        assert fake.parks == [] and store.public()[0]["device"] == "cpu"

        room["free"] = True
        store.add("b.png", page())
        wait_until(lambda: fake.parks == ["cuda", "cpu"])
        assert store.public()[1]["device"] == "cuda"
    finally:
        queue.stop()


def test_api_round_trip(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from quick_draft.app import build_app

    monkeypatch.setattr(downloads, "downloads_folder", lambda: tmp_path)
    store = ItemStore()
    client = TestClient(build_app(store, DraftQueue(store, drafter_factory=FakeDrafter)))
    assert "Choose images" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200

    reply = client.post("/api/images", files=[
        ("files", ("028.webp", page(), "image/webp")),
        ("files", ("notes.txt", b"not an image", "text/plain")),
    ]).json()
    assert [len(reply["added"]), len(reply["rejected"])] == [1, 1]
    assert "not a readable image" in reply["rejected"][0]["reason"]
    item_id = reply["added"][0]
    assert client.get(f"/api/items/{item_id}/preview").status_code == 409   # not drafted yet

    store.finish(store.get(item_id), page(), {"seconds": 0.25, "device": "cuda"})
    state = client.get("/api/state").json()
    assert state["saturation"] == 0.5 and state["items"][0]["status"] == "done"
    assert state["recipe"].startswith("Plain MCV2")
    assert client.get(f"/api/items/{item_id}/preview").headers["content-type"] == "image/webp"
    assert client.get(f"/api/items/{item_id}/original").headers["content-type"] == "image/webp"
    grey = client.get(f"/api/items/{item_id}/thumb", params={"sat": 0}).content
    assert grey != client.get(f"/api/items/{item_id}/thumb", params={"sat": 1}).content
    assert client.get("/api/items/nope/preview").status_code == 404

    assert client.put("/api/saturation", json={"saturation": 4}).json()["saturation"] == 1.0
    assert client.put("/api/saturation", json={"saturation": "half"}).status_code == 400
    assert client.put("/api/saturation", json={"saturation": 0.5}).json()["saturation"] == 0.5

    saved = Path(client.post(f"/api/items/{item_id}/save").json()["path"])
    assert saved.relative_to(tmp_path).as_posix() == "quick draft/028-mcv2-s50.png"
    assert saved.read_bytes() != store.get(item_id).draft_png          # half saturation was applied
    assert set(client.post("/api/save-all").json()["saved"]) == {item_id}
    assert client.post("/api/items/nope/save").status_code == 404
    assert len(list((tmp_path / "quick draft").iterdir())) == 2        # the second save got " (2)"
    assert "028-mcv2-s50 (2).png" in client.get("/api/state").json()["items"][0]["savedPath"]

    assert client.delete(f"/api/items/{item_id}").status_code == 200
    assert client.get("/api/state").json()["items"] == []
