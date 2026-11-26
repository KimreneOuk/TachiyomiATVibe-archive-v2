"""Offline API tests for the isolated v3 cast slice (in-process, no ports/models)."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.cast_api import CastApi, InMemoryBankStore, _AnalysisCache
from pipeline.cast.router import PageAnalysis
from pipeline.cast.adapters import AdapterCapabilities, HardwareProfile
from pipeline.cast.bank import CharacterBank, CharacterProfile, CharacterRefCrop, CharacterSwatch

DOT_KEYS = {
    "hint_id", "x", "y", "rgb", "patch", "label", "source", "confidence",
    "locked", "enabled", "character_id", "region_id", "mask_ref", "provenance",
}
SET_KEYS = {"page_w", "page_h", "source", "revision", "bank_scope", "points"}
UNAVAILABLE_REASON = "unit-test: full MAGIv2 weights are not cached"
HAIR_BOX = (280, 40, 180, 150)
HW = HardwareProfile(cuda_available=False, free_vram_bytes=0, total_vram_bytes=0, cpu_count=4)


def _synthetic_page_png() -> bytes:
    page = np.full((512, 512, 3), 255, dtype=np.uint8)
    cv2.rectangle(page, (HAIR_BOX[0], HAIR_BOX[1]),
                  (HAIR_BOX[0] + HAIR_BOX[2], HAIR_BOX[1] + HAIR_BOX[3]), (115, 115, 115), -1)
    cv2.rectangle(page, (HAIR_BOX[0], HAIR_BOX[1]),
                  (HAIR_BOX[0] + HAIR_BOX[2], HAIR_BOX[1] + HAIR_BOX[3]), (0, 0, 0), 4)
    ok, buf = cv2.imencode(".png", page)
    assert ok
    return buf.tobytes()


PAGE_PNG = _synthetic_page_png()
PALETTE_JSON = json.dumps({"hair": [[40, 30, 20]]})


def _caps(adapter_id: str, role: str, available: bool, reason: str = "") -> AdapterCapabilities:
    return AdapterCapabilities(
        adapter_id=adapter_id, role=role,
        supported_inputs=("page_bgr",) if available else (),
        supported_outputs=("character_boxes",) if available else (),
        labels=("character",) if available else (),
        available=available, unavailable_reason=reason,
        recommended_device="cpu", max_batch_size=1,
    )


class _FakeDetector:
    def __init__(self, available: bool = False, boxes: list[dict] | None = None):
        self._available = available
        self._boxes = boxes or []

    def capabilities(self, hw=None):
        return _caps("fake_detector", "detector", self._available, "" if self._available else UNAVAILABLE_REASON)

    def detect(self, image, *, context=None):
        if not self._available:
            raise RuntimeError(UNAVAILABLE_REASON)
        return [dict(b) for b in self._boxes]


class _FakeEmbedder:
    _vec = None

    def capabilities(self, hw=None):
        caps = _caps("fake_embedder", "embedder", True)
        return caps

    def embed(self, crops):
        vec = np.asarray([3.0, 0.0, 0.0], dtype=np.float32)
        return np.stack([vec / float(np.linalg.norm(vec))] * len(crops))


class _CenterClassifier:
    available = True
    labels = ("hair", "skin", "clothing")

    def classify(self, page_bgr, bboxes):
        out = []
        for bx, by, bw, bh in bboxes:
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            inside = HAIR_BOX[0] <= cx <= HAIR_BOX[0] + HAIR_BOX[2] and \
                HAIR_BOX[1] <= cy <= HAIR_BOX[1] + HAIR_BOX[3]
            out.append(("hair", 0.9) if inside else ("unknown", 0.05))
        return out


def _bank_dict() -> dict:
    unit = np.asarray([3.0, 0.0, 0.0], dtype=np.float32)
    unit = (unit / float(np.linalg.norm(unit))).tolist()
    bank = CharacterBank(scope="test", characters=[CharacterProfile(
        name="Hero",
        swatches=[CharacterSwatch(rgb=(40, 30, 20), hex="#281e14", weight=1.0, label="hair")],
        ref_crops=[CharacterRefCrop(
            crop_id="", ref_sha256="aa", bbox=(0, 0, 8, 8),
            embedder_id="fake_embedder", embedding=unit,
        )],
    )])
    return bank.to_dict()


def _make_client(detector: _FakeDetector, **extra) -> TestClient:
    app = FastAPI()
    api = CastApi(
        detector=detector, embedder=_FakeEmbedder(), classifier=_CenterClassifier(),
        bank_store=InMemoryBankStore(), hw=HW, **extra,
    )
    api.register(app)
    return TestClient(app)


def _png_with_declared_size(width: int, height: int) -> bytes:
    # Header-only PNG: tiny on the wire, huge raster declaration — the
    # decompression-bomb shape the decode preflight must refuse.
    import struct
    import zlib

    def chunk(ctype: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + ctype + data
                + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", b"\x00") + chunk(b"IEND", b""))


@pytest.fixture()
def client() -> TestClient:
    return _make_client(_FakeDetector(available=False))


def _analyze(client: TestClient, **data) -> dict:
    r = client.post("/api/cast/analyze",
                    files={"image": ("page.png", PAGE_PNG, "image/png")}, data=data)
    assert r.status_code == 200, r.text
    return r.json()


def test_capabilities_reports_unavailable_detector_verbatim(client):
    body = client.get("/api/cast/capabilities").json()
    assert set(body) == {"hardware", "detector", "embedder", "classifier", "limits"}
    assert body["detector"]["available"] is False
    assert body["detector"]["unavailable_reason"] == UNAVAILABLE_REASON
    assert body["embedder"]["available"] is True
    assert body["classifier"]["available"] is True
    assert body["hardware"]["cpu_count"] == 4
    assert body["limits"]["max_decoded_pixels"] == 40_000_000
    assert "hard byte cap" in body["limits"]["analysis_cache_behavior"]


def test_capabilities_default_construction_reports_honest_shape():
    app = FastAPI()
    CastApi(hw=HW).register(app)  # real cache-inspecting adapters, injected hw
    body = TestClient(app).get("/api/cast/capabilities").json()
    for role in ("detector", "embedder", "classifier"):
        assert isinstance(body[role]["available"], bool)
        assert isinstance(body[role]["unavailable_reason"], str)


def test_analyze_canonical_payload_keeps_sparse_auto_hints(client):
    body = _analyze(client, fallback_palette=PALETTE_JSON)
    assert set(body["hints"]) == SET_KEYS
    assert body["hints"]["page_w"] == 512 and body["hints"]["page_h"] == 512
    points = body["hints"]["points"]
    assert points and all(set(p) == DOT_KEYS for p in points)
    assert all(p["source"] == "auto" for p in points)
    assert all(p["label"] == "hair" and p["rgb"] == [40, 30, 20] for p in points)
    assert all(p["mask_ref"] for p in points)
    assert body["analysis"]["unavailable"]["character_detector"] == UNAVAILABLE_REASON
    assert len(body["hints_fingerprint"]) == 64
    assert body["v3_provenance"]["hints_revision"] == body["hints"]["revision"]


def test_analyze_with_bank_routes_character_card_hints():
    client = _make_client(_FakeDetector(available=True, boxes=[
        {"bbox": HAIR_BOX, "label": "character"},
    ]))
    r = client.put("/api/cast/bank", json={"bank": _bank_dict()})
    assert r.status_code == 200, r.text
    body = _analyze(client, bank_scope="test")
    card_points = [p for p in body["hints"]["points"] if p["source"] == "character_card"]
    assert card_points, "character bank swatches should route as character_card hints"
    for p in card_points:
        assert p["character_id"].startswith("char_")
        assert p["provenance"]["character_name"] == "Hero"
        assert p["rgb"] == [40, 30, 20]
    assert "character_detector" not in body["analysis"]["unavailable"]


def test_analyze_upload_validation(client):
    r = client.post("/api/cast/analyze", data={"bank_scope": "x"})
    assert r.status_code == 400 and "missing image" in r.json()["detail"]

    r = client.post("/api/cast/analyze", files={"image": ("x.png", b"notanimage", "image/png")})
    assert r.status_code == 400 and "undecodable" in r.json()["detail"]

    tiny = _make_client(_FakeDetector(available=False), max_upload_bytes=64)
    r = tiny.post("/api/cast/analyze", files={"image": ("page.png", PAGE_PNG, "image/png")})
    assert r.status_code == 413 and "exceeds 64 bytes" in r.json()["detail"]


def test_analyze_refuses_oversized_decoded_raster_before_decode(monkeypatch):
    bomb = _png_with_declared_size(13_000, 13_000)  # 169 MPix declared, tiny on the wire
    client = _make_client(_FakeDetector(available=False), max_decoded_pixels=1_000_000)
    r = client.post("/api/cast/analyze", files={"image": ("bomb.png", bomb, "image/png")})
    assert r.status_code == 413, r.text
    detail = r.json()["detail"]
    assert "13000x13000 = 169000000 pixels exceeds" in detail
    assert "LAN_CAST_MAX_DECODED_PIXELS" in detail

    # even past PIL's own bomb threshold, the cap answers 413, not 400/500
    huge = _png_with_declared_size(30_000, 10_000)  # 300 MPix > PIL MAX_IMAGE_PIXELS
    r = client.post("/api/cast/analyze", files={"image": ("huge.png", huge, "image/png")})
    assert r.status_code == 413, r.text

    # a normal page passes the same preflight untouched
    ok = client.post("/api/cast/analyze",
                     files={"image": ("page.png", PAGE_PNG, "image/png")},
                     data={"fallback_palette": PALETTE_JSON})
    assert ok.status_code == 200, ok.text


def test_edit_semantics_provenance_lock_and_revision(client):
    analyzed = _analyze(client, fallback_palette=PALETTE_JSON)
    hint_id = analyzed["hints"]["points"][0]["hint_id"]
    body = {
        "hint_set": analyzed["hints"],
        "analysis_id": analyzed["analysis_id"],
        "updates": [{"hint_id": hint_id, "patch": {"rgb": [10, 20, 30]}}],
        "additions": [{"x": 0.5, "y": 0.5, "rgb": [1, 2, 3], "hint_id": "", "label": "skin"}],
    }
    r = client.post("/api/cast/hints/edit", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    edited = next(p for p in out["hints"]["points"] if p["hint_id"] == hint_id)
    assert edited["source"] == "user_edited" and edited["locked"] is True
    assert edited["rgb"] == [10, 20, 30]
    assert edited["provenance"]["edited_from_source"] == "auto"
    added = out["hints"]["points"][-1]
    assert added["source"] == "user_added" and added["hint_id"].startswith("hint_")
    assert out["hints"]["revision"] == analyzed["hints"]["revision"] + 1
    assert out["hints"]["source"] == "mixed"
    assert len(out["hints_fingerprint"]) == 64


def test_edit_disable_and_invalid_addition(client):
    analyzed = _analyze(client, fallback_palette=PALETTE_JSON)
    hint_id = analyzed["hints"]["points"][0]["hint_id"]
    r = client.post("/api/cast/hints/edit", json={
        "hint_set": analyzed["hints"], "disable_ids": [hint_id],
    })
    assert r.status_code == 200
    dot = next(p for p in r.json()["hints"]["points"] if p["hint_id"] == hint_id)
    assert dot["enabled"] is False and dot["locked"] is True and dot["source"] == "user_edited"

    r = client.post("/api/cast/hints/edit", json={
        "hint_set": analyzed["hints"],
        "additions": [{"x": 0.1, "y": 0.1, "rgb": [0, 0, 0], "source": "bogus"}],
    })
    assert r.status_code == 400 and "source" in r.json()["detail"]


def test_edit_fingerprint_null_without_server_masks(client):
    hand_built = {"page_w": 512, "page_h": 512, "points": [
        {"x": 0.5, "y": 0.5, "rgb": [1, 2, 3], "mask_ref": "mask_not_held"}]}
    r = client.post("/api/cast/hints/edit", json={"hint_set": hand_built})
    assert r.status_code == 200, r.text
    assert r.json()["hints_fingerprint"] is None
    assert r.json()["masks_resolved"] is False
    assert r.json()["hints"]["points"][0]["hint_id"].startswith("hint_")


class _ExplodingDetector(_FakeDetector):
    def detect(self, image, *, context=None):
        raise RuntimeError("detector exploded")


def test_analyze_maps_detector_failure_to_503_not_500():
    client = _make_client(_ExplodingDetector(available=True))
    r = client.post("/api/cast/analyze",
                    files={"image": ("page.png", PAGE_PNG, "image/png")})
    assert r.status_code == 503
    assert "cast analysis unavailable" in r.json()["detail"]
    assert "detector exploded" in r.json()["detail"]


def test_default_cast_api_never_probes_hardware(monkeypatch):
    from pipeline.cast import adapters as cast_adapters

    def _forbidden(*args, **kwargs):
        raise AssertionError("probe_hardware must not be called by CastApi defaults")

    monkeypatch.setattr(cast_adapters, "probe_hardware", _forbidden)
    app = FastAPI()
    CastApi().register(app)  # real cache-inspecting adapters, no injected hw
    r = TestClient(app).get("/api/cast/capabilities")
    assert r.status_code == 200, r.text


def test_route_preserves_locked_user_edit_without_duplicates(client):
    analyzed = _analyze(client, fallback_palette=PALETTE_JSON)
    hint_id = analyzed["hints"]["points"][0]["hint_id"]
    region_id = analyzed["hints"]["points"][0]["region_id"]
    r = client.post("/api/cast/hints/edit", json={
        "hint_set": analyzed["hints"], "analysis_id": analyzed["analysis_id"],
        "updates": [{"hint_id": hint_id, "patch": {"rgb": [10, 20, 30]}}],
    })
    edited_set = r.json()["hints"]
    r = client.post("/api/cast/hints/route", json={
        "analysis_id": analyzed["analysis_id"],
        "hint_set": edited_set,
        "fallback_palette": PALETTE_JSON,
    })
    assert r.status_code == 200, r.text
    points = r.json()["hints"]["points"]
    kept = [p for p in points if p["hint_id"] == hint_id]
    assert len(kept) == 1 and kept[0]["rgb"] == [10, 20, 30]
    assert kept[0]["source"] == "user_edited"
    assert not any(p["region_id"] == region_id and p["hint_id"] != hint_id for p in points)


def test_route_without_refs_fabricates_nothing(client):
    r = client.post("/api/cast/hints/route", json={"analysis": {"page_w": 512, "page_h": 512}})
    assert r.status_code == 200, r.text
    hints = r.json()["hints"]
    assert hints["points"] == [] and hints["source"] == "auto_empty"
    assert r.json()["hints_fingerprint"] is None
    assert r.json()["masks_resolved"] is False


_UNCERTAIN_ANALYSIS = {
    "page_w": 512, "page_h": 512, "detector": "", "panels": [],
    "detector_capabilities": None, "embedder_capabilities": None, "unavailable": {},
    "regions": [{
        "region_id": "reg_x", "bbox": [10, 10, 100, 100], "label": "hair",
        "confidence": 0.9, "mean_gray": 100.0, "frac": 0.01,
        "interior_point": [60, 60], "extra_points": [], "character_id": None,
        "character_confidence": None, "uncertain": True,
        "uncertainty_reasons": ["low_label_confidence"], "mask_ref": "mask_x",
    }],
    "uncertain_region_ids": ["reg_x"], "needs_review": True,
}


def test_route_include_uncertain_forwarded_and_fingerprint_only_when_masks_resolved(client):
    base = {"analysis": _UNCERTAIN_ANALYSIS, "fallback_palette": PALETTE_JSON}

    r = client.post("/api/cast/hints/route", json=base)
    assert r.status_code == 200
    assert r.json()["hints"]["points"] == []  # uncertain skipped by default
    assert r.json()["masks_resolved"] is False and r.json()["hints_fingerprint"] is None

    r = client.post("/api/cast/hints/route", json={**base, "include_uncertain": True})
    assert r.status_code == 200
    points = r.json()["hints"]["points"]
    assert points and all(p["rgb"] == [40, 30, 20] for p in points)

    analyzed = _analyze(client, fallback_palette=PALETTE_JSON)
    r = client.post("/api/cast/hints/route", json={
        "analysis_id": analyzed["analysis_id"],
        "fallback_palette": PALETTE_JSON,
    })
    assert r.status_code == 200
    assert r.json()["masks_resolved"] is True
    assert len(r.json()["hints_fingerprint"]) == 64


def test_route_unknown_analysis_id_is_gone(client):
    r = client.post("/api/cast/hints/route", json={"analysis_id": "an_missing"})
    assert r.status_code == 410
    assert "Cached masks are gone" in r.json()["detail"]


def test_reroute_rebinds_stale_mask_ref_by_pixel_evidence(client):
    analyzed = _analyze(client, fallback_palette=PALETTE_JSON)
    stale_set = dict(analyzed["hints"])
    stale_set["points"] = [
        dict(analyzed["hints"]["points"][0],
             region_id="reg_gone", mask_ref="mask_reg_gone",
             source="user_edited", locked=True)
    ]
    r = client.post("/api/cast/hints/route", json={
        "analysis_id": analyzed["analysis_id"], "hint_set": stale_set,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["masks_resolved"] is True
    assert len(body["hints_fingerprint"]) == 64
    kept = next(p for p in body["hints"]["points"] if p["source"] == "user_edited")
    assert kept["region_id"] != "reg_gone" and kept["region_id"] == analyzed["hints"]["points"][0]["region_id"]
    assert kept["mask_ref"] == analyzed["hints"]["points"][0]["mask_ref"]


def test_reroute_marks_unresolved_when_no_mask_evidence(client):
    analyzed = _analyze(client, fallback_palette=PALETTE_JSON)
    paper_dot = {
        "x": 0.02, "y": 0.02, "rgb": [10, 20, 30], "patch": 32, "label": "hair",
        "hint_id": "", "source": "user_edited", "confidence": None,
        "locked": True, "enabled": True, "character_id": None, "region_id": "reg_gone",
        "mask_ref": "mask_reg_gone", "provenance": {},
    }
    # Inline analysis (no server masks): nothing can resolve the stale ref.
    r = client.post("/api/cast/hints/route", json={
        "analysis": analyzed["analysis"],
        "hint_set": {**analyzed["hints"], "points": [paper_dot]},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["masks_resolved"] is False
    assert body["hints_fingerprint"] is None
    kept = next(p for p in body["hints"]["points"] if p["source"] == "user_edited")
    assert kept["mask_ref"] == "mask_reg_gone"
    assert kept["region_id"] == "reg_gone", "no rebind without mask evidence"
    assert "mask_unresolved" in kept["provenance"]


def test_json_body_cap_refused_before_parse():
    client = _make_client(_FakeDetector(available=False), max_json_bytes=64)
    big = {"hint_set": {"page_w": 512, "page_h": 512, "points": [
        {"x": 0.1, "y": 0.1, "rgb": [1, 2, 3], "label": "hair"} for _ in range(8)]}}
    r = client.post("/api/cast/hints/edit", json=big)
    assert r.status_code == 413, r.text
    assert "JSON body exceeds 64 bytes" in r.json()["detail"]


def test_hint_point_cap_413():
    client = _make_client(_FakeDetector(available=False), max_hint_points=2)
    hint_set = {"page_w": 512, "page_h": 512, "points": [
        {"x": 0.1 * i, "y": 0.1, "rgb": [1, 2, 3]} for i in range(3)]}
    r = client.post("/api/cast/hints/edit", json={"hint_set": hint_set})
    assert r.status_code == 413 and "over the 2 cap" in r.json()["detail"]


def test_regions_cap_413_on_inline_analysis(client):
    regions = [{"region_id": f"r{i}", "bbox": [10 * i, 10, 5, 5], "label": "hair",
                "confidence": 0.9, "mean_gray": 100.0, "frac": 0.01,
                "interior_point": [10 * i + 2, 12]} for i in range(3)]
    tiny = _make_client(_FakeDetector(available=False), max_regions=2)
    r = tiny.post("/api/cast/hints/route",
                  json={"analysis": {"page_w": 512, "page_h": 512, "regions": regions}})
    assert r.status_code == 413 and "over the 2 cap" in r.json()["detail"]


def test_edit_supplied_unknown_analysis_id_is_gone(client):
    analyzed = _analyze(client, fallback_palette=PALETTE_JSON)
    r = client.post("/api/cast/hints/edit", json={
        "hint_set": analyzed["hints"], "analysis_id": "an_gone",
    })
    assert r.status_code == 410
    assert "Cached masks are gone" in r.json()["detail"]


def test_analysis_cache_refuses_oversize_analysis_with_413():
    client = _make_client(_FakeDetector(available=False), analysis_cache_bytes=1)
    r = client.post("/api/cast/analyze",
                    files={"image": ("page.png", PAGE_PNG, "image/png")},
                    data={"fallback_palette": PALETTE_JSON})
    assert r.status_code == 413
    assert "exceeds the cast cache byte budget 1" in r.json()["detail"]


def test_analysis_cache_eviction_stays_under_measured_budget():
    probe = _make_client(_FakeDetector(available=False))
    first = _analyze(probe, fallback_palette=PALETTE_JSON)
    usage = first["cache"]["mask_bytes"]
    assert usage > 0

    client = _make_client(_FakeDetector(available=False), analysis_cache_bytes=usage)
    one = _analyze(client, fallback_palette=PALETTE_JSON)
    two = _analyze(client, fallback_palette=PALETTE_JSON)
    assert one["cache"]["mask_bytes"] == usage
    assert one["cache"]["cached"] is True and two["cache"]["cached"] is True

    r = client.post("/api/cast/hints/route", json={"analysis_id": one["analysis_id"]})
    assert r.status_code == 410
    assert "Cached masks are gone" in r.json()["detail"]

    r = client.post("/api/cast/hints/route", json={"analysis_id": two["analysis_id"]})
    assert r.status_code == 200


def test_bank_store_and_analysis_cache_survive_thread_hammering():
    store = InMemoryBankStore()
    cache = _AnalysisCache(max_bytes=4096)

    def hammer(n: int):
        for i in range(40):
            store.save(CharacterBank(scope=f"s{n}"))
            store.load(f"s{(n + 1) % 8}")
            cache.put(PageAnalysis(page_w=8, page_h=8), {})
            cache.get(f"an_{i}")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(hammer, range(8)))
    # newest entry survives eviction under concurrency; oldest is gone
    assert cache.get("an_320") is not None
    assert cache.get("an_1") is None
    ids = {store.load(f"s{n}").scope for n in range(8)}
    assert ids == {f"s{n}" for n in range(8)}


def test_mounted_mock_app_serves_cast_and_v3_generation_gate_unchanged(monkeypatch):
    monkeypatch.setenv("CS_MOCK_ENGINES", "1")
    import run
    from pipeline.artifacts import pipelines_catalog

    app, _ = run.build()
    paths = [getattr(r, "path", "") for r in app.routes]
    assert any(p.startswith("/api/cast/") for p in paths)

    body = TestClient(app).get("/api/cast/capabilities").json()
    assert {"hardware", "detector", "embedder", "classifier"} <= set(body)

    v3 = next(p for p in pipelines_catalog() if p["id"] == "pipeline_v3")
    assert v3["available"] is False and v3["unavailable_reason"]


def test_mounted_real_app_keeps_cast_routes_reachable_ahead_of_ui_mount():
    # Behavioral form of test_shared_mounts_not_shadowed_by_frontend: if the
    # UI's "/" mount shadowed cast routes, capabilities would not answer 200.
    import run

    app, _ = run.build()
    client = TestClient(app)
    r = client.get("/api/cast/capabilities")
    assert r.status_code == 200, r.text
    assert {"hardware", "detector", "embedder", "classifier"} <= set(r.json())
    h = client.get("/api/health")
    assert h.status_code == 200 and "engines" in h.json()


def test_bank_roundtrip_and_validation(client):
    bank = _bank_dict()
    r = client.put("/api/cast/bank", json={"bank": bank})
    assert r.status_code == 200 and r.json()["saved"] is True
    assert r.json()["bank"] == bank

    r = client.get("/api/cast/bank", params={"scope": "test"})
    assert r.status_code == 200 and r.json()["bank"] == bank

    r = client.get("/api/cast/bank", params={"scope": "missing"})
    assert r.status_code == 200 and r.json()["bank"] is None

    r = client.put("/api/cast/bank", json={"bank": {"characters": []}})
    assert r.status_code == 400 and "invalid bank" in r.json()["detail"]

    r = client.get("/api/cast/bank")
    assert r.status_code == 400 and "scope" in r.json()["detail"]
