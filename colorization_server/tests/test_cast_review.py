import io
import json
import zipfile

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.cast_api import CastApi
from pipeline.cast.magiv2_runtime import Magiv2Runtime
from pipeline.cast.review import CastReview


class FakeMagiv2:
    def unavailable_reason(self):
        return ""

    def detect_cast(self, _page):
        return [
            {"id": 1, "bbox": (0, 0, 16, 16), "group_id": 1},
            {"id": 2, "bbox": (16, 0, 16, 16), "group_id": 2},
            {"id": 3, "bbox": (32, 0, 16, 16), "group_id": 1},
        ], [{"text_bbox": (20, 2, 8, 5), "detection_id": 3}]

    def embed(self, crops):
        vectors = np.eye(3, dtype=np.float32)
        return np.array([vectors[min(int(crop.mean()) // 80, 2)] for crop in crops])


def png(image):
    return cv2.imencode(".png", image)[1].tobytes()


def make_client(bank_path):
    app = FastAPI()
    review = CastReview(FakeMagiv2(), bank_path)
    CastApi(review=review, bank_store=review).register(app)
    return TestClient(app)


def test_named_reference_upload_survives_restart_and_matches_boxes(tmp_path):
    scope = {"scope": "chapter-one"}
    with make_client(tmp_path) as client:
        for name, levels in [("Aki", [40, 45]), ("Mina", [120])]:
            files = [("files", (f"{level}.png", png(np.full((16, 16, 3), level, np.uint8)), "image/png"))
                     for level in levels]
            result = client.post("/api/cast/review/references", data={**scope, "name": name}, files=files)
            assert result.status_code == 200, result.text

    with make_client(tmp_path) as client:
        bank = client.get("/api/cast/review/bank", params=scope).json()
        aki, mina = bank["characters"]
        assert (aki["name"], aki["references"], mina["name"]) == ("Aki", 2, "Mina")
        page = np.hstack([np.full((16, 16, 3), level, np.uint8) for level in [45, 125, 200]])
        result = client.post("/api/cast/review/analyze", data=scope,
                             files={"image": ("page.png", png(page), "image/png")})
        assert result.status_code == 200, result.text
        assert result.json()["width"] == 48
        assert [box["bbox"] for box in result.json()["detections"]] == [[0, 0, 16, 16], [16, 0, 16, 16], [32, 0, 16, 16]]
        assert [box["character_id"] for box in result.json()["detections"]] == [aki["id"], mina["id"], None]
        assert [box["name"] for box in result.json()["detections"]] == ["Aki", "Mina", None]


def test_extract_boxes_groups_crops_by_character_and_sends_the_rest_to_other(tmp_path):
    scope = {"scope": "extract"}
    profile_url = "/api/cast/review/profile"
    with make_client(tmp_path) as client:
        aki = client.post(profile_url, json={**scope, "name": "Aki"}).json()["edited_id"]
        other = client.post(profile_url, json={**scope, "name": "Other/F"}).json()["edited_id"]
        page = np.zeros((16, 48, 3), np.uint8)
        page[:, 16:32] = 90
        boxes = [{"id": 1, "bbox": [0, 0, 16, 16], "character_id": aki},
                 {"id": 2, "bbox": [16, 0, 16, 16], "character_id": None},
                 {"id": 3, "bbox": [40, 0, 16, 16], "character_id": other},
                 {"id": 4, "bbox": [32, 0, 16, 16], "character_id": "char_deleted"},
                 {"id": 5, "bbox": [100, 100, 4, 4], "character_id": aki}]
        upload = {"image": ("page.png", png(page), "image/png")}
        named = {"name": "Cover art.jpg"}
        response = client.post("/api/cast/review/extract", data={**scope, "boxes": json.dumps(boxes), **named}, files=upload)
        malformed = client.post("/api/cast/review/extract",
                                data={**scope, "boxes": json.dumps([{"id": 1, "bbox": [0, 0]}]), **named}, files=upload)
        outside = client.post("/api/cast/review/extract", data={**scope, "boxes": json.dumps([boxes[-1]]), **named}, files=upload)

    assert response.status_code == 200, response.text
    assert response.headers["content-disposition"] == 'attachment; filename="Cover_art_boxes.zip"'
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert sorted(archive.namelist()) == ["Aki/01.png", "Other/01.png", "Other/02.png", "Other_F/01.png"]
        crop = cv2.imdecode(np.frombuffer(archive.read("Other/01.png"), np.uint8), cv2.IMREAD_COLOR)
        assert crop.shape == (16, 16, 3) and int(crop.mean()) == 90
    assert (malformed.status_code, outside.status_code) == (400, 400)
    assert "bbox" in malformed.json()["detail"] and "inside the page" in outside.json()["detail"]


def test_empty_bank_retains_anonymous_groups_and_speaker_links(tmp_path):
    page = np.zeros((16, 48, 3), np.uint8)
    with make_client(tmp_path) as client:
        response = client.post("/api/cast/review/analyze", data={"scope": "no-uploads"},
                               files={"image": ("page.png", png(page), "image/png")})

    assert response.status_code == 200, response.text
    analysis = response.json()
    assert [box["character_id"] for box in analysis["detections"]] == [None, None, None]
    assert [box["group_id"] for box in analysis["detections"]] == [1, 2, 1]
    assert analysis["speaker_links"] == [{"text_bbox": [20, 2, 8, 5], "detection_id": 3}]


def test_reference_workspace_preserves_palette_sets_and_manages_crop_previews(tmp_path):
    scope = {"scope": "reference-workspace"}
    with make_client(tmp_path) as client:
        profile_url = "/api/cast/review/profile"
        created = client.post(profile_url, json={**scope, "name": "Aki"}).json()
        character = created["edited_id"]
        first = client.post("/api/cast/review/reference-set", json={**scope, "name": "Cover"}).json()["id"]
        assert client.post(profile_url, json={**scope, "id": character, "set_id": first,
                            "swatches": {"hair": {"hex": "#223388", "description": "navy"}}}).status_code == 200
        second = client.post("/api/cast/review/reference-set",
                             json={**scope, "name": "Night", "source_id": first}).json()["id"]
        assert client.post(profile_url, json={**scope, "id": character, "set_id": second,
                            "swatches": {"hair": {"hex": "#ee9933"}}}).status_code == 200
        uploaded = client.post("/api/cast/review/references", data={**scope, "name": "Aki", "character_id": character},
                               files={"files": ("crop.png", png(np.zeros((16, 16, 3), np.uint8)), "image/png")})
        assert uploaded.status_code == 200

    with make_client(tmp_path) as client:
        saved = client.get("/api/cast/review/bank", params=scope).json()
        assert saved["reference_sets"][first]["palettes"][character][0]["hex"] == "#223388"
        assert saved["reference_sets"][second]["palettes"][character][0]["hex"] == "#ee9933"
        crop = saved["characters"][0]["crops"][0]
        args = {**scope, "character_id": character, "crop_id": crop["id"]}
        assert crop["available"] and client.get("/api/cast/review/crop", params=args).status_code == 200
        renamed = client.post(profile_url, json={**scope, "id": character, "name": "Akira"})
        assert renamed.json()["characters"][0]["id"] == character
        assert client.post(profile_url, json={**scope, "id": character, "delete": True}).status_code == 200
        assert client.get("/api/cast/review/crop", params=args).status_code == 404
        saved = client.get("/api/cast/review/bank", params=scope).json()
        assert saved["reference_sets"][first]["palettes"] == {}


def test_runtime_remaps_speaker_links_after_clipping(monkeypatch):
    runtime = Magiv2Runtime()
    monkeypatch.setattr(runtime, "_predict_page", lambda _page: {
        "characters": [[-6, 0, -2, 8], [-1, 1, 6, 9], [10, 1, 18, 9]],
        "character_cluster_labels": [3, 8, 8],
        "texts": [[7, 1, 9, 3], [7, 4, 9, 6], [7, 7, 9, 9]],
        "text_character_associations": [[0, 0], [1, 2], [2, 1]],
        "is_essential_text": [True, True, False],
    })

    characters, links = runtime.detect_cast(np.zeros((16, 16, 3), np.uint8))

    assert characters == [
        {"id": 1, "bbox": (0, 1, 6, 8), "group_id": 1},
        {"id": 2, "bbox": (10, 1, 6, 8), "group_id": 1},
    ]
    assert links == [{"text_bbox": (7, 4, 2, 2), "detection_id": 2}]

