"""Draft-refine composition: the provider's draft becomes the generation
input (starting latent), while the raw page is the only reference (node 81).
"""
import json
import cv2
import numpy as np
import pytest

from conftest import make_png
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams

PAGE = make_png(color=(255, 255, 255), size=(64, 64))
DRAFT_PNG = make_png(color=(128, 128, 128), size=(64, 64))
RESULT_PNG = make_png(color=(100, 150, 200), size=(64, 64))

# minimal stub with every node id the engine patches (config.py constants)
WORKFLOW = {
    "76": {"class_type": "LoadImage", "inputs": {"image": "x"}},
    "81": {"class_type": "LoadImage", "inputs": {"image": "x"}},
    "92:62": {"class_type": "Flux2Scheduler", "inputs": {"steps": 2}},
    "92:63": {"class_type": "CFGGuider", "inputs": {"cfg": 1.0}},
    "92:70": {"class_type": "UNETLoader", "inputs": {"unet_name": "x"}},
    "92:71": {"class_type": "CLIPLoader", "inputs": {"clip_name": "x"}},
    "92:74": {"class_type": "CLIPTextEncode", "inputs": {"text": "x"}},
    "92:80": {"class_type": "ImageScaleToTotalPixels", "inputs": {"megapixels": 1.0}},
    "92:85": {"class_type": "ImageScaleToTotalPixels", "inputs": {"megapixels": 1.0}},
    "92:73": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
    "92:87": {"class_type": "SplitSigmas", "inputs": {"step": 6}},
}


class FakeComfy:
    server_address = "127.0.0.1:8188"

    def __init__(self):
        self.uploads = []
        self.workflow = None

    def is_healthy(self, timeout=3):
        return True

    def upload_bytes(self, raw, name_hint="image.png"):
        name = f"up{len(self.uploads)}.png"
        self.uploads.append((name, raw))
        return name

    def queue_prompt(self, wf):
        self.workflow = wf
        return "pid"

    def wait_for_output(self, pid, cancel_check=None, progress=None):
        return "output-ref"

    def fetch_image(self, ref):
        return RESULT_PNG


def make_engine(tmp_path, provider, enh_provider=None):
    wf_file = tmp_path / "wf.json"
    wf_file.write_text(json.dumps(WORKFLOW), encoding="utf-8")
    comfy = FakeComfy()
    providers = {}
    if provider is not None:
        providers["mcv2official"] = provider
    if enh_provider is not None:
        providers["mcv2enh"] = enh_provider
    return Flux2KleinEngine(
        comfy, workflow_path=wf_file, refine_workflow_path=wf_file,
        draft_providers=providers, artifacts_runs_dir=tmp_path), comfy


def test_draft_becomes_generation_input(tmp_path):
    seen = []

    def provider(image_bytes, progress, params, palette=None):
        seen.append((image_bytes, params))
        return DRAFT_PNG, {"engine": "mcv2official", "infer_size": 768,
                           "stages": [{"label": "ffdnnet", "url": "/runs/a.png"},
                                      {"label": "mcv2_draft", "url": "/runs/b.png"}]}

    engine, comfy = make_engine(tmp_path, provider)
    meta, png = engine.run(PAGE, Flux2KleinParams(draft_refine=True, draft_source="mcv2official"),
                           lambda d, t, label: None)
    assert seen[0][0] == PAGE                             # provider saw the raw page
    assert isinstance(seen[0][1], Flux2KleinParams)       # provider got the params
    assert comfy.uploads[0] == ("up0.png", PAGE)          # page is uploaded first
    assert comfy.uploads[1] == ("up1.png", DRAFT_PNG)     # draft is uploaded second
    assert comfy.workflow["76"]["inputs"]["image"] == "up1.png"  # node 76 = draft
    assert comfy.workflow["81"]["inputs"]["image"] == "up0.png"  # node 81 = page
    assert meta["draft"]["engine"] == "mcv2official"
    assert [s["label"] for s in meta["draft"]["stages"]] == ["ffdnnet", "mcv2_draft"]

    # Decodes to 64x64x3 and every pixel is restored to white (pure paper page)
    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (64, 64, 3)
    assert np.all(decoded == 255)


def test_draft_refine_off_skips_provider(tmp_path):
    def provider(image_bytes, progress, params, palette=None):
        raise AssertionError("provider must not run")

    engine, comfy = make_engine(tmp_path, provider)
    meta, _ = engine.run(PAGE, Flux2KleinParams(), lambda d, t, label: None)
    assert "draft" not in meta
    assert comfy.uploads[0] == ("up0.png", PAGE)


def test_draft_without_provider_raises(tmp_path):
    engine, _ = make_engine(tmp_path, None)
    with pytest.raises(RuntimeError, match="draft refine unavailable"):
        engine.run(PAGE,
                   Flux2KleinParams(draft_refine=True), lambda d, t, label: None)


def test_draft_source_selects_provider(tmp_path):
    calls = []

    def official(image_bytes, progress, params, palette=None):
        calls.append("official")
        return DRAFT_PNG, {"engine": "mcv2official"}

    def enhanced(image_bytes, progress, params, palette=None):
        calls.append(("enhanced", params.draft_style))
        return DRAFT_PNG, {"engine": "mcv2enh"}

    engine, comfy = make_engine(tmp_path, official, enh_provider=enhanced)
    meta, _ = engine.run(PAGE,
                         Flux2KleinParams(draft_refine=True, draft_source="mcv2enh",
                                          draft_style="webtoon"),
                         lambda d, t, label: None)
    assert calls == [("enhanced", "webtoon")]
    assert meta["draft"]["engine"] == "mcv2enh"
    assert comfy.uploads[0] == ("up0.png", PAGE)
    assert comfy.uploads[1] == ("up1.png", DRAFT_PNG)
    assert comfy.workflow["76"]["inputs"]["image"] == "up1.png"
