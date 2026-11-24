"""Draft-refine composition: the provider's draft becomes the generation
input (and the self-ref), while the raw page goes to the provider only.
"""
import json

from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams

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
}


class FakeComfy:
    server_address = "127.0.0.1:8188"

    def __init__(self):
        self.uploads = []
        self.workflow = None

    def is_healthy(self, timeout=3):
        return True

    def upload_bytes(self, raw):
        name = f"up{len(self.uploads)}.png"
        self.uploads.append((name, raw))
        return name

    def queue_prompt(self, wf):
        self.workflow = wf
        return "pid"

    def wait_for_output(self, pid, cancel_check=None, progress=None):
        return "output-ref"

    def fetch_image(self, ref):
        return b"RESULT-PNG"


def make_engine(tmp_path, provider, enh_provider=None):
    wf_file = tmp_path / "wf.json"
    wf_file.write_text(json.dumps(WORKFLOW), encoding="utf-8")
    comfy = FakeComfy()
    providers = {"mcv2official": provider}
    if enh_provider is not None:
        providers["mcv2enh"] = enh_provider
    return Flux2KleinEngine(comfy, workflow_path=wf_file, draft_providers=providers), comfy


def test_draft_becomes_generation_input(tmp_path):
    seen = []

    def provider(image_bytes, progress, params):
        seen.append((image_bytes, params))
        return b"DRAFT-PNG", {"engine": "mcv2official", "infer_size": 768,
                              "stages": [{"label": "ffdnnet", "url": "/runs/a.png"},
                                         {"label": "mcv2_draft", "url": "/runs/b.png"}]}

    engine, comfy = make_engine(tmp_path, provider)
    meta, png = engine.run(b"ORIGINAL-PNG", Flux2KleinParams(draft_refine=True),
                           lambda d, t, label: None)
    assert seen[0][0] == b"ORIGINAL-PNG"                  # provider saw the raw page
    assert isinstance(seen[0][1], Flux2KleinParams)       # provider got the params
    assert comfy.uploads[0] == ("up0.png", b"DRAFT-PNG")  # draft is the main input
    assert comfy.workflow["81"]["inputs"]["image"] == "up0.png"  # self-ref = draft
    assert meta["draft"]["engine"] == "mcv2official"
    assert [s["label"] for s in meta["draft"]["stages"]] == ["ffdnnet", "mcv2_draft"]
    assert png == b"RESULT-PNG"


def test_draft_refine_off_skips_provider(tmp_path):
    def provider(image_bytes, progress, params):
        raise AssertionError("provider must not run")

    engine, comfy = make_engine(tmp_path, provider)
    meta, _ = engine.run(b"ORIGINAL-PNG", Flux2KleinParams(), lambda d, t, label: None)
    assert "draft" not in meta
    assert comfy.uploads[0] == ("up0.png", b"ORIGINAL-PNG")


def test_draft_without_provider_is_noted_not_fatal(tmp_path):
    engine, _ = make_engine(tmp_path, None)
    meta, png = engine.run(b"ORIGINAL-PNG",
                           Flux2KleinParams(draft_refine=True), lambda d, t, label: None)
    assert meta["draft"] == {"skipped": "no draft provider for mcv2official"}
    assert png == b"RESULT-PNG"


def test_draft_source_selects_provider(tmp_path):
    calls = []

    def official(image_bytes, progress, params):
        calls.append("official")
        return b"DRAFT-PLAIN", {"engine": "mcv2official"}

    def enhanced(image_bytes, progress, params):
        calls.append(("enhanced", params.draft_style))
        return b"DRAFT-ENH", {"engine": "mcv2enh"}

    engine, comfy = make_engine(tmp_path, official, enh_provider=enhanced)
    meta, _ = engine.run(b"ORIGINAL-PNG",
                         Flux2KleinParams(draft_refine=True, draft_source="mcv2enh",
                                          draft_style="webtoon"),
                         lambda d, t, label: None)
    assert calls == [("enhanced", "webtoon")]
    assert meta["draft"]["engine"] == "mcv2enh"
    assert comfy.uploads[0] == ("up0.png", b"DRAFT-ENH")
