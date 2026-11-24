"""Parity: the studio path and the phone path must queue IDENTICAL workflows.

Both surfaces drive the one Flux2KleinEngine; the ComfyUI seam is a fake
client capturing every queued workflow, so equality is asserted dict-for-dict
(noise_seed pinned via random.seed). Ref alpha-flattening parity is asserted
on the captured upload bytes.
"""
import json
import random

from conftest import make_png

from api.phone_api import ENGINES_CATALOG, PhoneApi
from config import FLUX_TIERS, PROMPT_DEFAULT, PROMPT_REF_FAST, WORKFLOW_FILE
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, parse_flux2_params

PAGE = make_png()
REF_RGBA = make_png(color=(10, 20, 30), mode="RGBA")
OUT_PNG = make_png(color=(90, 200, 120))


class FakeComfyClient:
    server_address = "fake:8188"

    def __init__(self):
        self.uploads = []
        self.workflows = []
        self._n = 0

    def is_healthy(self, timeout=5.0):
        return True

    def upload_bytes(self, data, name_hint="input.png"):
        self._n += 1
        name = f"in_{self._n}.png"
        self.uploads.append((name, data))
        return name

    def queue_prompt(self, workflow):
        self.workflows.append(json.loads(json.dumps(workflow)))
        return "pid"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        return {"filename": "out.png", "type": "output"}

    def fetch_image(self, img):
        return OUT_PNG

    def interrupt(self):
        return True

    def free_memory(self):
        pass


def make_engine():
    client = FakeComfyClient()
    return Flux2KleinEngine(client, workflow_path=WORKFLOW_FILE), client


def phone_params(tier: str, refs: int = 0, chapter: str = "", panel: bool = False):
    """The exact expansion the phone route performs before parsing."""
    api = PhoneApi(None, None, [], {})
    catalog = ENGINES_CATALOG["flux2klein"]
    fields = api._engine_fields(catalog, "flux2klein", tier, "neutral", False,
                                chapter, panel, False, {}, [b"x"] * refs)
    params, errors = parse_flux2_params(fields)
    assert errors == [], errors
    return params


def noop(*_a, **_k):
    pass


def test_no_ref_parity_balanced():
    """Studio defaults == phone tier 'balanced' with no refs."""
    random.seed(7)
    eng_s, cl_s = make_engine()
    meta_s, _ = eng_s.run(PAGE, Flux2KleinParams(), noop)

    random.seed(7)
    eng_p, cl_p = make_engine()
    meta_p, _ = eng_p.run(PAGE, phone_params("balanced"), noop)

    assert cl_s.workflows == cl_p.workflows
    assert cl_s.uploads == cl_p.uploads
    for meta in (meta_s, meta_p):
        assert meta["engine"] == "nvfp4" and meta["steps"] == 2
        assert meta["megapixels"] == 1.0 and meta["refs"] == 1 and meta["chained"] is False
    assert meta_s["unet"] == meta_p["unet"]


def test_ref_parity_fast_tier():
    """Studio ref preset (prompt swap, 1 step) == phone tier 'fast' + refs."""
    random.seed(11)
    eng_s, cl_s = make_engine()
    studio = Flux2KleinParams(prompt=PROMPT_REF_FAST, steps=1, megapixels=1.0, cfg=1.0)
    meta_s, _ = eng_s.run(PAGE, studio, noop, refs=[REF_RGBA])

    random.seed(11)
    eng_p, cl_p = make_engine()
    meta_p, _ = eng_p.run(PAGE, phone_params("fast", refs=1), noop, refs=[REF_RGBA])

    assert cl_s.workflows == cl_p.workflows
    # parity includes the alpha-flatten: the uploaded ref is RGB on both paths
    assert cl_s.uploads[1] == cl_p.uploads[1]
    assert cl_s.uploads[0][1] == PAGE  # the page itself is never re-encoded
    assert meta_p["steps"] == 1 and meta_p["refs"] == 1


def test_tier_maps_are_mct2_presets():
    assert FLUX_TIERS["fast"] == {"f2_steps": "1", "f2_megapixels": "1.0"}
    assert FLUX_TIERS["quality"] == {"f2_steps": "3", "f2_megapixels": "2.0"}
    assert phone_params("quality").megapixels == 2.0
    assert phone_params("fast").steps == 1


def test_multi_ref_workflow_shape():
    eng, client = make_engine()
    _, _ = eng.run(PAGE, phone_params("balanced", refs=2), noop,
                   refs=[REF_RGBA, make_png(color=(5, 6, 7), mode="RGBA")])
    wf = client.workflows[-1]
    assert "f2r2_load" in wf and "f2r2_vae" in wf and "f2r2_pos" in wf and "f2r2_neg" in wf
    assert wf["92:63"]["inputs"]["positive"] == ["f2r2_pos", 0]
    assert wf["92:63"]["inputs"]["negative"] == ["f2r2_neg", 0]
    assert wf["81"]["inputs"]["image"] == client.uploads[1][0]  # first ref
    assert client.uploads[2][0] != client.uploads[0][0]         # page != second ref


def test_chapter_chain_prompts_and_reuses_output():
    from engines.flux2_klein import CHAPTER_REFS

    eng, client = make_engine()
    p = phone_params("balanced", chapter="ch-parity")
    _, out1 = eng.run(PAGE, p, noop)
    assert CHAPTER_REFS.last("ch-parity") == out1

    random.seed(7)
    _, out2 = eng.run(make_png(color=(1, 2, 3)), p, noop)
    # the chained ref is the previous output, uploaded as its own node-81 image
    ref_name = client.workflows[-1]["81"]["inputs"]["image"]
    assert dict(client.uploads)[ref_name] == out1
    assert CHAPTER_REFS.last("ch-parity") == out2

    # a fresh engine instance (new session) still chains through the shared store
    eng2, _ = make_engine()
    meta, _ = eng2.run(make_png(color=(4, 5, 6)), p, noop)
    assert meta["chained"] is True and meta["refs"] == 1


def test_studio_cfg_reaches_workflow():
    eng, client = make_engine()
    eng.run(PAGE, Flux2KleinParams(cfg=1.5), noop)
    assert client.workflows[-1]["92:63"]["inputs"]["cfg"] == 1.5


def test_default_prompt_is_mct2_bytes():
    assert PROMPT_DEFAULT == ("colour, high-quality, high-definition, "
                              "high-resolution, accuracy, consistency")
    assert phone_params("balanced").prompt == PROMPT_DEFAULT


def test_panel_mode_without_panels_falls_back_to_full_pass():
    eng, client = make_engine()
    seen = []

    def empty_detector(image_bytes):
        seen.append(image_bytes)
        return {"panels": []}

    eng._panel_detector = empty_detector
    p = phone_params("balanced", panel=True)
    meta, out = eng.run(PAGE, p, lambda *a, **k: None)
    assert seen == [PAGE], "the detector must still run on the requested page"
    assert meta["panel_fallback"] is True
    assert "panel_mode" not in meta and "panels" not in meta
    assert out == OUT_PNG, "fallback result is the engine's own full pass"
    assert len(client.workflows) == 1, "exactly one full-pass generation ran"
