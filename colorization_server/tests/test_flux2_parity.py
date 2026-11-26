"""Parity: the studio path and the phone path must queue IDENTICAL workflows.
Both surfaces drive the one Flux2KleinEngine; references steer colour only.
"""
import io
import json
import random
from PIL import Image

from conftest import make_png

from api.phone_api import ENGINES_CATALOG, PhoneApi
from config import FLUX_TIERS, PROMPT_DEFAULT, WORKFLOW_FILE
from engines.cover_palette import CoverPalette, Swatch
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, _flatten_ref, parse_flux2_params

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
        self.workflows.append(json.loads(json.dumps(workflow)) | {})
        return "pid"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        return {"filename": "out.png", "type": "output"}

    def fetch_image(self, img):
        return OUT_PNG

    def interrupt(self):
        return True

    def free_memory(self):
        pass


class FakePaletteStore:
    def __init__(self, palette=None):
        self._palette = palette
        self.received_refs = []

    def for_refs(self, refs, *, mode="legacy"):
        if mode not in ("legacy", "dominant"):
            raise ValueError(f"unknown palette mode {mode!r}")
        self.received_refs.append(list(refs))
        if not refs:
            return None
        return self._palette


def make_engine(fake_palette=None, artifacts_dir=None):
    client = FakeComfyClient()
    store = FakePaletteStore(fake_palette)
    return Flux2KleinEngine(client, workflow_path=WORKFLOW_FILE, palettes=store,
                            artifacts_runs_dir=artifacts_dir), client, store


def phone_params(tier: str, chapter: str = "", panel: bool = False):
    """The exact expansion the phone route performs before parsing."""
    api = PhoneApi(None, None, [], {})
    catalog = ENGINES_CATALOG["flux2klein"]
    fields = api._engine_fields(catalog, "flux2klein", tier, "neutral", False,
                                chapter, panel, False, {})
    params, errors = parse_flux2_params(fields)
    assert errors == [], errors
    return params


def noop(*_a, **_k):
    pass


def test_no_ref_parity_balanced(tmp_path):
    """Studio defaults == phone tier 'balanced' with no refs."""
    random.seed(7)
    eng_s, cl_s, _ = make_engine(artifacts_dir=tmp_path)
    meta_s, _ = eng_s.run(PAGE, Flux2KleinParams(), noop)

    random.seed(7)
    eng_p, cl_p, _ = make_engine(artifacts_dir=tmp_path)
    meta_p, _ = eng_p.run(PAGE, phone_params("balanced"), noop)

    assert cl_s.workflows == cl_p.workflows
    assert cl_s.uploads == cl_p.uploads
    for meta in (meta_s, meta_p):
        assert meta["engine"] == "nvfp4" and meta["steps"] == 2
        assert meta["megapixels"] == 1.0 and meta["palette_refs"] == 0 and meta["chained"] is False
        assert meta["reference"] == "page"
    assert meta_s["unet"] == meta_p["unet"]


def test_ref_parity_fast_tier(tmp_path):
    """Studio ref preset (default prompt, 1 step) == phone tier 'fast' + refs."""
    fake_palette = CoverPalette(
        palette={"skin": "#ffeedd"},
        swatches={"skin": (Swatch((10, 10, 10), "#ffeedd", 1.0, "fair"),)},
        prompt="Test Palette Prompt",
        source="fake",
    )
    random.seed(11)
    eng_s, cl_s, _ = make_engine(fake_palette, artifacts_dir=tmp_path)
    studio = Flux2KleinParams(steps=1, megapixels=1.0, cfg=1.0)
    meta_s, _ = eng_s.run(PAGE, studio, noop, refs=[REF_RGBA])

    random.seed(11)
    eng_p, cl_p, _ = make_engine(fake_palette, artifacts_dir=tmp_path)
    meta_p, _ = eng_p.run(PAGE, phone_params("fast"), noop, refs=[REF_RGBA])

    assert cl_s.workflows == cl_p.workflows
    assert cl_s.uploads == cl_p.uploads
    assert cl_s.uploads[0][1] == PAGE  # the page itself is the uploaded input
    assert meta_p["steps"] == 1 and meta_p["palette_refs"] == 1
    assert meta_p["reference"] == "page"
    assert meta_p["palette"] == fake_palette.summary()


def test_tier_maps_are_mct2_presets():
    assert FLUX_TIERS["fast"] == {"f2_steps": "1", "f2_megapixels": "1.0"}
    assert FLUX_TIERS["quality"] == {"f2_steps": "3", "f2_megapixels": "2.0"}
    assert phone_params("quality").megapixels == 2.0
    assert phone_params("fast").steps == 1


def test_multi_ref_palette_routing(tmp_path):
    fake_palette = CoverPalette(
        palette={"skin": "#ffeedd"},
        swatches={"skin": (Swatch((10, 10, 10), "#ffeedd", 1.0, "fair"),)},
        prompt="Test Palette Prompt",
        source="fake",
    )
    eng, client, _ = make_engine(fake_palette, artifacts_dir=tmp_path)
    meta, _ = eng.run(PAGE, phone_params("balanced"), noop,
                      refs=[REF_RGBA, make_png(color=(5, 6, 7), mode="RGBA")])
    assert meta["palette_refs"] == 2
    assert meta["reference"] == "page"
    # refs steer colour only: they are never uploaded to ComfyUI in plain generation
    assert len(client.uploads) == 1
    assert client.uploads[0][1] == PAGE
    wf = client.workflows[-1]
    assert wf["76"]["inputs"]["image"] == client.uploads[0][0]
    assert "81" not in wf


def test_chapter_chain_prompts_and_reuses_output(tmp_path):
    from engines.flux2_klein import CHAPTER_REFS

    fake_palette = CoverPalette(
        palette={"skin": "#ffeedd"},
        swatches={"skin": (Swatch((10, 10, 10), "#ffeedd", 1.0, "fair"),)},
        prompt="Chained Palette Prompt",
        source="fake",
    )
    eng, client, store = make_engine(fake_palette, artifacts_dir=tmp_path)
    p = phone_params("balanced", chapter="ch-parity")
    _, out1 = eng.run(PAGE, p, noop)
    assert CHAPTER_REFS.last("ch-parity") == out1
    assert store.received_refs[-1] == []

    random.seed(7)
    meta2, out2 = eng.run(make_png(color=(1, 2, 3)), p, noop)
    assert CHAPTER_REFS.last("ch-parity") == out2
    assert meta2["chained"] is True and meta2["palette_refs"] == 1
    assert store.received_refs[-1] == [out1]

    # a fresh engine instance (new session) still chains through the shared store
    eng2, _, store2 = make_engine(fake_palette, artifacts_dir=tmp_path)
    meta3, _ = eng2.run(make_png(color=(4, 5, 6)), p, noop)
    assert meta3["chained"] is True and meta3["palette_refs"] == 1
    assert store2.received_refs[-1] == [out2]


def test_panel_mode_without_panels_falls_back_to_full_pass(tmp_path):
    eng, client, _ = make_engine(artifacts_dir=tmp_path)
    seen = []
    def empty_detector(image_bytes):
        seen.append(image_bytes)
        return {"panels": []}
    eng._panel_detector = empty_detector
    p = phone_params("balanced", panel=True)
    meta, out = eng.run(PAGE, p, lambda *a, **k: None)
    assert seen == [PAGE]
    assert meta["panel_fallback"] is True
    assert "panel_mode" not in meta and "panels" not in meta
    assert out == OUT_PNG
    assert len(client.workflows) == 1


def test_flatten_ref_transparent_to_white():
    # RGBA image with transparent pixels
    img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    raw_rgba = buf.getvalue()

    flattened = _flatten_ref(raw_rgba)
    res_img = Image.open(io.BytesIO(flattened))
    assert res_img.mode == "RGB"
    assert res_img.getpixel((0, 0)) == (255, 255, 255)


def test_studio_cfg_reaches_workflow(tmp_path):
    eng, client, _ = make_engine(artifacts_dir=tmp_path)
    eng.run(PAGE, Flux2KleinParams(cfg=1.5), noop)
    assert client.workflows[-1]["92:63"]["inputs"]["cfg"] == 1.5


def test_default_prompt_is_mct2_bytes():
    assert PROMPT_DEFAULT == ("colour, high-quality, high-definition, "
                              "high-resolution, accuracy, consistency")
    assert phone_params("balanced").prompt == PROMPT_DEFAULT
