"""Unit tests for the cover-palette-guided FLUX.2 Klein refine pipeline.
Tests use synthetic data, canned providers, and fake services.
"""
import json
from unittest.mock import patch
import warnings
import cv2
import numpy as np

from conftest import make_png
from config import (
    NODE_CFG,
    NODE_KV_CACHE,
    NODE_MAIN,
    NODE_REF,
    NODE_SIGMA_SPLIT,
    NODE_STEPS,
    NODE_UNET,
    REFINE_WORKFLOW_FILE,
    WORKFLOW_FILE,
)
from engines.cover_hints import _tone_index, cover_hint_points, swatch_for
from engines.cover_palette import (
    CLIP_NEED_BYTES,
    CoverPalette,
    Swatch,
    AuthorPaletteStore,
    _Sample,
    _cluster,
    _palette,
    _prompt,
    _region_samples,
    _scaled,
    extract_cover_palette,
    swatch_card,
)
from engines.draft_chroma import prep_for_refine, restore_native_ink
from engines.draft_service import DRAFT_NEED_BYTES, DraftService
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams
from engines.mcv2_enhanced import HintPoint, VRAM_NEED_BYTES


class FakeClassifier:
    def __init__(self, available=True, tags=None):
        self.available = available
        self.tags = tags or []

    def classify(self, img, bboxes):
        if not self.tags:
            return []
        if len(self.tags) == 1 and len(bboxes) > 1:
            return self.tags * len(bboxes)
        return self.tags


class FakeComfyClient:
    server_address = "fake:8188"

    def __init__(self):
        self.uploads = []
        self.workflows = []
        self._n = 0
        self.unloaded = False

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
        return make_png(color=(120, 180, 220), size=(64, 64))

    def interrupt(self):
        return True

    def free_memory(self):
        self.unloaded = True


def test_tone_index_and_swatch_for_dark_tones():
    s_dark = Swatch((30.0, 128.0, 128.0), "#111111", 0.5, "dark")
    s_mid = Swatch((100.0, 128.0, 128.0), "#888888", 0.3, "mid")
    s_light = Swatch((180.0, 128.0, 128.0), "#eeeeee", 0.2, "light")

    two_swatches = (s_dark, s_light)
    three_swatches = (s_dark, s_mid, s_light)

    # 1. _tone_index bounds
    assert _tone_index(0.0, 3) == 0
    assert _tone_index(20.0, 3) == 0
    assert _tone_index(255.0, 3) == 2

    # 2. gray 0 and 20 for hair and clothing give the darkest swatch
    for gray in (0.0, 20.0):
        for pal in (two_swatches, three_swatches):
            assert swatch_for(gray, "hair", pal) == s_dark
            assert swatch_for(gray, "clothing", pal) == s_dark

    # 3. a non-toned label at gray 0 still gives None
    assert swatch_for(0.0, "skin", two_swatches) is None
    assert swatch_for(0.0, "skin", three_swatches) is None
    assert swatch_for(20.0, "skin", three_swatches) is None


def test_region_samples_no_mean_of_empty_slice_warning():
    labels = np.zeros((40, 40), dtype=np.int32)
    for i in range(31):
        labels[5 + i, 5 + i] = 1

    class FakeRegion:
        label_id = 1
        bbox = (5, 5, 31, 31)
        mean_gray = 120.0
        frac = 0.04
        interior_point = (20, 20)

    class FakeSeg:
        scale = 1.0

    seg = FakeSeg()
    seg.labels = labels
    seg.regions = [FakeRegion()]

    diag_bgr = np.full((40, 40, 3), 255, dtype=np.uint8)
    for i in range(31):
        diag_bgr[5 + i, 5 + i] = (150, 80, 20)

    classifier = FakeClassifier(available=True, tags=[("clothing", 0.9)])
    with patch("engines.cover_palette.segment_regions", return_value=seg):
        with patch("engines.cover_palette._at_label_scale", return_value=diag_bgr):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                samples = _region_samples(diag_bgr, classifier)
                assert isinstance(samples, list)


def test_scaled_clamps():
    assert _scaled((0, 0, 100, 100), 0.5) == (0, 0, 50, 50)
    assert _scaled((10, 20, 2, 2), 0.2) == (2, 4, 1, 1)


def test_dominant_palette_fallback():
    cover = np.zeros((100, 100, 3), dtype=np.uint8)
    cover[:50, :] = (20, 140, 220)
    cover[50:, :] = (180, 50, 40)

    classifier = FakeClassifier(available=False)
    palette = extract_cover_palette([cover], classifier)

    assert "dominant colours" in palette.source
    assert len(palette.swatches) > 0
    assert "Use a limited palette" in palette.prompt
    assert isinstance(palette.palette, dict)
    summary = palette.summary()
    assert "palette" in summary and "swatches" in summary


def test_swatch_card_generation():
    swatches = {
        "hair": (
            Swatch((50.0, 128.0, 128.0), "#221100", 0.6, "dark brown"),
            Swatch((160.0, 128.0, 128.0), "#c09030", 0.4, "pale gold"),
        ),
        "clothing": (
            Swatch((40.0, 128.0, 128.0), "#001144", 1.0, "navy blue"),
        ),
    }
    palette = CoverPalette(
        palette={"hair": "#c09030", "clothing": "#001144"},
        swatches=swatches,
        prompt="Test Prompt",
        source="synthetic",
    )
    card = swatch_card(palette)
    assert isinstance(card, np.ndarray)
    assert card.shape[1] == 640
    assert card.shape[0] > 0


def test_author_palette_store_cache_and_make_room():
    called_room = []

    def make_room(need_bytes):
        called_room.append(need_bytes)
        return "room made"

    store = AuthorPaletteStore(max_entries=2, make_room=make_room)
    assert store.for_refs([]) is None

    ref1 = make_png(color=(10, 80, 200), size=(32, 32))
    ref2 = make_png(color=(200, 80, 10), size=(32, 32))

    with patch("engines.cover_palette.active") as mock_active:
        mock_active.return_value.__enter__.return_value = FakeClassifier(available=False)
        pal1 = store.for_refs([ref1])
        assert pal1 is not None
        assert len(called_room) == 1
        assert called_room[0] == CLIP_NEED_BYTES

        pal1_cached = store.for_refs([ref1])
        assert pal1_cached is pal1
        assert len(called_room) == 1

        pal2 = store.for_refs([ref2])
        assert pal2 is not None
        assert len(called_room) == 2


def test_cover_hint_points_generation():
    page_bgr = np.full((64, 64, 3), 255, dtype=np.uint8)
    s_dark = Swatch((30.0, 128.0, 128.0), "#221100", 0.7, "dark brown")
    s_light = Swatch((160.0, 128.0, 128.0), "#c09030", 0.3, "pale gold")
    palette = CoverPalette(
        palette={"hair": "#221100"},
        swatches={"hair": (s_dark, s_light)},
        prompt="Test",
        source="test",
    )

    class FakeRegion:
        def __init__(self, mean_gray, frac=0.01, interior_point=(32, 32)):
            self.bbox = (0, 0, 64, 64)
            self.mean_gray = mean_gray
            self.frac = frac
            self.interior_point = interior_point

    class FakeSeg:
        def __init__(self, regions):
            self.regions = regions

        def interior_points(self, region):
            return []

    classifier = FakeClassifier(available=True, tags=[("hair", 0.9)])

    # 1. mean_gray 100, frac 0.01, interior_point (32, 32)
    seg1 = FakeSeg([FakeRegion(100.0)])
    with patch("engines.cover_hints.segment_regions", return_value=seg1):
        hints = cover_hint_points(page_bgr, classifier, palette)
        assert len(hints) == 1
        assert hints[0].rgb == (34, 17, 0)
        assert hints[0].label == "hair"
        assert hints[0].patch == 32

    # 2. mean_gray 0 gets the darkest swatch
    seg2 = FakeSeg([FakeRegion(0.0)])
    with patch("engines.cover_hints.segment_regions", return_value=seg2):
        hints0 = cover_hint_points(page_bgr, classifier, palette)
        assert len(hints0) == 1
        assert hints0[0].rgb == (34, 17, 0)
        assert swatch_for(0.0, "hair", (s_dark, s_light)) == s_dark

    # 3. mean_gray 250 (paper) returns None so no hint emitted
    assert swatch_for(250.0, "hair", (s_dark, s_light)) is None
    seg3 = FakeSeg([FakeRegion(250.0)])
    with patch("engines.cover_hints.segment_regions", return_value=seg3):
        hints250 = cover_hint_points(page_bgr, classifier, palette)
        assert hints250 == []


def test_prep_for_refine_and_restore_native_ink():
    page = np.full((100, 100, 3), 250, dtype=np.uint8)
    page[40:60, 40:60] = 120
    page[10:15, :] = 10

    draft = np.zeros((100, 100, 3), dtype=np.uint8)
    draft[:] = (20, 40, 220)

    prepped = prep_for_refine(draft, page, chroma=0.8, ink_gray=35, paper_gray=240)
    prepped_lab = cv2.cvtColor(prepped, cv2.COLOR_BGR2LAB)
    chroma = np.hypot(prepped_lab[..., 1].astype(float) - 128.0,
                      prepped_lab[..., 2].astype(float) - 128.0)

    # Ink line and paper chroma are neutralized
    assert np.all(chroma[10:15, :] <= 1.0)
    assert np.mean(chroma[:10, :]) <= 1.0
    # Toned patch keeps chroma
    assert np.mean(chroma[45:55, 45:55]) > 50.0

    restored = restore_native_ink(prepped, page)
    assert np.array_equal(restored[10:15, :], page[10:15, :])


def test_refine_workflow_clamps_and_sigmas(tmp_path):
    comfy = FakeComfyClient()
    page = make_png(color=(255, 255, 255), size=(64, 64))
    draft = make_png(color=(128, 128, 128), size=(64, 64))

    params_kv = Flux2KleinParams(draft_refine=True, steps=4, megapixels=1.5, kv_cache=True)
    provider = lambda img, prog, p, pal: (draft, {"engine": "mcv2enh", "stages": []})
    engine = Flux2KleinEngine(
        comfy,
        workflow_path=WORKFLOW_FILE,
        refine_workflow_path=REFINE_WORKFLOW_FILE,
        draft_providers={"mcv2enh": provider},
        artifacts_runs_dir=tmp_path,
    )

    meta, png = engine.run(page, params_kv, lambda d, t, l: None)

    assert meta["steps"] == 5
    assert meta["megapixels"] == 0.8
    assert meta["refine"]["from_step"] == 3
    assert meta["refine"]["kv_cache"] is True

    wf_kv = comfy.workflows[-1]
    assert wf_kv[NODE_MAIN]["inputs"]["image"] == "in_2.png"
    assert wf_kv[NODE_REF]["inputs"]["image"] == "in_1.png"
    assert wf_kv[NODE_SIGMA_SPLIT]["inputs"]["step"] == 3
    assert wf_kv[NODE_STEPS]["inputs"]["steps"] == 8
    assert wf_kv[NODE_KV_CACHE]["inputs"]["model"] == ["92:70", 0]
    assert wf_kv[NODE_CFG]["inputs"]["model"] == [NODE_KV_CACHE, 0]

    # Test refine with kv_cache=False rewiring to UNet loader
    params_nokv = Flux2KleinParams(draft_refine=True, steps=1, kv_cache=False)
    engine.run(page, params_nokv, lambda d, t, l: None)
    wf_nokv = comfy.workflows[-1]
    assert wf_nokv[NODE_SIGMA_SPLIT]["inputs"]["step"] == 3
    assert wf_nokv[NODE_CFG]["inputs"]["model"] == [NODE_UNET, 0]


def test_refine_workflow_fixed_5_steps_and_page_only_steps(tmp_path):
    comfy = FakeComfyClient()
    page = make_png(color=(255, 255, 255), size=(64, 64))
    draft = make_png(color=(128, 128, 128), size=(64, 64))
    provider = lambda img, prog, p, pal: (draft, {"engine": "mcv2enh", "stages": []})
    engine = Flux2KleinEngine(
        comfy,
        workflow_path=WORKFLOW_FILE,
        refine_workflow_path=REFINE_WORKFLOW_FILE,
        draft_providers={"mcv2enh": provider},
        artifacts_runs_dir=tmp_path,
    )

    # Refine run with steps=1: splits at step 3 with 8 scheduled steps
    meta1, _ = engine.run(page, Flux2KleinParams(draft_refine=True, steps=1), lambda d, t, l: None)
    wf_refine1 = comfy.workflows[-1]
    assert meta1["steps"] == 5
    assert meta1["refine"]["from_step"] == 3
    assert wf_refine1[NODE_SIGMA_SPLIT]["inputs"]["step"] == 3
    assert wf_refine1[NODE_STEPS]["inputs"]["steps"] == 8

    # Refine run with steps=4: splits at step 3 with 8 scheduled steps
    meta4, _ = engine.run(page, Flux2KleinParams(draft_refine=True, steps=4), lambda d, t, l: None)
    wf_refine4 = comfy.workflows[-1]
    assert meta4["steps"] == 5
    assert meta4["refine"]["from_step"] == 3
    assert wf_refine4[NODE_SIGMA_SPLIT]["inputs"]["step"] == 3
    assert wf_refine4[NODE_STEPS]["inputs"]["steps"] == 8

    # Page-only run with steps=1: still uses requested steps
    meta_p1, _ = engine.run(page, Flux2KleinParams(draft_refine=False, steps=1), lambda d, t, l: None)
    wf_p1 = comfy.workflows[-1]
    assert meta_p1["steps"] == 1
    assert "refine" not in meta_p1
    assert wf_p1[NODE_STEPS]["inputs"]["steps"] == 1
    assert NODE_SIGMA_SPLIT not in wf_p1

    # Page-only run with steps=4: still uses requested steps
    meta_p4, _ = engine.run(page, Flux2KleinParams(draft_refine=False, steps=4), lambda d, t, l: None)
    wf_p4 = comfy.workflows[-1]
    assert meta_p4["steps"] == 4
    assert "refine" not in meta_p4
    assert wf_p4[NODE_STEPS]["inputs"]["steps"] == 4
    assert NODE_SIGMA_SPLIT not in wf_p4


def test_draft_service_plain_and_guided(tmp_path):
    page = make_png(color=(255, 255, 255), size=(64, 64))

    class RecordingService:
        def __init__(self, name):
            self.name = name
            self.events = []
            self.last_params = None

        def park(self, device):
            self.events.append(f"park_{device}")

        def run(self, image_bytes, p, progress, stage_sink=None):
            self.events.append("run")
            self.last_params = p
            if stage_sink:
                bgr = np.full((64, 64, 3), 255, dtype=np.uint8)
                stage_sink("ffdnnet", bgr)
                stage_sink("mcv2_draft", bgr)
            return {"engine": self.name}, page

    mock_official = RecordingService("mcv2official")
    mock_enh = RecordingService("mcv2enh")
    rooms = []

    def make_room(bytes_needed):
        rooms.append(bytes_needed)
        return "room"

    service = DraftService(mock_official, mock_enh, make_room=make_room, runs_dir=tmp_path)

    # Plain draft
    p_plain = Flux2KleinParams(draft_refine=True, draft_source="mcv2official")
    _, meta_plain = service.plain_draft(page, lambda d, t, l: None, p_plain, palette=None)
    assert meta_plain["engine"] == "mcv2official"
    assert rooms == [VRAM_NEED_BYTES]
    assert mock_official.events == ["park_cuda", "run", "park_cpu"]

    # Guided draft with palette
    rooms.clear()
    mock_enh.events.clear()
    fake_hints = [HintPoint(0.5, 0.5, (10, 20, 30), 32, "hair")]
    palette = CoverPalette(
        palette={"hair": "#112233"},
        swatches={"hair": (Swatch((30.0, 128.0, 128.0), "#112233", 1.0, "dark"),)},
        prompt="Prompt", source="test",
    )
    p_guided = Flux2KleinParams(
        draft_refine=True, draft_source="mcv2enh", draft_style="shonen", chapter_id="chap1"
    )
    with patch("engines.draft_service.cover_hint_points", return_value=fake_hints):
        with patch("engines.clip_device.active"):
            _, meta_enh = service.guided_draft(page, lambda d, t, l: None, p_guided, palette=palette)
            assert meta_enh["engine"] == "mcv2enh"
            assert rooms == [DRAFT_NEED_BYTES]
            assert mock_enh.events == ["park_cuda", "run", "park_cpu"]
            assert mock_enh.last_params.quality == "draft"
            assert mock_enh.last_params.style == "shonen"
            assert mock_enh.last_params.chain is True
            assert mock_enh.last_params.hints is False
            assert mock_enh.last_params.ref_hints == fake_hints

    # Guided draft without palette (chapter_id without reset -> chain is True)
    rooms.clear()
    mock_enh.events.clear()
    p_chap = Flux2KleinParams(
        draft_refine=True, draft_source="mcv2enh", draft_style="shonen", chapter_id="chap1"
    )
    service.guided_draft(page, lambda d, t, l: None, p_chap, palette=None)
    assert rooms == [DRAFT_NEED_BYTES]
    assert mock_enh.events == ["park_cuda", "run", "park_cpu"]
    assert mock_enh.last_params.chain is True
    assert mock_enh.last_params.hints is True
    assert mock_enh.last_params.ref_hints is None

    # Guided draft: chapter_id + chain_reset -> chain is False
    mock_enh.events.clear()
    p_reset = Flux2KleinParams(
        draft_refine=True, draft_source="mcv2enh", draft_style="shonen",
        chapter_id="chap1", chain_reset=True
    )
    service.guided_draft(page, lambda d, t, l: None, p_reset, palette=None)
    assert mock_enh.last_params.chain is False

    # Guided draft: no chapter -> chain is False
    mock_enh.events.clear()
    p_no_chap = Flux2KleinParams(draft_refine=True, draft_source="mcv2enh", draft_style="shonen")
    service.guided_draft(page, lambda d, t, l: None, p_no_chap, palette=None)
    assert mock_enh.last_params.chain is False


def test_make_room_enough_memory_noop():
    comfy = FakeComfyClient()
    engine = Flux2KleinEngine(comfy, workflow_path=WORKFLOW_FILE)
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.empty_cache"):
            with patch("torch.cuda.mem_get_info", return_value=(3_000_000_000, 8_000_000_000)):
                note = engine.make_room(1_000_000_000)
                assert note is None
                assert comfy.unloaded is False


def test_make_room_never_reaches_need_notes_still_short():
    comfy = FakeComfyClient()
    engine = Flux2KleinEngine(comfy, workflow_path=WORKFLOW_FILE)
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.empty_cache"):
            with patch("torch.cuda.mem_get_info", return_value=(500_000_000, 8_000_000_000)):
                with patch("time.sleep"):
                    with patch("time.time", side_effect=[0.0, 0.0, 11.0, 11.0, 11.0]):
                        engine._tls.notes = []  # a run is live on this thread
                        note = engine.make_room(1_000_000_000)
                        assert note is not None
                        assert comfy.unloaded is True
                        assert "still short:" in note
                        assert note in engine._tls.notes


def test_cluster_and_sample_merge():
    s1 = _Sample("hair", 0.5, (60.0, 130.0, 130.0))
    s2 = _Sample("hair", 0.2, (62.0, 131.0, 129.0))
    s3 = _Sample("hair", 0.2, (180.0, 140.0, 140.0))
    s4 = _Sample("hair", 0.1, (20.0, 128.0, 128.0))
    s5 = _Sample("hair", 0.05, (100.0, 128.0, 128.0))

    swatches = _cluster([s1, s2, s3, s4, s5], "hair", max_swatches=3)
    assert len(swatches) == 3
    assert swatches[0].lab[0] < swatches[1].lab[0] < swatches[2].lab[0]

    swatches_fit = _cluster([s1, s2, s3], "hair", max_swatches=3)
    assert len(swatches_fit) == 2
    assert abs(sum(s.share for s in swatches_fit) - 1.0) < 1e-6


def test_palette_tone_keys():
    s_dark = Swatch((30.0, 128.0, 128.0), "#111111", 0.6, "dark")
    s_mid = Swatch((100.0, 128.0, 128.0), "#888888", 0.3, "mid")
    s_light = Swatch((180.0, 128.0, 128.0), "#eeeeee", 0.1, "light")

    pal = _palette({
        "hair": (s_dark, s_light),
        "clothing": (s_dark, s_mid, s_light),
    })

    assert pal["hair"] == "#111111"
    assert pal["hair_dark"] == "#111111"
    assert pal["hair_light"] == "#eeeeee"

    assert pal["clothing_primary"] == "#111111"
    assert pal["clothing_secondary"] == "#888888"
    assert pal["clothing_accent"] == "#eeeeee"
    assert pal["clothing_dark"] == "#111111"
    assert pal["clothing_light"] == "#eeeeee"


def test_prompt_hair_tone_descriptions():
    s_dark = Swatch((30.0, 128.0, 128.0), "#111111", 0.6, "black")
    s_mid = Swatch((100.0, 128.0, 128.0), "#888888", 0.3, "brown")
    s_light = Swatch((180.0, 128.0, 128.0), "#eeeeee", 0.1, "pale gold")

    p1 = _prompt({"hair": (s_dark,)})
    assert "black hair" in p1
    assert "dark-inked" not in p1

    p2 = _prompt({"hair": (s_dark, s_light)})
    assert "the black for dark-inked hair and the pale gold for lighter hair" in p2

    p3 = _prompt({"hair": (s_dark, s_mid, s_light)})
    assert "the black for dark-inked hair, the brown for mid-toned hair and the pale gold for lighter hair" in p3


def test_extract_cover_palette_cover_regions():
    cover = np.full((120, 120, 3), 255, dtype=np.uint8)
    cover[20:100, 20:100] = 0
    cover[24:96, 24:96] = (40, 100, 190)

    classifier = FakeClassifier(available=True, tags=[("clothing", 0.95)])
    pal = extract_cover_palette([cover], classifier)
    assert pal.source.startswith("cover regions")
    assert "clothing" in pal.swatches


def test_workflow_templates_shape():
    refine_wf = json.loads(REFINE_WORKFLOW_FILE.read_text(encoding="utf-8"))
    assert refine_wf["76"]["class_type"] == "LoadImage"
    assert refine_wf["81"]["class_type"] == "LoadImage"
    assert refine_wf["92:80"]["class_type"] == "ImageScaleToTotalPixels"
    assert refine_wf["92:80"]["inputs"]["image"] == ["76", 0]
    assert refine_wf["92:79:78"]["class_type"] == "VAEEncode"
    assert refine_wf["92:79:78"]["inputs"]["pixels"] == ["92:80", 0]
    assert refine_wf["92:64"]["class_type"] == "SamplerCustomAdvanced"
    assert refine_wf["92:64"]["inputs"]["latent_image"] == ["92:79:78", 0]
    assert refine_wf["92:85"]["class_type"] == "ImageScaleToTotalPixels"
    assert refine_wf["92:85"]["inputs"]["image"] == ["81", 0]
    assert refine_wf["92:84:78"]["class_type"] == "VAEEncode"
    assert refine_wf["92:84:78"]["inputs"]["pixels"] == ["92:85", 0]
    assert refine_wf["92:79:77"]["class_type"] == "ReferenceLatent"
    assert refine_wf["92:79:77"]["inputs"]["latent"] == ["92:84:78", 0]
    assert refine_wf["92:79:76"]["class_type"] == "ReferenceLatent"
    assert refine_wf["92:79:76"]["inputs"]["latent"] == ["92:84:78", 0]
    assert refine_wf["92:62"]["class_type"] == "Flux2Scheduler"
    assert refine_wf["92:87"]["class_type"] == "SplitSigmas"
    assert refine_wf["92:87"]["inputs"]["sigmas"] == ["92:62", 0]
    assert "step" in refine_wf["92:87"]["inputs"]
    assert "denoise" not in refine_wf["92:87"]["inputs"]
    assert refine_wf["92:64"]["inputs"]["sigmas"] == ["92:87", 1]

    plain_wf = json.loads(WORKFLOW_FILE.read_text(encoding="utf-8"))
    assert "81" not in plain_wf
    assert plain_wf["76"]["class_type"] == "LoadImage"
    assert plain_wf["92:80"]["class_type"] == "ImageScaleToTotalPixels"
    assert plain_wf["92:80"]["inputs"]["image"] == ["76", 0]
    assert plain_wf["92:79:78"]["class_type"] == "VAEEncode"
    assert plain_wf["92:79:78"]["inputs"]["pixels"] == ["92:80", 0]
    assert plain_wf["92:79:77"]["class_type"] == "ReferenceLatent"
    assert plain_wf["92:79:77"]["inputs"]["latent"] == ["92:79:78", 0]
    assert plain_wf["92:79:76"]["class_type"] == "ReferenceLatent"
    assert plain_wf["92:79:76"]["inputs"]["latent"] == ["92:79:78", 0]
    assert plain_wf["92:62"]["class_type"] == "Flux2Scheduler"
    assert plain_wf["92:64"]["class_type"] == "SamplerCustomAdvanced"
    assert plain_wf["92:64"]["inputs"]["sigmas"] == ["92:62", 0]
