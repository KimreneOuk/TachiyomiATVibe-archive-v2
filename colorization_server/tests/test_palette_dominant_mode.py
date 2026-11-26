"""Opt-in palette_mode='dominant': the original MCT2 median-cut swatches reach
the MCV2-enhanced draft as deterministic fixed-grid guidance dots, while the
legacy_v0 default stays isolated (no dominant group, no grid dots).
"""
import cv2
import numpy as np
import pytest
from unittest.mock import patch

from engines.cover_hints import PATCH, dominant_grid_points
from engines.cover_palette import (
    AuthorPaletteStore,
    CoverPalette,
    Swatch,
    _cluster,
    _dominant_samples,
    extract_cover_palette,
    extract_cover_palette_dominant,
    PALETTE_DOMINANT,
)
from engines.draft_service import DraftService
from engines.flux2_klein import Flux2KleinParams
from engines.mcv2_enhanced import HintPoint
from conftest import make_png

SIX_BGR = [(255, 0, 0), (0, 255, 0), (0, 0, 255),
           (0, 255, 255), (255, 0, 255), (255, 255, 0)]  # six far-apart hues


class FakeClassifier:
    def __init__(self, available=True, tags=()):
        self.available = available
        self._tags = list(tags)

    def classify(self, img, bboxes):
        if not self._tags:
            return []
        if len(self._tags) == 1 and len(bboxes) > 1:
            return self._tags * len(bboxes)
        return self._tags


class FakeCtx:
    def __init__(self, obj):
        self._obj = obj

    def __enter__(self):
        return self._obj

    def __exit__(self, *exc):
        return False


def _six_block_image():
    img = np.zeros((120, 180, 3), dtype=np.uint8)
    for i, color in enumerate(SIX_BGR):
        img[(i // 3) * 60:(i // 3 + 1) * 60, (i % 3) * 60:(i % 3 + 1) * 60] = color
    return img


def six_swatch_palette():
    samples = _dominant_samples([_six_block_image()])
    swatches = _cluster(samples, "dominant", 6)   # production order: L-sorted
    return CoverPalette(palette={}, swatches={"dominant": swatches},
                        prompt="", source="test")


def test_dominant_samples_match_upstream_algorithm():
    """_dominant_samples must compute exactly what the original MCT2
    /api/extract-palette body computes: same resize, quantizer, buckets."""
    img = _six_block_image()
    samples = _dominant_samples([img])
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    from PIL import Image
    small = Image.fromarray(rgb).resize((150, 150))
    quantized = small.quantize(colors=6, method=Image.Quantize.MEDIANCUT)
    counts = np.bincount(np.asarray(quantized).ravel(), minlength=6)
    entries = quantized.getpalette()[:18]
    total = float(counts.sum()) or 1.0
    ref = []
    for i in range(6):
        if counts[i] == 0:
            continue
        r, g, b = entries[3 * i:3 * i + 3]
        lab = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2LAB)[0, 0]
        ref.append((tuple(float(v) for v in lab), float(counts[i]) / total))
    assert len(samples) == len(ref)
    got = sorted((s.lab, round(s.frac, 9)) for s in samples)
    want = sorted((lab, round(frac, 9)) for lab, frac in ref)
    assert got == want


def test_dominant_variant_adds_dominant_and_legacy_stays_clean():
    cover = np.full((120, 120, 3), 255, dtype=np.uint8)
    cover[20:100, 20:100] = 0
    cover[24:96, 24:96] = (40, 100, 190)
    classifier = FakeClassifier(available=True, tags=[("clothing", 0.95)])
    legacy = extract_cover_palette([cover], classifier)
    assert "clothing" in legacy.swatches
    assert "dominant" not in legacy.swatches          # legacy_v0 isolation
    dom = extract_cover_palette_dominant([cover], classifier)
    assert dom.source.endswith("+ dominant colours")
    assert set(dom.swatches) == {"clothing", "dominant"}
    assert list(dom.swatches["clothing"]) == list(legacy.swatches["clothing"])


def test_grid_points_deterministic_and_placed():
    page = np.full((120, 180, 3), 128, dtype=np.uint8)   # mid gray: all cells kept
    palette = six_swatch_palette()
    pts = dominant_grid_points(page, palette)
    assert pts == dominant_grid_points(page, palette)     # deterministic
    assert len(pts) == 6
    assert all(p.label == "dominant" and p.patch == PATCH for p in pts)
    cols, rows = 3, 2
    for i, pt in enumerate(pts):
        row, col = divmod(i, cols)
        assert pt.x == pytest.approx((col + 0.5) / cols)
        assert pt.y == pytest.approx((row + 0.5) / rows)


def test_grid_skips_ink_paper_and_semantic_cells():
    page = np.full((120, 180, 3), 128, dtype=np.uint8)
    page[:60, :] = 255                                    # top grid row: paper
    page[60:104, 0:40] = 0                                # bottom-left ink square
    palette = six_swatch_palette()
    semantic = [HintPoint(0.5, 0.75, (1, 2, 3), PATCH, label="hair")]  # cell (1,1)
    pts = dominant_grid_points(page, palette, occupied_cells=semantic)
    assert [(int(p.x * 3), int(p.y * 2)) for p in pts] == [(2, 1)]
    assert pts[0].label == "dominant"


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
        return {"engine": self.name}, make_png(color=(128, 128, 128), size=(64, 64))


def test_guided_draft_grid_dots_only_in_dominant_mode(tmp_path):
    enh = RecordingService("mcv2enh")
    service = DraftService(RecordingService("mcv2official"), enh,
                           make_room=lambda need: "room", runs_dir=tmp_path)
    page = make_png(color=(128, 128, 128), size=(120, 120))
    palette = six_swatch_palette()
    fake_hints = [HintPoint(0.5, 0.75, (1, 2, 3), PATCH, label="hair")]  # cell (1,1)
    progress = lambda d, t, l: None

    with patch("engines.draft_service.cover_hint_points", return_value=fake_hints):
        with patch("engines.clip_device.active"):
            _, meta_legacy = service.guided_draft(
                page, progress, Flux2KleinParams(), palette=palette)
    assert enh.last_params.ref_hints == fake_hints          # legacy: no grid dots
    assert "dominant_hints" not in meta_legacy

    enh.events.clear()
    p_dom = Flux2KleinParams(palette_mode=PALETTE_DOMINANT)
    with patch("engines.draft_service.cover_hint_points", return_value=fake_hints):
        with patch("engines.clip_device.active"):
            _, meta_dom = service.guided_draft(page, progress, p_dom, palette=palette)
    combined = enh.last_params.ref_hints
    grid_dots = [pt for pt in combined if pt.label == "dominant"]
    assert len(grid_dots) == 5                              # cell (1,1) suppressed
    assert len(combined) == len(fake_hints) + 5
    assert meta_dom["dominant_hints"] == 5                  # count-only telemetry


def test_store_cache_separates_modes():
    store = AuthorPaletteStore(max_entries=4)
    cover = np.full((120, 120, 3), 255, dtype=np.uint8)
    cover[20:100, 20:100] = 0
    cover[24:96, 24:96] = (40, 100, 190)
    ok, buf = cv2.imencode(".png", cover)
    assert ok
    raw = buf.tobytes()
    fake = FakeClassifier(available=True, tags=[("clothing", 0.95)])
    with patch("engines.cover_palette.active", return_value=FakeCtx(fake)):
        legacy = store.for_refs([raw])
        dom = store.for_refs([raw], mode=PALETTE_DOMINANT)
        assert legacy is not None and dom is not None and legacy is not dom
        assert "dominant" not in legacy.swatches and "dominant" in dom.swatches
        assert dom is store.for_refs([raw], mode=PALETTE_DOMINANT)
        assert legacy is store.for_refs([raw])
    with pytest.raises(ValueError):
        store.for_refs([raw], mode="bogus")
