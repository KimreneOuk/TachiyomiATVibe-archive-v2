"""Panel pipeline geometry + stitch: fake detector and fake per-panel
generation, real bleed/merge/feather math (cv2 required)."""
import cv2
import numpy as np

from conftest import make_png

from engines.flux2_klein import Flux2KleinParams
from pipeline.panel_pipeline import (
    NoPanelsDetected,
    _bleed_expand,
    _merge_boxes,
    run_panel_pipeline,
)

PAGE_W, PAGE_H = 200, 400
PAGE = make_png(color=(255, 255, 255), size=(PAGE_W, PAGE_H))
PANELS = [(10, 10, 80, 60), (10, 120, 180, 100)]


class FakePanelEngine:
    """Duck-typed Flux2KleinEngine: real pipeline code, canned generation."""

    def __init__(self, boxes):
        self._boxes = boxes
        self._panel_upscaler = None
        self.generations = []

        def detect(image_bytes):
            return {"panels": [{"x": x, "y": y, "width": w, "height": h}
                               for x, y, w, h in boxes]}

        self._panel_detector = detect

    def _generate(self, image_bytes, p, progress, *, init_png=None,
                  sink=None, wf_hashes=None, run_seeds=None):
        self.generations.append(image_bytes)
        return make_png(color=(200, 40, 20), size=(160, 120))

    def _meta(self, p, ref_count, chained, t0):
        return {"engine": p.engine, "refs": ref_count, "chained": chained}


def noop(*_a, **_k):
    pass


def test_detect_generate_stitch():
    eng = FakePanelEngine(PANELS)
    png, meta = run_panel_pipeline(eng, PAGE, None, Flux2KleinParams(), noop)
    assert meta["panel_mode"] is True and meta["panels"] == 2
    assert len(eng.generations) == 2
    page = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert page.shape[:2] == (PAGE_H, PAGE_W)
    # a panel interior must carry the fake generation color, not the page's
    x, y, w, h = PANELS[0]
    interior = page[y + 30:y + 40, x + 30:x + 40]
    assert interior[..., 0].mean() < 100  # blue channel dominant -> recolored


def test_no_panels_is_a_clear_error():
    eng = FakePanelEngine([])
    try:
        run_panel_pipeline(eng, PAGE, None, Flux2KleinParams(), noop)
        raise AssertionError("expected NoPanelsDetected for zero panels")
    except NoPanelsDetected as exc:
        assert "no panels" in str(exc)


def test_iou_duplicates_merge():
    a, b = (10, 10, 100, 100), (15, 12, 100, 100)  # IoU ~0.81
    assert _merge_boxes([a, b]) == [(10, 10, 105, 102)]


def test_containment_merges_into_parent():
    parent, child = (10, 10, 100, 100), (20, 20, 30, 30)
    assert _merge_boxes([parent, child]) == [(10, 10, 100, 100)]


def test_distinct_boxes_survive():
    assert len(_merge_boxes(list(PANELS))) == 2


def test_bleed_expand_clamps_to_page():
    (x0, y0, w, h), = _bleed_expand([(0, 0, 100, 100)], PAGE_W, PAGE_H)
    assert (x0, y0) == (0, 0)
    (x0, y0, w, h), = _bleed_expand([(180, 380, 20, 20)], PAGE_W, PAGE_H)
    assert (x0 + w, y0 + h) == (PAGE_W, PAGE_H)  # bleed clipped at the edge
