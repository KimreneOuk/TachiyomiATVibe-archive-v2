"""Test for diagnostic sinks in cover_hint_points and extract_cover_palette."""
from unittest.mock import patch
import cv2
import numpy as np

from engines.cover_hints import cover_hint_points
from engines.cover_palette import (
    AuthorPaletteStore,
    CoverPalette,
    Swatch,
    extract_cover_palette,
)
from engines.image_codec import encode_png_bgr


class FakeClassifier:
    def __init__(self, available=True, tags=None):
        self.available = available
        self.tags = tags or []
        self.call_count = 0

    def classify(self, img, bboxes):
        self.call_count += 1
        if not self.tags:
            return []
        if len(self.tags) == 1 and len(bboxes) > 1:
            return self.tags * len(bboxes)
        return self.tags


def test_cover_hint_points_diagnostic_sink():
    page_bgr = np.full((64, 64, 3), 255, dtype=np.uint8)
    s_dark = Swatch((30.0, 128.0, 128.0), "#221100", 0.7, "dark brown")
    palette = CoverPalette(
        palette={"hair": "#221100"},
        swatches={"hair": (s_dark,)},
        prompt="Test",
        source="test",
    )

    class FakeRegion:
        def __init__(self):
            self.bbox = (0, 0, 64, 64)
            self.mean_gray = 100.0
            self.frac = 0.01
            self.interior_point = (32, 32)

    class FakeSeg:
        def __init__(self):
            self.regions = [FakeRegion()]

        def interior_points(self, region):
            return []

    classifier = FakeClassifier(available=True, tags=[("hair", 0.9)])

    diag_stages = []
    with patch("engines.cover_hints.segment_regions", return_value=FakeSeg()):
        hints = cover_hint_points(
            page_bgr,
            classifier,
            palette,
            diagnostic_sink=lambda label, img: diag_stages.append((label, img.shape)),
        )
        assert len(hints) == 1
        assert [label for label, _ in diag_stages] == ["region_boxes", "hint_dots"]
        # Both images match page_bgr resolution
        assert diag_stages[0][1] == (64, 64, 3)
        assert diag_stages[1][1] == (64, 64, 3)


def test_extract_cover_palette_reference_diagnostics_and_cache():
    cover = np.full((120, 120, 3), 255, dtype=np.uint8)
    cover[20:100, 20:100] = 0
    cover[24:96, 24:96] = (40, 100, 190)
    raw_png = encode_png_bgr(cover)

    classifier = FakeClassifier(available=True, tags=[("clothing", 0.95)])

    # 1. Extraction generates ref_region_boxes diagnostic stage
    pal = extract_cover_palette([cover], classifier)
    assert pal.source.startswith("cover regions")
    assert "clothing" in pal.swatches
    assert len(pal.diagnostics) == 1
    label, png_bytes = pal.diagnostics[0]
    assert label == "ref_region_boxes"
    decoded = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (120, 120, 3)

    # 2. AuthorPaletteStore caches diagnostics and preserves per-run analysis without re-running CLIP
    store = AuthorPaletteStore(max_entries=4)
    with patch("engines.cover_palette.active") as mock_active:
        mock_active.return_value.__enter__.return_value = classifier
        p1 = store.for_refs([raw_png])
        assert p1 is not None
        assert len(p1.diagnostics) == 1
        assert p1.diagnostics[0][0] == "ref_region_boxes"
        initial_count = classifier.call_count

        # Second lookup with same bytes hits cache
        p2 = store.for_refs([raw_png])
        assert p2 is p1
        assert classifier.call_count == initial_count  # No re-classification
        assert p2.diagnostics == p1.diagnostics

    # 3. CLIP unavailable fallback returns empty diagnostics without fabricating data
    classifier_unavail = FakeClassifier(available=False)
    pal_fallback = extract_cover_palette([cover], classifier_unavail)
    assert "dominant colours" in pal_fallback.source
    assert pal_fallback.diagnostics == ()
