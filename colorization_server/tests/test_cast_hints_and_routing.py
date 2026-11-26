"""CPU-only tests for pipeline.cast.hints and pipeline.cast.router."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from engines.cover_palette import Swatch
from engines.mcv2_enhanced import HintPoint, _EnhColorizer
from pipeline import artifacts as v0_artifacts
from pipeline.cast.adapters import AdapterCapabilities, HardwareProfile
from pipeline.cast.bank import CharacterBank, CharacterProfile, CharacterRefCrop, CharacterSwatch
from pipeline.cast.hints import (
    DEFAULT_PATCH,
    UPDATABLE_HINT_FIELDS,
    VALID_HINT_SOURCES,
    HintDot,
    HintSet,
    apply_hint_edits,
    hint_set_fingerprint,
    to_mcv2_hint_points,
    v3_snapshot_provenance,
)
from pipeline.cast.router import (
    AnalyzedRegion,
    PageAnalysis,
    analyze_page,
    match_crop_to_bank,
    route_hints,
)
from pipeline.run_snapshot import (
    canonical_sha256,
    finalize_snapshot,
    hint_fingerprint,
    make_snapshot,
)


def _make_synthetic_page() -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    page = np.full((512, 512, 3), 255, dtype=np.uint8)
    boxes = {
        "sky": (24, 24, 210, 180),
        "hero_hair": (280, 40, 180, 150),
        "hero_skin": (290, 220, 150, 120),
        "rival_coat": (40, 260, 190, 190),
        "ambig_hair": (280, 365, 170, 115),
    }
    fills = {
        "sky": 215,
        "hero_hair": 115,
        "hero_skin": 205,
        "rival_coat": 145,
        "ambig_hair": 125,
    }
    for name, (x, y, w, h) in boxes.items():
        cv2.rectangle(page, (x, y), (x + w, y + h), (fills[name],) * 3, -1)
        cv2.rectangle(page, (x, y), (x + w, y + h), (0, 0, 0), 4)
    return page, boxes


def _unit(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    return (arr / float(np.linalg.norm(arr))).tolist()


class _BoxBasedClassifier:
    available = True

    def __init__(self, targets: dict[str, tuple[tuple[int, int, int, int], str, float]]):
        self._targets = targets

    def classify(self, page_bgr: np.ndarray, bboxes: list[tuple[int, int, int, int]]) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for bx, by, bw, bh in bboxes:
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            matched = ("unknown", 0.05)
            for _name, ((tx, ty, tw, th), lbl, conf) in self._targets.items():
                if tx <= cx <= tx + tw and ty <= cy <= ty + th:
                    matched = (lbl, conf)
                    break
            out.append(matched)
        return out


class _MockDetector:
    def __init__(self, detections: list[dict]):
        self._detections = detections

    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities:
        return AdapterCapabilities(
            adapter_id="mock_magiv2_detector",
            role="detector",
            supported_inputs=("page_rgb",),
            supported_outputs=("panel_boxes", "character_boxes", "text_boxes"),
            labels=("panel", "character", "text"),
            available=True,
            recommended_device="cpu",
            max_batch_size=4,
            metadata={"mock": True},
        )

    def detect(self, image: np.ndarray, *, context=None) -> list[dict]:
        return list(self._detections)


class _SpyEmbedder:
    def __init__(self, vectors: list[list[float]], *, available: bool = True):
        self._vectors = vectors
        self._available = available
        self.calls: list[int] = []

    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities:
        return AdapterCapabilities(
            adapter_id="mock_magiv2_embedder",
            role="embedder",
            supported_inputs=("pil_crop_rgb",),
            supported_outputs=("l2_embedding_4",),
            labels=(),
            available=self._available,
            unavailable_reason="" if self._available else "mock embedder unavailable",
            recommended_device="cpu",
            max_batch_size=8,
        )

    def embed(self, crops: list) -> np.ndarray:
        self.calls.append(len(crops))
        return np.asarray(self._vectors[: len(crops)], dtype=np.float32)


def _sample_bank() -> CharacterBank:
    hero = CharacterProfile(
        name="Akira",
        refs=2,
        swatches=[
            CharacterSwatch(rgb=(30, 45, 95), hex="#1e2d5f", weight=0.6, label="hair"),
            CharacterSwatch(rgb=(75, 110, 185), hex="#4b6eb9", weight=0.4, label="hair"),
            CharacterSwatch(rgb=(242, 208, 182), hex="#f2d0b6", weight=1.0, label="skin"),
        ],
        ref_crops=[
            CharacterRefCrop("", "aaa111", (10, 10, 80, 80), embedder_id="magiv2_crop_embedder", embedding=_unit([1.0, 0.0, 0.0, 0.0])),
            CharacterRefCrop("", "bbb222", (20, 15, 75, 75), embedder_id="magiv2_crop_embedder", embedding=_unit([0.98, 0.199, 0.0, 0.0])),
        ],
        locked=True,
    )
    rival = CharacterProfile(
        name="Kuro",
        refs=1,
        swatches=[
            CharacterSwatch(rgb=(150, 30, 45), hex="#961e2d", weight=0.7, label="clothing"),
            CharacterSwatch(rgb=(210, 80, 95), hex="#d2505f", weight=0.3, label="clothing"),
        ],
        ref_crops=[
            CharacterRefCrop("", "ccc333", (5, 5, 60, 60), embedder_id="magiv2_crop_embedder", embedding=_unit([0.0, 1.0, 0.0, 0.0])),
        ],
    )
    return CharacterBank(scope="chapter-21", characters=[hero, rival], embedder_id="magiv2_crop_embedder")


def test_v0_hintset_and_page_analysis_deserialize_cleanly():
    v0_pa = v0_artifacts.PageAnalysis(
        page_w=320,
        page_h=480,
        panels=[v0_artifacts.PanelBox(x=4, y=8, width=100, height=120)],
        detector="onnx",
    )
    pa = PageAnalysis.from_dict(json.loads(json.dumps(v0_pa.to_dict())))
    assert pa.page_w == 320 and pa.panels == [v0_artifacts.PanelBox(4, 8, 100, 120)]
    assert pa.needs_review is False and pa.unavailable == {}

    v0_hs = v0_artifacts.HintSet(
        page_w=100,
        page_h=100,
        source="clip",
        points=[v0_artifacts.HintDot(x=0.25, y=0.5, rgb=(10, 20, 30), patch=16, label="hair")],
    )
    hs = HintSet.from_dict(json.loads(json.dumps(v0_hs.to_dict())))
    assert len(hs.points) == 1 and hs.points[0].source == "auto" and hs.revision == 1
    assert DEFAULT_PATCH == 32
    assert VALID_HINT_SOURCES == ("auto", "user_edited", "user_added", "character_card")
    assert "mask_ref" in UPDATABLE_HINT_FIELDS


def test_hintdot_validation_clamps_and_duplicate_id_disambiguation():
    with pytest.raises(ValueError, match="finite"):
        HintDot(x=float("nan"), y=0.5, rgb=(1, 2, 3), patch=32)
    with pytest.raises(ValueError, match="invalid hint source"):
        HintDot(x=0.5, y=0.5, rgb=(1, 2, 3), patch=32, source="magic")

    d1 = HintDot(x=1.7, y=-0.2, rgb=(300, -5, 13), patch=0)
    d2 = HintDot(x=1.7, y=-0.2, rgb=(300, -5, 13), patch=0)
    hs = HintSet(page_w=100, page_h=100, points=[d1, d2])
    assert hs.points[0].hint_id != hs.points[1].hint_id

    mcv2_pts, _ = to_mcv2_hint_points(hs)
    assert (mcv2_pts[0].x, mcv2_pts[0].y) == (1.0, 0.0)
    assert mcv2_pts[0].rgb == (255, 0, 13)
    assert mcv2_pts[0].patch == 1


def test_apply_hint_edits_contract_parity():
    dot = HintDot(x=0.25, y=0.5, rgb=(180, 40, 40), patch=32, label="hair", region_id="reg_1")
    hs = HintSet(page_w=1200, page_h=800, points=[dot], source="auto", revision=1, bank_scope="ch21")

    noop = apply_hint_edits(hs)
    assert noop.revision == 1 and noop.source == "auto"

    comb = apply_hint_edits(
        hs,
        disable_ids=[dot.hint_id],
        updates=[{"hint_id": dot.hint_id, "x": 0.9}],
    )
    assert comb.revision == 2
    assert comb.source == "mixed"
    assert comb.points[0].enabled is False
    assert comb.points[0].locked is True
    assert comb.points[0].x == 0.9
    assert comb.points[0].provenance["edited_from_source"] == "auto"

    added = apply_hint_edits(
        hs,
        updates=[{"key": dot.hint_id, "patch": {"locked": False, "source": "auto"}}],
        additions=[{"x": 0.1, "y": 0.2, "rgb": [50, 60, 70], "hint_id": ""}],
    )
    assert added.points[0].source == "auto"
    assert added.points[0].locked is False
    assert added.points[1].hint_id.startswith("hint_")
    assert added.points[1].source == "user_added"
    assert added.source == "mixed"


def test_mcv2_hintpoint_masks_fingerprint_and_seed0_provenance():
    mask_u8 = np.zeros((64, 64), dtype=np.uint8)
    mask_u8[8:40, 12:48] = 255
    masks = {"mask_r1": mask_u8}

    dot = HintDot(
        x=0.5,
        y=0.35,
        rgb=(30, 45, 95),
        patch=32,
        label="hair",
        source="character_card",
        confidence=0.94,
        character_id="char_abc123",
        region_id="r1",
        mask_ref="mask_r1",
        provenance={"character_name": "Akira"},
    )
    hs = HintSet(page_w=64, page_h=64, points=[dot], source="character_bank", bank_scope="ch21")

    mcv2_pts, prov = to_mcv2_hint_points(hs, masks)
    assert len(mcv2_pts) == 1 and isinstance(mcv2_pts[0], HintPoint)
    assert np.array_equal(mcv2_pts[0].mask, mask_u8)
    assert prov[0]["character_id"] == "char_abc123"

    legacy_inline = [HintPoint(x=0.5, y=0.35, rgb=(30, 45, 95), patch=32, label="hair", mask=mask_u8.copy())]
    fp_base = hint_set_fingerprint(hs, masks)
    assert fp_base == hint_fingerprint(legacy_inline)

    hs_locked = apply_hint_edits(hs, updates=[{"hint_id": dot.hint_id, "locked": True}])
    assert hint_set_fingerprint(hs_locked, masks) == fp_base

    hs_recolored = apply_hint_edits(hs, updates=[{"hint_id": dot.hint_id, "rgb": (200, 40, 40)}])
    assert hs_recolored.points[0].hint_id == dot.hint_id
    assert hint_set_fingerprint(hs_recolored, masks) != fp_base

    with pytest.raises(KeyError, match="mask_ref 'mask_r1' missing"):
        to_mcv2_hint_points(hs, {})

    lineart = np.full((64, 64, 3), 210, dtype=np.uint8)
    cv2.rectangle(lineart, (0, 0), (63, 63), (0, 0, 0), 2)
    hint_arr, mask_arr = _EnhColorizer._build_hint_arrays(64, 64, 64, mcv2_pts, lineart_rgb=lineart)
    assert hint_arr.shape[:2] == mask_arr.shape[:2]
    assert int((mask_arr > 0).sum()) > 0
    assert int(mask_arr[45:60, 15:45].sum()) == 0

    snap = make_snapshot(run_id="r0", pipeline="pipeline_v3", submitted={"seed": 0}, image_bytes=b"p", ref_bytes=[])
    v3_meta = v3_snapshot_provenance(hint_set=hs, bank=_sample_bank(), masks=masks)
    final_snap = finalize_snapshot(
        snap,
        meta={"seed": 0, "draft": {"hints_fingerprint": v3_meta["hints_fingerprint"]}, "v3": v3_meta},
        terminal_status="done",
    )
    assert final_snap["seed"] == 0
    assert final_snap["fingerprints"]["hints"] == fp_base


def test_sparse_auto_hints_never_silently_disabled_and_cover_swatch_supported():
    sparse_pa = PageAnalysis(
        page_w=400,
        page_h=400,
        regions=[
            AnalyzedRegion(
                region_id="reg_sparse_1",
                bbox=(10, 10, 20, 20),
                label="sky",
                confidence=0.85,
                mean_gray=210.0,
                frac=0.0025,
                interior_point=(20, 20),
                uncertain=False,
            )
        ],
    )
    cover_swatches = {
        "sky": (Swatch(lab=(180.0, 120.0, 100.0), hex="#78b4eb", share=1.0, name="pale blue"),)
    }
    hs = route_hints(sparse_pa, bank=None, fallback_palette=cover_swatches)
    assert len(hs.points) == 1
    assert hs.points[0].rgb == (0x78, 0xB4, 0xEB)
    assert hs.points[0].source == "auto"
    assert hs.source == "auto_fallback"


def test_no_ref_and_unavailable_detector_with_fallback_behavior():
    page, boxes = _make_synthetic_page()
    analysis, masks = analyze_page(page, bank=None, classifier=None, detector=None)

    assert "character_detector" in analysis.unavailable
    assert "region_classifier" in analysis.unavailable
    assert analysis.needs_review is True
    assert len(analysis.regions) >= 4
    assert len(analysis.uncertain_region_ids) == len(analysis.regions)

    hint_set = route_hints(analysis, bank=None, masks=masks)
    assert hint_set.points == []
    assert hint_set.source == "auto_empty"
    assert to_mcv2_hint_points(hint_set, masks) == ([], [])

    # With bank + unavailable detector: character regions flagged uncertain, sky still auto-routed
    bank = _sample_bank()
    clf = _BoxBasedClassifier({
        "sky": (boxes["sky"], "sky", 0.92),
        "hero_hair": (boxes["hero_hair"], "hair", 0.90),
    })
    pa_no_det, masks_no_det = analyze_page(page, bank=bank, classifier=clf, detector=None)
    assert "character_detector" in pa_no_det.unavailable
    hair_reg = next(r for r in pa_no_det.regions if r.label == "hair")
    assert hair_reg.uncertain is True
    assert "character_detector_unavailable" in hair_reg.uncertainty_reasons
    sky_hs = route_hints(pa_no_det, bank=bank, fallback_palette={"sky": [(100, 160, 220)]}, masks=masks_no_det)
    assert sky_hs.points and all(p.label == "sky" for p in sky_hs.points)

    # Large region generates multiple interior points from Segmentation.interior_points
    assert any(len(r.extra_points) >= 1 for r in pa_no_det.regions if r.label == "sky")
    assert len(sky_hs.points) > 1


def test_low_confidence_ambiguous_cast_and_locked_edit_persistence_across_bank_updates():
    page, boxes = _make_synthetic_page()
    bank = _sample_bank()
    hero_id = bank.characters[0].character_id
    rival_id = bank.characters[1].character_id

    clf = _BoxBasedClassifier({
        "sky": (boxes["sky"], "sky", 0.95),
        "hero_hair": (boxes["hero_hair"], "hair", 0.93),
        "hero_skin": (boxes["hero_skin"], "skin", 0.91),
        "rival_coat": (boxes["rival_coat"], "clothing", 0.89),
        "ambig_hair": (boxes["ambig_hair"], "hair", 0.15),
    })
    det = _MockDetector([
        {"label": "character", "bbox": (270, 30, 200, 320)},
        {"label": "character", "bbox": (30, 250, 210, 210)},
    ])
    emb = _SpyEmbedder([
        _unit([0.99, 0.1, 0.0, 0.0]),
        _unit([0.05, 0.998, 0.0, 0.0]),
    ])

    analysis, masks = analyze_page(page, bank=bank, classifier=clf, detector=det, embedder=emb)
    assert emb.calls == [2]

    fallback = {"sky": [(110, 170, 230)]}
    hint_set = route_hints(analysis, bank=bank, fallback_palette=fallback, masks=masks)
    char_dots = [p for p in hint_set.points if p.source == "character_card"]
    assert {p.character_id for p in char_dots} == {hero_id, rival_id}

    hero_hair_dot = next(p for p in char_dots if p.label == "hair")
    edited = apply_hint_edits(
        hint_set,
        updates=[{"hint_id": hero_hair_dot.hint_id, "rgb": (250, 220, 60)}],
        additions=[{"x": 0.15, "y": 0.15, "rgb": (240, 245, 255), "patch": 16, "label": "sky"}],
    )

    bank.upsert_card(CharacterProfile(
        name="Kuro",
        character_id=rival_id,
        refs=2,
        swatches=[CharacterSwatch(rgb=(25, 160, 90), hex="#19a05a", weight=1.0, label="clothing")],
        ref_crops=bank.get(rival_id).ref_crops,
    ))
    rerouted = route_hints(analysis, bank=bank, fallback_palette=fallback, existing_hints=edited, masks=masks)

    preserved_hair = [p for p in rerouted.points if p.region_id == hero_hair_dot.region_id]
    assert len(preserved_hair) == 1
    assert preserved_hair[0].rgb == (250, 220, 60)
    assert preserved_hair[0].locked is True
    assert any(p.source == "user_added" and p.rgb == (240, 245, 255) for p in rerouted.points)

    kuro_coat = [p for p in rerouted.points if p.character_id == rival_id and p.label == "clothing"]
    assert kuro_coat and all(p.rgb == (25, 160, 90) for p in kuro_coat)

    tie_bank = CharacterBank(
        scope="ch-tie",
        characters=[
            CharacterProfile("A", ref_crops=[CharacterRefCrop("", "a", (0, 0, 1, 1), embedding=_unit([1.0, 0.0]))]),
            CharacterProfile("B", ref_crops=[CharacterRefCrop("", "b", (0, 0, 1, 1), embedding=_unit([0.99, 0.141]))]),
        ],
    )
    m = match_crop_to_bank(_unit([0.997, 0.075]), tie_bank, min_confidence=0.80, ambiguity_margin=0.05)
    assert m.character_id is None and m.ambiguous is True and m.reason == "ambiguous_character_match"


def test_route_relabelled_region_keeps_marked_auto_without_masks():
    # Re-analysis assigns a new region id AND a different label to the same
    # area. Without masks, bbox overlap is not membership: the locked dot is
    # kept, the auto hint is RETAINED and explicitly marked — no suppression.
    analysis_v1 = PageAnalysis(page_w=512, page_h=512, regions=[_region(
        "reg_a", (100, 100, 200, 100), "hair", (200, 150))])
    analysis_v2 = PageAnalysis(page_w=512, page_h=512, regions=[_region(
        "reg_b", (100, 100, 200, 100), "clothing", (200, 150))])

    first = route_hints(analysis_v1, None, fallback_palette={"hair": [(40, 30, 20)]})
    assert first.points and first.points[0].region_id == "reg_a"
    locked = apply_hint_edits(first, updates=[
        {"hint_id": first.points[0].hint_id, "patch": {"rgb": [10, 20, 30]}}])

    rerouted = route_hints(analysis_v2, None,
                           fallback_palette={"clothing": [(90, 60, 30)]},
                           existing_hints=locked)
    locked_dots = [p for p in rerouted.points if p.source == "user_edited"]
    assert len(locked_dots) == 1 and locked_dots[0].rgb == (10, 20, 30)
    kept = next(p for p in rerouted.points if p.source == "auto")
    assert kept.region_id == "reg_b"
    assert "spatial_reconciliation" in kept.provenance, \
        "bbox overlap without masks is retained and marked, never suppressed"


def test_route_split_without_masks_retains_marked_auto():
    analysis_v1 = PageAnalysis(page_w=512, page_h=512, regions=[_region(
        "reg_a", (100, 100, 200, 100), "hair", (200, 150))])
    first = route_hints(analysis_v1, None, fallback_palette={"hair": [(40, 30, 20)]})
    locked = apply_hint_edits(first, updates=[
        {"hint_id": first.points[0].hint_id, "patch": {"rgb": [10, 20, 30]}}])

    split = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_s1", (100, 100, 200, 100), "hair", (200, 150)),
        _region("reg_s2", (100, 210, 200, 80), "hair", (200, 250)),
    ])
    rerouted = route_hints(split, None, fallback_palette={"hair": [(40, 30, 20)]},
                           existing_hints=locked)
    auto = {p.region_id: p for p in rerouted.points if p.source == "auto"}
    assert set(auto) == {"reg_s1", "reg_s2"}, "no suppression without mask evidence"
    assert "spatial_reconciliation" in auto["reg_s1"].provenance
    assert "spatial_reconciliation" not in auto["reg_s2"].provenance  # no overlap with the dot
    locked = [p for p in rerouted.points if p.source == "user_edited"]
    assert len(locked) == 1


def _region(region_id, bbox, label, point, mask_ref=None):
    return AnalyzedRegion(region_id=region_id, bbox=bbox, label=label, confidence=0.9,
                          mean_gray=115.0, frac=0.01, interior_point=point,
                          mask_ref=mask_ref or f"mask_{region_id}")


def _locked_dot(region_id="reg_a"):
    return HintSet(page_w=512, page_h=512, points=[HintDot(
        x=200 / 512, y=150 / 512, rgb=(10, 20, 30),
        source="user_edited", locked=True, region_id=region_id)])


def _full_mask(shape_at_point=0):
    m = np.zeros((512, 512), dtype=np.uint8)
    m[100:200, 100:300] = 1 if shape_at_point else 0
    return m


PALETTES = {"hair": [(40, 30, 20)], "clothing": [(90, 60, 30)]}


def test_route_nested_boxes_without_masks_are_marked_not_suppressed():
    # Dot point (200,150) sits inside BOTH bboxes and no masks exist:
    # ambiguous evidence must suppress nothing and mark the kept auto hints.
    analysis = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("outer", (50, 50, 400, 300), "clothing", (250, 200)),
        _region("inner", (100, 100, 200, 100), "hair", (200, 150)),
    ])
    rerouted = route_hints(analysis, None, fallback_palette=PALETTES,
                           existing_hints=_locked_dot())
    by_region = {p.region_id: p for p in rerouted.points if p.source == "auto"}
    assert set(by_region) == {"outer", "inner"}, "ambiguous boxes keep their auto hints"
    for dot in by_region.values():
        assert "spatial_reconciliation" in dot.provenance
    locked = [p for p in rerouted.points if p.source == "user_edited"]
    assert len(locked) == 1 and locked[0].rgb == (10, 20, 30)


def test_route_mask_membership_resolves_bbox_overlap():
    # Both bboxes contain the point, but masks say the pixel belongs to A:
    # A suppressed, B keeps a clean auto hint with no uncertainty mark.
    analysis = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_a", (100, 100, 200, 100), "hair", (200, 150)),
        _region("reg_b", (150, 120, 100, 60), "clothing", (200, 150)),
    ])
    masks = {"mask_reg_a": _full_mask(shape_at_point=1),
             "mask_reg_b": np.zeros((512, 512), dtype=np.uint8)}
    masks["mask_reg_b"][120:140, 150:250] = 1  # shape away from the dot point

    rerouted = route_hints(analysis, None, fallback_palette=PALETTES,
                           existing_hints=_locked_dot(region_id="reg_a"), masks=masks)
    kept_auto = {p.region_id for p in rerouted.points if p.source == "auto"}
    assert "reg_a" not in kept_auto, "pixel-true membership suppresses the owning region"
    assert "reg_b" in kept_auto
    kept = next(p for p in rerouted.points if p.region_id == "reg_b")
    assert kept.source == "auto" and "spatial_reconciliation" not in kept.provenance


def test_route_split_with_masks_uses_pixel_evidence():
    v1 = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_a", (100, 100, 200, 100), "hair", (200, 150))])
    first = route_hints(v1, None, fallback_palette={"hair": [(40, 30, 20)]},
                        existing_hints=None)
    locked = apply_hint_edits(first, updates=[
        {"hint_id": first.points[0].hint_id, "patch": {"rgb": [10, 20, 30]}}])

    split = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_s1", (100, 100, 200, 100), "hair", (200, 150)),
        _region("reg_s2", (150, 120, 100, 60), "hair", (200, 150)),
    ])
    masks = {"mask_reg_s1": _full_mask(shape_at_point=1),
             "mask_reg_s2": np.zeros((512, 512), dtype=np.uint8)}
    masks["mask_reg_s2"][120:140, 150:250] = 1

    rerouted = route_hints(split, None, fallback_palette={"hair": [(40, 30, 20)]},
                           existing_hints=locked, masks=masks)
    kept_auto = {p.region_id for p in rerouted.points if p.source == "auto"}
    assert "reg_s1" not in kept_auto and "reg_s2" in kept_auto
    rebound = next(p for p in rerouted.points if p.source == "user_edited")
    assert rebound.region_id == "reg_s1" and rebound.mask_ref == "mask_reg_s1", \
        "preserved dot rebinds to the current region on unique pixel evidence"


def test_route_merge_with_masks_suppresses_merged_region():
    merged = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_m", (60, 60, 380, 320), "hair", (200, 150))])
    masks = {"mask_reg_m": _full_mask(shape_at_point=1)}
    rerouted = route_hints(merged, None, fallback_palette={"hair": [(40, 30, 20)]},
                           existing_hints=_locked_dot(), masks=masks)
    assert [p.source for p in rerouted.points] == ["user_edited"]


def test_route_region_id_reuse_never_suppresses_without_membership():
    # The reused id "reg_x" now labels a far region; without masks nothing is
    # suppressed (bbox overlap is retained + marked), and with masks pixel
    # evidence decides against the id.
    far = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_c", (100, 100, 200, 100), "hair", (200, 150)),
        _region("reg_x", (400, 400, 80, 80), "clothing", (440, 440)),
    ])
    rerouted = route_hints(far, None, fallback_palette=PALETTES,
                           existing_hints=_locked_dot(region_id="reg_x"))
    auto = {p.region_id: p for p in rerouted.points if p.source == "auto"}
    assert set(auto) == {"reg_c", "reg_x"}, "no suppression without mask evidence"
    assert "spatial_reconciliation" in auto["reg_c"].provenance
    assert "spatial_reconciliation" not in auto["reg_x"].provenance

    overlap = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_a", (100, 100, 200, 100), "hair", (200, 150)),
        _region("reg_x", (150, 120, 100, 60), "clothing", (200, 150)),
    ])
    masks = {"mask_reg_a": _full_mask(shape_at_point=1),
             "mask_reg_x": np.zeros((512, 512), dtype=np.uint8)}
    masks["mask_reg_x"][120:140, 150:250] = 1
    rerouted = route_hints(overlap, None, fallback_palette=PALETTES,
                           existing_hints=_locked_dot(region_id="reg_x"), masks=masks)
    kept_auto = {p.region_id for p in rerouted.points if p.source == "auto"}
    assert "reg_x" in kept_auto, "id match alone never suppresses against pixel evidence"
    assert "reg_a" not in kept_auto, "pixel-true owner is suppressed"
    rebound = next(p for p in rerouted.points if p.source == "user_edited")
    assert rebound.region_id == "reg_a" and rebound.mask_ref == "mask_reg_a"


def test_route_edge_coords_clamp_like_mcv2():
    # x=1.0, y=1.0 maps to pixel (511, 511) — int(x*w) clamped to w-1 —
    # matching the MCV2 hint conversion convention.
    corner = PageAnalysis(page_w=512, page_h=512, regions=[
        _region("reg_edge", (400, 400, 112, 112), "hair", (450, 450))])
    dot = HintSet(page_w=512, page_h=512, points=[HintDot(
        x=1.0, y=1.0, rgb=(10, 20, 30), source="user_edited", locked=True,
        region_id="reg_edge")])

    hit = {"mask_reg_edge": np.zeros((512, 512), dtype=np.uint8)}
    hit["mask_reg_edge"][511, 511] = 1
    rerouted = route_hints(corner, None, fallback_palette={"hair": [(40, 30, 20)]},
                           existing_hints=dot, masks=hit)
    assert [p.source for p in rerouted.points] == ["user_edited"]
    assert rerouted.points[0].mask_ref == "mask_reg_edge"

    miss = {"mask_reg_edge": np.zeros((512, 512), dtype=np.uint8)}
    stale_dot = HintSet(page_w=512, page_h=512, points=[HintDot(
        x=1.0, y=1.0, rgb=(10, 20, 30), source="user_edited", locked=True,
        region_id="reg_edge", mask_ref="mask_reg_gone")])
    rerouted = route_hints(corner, None, fallback_palette={"hair": [(40, 30, 20)]},
                           existing_hints=stale_dot, masks=miss)
    assert any(p.source == "auto" for p in rerouted.points)
    kept_dot = next(p for p in rerouted.points if p.source == "user_edited")
    assert kept_dot.mask_ref == "mask_reg_gone"
    assert "mask_unresolved" in kept_dot.provenance
