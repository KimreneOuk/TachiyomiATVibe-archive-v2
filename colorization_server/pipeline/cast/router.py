"""CPU/mockable page analysis & cast-aware canonical hint routing (Phase 4 / pipeline_v3).

- Uses pure CPU OpenCV region segmentation (``core.region_segmenter``) + injected/mockable adapters.
- Never downloads or loads model weights during analysis unless explicitly injected.
- Reports missing local full MAGIv2 detector honestly via ``PageAnalysis.unavailable``.
- Matches character crops against ``CharacterBank`` with confidence + ambiguity margins.
- Routes ``CharacterBank`` swatches + fallback auto-hints into editable ``HintSet`` while
  flagging uncertain regions, never silently suppressing sparse hints, and preserving
  locked / user-edited hints across re-analysis or reference updates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

# Ensure vendored ColorComic root (`core.*`) is on sys.path via `engines/__init__.py`.
import engines as _engines  # noqa: F401
from core.color_director import hex_to_bgr
from core.region_segmenter import Segmentation, segment_regions
from engines.cover_hints import DARK_GRAY, LARGE_REGION, PAPER_GRAY, PATCH
from engines.cover_palette import TONED_LABELS
from pipeline.artifacts import PanelBox
from pipeline.run_snapshot import canonical_sha256

from .adapters import (
    AdapterCapabilities,
    CachedMagiv2DetectorAdapter,
    CachedMagiv2EmbedderAdapter,
    RegionClassifierBridge,
    validate_finite_float,
)
from .bank import CharacterBank, CharacterSwatch
from .hints import HintDot, HintSet


CHARACTER_LABELS = ("hair", "skin", "clothing")
_DETECTOR_CHAR_LABELS = ("character", "face", "body", None)


@dataclass
class AnalyzedRegion:
    region_id: str
    bbox: tuple[int, int, int, int]
    label: str
    confidence: float
    mean_gray: float
    frac: float
    interior_point: tuple[int, int]
    extra_points: list[tuple[int, int]] = field(default_factory=list)
    character_id: str | None = None
    character_confidence: float | None = None
    uncertain: bool = False
    uncertainty_reasons: list[str] = field(default_factory=list)
    mask_ref: str | None = None

    def __post_init__(self) -> None:
        self.bbox = tuple(int(v) for v in self.bbox)
        self.interior_point = (int(self.interior_point[0]), int(self.interior_point[1]))
        self.extra_points = [(int(p[0]), int(p[1])) for p in self.extra_points]
        self.confidence = validate_finite_float(self.confidence, "region.confidence")
        self.mean_gray = validate_finite_float(self.mean_gray, "region.mean_gray")
        self.frac = validate_finite_float(self.frac, "region.frac")
        if self.character_confidence is not None:
            self.character_confidence = validate_finite_float(
                self.character_confidence, "region.character_confidence"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "bbox": list(self.bbox),
            "label": self.label,
            "confidence": float(self.confidence),
            "mean_gray": float(self.mean_gray),
            "frac": float(self.frac),
            "interior_point": list(self.interior_point),
            "extra_points": [list(p) for p in self.extra_points],
            "character_id": self.character_id,
            "character_confidence": self.character_confidence,
            "uncertain": bool(self.uncertain),
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "mask_ref": self.mask_ref,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AnalyzedRegion":
        return cls(
            region_id=str(d["region_id"]),
            bbox=tuple(int(v) for v in d["bbox"]),
            label=str(d["label"]),
            confidence=float(d["confidence"]),
            mean_gray=float(d["mean_gray"]),
            frac=float(d["frac"]),
            interior_point=(int(d["interior_point"][0]), int(d["interior_point"][1])),
            extra_points=[(int(p[0]), int(p[1])) for p in d.get("extra_points", [])],
            character_id=d.get("character_id"),
            character_confidence=(
                float(d["character_confidence"]) if d.get("character_confidence") is not None else None
            ),
            uncertain=bool(d.get("uncertain", False)),
            uncertainty_reasons=[str(r) for r in d.get("uncertainty_reasons", [])],
            mask_ref=d.get("mask_ref"),
        )


@dataclass
class PageAnalysis:
    page_w: int
    page_h: int
    panels: list[PanelBox] = field(default_factory=list)
    detector: str = ""
    regions: list[AnalyzedRegion] = field(default_factory=list)
    uncertain_region_ids: list[str] = field(default_factory=list)
    needs_review: bool = False
    detector_capabilities: dict[str, Any] | None = None
    embedder_capabilities: dict[str, Any] | None = None
    unavailable: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_w": int(self.page_w),
            "page_h": int(self.page_h),
            "detector": self.detector,
            "panels": [asdict(b) for b in self.panels],
            "regions": [r.to_dict() for r in self.regions],
            "uncertain_region_ids": list(self.uncertain_region_ids),
            "needs_review": bool(self.needs_review),
            "detector_capabilities": self.detector_capabilities,
            "embedder_capabilities": self.embedder_capabilities,
            "unavailable": dict(self.unavailable),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PageAnalysis":
        return cls(
            page_w=int(d["page_w"]),
            page_h=int(d["page_h"]),
            detector=str(d.get("detector", "")),
            panels=[PanelBox(**b) for b in d.get("panels", [])],
            regions=[AnalyzedRegion.from_dict(r) for r in d.get("regions", [])],
            uncertain_region_ids=[str(x) for x in d.get("uncertain_region_ids", [])],
            needs_review=bool(d.get("needs_review", False)),
            detector_capabilities=d.get("detector_capabilities"),
            embedder_capabilities=d.get("embedder_capabilities"),
            unavailable={str(k): str(v) for k, v in (d.get("unavailable") or {}).items()},
        )


@dataclass(frozen=True)
class CharacterMatch:
    character_id: str | None
    confidence: float
    margin: float
    ambiguous: bool
    reason: str = ""


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = float((x1 - x0) * (y1 - y0))
    union = float(max(1, aw * ah + bw * bh - inter))
    return inter / union


def _point_in_box(pt: tuple[int, int], box: tuple[int, int, int, int]) -> bool:
    px, py = pt
    bx, by, bw, bh = box
    return bx <= px < bx + bw and by <= py < by + bh


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8 or a.shape != b.shape:
        return -1.0
    return float(np.dot(a / na, b / nb))


def match_crop_to_bank(
    embedding: Sequence[float] | np.ndarray | None,
    bank: CharacterBank | None,
    *,
    min_confidence: float = 0.80,
    ambiguity_margin: float = 0.05,
) -> CharacterMatch:
    """Match one crop embedding against ``CharacterBank`` cards by cosine score."""
    if bank is None or not bank.characters:
        return CharacterMatch(None, 0.0, 0.0, False, "empty_character_bank")
    if embedding is None:
        return CharacterMatch(None, 0.0, 0.0, False, "missing_crop_embedding")

    query = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if not np.isfinite(query).all():
        return CharacterMatch(None, 0.0, 0.0, False, "invalid_crop_embedding")

    scored: list[tuple[float, str]] = []
    for card in bank.characters:
        proto = card.mean_embedding()
        if proto is None:
            continue
        if proto.shape != query.shape:
            continue
        scored.append((_cosine(query, proto), card.ensure_stable_id(scope=bank.scope)))

    if not scored:
        return CharacterMatch(None, 0.0, 0.0, False, "bank_has_no_compatible_embeddings")

    scored.sort(key=lambda item: -item[0])
    top_score, top_id = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else -1.0
    margin = float(top_score - second_score) if len(scored) > 1 else 1.0

    if top_score < min_confidence:
        return CharacterMatch(None, float(top_score), margin, False, "low_character_confidence")
    if len(scored) > 1 and margin < ambiguity_margin:
        return CharacterMatch(None, float(top_score), margin, True, "ambiguous_character_match")
    return CharacterMatch(top_id, float(top_score), margin, False, "")


def _tone_index(mean_gray: float, count: int) -> int:
    if count <= 1:
        return 0
    span = PAPER_GRAY - DARK_GRAY
    idx = int(round((mean_gray - DARK_GRAY) / span * (count - 1)))
    return max(0, min(count - 1, idx))


def _entry_rgb(entry: Any) -> tuple[int, int, int]:
    if isinstance(entry, CharacterSwatch):
        return tuple(int(c) for c in entry.rgb)
    if hasattr(entry, "rgb"):
        return tuple(int(c) for c in entry.rgb)
    if hasattr(entry, "hex"):
        b, g, r = hex_to_bgr(entry.hex)
        return (int(r), int(g), int(b))
    if isinstance(entry, (tuple, list)) and len(entry) == 3:
        return (int(entry[0]), int(entry[1]), int(entry[2]))
    raise TypeError(f"unsupported swatch entry type: {type(entry).__name__}")


def _swatch_for_gray(
    mean_gray: float,
    label: str,
    swatches: Sequence[Any],
) -> tuple[int, int, int] | None:
    if not swatches:
        return None
    if mean_gray >= PAPER_GRAY or (mean_gray < DARK_GRAY and label not in TONED_LABELS):
        return None
    idx = _tone_index(mean_gray, len(swatches))
    return _entry_rgb(swatches[idx])


def _region_mask_fullres(seg: Segmentation, region_label_id: int, page_w: int, page_h: int) -> np.ndarray:
    local = (seg.labels == region_label_id).astype(np.uint8) * 255
    if local.shape == (page_h, page_w):
        return local
    return cv2.resize(local, (page_w, page_h), interpolation=cv2.INTER_NEAREST)


def _make_region_id(index: int, bbox: tuple[int, int, int, int], label: str) -> str:
    return "reg_" + canonical_sha256([index, list(bbox), label])[:10]


def analyze_page(
    page_bgr: np.ndarray,
    *,
    bank: CharacterBank | None = None,
    classifier: Any = None,
    detector: Any = None,
    embedder: Any = None,
    panels: Sequence[PanelBox] | None = None,
    min_label_confidence: float = 0.30,
    min_char_confidence: float = 0.80,
    ambiguity_margin: float = 0.05,
) -> tuple[PageAnalysis, dict[str, np.ndarray]]:
    """Analyze a B&W page into ``PageAnalysis`` + per-region resolved 2D masks.

    Honest behavior when components are absent:
    - If ``detector`` is None, inspects ``CachedMagiv2DetectorAdapter()``; because
      full MAGIv2 is not cached locally, records ``unavailable['character_detector']``
      without fabricating character boxes.
    - If ``classifier`` is None or unavailable, records ``unavailable['region_classifier']``
      and leaves region labels ``'unknown'`` marked uncertain.
    """
    if page_bgr is None or not isinstance(page_bgr, np.ndarray) or page_bgr.ndim < 2 or page_bgr.size == 0:
        raise ValueError("page_bgr must be a non-empty numpy image")
    page_h, page_w = page_bgr.shape[:2]
    unavailable: dict[str, str] = {}

    det = detector if detector is not None else CachedMagiv2DetectorAdapter()
    det_caps: AdapterCapabilities = det.capabilities()
    emb = embedder if embedder is not None else CachedMagiv2EmbedderAdapter()
    emb_caps: AdapterCapabilities = emb.capabilities()

    char_detections: list[dict[str, Any]] = []
    if not det_caps.available:
        unavailable["character_detector"] = det_caps.unavailable_reason or "character detector unavailable"
    elif "character_boxes" not in det_caps.supported_outputs:
        unavailable["character_detector"] = (
            f"detector '{det_caps.adapter_id}' does not support character_boxes "
            f"(outputs={list(det_caps.supported_outputs)})"
        )
    else:
        raw_dets = det.detect(page_bgr)
        char_detections = [
            dict(d) for d in raw_dets if d.get("label") in _DETECTOR_CHAR_LABELS
        ]

    # Single-pass batched embedding for character crops lacking precomputed vectors.
    if char_detections and bank is not None and bank.characters:
        missing_indices = [i for i, d in enumerate(char_detections) if d.get("embedding") is None]
        if missing_indices:
            if not emb_caps.available:
                unavailable["crop_embedder"] = emb_caps.unavailable_reason or "crop embedder unavailable"
            else:
                crops: list[np.ndarray] = []
                for idx in missing_indices:
                    bx, by, bw, bh = (int(v) for v in char_detections[idx]["bbox"])
                    x0, y0 = max(0, bx), max(0, by)
                    x1, y1 = min(page_w, bx + bw), min(page_h, by + bh)
                    crop = page_bgr[y0:y1, x0:x1]
                    if crop.size == 0:
                        raise ValueError(f"character bbox {char_detections[idx]['bbox']} produced empty crop")
                    crops.append(crop)
                try:
                    embs = emb.embed(crops)
                except RuntimeError as exc:
                    unavailable["crop_embedder"] = str(exc)
                else:
                    for idx, vec in zip(missing_indices, embs):
                        char_detections[idx]["embedding"] = vec

    seg = segment_regions(page_bgr)

    clf_bridge = classifier if hasattr(classifier, "capabilities") else RegionClassifierBridge(classifier)
    clf_caps = clf_bridge.capabilities()
    tags: list[tuple[str, float]] | None = None
    if not clf_caps.available:
        unavailable["region_classifier"] = clf_caps.unavailable_reason
    elif seg.regions:
        tags = clf_bridge.classify(page_bgr, [r.bbox for r in seg.regions])
        if not tags:
            unavailable["region_classifier"] = "region classifier returned no labels"

    analyzed_regions: list[AnalyzedRegion] = []
    uncertain_ids: list[str] = []
    masks: dict[str, np.ndarray] = {}

    for idx, region in enumerate(seg.regions):
        if tags and idx < len(tags):
            label, conf = str(tags[idx][0]), float(tags[idx][1])
        else:
            label, conf = "unknown", 0.0

        region_id = _make_region_id(idx, region.bbox, label)
        mask_ref = f"mask_{region_id}"
        masks[mask_ref] = _region_mask_fullres(seg, region.label_id, page_w, page_h)
        extra_pts = seg.interior_points(region) if region.frac > LARGE_REGION else []

        reasons: list[str] = []
        if label == "unknown" or conf < min_label_confidence:
            reasons.append("low_label_confidence")

        matched_char_id: str | None = None
        matched_char_conf: float | None = None
        if (
            bank is not None
            and bank.characters
            and label in CHARACTER_LABELS
            and region.mean_gray < PAPER_GRAY
        ):
            if "character_detector" in unavailable:
                reasons.append("character_detector_unavailable")
            else:
                best_det = None
                best_overlap = 0.0
                for det_item in char_detections:
                    dbox = tuple(int(v) for v in det_item["bbox"])
                    score = _bbox_iou(region.bbox, dbox)
                    if score == 0.0 and _point_in_box(region.interior_point, dbox):
                        score = 0.25
                    if score > best_overlap:
                        best_overlap = score
                        best_det = det_item
                if best_det is None:
                    reasons.append("no_character_box_overlap")
                else:
                    match = match_crop_to_bank(
                        best_det.get("embedding"),
                        bank,
                        min_confidence=min_char_confidence,
                        ambiguity_margin=ambiguity_margin,
                    )
                    matched_char_conf = match.confidence
                    if match.character_id is not None:
                        matched_char_id = match.character_id
                        card = bank.get(matched_char_id)
                        if card is None or not card.swatches_for_label(label):
                            reasons.append("missing_character_swatches")
                    else:
                        if best_det.get("embedding") is None and "crop_embedder" in unavailable:
                            reasons.append("crop_embedder_unavailable")
                        else:
                            reasons.append(match.reason or "low_character_confidence")

        uncertain = bool(reasons)
        if uncertain:
            uncertain_ids.append(region_id)

        analyzed_regions.append(AnalyzedRegion(
            region_id=region_id,
            bbox=region.bbox,
            label=label,
            confidence=conf,
            mean_gray=float(region.mean_gray),
            frac=float(region.frac),
            interior_point=region.interior_point,
            extra_points=extra_pts,
            character_id=matched_char_id,
            character_confidence=matched_char_conf,
            uncertain=uncertain,
            uncertainty_reasons=reasons,
            mask_ref=mask_ref,
        ))

    analysis = PageAnalysis(
        page_w=page_w,
        page_h=page_h,
        panels=list(panels or []),
        detector=det_caps.adapter_id,
        regions=analyzed_regions,
        uncertain_region_ids=uncertain_ids,
        needs_review=bool(uncertain_ids),
        detector_capabilities=det_caps.to_dict(),
        embedder_capabilities=emb_caps.to_dict(),
        unavailable=unavailable,
    )
    return analysis, masks


def route_hints(
    analysis: PageAnalysis,
    bank: CharacterBank | None = None,
    *,
    fallback_palette: Mapping[str, Sequence[Any]] | None = None,
    existing_hints: HintSet | None = None,
    masks: Mapping[str, np.ndarray] | None = None,
    min_label_confidence: float = 0.30,
    min_char_confidence: float = 0.80,
    patch: int = PATCH,
    include_uncertain: bool = False,
) -> HintSet:
    """Route ``PageAnalysis`` + ``CharacterBank`` into an editable ``HintSet``.

    Locked/user hints are preserved; suppression/rebinding require pixel-true
    mask membership (masks non-overlapping, so unique). Without masks nothing
    is suppressed: bbox-containing regions keep marked auto hints, stale
    mask_refs stay and are flagged unresolved — never silently claimed resolved.
    """
    locked_points: list[HintDot] = []
    if existing_hints is not None:
        for dot in existing_hints.points:
            if dot.locked or dot.source in ("user_edited", "user_added"):
                locked_points.append(HintDot.from_dict(dot.to_dict()))

    masks_map = masks or {}
    # MCV2 clamp convention: int(x * dim) clamped to dim - 1.
    dot_points = [
        (min(analysis.page_w - 1, max(0, int(d.x * analysis.page_w))),
         min(analysis.page_h - 1, max(0, int(d.y * analysis.page_h))))
        for d in locked_points
    ]

    def _pixel_inside(region: AnalyzedRegion, index: int) -> bool:
        ref = region.mask_ref if region.mask_ref in masks_map else None
        if ref is None:
            return False
        m = masks_map[ref]
        px, py = dot_points[index]
        h, w = m.shape[:2]
        return bool(0 <= py < h and 0 <= px < w and m[py, px] > 0)

    mask_hits_by_dot = []
    for index in range(len(locked_points)):
        mask_hits_by_dot.append([
            region for region in analysis.regions if _pixel_inside(region, index)
        ])

    # Rebind preserved dots only on uniquely evidenced current membership;
    # masks from segmentation never overlap, so >1 hit is client inconsistency.
    suppressed_ids: set[str] = set()
    for index, hits in enumerate(mask_hits_by_dot):
        if len(hits) == 1:
            region = hits[0]
            suppressed_ids.add(region.region_id)
            locked_points[index].region_id = region.region_id
            locked_points[index].mask_ref = region.mask_ref
        elif len(hits) > 1:
            prov = dict(locked_points[index].provenance)
            prov["mask_unresolved"] = f"point inside {len(hits)} region masks; not rebound"
            locked_points[index].provenance = prov
        elif locked_points[index].mask_ref and locked_points[index].mask_ref not in masks_map:
            prov = dict(locked_points[index].provenance)
            prov["mask_unresolved"] = "prior mask_ref absent from current analysis masks"
            locked_points[index].provenance = prov

    # Without mask evidence nothing is suppressed: bbox containment is not
    # membership, so those regions keep auto hints, explicitly marked.
    marked_ids: set[str] = set()
    for index, pt in enumerate(dot_points):
        for region in analysis.regions:
            if region.region_id in suppressed_ids or region.mask_ref in masks_map:
                continue
            if _point_in_box(pt, region.bbox):
                marked_ids.add(region.region_id)

    routed: list[HintDot] = []
    for region in analysis.regions:
        if region.region_id in suppressed_ids:
            continue
        if region.label in ("unknown", "bubble") or region.confidence < min_label_confidence:
            continue
        if region.uncertain and not include_uncertain:
            continue

        chosen_rgb: tuple[int, int, int] | None = None
        hint_source = "auto"
        prov: dict[str, Any] = {
            "region_label": region.label,
            "region_confidence": round(float(region.confidence), 4),
        }
        if region.region_id in marked_ids:
            prov["spatial_reconciliation"] = (
                "kept: a locked hint bbox-overlaps this region but mask evidence "
                "is unavailable; suppression skipped"
            )

        if (
            bank is not None
            and region.character_id is not None
            and (region.character_confidence is None or region.character_confidence >= min_char_confidence)
        ):
            card = bank.get(region.character_id)
            if card is not None:
                card_swatches = card.swatches_for_label(region.label)
                chosen_rgb = _swatch_for_gray(region.mean_gray, region.label, card_swatches)
                if chosen_rgb is not None:
                    hint_source = "character_card"
                    prov["character_name"] = card.name
                    prov["character_confidence"] = region.character_confidence

        if chosen_rgb is None and fallback_palette:
            pal_swatches = fallback_palette.get(region.label)
            if pal_swatches:
                chosen_rgb = _swatch_for_gray(region.mean_gray, region.label, pal_swatches)
                if chosen_rgb is not None:
                    hint_source = "auto"
                    prov["match_rule"] = "fallback_palette"

        if chosen_rgb is None:
            continue

        spots = [region.interior_point]
        if region.extra_points:
            for pt in region.extra_points:
                if pt not in spots:
                    spots.append(pt)
        elif region.frac > LARGE_REGION and masks and region.mask_ref in masks:
            for pt in _extra_interior_points(masks[region.mask_ref]):
                if pt not in spots:
                    spots.append(pt)

        for px, py in spots:
            xn = min(1.0, max(0.0, px / max(1, analysis.page_w)))
            yn = min(1.0, max(0.0, py / max(1, analysis.page_h)))
            routed.append(HintDot(
                x=xn,
                y=yn,
                rgb=chosen_rgb,
                patch=patch,
                label=region.label,
                source=hint_source,
                confidence=(
                    region.character_confidence
                    if hint_source == "character_card" and region.character_confidence is not None
                    else region.confidence
                ),
                locked=False,
                enabled=True,
                character_id=region.character_id if hint_source == "character_card" else None,
                region_id=region.region_id,
                mask_ref=region.mask_ref,
                provenance=prov,
            ))

    all_points = locked_points + routed
    if not all_points:
        source_tag = "auto_empty"
    elif locked_points and routed:
        source_tag = "mixed"
    elif locked_points:
        source_tag = "user_only"
    elif any(p.source == "character_card" for p in routed):
        source_tag = "character_bank"
    else:
        source_tag = "auto_fallback"

    next_rev = (existing_hints.revision + 1) if existing_hints is not None else 1
    return HintSet(
        page_w=analysis.page_w,
        page_h=analysis.page_h,
        points=all_points,
        source=source_tag,
        revision=next_rev,
        bank_scope=bank.scope if bank is not None else (existing_hints.bank_scope if existing_hints else ""),
    )


def _extra_interior_points(mask_u8: np.ndarray, spacing: int = 110, max_points: int = 12) -> list[tuple[int, int]]:
    m = (mask_u8 > 0).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    step = max(24, int(spacing))
    pts: list[tuple[int, int]] = []
    h, w = dist.shape[:2]
    for yy in range(step // 2, h, step):
        for xx in range(step // 2, w, step):
            if dist[yy, xx] > 6:
                pts.append((int(xx), int(yy)))
                if len(pts) >= max_points:
                    return pts
    return pts
