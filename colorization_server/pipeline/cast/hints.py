"""Editable canonical HintDot / HintSet contracts & MCV2 HintPoint routing.

Single source of truth for:
- HintDot / HintSet serialization (compatible with ``pipeline.artifacts`` and Studio UI)
- Explicit user edit application (``apply_hint_edits``) with provenance & lock tracking
- Conversion to ``engines.mcv2_enhanced.HintPoint`` with exact 2D mask preservation
- Sampling fingerprint delegation to ``pipeline.run_snapshot.hint_fingerprint``
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from engines.cover_hints import PATCH as DEFAULT_PATCH
from engines.mcv2_enhanced import HintPoint
from pipeline.run_snapshot import canonical_sha256, hint_fingerprint

from .adapters import validate_finite_float
from .bank import CharacterBank


VALID_HINT_SOURCES = ("auto", "user_edited", "user_added", "character_card")

UPDATABLE_HINT_FIELDS = (
    "x", "y", "rgb", "patch", "label",
    "character_id", "region_id", "mask_ref", "enabled", "locked",
)


@dataclass
class HintDot:
    x: float
    y: float
    rgb: tuple[int, int, int]
    patch: int = DEFAULT_PATCH
    label: str | None = None
    hint_id: str = ""
    source: str = "auto"
    confidence: float | None = None
    locked: bool = False
    enabled: bool = True
    character_id: str | None = None
    region_id: str | None = None
    mask_ref: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x = validate_finite_float(self.x, "hint.x")
        self.y = validate_finite_float(self.y, "hint.y")
        if len(self.rgb) != 3:
            raise ValueError(f"hint rgb must have 3 channels, got {self.rgb!r}")
        self.rgb = tuple(int(c) for c in self.rgb)
        self.patch = int(self.patch)
        if self.confidence is not None:
            self.confidence = validate_finite_float(self.confidence, "hint.confidence")
        if self.source not in VALID_HINT_SOURCES:
            raise ValueError(f"invalid hint source '{self.source}'; expected one of {VALID_HINT_SOURCES}")
        if not self.hint_id:
            self.hint_id = "hint_" + canonical_sha256([
                round(self.x, 6),
                round(self.y, 6),
                list(self.rgb),
                self.patch,
                self.label,
                self.character_id,
                self.region_id,
                self.mask_ref,
            ])[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hint_id": self.hint_id,
            "x": float(self.x),
            "y": float(self.y),
            "rgb": list(self.rgb),
            "patch": int(self.patch),
            "label": self.label,
            "source": self.source,
            "confidence": self.confidence,
            "locked": bool(self.locked),
            "enabled": bool(self.enabled),
            "character_id": self.character_id,
            "region_id": self.region_id,
            "mask_ref": self.mask_ref,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HintDot":
        return cls(
            x=float(d["x"]),
            y=float(d["y"]),
            rgb=tuple(d["rgb"]),
            patch=int(d.get("patch", DEFAULT_PATCH)),
            label=d.get("label"),
            hint_id=str(d.get("hint_id", "") or ""),
            source=str(d.get("source", "auto")),
            confidence=(float(d["confidence"]) if d.get("confidence") is not None else None),
            locked=bool(d.get("locked", False)),
            enabled=bool(d.get("enabled", True)),
            character_id=d.get("character_id"),
            region_id=d.get("region_id"),
            mask_ref=d.get("mask_ref"),
            provenance=dict(d.get("provenance") or {}),
        )


@dataclass
class HintSet:
    page_w: int
    page_h: int
    points: list[HintDot] = field(default_factory=list)
    source: str = ""
    revision: int = 1
    bank_scope: str = ""

    def __post_init__(self) -> None:
        self.page_w = int(self.page_w)
        self.page_h = int(self.page_h)
        self.revision = int(self.revision)
        seen: set[str] = set()
        for idx, pt in enumerate(self.points):
            if pt.hint_id in seen:
                pt.hint_id = "hint_" + canonical_sha256([pt.hint_id, idx])[:12]
            seen.add(pt.hint_id)

    def active_points(self) -> list[HintDot]:
        return [p for p in self.points if p.enabled]

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_w": int(self.page_w),
            "page_h": int(self.page_h),
            "source": self.source,
            "revision": int(self.revision),
            "bank_scope": self.bank_scope,
            "points": [p.to_dict() for p in self.points],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HintSet":
        return cls(
            page_w=int(d["page_w"]),
            page_h=int(d["page_h"]),
            source=str(d.get("source", "")),
            revision=int(d.get("revision", 1)),
            bank_scope=str(d.get("bank_scope", "")),
            points=[HintDot.from_dict(p) for p in d.get("points", [])],
        )


def _normalize_update_entry(u: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(u, dict):
        return None
    if "hint_id" in u and u["hint_id"]:
        key = str(u["hint_id"])
        patch = dict(u["patch"]) if isinstance(u.get("patch"), dict) and "x" not in u else dict(u)
        return key, patch
    if "key" in u and u["key"]:
        return str(u["key"]), dict(u.get("patch") or {})
    return None


def apply_hint_edits(
    hint_set: HintSet,
    *,
    updates: list[dict[str, Any]] | None = None,
    additions: list[dict[str, Any]] | None = None,
    disable_ids: list[str] | None = None,
    delete_ids: list[str] | None = None,
) -> HintSet:
    """Return a new HintSet with explicit user edits, preserving IDs & provenance."""
    disable_set = {str(x) for x in (disable_ids or []) if x}
    delete_set = {str(x) for x in (delete_ids or []) if x}
    by_id: dict[str, dict[str, Any]] = {}
    for entry in (updates or []):
        parsed = _normalize_update_entry(entry)
        if parsed is not None:
            by_id[parsed[0]] = parsed[1]

    adds = list(additions or [])
    existing_ids = {dot.hint_id for dot in hint_set.points}
    has_effective_change = bool(
        adds
        or (delete_set & existing_ids)
        or (disable_set & existing_ids)
        or (set(by_id.keys()) & existing_ids)
    )
    if not has_effective_change:
        return HintSet.from_dict(hint_set.to_dict())

    next_points: list[HintDot] = []
    for dot in hint_set.points:
        if dot.hint_id in delete_set:
            continue
        d = dot.to_dict()
        prev_source = dot.source
        if dot.hint_id in disable_set:
            d["enabled"] = False
            d["locked"] = True
            d["source"] = "user_edited"
        if dot.hint_id in by_id:
            patch = by_id[dot.hint_id]
            for key in UPDATABLE_HINT_FIELDS:
                if key in patch:
                    d[key] = patch[key]
            explicit_source = patch.get("source")
            d["source"] = explicit_source if explicit_source in VALID_HINT_SOURCES else "user_edited"
            if "locked" not in patch:
                d["locked"] = True
            prov = dict(d.get("provenance") or {})
            prov["edited_from_source"] = prev_source
            d["provenance"] = prov
        next_points.append(HintDot.from_dict(d))

    for add in adds:
        item = dict(add)
        item.setdefault("source", "user_added")
        item.setdefault("locked", True)
        item.setdefault("enabled", True)
        item.setdefault("patch", DEFAULT_PATCH)
        next_points.append(HintDot.from_dict(item))

    return HintSet(
        page_w=hint_set.page_w,
        page_h=hint_set.page_h,
        points=next_points,
        source="mixed" if any(p.source != "auto" for p in next_points) else hint_set.source,
        revision=hint_set.revision + 1,
        bank_scope=hint_set.bank_scope,
    )


def to_mcv2_hint_points(
    hint_set: HintSet,
    masks: Mapping[str, np.ndarray] | None = None,
    *,
    strict_masks: bool = True,
) -> tuple[list[HintPoint], list[dict[str, Any]]]:
    """Convert editable HintSet into runtime ``engines.mcv2_enhanced.HintPoint`` objects.

    Preserves exact 2D mask bytes/dtype when ``uint8`` so resolved ``mask_ref``
    matches legacy inline ``HintPoint.mask`` byte-for-byte in ``hint_fingerprint``.
    """
    mask_map = masks or {}
    out: list[HintPoint] = []
    provenance: list[dict[str, Any]] = []

    for dot in hint_set.points:
        if not dot.enabled:
            continue
        x = min(1.0, max(0.0, float(dot.x)))
        y = min(1.0, max(0.0, float(dot.y)))
        rgb = tuple(min(255, max(0, int(round(c)))) for c in dot.rgb)
        patch = max(1, int(round(dot.patch)))

        mask_arr: np.ndarray | None = None
        mask_sha: str | None = None
        if dot.mask_ref:
            raw_mask = mask_map.get(dot.mask_ref)
            if raw_mask is None:
                if strict_masks:
                    raise KeyError(f"mask_ref '{dot.mask_ref}' missing for hint '{dot.hint_id}'")
            else:
                arr = np.asarray(raw_mask)
                if arr.ndim != 2:
                    raise ValueError(f"mask '{dot.mask_ref}' must be 2D, got shape {arr.shape}")
                mask_arr = arr.astype(np.uint8, copy=True) if arr.dtype == np.uint8 else (arr > 0).astype(np.uint8)
                mask_sha = hashlib.sha256(mask_arr.tobytes()).hexdigest()

        hp = HintPoint(x=x, y=y, rgb=rgb, patch=patch, label=dot.label, mask=mask_arr)
        out.append(hp)
        provenance.append({
            "hint_id": dot.hint_id,
            "source": dot.source,
            "character_id": dot.character_id,
            "region_id": dot.region_id,
            "confidence": dot.confidence,
            "locked": bool(dot.locked),
            "label": dot.label,
            "mask_ref": dot.mask_ref,
            "mask_sha256": mask_sha,
            "provenance": dict(dot.provenance),
        })
    return out, provenance


def hint_set_fingerprint(
    hint_set: HintSet,
    masks: Mapping[str, np.ndarray] | None = None,
) -> str:
    """Compute the exact ``run_snapshot.hint_fingerprint`` over resolved active hints."""
    mcv2_points, _ = to_mcv2_hint_points(hint_set, masks, strict_masks=True)
    return hint_fingerprint(mcv2_points)


def v3_snapshot_provenance(
    *,
    hint_set: HintSet | None = None,
    bank: CharacterBank | None = None,
    analysis: Any = None,
    masks: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Optional additive run_snapshot metadata for v3 without altering v0 fields/seeds."""
    out: dict[str, Any] = {}
    if hint_set is not None:
        out["hints_revision"] = int(hint_set.revision)
        out["hints_fingerprint"] = hint_set_fingerprint(hint_set, masks)
        char_ids = sorted({p.character_id for p in hint_set.active_points() if p.character_id})
        if char_ids:
            out["character_ids"] = char_ids
    if bank is not None:
        out["bank_id"] = bank.bank_id
        out["bank_revision"] = int(bank.revision)
    if analysis is not None:
        if getattr(analysis, "detector_capabilities", None) is not None:
            out["detector_capabilities_sha256"] = canonical_sha256(analysis.detector_capabilities)
        if getattr(analysis, "embedder_capabilities", None) is not None:
            out["embedder_capabilities_sha256"] = canonical_sha256(analysis.embedder_capabilities)
        if getattr(analysis, "unavailable", None):
            out["analysis_unavailable"] = dict(analysis.unavailable)
        out["needs_review"] = bool(getattr(analysis, "needs_review", False))
    return out
