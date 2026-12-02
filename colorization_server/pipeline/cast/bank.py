"""Character card & persistent colour bank contracts (Phase 4 / pipeline_v3).

Backward-compatible with ``pipeline.artifacts.CharacterBank`` / ``CharacterProfile`` /
``CharacterSwatch`` while adding deterministic stable IDs, reference crop
embeddings & provenance, revision tracking, and pure JSON persistence helpers.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.run_snapshot import canonical_sha256

from .adapters import validate_finite_float


def make_stable_character_id(
    name: str,
    *,
    scope: str = "",
    ref_crop_hashes: list[str] | None = None,
) -> str:
    """Derive a deterministic character card id (`char_<12hex>`)."""
    payload = {
        "name": (name or "").strip().lower(),
        "scope": (scope or "").strip(),
        "refs": sorted(ref_crop_hashes or []),
    }
    return f"char_{canonical_sha256(payload)[:12]}"


@dataclass
class CharacterSwatch:
    rgb: tuple[int, int, int]
    hex: str
    weight: float
    label: str = ""
    swatch_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if len(self.rgb) != 3:
            raise ValueError(f"swatch rgb must have 3 channels, got {self.rgb!r}")
        self.rgb = tuple(min(255, max(0, int(c))) for c in self.rgb)
        self.weight = validate_finite_float(self.weight, "swatch.weight")
        if not self.swatch_id:
            self.swatch_id = "sw_" + canonical_sha256(
                [list(self.rgb), self.hex.lower(), round(self.weight, 6), self.label]
            )[:10]

    def to_dict(self) -> dict[str, Any]:
        return {
            "swatch_id": self.swatch_id,
            "rgb": list(self.rgb),
            "hex": self.hex,
            "weight": float(self.weight),
            "label": self.label,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CharacterSwatch":
        return cls(
            rgb=tuple(d["rgb"]),
            hex=str(d["hex"]),
            weight=float(d["weight"]),
            label=str(d.get("label", "")),
            swatch_id=str(d.get("swatch_id", "")),
            description=str(d.get("description", "")),
        )


@dataclass
class CharacterRefCrop:
    crop_id: str
    ref_sha256: str
    bbox: tuple[int, int, int, int]
    embedder_id: str = ""
    embedding: list[float] | None = None
    embedding_dim: int | None = None
    embedding_sha256: str = ""

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError(f"crop bbox must have 4 ints, got {self.bbox!r}")
        self.bbox = tuple(int(v) for v in self.bbox)
        if not self.crop_id:
            self.crop_id = "crop_" + canonical_sha256([self.ref_sha256, list(self.bbox)])[:12]
        if self.embedding is not None:
            self.embedding = [validate_finite_float(v, "crop.embedding") for v in self.embedding]
            if self.embedding_dim is None:
                self.embedding_dim = len(self.embedding)
            elif int(self.embedding_dim) != len(self.embedding):
                raise ValueError(
                    f"crop '{self.crop_id}' embedding_dim {self.embedding_dim} != len {len(self.embedding)}"
                )
            if not self.embedding_sha256:
                arr = np.asarray(self.embedding, dtype=np.float32)
                self.embedding_sha256 = hashlib.sha256(arr.tobytes()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "crop_id": self.crop_id,
            "ref_sha256": self.ref_sha256,
            "bbox": list(self.bbox),
            "embedder_id": self.embedder_id,
        }
        if self.embedding is not None:
            out["embedding"] = list(self.embedding)
            out["embedding_dim"] = self.embedding_dim
            out["embedding_sha256"] = self.embedding_sha256
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CharacterRefCrop":
        return cls(
            crop_id=str(d.get("crop_id", "")),
            ref_sha256=str(d["ref_sha256"]),
            bbox=tuple(d["bbox"]),
            embedder_id=str(d.get("embedder_id", "")),
            embedding=list(d["embedding"]) if d.get("embedding") is not None else None,
            embedding_dim=d.get("embedding_dim"),
            embedding_sha256=str(d.get("embedding_sha256", "")),
        )


@dataclass
class CharacterProfile:
    name: str
    swatches: list[CharacterSwatch] = field(default_factory=list)
    refs: int = 0
    character_id: str = ""
    aliases: list[str] = field(default_factory=list)
    ref_crops: list[CharacterRefCrop] = field(default_factory=list)
    locked: bool = False
    notes: str = ""

    def ensure_stable_id(self, *, scope: str = "") -> str:
        if not self.character_id:
            ref_hashes = [f"{c.ref_sha256}:{list(c.bbox)}" for c in self.ref_crops]
            self.character_id = make_stable_character_id(
                self.name, scope=scope, ref_crop_hashes=ref_hashes
            )
        return self.character_id

    def mean_embedding(self) -> np.ndarray | None:
        vecs = [np.asarray(c.embedding, dtype=np.float32) for c in self.ref_crops if c.embedding]
        if not vecs:
            return None
        dims = {v.shape[0] for v in vecs}
        if len(dims) != 1:
            raise ValueError(
                f"inconsistent embedding dimensions on '{self.character_id}': {sorted(dims)}"
            )
        mean = np.stack(vecs, axis=0).mean(axis=0)
        norm = float(np.linalg.norm(mean))
        return (mean / norm).astype(np.float32) if norm > 1e-8 else None

    def swatches_for_label(self, label: str) -> list[CharacterSwatch]:
        """Return character swatches for ``label`` ordered darkest-first (luminance)."""
        matched = [s for s in self.swatches if s.label == label]
        return sorted(matched, key=lambda s: 0.299 * s.rgb[0] + 0.587 * s.rgb[1] + 0.114 * s.rgb[2])

    def to_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.ensure_stable_id(),
            "name": self.name,
            "refs": int(self.refs),
            "swatches": [s.to_dict() for s in self.swatches],
            "aliases": list(self.aliases),
            "ref_crops": [c.to_dict() for c in self.ref_crops],
            "locked": bool(self.locked),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, scope: str = "") -> "CharacterProfile":
        prof = cls(
            name=str(d["name"]),
            refs=int(d.get("refs", 0)),
            swatches=[CharacterSwatch.from_dict(s) for s in d.get("swatches", [])],
            character_id=str(d.get("character_id", "")),
            aliases=[str(a) for a in d.get("aliases", [])],
            ref_crops=[CharacterRefCrop.from_dict(c) for c in d.get("ref_crops", [])],
            locked=bool(d.get("locked", False)),
            notes=str(d.get("notes", "")),
        )
        prof.ensure_stable_id(scope=scope)
        return prof


@dataclass
class CharacterBank:
    scope: str
    characters: list[CharacterProfile] = field(default_factory=list)
    bank_id: str = ""
    revision: int = 1
    embedder_id: str = ""
    reference_sets: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bank_id:
            self.bank_id = "bank_" + canonical_sha256({"scope": self.scope})[:10]
        seen: set[str] = set()
        for idx, char in enumerate(self.characters):
            cid = char.ensure_stable_id(scope=self.scope)
            if cid in seen:
                char.character_id = make_stable_character_id(
                    f"{char.name}#{idx}",
                    scope=self.scope,
                    ref_crop_hashes=[f"{c.ref_sha256}:{list(c.bbox)}" for c in char.ref_crops],
                )
            seen.add(char.character_id)

    def get(self, character_id: str) -> CharacterProfile | None:
        return next((c for c in self.characters if c.character_id == character_id), None)

    def upsert_card(self, card: CharacterProfile) -> CharacterProfile:
        cid = card.ensure_stable_id(scope=self.scope)
        for idx, existing in enumerate(self.characters):
            if existing.character_id == cid:
                self.characters[idx] = card
                self.revision += 1
                return card
        self.characters.append(card)
        self.revision += 1
        return card

    def remove_card(self, character_id: str) -> bool:
        for idx, existing in enumerate(self.characters):
            if existing.character_id == character_id:
                del self.characters[idx]
                self.revision += 1
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_id": self.bank_id,
            "scope": self.scope,
            "revision": int(self.revision),
            "embedder_id": self.embedder_id,
            "characters": [c.to_dict() for c in self.characters],
            **({"reference_sets": self.reference_sets} if self.reference_sets else {}),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CharacterBank":
        scope = str(d["scope"])
        return cls(
            scope=scope,
            bank_id=str(d.get("bank_id", "")),
            revision=int(d.get("revision", 1)),
            embedder_id=str(d.get("embedder_id", "")),
            characters=[CharacterProfile.from_dict(c, scope=scope) for c in d.get("characters", [])],
            reference_sets=d.get("reference_sets", {}),
        )


def save_bank_json(path: Path, bank: CharacterBank) -> None:
    """Persist a CharacterBank cleanly as canonical UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(bank.to_dict(), indent=2, sort_keys=False), encoding="utf-8")


def load_bank_json(path: Path) -> CharacterBank:
    """Load a CharacterBank from UTF-8 JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return CharacterBank.from_dict(raw)
