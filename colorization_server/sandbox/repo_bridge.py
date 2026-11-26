"""Provenance for the source files the harness semantics depend on.

The sandbox imports the shipped restoration chain directly (engines,
core — the repo's own import mechanism), so V0 parity is structural
rather than copy-sync. This module hashes the source files whose
semantics the variants and metrics consume so any edit to them is
visible in the bundle manifest.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from config import PACKAGE_DIR

REPO_DIR = PACKAGE_DIR  # colorization_server

# Repo files whose semantics the variants, metrics, and capture provenance
# depend on.
PROVENANCE_SOURCES = (
    "config.py",
    "comfy/client.py",
    "engines/draft_chroma.py",
    "engines/image_codec.py",
    "engines/flux2_klein.py",
    "engines/draft_service.py",
    "engines/cover_palette.py",
    "engines/cover_hints.py",
    "engines/clip_device.py",
    "engines/mcv2_enhanced.py",
    "engines/mcv2_official.py",
    "colorcomic/core/ml_colorizer.py",
    "colorcomic/core/guided_colorist.py",
    "colorcomic/core/region_segmenter.py",
    "colorcomic/core/region_classifier.py",
    "colorcomic/core/color_director.py",
    "colorcomic/core/postprocessor.py",
    "colorcomic/core/masks.py",
    "colorcomic/core/presets.py",
    "colorcomic/core/quality_score.py",
    "pipeline/artifacts.py",
    "pipeline/run_snapshot.py",
    "sandbox/capture.py",
    "sandbox/warm_state.py",
    "sandbox/vram_sampler.py",
)

# The subset that changes DERIVED outputs (variants, masks, metrics).
# Everything else in PROVENANCE_SOURCES is capture-side: drift there is
# recorded but does not affect derive numerics and must not mint a new
# derivation version — this is the generation/restoration distinction the
# coordinator's design note requires (no recapture for restore-only work,
# and iterating restoration code never touches the frozen raws).
DERIVATION_SOURCES = (
    "engines/draft_chroma.py",
    "colorcomic/core/postprocessor.py",
    "colorcomic/core/masks.py",
    "colorcomic/core/presets.py",
    "colorcomic/core/quality_score.py",
)

# The sandbox's own derive-path implementation. Metric math, variant
# mirroring, renders, alignment, and storage all live here, so an edit to
# any of these files changes derived outputs exactly like a restoration
# edit does — and must mint a new derivation version (coordinator:
# identity must cover ALL code affecting metrics and renders, or the
# same-id determinism guard would misclassify the change as a
# nondeterminism defect).
DERIVATION_CODE = (
    "sandbox/benchmark.py",
    "sandbox/frozen_store.py",
    "sandbox/metrics.py",
    "sandbox/render_crops.py",
    "sandbox/repo_bridge.py",
    "sandbox/restoration_variants.py",
)


def _hash_many(rels: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in rels:
        path = REPO_DIR / rel
        if not path.is_file():
            raise FileNotFoundError(f"provenance source missing: {path}")
        out[rel] = sha256_file(path)
    return out


def derivation_sources() -> dict[str, str]:
    """repo-relative path -> sha256 for derivation-affecting sources."""
    return _hash_many(DERIVATION_SOURCES)


def derivation_code_sources() -> dict[str, str]:
    """repo-relative path -> sha256 for sandbox derive-path implementation."""
    return _hash_many(DERIVATION_CODE)


def derivation_inputs() -> dict[str, str]:
    """The full derivation-identity payload: shipped restoration semantics
    plus the sandbox implementation that computes the outputs. The
    derivation id is the hash of this dict (+ harness version)."""
    return {**derivation_sources(), **derivation_code_sources()}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def source_provenance() -> dict[str, str]:
    """repo-relative path -> sha256 for every provenance source."""
    out: dict[str, str] = {}
    for rel in PROVENANCE_SOURCES:
        path = REPO_DIR / rel
        if not path.is_file():
            raise FileNotFoundError(f"provenance source missing: {path}")
        out[rel] = sha256_file(path)
    return out
