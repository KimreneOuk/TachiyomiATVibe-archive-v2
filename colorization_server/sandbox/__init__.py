"""Phase 1 offline benchmark harness (sandbox; sole-writer module set).

The sandbox is the only code the benchmark harness owns. It never edits
engines, APIs, UI or vendored code — it imports the shipped semantics
read-only and drives the engine's own capture seam (p.capture_raw) for
the GPU session.

Modules:
  repo_bridge           provenance hashing of the source files we depend on
  restoration_variants  V0 parity baseline + V1–V6 one-factor ablations
  metrics               deterministic per-variant metrics
  frozen_store          write-once bundle with sha256-verified provenance
  render_crops          full-page strips + 300% nearest-neighbor crops
  vram_sampler          separate-process nvidia-smi peak (or explicit unavailable)
  warm_state            evidence-based cold/warm labeling
  capture               supervised GPU session via the engine's capture seam,
                        plus ingest_artifacts for bench job-record manifests
  benchmark             CLI: derive | report | capture

Run from colorization_server: python -m sandbox.benchmark --help
"""
# Importing any engine module installs the vendored clone's import path
# (engines/__init__ puts COLORCOMIC_DIR on sys.path so core.* resolves) —
# the same mechanism run.py relies on. Sandbox imports must work standalone
# (python -m sandbox.benchmark), so the path setup happens here, once.
from engines import draft_chroma as _shipped_restore  # noqa: F401
