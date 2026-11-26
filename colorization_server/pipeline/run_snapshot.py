"""Immutable per-run telemetry snapshots (routing contract v2).

A snapshot is created ONCE at job admission from the actual bytes and
settings received, and finalized ONCE at a terminal outcome from the run's
own meta. Every hash is computed at creation time, so later edits to
config, references or defaults cannot change an existing snapshot — old
results can never masquerade as regenerated. Unknown facts are absent from
the snapshot, never invented. Snapshots carry hashes and config only —
never raw image/reference bytes.
"""
import hashlib
import json
import time
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def canonical_sha256(obj: Any) -> str:
    """sha256 of canonical JSON (sorted keys) — for config/palette/hint sets."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def refs_fingerprint(refs: list[bytes]) -> str:
    """Fingerprint over the refs ACTUALLY used by a run (post-flatten,
    post-cap, post-chapter-chain resolution) — not the submitted extras."""
    return canonical_sha256([sha256_bytes(r) for r in refs])


def hint_fingerprint(hints) -> str:
    """Fingerprint over the guidance points actually fed to the draft pass.

    HintPoint is a NamedTuple whose optional ``mask`` is a numpy array —
    serialized as shape + content sha256, never raw array bytes."""
    keyed = []
    for h in hints:
        mask = None
        if getattr(h, "mask", None) is not None:
            mask = {"shape": list(h.mask.shape),
                    "sha256": hashlib.sha256(h.mask.tobytes()).hexdigest()}
        keyed.append([h.x, h.y, list(h.rgb), h.patch, h.label, mask])
    return canonical_sha256(keyed)


def make_snapshot(*, run_id: str, pipeline: str, submitted: dict,
                  image_bytes: bytes, ref_bytes: list[bytes] | None,
                  created_at: float | None = None) -> dict:
    """Admission-time snapshot: what was actually received and requested.
    ``submitted`` is deep-copied; callers may freely mutate their params."""
    return {
        "id": run_id,
        "pipeline": pipeline,
        "created_at": round(created_at if created_at is not None else time.time(), 3),
        "input_sha256": sha256_bytes(image_bytes),
        "refs_sha256": [sha256_bytes(r) for r in (ref_bytes or [])],
        "submitted": json.loads(json.dumps(submitted or {}, default=str)),
        "fingerprints": {
            # fingerprint of the settings as submitted (pre-clamp)
            "submitted_config": canonical_sha256(submitted or {}),
        },
        # effective/fingerprints(palette,hints)/seed/terminal facts are added
        # by finalize_snapshot only, from the run's own meta — until then they
        # are absent (unknown), never placeholder values.
    }


def finalize_snapshot(snapshot: dict, *, meta: dict | None = None,
                      terminal_status: str, error: str = "",
                      wall_secs: float | None = None) -> dict:
    """Terminal snapshot: returns a NEW dict (the submitted-side blob is
    never mutated in place). Every field traces to the run's own meta."""
    out = json.loads(json.dumps(snapshot, default=str))  # deep freeze
    out["terminal_status"] = terminal_status  # JobStore status: done | error | cancelled
    if error:
        out["error"] = error
    if wall_secs is not None:
        out["wall_secs"] = wall_secs
    if meta:
        if isinstance(meta.get("effective"), dict):
            out["effective"] = dict(meta["effective"])  # post-clamp truth
            out["fingerprints"]["effective_config"] = canonical_sha256(meta["effective"])
        if isinstance(meta.get("sampling"), dict):
            # v2 recomputed sampling facts; absent for runs that emit none
            out["sampling"] = dict(meta["sampling"])
        if isinstance(meta.get("restoration_profile"), dict):
            # v1 applied restoration profile (variant + axes); absent for
            # runs that emit none
            out["restoration_profile"] = dict(meta["restoration_profile"])
        if isinstance(meta.get("palette"), dict):
            out["fingerprints"]["palette"] = canonical_sha256(meta["palette"])
        if meta.get("palette_mode"):
            # non-default extractor selection; absent means shipped legacy
            out["palette_mode"] = meta["palette_mode"]
        if meta.get("native_reference"):
            # reference latents were actually injected into the queued graph
            out["native_reference"] = True
        if meta.get("refs_fingerprint"):
            # over the refs the run actually consumed (flattened/capped/
            # chapter-resolved); absent when the run used no refs at all
            out["fingerprints"]["refs_used"] = meta["refs_fingerprint"]
        draft = meta.get("draft") or {}
        if isinstance(draft, dict) and draft.get("hints_fingerprint"):
            out["fingerprints"]["hints"] = draft["hints_fingerprint"]
        art = meta.get("artifacts") or {}
        # Actual seeds live on meta independently of artifact capture
        # (meta["seed"] / meta["panel_seeds"] exist even with capture off);
        # the manifest stays the fallback for pre-fix runs. The `is not None`
        # / truthiness guards keep VALID ZEROS: a pinned seed of 0 must
        # never be dropped or read as "absent".
        seed = meta.get("seed")
        if seed is None and isinstance(art, dict):
            seed = art.get("seed")
        if seed is not None:
            out["seed"] = seed
        panel_seeds = meta.get("panel_seeds")
        if not panel_seeds and isinstance(art, dict):
            panel_seeds = art.get("panel_seeds")
        if panel_seeds:
            out["panel_seeds"] = dict(panel_seeds)
        if isinstance(art, dict) and art.get("run_id"):
            out["capture_run_id"] = art["run_id"]
        if meta.get("workflow_sha256s"):
            out["workflow_sha256s"] = list(meta["workflow_sha256s"])
    return out
