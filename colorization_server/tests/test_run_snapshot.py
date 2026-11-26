"""Immutable run snapshots: honesty, immutability, fingerprint discipline."""
import json
from collections import namedtuple

from conftest import make_png

from engines.mcv2_enhanced import HintPoint
from pipeline.run_snapshot import (
    canonical_sha256,
    finalize_snapshot,
    hint_fingerprint,
    make_snapshot,
    refs_fingerprint,
    sha256_bytes,
)


def base_snapshot():
    return make_snapshot(run_id="job123", pipeline="legacy_v0",
                         submitted={"steps": 4, "megapixels": 1.5},
                         image_bytes=make_png(), ref_bytes=[make_png(color=(1, 2, 3))])


def test_hashes_are_of_actual_bytes():
    page = make_png(color=(9, 9, 9))
    ref = make_png(color=(1, 2, 3))
    snap = make_snapshot(run_id="j", pipeline="legacy_v0", submitted={},
                         image_bytes=page, ref_bytes=[ref])
    assert snap["input_sha256"] == sha256_bytes(page)
    assert snap["refs_sha256"] == [sha256_bytes(ref)]


def test_snapshots_carry_hashes_not_raw_bytes():
    """No raw page/reference bytes in the snapshot blob — hashes and config
    only, JSON-clean (it flows into SSE payloads and job records)."""
    page, ref = make_png(color=(4, 5, 6)), make_png(color=(7, 8, 9))
    snap = make_snapshot(run_id="j", pipeline="legacy_v0",
                         submitted={"steps": 2, "seed": None},
                         image_bytes=page, ref_bytes=[ref])
    json.dumps(snap)  # raises on any non-serializable value
    assert snap["input_sha256"] == sha256_bytes(page)  # hash of the bytes
    assert all(not isinstance(v, bytes) for v in snap.values())


def test_submitted_settings_deep_frozen():
    """Editing the caller's params after submit cannot rewrite history."""
    submitted = {"steps": 4, "nested": {"style": "neutral"}}
    snap = make_snapshot(run_id="j", pipeline="legacy_v0", submitted=submitted,
                         image_bytes=b"x", ref_bytes=None)
    submitted["steps"] = 999
    submitted["nested"]["style"] = "hacked"
    assert snap["submitted"] == {"steps": 4, "nested": {"style": "neutral"}}


def test_changed_references_change_fingerprints():
    a = make_snapshot(run_id="j", pipeline="legacy_v0", submitted={"steps": 2},
                      image_bytes=b"page", ref_bytes=[b"ref-a"])
    b = make_snapshot(run_id="j", pipeline="legacy_v0", submitted={"steps": 2},
                      image_bytes=b"page", ref_bytes=[b"ref-b"])
    assert a["refs_sha256"] != b["refs_sha256"]
    assert a["fingerprints"]["submitted_config"] == b["fingerprints"]["submitted_config"]


def test_refs_fingerprint_covers_only_refs_actually_used():
    """The engine caps refs at MAX_REFS and flattens them; the fingerprint
    must describe what the run consumed, not what was submitted."""
    used = [b"flattened-a", b"flattened-b"]
    submitted_extra = used + [b"never-used-c"]
    assert refs_fingerprint(used) == refs_fingerprint(used)
    assert refs_fingerprint(used) != refs_fingerprint(submitted_extra)
    assert refs_fingerprint([]) == canonical_sha256([])  # honest empty fact


def test_hint_fingerprint_is_mask_aware_and_field_complete():
    """HintPoint carries a numpy mask (not JSON-serializable): the fingerprint
    covers shape + mask content hash, and any field change changes the hash."""
    import numpy as np

    def hints(rgb=(255, 128, 0), label="hair", mask=True):
        return [HintPoint(x=0.5, y=0.25, rgb=rgb, patch=7, label=label,
                          mask=np.zeros((2, 2), np.uint8) if mask else None)]

    base = hint_fingerprint(hints())
    assert hint_fingerprint(hints()) == base                     # stable
    assert hint_fingerprint(hints(rgb=(0, 0, 255))) != base      # colour matters
    assert hint_fingerprint(hints(label="skin")) != base         # label matters
    assert hint_fingerprint(hints(mask=False)) != base           # mask presence matters

    Mirror = namedtuple("MirrorHintPoint", ["x", "y", "rgb", "patch", "label", "mask"])
    mirror = [Mirror(0.5, 0.25, (255, 128, 0), 7, "hair", np.zeros((2, 2), np.uint8))]
    assert hint_fingerprint(mirror) == base  # shape-compatible payloads match


def test_finalize_done_carries_only_meta_truth():
    meta = {
        "effective": {"steps": 5, "megapixels": 0.8, "prompt": "palette prompt",
                      "kv_cache": True, "pipeline": "legacy_v0",
                      "panel_mode": False, "draft_refine": True},
        "palette": {"colors": 4},
        "draft": {"hints_fingerprint": "hintsha"},
        "workflow_sha256s": ["wfsha"],
        "artifacts": {"seed": 42, "run_id": "abcd1234", "page_mode": "full"},
    }
    snap = base_snapshot()
    out = finalize_snapshot(snap, meta=meta, terminal_status="done", wall_secs=12.3)
    assert out["terminal_status"] == "done" and out["wall_secs"] == 12.3
    assert out["effective"]["steps"] == 5  # effective (post-clamp) != submitted
    assert out["seed"] == 42 and out["capture_run_id"] == "abcd1234"
    assert out["workflow_sha256s"] == ["wfsha"]
    assert out["fingerprints"]["effective_config"] == canonical_sha256(meta["effective"])
    assert out["fingerprints"]["palette"] == canonical_sha256(meta["palette"])
    assert out["fingerprints"]["hints"] == "hintsha"
    assert out["fingerprints"]["submitted_config"] == snap["fingerprints"]["submitted_config"]


def test_finalize_refs_used_only_when_run_used_refs():
    out = finalize_snapshot(base_snapshot(), meta={"refs_fingerprint": "rfp"},
                            terminal_status="done")
    assert out["fingerprints"]["refs_used"] == "rfp"
    out = finalize_snapshot(base_snapshot(), meta={}, terminal_status="done")
    assert "refs_used" not in out["fingerprints"]  # no refs used -> absent


def test_finalize_cancelled_has_no_invented_facts():
    """A cancelled run must not grow effective settings it never reached."""
    snap = base_snapshot()
    out = finalize_snapshot(snap, terminal_status="cancelled",
                            error="cancelled at 'draft pass'")
    assert out["terminal_status"] == "cancelled"
    assert out["error"] == "cancelled at 'draft pass'"
    assert "effective" not in out and "seed" not in out
    assert "wall_secs" not in out
    assert out["fingerprints"].keys() == {"submitted_config"}


def test_finalize_returns_new_dict_original_untouched():
    snap = base_snapshot()
    frozen = json.dumps(snap, sort_keys=True)
    finalize_snapshot(snap, meta=None, terminal_status="failed", error="boom")
    assert json.dumps(snap, sort_keys=True) == frozen  # admission blob immutable


def test_panel_seeds_flow_when_present():
    meta = {"artifacts": {"panel_seeds": {"1": 7, "2": 7}, "run_id": "r",
                          "page_mode": "panel"}}
    out = finalize_snapshot(base_snapshot(), meta=meta, terminal_status="done")
    assert "seed" not in out  # panel mode has no single full-page seed
    assert out["panel_seeds"] == {"1": 7, "2": 7}


def test_finalize_carries_v2_sampling_block_when_present():
    """v2 recomputed sampling facts surface as run.sampling; valid zeros
    (seed 0, draft weight 0.0) must survive alongside the new block."""
    snap = make_snapshot(run_id="v2s", pipeline="pipeline_v2", submitted={},
                         image_bytes=make_png(), ref_bytes=None)
    meta = {"sampling": {"taxonomy": "native_grid", "evaluations": 2,
                         "start_sigma": 0.7499, "draft_weight": 0.2501},
            "seed": 0}
    out = finalize_snapshot(snap, meta=meta, terminal_status="done")
    assert out["sampling"] == meta["sampling"]
    assert out["seed"] == 0


def test_finalize_omits_sampling_block_for_pipelines_that_emit_none():
    """Backward compatible: a v0-style meta yields the exact pre-v2 shape —
    no invented keys, no placeholders."""
    out = finalize_snapshot(base_snapshot(), meta={"seed": 42},
                            terminal_status="done")
    assert "sampling" not in out


def test_finalize_carries_v1_restoration_profile_when_present():
    """Applied v1 profile (variant name + axes) surfaces additively; absent
    stays absent for pipelines that emit none."""
    profile = {"variant": "filter_native", "filter_max_edge": None,
               "guided_filter": True, "paste_line_dilate": 3}
    out = finalize_snapshot(base_snapshot(),
                            meta={"restoration_profile": profile, "seed": 5},
                            terminal_status="done")
    assert out["restoration_profile"] == profile
    assert out["seed"] == 5

    out = finalize_snapshot(base_snapshot(), meta={"seed": 6},
                            terminal_status="done")
    assert "restoration_profile" not in out
