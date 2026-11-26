"""FrozenRunStore: provenance chain, write-once semantics, tamper detection."""
import json

import pytest

from sandbox.frozen_store import (FrozenStore, FrozenStoreError,
                                  load_pages_json)
from sandbox.render_crops import encode_png
from sandbox_fixtures import synth_raw, synth_scan

PROV = {"source_run_id": "run-abc", "seed": 42,
        "warm_evidence": {"flux_warm": False}, "warm_label": "unknown",
        "timings": {"wall_secs": 1.0}, "vram": {"gpu_peak": "unavailable"}}


@pytest.fixture()
def store(tmp_path):
    s = FrozenStore.create(tmp_path / "bundle", "bench-1",
                           host_info={"python": "3.11"}, provenance={"repo_dir": "x"})
    scan = encode_png(synth_scan())
    raw = encode_png(synth_raw(synth_scan()))
    s.capture_page("p1", {"scan": scan, "raw_flux": raw, "shipped": raw}, PROV)
    return s


def test_capture_roundtrip_and_provenance(store):
    loaded = FrozenStore.load(store.root)  # verifies every hash
    page = loaded.manifest["pages"]["p1"]
    for key in ("scan", "raw_flux", "shipped"):
        rec = page["captured"][key]
        assert rec["sha256"] and rec["bytes"] > 0
        assert rec["seed"] == 42 and rec["source_run_id"] == "run-abc"
        assert rec["captured_utc"].endswith("Z")
    assert page["captured"]["raw_flux"]["stage_id"] == "flux_raw"
    assert page["captured"]["shipped"]["stage_id"] == "final"


def test_bw_orig_bytes_preserved_verbatim(store):
    """The scan (bw_orig) must be byte-identical to what was handed in —
    no decode/re-encode anywhere in the store path."""
    original = encode_png(synth_scan())
    stored = (store.root / "pages" / "p1" / "scan.png").read_bytes()
    assert stored == original
    assert store.manifest["pages"]["p1"]["captured"]["scan"]["sha256"]


def test_capture_with_references_and_tamper_detection(tmp_path):
    s = FrozenStore.create(tmp_path / "bundle", "bench-refs", {}, {})
    scan = encode_png(synth_scan())
    raw = encode_png(synth_raw(synth_scan()))
    ref0 = b"exact-ref-0-bytes"
    ref1 = b"exact-ref-1-bytes"
    prov = {
        **PROV,
        "seed": 0,
        "refs_fingerprint": "rfp-1",
        "hints_fingerprint": "hfp-1",
        "palette": {"source": "cover", "palette": {"hair": "#112233"}},
        "palette_refs_count": 2,
        "workflow_sha256s": ["wf-sha"],
        "params": {"submitted": {"seed": 0}, "effective": {"seed": 0, "steps": 5}},
    }
    s.capture_page(
        "p1",
        {"scan": scan, "raw_flux": raw, "shipped": raw},
        prov,
        references=[("ref_0.png", ref0, "a.png"), ("ref_1.jpg", ref1, "b.jpg")],
    )
    loaded = FrozenStore.load(s.root)
    page = loaded.manifest["pages"]["p1"]
    assert page["seed"] == 0
    assert len(page["references"]) == 2
    assert (s.root / page["references"][0]["relpath"]).read_bytes() == ref0
    assert (s.root / page["references"][1]["relpath"]).read_bytes() == ref1

    # Corrupt reference file -> detected by FrozenStore.load()
    ref_file = s.root / page["references"][0]["relpath"]
    ref_file.write_bytes(b"corrupted")
    with pytest.raises(FrozenStoreError, match="reference p1/0"):
        FrozenStore.load(s.root)

    # Missing reference file -> detected by FrozenStore.load()
    ref_file.unlink()
    with pytest.raises(FrozenStoreError, match="missing file"):
        FrozenStore.load(s.root)


def test_capture_requires_minimal_files(tmp_path):
    s = FrozenStore.create(tmp_path / "b", "bench", {}, {})
    with pytest.raises(FrozenStoreError, match="raw_flux"):
        s.capture_page("p", {"scan": b"x"}, PROV)


def test_capture_is_write_once(store):
    with pytest.raises(FrozenStoreError, match="already captured"):
        store.capture_page("p1", {"scan": b"a", "raw_flux": b"b", "shipped": b"c"}, PROV)


def test_derived_conflict_detected(store):
    store.add_derived("p1", "variants", "V0.png", b"payload")
    store.add_derived("p1", "variants", "V0.png", b"payload")  # idempotent
    with pytest.raises(FrozenStoreError, match="different content"):
        store.add_derived("p1", "variants", "V0.png", b"changed")


def test_derivation_scoped_files_never_collide(store):
    """Different restoration versions live side by side, never on top of
    each other (coordinator requirement)."""
    store.add_derived("p1", "variants", "V0.png", b"payload-v1", deriv_id="d1")
    store.add_derived("p1", "variants", "V0.png", b"payload-v2", deriv_id="d2")
    assert (store.root / "derivations" / "d1" / "variants" / "p1" / "V0.png") \
        .read_bytes() == b"payload-v1"
    assert (store.root / "derivations" / "d2" / "variants" / "p1" / "V0.png") \
        .read_bytes() == b"payload-v2"
    FrozenStore.load(store.root)  # hash-verified reload across both versions


def test_same_derivation_content_change_is_nondeterminism(store):
    """Re-deriving the SAME restoration version must be byte-identical; a
    content change under one derivation id is a determinism defect."""
    store.add_derived("p1", "variants", "V0.png", b"payload", deriv_id="d1")
    with pytest.raises(FrozenStoreError, match="nondeterministic"):
        store.add_derived("p1", "variants", "V0.png", b"changed", deriv_id="d1")


def test_record_derivation_and_versioned_metrics(store):
    assert store.record_derivation("d1", {"a.py": "x"}, ["p1"]) is True
    assert store.record_derivation("d1", {"a.py": "x"}, ["p1"]) is False
    assert store.manifest["latest_derivation"] == "d1"
    store.write_derivation_metrics("d1", {"pages": {"p1": {}}})
    assert store.manifest["derivations"]["d1"]["metrics_sha256"]
    FrozenStore.load(store.root)
    with pytest.raises(FrozenStoreError, match="nondeterministic"):
        store.write_derivation_metrics("d1", {"pages": {"p1": {"x": 1}}})


def _corrupt(store: FrozenStore, path, what: str):
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(FrozenStoreError) as exc:
        FrozenStore.load(store.root)
    assert what in str(exc.value)


def test_tampered_captured_file_detected(store):
    store.add_derived("p1", "variants", "V0.png", b"payload")
    _corrupt(store, store.root / "pages" / "p1" / "raw_flux.png", "p1/raw_flux")


def test_tampered_derived_file_detected(store):
    store.add_derived("p1", "variants", "V0.png", b"payload")
    _corrupt(store, store.root / "variants" / "p1" / "V0.png", "V0.png")


def test_tampered_metrics_detected(store):
    store.write_metrics({"a": 1})
    _corrupt(store, store.root / "metrics.json", "metrics")


def test_missing_derived_file_detected(store):
    store.add_derived("p1", "variants", "V0.png", b"payload")
    (store.root / "variants" / "p1" / "V0.png").unlink()
    with pytest.raises(FrozenStoreError, match="missing file"):
        FrozenStore.load(store.root)


def test_unknown_page_derived_refused(store):
    with pytest.raises(FrozenStoreError, match="unknown page"):
        store.add_derived("ghost", "variants", "V0.png", b"x")


def test_schema_mismatch_refused(store):
    store.manifest["schema"] = "phase1-bench/0"
    store.sync()
    with pytest.raises(FrozenStoreError, match="schema"):
        FrozenStore.load(store.root)


def _pages_json(tmp_path, scan, name="", **overrides):
    entry = {"page_id": "p1", "scan_path": str(scan),
             "crops": [{"label": "face", "x": 10, "y": 10, "w": 40, "h": 40}]}
    entry.update(overrides)
    path = tmp_path / f"pages{name}.json"
    path.write_text(json.dumps({"pages": [entry]}), encoding="utf-8")
    return path


def test_pages_json_valid(tmp_path):
    scan = tmp_path / "scan.png"
    scan.write_bytes(b"png")
    specs = load_pages_json(_pages_json(tmp_path, scan))
    assert specs[0].page_id == "p1"
    assert specs[0].crops[0].label == "face"
    assert specs[0].ref_paths == ()
    assert specs[0].seed is None
    assert specs[0].config == {}


def test_pages_json_refs_seed_and_config_inheritance(tmp_path):
    scan = tmp_path / "scan.png"
    ref0 = tmp_path / "cover0.png"
    ref1 = tmp_path / "cover1.png"
    for p in (scan, ref0, ref1):
        p.write_bytes(b"png")
    doc = {
        "seed": 0,
        "config": {"draft_source": "mcv2enh", "draft_style": "shonen"},
        "ref_path": str(ref0),
        "pages": [
            {"page_id": "p_inherit", "scan_path": str(scan), "crops": []},
            {"page_id": "p_multi_ref", "scan_path": str(scan), "crops": [],
             "ref_paths": [str(ref0), str(ref1)],
             "config": {"kv_cache": True}},
            {"page_id": "p_noref", "scan_path": str(scan), "crops": [],
             "ref_path": None, "seed": 77},
        ],
    }
    path = tmp_path / "pages.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    specs = load_pages_json(path)
    assert [s.page_id for s in specs] == ["p_inherit", "p_multi_ref", "p_noref"]
    assert specs[0].ref_paths == (ref0,)
    assert specs[0].seed == 0
    assert specs[0].config == {"draft_source": "mcv2enh", "draft_style": "shonen"}
    assert specs[1].ref_paths == (ref0, ref1)
    assert specs[1].config == {"draft_source": "mcv2enh", "draft_style": "shonen", "kv_cache": True}
    assert specs[2].ref_paths == ()
    assert specs[2].seed == 77


def test_pages_json_rejects_bad_input(tmp_path):
    scan = tmp_path / "scan.png"
    scan.write_bytes(b"png")
    cases = [
        (_pages_json(tmp_path, scan, name="a", page_id=None), "page_id"),
        (_pages_json(tmp_path, scan, name="b", scan_path="missing.png"), "not found"),
        (_pages_json(tmp_path, scan, name="c",
                     crops=[{"label": "", "x": 0, "y": 0, "w": 4, "h": 4}]), "label"),
        (_pages_json(tmp_path, scan, name="d",
                     crops=[{"label": "c", "x": 0, "y": 0, "w": 0, "h": 4}]), "size"),
        (_pages_json(tmp_path, scan, name="e",
                     crops=[{"label": "c", "x": -2, "y": 0, "w": 4, "h": 4}]), "negative"),
        (_pages_json(tmp_path, scan, name="f", ref_path="missing_ref.png"), "ref not found"),
        (_pages_json(tmp_path, scan, name="g", ref_path=str(scan), ref_paths=[str(scan)]), "not both"),
        (_pages_json(tmp_path, scan, name="h", seed=-1), "seed"),
        (_pages_json(tmp_path, scan, name="i", seed=True), "seed"),
        (_pages_json(tmp_path, scan, name="j", config={"panel_mode": True}), "panel_mode"),
        (_pages_json(tmp_path, scan, name="k", config={"capture_raw": False}), "capture_raw"),
        (_pages_json(tmp_path, scan, name="k2", config={"capture_raw": None}), "capture_raw"),
        (_pages_json(tmp_path, scan, name="l", config={"seed": 42}), "inside config"),
        (_pages_json(tmp_path, scan, name="m", config={"chapter_id": "ch1"}), "chapter_id"),
        (_pages_json(tmp_path, scan, name="n", config={"chain_reset": True}), "chain_reset"),
        (_pages_json(tmp_path, scan, name="o", config=None), "config must be a JSON object"),
        (_pages_json(tmp_path, scan, name="p", config="steps=2"), "config must be a JSON object"),
        (_pages_json(tmp_path, scan, name="q", crops="bad"), "crops must be a list"),
    ]
    for path, needle in cases:
        with pytest.raises(FrozenStoreError, match=needle):
            load_pages_json(path)

    # Top-level config rejections too (including null / string / non-object root / entry)
    for key, val, needle in (
        ("seed", 10, "inside config"),
        ("chapter_id", "ch1", "chapter_id"),
        ("chain_reset", True, "chain_reset"),
    ):
        top = tmp_path / f"top_{key}.json"
        top.write_text(json.dumps({
            "config": {key: val},
            "pages": [{"page_id": "p1", "scan_path": str(scan), "crops": []}],
        }), encoding="utf-8")
        with pytest.raises(FrozenStoreError, match=needle):
            load_pages_json(top)

    for idx, (payload, needle) in enumerate([
        (None, "root must be a JSON object"),
        (["not-an-object"], "root must be a JSON object"),
        ({"config": None, "pages": [{"page_id": "p1", "scan_path": str(scan), "crops": []}]},
         "config must be a JSON object"),
        ({"config": "bad", "pages": [{"page_id": "p1", "scan_path": str(scan), "crops": []}]},
         "config must be a JSON object"),
        ({"pages": [None]}, "JSON object"),
        ({"pages": ["p1"]}, "JSON object"),
    ]):
        bad = tmp_path / f"malformed_{idx}.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(FrozenStoreError, match=needle):
            load_pages_json(bad)

    bad_json = tmp_path / "invalid.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(FrozenStoreError, match="failed to load pages.json"):
        load_pages_json(bad_json)


def test_pages_json_rejects_duplicates(tmp_path):
    scan = tmp_path / "scan.png"
    scan.write_bytes(b"png")
    dup = {"pages": [{"page_id": "p1", "scan_path": str(scan), "crops": []},
                     {"page_id": "p1", "scan_path": str(scan), "crops": []}]}
    path = tmp_path / "pages.json"
    path.write_text(json.dumps(dup), encoding="utf-8")
    with pytest.raises(FrozenStoreError, match="duplicate"):
        load_pages_json(path)
