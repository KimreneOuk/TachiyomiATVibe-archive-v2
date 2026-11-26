"""Capture support: evidence-based warm labeling, contention checks, model
capabilities introspection, separate-process GPU sampling, and ingest of
the REAL pipeline.artifacts RunArtifacts schema.

No GPU calls, no server: RunArtifacts is pure file writing, HTTP/nvidia-smi
functions are injected, and the engine is only exercised through its offline
capture manifest here.
"""
import threading
import time
from types import SimpleNamespace

import pytest

from pipeline.artifacts import RunArtifacts
from sandbox.capture import (CONTENTION_DISCLOSURE, CaptureRefused,
                             check_contention, collect_model_capabilities,
                             ingest_artifacts)
from sandbox.frozen_store import FrozenStore, FrozenStoreError
from sandbox.render_crops import encode_png
from sandbox.vram_sampler import GpuPeakSampler, poll_nvidia_smi
from sandbox.warm_state import WarmEvidence, collect_evidence, warm_label
from sandbox_fixtures import synth_raw, synth_scan


# ---- evidence-based warm labeling ------------------------------------------

def COLD(**kw) -> WarmEvidence:
    base = dict(flux_warm=False, flux_warm_age_secs=None,
                mcv2enh_resident=False, mcv2official_resident=False,
                generations_this_session=0, external_cold_verified=True)
    base.update(kw)
    return WarmEvidence(**base)


def test_cold_requires_external_verification_and_all_cold():
    assert warm_label(COLD()) == "cold"
    # Even with flux_warm=False, unverified external ComfyUI stays 'unknown'
    assert warm_label(COLD(external_cold_verified=False)) == "unknown"


def test_first_page_is_not_automatically_cold():
    assert warm_label(COLD(flux_warm=None)) == "unknown"
    assert warm_label(COLD(mcv2enh_resident=True)) == "unknown"
    assert warm_label(COLD(mcv2official_resident=True)) == "unknown"
    assert warm_label(COLD(generations_this_session=1)) == "unknown"


def test_warm_from_flux_flag_only():
    assert warm_label(COLD(flux_warm=True)) == "warm"


class _Fake:
    def __init__(self, warm=None, resident=True, age=None):
        self._warm, self._resident, self._age = warm, resident, age

    def warm(self):
        return self._warm

    def warm_age_secs(self):
        return self._age

    def resident(self):
        return self._resident


def test_collect_evidence_honest_without_external_cold():
    # Fresh local engine reports warm() == False; without external verification
    # flux_warm stays None ('unknown') so cold is never manufactured.
    ev = collect_evidence(
        _Fake(warm=False), _Fake(resident=False), _Fake(resident=False),
        generations_this_session=0,
        comfy_system_stats={"devices": [{"type": "cuda", "vram_free": 4 * 1024**3,
                                         "vram_total": 8 * 1024**3}]},
        server_health={"engines": {"flux2klein": {"warm": True}}},
        external_cold_verified=False,
    )
    assert ev.local_flux_warm_hint is False
    assert ev.flux_warm is None
    assert ev.comfy_vram_free_mb == 4096
    assert ev.comfy_vram_total_mb == 8192
    assert ev.server_flux_warm_hint is True
    assert warm_label(ev) == "unknown"

    # With external cold verification explicitly supplied, cold is accepted.
    ev_cold = collect_evidence(
        _Fake(warm=False), _Fake(resident=False), _Fake(resident=False),
        generations_this_session=0, external_cold_verified=True,
    )
    assert ev_cold.flux_warm is False
    assert warm_label(ev_cold) == "cold"

    # Session generation > 0 with local warm hint == True -> warm.
    ev_warm = collect_evidence(
        _Fake(warm=True, age=2.5), _Fake(resident=False), _Fake(resident=False),
        generations_this_session=1,
    )
    assert ev_warm.flux_warm is True
    assert ev_warm.flux_warm_age_secs == 2.5
    assert warm_label(ev_warm) == "warm"

    assert warm_label(collect_evidence(None, None, None, 0)) == "unknown"


def test_collect_evidence_survives_raising_engines():
    class Boom:
        def warm(self):
            raise RuntimeError("comfy down")

        def resident(self):
            raise RuntimeError("comfy down")

    ev = collect_evidence(Boom(), Boom(), Boom(), 0)
    assert ev.flux_warm is None and warm_label(ev) == "unknown"


# ---- point-in-time contention detection (fail closed) ----------------------

def _fake_http(responses):
    def _get(url, timeout=3.0):
        val = responses.get(url)
        if val is None:
            raise ConnectionError(f"no mock for {url}")
        if isinstance(val, Exception):
            raise val
        return val
    return _get


def _ok_json(payload, status_code=200):
    return SimpleNamespace(status_code=status_code, json=lambda: payload)


def test_check_contention_idle_and_discloses_non_atomic():
    res = check_contention(
        "127.0.0.1:8188",
        server_address="127.0.0.1:8760",
        http_get=_fake_http({
            "http://127.0.0.1:8188/queue": _ok_json({"queue_running": [], "queue_pending": []}),
            "http://127.0.0.1:8188/system_stats": _ok_json({"devices": [{"type": "cuda", "vram_free": 1000, "vram_total": 2000}]}),
            "http://127.0.0.1:8760/api/health": _ok_json({"queue_depth": 0, "busy": False, "engines": {}}),
            "http://127.0.0.1:8760/api/status": _ok_json({"comfy_connected": True, "comfy_address": "127.0.0.1:8188"}),
        }),
    )
    assert res["atomic"] is False
    assert res["safe_claim"] == "non_atomic_point_in_time_only"
    assert res["disclosure"] == CONTENTION_DISCLOSURE
    assert "Studio" in res["disclosure"]
    assert res["comfy_queue"] == {"address": "127.0.0.1:8188", "running": 0, "pending": 0}
    assert res["server_health"]["queue_depth"] == 0
    assert res["server_health"]["busy"] is False
    assert res["server_status"]["comfy_connected"] is True


def test_check_contention_fails_closed_when_busy_or_unobservable():
    base = {
        "http://127.0.0.1:8188/queue": _ok_json({"queue_running": [], "queue_pending": []}),
        "http://127.0.0.1:8188/system_stats": _ok_json({"devices": []}),
        "http://127.0.0.1:8760/api/health": _ok_json({"queue_depth": 0, "busy": False, "engines": {}}),
        "http://127.0.0.1:8760/api/status": _ok_json({"comfy_connected": True}),
    }

    # 0. Empty / omitted comfy_address or server_address without allow_no_server
    with pytest.raises(CaptureRefused, match="ComfyUI address"):
        check_contention("  ", server_address="127.0.0.1:8760", http_get=_fake_http(base))
    for empty_srv in (None, "", "   "):
        with pytest.raises(CaptureRefused, match="Server address is required"):
            check_contention("127.0.0.1:8188", server_address=empty_srv,
                             allow_no_server=False, http_get=_fake_http(base))
        ok_empty = check_contention("127.0.0.1:8188", server_address=empty_srv,
                                    allow_no_server=True, http_get=_fake_http(base))
        assert ok_empty["server_health"]["reachable"] is False

    # 1. ComfyUI running
    m1 = {**base, "http://127.0.0.1:8188/queue": _ok_json({"queue_running": [["id1"]], "queue_pending": []})}
    with pytest.raises(CaptureRefused, match="ComfyUI busy"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760", http_get=_fake_http(m1))

    # 2. ComfyUI pending
    m2 = {**base, "http://127.0.0.1:8188/queue": _ok_json({"queue_running": [], "queue_pending": [["id2"]]})}
    with pytest.raises(CaptureRefused, match="ComfyUI busy"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760", http_get=_fake_http(m2))

    # 3. ComfyUI queue unreachable / malformed
    m3 = {**base, "http://127.0.0.1:8188/queue": ConnectionError("refused")}
    with pytest.raises(CaptureRefused, match="queue unobservable"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760", http_get=_fake_http(m3))
    m3b = {**base, "http://127.0.0.1:8188/queue": _ok_json({"unexpected": 1})}
    with pytest.raises(CaptureRefused, match="malformed"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760", http_get=_fake_http(m3b))

    # 4. ComfyUI system_stats unobservable
    m4 = {**base, "http://127.0.0.1:8188/system_stats": _ok_json({}, status_code=503)}
    with pytest.raises(CaptureRefused, match="system_stats"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760", http_get=_fake_http(m4))

    # 5a. Server busy=True even when queue_depth==0 (running job popped from queue)
    m5_busy = {**base, "http://127.0.0.1:8760/api/health": _ok_json({"queue_depth": 0, "busy": True, "engines": {}})}
    with pytest.raises(CaptureRefused, match="busy=True"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760",
                         allow_no_server=True, http_get=_fake_http(m5_busy))

    # 5b. Older server / malformed health missing boolean 'busy' -> fail closed
    for bad_health in (
        {"queue_depth": 0, "engines": {}},
        {"queue_depth": 0, "busy": None, "engines": {}},
        {"queue_depth": 0, "busy": 0, "engines": {}},
        {"queue_depth": 0, "busy": "false", "engines": {}},
    ):
        mh = {**base, "http://127.0.0.1:8760/api/health": _ok_json(bad_health)}
        with pytest.raises(CaptureRefused, match="busy"):
            check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760",
                             allow_no_server=True, http_get=_fake_http(mh))

    # 5c. Server queue_depth > 0 (fails even when allow_no_server=True)
    m5 = {**base, "http://127.0.0.1:8760/api/health": _ok_json({"queue_depth": 1, "busy": False, "engines": {}})}
    with pytest.raises(CaptureRefused, match="queue_depth=1"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760",
                         allow_no_server=True, http_get=_fake_http(m5))

    # 6. Server unreachable fails unless allow_no_server=True
    m6 = {k: v for k, v in base.items() if "8760" not in k}
    with pytest.raises(CaptureRefused, match="Server health unobservable"):
        check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760",
                         allow_no_server=False, http_get=_fake_http(m6))
    ok_standalone = check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760",
                                     allow_no_server=True, http_get=_fake_http(m6))
    assert ok_standalone["server_health"]["reachable"] is False

    # 7. Server /api/status must strictly report comfy_connected === True
    for bad_status in (
        {"comfy_connected": False},
        {},
        {"comfy_connected": None},
        {"comfy_connected": 1},
        {"comfy_connected": "true"},
    ):
        m7 = {**base, "http://127.0.0.1:8760/api/status": _ok_json(bad_status)}
        with pytest.raises(CaptureRefused, match="comfy_connected"):
            check_contention("127.0.0.1:8188", server_address="127.0.0.1:8760", http_get=_fake_http(m7))


def test_collect_model_capabilities_reflects_live_modules():
    from config import F2_ENCODERS, F2_ENGINES, PROMPT_DEFAULT
    from engines.flux2_klein import DRAFT_SOURCES, DRAFT_STYLES, MAX_REFS, REFINE_MAX_MEGAPIXELS, REFINE_STEPS

    caps = collect_model_capabilities()
    assert caps["engines"] == dict(F2_ENGINES)
    assert caps["encoders"] == dict(F2_ENCODERS)
    assert caps["prompt_default"] == PROMPT_DEFAULT
    assert caps["draft_sources"] == list(DRAFT_SOURCES)
    assert caps["draft_styles"] == list(DRAFT_STYLES)
    assert caps["max_refs"] == MAX_REFS
    assert caps["bounds"]["steps"]["refine_effective_steps"] == REFINE_STEPS
    assert caps["bounds"]["megapixels"]["refine_max_megapixels"] == REFINE_MAX_MEGAPIXELS
    assert caps["capture_constraints"] == {"panel_mode": False, "capture_raw": True}
    assert any(p["id"] == "legacy_v0" and p["available"] for p in caps["pipelines"])
    assert caps["draft_subpass_capabilities"]["mcv2enh"]["accepts_palette"] is True
    assert caps["draft_subpass_capabilities"]["mcv2official"]["accepts_palette"] is False


# ---- separate-process GPU peak sampling ------------------------------------

def test_measured_peak_is_labeled_device_wide():
    calls = {"n": 0}

    def poll():
        calls["n"] += 1
        return {0: (5000 + calls["n"], 8192)}

    s = GpuPeakSampler(interval_s=0.01, poll_fn=poll)
    s.start()
    time.sleep(0.08)
    s.stop()
    r = s.report()
    assert r["gpu_peak"] == "measured"
    assert r["gpu_index"] == "unselected"
    assert r["gpu_peak_used_mb"] >= 5001
    assert "device-wide" in r["gpu_peak_method"]
    assert "not attributable" in r["scope_note"]


def test_gpu_peak_sampler_concurrent_locking():
    counter = {"n": 0}

    def poll():
        counter["n"] += 1
        return {0: (1000 + counter["n"], 8192), 1: (2000 + counter["n"], 16000)}

    s = GpuPeakSampler(interval_s=0.002, poll_fn=poll)
    errors = []

    def reader():
        try:
            for _ in range(100):
                t1 = time.monotonic()
                s.report()
                s.window_peak_mb(t1 - 1.0, t1)
        except Exception as exc:
            errors.append(exc)

    s.start()
    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    s.stop()
    assert errors == []
    assert s.report()["gpu_peak"] == "measured"


def test_selected_gpu_is_verified_not_assumed():
    """F7: --gpu-index must select AND verify — the returned index has to
    match, and the report names the device instead of 'unselected'."""
    s = GpuPeakSampler(poll_fn=lambda: {1: (3000, 16000)}, gpu_id=1)
    s._samples = {1: [{"t": 0.0, "used_mb": 3000, "total_mb": 16000}]}
    r = s.report()
    assert r["gpu_index"] == 1
    assert r["gpu_peak_used_mb"] == 3000
    assert r["per_gpu_peak_used_mb"] == {1: 3000}

    # verification happens inside poll_nvidia_smi: -i 1 answered with index
    # 0 must raise, never pass silently
    from sandbox import vram_sampler

    class FakeRun:
        stdout = "0, 100, 8192\n"

    orig = vram_sampler.subprocess.run
    vram_sampler.subprocess.run = lambda *a, **k: FakeRun()
    try:
        with pytest.raises(ValueError, match="device identity"):
            vram_sampler.poll_nvidia_smi(gpu_id=1)
    finally:
        vram_sampler.subprocess.run = orig


def test_unselected_multi_gpu_reports_per_index_no_silent_first():
    """F7: without a selection every listed GPU is sampled; the top-line
    peak is explicitly the max across GPUs, per-GPU values included."""
    s = GpuPeakSampler(poll_fn=lambda: {0: (100, 8192), 1: (9000, 16000)})
    s._samples = {0: [{"t": 0.0, "used_mb": 100, "total_mb": 8192}],
                  1: [{"t": 0.0, "used_mb": 9000, "total_mb": 16000}]}
    r = s.report()
    assert r["gpu_index"] == "unselected"
    assert r["per_gpu_peak_used_mb"] == {0: 100, 1: 9000}
    assert r["gpu_peak_used_mb"] == 9000
    assert "max across all listed GPUs" in r["scope_note"]


def test_unavailable_when_binary_missing():
    def poll():
        raise FileNotFoundError("nvidia-smi not found")

    s = GpuPeakSampler(interval_s=0.01, poll_fn=poll)
    s.start()
    time.sleep(0.05)
    s.stop()
    r = s.report()
    assert r["gpu_peak"] == "unavailable"
    assert "nvidia-smi not found" in r["gpu_peak_reason"]
    assert "gpu_peak_used_mb" not in r  # no invented numbers


def test_window_peak_attributes_pages():
    s = GpuPeakSampler(poll_fn=lambda: {0: (0, 0)})
    s._samples = {0: [{"t": 1.0, "used_mb": 4000, "total_mb": 8192},
                      {"t": 2.0, "used_mb": 6000, "total_mb": 8192},
                      {"t": 3.0, "used_mb": 5000, "total_mb": 8192}],
                  1: [{"t": 1.5, "used_mb": 9000, "total_mb": 16000}]}
    assert s.window_peak_mb(0.0, 1.5, gpu_index=0) == 4000
    assert s.window_peak_mb(1.5, 2.5, gpu_index=0) == 6000
    assert s.window_peak_mb(10.0, 11.0, gpu_index=0) is None
    assert s.window_peak_mb(1.0, 2.0) == 9000        # unselected: max across GPUs


def test_poll_nvidia_smi_parses_indexed_csv(monkeypatch):
    """The real parser against canned CSV — identity comes from nvidia-smi's
    own index column; thousands separators and multi-GPU listings handled;
    no binary invoked."""
    from sandbox import vram_sampler

    class FakeRun:
        stdout = "0, 7,564, 8,151\n"

    monkeypatch.setattr(vram_sampler.subprocess, "run", lambda *a, **k: FakeRun())
    assert poll_nvidia_smi() == {0: (7564, 8151)}

    class FakeRunMulti:
        stdout = "0, 100, 8192\n1, 6,000, 16,000\n"

    monkeypatch.setattr(vram_sampler.subprocess, "run", lambda *a, **k: FakeRunMulti())
    assert poll_nvidia_smi() == {0: (100, 8192), 1: (6000, 16000)}

    class FakeRunSelected:
        stdout = "1, 6,000, 16,000\n"

    monkeypatch.setattr(vram_sampler.subprocess, "run", lambda *a, **k: FakeRunSelected())
    assert poll_nvidia_smi(gpu_id=1) == {1: (6000, 16000)}


# ---- ingest against the REAL pipeline.artifacts schema ----------------------

def _captured_run(runs_dir) -> tuple[RunArtifacts, bytes, bytes, bytes]:
    ra = RunArtifacts(runs_dir)
    raw = encode_png(synth_raw(synth_scan(), scale=0.5))
    final = encode_png(synth_scan())
    ra.set_page_mode("full")
    ra.capture_flux_raw(raw)
    ra.record_seed(99)
    draft = encode_png(synth_scan())
    name = f"mcv2enh_draft_{ra.run_id}.png"
    (runs_dir / name).write_bytes(draft)
    ra.register_existing("mcv2_raw", f"/runs/{name}", label="mcv2enh_draft")
    return ra, raw, draft, final


def test_ingest_real_runartifacts_manifest(tmp_path):
    """Schema verification: the sandbox consumes a REAL RunArtifacts
    manifest (the same shape bench jobs expose as result.artifacts) with a
    byte-exact provenance chain."""
    ra, raw, draft, final = _captured_run(tmp_path / "stages")
    manifest = ra.manifest()
    assert manifest["page_mode"] == "full" and manifest["seed"] == 99

    scan = encode_png(synth_scan())
    store = FrozenStore.create(tmp_path / "bundle", "ingest", {}, {})
    ingest_artifacts(store, "p1", scan_bytes=scan,
                     returned_bytes=final, manifest=manifest)

    page = store.manifest["pages"]["p1"]
    assert page["captured"]["raw_flux"]["stage_id"] == "flux_raw"
    assert page["captured"]["raw_flux"]["source_run_id"] == ra.run_id
    assert page["captured"]["raw_flux"]["seed"] == 99
    assert page["captured"]["draft"]["stage_id"] == "mcv2_raw"
    assert page["captured"]["shipped"]["stage_id"] == "final"
    assert page["references"] == []
    assert page["references_status"]["state"] == "none_requested"
    assert page["palette"] is None
    assert page["refs_fingerprint"] is None
    assert page["hints_fingerprint"] is None
    # byte-exact preservation, verbatim from the capture side
    assert (tmp_path / "bundle" / "pages" / "p1" / "raw_flux.png").read_bytes() == raw
    assert (tmp_path / "bundle" / "pages" / "p1" / "draft.png").read_bytes() == draft
    assert (tmp_path / "bundle" / "pages" / "p1" / "shipped.png").read_bytes() == final
    FrozenStore.load(store.root)  # hash-verified reload


def test_ingest_records_refs_palette_hints_effective_and_seed_zero(tmp_path):
    stages = tmp_path / "stages"
    stages.mkdir(parents=True, exist_ok=True)
    ra = RunArtifacts(stages)
    raw = encode_png(synth_raw(synth_scan(), scale=0.5))
    final = encode_png(synth_scan())
    pal_card = b"palette-card-png"
    (stages / "draftstages_aa_palette.png").write_bytes(pal_card)
    ra.set_page_mode("full")
    ra.capture_flux_raw(raw)
    ra.record_seed(0)
    ra.register_existing("palette", "/runs/draftstages_aa_palette.png", label="palette")
    manifest = ra.manifest()

    scan = encode_png(synth_scan())
    ref_bytes = encode_png(synth_scan())
    store = FrozenStore.create(tmp_path / "bundle", "refs", {}, {})
    ingest_artifacts(
        store,
        "p1",
        scan_bytes=scan,
        returned_bytes=final,
        manifest=manifest,
        meta={
            "seed": 0,
            "palette_refs": 1,
            "palette": {"source": "test", "palette": {"hair": "#112233"}, "swatches": {}},
            "refs_fingerprint": "rfp-abc",
            "effective": {"steps": 5, "megapixels": 0.8, "seed": 0, "draft_refine": True},
            "workflow_sha256s": ["wf-123"],
            "draft": {"engine": "mcv2enh", "hints_fingerprint": "hfp-xyz", "stages": []},
        },
        submitted_params={"steps": 2, "megapixels": 1.0, "seed": 0, "draft_refine": True},
        seed_source="cli --seed",
        references=[("ref_0.png", ref_bytes, "/orig/cover.png")],
    )
    page = store.manifest["pages"]["p1"]
    assert page["seed"] == 0
    assert page["refs_fingerprint"] == "rfp-abc"
    assert page["hints_fingerprint"] == "hfp-xyz"
    assert page["palette_refs_count"] == 1
    assert page["palette"]["palette"] == {"hair": "#112233"}
    assert page["references_status"] == {
        "state": "applied",
        "requested_count": 1,
        "decoded_count": 1,
        "consumed_count": 1,
        "palette_applied": True,
        "draft_hints_applied": True,
        "reasons": [],
    }
    assert page["workflow_sha256s"] == ["wf-123"]
    assert page["params"]["submitted"]["steps"] == 2
    assert page["params"]["effective"]["steps"] == 5
    assert page["params"]["seed_source"] == "cli --seed"
    assert (tmp_path / "bundle" / "pages" / "p1" / "palette_card.png").read_bytes() == pal_card
    assert (tmp_path / "bundle" / "pages" / "p1" / "refs" / "ref_0.png").read_bytes() == ref_bytes
    FrozenStore.load(store.root)


def test_ingest_flags_unconsumed_partial_and_unknown_requested_references(tmp_path):
    """Requested references that yielded no/empty palette, partially decoded,
    were ignored by engine/draft, or lacked draft_refine/hints metadata must
    be explicitly flagged — never silently reported as applied."""
    ra, _raw, _draft, final = _captured_run(tmp_path / "stages")
    manifest = ra.manifest()
    scan = encode_png(synth_scan())
    valid_ref = encode_png(synth_scan())
    refs = [("ref_0.png", valid_ref, "/orig/cover.png")]

    # 1a. No palette / empty palette dicts -> not_consumed (never applied)
    for bad_pal in (None, {}, {"source": "test", "palette": {}, "swatches": {}}):
        s_nopal = FrozenStore.create(tmp_path / f"b_nopal_{id(bad_pal)}", "nopal", {}, {})
        st_nopal = ingest_artifacts(
            s_nopal, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
            meta={"palette_refs": 1, "refs_fingerprint": "rfp", "palette": bad_pal},
            references=refs,
        )
        assert st_nopal["state"] == "not_consumed"
        assert st_nopal["palette_applied"] is False
        assert any("no usable colour palette" in r for r in st_nopal["reasons"])

    # 1b. Undecodable ref bytes despite palette_refs=1 -> not_consumed (0 decoded)
    s_corrupt = FrozenStore.create(tmp_path / "b_corrupt", "corrupt", {}, {})
    st_corrupt = ingest_artifacts(
        s_corrupt, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
        meta={"palette_refs": 1, "refs_fingerprint": "rfp",
              "palette": {"source": "test", "palette": {"hair": "#112233"}}},
        references=[("ref_0.png", b"not-an-image", "/orig/corrupt.png")],
    )
    assert st_corrupt["state"] == "not_consumed"
    assert st_corrupt["decoded_count"] == 0
    assert st_corrupt["consumed_count"] == 0
    assert any("decoded as valid images" in r for r in st_corrupt["reasons"])

    # 1c. Partially decoded refs (1 valid + 1 undecodable) -> partial even if palette_refs == 2
    s_part_dec = FrozenStore.create(tmp_path / "b_part_dec", "part_dec", {}, {})
    st_part_dec = ingest_artifacts(
        s_part_dec, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
        meta={"palette_refs": 2, "refs_fingerprint": "rfp",
              "palette": {"source": "test", "palette": {"hair": "#112233"}}},
        references=[
            ("ref_0.png", valid_ref, "/orig/good.png"),
            ("ref_1.png", b"bad-bytes", "/orig/bad.png"),
        ],
    )
    assert st_part_dec["state"] == "partial"
    assert st_part_dec["requested_count"] == 2
    assert st_part_dec["decoded_count"] == 1
    assert st_part_dec["consumed_count"] == 1
    assert any("1/2 requested reference(s) decoded" in r for r in st_part_dec["reasons"])

    # 2. Engine returned palette_refs=0 despite requested ref
    s_zero = FrozenStore.create(tmp_path / "b_zero", "zero", {}, {})
    st_zero = ingest_artifacts(
        s_zero, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
        meta={"palette_refs": 0},
        references=refs,
    )
    assert st_zero["state"] == "not_consumed"
    assert st_zero["consumed_count"] == 0
    assert any("palette_refs=0" in r for r in st_zero["reasons"])

    # 3a. Engine omitted palette_refs / refs_fingerprint -> unknown
    s_unk = FrozenStore.create(tmp_path / "b_unk", "unk", {}, {})
    st_unk = ingest_artifacts(
        s_unk, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
        meta=None, references=refs,
    )
    assert st_unk["state"] == "unknown"
    assert any("omitted palette_refs/refs_fingerprint" in r for r in st_unk["reasons"])

    # 3b. Palette present, valid ref decoded, but draft_refine/hints unknown -> unknown (not applied)
    s_unk_draft = FrozenStore.create(tmp_path / "b_unk_draft", "unk_draft", {}, {})
    st_unk_draft = ingest_artifacts(
        s_unk_draft, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
        meta={
            "palette_refs": 1,
            "refs_fingerprint": "rfp",
            "palette": {"source": "test", "palette": {"hair": "#112233"}},
        },
        references=refs,
    )
    assert st_unk_draft["state"] == "unknown"
    assert st_unk_draft["palette_applied"] is True
    assert st_unk_draft["draft_hints_applied"] is None
    assert any("draft_refine / draft hints status unknown" in r for r in st_unk_draft["reasons"])

    # 4. mcv2official ignored palette in draft pass -> partial with reason
    s_off = FrozenStore.create(tmp_path / "b_off", "off", {}, {})
    st_off = ingest_artifacts(
        s_off, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
        meta={
            "palette_refs": 1,
            "refs_fingerprint": "rfp",
            "palette": {"source": "test", "palette": {"hair": "#112233"}},
            "effective": {"draft_refine": True, "draft_source": "mcv2official"},
            "draft": {"palette": "ignored: the plain MCV2 draft has no hint channel"},
        },
        references=refs,
    )
    assert st_off["state"] == "partial"
    assert st_off["palette_applied"] is True
    assert st_off["draft_hints_applied"] is False
    assert any("ignored:" in r for r in st_off["reasons"])

    # 5. mcv2enh produced no hints_fingerprint (e.g. CLIP unavailable) -> partial
    s_nohint = FrozenStore.create(tmp_path / "b_nohint", "nohint", {}, {})
    st_nohint = ingest_artifacts(
        s_nohint, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
        meta={
            "palette_refs": 1,
            "refs_fingerprint": "rfp",
            "palette": {"source": "test", "palette": {"hair": "#112233"}},
            "effective": {"draft_refine": True, "draft_source": "mcv2enh"},
            "draft": {"engine": "mcv2enh"},
        },
        references=refs,
    )
    assert st_nohint["state"] == "partial"
    assert st_nohint["draft_hints_applied"] is False
    assert any("no hints_fingerprint" in r for r in st_nohint["reasons"])


def test_ingest_refuses_chained_or_unrecorded_refs(tmp_path):
    ra, _raw, _draft, final = _captured_run(tmp_path / "stages")
    manifest = ra.manifest()
    scan = encode_png(synth_scan())

    s1 = FrozenStore.create(tmp_path / "b1", "chained", {}, {})
    with pytest.raises(FrozenStoreError, match="chapter ref chaining"):
        ingest_artifacts(
            s1, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
            meta={"chained": True, "palette_refs": 1, "refs_fingerprint": "rfp"},
            references=[("ref_0.png", b"ref", None)],
        )

    s2 = FrozenStore.create(tmp_path / "b2", "missing_ref_bytes", {}, {})
    with pytest.raises(FrozenStoreError, match="without captured reference bytes"):
        ingest_artifacts(
            s2, "p1", scan_bytes=scan, returned_bytes=final, manifest=manifest,
            meta={"chained": False, "palette_refs": 1, "refs_fingerprint": "rfp"},
            references=[],
        )


def test_ingest_refuses_panel_mode(tmp_path):
    """Panel passes emit flux_raw_panel_N and no full-page raw — the sandbox
    refuses rather than fabricating one (contract v3)."""
    ra = RunArtifacts(tmp_path / "stages")
    ra.set_page_mode("panel")
    ra.capture_flux_raw(encode_png(synth_raw(synth_scan(), scale=0.25)))
    manifest = ra.manifest()
    assert manifest["page_mode"] == "panel"
    store = FrozenStore.create(tmp_path / "bundle", "panel", {}, {})
    with pytest.raises(FrozenStoreError, match="panel"):
        ingest_artifacts(store, "p1", scan_bytes=b"s",
                         returned_bytes=b"f", manifest=manifest)


def test_ingest_refuses_byte_count_mismatch(tmp_path):
    ra, _raw, _draft, _final = _captured_run(tmp_path / "stages")
    manifest = ra.manifest()
    raw_entry = next(e for e in manifest["captured"] if e["stage"] == "flux_raw")
    (tmp_path / "stages" / raw_entry["path"]).write_bytes(b"tampered")
    store = FrozenStore.create(tmp_path / "bundle", "tamper", {}, {})
    with pytest.raises(FrozenStoreError, match="byte count mismatch"):
        ingest_artifacts(store, "p1", scan_bytes=b"s",
                         returned_bytes=b"f", manifest=manifest)


def test_ingest_tolerates_missing_draft_stage(tmp_path):
    """A stage with capture_error (or missing path) is an honest gap: the
    bundle still captures scan + raw_flux + shipped."""
    ra, raw, _draft, final = _captured_run(tmp_path / "stages")
    manifest = ra.manifest()
    for e in manifest["captured"]:
        if e["stage"] == "mcv2_raw":
            e["capture_error"] = "file vanished"
            e.pop("path", None)
    scan = encode_png(synth_scan())
    store = FrozenStore.create(tmp_path / "bundle", "gap", {}, {})
    ingest_artifacts(store, "p1", scan_bytes=scan,
                     returned_bytes=final, manifest=manifest)
    assert "draft" not in store.manifest["pages"]["p1"]["captured"]
    FrozenStore.load(store.root)


def test_ingest_maps_input_page_and_crosschecks_bytes(tmp_path):
    """The capture side now records input_page (bw_orig as the engine
    received it). Ingest keys it to the bundle's scan and refuses a
    mismatch against the pages.json bytes — the vetted input must be what
    the engine actually got, byte for byte."""
    ra = RunArtifacts(tmp_path / "stages")
    scan_arr = synth_scan()
    scan = encode_png(scan_arr)
    raw = encode_png(synth_raw(scan_arr, scale=0.5))
    ra.set_page_mode("full")
    ra.capture_input_page(scan)
    ra.capture_flux_raw(raw)
    ra.record_seed(5)
    manifest = ra.manifest()

    store = FrozenStore.create(tmp_path / "bundle", "inpg", {}, {})
    ingest_artifacts(store, "p1", scan_bytes=scan,
                     returned_bytes=b"shipped-bytes", manifest=manifest)
    page = store.manifest["pages"]["p1"]
    assert page["captured"]["scan"]["stage_id"] == "input_page"
    assert page["captured"]["scan"]["source_run_id"] == ra.run_id
    assert page["captured"]["scan"]["seed"] == 5
    assert (tmp_path / "bundle" / "pages" / "p1" / "scan.png").read_bytes() == scan
    FrozenStore.load(store.root)

    store2 = FrozenStore.create(tmp_path / "bundle2", "inpg2", {}, {})
    with pytest.raises(FrozenStoreError, match="did not receive the vetted"):
        ingest_artifacts(store2, "p1", scan_bytes=b"tampered-or-wrong-page",
                         returned_bytes=b"f", manifest=manifest)
