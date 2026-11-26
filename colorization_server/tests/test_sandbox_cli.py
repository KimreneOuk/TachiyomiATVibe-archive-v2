"""Sandbox CLI end-to-end: bundle initialization + provenance (Finding 1),
derive/report determinism, stage alignment (Finding 4), capture refusal,
real capture call wiring (with fakes, CPU-only), contention/parking guards,
subset derivation integrity, and real-subprocess CLI flows on synthetic fixtures.

The engine is exercised through its offline capture seam (FakeComfy
supplies bytes; RunArtifacts writes the manifest exactly as in
production). No GPU, no server, no ComfyUI anywhere in this file.
"""
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import pipeline
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, MAX_REFS
from sandbox import benchmark, capture
from sandbox.capture import CaptureRefused, ingest_artifacts, run_capture
from sandbox.frozen_store import FrozenStore, FrozenStoreError, load_pages_json
from sandbox.render_crops import encode_png
from sandbox_fixtures import synth_raw, synth_scan

# repo root of the pipeline package — the read-only dependency set
REPO_SERVER = Path(pipeline.__file__).resolve().parents[1]
# root of the sandbox package under test (scratch during review fixes)
SANDBOX_ROOT = Path(benchmark.__file__).resolve().parents[1]

OUT_PNG = encode_png(synth_raw(synth_scan(), scale=0.5))


class FakeComfyClient:
    """Mirrors the parity-suite fake: no ComfyUI, no models."""
    server_address = "fake:8188"
    base_url = "http://fake:8188"

    def __init__(self):
        self.uploads = []
        self.workflows = []
        self.free_calls = 0

    def is_healthy(self, timeout=5.0):
        return True

    def upload_bytes(self, data, name_hint="input.png"):
        self.uploads.append((name_hint, data))
        return name_hint

    def queue_prompt(self, workflow):
        self.workflows.append(json.loads(json.dumps(workflow)))
        return "pid"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        return {"filename": "out.png", "type": "output"}

    def fetch_image(self, img):
        return OUT_PNG

    def interrupt(self):
        return True

    def free_memory(self):
        self.free_calls += 1


class FakeDraftModelService:
    """CPU-only stand-in for Mcv2OfficialService / Mcv2EnhService."""

    def __init__(self, label: str, out_png: bytes):
        self.label = label
        self.out_png = out_png
        self.park_calls: list[str] = []
        self.run_calls: list = []

    def park(self, device: str) -> None:
        self.park_calls.append(device)

    def resident(self) -> bool:
        return False

    def run(self, image_bytes: bytes, params, progress, stage_sink=None):
        self.run_calls.append(params)
        if stage_sink is not None:
            stage_sink("mcv2_raw", synth_raw(synth_scan(), scale=0.5))
        return {"engine": self.label, "mode": "fake"}, self.out_png


def _fake_idle_http():
    def _ok(payload):
        return SimpleNamespace(status_code=200, json=lambda: payload)

    def _get(url: str, timeout: float = 3.0):
        if url.endswith("/queue"):
            return _ok({"queue_running": [], "queue_pending": []})
        if url.endswith("/system_stats"):
            return _ok({"devices": [{"type": "cuda",
                                     "vram_free": 6 * 1024 ** 3,
                                     "vram_total": 8 * 1024 ** 3}]})
        if url.endswith("/api/health"):
            return _ok({"queue_depth": 0, "busy": False,
                        "engines": {"flux2klein": {"warm": False}}})
        if url.endswith("/api/status"):
            return _ok({"comfy_connected": True, "comfy_address": "fake:8188"})
        raise AssertionError(f"unexpected URL probed: {url}")

    return _get


def _cli(args: list[str]) -> subprocess.CompletedProcess:
    """Run the real CLI module as a subprocess, with the repo resolvable
    via PYTHONPATH (scratch-safe) and no bytecode writes."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_SERVER) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-B", "-m", "sandbox.benchmark", *args],
                          capture_output=True, text=True, cwd=SANDBOX_ROOT, env=env)


def _captured_bundle(root: Path, tmp: Path, page_ids: tuple[str, ...] = ("p1",)) -> Path:
    """A bundle created through the REAL init path (unless the caller
    already initialized it), populated through the real engine capture
    seam."""
    if not (root / "manifest.json").is_file():
        benchmark.run_init(root, "e2e-bench")
    inputs = tmp / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    pages_entries = []
    for idx, pid in enumerate(page_ids):
        stages = tmp / f"stages_{pid}_{idx}"
        stages.mkdir()
        scan = synth_scan()
        scan_png = encode_png(scan)

        engine = Flux2KleinEngine(FakeComfyClient(),
                                  workflow_path=REPO_SERVER / "workflows" / "workflow_api_img2img.json",
                                  refine_workflow_path=REPO_SERVER / "workflows" / "workflow_api_refine.json",
                                  draft_providers={}, artifacts_runs_dir=stages)
        params = Flux2KleinParams(draft_refine=False, panel_mode=False,
                                  capture_raw=True, seed=42)
        meta, shipped = engine.run(scan_png, params, lambda *a, **k: None)
        manifest = meta["artifacts"]
        assert manifest["seed"] == 42 and manifest["page_mode"] == "full"

        store = FrozenStore.load(root)
        ingest_artifacts(store, pid, scan_bytes=scan_png,
                         returned_bytes=shipped, manifest=manifest)
        store.sync()

        scan_path = inputs / f"scan_{pid}.png"
        scan_path.write_bytes(scan_png)
        pages_entries.append({
            "page_id": pid, "scan_path": str(scan_path),
            "crops": [{"label": "face", "x": 140, "y": 160, "w": 48, "h": 48},
                      {"label": "tone", "x": 20, "y": 40, "w": 48, "h": 48}],
        })
    pages_json = tmp / "pages.json"
    pages_json.write_text(json.dumps({"pages": pages_entries}), encoding="utf-8")
    return pages_json


@pytest.fixture()
def bundle(tmp_path):
    root = tmp_path / "bundle"
    pages_json = _captured_bundle(root, tmp_path)
    return root, pages_json


def test_init_records_provenance(tmp_path):
    """Finding 1: the CLI initializes a fresh bundle with creation
    provenance — host info and the exact repo source hashes."""
    root = tmp_path / "fresh"
    assert benchmark.main(["init", "--bundle", str(root),
                           "--bench-id", "prov-1"]) == 0
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bench_id"] == "prov-1"
    assert manifest["provenance"]["repo_dir"] == str(REPO_SERVER)
    recorded = manifest["provenance"]["repo_sources"]
    assert recorded["engines/draft_chroma.py"] == hashlib.sha256(
        (REPO_SERVER / "engines" / "draft_chroma.py").read_bytes()).hexdigest()
    for rel in ("config.py", "comfy/client.py", "engines/cover_hints.py",
                "engines/clip_device.py", "pipeline/run_snapshot.py",
                "sandbox/vram_sampler.py"):
        assert rel in recorded
    assert manifest["host"]["python"]


def test_derive_records_drift_without_refusing(tmp_path):
    """Source drift is explicit, never a refusal (coordinator design note):
    newer restoration code must be re-derivable against the exact frozen
    FLUX output. metrics.json names its own (derive-time) sources; the
    manifest records the created-vs-derived pair."""
    root = tmp_path / "bundle"
    pages_json = _captured_bundle(root, tmp_path)
    real_hash = hashlib.sha256(
        (REPO_SERVER / "engines" / "draft_chroma.py").read_bytes()).hexdigest()
    store = FrozenStore.load(root)
    store.manifest["provenance"]["repo_sources"]["engines/draft_chroma.py"] = "old-version-sha"
    store.sync()

    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0  # NOT refused
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    deriv = metrics["derivation"]
    assert deriv["restoration_sources"]["engines/draft_chroma.py"] == real_hash
    store = FrozenStore.load(root)
    sources = store.manifest["derivations"][store.manifest["latest_derivation"]]["sources"]
    assert sources["bundle_creation"]["engines/draft_chroma.py"] == "old-version-sha"
    assert sources["drift_vs_creation"]["engines/draft_chroma.py"] == {
        "created_with": "old-version-sha", "derived_with": real_hash}
    assert store.manifest["derive_env"]["source_drift"]["engines/draft_chroma.py"] == {
        "created_with": "old-version-sha", "derived_with": real_hash}

    assert benchmark.main(["report", "--bundle", str(root)]) == 0
    assert "source drift" in (root / "report.md").read_text(encoding="utf-8")

    # a re-derive after sources match creation again clears the drift note
    store.manifest["provenance"]["repo_sources"]["engines/draft_chroma.py"] = real_hash
    store.sync()
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    store = FrozenStore.load(root)
    assert "source_drift" not in store.manifest.get("derive_env", {})


def test_derivation_id_covers_implementation_code(tmp_path, monkeypatch):
    """Coordinator requirement: the identity must move when ANY output-
    affecting code changes — sandbox implementation included, not just
    shipped restoration sources."""
    real = benchmark.derivation_inputs()
    base_id = benchmark._derivation_id(real)

    def impl_edited():
        return {k: (v + "edited" if k == "sandbox/metrics.py" else v)
                for k, v in real.items()}

    monkeypatch.setattr(benchmark, "derivation_inputs", impl_edited)
    edited_id = benchmark._derivation_id(impl_edited())
    assert edited_id != base_id
    assert benchmark._derivation_id(real) == base_id  # stable when nothing changes

    def capture_side_only():
        # capture-side drift does NOT move the derivation identity
        return {k: (v + "cap" if k == "pipeline/artifacts.py" else v)
                for k, v in real.items()}

    monkeypatch.setattr(benchmark, "derivation_inputs", capture_side_only)
    assert benchmark._derivation_id(capture_side_only()) == base_id


def test_restore_iteration_on_frozen_bundle(tmp_path, monkeypatch, capsys):
    """The core workflow the coordinator protected: capture once, then
    derive with CHANGED restoration sources on the SAME frozen raws. The
    new version derives successfully with a loud warning; the previous
    version's results stay archived (nothing overwritten); both metrics
    carry the same raw hash, so the comparison remains valid."""
    root = tmp_path / "bundle"
    pages_json = _captured_bundle(root, tmp_path)
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    store = FrozenStore.load(root)
    id1 = store.manifest["latest_derivation"]
    m1_path = root / "derivations" / id1 / "metrics.json"
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    raw_hash = m1["pages"]["p1"]["V0"]["input_bytes_sha256"]["raw_flux"]

    # simulate a restoration-code edit: only the derivation-affecting hash changes
    real_prov = benchmark.source_provenance()
    real_deriv = benchmark.derivation_sources()
    real_inputs = benchmark.derivation_inputs()

    def v2_prov():
        return {k: (v + "v2" if k == "engines/draft_chroma.py" else v)
                for k, v in real_prov.items()}

    def v2_deriv():
        return {k: (v + "v2" if k == "engines/draft_chroma.py" else v)
                for k, v in real_deriv.items()}

    def v2_inputs():
        return {k: (v + "v2" if k == "engines/draft_chroma.py" else v)
                for k, v in real_inputs.items()}

    monkeypatch.setattr(benchmark, "source_provenance", v2_prov)
    monkeypatch.setattr(benchmark, "derivation_sources", v2_deriv)
    monkeypatch.setattr(benchmark, "derivation_inputs", v2_inputs)
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    out = capsys.readouterr().out
    assert "WARNING" in out and "derivation version changed" in out

    store = FrozenStore.load(root)
    id2 = store.manifest["latest_derivation"]
    assert id2 != id1
    # v1 results untouched — never overwritten by a different version
    assert json.loads(m1_path.read_text(encoding="utf-8")) == m1
    m2 = json.loads((root / "derivations" / id2 / "metrics.json").read_text(encoding="utf-8"))
    assert store.manifest["derivations"][id2]["previous_derivation"] == id1
    assert m2["derivation"]["restoration_sources"]["engines/draft_chroma.py"] != \
        m1["derivation"]["restoration_sources"]["engines/draft_chroma.py"]
    # the identity payload is fully self-describing: restoration + implementation
    # sources recorded in the artifact; id changes when EITHER side changes
    inputs = {**m2["derivation"]["restoration_sources"],
              **m2["derivation"]["implementation_sources"]}
    assert benchmark._derivation_id(inputs) == id2
    assert "sandbox/metrics.py" in m2["derivation"]["implementation_sources"]
    # same frozen raw in both versions: comparability retained
    assert m2["pages"]["p1"]["V0"]["input_bytes_sha256"]["raw_flux"] == raw_hash
    assert json.loads((root / "metrics.json").read_text(encoding="utf-8")) == m2

    assert benchmark.main(["report", "--bundle", str(root)]) == 0
    report = (root / "report.md").read_text(encoding="utf-8")
    assert id2[:8] in report and f"{len(store.manifest['derivations'])} recorded" in report

    # re-derive under the same (v2) version: byte-identical snapshot
    snap = (root / "derivations" / id2 / "metrics.json").read_bytes()
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    assert (root / "derivations" / id2 / "metrics.json").read_bytes() == snap
    assert "unchanged" in capsys.readouterr().out


def test_derive_subset_integrity_and_relative_strip_path(tmp_path, monkeypatch):
    """1. Re-deriving a different page subset under the same deriv_id refuses
    upfront without mutating manifest/files.
    2. Deriving a subset under a NEW deriv_id scopes metrics strictly to the
    derived subset (never inheriting stale pages from a prior derivation).
    3. report.md uses bundle-relative path for strip_full.png."""
    root = tmp_path / "bundle"
    pages_both = _captured_bundle(root, tmp_path, page_ids=("p1", "p2"))
    doc_both = json.loads(pages_both.read_text(encoding="utf-8"))
    pages_one = tmp_path / "pages_one.json"
    pages_one.write_text(json.dumps({"pages": [doc_both["pages"][0]]}), encoding="utf-8")

    assert benchmark.main(["derive", "--bundle", str(root), "--pages", str(pages_both)]) == 0
    store = FrozenStore.load(root)
    id1 = store.manifest["latest_derivation"]
    assert set(json.loads((root / "metrics.json").read_text(encoding="utf-8"))["pages"]) == {"p1", "p2"}

    # Same deriv_id with subset ["p1"] must refuse upfront (rc == 2), leaving
    # manifest["metrics"] and derivations[id1] intact.
    assert benchmark.main(["derive", "--bundle", str(root), "--pages", str(pages_one)]) == 2
    store = FrozenStore.load(root)
    assert store.manifest["derivations"][id1]["pages"] == ["p1", "p2"]
    assert set(store.manifest["metrics"]) == {"p1", "p2"}

    # New deriv_id with subset ["p1"] writes ONLY {"p1"} (no stale "p2")
    real_inputs = benchmark.derivation_inputs()
    monkeypatch.setattr(
        benchmark, "derivation_inputs",
        lambda: {k: (v + "v2" if k == "sandbox/metrics.py" else v)
                 for k, v in real_inputs.items()},
    )
    assert benchmark.main(["derive", "--bundle", str(root), "--pages", str(pages_one)]) == 0
    store = FrozenStore.load(root)
    id2 = store.manifest["latest_derivation"]
    assert id2 != id1
    m2_root = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    m2_arch = json.loads((root / "derivations" / id2 / "metrics.json").read_text(encoding="utf-8"))
    m1_arch = json.loads((root / "derivations" / id1 / "metrics.json").read_text(encoding="utf-8"))
    assert set(m2_root["pages"]) == {"p1"}
    assert set(m2_arch["pages"]) == {"p1"}
    assert set(m1_arch["pages"]) == {"p1", "p2"}
    assert set(store.manifest["metrics"]) == {"p1"}

    assert benchmark.main(["report", "--bundle", str(root)]) == 0
    rep = (root / "report.md").read_text(encoding="utf-8")
    assert f"](derivations/{id2}/renders/p1/strip_full.png)" in rep
    assert root.as_posix() not in rep


def test_cli_e2e_init_derive_report(tmp_path):
    """Full offline CLI flow in real subprocesses on synthetic fixtures:
    init a new bundle, ingest a captured page, derive, report, and derive
    again — metrics.json byte-identical across processes."""
    root = tmp_path / "bundle"
    r = _cli(["init", "--bundle", str(root), "--bench-id", "e2e"])
    assert r.returncode == 0, r.stderr
    assert (root / "manifest.json").is_file()
    recorded = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert recorded["provenance"]["repo_sources"]  # real provenance, not {}

    pages_json = _captured_bundle(root, tmp_path)
    r = _cli(["derive", "--bundle", str(root), "--pages", str(pages_json)])
    assert r.returncode == 0, r.stderr
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(metrics["pages"]["p1"]) == {"V0", "V1", "V2", "V3", "V4", "V5", "V6"}
    v0 = metrics["pages"]["p1"]["V0"]
    assert v0["restore_fidelity"] == 1.0
    assert v0["hue_kept_raw"]["share"] is not None      # Finding 3 fixed
    assert isinstance(v0["edge_halo"], dict)            # Finding 2 fixed
    deriv_id = metrics["derivation"]["id"]
    assert (root / "derivations" / deriv_id / "metrics.json").is_file()

    r = _cli(["report", "--bundle", str(root)])
    assert r.returncode == 0, r.stderr
    report_text = (root / "report.md").read_text(encoding="utf-8")
    assert "hue_kept_raw" in report_text and "ring_chroma_drop" in report_text
    assert f"derivations/{deriv_id}/renders/p1/strip_full.png" in report_text
    assert f"derivations/{deriv_id}/renders/p1/crop_face.png" in report_text

    snap = metrics_path.read_bytes()
    r = _cli(["derive", "--bundle", str(root), "--pages", str(pages_json)])
    assert r.returncode == 0, r.stderr
    assert metrics_path.read_bytes() == snap  # cross-process determinism


def test_engine_capture_produces_byte_exact_raw(bundle):
    """The engine's own flux_raw capture is byte-identical to what
    FakeComfyClient returned — the raw the engine restored FROM."""
    root, _ = bundle
    assert (root / "pages" / "p1" / "raw_flux.png").read_bytes() == OUT_PNG


def test_derive_aligns_mismatched_stages_and_records_interpolation(tmp_path):
    """Finding 4: draft/prepared images at native inference resolution must
    be explicitly aligned to the scan before metrics, with the interpolation
    recorded — never an implicit (or crashing) assumption."""
    root = tmp_path / "bundle"
    pages_json = _captured_bundle(root, tmp_path)
    page_dir = root / "pages" / "p1"
    scan = synth_scan()
    half = synth_raw(scan, scale=0.5)                   # 128x100 vs 256x200
    (page_dir / "draft.png").write_bytes(encode_png(half))
    big = cv2.resize(half, (400, 512), interpolation=cv2.INTER_CUBIC)
    (page_dir / "refine_input.png").write_bytes(encode_png(big))

    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    store = FrozenStore.load(root)
    alignment = store.manifest["pages"]["p1"]["alignment"]
    assert alignment["raw_flux"] == "lanczos4-upscale"       # synth raw is half-res
    assert alignment["draft"] == "lanczos4-upscale"
    assert alignment["refine_input"] == "area-downscale"
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    for vid in metrics["pages"]["p1"]:
        assert metrics["pages"]["p1"][vid]["hue_kept_prepared"] is not None


def test_derive_report_determinism(bundle):
    root, pages_json = bundle
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["pages"]["p1"]) == {"V0", "V1", "V2", "V3", "V4", "V5", "V6"}
    assert metrics["pages"]["p1"]["V0"]["restore_fidelity"] == 1.0
    deriv_id = metrics["derivation"]["id"]
    assert metrics["derivation"]["restoration_sources"]["engines/draft_chroma.py"] == \
        hashlib.sha256(
            (REPO_SERVER / "engines" / "draft_chroma.py").read_bytes()).hexdigest()
    store_check = FrozenStore.load(root)
    src = store_check.manifest["derivations"][deriv_id]["sources"]
    assert src["all_repo_sources"]["engines/draft_chroma.py"] == \
        hashlib.sha256(
            (REPO_SERVER / "engines" / "draft_chroma.py").read_bytes()).hexdigest()
    snap_metrics = (root / "metrics.json").read_bytes()
    deriv_dir = root / "derivations" / deriv_id

    def variants():
        return {f.name: f.read_bytes()
                for f in (deriv_dir / "variants" / "p1").glob("*.png")}
    snap_variants = variants()

    assert benchmark.main(["report", "--bundle", str(root)]) == 0
    report_text = (root / "report.md").read_text(encoding="utf-8")
    assert "V0" in report_text and "warm label" in report_text
    for crop in ("crop_face.png", "crop_tone.png"):
        assert (deriv_dir / "renders" / "p1" / crop).is_file()
        assert f"derivations/{deriv_id}/renders/p1/{crop}" in report_text

    # second derive under the SAME derivation: byte-identical everything
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    assert (root / "metrics.json").read_bytes() == snap_metrics
    assert variants() == snap_variants


def test_capture_auto_inits_fresh_bundle(tmp_path, monkeypatch, bundle):
    """Finding 1: capture on a fresh path initializes the bundle first
    (monkeypatched engine session & contention HTTP — no GPU, no ComfyUI)."""
    _, pages_json = bundle
    fresh = tmp_path / "fresh_capture"
    monkeypatch.setattr(capture, "_default_http_get", _fake_idle_http())
    monkeypatch.setattr(benchmark, "run_capture",
                        lambda *a, **k: {"pages": {},
                                         "gpu": {"gpu_peak": "unavailable"}})
    assert benchmark.main(["capture", "--bundle", str(fresh),
                           "--pages", str(pages_json),
                           "--allow-gpu-capture"]) == 0
    manifest = json.loads((fresh / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["provenance"]["repo_sources"]


def test_capture_refusal_precedes_init(tmp_path, bundle):
    """Refusal ordering: a fresh bundle path is NOT created when the GPU
    gate OR config/pages validation refuses — no side effects on refusal."""
    _, pages_json = bundle
    fresh = tmp_path / "refused_fresh"
    assert benchmark.main(["capture", "--bundle", str(fresh),
                           "--pages", str(pages_json)]) == 2
    assert not fresh.exists()

    # Invalid CLI config (--steps 5) with --allow-gpu-capture must NOT create bundle
    fresh_bad_cfg = tmp_path / "refused_bad_cfg"
    assert benchmark.main(["capture", "--bundle", str(fresh_bad_cfg),
                           "--pages", str(pages_json),
                           "--steps", "5",
                           "--allow-gpu-capture"]) == 2
    assert not fresh_bad_cfg.exists()

    # Invalid --pages path or malformed pages.json must NOT create bundle
    fresh_bad_pages = tmp_path / "refused_bad_pages"
    bad_pages = tmp_path / "bad_pages.json"
    bad_pages.write_text(json.dumps({
        "pages": [{"page_id": "p1", "scan_path": "nonexistent.png", "crops": []}],
    }), encoding="utf-8")
    assert benchmark.main(["capture", "--bundle", str(fresh_bad_pages),
                           "--pages", str(bad_pages),
                           "--allow-gpu-capture"]) == 2
    assert not fresh_bad_pages.exists()

    # Conflicting --seed and --seed-base must NOT create bundle
    fresh_seed_conflict = tmp_path / "refused_seed_conflict"
    assert benchmark.main(["capture", "--bundle", str(fresh_seed_conflict),
                           "--pages", str(pages_json),
                           "--seed", "1", "--seed-base", "10",
                           "--allow-gpu-capture"]) == 2
    assert not fresh_seed_conflict.exists()


def test_capture_cli_refuses_before_fresh_bundle_init_on_contention(tmp_path, monkeypatch, bundle):
    """Fresh bundle creation is skipped when pre-init contention check refuses
    (ComfyUI busy, server busy=True, or server unreachable); no model probing occurs."""
    _, pages_json = bundle
    build_calls = []
    monkeypatch.setattr(capture, "_build_engine", lambda *a, **k: build_calls.append(1))
    monkeypatch.setattr(capture, "collect_model_capabilities", lambda: (_ for _ in ()).throw(
        AssertionError("model capabilities must not be probed before clearance/idle check")))

    def _ok(payload):
        return SimpleNamespace(status_code=200, json=lambda: payload)

    # 1. ComfyUI busy
    monkeypatch.setattr(
        capture, "_default_http_get",
        lambda url, timeout=3.0: _ok({"queue_running": [["busy"]], "queue_pending": []})
        if url.endswith("/queue") else _fake_idle_http()(url, timeout),
    )
    fresh_comfy = tmp_path / "fresh_comfy_busy"
    assert benchmark.main([
        "capture", "--bundle", str(fresh_comfy),
        "--pages", str(pages_json), "--allow-gpu-capture",
    ]) == 2
    assert not fresh_comfy.exists()

    # 2. Server busy=True
    monkeypatch.setattr(
        capture, "_default_http_get",
        lambda url, timeout=3.0: _ok({"queue_depth": 0, "busy": True, "engines": {}})
        if url.endswith("/api/health") else _fake_idle_http()(url, timeout),
    )
    fresh_srv_busy = tmp_path / "fresh_srv_busy"
    assert benchmark.main([
        "capture", "--bundle", str(fresh_srv_busy),
        "--pages", str(pages_json), "--allow-gpu-capture",
    ]) == 2
    assert not fresh_srv_busy.exists()

    # 3. Server unreachable (without --allow-no-server)
    def _unreachable_srv(url: str, timeout: float = 3.0):
        if "/api/" in url:
            raise ConnectionError("server down")
        return _fake_idle_http()(url, timeout)

    monkeypatch.setattr(capture, "_default_http_get", _unreachable_srv)
    fresh_srv_down = tmp_path / "fresh_srv_down"
    assert benchmark.main([
        "capture", "--bundle", str(fresh_srv_down),
        "--pages", str(pages_json), "--allow-gpu-capture",
    ]) == 2
    assert not fresh_srv_down.exists()
    assert build_calls == []


def test_run_capture_real_wiring_refs_noref_seed_zero_and_no_unload(tmp_path, monkeypatch):
    """End-to-end CPU-only test of REAL capture wiring:
    run_capture -> Flux2KleinEngine.run(..., refs=...) -> DraftService ->
    AuthorPaletteStore -> FrozenStore -> derive -> report.
    Covers both explicit ref page and explicit no-ref page with seed=0,
    verifies no ComfyUI free_memory/unload, honest warm_label='unknown',
    non-atomic contention disclosure, model capabilities, and local parking."""
    from engines import clip_device, cover_palette, draft_service
    from engines.cover_hints import HintPoint
    from engines.draft_service import DraftService

    root = tmp_path / "bundle"
    benchmark.run_init(root, "wiring-test")
    store = FrozenStore.load(root)

    scan = synth_scan()
    scan_png = encode_png(scan)
    # Colorful reference cover so tile fallback produces real swatches on CPU
    cover_bgr = np.zeros((160, 160, 3), dtype=np.uint8)
    cover_bgr[:, :80] = (200, 120, 40)
    cover_bgr[:, 80:] = (40, 80, 210)
    ref_png = encode_png(cover_bgr)

    scan_path = tmp_path / "scan.png"
    ref_path = tmp_path / "cover.png"
    scan_path.write_bytes(scan_png)
    ref_path.write_bytes(ref_png)

    pages_doc = {
        "seed": 0,
        "config": {"draft_style": "shonen", "kv_cache": True},
        "pages": [
            {
                "page_id": "p_ref",
                "scan_path": str(scan_path),
                "ref_path": str(ref_path),
                "crops": [{"label": "face", "x": 100, "y": 40, "w": 48, "h": 48}],
            },
            {
                "page_id": "p_noref",
                "scan_path": str(scan_path),
                "ref_path": None,
                "crops": [{"label": "face", "x": 100, "y": 40, "w": 48, "h": 48}],
            },
        ],
    }
    pages_json = tmp_path / "pages.json"
    pages_json.write_text(json.dumps(pages_doc), encoding="utf-8")
    specs = load_pages_json(pages_json)

    comfy = FakeComfyClient()
    draft_out = encode_png(synth_raw(scan, scale=0.5))
    official_svc = FakeDraftModelService("mcv2official", draft_out)
    enh_svc = FakeDraftModelService("mcv2enh", draft_out)

    clip_park_calls: list[str] = []

    @contextmanager
    def _fake_clip_active():
        yield SimpleNamespace(available=False)

    monkeypatch.setattr(clip_device, "active", _fake_clip_active)
    monkeypatch.setattr(cover_palette, "active", _fake_clip_active)
    monkeypatch.setattr(clip_device, "park", lambda dev: clip_park_calls.append(dev))
    monkeypatch.setattr(
        draft_service,
        "cover_hint_points",
        lambda page_bgr, classifier, pal, diagnostic_sink=None: [
            HintPoint(x=32, y=40, rgb=(210, 120, 60), patch=12, label="clothing")
        ],
    )

    def _fake_build(stages_dir: Path, comfy_address: str | None = None):
        draft = DraftService(official_svc, enh_svc, runs_dir=stages_dir)
        eng = Flux2KleinEngine(
            comfy,
            workflow_path=REPO_SERVER / "workflows" / "workflow_api_img2img.json",
            refine_workflow_path=REPO_SERVER / "workflows" / "workflow_api_refine.json",
            draft_providers=draft.providers,
            artifacts_runs_dir=stages_dir,
        )
        draft.make_room = eng.make_room
        return eng, official_svc, enh_svc

    monkeypatch.setattr(capture, "_build_engine", _fake_build)

    session = run_capture(
        store,
        specs,
        allow_gpu=True,
        comfy_address="fake:8188",
        server_address="fake:8760",
        gpu_index=0,
        http_get=_fake_idle_http(),
        gpu_poll_fn=lambda gpu_id=None: {0: (4096, 8192)},
    )
    store.manifest["capture_session"] = session
    store.sync()

    # Never evict shared ComfyUI models
    assert comfy.free_calls == 0

    # Local models parked on CPU
    assert "cpu" in enh_svc.park_calls
    assert "cpu" in official_svc.park_calls
    assert "cpu" in clip_park_calls

    # Session metadata
    assert session["contention_check"]["atomic"] is False
    assert "disclosure" in session["contention_check"]
    assert session["model_capabilities"]["max_refs"] == MAX_REFS
    assert session["gpu"]["gpu_peak"] == "measured"

    # Page 1: explicit ref, palette, hints, seed=0, post-clamp effective params
    p_ref = store.manifest["pages"]["p_ref"]
    assert p_ref["seed"] == 0
    assert p_ref["params"]["seed_source"] == "pages.json"
    assert p_ref["params"]["submitted"]["seed"] == 0
    assert p_ref["params"]["submitted"]["steps"] == 2
    assert p_ref["params"]["effective"]["steps"] == 5          # refine clamp
    assert p_ref["params"]["effective"]["megapixels"] == 0.8   # refine clamp
    assert p_ref["params"]["effective"]["kv_cache"] is True
    assert p_ref["params"]["effective"]["draft_style"] == "shonen"
    assert p_ref["warm_label"] == "unknown"
    assert p_ref["warm_evidence"]["external_cold_verified"] is False
    assert p_ref["vram"]["comfy_vram_free_mb"] == 6144
    assert p_ref["vram"]["comfy_vram_total_mb"] == 8192
    assert len(p_ref["references"]) == 1
    assert (root / p_ref["references"][0]["relpath"]).read_bytes() == ref_png
    assert p_ref["references_status"]["state"] == "applied"
    assert p_ref["references_status"]["decoded_count"] == 1
    assert p_ref["refs_fingerprint"]
    assert p_ref["hints_fingerprint"]
    assert p_ref["palette"] is not None and p_ref["palette"]["palette"]
    assert p_ref["palette_refs_count"] == 1
    assert p_ref["workflow_sha256s"]
    assert (root / "pages" / "p_ref" / "palette_card.png").is_file()
    assert enh_svc.run_calls[0].ref_hints
    assert enh_svc.run_calls[0].style == "shonen"

    # Page 2: explicit no-ref case -> nulls/empty explicit
    p_noref = store.manifest["pages"]["p_noref"]
    assert p_noref["seed"] == 0
    assert p_noref["references"] == []
    assert p_noref["references_status"]["state"] == "none_requested"
    assert p_noref["refs_fingerprint"] is None
    assert p_noref["hints_fingerprint"] is None
    assert p_noref["palette"] is None
    assert p_noref["palette_refs_count"] == 0
    assert enh_svc.run_calls[1].ref_hints is None
    assert enh_svc.run_calls[1].hints is True

    # Verify tamper check, derive, and report on the captured bundle
    FrozenStore.load(root)
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    assert benchmark.main(["report", "--bundle", str(root)]) == 0
    report_txt = (root / "report.md").read_text(encoding="utf-8")
    assert "contention check (non-atomic=True)" in report_txt
    assert "model capabilities & bounds" in report_txt
    assert "references_status=" in report_txt
    assert p_ref["refs_fingerprint"] in report_txt
    assert p_ref["hints_fingerprint"] in report_txt


def test_run_capture_selectable_mcv2official_no_refine_and_error_parking(tmp_path, monkeypatch):
    """Covers draft_source='mcv2official' (incl. flagging partial ref status
    when refs are supplied), draft_refine=False, and verifies that local
    in-process models park back to CPU in `finally` on error while never
    calling comfy.free_memory()."""
    from engines import clip_device, cover_palette
    from engines.draft_service import DraftService

    root = tmp_path / "bundle"
    benchmark.run_init(root, "official-and-err")
    store = FrozenStore.load(root)

    scan = synth_scan()
    scan_png = encode_png(scan)
    scan_path = tmp_path / "scan.png"
    scan_path.write_bytes(scan_png)
    cover_bgr = np.zeros((160, 160, 3), dtype=np.uint8)
    cover_bgr[:, :80] = (200, 120, 40)
    cover_bgr[:, 80:] = (40, 80, 210)
    ref_path = tmp_path / "cover.png"
    ref_path.write_bytes(encode_png(cover_bgr))

    pages_json = tmp_path / "pages.json"
    pages_json.write_text(json.dumps({
        "pages": [{"page_id": "p1", "scan_path": str(scan_path),
                   "ref_path": str(ref_path), "crops": []}],
    }), encoding="utf-8")
    specs = load_pages_json(pages_json)

    comfy = FakeComfyClient()
    draft_out = encode_png(synth_raw(scan, scale=0.5))
    official_svc = FakeDraftModelService("mcv2official", draft_out)
    enh_svc = FakeDraftModelService("mcv2enh", draft_out)
    clip_park_calls: list[str] = []

    @contextmanager
    def _fake_clip_active():
        yield SimpleNamespace(available=False)

    monkeypatch.setattr(clip_device, "active", _fake_clip_active)
    monkeypatch.setattr(cover_palette, "active", _fake_clip_active)
    monkeypatch.setattr(clip_device, "park", lambda dev: clip_park_calls.append(dev))

    def _build(stages_dir: Path, comfy_address: str | None = None):
        draft = DraftService(official_svc, enh_svc, runs_dir=stages_dir)
        eng = Flux2KleinEngine(
            comfy,
            workflow_path=REPO_SERVER / "workflows" / "workflow_api_img2img.json",
            refine_workflow_path=REPO_SERVER / "workflows" / "workflow_api_refine.json",
            draft_providers=draft.providers,
            artifacts_runs_dir=stages_dir,
        )
        return eng, official_svc, enh_svc

    monkeypatch.setattr(capture, "_build_engine", _build)

    # 1. Selectable draft_source='mcv2official' with ref -> partial ref status
    sess1 = run_capture(
        store, specs,
        seed=7,
        capture_config={"draft_source": "mcv2official"},
        allow_gpu=True,
        comfy_address="fake:8188",
        server_address="fake:8760",
        http_get=_fake_idle_http(),
        gpu_poll_fn=lambda gpu_id=None: {0: (2048, 8192)},
    )
    assert len(official_svc.run_calls) == 1
    assert len(enh_svc.run_calls) == 0
    assert comfy.free_calls == 0
    ref_st = sess1["pages"]["p1"]["references_status"]
    assert ref_st["state"] == "partial"
    assert ref_st["palette_applied"] is True
    assert ref_st["draft_hints_applied"] is False
    assert any("ignored:" in r for r in ref_st["reasons"])

    # 2. draft_refine=False on a second page
    pages2 = tmp_path / "pages2.json"
    pages2.write_text(json.dumps({
        "pages": [{"page_id": "p2", "scan_path": str(scan_path), "crops": []}],
    }), encoding="utf-8")
    run_capture(
        store, load_pages_json(pages2),
        seed=8,
        capture_config={"draft_refine": False},
        allow_gpu=True,
        comfy_address="fake:8188",
        server_address="fake:8760",
        http_get=_fake_idle_http(),
        gpu_poll_fn=lambda gpu_id=None: {0: (2048, 8192)},
    )
    assert store.manifest["pages"]["p2"]["params"]["effective"]["draft_refine"] is False
    assert store.manifest["pages"]["p2"]["params"]["effective"]["steps"] == 2

    # 3. On-error local parking without ComfyUI eviction (new page p3)
    pages3 = tmp_path / "pages3.json"
    pages3.write_text(json.dumps({
        "pages": [{"page_id": "p3", "scan_path": str(scan_path), "crops": []}],
    }), encoding="utf-8")
    official_svc.park_calls.clear()
    enh_svc.park_calls.clear()
    clip_park_calls.clear()

    def _boom_build(stages_dir: Path, comfy_address: str | None = None):
        eng, off, enh = _build(stages_dir, comfy_address=comfy_address)
        monkeypatch.setattr(eng, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        return eng, off, enh

    monkeypatch.setattr(capture, "_build_engine", _boom_build)
    with pytest.raises(RuntimeError, match="boom"):
        run_capture(
            store, load_pages_json(pages3),
            seed=9,
            allow_gpu=True,
            comfy_address="fake:8188",
            server_address="fake:8760",
            http_get=_fake_idle_http(),
            gpu_poll_fn=lambda gpu_id=None: {0: (2048, 8192)},
        )
    assert enh_svc.park_calls == ["cpu"]
    assert official_svc.park_calls == ["cpu"]
    assert clip_park_calls == ["cpu"]
    assert comfy.free_calls == 0


def test_run_capture_early_failure_and_contention_cleanup_order(tmp_path, monkeypatch):
    """Contention check runs BEFORE capture_stages/ mkdir or _build_engine;
    exceptions in _build_engine, collect_model_capabilities, or sampler.start
    still trigger finally parking and sampler.stop cleanly."""
    from engines import clip_device
    from engines.draft_service import DraftService

    root = tmp_path / "bundle"
    benchmark.run_init(root, "early-cleanup")
    store = FrozenStore.load(root)
    scan = tmp_path / "scan.png"
    scan.write_bytes(encode_png(synth_scan()))
    pages_json = tmp_path / "pages.json"
    pages_json.write_text(json.dumps({
        "pages": [{"page_id": "p1", "scan_path": str(scan), "crops": []}],
    }), encoding="utf-8")
    specs = load_pages_json(pages_json)

    # 1. Contention failure precedes mkdir(capture_stages) & _build_engine
    build_calls = []
    monkeypatch.setattr(capture, "_build_engine", lambda *a, **k: build_calls.append(1))
    with pytest.raises(CaptureRefused):
        run_capture(
            store, specs, allow_gpu=True,
            comfy_address="fake:8188", server_address="fake:8760",
            http_get=lambda url, timeout=3.0: SimpleNamespace(
                status_code=200,
                json=lambda: {"queue_running": [["busy"]], "queue_pending": []},
            ),
        )
    assert build_calls == []
    assert not (root / "capture_stages").exists()

    # 2. _build_engine failure still parks clip_device
    clip_parks = []
    monkeypatch.setattr(clip_device, "park", lambda dev: clip_parks.append(dev))
    monkeypatch.setattr(capture, "_build_engine",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("build-boom")))
    with pytest.raises(RuntimeError, match="build-boom"):
        run_capture(
            store, specs, allow_gpu=True,
            comfy_address="fake:8188", server_address="fake:8760",
            http_get=_fake_idle_http(),
        )
    assert clip_parks == ["cpu"]

    # 3. collect_model_capabilities failure after _build_engine parks local services
    comfy = FakeComfyClient()
    draft_out = encode_png(synth_raw(synth_scan(), scale=0.5))
    official_svc = FakeDraftModelService("mcv2official", draft_out)
    enh_svc = FakeDraftModelService("mcv2enh", draft_out)

    def _ok_build(stages_dir: Path, comfy_address: str | None = None):
        draft = DraftService(official_svc, enh_svc, runs_dir=stages_dir)
        eng = Flux2KleinEngine(
            comfy,
            workflow_path=REPO_SERVER / "workflows" / "workflow_api_img2img.json",
            refine_workflow_path=REPO_SERVER / "workflows" / "workflow_api_refine.json",
            draft_providers=draft.providers,
            artifacts_runs_dir=stages_dir,
        )
        return eng, official_svc, enh_svc

    monkeypatch.setattr(capture, "_build_engine", _ok_build)
    monkeypatch.setattr(capture, "collect_model_capabilities",
                        lambda: (_ for _ in ()).throw(RuntimeError("caps-boom")))
    clip_parks.clear()
    with pytest.raises(RuntimeError, match="caps-boom"):
        run_capture(
            store, specs, allow_gpu=True,
            comfy_address="fake:8188", server_address="fake:8760",
            http_get=_fake_idle_http(),
        )
    assert enh_svc.park_calls == ["cpu"]
    assert official_svc.park_calls == ["cpu"]
    assert clip_parks == ["cpu"]

    # 4. sampler.start() failure stops sampler and parks services
    monkeypatch.setattr(capture, "collect_model_capabilities", lambda: {"max_refs": 3})
    sampler_stops = []

    class _BoomSampler:
        def __init__(self, **k):
            pass

        def start(self):
            raise RuntimeError("sampler-boom")

        def stop(self):
            sampler_stops.append(1)

        def report(self):
            return {"gpu_peak": "unavailable"}

    monkeypatch.setattr(capture, "GpuPeakSampler", _BoomSampler)
    official_svc.park_calls.clear()
    enh_svc.park_calls.clear()
    clip_parks.clear()
    with pytest.raises(RuntimeError, match="sampler-boom"):
        run_capture(
            store, specs, allow_gpu=True,
            comfy_address="fake:8188", server_address="fake:8760",
            http_get=_fake_idle_http(),
        )
    assert sampler_stops == [1]
    assert enh_svc.park_calls == ["cpu"]
    assert official_svc.park_calls == ["cpu"]
    assert clip_parks == ["cpu"]


def test_capture_cli_flags_wiring_and_upfront_validation(tmp_path, monkeypatch):
    """CLI forwards capture flags accurately and rejects conflicting, duplicate,
    already-captured, undecodable images, malformed configs, or out-of-bounds
    options up front BEFORE HTTP probes or engine creation."""
    root = tmp_path / "bundle"
    scan = tmp_path / "scan.png"
    scan.write_bytes(encode_png(synth_scan()))
    ref = tmp_path / "ref.png"
    ref.write_bytes(encode_png(synth_scan()))

    pages_json = tmp_path / "pages.json"
    pages_json.write_text(json.dumps({
        "pages": [{"page_id": "p1", "scan_path": str(scan), "crops": []}],
    }), encoding="utf-8")

    # 1. Verify CLI argument wiring to run_capture
    captured_kwargs = {}

    def _stub_run_capture(store, specs, **kwargs):
        captured_kwargs.update(kwargs)
        return {"pages": {}, "gpu": {"gpu_peak": "unavailable"}}

    monkeypatch.setattr(capture, "_default_http_get", _fake_idle_http())
    monkeypatch.setattr(benchmark, "run_capture", _stub_run_capture)
    rc = benchmark.main([
        "capture",
        "--bundle", str(root),
        "--pages", str(pages_json),
        "--allow-gpu-capture",
        "--seed", "123",
        "--engine", "nvfp4",
        "--encoder", "fp4",
        "--steps", "3",
        "--megapixels", "0.75",
        "--cfg", "1.5",
        "--no-draft-refine",
        "--draft-source", "mcv2official",
        "--draft-style", "seinen",
        "--kv-cache",
        "--server-address", "127.0.0.1:8760",
        "--allow-no-server",
    ])
    assert rc == 0
    assert captured_kwargs["seed"] == 123
    assert captured_kwargs["server_address"] == "127.0.0.1:8760"
    assert captured_kwargs["allow_no_server"] is True
    assert captured_kwargs["capture_config"] == {
        "engine": "nvfp4",
        "encoder": "fp4",
        "steps": 3,
        "megapixels": 0.75,
        "cfg": 1.5,
        "draft_refine": False,
        "draft_source": "mcv2official",
        "draft_style": "seinen",
        "kv_cache": True,
    }

    # 2. Upfront rejection before any HTTP probe or _build_engine
    monkeypatch.setattr(benchmark, "run_capture", run_capture)
    probe_calls = []

    def _forbidden_http(*a, **k):
        probe_calls.append(a)
        raise AssertionError("HTTP probe must not execute on invalid config")

    def _forbidden_build(*a, **k):
        raise AssertionError("_build_engine must not execute on invalid config")

    monkeypatch.setattr(capture, "_default_http_get", _forbidden_http)
    monkeypatch.setattr(capture, "_build_engine", _forbidden_build)
    store = FrozenStore.load(root)
    specs = load_pages_json(pages_json)

    # --seed + --seed-base together
    with pytest.raises(FrozenStoreError, match="either --seed or --seed-base"):
        run_capture(store, specs,
                    seed=1, seed_base=10, allow_gpu=True, http_get=_forbidden_http)

    # Duplicate page_ids in Python-constructed page list rejected before HTTP/engine
    with pytest.raises(FrozenStoreError, match="duplicate page_id"):
        run_capture(store, [specs[0], specs[0]],
                    allow_gpu=True, http_get=_forbidden_http)

    # Already-captured page_id in a multi-page set rejected before page 0 runs
    captured_root = tmp_path / "captured_bundle"
    cap_tmp = tmp_path / "cap_tmp"
    cap_tmp.mkdir()
    _captured_bundle(captured_root, cap_tmp, page_ids=("p1",))
    captured_store = FrozenStore.load(captured_root)
    p_new = SimpleNamespace(**{**vars(specs[0]), "page_id": "p_fresh"})
    with pytest.raises(FrozenStoreError, match="already captured"):
        run_capture(captured_store, [p_new, specs[0]],
                    allow_gpu=True, http_get=_forbidden_http)
    multi_pages_json = tmp_path / "pages_multi_collision.json"
    multi_pages_json.write_text(json.dumps({
        "pages": [
            {"page_id": "p_fresh", "scan_path": str(scan), "crops": []},
            {"page_id": "p1", "scan_path": str(scan), "crops": []},
        ],
    }), encoding="utf-8")
    assert benchmark.main([
        "capture", "--bundle", str(captured_root),
        "--pages", str(multi_pages_json), "--allow-gpu-capture",
    ]) == 2

    # Undecodable reference or scan file rejected preflight before HTTP/engine
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not-an-image")
    bad_ref_json = tmp_path / "pages_bad_ref.json"
    bad_ref_json.write_text(json.dumps({
        "pages": [{"page_id": "p_bad_ref", "scan_path": str(scan),
                   "ref_path": str(bad_img), "crops": []}],
    }), encoding="utf-8")
    with pytest.raises(FrozenStoreError, match="cannot be decoded"):
        run_capture(store, load_pages_json(bad_ref_json),
                    allow_gpu=True, http_get=_forbidden_http)
    assert benchmark.main([
        "capture", "--bundle", str(tmp_path / "never_created_bad_ref"),
        "--pages", str(bad_ref_json), "--allow-gpu-capture",
    ]) == 2
    assert not (tmp_path / "never_created_bad_ref").exists()

    bad_scan_json = tmp_path / "pages_bad_scan.json"
    bad_scan_json.write_text(json.dumps({
        "pages": [{"page_id": "p_bad_scan", "scan_path": str(bad_img), "crops": []}],
    }), encoding="utf-8")
    with pytest.raises(FrozenStoreError, match="cannot be decoded"):
        run_capture(store, load_pages_json(bad_scan_json),
                    allow_gpu=True, http_get=_forbidden_http)

    # Reject seed / chapter_id / chain_reset / malformed types inside capture_config or PageSpec.config
    for bad_cfg, match in [
        ("not-a-dict", "mapping or None"),
        ({"steps": None}, "cannot be null"),
        ({"steps": "2"}, "must be an integer"),
        ({"steps": True}, "must be an integer"),
        ({"megapixels": float("nan")}, "must be a finite number"),
        ({"kv_cache": "yes"}, "must be a boolean"),
        ({"draft_style": ""}, "non-empty string"),
        ({"steps": 5}, "steps must be 1-4"),
        ({"draft_source": "bogus"}, "draft_source"),
        ({"pipeline": "nonexistent"}, "unknown pipeline"),
        ({"seed": 5}, "not inside CLI config"),
        ({"chapter_id": "ch1"}, "chapter_id"),
        ({"chain_reset": True}, "chain_reset"),
    ]:
        with pytest.raises(FrozenStoreError, match=match):
            run_capture(store, specs,
                        capture_config=bad_cfg, allow_gpu=True, http_get=_forbidden_http)

    direct_spec_bad = [
        (SimpleNamespace(**{**vars(specs[0]), "config": None}), "PageSpec config must be a dict"),
        (SimpleNamespace(**{**vars(specs[0]), "config": "bad"}), "PageSpec config must be a dict"),
        (SimpleNamespace(**{**vars(specs[0]), "config": {"steps": None}}), "cannot be null"),
        (SimpleNamespace(**{**vars(specs[0]), "config": {"steps": "2"}}), "must be an integer"),
        (SimpleNamespace(**{**vars(specs[0]), "config": {"seed": 7}}), "PageSpec config"),
        (SimpleNamespace(**{**vars(specs[0]), "config": {"chapter_id": "ch1"}}), "chapter_id"),
        (SimpleNamespace(**{**vars(specs[0]), "config": {"chain_reset": True}}), "chain_reset"),
    ]
    for bad_spec, match in direct_spec_bad:
        with pytest.raises(FrozenStoreError, match=match):
            run_capture(store, [bad_spec], allow_gpu=True, http_get=_forbidden_http)

    # Conflicting PageSpec.seed vs CLI --seed, --seed-base, and PageSpec.config vs CLI config
    conflict_json = tmp_path / "pages_conflict.json"
    conflict_json.write_text(json.dumps({
        "pages": [{"page_id": "p1", "scan_path": str(scan), "seed": 50,
                   "config": {"draft_style": "shonen"}, "crops": []}],
    }), encoding="utf-8")
    with pytest.raises(FrozenStoreError, match="conflicting seed"):
        run_capture(store, load_pages_json(conflict_json),
                    seed=99, allow_gpu=True, http_get=_forbidden_http)
    with pytest.raises(FrozenStoreError, match="conflicting seed"):
        run_capture(store, load_pages_json(conflict_json),
                    seed_base=10, allow_gpu=True, http_get=_forbidden_http)
    with pytest.raises(FrozenStoreError, match="conflicting config"):
        run_capture(store, load_pages_json(conflict_json),
                    capture_config={"draft_style": "seinen"},
                    allow_gpu=True, http_get=_forbidden_http)

    # Matching seed_base + PageSpec.seed succeeds validation cleanly
    matched_params, matched_src = capture.validate_capture_request(
        load_pages_json(conflict_json), seed_base=50)[0]
    assert matched_params.seed == 50
    assert matched_src == "pages.json (matches cli --seed-base 50 + 0)"

    # Exceeding MAX_REFS
    over_refs = tmp_path / "pages_over_refs.json"
    over_refs.write_text(json.dumps({
        "pages": [{"page_id": "p1", "scan_path": str(scan),
                   "ref_paths": [str(ref)] * (MAX_REFS + 1), "crops": []}],
    }), encoding="utf-8")
    with pytest.raises(FrozenStoreError, match="references supported"):
        run_capture(store, load_pages_json(over_refs),
                    allow_gpu=True, http_get=_forbidden_http)

    assert probe_calls == []


def test_derive_refuses_uncaptured_page(bundle):
    root, pages_json = bundle
    bad = root.parent / "pages_ghost.json"
    doc = json.loads(pages_json.read_text(encoding="utf-8"))
    doc["pages"][0]["page_id"] = "ghost"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(bad)]) == 2  # clean CLI error


def test_capture_refused_without_flag(bundle):
    root, pages_json = bundle
    assert benchmark.main(["capture", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 2


def test_capture_refusal_is_cli_reachable_without_torch():
    """Subprocess proof: the CLI refuses capture cleanly, importing no torch."""
    code = (
        "import sys;"
        "sys.argv=['benchmark.py','capture','--bundle','Z:/nope','--pages','x.json'];"
        "from sandbox.benchmark import main;"
        "rc = main(sys.argv[1:]);"
        "assert rc == 2, rc;"
        "assert 'torch' not in sys.modules, 'torch imported on refusal path';"
        "print('ok')"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_SERVER) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True,
                       text=True, cwd=SANDBOX_ROOT, env=env)
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout


def test_runartifacts_matches_engine_manifest_shape(bundle):
    """The engine's meta['artifacts'] shape is exactly RunArtifacts.manifest()
    — the one schema both the sandbox and bench job records key on."""
    root, _ = bundle
    store = FrozenStore.load(root)
    page = store.manifest["pages"]["p1"]
    assert page["captured"]["raw_flux"]["stage_id"] == "flux_raw"
    assert page["captured"]["shipped"]["stage_id"] == "final"
    assert page["seed"] == 42
    assert "masks" in page.get("artifacts_unavailable", {})
    assert "gpu_peak" in page.get("artifacts_unavailable", {})


def test_cv2_pinned_during_derive(bundle, monkeypatch):
    """The derive window pins OpenCV determinism: one thread, OpenCL off;
    the thread count is restored afterwards."""
    root, pages_json = bundle
    calls = []
    orig_set = cv2.setNumThreads
    monkeypatch.setattr(cv2, "setNumThreads",
                        lambda n: (calls.append(n), orig_set(n)))
    prev = cv2.getNumThreads()
    assert benchmark.main(["derive", "--bundle", str(root),
                           "--pages", str(pages_json)]) == 0
    assert calls and calls[0] == 1
    assert cv2.getNumThreads() == prev
