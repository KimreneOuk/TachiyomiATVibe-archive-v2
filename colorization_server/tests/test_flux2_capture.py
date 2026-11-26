"""FLUX.2 Phase 1 capture: exact raw bytes, actual seeds, seed pinning,
panel-vs-full distinction, capture failure handling. Delivered output and
workflows stay byte-identical (parity lives in test_flux2_parity)."""
import cv2
import json
import numpy as np

from conftest import make_png

from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, parse_flux2_params
from pipeline.artifacts import STAGE_FLUX_RAW, STAGE_INPUT_PAGE, STAGE_MCV2_PREPARED, STAGE_MCV2_RAW

PAGE = make_png(color=(255, 255, 255), size=(64, 64))
OUT_PNG = make_png(color=(90, 200, 120))


class FakeComfy:
    server_address = "fake:8188"

    def __init__(self):
        self.workflows = []
        self._n = 0

    def is_healthy(self, timeout=5.0):
        return True

    def upload_bytes(self, data, name_hint="input.png"):
        self._n += 1
        return f"in_{self._n}.png"

    def queue_prompt(self, workflow):
        self.workflows.append(json.loads(json.dumps(workflow)))
        return "pid"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        return {"filename": "out.png", "type": "output"}

    def fetch_image(self, img):
        return OUT_PNG

    def free_memory(self):
        pass


def make_engine(tmp_path):
    return Flux2KleinEngine(FakeComfy(), artifacts_runs_dir=tmp_path)


def noise_seed(workflow):
    """The workflow template's RandomNoise node, whatever its id."""
    return next(n["inputs"]["noise_seed"] for n in workflow.values()
                if n.get("class_type") == "RandomNoise")


def noop(*_a, **_k):
    pass


def stage_entry(meta, stage):
    return [e for e in meta["artifacts"]["captured"] if e["stage"] == stage]


def test_full_pass_captures_exact_raw(tmp_path):
    eng = make_engine(tmp_path)
    meta, out = eng.run(PAGE, Flux2KleinParams(), noop)
    assert out == OUT_PNG  # delivered output untouched by capture
    m = meta["artifacts"]
    assert m["pipeline"] == "legacy_v0" and m["page_mode"] == "full"
    entry = stage_entry(meta, STAGE_FLUX_RAW)[0]
    assert entry["bytes"] == len(OUT_PNG)
    assert (tmp_path / entry["url"].rsplit("/", 1)[-1]).read_bytes() == OUT_PNG
    # the actual workflow seed is recorded, and only stages this build observes
    assert m["seed"] == noise_seed(eng._comfy.workflows[-1])
    assert "masks" in m["unavailable"] and "gpu_peak" in m["unavailable"]
    assert set(m["wall_secs"]) == {"palette", "generate"}
    assert stage_entry(meta, "final") == []  # final is registered by JobStore


def test_capture_off_means_no_manifest_no_files(tmp_path):
    eng = make_engine(tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(capture_raw=False), noop)
    assert "artifacts" not in meta
    assert list(tmp_path.iterdir()) == []


def test_seed_pinned_reaches_workflow_and_manifest(tmp_path):
    eng = make_engine(tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(seed=42), noop)
    assert noise_seed(eng._comfy.workflows[-1]) == 42
    assert meta["artifacts"]["seed"] == 42


def test_parser_seed_and_capture_flags():
    p, errors = parse_flux2_params({"f2_seed": "42"})
    assert p.seed == 42 and errors == []
    p, errors = parse_flux2_params({})
    assert p.seed is None and p.capture_raw is True and errors == []
    p, _ = parse_flux2_params({"f2_capture_raw": "false"})
    assert p.capture_raw is False
    p, errors = parse_flux2_params({"f2_seed": "-5"})
    assert p.seed == -5 and errors  # negative seed rejected by errors()


def test_panel_mode_captures_per_panel_raws_only(tmp_path):
    eng = make_engine(tmp_path)
    eng._panel_detector = lambda _img: {"panels": [
        {"x": 0, "y": 0, "width": 32, "height": 64},
        {"x": 32, "y": 0, "width": 32, "height": 64}]}
    meta, out = eng.run(PAGE, Flux2KleinParams(panel_mode=True), noop)
    m = meta["artifacts"]
    assert m["page_mode"] == "panel"
    stages = [e["stage"] for e in m["captured"]]
    assert stages == [STAGE_INPUT_PAGE,
                      f"{STAGE_FLUX_RAW}_panel_1", f"{STAGE_FLUX_RAW}_panel_2"]
    assert STAGE_FLUX_RAW not in stages  # no fabricated full-page raw
    panel_raws = [e for e in m["captured"] if e["stage"].startswith(STAGE_FLUX_RAW)]
    for e in panel_raws:  # each panel raw is the exact fetched bytes
        assert (tmp_path / e["url"].rsplit("/", 1)[-1]).read_bytes() == OUT_PNG
    seeds = [noise_seed(wf) for wf in eng._comfy.workflows]
    assert m["panel_seeds"] == {"1": seeds[0], "2": seeds[1]}
    decoded = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (64, 64)  # stitched page re-encoded by the stitcher


def test_draft_stages_registered_real_and_missing(tmp_path):
    draft_png = make_png(color=(128, 128, 128))
    (tmp_path / "draftstages_x_mcv2enh_draft.png").write_bytes(draft_png)
    (tmp_path / "draftstages_x_refine_input.png").write_bytes(draft_png)

    def provider(image_bytes, progress, params, palette=None):
        return draft_png, {"engine": "mcv2enh", "stages": [
            {"label": "mcv2enh_draft", "url": "/runs/draftstages_x_mcv2enh_draft.png"},
            {"label": "refine_input", "url": "/runs/draftstages_x_refine_input.png"},
            {"label": "ffdnnet", "url": "/runs/draftstages_x_absent.png"},
        ]}

    eng = Flux2KleinEngine(FakeComfy(), draft_providers={"mcv2enh": provider},
                           artifacts_runs_dir=tmp_path)
    meta, out = eng.run(PAGE, Flux2KleinParams(draft_refine=True), noop)
    m = meta["artifacts"]
    raw = stage_entry(meta, STAGE_MCV2_RAW)[0]
    assert raw["label"] == "mcv2enh_draft" and raw["bytes"] == len(draft_png)
    prepared = stage_entry(meta, STAGE_MCV2_PREPARED)[0]
    assert prepared["label"] == "refine_input" and prepared["bytes"] == len(draft_png)
    missing = [e for e in m["captured"] if e.get("label") == "ffdnnet"]
    assert missing and "capture_error" in missing[0]  # explicit, run continues
    assert "ink_restore" in m["wall_secs"]  # refine path observed
    # capture invariance: delivered bytes identical with capture off
    _, out_nocap = eng.run(PAGE, Flux2KleinParams(draft_refine=True, capture_raw=False), noop)
    assert out == out_nocap


def test_capture_failure_does_not_fail_generation(tmp_path):
    occupied = tmp_path / "occupied"
    occupied.write_bytes(b"not a dir")  # any write under this path fails
    eng = Flux2KleinEngine(FakeComfy(), artifacts_runs_dir=occupied)
    meta, out = eng.run(PAGE, Flux2KleinParams(), noop)
    entries = meta["artifacts"]["captured"]
    entry = [e for e in entries if e["stage"] == STAGE_FLUX_RAW][0]
    assert "capture_error" in entry
    assert entries[0]["stage"] == STAGE_INPUT_PAGE and "capture_error" in entries[0]
    assert out == OUT_PNG  # legacy generation unaffected by capture failure


def test_jobstore_registers_final_and_keeps_ack_lifecycle(tmp_path):
    import time

    from api.jobs import JobStore
    from engines.mock import MockParams
    from engines.registry import EngineRegistry
    from pipeline.artifacts import STAGE_FINAL

    def run(image_bytes, params, progress, refs=None):
        return {"engine": "stub",
                "artifacts": {"pipeline": "legacy_v0", "run_id": "abcd1234",
                              "page_mode": "full", "captured": []}}, OUT_PNG

    engines = {"stub": {"run": run, "rebuild": lambda d: MockParams(**d),
                        "resident": lambda: False, "estimate_mb": lambda: 0}}
    store = JobStore(runs_dir=tmp_path, registry=EngineRegistry(engines))
    job_id = store.submit("stub", PAGE, MockParams(), {"model": "stub"})
    deadline = time.time() + 10
    while time.time() < deadline and (store.job(job_id) or {}).get("status") != "done":
        time.sleep(0.05)
    result = store.job(job_id)["result"]
    final = [e for e in result["artifacts"]["captured"] if e["stage"] == STAGE_FINAL]
    assert len(final) == 1
    assert final[0]["url"] == result["url"]
    assert final[0]["bytes"] == len(OUT_PNG)
    # ack lifecycle unchanged: nothing sets result["stage_files"], so ack
    # deletes exactly the result file (the route performs the unlink) and
    # leaves stage artifacts in place
    assert store.stage_files(job_id) == []
    _, cleanup = store.ack(job_id)
    for f in cleanup["files"]:
        store.delete_run_file(f)
    assert not (tmp_path / result["url"].rsplit("/", 1)[-1]).exists()
