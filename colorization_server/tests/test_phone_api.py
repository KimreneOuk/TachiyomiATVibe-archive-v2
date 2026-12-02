"""Synthetic e2e for the phone API: unified service subprocess with mock
engines (CS_MOCK_ENGINES) â€” NO models, NO inference, NO ComfyUI.

Covers: unauthenticated capabilities (auth/transport/fixed_port/warm incl.
per-engine warm), dual prefixes, submit + client_job_id/content dedupe,
long-poll status mapping, result download, ack-after-save deletion + 410 +
idempotence, cancel (queued + running), 413 oversize, 400 validation,
429 queue bound, tier expansion + p_ params + refs forwarding + MCT2
ref-mode prompts, chapter chaining, engine failure mapping, fixed-port
occupied fatal, private-IP helper. Small local HTTP only.
"""
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import requests
from PIL import Image
from config import PROMPT_DEFAULT

HERE = Path(__file__).resolve().parents[1]
VENV_PY = HERE / ".venv" / "Scripts" / "python.exe"
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable

TMP = Path(tempfile.mkdtemp(prefix="cs_e2e_"))
RUNS = TMP / "runs"


def make_png(color=(200, 120, 90), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


PAGE = make_png()
PAGE_B = make_png(color=(30, 140, 200))


class Service:
    def __init__(self, port: int, mock_delay: str = "0"):
        self.log_path = TMP / f"svc_{port}.log"
        self.mock_log = TMP / f"mock_{port}.jsonl"
        env = {**os.environ,
               "PYTHONDONTWRITEBYTECODE": "1",
               "CS_MOCK_ENGINES": "1", "CS_MOCK_LOG": str(self.mock_log),
               "CS_MOCK_DELAY": mock_delay,
               "LAN_BIND": "127.0.0.1", "LAN_PORT": str(port),
               "LAN_MAX_PAGE_BYTES": "3000", "LAN_QUEUE_MAX": "2",
               "LAN_RUNS_DIR": str(RUNS)}
        self.proc = subprocess.Popen(
            [PY, "-B", str(HERE / "run.py"), "--no-comfy"], env=env,
            stdout=open(self.log_path, "wb"), stderr=subprocess.STDOUT)
        self.base = f"http://127.0.0.1:{port}"
        for _ in range(120):
            if self.proc.poll() is not None:
                raise AssertionError(f"service died on start:\n{self.tail()}")
            try:
                requests.get(f"{self.base}/lan/v1/capabilities", timeout=6)
                return
            except requests.RequestException:
                time.sleep(0.5)
        self.stop()
        raise AssertionError(f"service never became ready:\n{self.tail()}")

    def tail(self) -> str:
        try:
            return self.log_path.read_text(errors="replace")[-1500:]
        except OSError:
            return "<no log>"

    def records(self) -> list[dict]:
        if not self.mock_log.exists():
            return []
        return [json.loads(line) for line
                in self.mock_log.read_text().splitlines() if line.strip()]

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@pytest.fixture(scope="module")
def svc():
    s = Service(8811)
    yield s
    s.stop()


@pytest.fixture(scope="module")
def slow_svc():
    s = Service(8812, mock_delay="2")
    yield s
    s.stop()


def settle(base: str, v: str, job_id: str, expect="done") -> dict:
    r = requests.get(f"{base}{v}/jobs/{job_id}", params={"wait": "10"}, timeout=15)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == expect, body
    return body


def test_capabilities_and_dual_prefixes(svc):
    r = requests.get(f"{svc.base}/lan/v1/capabilities", timeout=5)
    assert r.status_code == 200, "no-auth service must serve capabilities openly"
    c1 = r.json()
    c2 = requests.get(f"{svc.base}/api/lan/v1/capabilities", timeout=5).json()
    assert c1 == c2 and c1["engine"] == "mcv2enh"
    assert c1["preset"]["infer_size"] == 576 and c1["preset"]["whole_page"] is True
    assert {s["key"] for s in c1["styles"]} >= {"neutral", "shonen", "webtoon"}
    assert c1["max_image_bytes"] == 3000 and c1["result_retention_seconds"] is None
    assert c1["auth"] == "none" and c1["transport"] == "plaintext-http"
    assert c1["fixed_port"] == 8811 and c1["warm"] is True
    assert requests.get(f"{svc.base}/lan/v1/pair", timeout=5).status_code == 404
    assert requests.get(f"{svc.base}/lan/v1/pairing/status", timeout=5).status_code == 404
    c3 = requests.get(f"{svc.base}/lan/v1/capabilities",
                      headers={"Authorization": "Bearer stale-token"}, timeout=5)
    assert c3.status_code == 200, "stale client tokens are simply ignored"


def test_shared_mounts_not_shadowed_by_frontend(svc):
    # StudioApi's StaticFiles mount at "/" must come last, or routes from
    # _mount_shared (health, unload, /runs) 404 behind it
    h = requests.get(f"{svc.base}/api/health", timeout=5)
    assert h.status_code == 200
    body = h.json()
    assert "engines" in body and "queue_depth" in body
    assert isinstance(body.get("busy"), bool) and body["busy"] is False


def test_health_reports_busy_while_job_running(slow_svc):
    page = make_png(color=(77, 88, 99))
    r = requests.post(f"{slow_svc.base}/lan/v1/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", page)}, timeout=10)
    assert r.status_code == 202, r.text
    jid = r.json()["job_id"]
    saw_running_zero_queue = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        h = requests.get(f"{slow_svc.base}/api/health", timeout=5).json()
        j = requests.get(f"{slow_svc.base}/lan/v1/jobs/{jid}", timeout=5).json()
        if j["status"] == "running" and h["queue_depth"] == 0:
            assert h["busy"] is True, h
            saw_running_zero_queue = True
            break
        if j["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert saw_running_zero_queue, "expected running job with queue_depth==0 and busy==True"
    settle(slow_svc.base, "/lan/v1", jid)
    h_after = requests.get(f"{slow_svc.base}/api/health", timeout=5).json()
    assert h_after["busy"] is False and h_after["queue_depth"] == 0


def test_engines_schema(svc):
    c = requests.get(f"{svc.base}/lan/v1/capabilities", timeout=5).json()
    engines = {e["id"]: e for e in c["engines"]}
    assert set(engines) == {"mcv2enh", "flux2klein", "flux3pdd"}
    assert c["default_tier"] == "balanced"
    assert engines["flux2klein"]["features"]["refs"] is True
    assert engines["flux2klein"]["features"]["panel_mode"] is True
    assert engines["mcv2enh"]["features"]["refs"] is False
    presets = ["fast", "balanced", "quality"]
    assert {name: e["tiers"] for name, e in engines.items()} == {
        "mcv2enh": presets, "flux2klein": presets, "flux3pdd": []}
    assert engines["flux2klein"]["warm"] is True and engines["mcv2enh"]["warm"] is True


def test_submit_dedupe_longpoll_result_ack(svc):
    v1, v2 = "/lan/v1", "/api/lan/v1"
    r = requests.post(f"{svc.base}{v1}/jobs",
                      data={"style": "shonen", "depth_enabled": "1",
                            "client_job_id": "cj-1"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 202, r.text
    jid = r.json()["job_id"]
    settle(svc.base, v1, jid)
    r = requests.post(f"{svc.base}{v1}/jobs",
                      data={"style": "shonen", "depth_enabled": "1",
                            "client_job_id": "cj-1"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 200 and r.json()["job_id"] == jid, "same key must dedupe"
    j = requests.get(f"{svc.base}{v2}/jobs/{jid}", params={"wait": "5"}, timeout=15).json()
    assert j["status"] == "done" and j["result_available"] is True, j
    r = requests.get(f"{svc.base}{v2}/jobs/{jid}/result", timeout=10)
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    r = requests.get(f"{svc.base}{v1}/jobs/{jid}/result", timeout=10)
    assert r.status_code == 200, "result re-download must be idempotent until ack"
    r = requests.post(f"{svc.base}{v1}/jobs/{jid}/ack", json={"saved": True}, timeout=10)
    assert r.status_code == 200 and r.json()["acked"] is True
    r = requests.get(f"{svc.base}{v1}/jobs/{jid}/result", timeout=10)
    assert r.status_code == 410, "result must be Gone after ack (gateway contract)"
    r = requests.post(f"{svc.base}{v1}/jobs/{jid}/ack", json={"saved": True}, timeout=10)
    assert r.status_code == 200, "ack must be idempotent"
    r = requests.post(f"{svc.base}{v1}/jobs",
                      data={"style": "shonen", "depth_enabled": "1",
                            "client_job_id": "cj-1"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 202 and r.json()["job_id"] != jid, "acked job must not dedupe"
    settle(svc.base, v1, r.json()["job_id"])


def test_validation_bounds(svc):
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "nope"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", b"x" * 3500)}, timeout=10)
    assert r.status_code == 413
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "neutral", "depth_enabled": "2"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={},
                      files={"not_image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400


def test_queue_bound_and_content_dedupe(slow_svc):
    v2 = "/api/lan/v1"
    r = requests.post(f"{slow_svc.base}{v2}/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    jid2 = r.json()["job_id"]
    r = requests.post(f"{slow_svc.base}{v2}/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", PAGE_B)}, timeout=10)
    jid3 = r.json()["job_id"]
    r = requests.post(f"{slow_svc.base}{v2}/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 429, "queue bound (2) must reject the 3rd in-flight job"
    settle(slow_svc.base, v2, jid2)  # free a slot, then content dedupe hits jid2
    r = requests.post(f"{slow_svc.base}{v2}/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 200 and r.json()["job_id"] == jid2, "same bytes dedupe"
    settle(slow_svc.base, v2, jid3)


def test_cancel_running_job(slow_svc):
    # unique content: identical page bytes would content-dedupe onto an
    # earlier completed job and make the cancel a 409
    page = make_png(color=(11, 22, 33))
    r = requests.post(f"{slow_svc.base}/lan/v1/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", page)}, timeout=10)
    jid = r.json()["job_id"]
    r = requests.post(f"{slow_svc.base}/lan/v1/jobs/{jid}/cancel", timeout=10)
    assert r.status_code == 200 and r.json()["state"] in ("cancelling", "cancelled")
    body = settle(slow_svc.base, "/lan/v1", jid, expect="cancelled")
    assert body["result_available"] is False


def test_cancel_finished_job_conflicts(svc):
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    jid = r.json()["job_id"]
    settle(svc.base, "/lan/v1", jid)
    r = requests.post(f"{svc.base}/lan/v1/jobs/{jid}/cancel", timeout=10)
    assert r.status_code == 409


def test_dedupe_verifies_content_and_options(svc):
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "shonen", "client_job_id": "own-1"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    jid_a = r.json()["job_id"]
    settle(svc.base, "/lan/v1", jid_a)
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "neutral", "client_job_id": "own-1"},
                      files={"image": ("p.png", PAGE_B)}, timeout=10)
    assert r.status_code == 202, "reused key with different content/options must make a NEW job"
    jid_new = r.json()["job_id"]
    assert jid_new != jid_a
    settle(svc.base, "/lan/v1", jid_new)
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "shonen", "client_job_id": "own-1"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    # after the key was churned by different content, a fresh job is created â€”
    # mismatched reuse must never return the OLD result
    assert r.status_code == 202 and r.json()["job_id"] not in (jid_a, jid_new)
    settle(svc.base, "/lan/v1", r.json()["job_id"])


def test_flux2klein_tier_params_refs_prompts(svc):
    r = requests.post(f"{svc.base}/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "fast",
                            "p_f2_engine": "nvfp4", "p_f2_encoder": "fp4"},
                      files=[("image", ("p.png", PAGE)),
                             ("refs", ("r0.png", PAGE)), ("refs", ("r1.png", PAGE_B))],
                      timeout=10)
    assert r.status_code == 202, r.text
    jid = r.json()["job_id"]
    settle(svc.base, "/lan/v1", jid)
    rec = svc.records()[-1]
    p = rec["params"]
    assert rec["engine"] == "flux2klein" and rec["refs"] == 2
    assert p["engine"] == "nvfp4" and p["encoder"] == "fp4"
    assert p["steps"] == 1 and p["megapixels"] == 1.0
    assert p["prompt"] == PROMPT_DEFAULT, "refs steer colour only, no Style Transfer prompt swap"

    r = requests.post(f"{svc.base}/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "quality"},
                      files=[("image", ("p.png", PAGE)), ("refs", ("r0.png", PAGE))],
                      timeout=10)
    settle(svc.base, "/lan/v1", r.json()["job_id"])
    p = svc.records()[-1]["params"]
    assert p["prompt"] == PROMPT_DEFAULT
    assert p["steps"] == 3 and p["megapixels"] == 2.0

    r = requests.post(f"{svc.base}/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "balanced", "chapter_id": "chX"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    settle(svc.base, "/lan/v1", r.json()["job_id"])
    p = svc.records()[-1]["params"]
    assert p["chapter_id"] == "chX"
    assert p["prompt"] == PROMPT_DEFAULT, "chapter chain retains default prompt"


def test_engine_tier_params_validation(svc):
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"engine": "nope"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"engine": "flux2klein", "tier": "max"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"engine": "flux2klein", "p_f2_nothing": "1"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"engine": "mcv2enh", "panel_mode": "true"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"engine": "mcv2enh"},
                      files={"image": ("p.png", PAGE), "refs": ("r.png", PAGE)}, timeout=10)
    assert r.status_code == 400, "mcv2enh has no refs support"
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"engine": "flux2klein"},
                      files=[("image", ("p.png", PAGE))] + [("refs", ("r.png", PAGE))] * 4,
                      timeout=10)
    assert r.status_code == 400, "max 3 reference images"


def test_mcv2enh_tier_chaining_dedupe(svc):
    r = requests.post(f"{svc.base}/lan/v1/jobs",
                      data={"engine": "mcv2enh", "tier": "quality",
                            "chapter_id": "ch1", "client_job_id": "cj-eng"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 202, r.text
    jid = r.json()["job_id"]
    settle(svc.base, "/lan/v1", jid)
    rec = svc.records()[-1]
    assert rec["engine"] == "mcv2enh" and rec["refs"] == 0
    p = rec["params"]
    assert p["quality"] == "ultra" and p["chain"] is True
    assert "prompt" not in p, "mcv2enh never takes the flux ref prompt"
    r = requests.post(f"{svc.base}/lan/v1/jobs",
                      data={"engine": "mcv2enh", "tier": "quality",
                            "chapter_id": "ch1", "client_job_id": "cj-eng"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 200 and r.json()["job_id"] == jid, "same engine+tier+content dedupes"
    r = requests.post(f"{svc.base}/lan/v1/jobs",
                      data={"engine": "mcv2enh", "tier": "fast",
                            "chapter_id": "ch1", "client_job_id": "cj-eng"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 202, "same key different tier must create a NEW job"
    settle(svc.base, "/lan/v1", r.json()["job_id"])


def test_legacy_no_engine_contract(svc):
    """No engine field == the old prototype contract: mcv2enh draft quality."""
    page = make_png(color=(44, 55, 66))  # unique bytes: avoid cross-test dedupe
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", page)}, timeout=10)
    assert r.status_code == 202
    settle(svc.base, "/lan/v1", r.json()["job_id"])
    p = svc.records()[-1]["params"]
    assert p["quality"] == "draft" and p["style"] == "neutral"


def test_engine_failure_maps_to_failed(svc):
    r = requests.post(f"{svc.base}/lan/v1/jobs", data={"style": "neutral"},
                      files={"image": ("p.png", b"MOCK-FAIL")}, timeout=10)
    jid = r.json()["job_id"]
    body = settle(svc.base, "/lan/v1", jid, expect="failed")
    assert "mock failure" in body["error"]
    r = requests.get(f"{svc.base}/lan/v1/jobs/{jid}/result", timeout=10)
    assert r.status_code == 409
    # ack is for deliverable results only; the phone acks after saving
    r = requests.post(f"{svc.base}/lan/v1/jobs/{jid}/ack", json={"saved": True}, timeout=10)
    assert r.status_code == 409


def test_fixed_port_occupied_is_fatal():
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 8813))
    blocker.listen(1)
    try:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
               "LAN_BIND": "127.0.0.1", "LAN_PORT": "8813",
               "CS_MOCK_ENGINES": "1", "LAN_RUNS_DIR": str(RUNS)}
        p = subprocess.Popen([PY, "-B", str(HERE / "run.py")], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, _ = p.communicate(timeout=60)
        assert p.returncode == 2 and b"fixed port" in out.lower(), (p.returncode, out[-300:])
    finally:
        blocker.close()


def test_private_ip_helper():
    check = subprocess.run(
        [PY, "-B", "-c",
         f"import sys; sys.path.insert(0, r'{HERE}'); import run; "
         "print(run._is_private_ip('192.168.100.7'), run._is_private_ip('8.8.8.8'), "
         "run._is_private_ip('172.16.4.4'), run._is_private_ip('172.32.1.1'), "
         "run._is_private_ip('10.0.0.5'), run._is_private_ip('banana'))"],
        capture_output=True, text=True, timeout=120, cwd=str(HERE))
    assert check.stdout.strip() == "True False True False True False", \
        check.stdout + check.stderr


def test_phone_catalog_advertises_v2_params_without_defaults(svc):
    caps = requests.get(f"{svc.base}/api/lan/v1/capabilities", timeout=5).json()
    flux = next(e for e in caps["engines"] if e["id"] == "flux2klein")
    by_key = {p["key"]: p for p in flux["params"]}
    assert {"f2_evaluations", "f2_strength", "f2_draft_chroma"} <= set(by_key)
    for key in ("f2_evaluations", "f2_strength", "f2_draft_chroma"):
        assert by_key[key]["default"] == ""   # no v2 defaults advertised


def test_phone_gated_v2_submission_rejected_400(svc):
    r = requests.post(f"{svc.base}/api/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "balanced",
                            "p_f2_pipeline": "pipeline_v2",
                            "p_f2_evaluations": "2", "p_f2_strength": "native",
                            "p_f2_draft_chroma": "0.8"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400, r.text
    assert "unavailable" in r.json()["detail"]


def test_phone_v2_fields_without_v2_pipeline_rejected_400(svc):
    r = requests.post(f"{svc.base}/api/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "balanced",
                            "p_f2_evaluations": "2"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400, r.text
    assert "require pipeline 'pipeline_v2'" in r.json()["detail"]


def test_phone_catalog_advertises_restoration_variant(svc):
    caps = requests.get(f"{svc.base}/api/lan/v1/capabilities", timeout=5).json()
    flux = next(e for e in caps["engines"] if e["id"] == "flux2klein")
    keys = {p["key"] for p in flux["params"]}
    assert "f2_restoration_variant" in keys
    # the authoritative variant list is served on the pipeline entry, not
    # duplicated into the engine param
    v1 = next(p for p in caps["pipelines"] if p["id"] == "pipeline_v1")
    assert v1["restoration_variants"]["default"] == "raw_flux"
    assert {v["key"] for v in v1["restoration_variants"]["variants"]} == \
        {"shipped", "filter_native", "filter_off", "undilated_mask",
         "soft_paste", "flux_l", "no_paper_fade", "flux_l_undilated_nofade",
         "raw_flux"}


def test_phone_restoration_variant_unknown_rejected_400(svc):
    r = requests.post(f"{svc.base}/api/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "fast",
                            "p_f2_pipeline": "pipeline_v1",
                            "p_f2_restoration_variant": "nope"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400, r.text
    assert "unknown restoration variant 'nope'" in r.json()["detail"]


def test_phone_restoration_variant_outside_v1_rejected_400(svc):
    r = requests.post(f"{svc.base}/api/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "fast",
                            "p_f2_restoration_variant": "shipped"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 400, r.text
    assert "restoration_variant requires pipeline 'pipeline_v1'" in r.json()["detail"]


def test_phone_v1_job_applies_selected_variant_and_records_profile(svc):
    r = requests.post(f"{svc.base}/api/lan/v1/jobs",
                      data={"engine": "flux2klein", "tier": "fast",
                            "p_f2_pipeline": "pipeline_v1",
                            "p_f2_restoration_variant": "flux_l"},
                      files={"image": ("p.png", PAGE)}, timeout=10)
    assert r.status_code == 202, r.text
    rec = settle(svc.base, "/api/lan/v1", r.json()["job_id"])
    assert rec["status"] == "done", rec
    profile = rec["run"]["restoration_profile"]
    assert profile["variant"] == "flux_l"
    assert profile["l_channel"] is False


def test_flux3pdd_phone_jobs_without_and_with_reference(svc):
    for refs in ([], [("refs", ("ref.png", PAGE_B))]):
        response = requests.post(
            f"{svc.base}/lan/v1/jobs",
            data={"engine": "flux3pdd", "tier": "fast", "p_f3_steps": "4"},
            files=[("image", ("p.png", PAGE))] + refs, timeout=10,
        )
        assert response.status_code == 202, response.text
        settle(svc.base, "/lan/v1", response.json()["job_id"])
        record = svc.records()[-1]
        assert record["engine"] == "flux3pdd"
        assert record["refs"] == len(refs)
        assert record["params"]["megapixels"] == 0.7
        assert record["params"]["steps"] == "4"


def test_flux3pdd_steps_are_validated_and_belong_to_flux3_only(svc):
    def post(data):
        return requests.post(f"{svc.base}/lan/v1/jobs", data=data,
                             files={"image": ("p.png", PAGE)}, timeout=10)

    r = post({"engine": "flux3pdd", "tier": "quality", "p_f3_steps": "2"})
    assert r.status_code == 202, r.text
    settle(svc.base, "/lan/v1", r.json()["job_id"])
    assert svc.records()[-1]["params"] == {"megapixels": 0.7, "prompt": "", "steps": "2", "seed": None}, \
        "a preset tier no longer sets FLUX.3's output size"
    r = post({"engine": "flux3pdd", "tier": "balanced"})
    settle(svc.base, "/lan/v1", r.json()["job_id"])
    assert svc.records()[-1]["params"]["steps"] is None, "no choice keeps the workflow's step count"
    assert post({"engine": "flux3pdd", "p_f3_steps": "6"}).status_code == 400
    assert post({"engine": "flux3pdd", "p_f3_steps": "3"}).status_code == 400
    for other_engine in ("flux2klein", "mcv2enh"):
        assert post({"engine": other_engine, "p_f3_steps": "4"}).status_code == 400, \
            "the step count is a FLUX.3 setting"


def test_flux3pdd_megapixels_come_from_one_setting_not_the_presets(svc):
    def post(data):
        return requests.post(f"{svc.base}/lan/v1/jobs", data=data,
                             files={"image": ("p.png", PAGE)}, timeout=10)

    r = post({"engine": "flux3pdd", "tier": "quality", "p_f3_megapixels": "1.25"})
    assert r.status_code == 202, r.text
    settle(svc.base, "/lan/v1", r.json()["job_id"])
    assert svc.records()[-1]["params"]["megapixels"] == 1.25
    for outside in ("2.0", "0.1", "bad"):
        assert post({"engine": "flux3pdd", "p_f3_megapixels": outside}).status_code == 400, outside
    for other_engine in ("flux2klein", "mcv2enh"):
        assert post({"engine": other_engine, "p_f3_megapixels": "1.0"}).status_code == 400, \
            "the megapixel setting belongs to FLUX.3"


def test_flux3pdd_size_is_published_as_a_range(svc):
    c = requests.get(f"{svc.base}/lan/v1/capabilities", timeout=5).json()
    engine = next(e for e in c["engines"] if e["id"] == "flux3pdd")
    size = next(p for p in engine["params"] if p["key"] == "f3_megapixels")
    assert (size["type"], size["min"], size["max"], size["step"]) == ("range", 0.25, 1.5, 0.05)
