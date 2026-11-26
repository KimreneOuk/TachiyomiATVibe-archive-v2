"""Synthetic e2e for the bench API: same mock-service harness as the phone
suite. Covers: engine catalog (all mock engines + depth schema), multi-engine
compare submit with per-engine dedupe, poll/result via /runs, refs gating,
parse-error partial failure, depth pass-through, cancel 404/409, history.
"""
import time

import pytest
import requests

from test_phone_api import PAGE, Service, make_png

REF = make_png(color=(90, 60, 200))


@pytest.fixture(scope="module")
def svc():
    s = Service(8821)
    yield s
    s.stop()


def bench_settle(base: str, job_id: str, timeout: float = 20) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = requests.get(f"{base}/api/bench/jobs/{job_id}", timeout=5)
        assert r.status_code == 200, r.text
        record = r.json()
        if record["status"] in ("done", "error", "cancelled"):
            return record
        time.sleep(0.3)
    raise AssertionError("bench job did not settle in time")


def test_bench_engines_catalog(svc):
    r = requests.get(f"{svc.base}/api/bench/engines", timeout=5)
    assert r.status_code == 200, r.text
    body = r.json()
    assert {e["id"] for e in body["engines"]} == {"mcv2enh", "mcv2official", "mangalight", "flux2klein"}
    flux = next(e for e in body["engines"] if e["id"] == "flux2klein")
    assert flux["accepts_refs"] is True
    assert all(not e["accepts_refs"] for e in body["engines"] if e["id"] != "flux2klein")
    assert {p["key"] for p in body["depth_params"]} >= {"enable_depth_shading", "depth_shading_strength"}
    assert body["queue_max"] == 2
    # the phone contract stays untouched by the bench catalog
    caps = requests.get(f"{svc.base}/api/lan/v1/capabilities", timeout=5).json()
    assert {e["id"] for e in caps["engines"]} == {"mcv2enh", "flux2klein", "flux3pdd"}


def test_bench_compare_submit_poll_result_history(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "mangalight,mcv2official, mangalight"},
                      timeout=10)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["errors"] == {} and set(body["jobs"]) == {"mangalight", "mcv2official"}
    assert len(set(body["jobs"].values())) == 2  # CSV dedupe kept one job per engine

    results = {}
    for engine, job_id in body["jobs"].items():
        record = bench_settle(svc.base, job_id)
        assert record["status"] == "done", record
        assert record["fields"]["model"] == engine  # dedupe signature is engine-specific
        results[engine] = record["result"]

    png = requests.get(f"{svc.base}{results['mangalight']['url']}", timeout=5)
    assert png.status_code == 200 and png.headers["content-type"] == "image/png"
    assert png.content[:8] == b"\x89PNG\r\n\x1a\n"

    history = requests.get(f"{svc.base}/api/bench/history", timeout=5).json()["history"]
    urls = [entry["url"] for entry in history]
    assert urls[0] == results["mcv2official"]["url"]  # newest first


def test_bench_validation_and_partial_parse_errors(svc):
    base = f"{svc.base}/api/bench/jobs"

    r = requests.post(base, files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "nope"}, timeout=5)
    assert r.status_code == 400 and "unknown engines" in r.json()["detail"]

    r = requests.post(base, files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": ""}, timeout=5)
    assert r.status_code == 400 and "no engines" in r.json()["detail"]

    r = requests.post(base, data={"engines": "mangalight"}, timeout=5)
    assert r.status_code == 400 and "missing image" in r.json()["detail"]

    # one bad param fails only its own engine; the other still runs
    r = requests.post(base, files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "mangalight,mcv2enh", "ml_recipe": "bogus"}, timeout=10)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "mangalight" in body["errors"] and "recipe" in body["errors"]["mangalight"]
    assert set(body["jobs"]) == {"mcv2enh"}
    assert bench_settle(svc.base, body["jobs"]["mcv2enh"])["status"] == "done"

    # invalid depth flag is a hard 400
    r = requests.post(base, files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "mangalight", "enable_depth_shading": "maybe"}, timeout=5)
    assert r.status_code == 400 and "enable_depth_shading" in r.json()["detail"]


def test_bench_refs_gating(svc):
    base = f"{svc.base}/api/bench/jobs"

    r = requests.post(base, files={"image": ("page.png", PAGE, "image/png"),
                                   "refs": ("ref.png", REF, "image/png")},
                      data={"engines": "mangalight"}, timeout=5)
    assert r.status_code == 400 and "refs support" in r.json()["detail"]

    r = requests.post(base, files={"image": ("page.png", PAGE, "image/png"),
                                   "refs": ("ref.png", REF, "image/png")},
                      data={"engines": "flux2klein,mangalight"}, timeout=10)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["jobs"]) == {"flux2klein", "mangalight"} and body["errors"] == {}
    for engine, job_id in body["jobs"].items():
        assert bench_settle(svc.base, job_id)["status"] == "done"
    # only the refs-capable engine received the reference bytes
    records = {rec["engine"]: rec for rec in svc.records()}
    assert records["flux2klein"]["refs"] == 1 and records["mangalight"]["refs"] == 0


def test_bench_depth_passes_through(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "mangalight", "enable_depth_shading": "true",
                            "depth_shading_strength": "0.5"}, timeout=10)
    job_id = r.json()["jobs"]["mangalight"]
    record = bench_settle(svc.base, job_id)
    assert record["status"] == "done" and record["depth"]["enabled"] is True
    assert record["depth"]["strength"] == 0.5


def test_bench_flux2_draft_refine_runs_mcv2_first(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "flux2klein", "f2_draft_refine": "true"}, timeout=10)
    job_id = r.json()["jobs"]["flux2klein"]
    record = bench_settle(svc.base, job_id)
    assert record["status"] == "done" and record["result"]["draft"]["engine"] == "mcv2enh"
    # pipeline stages travel through meta for the UIs to render
    stages = record["result"]["draft"]["stages"]
    assert [s["label"] for s in stages] == ["mcv2enh_draft"]
    assert all(s["url"].startswith("/runs/") for s in stages)

    # the draft stage ran through the shared mcv2enh service before flux
    draft_runs = [rec for rec in svc.records()
                  if rec.get("draft") and rec["params"].get("draft_source") == "mcv2enh"]
    assert len(draft_runs) == 1 and draft_runs[0]["engine"] == "flux2klein"


def test_bench_flux2_draft_source_official(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "flux2klein", "f2_draft_refine": "true",
                            "f2_draft_source": "mcv2official"},
                      timeout=10)
    job_id = r.json()["jobs"]["flux2klein"]
    record = bench_settle(svc.base, job_id)
    assert record["status"] == "done" and record["result"]["draft"]["engine"] == "mcv2official"
    stages = record["result"]["draft"]["stages"]
    assert [s["label"] for s in stages] == ["ffdnnet", "mcv2_draft"]

    draft_runs = [rec for rec in svc.records()
                  if rec.get("draft") and rec["params"].get("draft_source") == "mcv2official"]
    assert len(draft_runs) == 1 and draft_runs[0]["engine"] == "flux2klein"


def test_bench_flux2_draft_source_enhanced(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "flux2klein", "f2_draft_refine": "true",
                            "f2_draft_source": "mcv2enh", "f2_draft_style": "webtoon"},
                      timeout=10)
    job_id = r.json()["jobs"]["flux2klein"]
    record = bench_settle(svc.base, job_id)
    assert record["status"] == "done" and record["result"]["draft"]["engine"] == "mcv2enh"
    stages = record["result"]["draft"]["stages"]
    assert [s["label"] for s in stages] == ["mcv2enh_draft"]
    assert record["result"]["draft"]["style"] == "webtoon"  # style reached the provider

    draft_runs = [rec for rec in svc.records()
                  if rec.get("draft") and rec["params"].get("draft_source") == "mcv2enh"]
    assert len(draft_runs) >= 1 and draft_runs[-1]["engine"] == "flux2klein"


def test_bench_cancel_unknown_and_finished(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs/nope/cancel", timeout=5)
    assert r.status_code == 404 and "unknown" in r.json()["detail"]

    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "mangalight"}, timeout=10)
    job_id = r.json()["jobs"]["mangalight"]
    assert bench_settle(svc.base, job_id)["status"] == "done"
    r = requests.post(f"{svc.base}/api/bench/jobs/{job_id}/cancel", timeout=5)
    assert r.status_code == 409 and "already" in r.json()["detail"]


def test_bench_catalog_advertises_v2_params(svc):
    body = requests.get(f"{svc.base}/api/bench/engines", timeout=5).json()
    flux = next(e for e in body["engines"] if e["id"] == "flux2klein")
    keys = {p["key"] for p in flux["params"]}
    assert {"f2_evaluations", "f2_strength", "f2_draft_chroma",
            "f2_restoration_variant"} <= keys


def test_bench_gated_v2_spec_refused_without_queuing(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "flux2klein", "f2_pipeline": "pipeline_v2",
                            "f2_evaluations": "2", "f2_strength": "native",
                            "f2_draft_chroma": "0.8"}, timeout=10)
    assert r.status_code == 200, r.text     # bench contract: per-engine errors
    body = r.json()
    assert "flux2klein" not in body["jobs"]          # refused, never queued
    assert "unavailable" in body["errors"]["flux2klein"]


def test_bench_restoration_variant_unknown_refused_without_queuing(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "flux2klein", "f2_pipeline": "pipeline_v1",
                            "f2_restoration_variant": "nope"}, timeout=10)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "flux2klein" not in body["jobs"]
    assert "unknown restoration variant 'nope'" in body["errors"]["flux2klein"]


def test_bench_v1_restoration_variant_runs_and_records_profile(svc):
    r = requests.post(f"{svc.base}/api/bench/jobs",
                      files={"image": ("page.png", PAGE, "image/png")},
                      data={"engines": "flux2klein", "f2_pipeline": "pipeline_v1",
                            "f2_restoration_variant": "soft_paste"}, timeout=10)
    assert r.status_code == 200 and r.json()["errors"] == {}, r.text
    job_id = r.json()["jobs"]["flux2klein"]
    record = bench_settle(svc.base, job_id)
    assert record["status"] == "done", record
    profile = record["result"]["restoration_profile"]
    assert profile["variant"] == "soft_paste"
    assert profile["soft_paste"] is True
