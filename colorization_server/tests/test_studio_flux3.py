"""Studio FLUX.3 surface: the model picker's engine=flux3pdd selection routes
Studio Generate through the PDD runner with prompt/seed/steps/megapixels, while
FLUX.2 requests keep the dispatcher path and never touch the FLUX.3 probe."""
import io
import json
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.studio_api import StudioApi
from config import PROMPT_DEFAULT
from conftest import make_png
from engines.flux3_pdd import PROMPT_NO_REFERENCE, PROMPT_WITH_REFERENCE
from studio.batch_session import batch_process, studio_preflight


class FakeDispatcher:
    """Duck-typed FLUX.2 dispatcher; must never fire on a FLUX.3 run."""

    def __init__(self):
        self.run_calls = 0

    def resolve(self, pipeline_id):
        pass

    def run(self, image_bytes, params, progress, refs=None):
        self.run_calls += 1
        return {"draft": {"stages": []}}, b""


class FakeComfy:
    def __init__(self, healthy=True, address="127.0.0.1:8188"):
        self._healthy = healthy
        self._address = address

    def is_healthy(self):
        return self._healthy

    @property
    def server_address(self):
        return self._address


class FakeFlux3Run:
    """The registry-serialized studio entry (run.py): engine.run shape plus
    the studio cancel_check kwarg."""

    def __init__(self, out_bytes=None):
        self.calls = []
        self.out_bytes = out_bytes if out_bytes is not None else make_png(color=(9, 99, 9))

    def backend_errors(self):
        return []

    def __call__(self, image_bytes, params, progress, refs=None, *, cancel_check=None):
        self.calls.append({"image_bytes": image_bytes, "params": params, "refs": refs,
                           "cancel_check": cancel_check})
        progress(0, 1, "sampling")
        return {"engine": "flux3pdd", "steps": int(params.steps or 8),
                "megapixels": params.megapixels,
                "seed": params.seed if params.seed is not None else 7,
                "refs": len(refs or []), "seconds": 1.0}, self.out_bytes


def _isolate(monkeypatch, tmp_path):
    out_dir = tmp_path / "Colored Manga"
    temp_dir = tmp_path / "temp_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("studio.batch_session.OUTPUT_BASE_DIR", out_dir)
    monkeypatch.setattr("api.studio_api.TEMP_INPUTS_DIR", temp_dir)
    monkeypatch.setattr("studio.library_manager.HISTORY_FILE", tmp_path / "history.json")
    return temp_dir


def _studio_client(monkeypatch, tmp_path, flux3, flux3_client=None):
    _isolate(monkeypatch, tmp_path)
    studio_api = StudioApi(FakeDispatcher(), FakeComfy(),
                           flux3_backend_errors=flux3.backend_errors, flux3_run=flux3,
                           flux3_client=flux3_client)
    app = FastAPI()
    studio_api.register(app)
    return TestClient(app)


def _post_generate(client, data, files=None):
    if files is None:
        files = [("files", ("01.png", io.BytesIO(make_png()), "image/png"))]
    base = {"use_folder_mode": "false", "watermark": "false"}
    base.update(data)
    return client.post("/api/generate", data=base, files=files)


# --- batch routing -----------------------------------------------------------


def test_flux3_batch_runs_the_pdd_runner_with_prompt_seed_and_steps(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    page = tmp_path / "page.png"
    page.write_bytes(make_png())
    flux3 = FakeFlux3Run()
    dispatcher = FakeDispatcher()
    events = list(batch_process(
        dispatcher, list_of_images=[type("F", (), {"name": str(page)})()],
        ref_image_input=None, prompt_text="paint it red", use_ref=False,
        folder_name_input="f3 session", steps=2, auto_ref_switch=False,
        model_engine="flux3pdd", f3_steps="4", flux3_run=flux3,
        cancel_event=threading.Event()))
    assert dispatcher.run_calls == 0 and len(flux3.calls) == 1
    call = flux3.calls[0]
    assert call["params"].prompt == "paint it red"
    assert call["params"].steps == "4" and call["params"].seed is None
    assert call["params"].megapixels == 0.7
    assert callable(call["cancel_check"]) and not call["cancel_check"]()
    assert len(events) == 3  # processing + saved + final summary
    gallery, msg, last_saved, stats = events[-1]
    assert "COMPLETADO" in msg and Path(last_saved).exists()
    run_block = gallery[-1]["run"]
    assert run_block["pipeline"] == "flux3pdd"
    assert run_block["submitted"]["engine"] == "flux3pdd"
    assert run_block["submitted"]["steps"] == "4"
    assert run_block["submitted"]["megapixels"] == 0.7
    assert run_block["submitted"]["quantization"] == "nvfp4"


def test_flux3_batch_pins_the_seed_from_the_shared_field(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    page = tmp_path / "page.png"
    page.write_bytes(make_png())
    flux3 = FakeFlux3Run()
    list(batch_process(
        FakeDispatcher(), list_of_images=[type("F", (), {"name": str(page)})()],
        ref_image_input=None, prompt_text="p", use_ref=False,
        folder_name_input="s", steps=2, auto_ref_switch=False,
        model_engine="flux3pdd", f3_steps="8", seed="42", flux3_run=flux3,
        cancel_event=threading.Event()))
    assert flux3.calls[0]["params"].seed == 42


def test_flux3_auto_ref_switches_stock_prompt_per_page_when_prompt_is_default(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    p1 = tmp_path / "01.png"
    p2 = tmp_path / "02.png"
    p1.write_bytes(make_png())
    p2.write_bytes(make_png(color=(20, 20, 20)))
    flux3 = FakeFlux3Run()
    events = list(batch_process(
        FakeDispatcher(),
        list_of_images=[type("F", (), {"name": str(p1)})(), type("F", (), {"name": str(p2)})()],
        ref_image_input=None, prompt_text=PROMPT_NO_REFERENCE, use_ref=False,
        folder_name_input="autoref_default", steps=2, auto_ref_switch=True,
        model_engine="flux3pdd", f3_steps="8", flux3_run=flux3,
        f3_megapixels="1.05", prompt_is_default=True,
        cancel_event=threading.Event()))
    assert len(flux3.calls) == 2
    assert flux3.calls[0]["params"].prompt == PROMPT_NO_REFERENCE
    assert flux3.calls[0]["refs"] is None
    assert flux3.calls[1]["params"].prompt == PROMPT_WITH_REFERENCE
    assert flux3.calls[1]["refs"] is not None
    assert flux3.calls[0]["params"].megapixels == 1.05
    gallery = events[-1][0]
    assert gallery[0]["run"]["submitted"]["prompt"] == PROMPT_NO_REFERENCE
    assert gallery[1]["run"]["submitted"]["prompt"] == PROMPT_WITH_REFERENCE


def test_flux3_auto_ref_preserves_custom_prompt_verbatim_across_pages(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    p1 = tmp_path / "01.png"
    p2 = tmp_path / "02.png"
    p1.write_bytes(make_png())
    p2.write_bytes(make_png(color=(20, 20, 20)))
    flux3 = FakeFlux3Run()
    events = list(batch_process(
        FakeDispatcher(),
        list_of_images=[type("F", (), {"name": str(p1)})(), type("F", (), {"name": str(p2)})()],
        ref_image_input=None, prompt_text="custom user direction", use_ref=False,
        folder_name_input="autoref_custom", steps=2, auto_ref_switch=True,
        model_engine="flux3pdd", f3_steps="8", flux3_run=flux3,
        prompt_is_default=False,
        cancel_event=threading.Event()))
    assert len(flux3.calls) == 2
    assert flux3.calls[0]["params"].prompt == "custom user direction"
    assert flux3.calls[1]["params"].prompt == "custom user direction"
    gallery = events[-1][0]
    assert gallery[0]["run"]["submitted"]["prompt"] == "custom user direction"
    assert gallery[1]["run"]["submitted"]["prompt"] == "custom user direction"


# --- preflight ---------------------------------------------------------------


def test_flux3_preflight_validates_steps_megapixels_and_rejects_flux2_toggles():
    errors = studio_preflight(FakeDispatcher(), pipeline="legacy_v0", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None, encoder_name=None,
                              draft_source="mcv2enh", draft_style="neutral",
                              model_engine="flux3pdd", f3_steps="6")
    assert errors == ["steps must be one of 8, 4, 2"]
    errors_mp = studio_preflight(FakeDispatcher(), pipeline="legacy_v0", seed="", steps=2,
                                 cfg=1.0, megapixels=1.0, unet_name=None, encoder_name=None,
                                 draft_source="mcv2enh", draft_style="neutral",
                                 model_engine="flux3pdd", f3_steps="8", f3_megapixels="2.0")
    assert errors_mp == ["megapixels must be between 0.25 and 1.5"]
    errors = studio_preflight(FakeDispatcher(), pipeline="legacy_v0", seed="abc", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None, encoder_name=None,
                              draft_source="mcv2enh", draft_style="neutral",
                              draft_refine=True, panel_mode=True, panel_upscale=True,
                              model_engine="flux3pdd", f3_steps="4")
    joined = "; ".join(errors)
    assert "FLUX.3 does not support draft refine" in joined
    assert "FLUX.3 does not support panel mode" in joined
    assert "FLUX.3 does not support panel upscale" in joined
    assert "seed must be an integer" in joined


def test_flux3_preflight_surfaces_backend_probe_errors_but_flux2_never_probes():
    probes = []

    def probe():
        probes.append(1)
        return ["FLUX.3 node 'Flux3PDDLoader' is not installed on ComfyUI Desktop "
                "at 127.0.0.1:8189 — the PDD custom node pack is missing or ComfyUI "
                "needs a restart"]

    errors = studio_preflight(FakeDispatcher(), pipeline="legacy_v0", seed="", steps=2,
                              cfg=1.0, megapixels=1.0, unet_name=None, encoder_name=None,
                              draft_source="mcv2enh", draft_style="neutral",
                              model_engine="flux3pdd", f3_steps="4",
                              flux3_backend_errors=probe)
    assert probes and errors and errors[-1].startswith("FLUX.3")

    clean = studio_preflight(FakeDispatcher(), pipeline="legacy_v0", seed="", steps=2,
                             cfg=1.0, megapixels=1.0, unet_name=None, encoder_name=None,
                             draft_source="mcv2enh", draft_style="neutral",
                             flux3_backend_errors=probe)
    assert clean == [] and len(probes) == 1, "FLUX.2 requests must not probe the desktop stack"


# --- endpoint ----------------------------------------------------------------


def test_status_endpoint_reports_flux3_health_and_default_prompts(tmp_path, monkeypatch):
    flux3 = FakeFlux3Run()
    desktop_comfy = FakeComfy(healthy=True, address="127.0.0.1:8189")
    client = _studio_client(monkeypatch, tmp_path, flux3, flux3_client=desktop_comfy)
    resp = client.get("/api/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["comfy_connected"] is True
    assert body["comfy_address"] == "127.0.0.1:8188"
    assert body["flux3_connected"] is True
    assert body["flux3_address"] == "127.0.0.1:8189"
    assert body["default_prompts"]["flux2"] == PROMPT_DEFAULT
    assert body["default_prompts"]["flux3_no_ref"] == PROMPT_NO_REFERENCE
    assert body["default_prompts"]["flux3_with_ref"] == PROMPT_WITH_REFERENCE


def test_generate_endpoint_rejects_flux3_before_stream_or_upload_when_stack_missing(
        tmp_path, monkeypatch):
    class BrokenFlux3(FakeFlux3Run):
        def backend_errors(self):
            return ["FLUX.3 backend unreachable — ComfyUI Desktop is not responding "
                    "at 127.0.0.1:8189; start it and retry"]

    flux3 = BrokenFlux3()
    dispatcher = FakeDispatcher()
    client = _studio_client(monkeypatch, tmp_path, flux3)
    resp = _post_generate(client, {"engine": "flux3pdd", "f3_steps": "4"})
    assert resp.status_code == 400
    assert "FLUX.3" in resp.json()["error"] and "8189" in resp.json()["error"]
    assert flux3.calls == [] and dispatcher.run_calls == 0


def test_generate_endpoint_omitting_f3_megapixels_preserves_0_7_default_even_with_f2_mp(
        tmp_path, monkeypatch):
    flux3 = FakeFlux3Run()
    client = _studio_client(monkeypatch, tmp_path, flux3)
    resp = _post_generate(client, {
        "engine": "flux3pdd",
        "f3_steps": "8",
        "megapixels": "1.0",
    })
    assert resp.status_code == 200
    assert flux3.calls[0]["params"].megapixels == 0.7


def test_generate_endpoint_routes_explicit_f3_megapixels_and_rejects_invalid(
        tmp_path, monkeypatch):
    flux3 = FakeFlux3Run()
    client = _studio_client(monkeypatch, tmp_path, flux3)

    bad_num = _post_generate(client, {"engine": "flux3pdd", "f3_steps": "8", "f3_megapixels": "abc"})
    assert bad_num.status_code == 400
    assert "f3_megapixels" in bad_num.json()["error"]

    bad_range = _post_generate(client, {"engine": "flux3pdd", "f3_steps": "8", "f3_megapixels": "1.9"})
    assert bad_range.status_code == 400
    assert "0.25" in bad_range.json()["error"]

    ok = _post_generate(client, {
        "engine": "flux3pdd",
        "f3_steps": "4",
        "f3_megapixels": "1.25",
        "megapixels": "1.0",
        "prompt": "custom prompt",
        "prompt_is_default": "false",
    })
    assert ok.status_code == 200
    assert flux3.calls[0]["params"].megapixels == 1.25
    assert flux3.calls[0]["params"].prompt == "custom prompt"
    events = [json.loads(line[len("data: "):]) for line in ok.text.split("\n")
              if line.startswith("data: ")]
    submitted = events[-1]["gallery"][0]["run"]["submitted"]
    assert submitted["megapixels"] == 1.25
    assert submitted["f3_steps"] == "4"
    assert submitted["quantization"] == "nvfp4"


def test_generate_endpoint_streams_a_flux3_run_through_the_pdd_runner(tmp_path, monkeypatch):
    flux3 = FakeFlux3Run()
    dispatcher = FakeDispatcher()
    client = _studio_client(monkeypatch, tmp_path, flux3)
    resp = _post_generate(client, {"engine": "flux3pdd", "f3_steps": "2",
                                   "prompt": "studio f3", "seed": "42"})
    assert resp.status_code == 200
    events = [json.loads(line[len("data: "):]) for line in resp.text.split("\n")
              if line.startswith("data: ")]
    assert flux3.calls != [] and dispatcher.run_calls == 0
    call = flux3.calls[0]
    assert call["params"].steps == "2" and call["params"].seed == 42
    assert call["params"].prompt == "studio f3"
    gallery = events[-1]["gallery"]
    assert len(gallery) == 1
    run_block = gallery[0]["run"]
    assert run_block["pipeline"] == "flux3pdd"
    assert run_block["submitted"]["engine"] == "flux3pdd"
    assert run_block["seed"] == 42
    assert Path(gallery[0]["full_path"]).exists()


def test_flux2_generate_never_invokes_the_flux3_probe_or_runner(tmp_path, monkeypatch):
    flux3 = FakeFlux3Run()
    probe_calls = []
    flux3.backend_errors = lambda: probe_calls.append(1) or []

    class Flux2Engine(FakeDispatcher):
        def run(self, image_bytes, params, progress, refs=None):
            self.run_calls += 1
            return {"draft": {"stages": []}}, make_png(color=(1, 2, 3))

    _isolate(monkeypatch, tmp_path)
    studio_api = StudioApi(Flux2Engine(), FakeComfy(),
                           flux3_backend_errors=flux3.backend_errors, flux3_run=flux3)
    app = FastAPI()
    studio_api.register(app)
    resp = _post_generate(TestClient(app), {"engine": "flux2klein"})
    assert resp.status_code == 200
    assert probe_calls == [] and flux3.calls == []


def test_cast_guidance_uses_page_digest_after_sort_and_sends_no_reference(tmp_path, monkeypatch):
    import hashlib

    flux3 = FakeFlux3Run()
    client = _studio_client(monkeypatch, tmp_path, flux3)
    first = make_png(color=(10, 10, 10))
    second = make_png(color=(20, 20, 20))
    guidance = {hashlib.sha256(first).hexdigest(): {"text": "Give the character blue clothing.",
                "boxes": [{"character_id": "hero", "bbox": [0, 0, 12, 12]}], "set_id": "cover", "bank_revision": 4},
                hashlib.sha256(second).hexdigest(): "Give the character red clothing."}
    data = {"engine": "flux3pdd", "use_ref": "false", "prompt": "Colorize the page.",
            "cast_page_guidance": json.dumps(guidance)}
    files = [("files", ("b.png", first, "image/png")), ("files", ("a.png", second, "image/png"))]
    assert client.post("/api/generate", data={**data, "auto_ref": "true"}, files=files).status_code == 400
    assert client.post("/api/generate", data={**data, "ref_path": "reference.png"}, files=files).status_code == 400
    response = client.post("/api/generate", data=data, files=files)
    assert response.status_code == 200
    assert [call["params"].prompt for call in flux3.calls] == [
        "Colorize the page.\n\nGive the character red clothing.",
        "Colorize the page.\n\nGive the character blue clothing.",
    ]
    assert all(not call["refs"] for call in flux3.calls)
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    submitted = events[-1]["gallery"][-1]["run"]["submitted"]
    assert submitted["cast_set_id"] == "cover" and submitted["cast_bank_revision"] == 4
    assert submitted["cast_boxes"][0]["bbox"] == [0, 0, 12, 12]
