"""Phone API: the /lan/v1 + /api/lan/v1 contract, byte-compatible with the
old standalone gateway.

The desktop owns all configuration; the phone only names what it wants
(engine, tier, chapter, panel flags, p_<key> params validated against the
capabilities catalog). Submission goes straight into the JobStore — there is
no second hop. NO authentication (user request, trusted private Wi-Fi):
plaintext HTTP, never claim encryption. Routes live under BOTH /lan/v1 and
/api/lan/v1 (client compatibility).
"""
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from config import DEFAULT_TIER, FLUX_TIERS, MCV2ENH_TIERS, MAX_PAGE_BYTES, SERVICE_PORT
from engines.depth_shader import parse_depth_params
from engines.flux3_pdd import MEGAPIXELS_DEFAULT, MEGAPIXELS_MAX, MEGAPIXELS_MIN, MEGAPIXELS_STEP, PDD_STEPS
from engines.registry import EngineRegistry
from pipeline.artifacts import pipelines_catalog
from api.jobs import JobStore, QueueFull

API_VERSION = "1"
STATUS_MAP = {"queued": "queued", "running": "running", "done": "done",
              "error": "failed", "cancelled": "cancelled"}

ENGINES_CATALOG = {
    "mcv2enh": {
        "label": "MCV2 Enhanced (Comic Color)",
        "tiers": ["fast", "balanced", "quality"],
        "params": [
            {"key": "enh_style", "label": "Style", "type": "options",
             "default": "neutral", "options": ["manhwa", "marvel", "neutral", "pulp",
                                               "seinen", "shonen", "watercolor", "webtoon"]},
            {"key": "enh_denoise_sigma", "label": "Denoise (FFDNet)", "type": "options",
             "default": "-1", "options": ["-1", "0"]},
        ],
        "features": {"refs": False, "chapter": True, "panel_mode": False, "upscale": False},
        "tier_map": MCV2ENH_TIERS,
    },
    "flux2klein": {
        "label": "FLUX.2 Klein (desktop GPU)",
        "tiers": ["fast", "balanced", "quality"],
        "params": [
            {"key": "f2_engine", "label": "Engine", "type": "options",
             "default": "nvfp4", "options": ["fp8", "nvfp4"]},
            {"key": "f2_encoder", "label": "Text Encoder", "type": "options",
             "default": "fp4", "options": ["fp4", "bf16"]},
            {"key": "f2_prompt", "label": "Prompt", "type": "text", "default": ""},
            {"key": "f2_steps", "label": "Steps", "type": "options",
             "default": "2", "options": ["1", "2", "3", "4"]},
            {"key": "f2_megapixels", "label": "Megapixels", "type": "options",
             "default": "1.0", "options": ["0.5", "1.0", "1.5", "2.0"]},
            {"key": "f2_seed", "label": "Seed (empty = random)", "type": "text", "default": ""},
            {"key": "f2_pipeline", "label": "Pipeline", "type": "options",
             "default": "legacy_v0", "options": ["legacy_v0", "pipeline_v1", "pipeline_v2", "pipeline_v3"]},
            {"key": "f2_capture_raw", "label": "Capture raw stages", "type": "options",
             "default": "true", "options": ["true", "false"]},
            {"key": "f2_evaluations", "label": "V2 evaluations (pipeline_v2 only)",
             "type": "options", "default": "", "options": ["1", "2", "3", "4"]},
            {"key": "f2_strength", "label": "V2 strength: native | native_grid:N | sigma:x",
             "type": "text", "default": ""},
            {"key": "f2_draft_chroma", "label": "V2 draft chroma 0.0-1.0",
             "type": "text", "default": ""},
            {"key": "f2_restoration_variant", "label": "V1 restoration variant (pipeline_v1 only)",
             "type": "text", "default": ""},
        ],
        "features": {"refs": True, "chapter": True, "panel_mode": True, "upscale": True},
        "tier_map": FLUX_TIERS,
    },
}


ENGINES_CATALOG["flux3pdd"] = {
    "label": "FLUX.3 Klein PDD (desktop GPU)",
    # No Fast/Balanced/Quality presets: the output size is a plain setting.
    "tiers": [],
    "params": [
        {"key": "f3_prompt", "label": "Prompt", "type": "text", "default": ""},
        {"key": "f3_megapixels", "label": "Megapixels", "type": "range",
         "default": str(MEGAPIXELS_DEFAULT), "min": MEGAPIXELS_MIN,
         "max": MEGAPIXELS_MAX, "step": MEGAPIXELS_STEP},
        {"key": "f3_steps", "label": "Steps", "type": "options",
         "default": PDD_STEPS[0], "options": list(PDD_STEPS)},
    ],
    "features": {"refs": True, "chapter": False, "panel_mode": False, "upscale": False},
    "tier_map": {},
}


class PhoneApi:
    def __init__(self, store: JobStore, registry: EngineRegistry, styles: list[dict],
                 parsers: dict[str, callable]):
        self._store = store
        self._registry = registry
        self._styles = styles
        self._style_keys = {s["key"] for s in styles}
        self._parsers = parsers  # engine id -> parse(form_fields) -> (params, errors)

    def register(self, app: FastAPI) -> None:
        pairs = []
        for base in ("/lan/v1", "/api/lan/v1"):
            pairs += [
                ("GET", f"{base}/capabilities", self._cap_route),
                ("POST", f"{base}/jobs", self._jobs_route),
                ("GET", f"{base}/jobs/{{job_id}}", self._status_route),
                ("GET", f"{base}/jobs/{{job_id}}/result", self._result_route),
                ("POST", f"{base}/jobs/{{job_id}}/ack", self._ack_route),
                ("POST", f"{base}/jobs/{{job_id}}/cancel", self._cancel_route),
            ]
        for method, path, fn in pairs:
            getattr(app, method.lower())(path)(fn)

    # ---- capabilities ----

    def _capabilities(self) -> dict:
        health = self._registry.engines_health()
        engines = []
        for eid, spec in ENGINES_CATALOG.items():
            state = health.get(eid, {})
            warm = state["warm"] if state.get("warm") is not None else state.get("resident")
            engines.append({
                "id": eid,
                "label": spec["label"],
                "tiers": spec["tiers"],
                "params": spec["params"],
                "features": spec["features"],
                "warm": warm,
            })
        return {
            "api_version": API_VERSION,
            "engine": "mcv2enh",
            "engines": engines,
            "pipelines": pipelines_catalog(),  # additive; old clients ignore
            "default_tier": DEFAULT_TIER,
            "preset": {"quality": "draft", "infer_size": 576, "whole_page": True},
            "preset_short": "576 draft whole page",
            "styles": self._styles,
            "depth": {"available": True, "default": "off"},
            "max_image_bytes": MAX_PAGE_BYTES,
            "queue_max": self._store.queue_max,
            "retention_jobs": self._store.retention_jobs,
            "result_retention_seconds": None,  # until-ack / eviction, not time
            "auth": "none",  # trusted-LAN prototype: no pairing, no tokens
            "transport": "plaintext-http",  # honest disclosure — never claim encryption
            "fixed_port": SERVICE_PORT,
            "warm": bool(health.get("mcv2enh", {}).get("resident")),
        }

    def _cap_route(self):
        return self._capabilities()

    # ---- submit ----

    @staticmethod
    def _truthy(v) -> bool:
        return str(v or "").strip().lower() in ("1", "true", "yes", "on")

    async def _jobs_route(self, request: Request):
        form = await request.form()
        image = form.get("image")
        if image is None or not hasattr(image, "read"):
            raise HTTPException(status_code=400, detail="missing image")
        style = str(form.get("style") or "neutral").strip().lower()
        if style not in self._style_keys:
            raise HTTPException(status_code=400, detail="unknown style; GET capabilities")
        depth_raw = str(form.get("depth_enabled") if str(form.get("depth_enabled") or "").strip() != ""
                        else form.get("depth_on") or "").strip().lower() or "0"  # contract default: off
        if depth_raw not in ("0", "1", "true", "false"):
            raise HTTPException(status_code=400, detail="depth_enabled must be 0/1")
        depth_bool = depth_raw in ("1", "true")
        client_job_id = str(form.get("client_job_id") or "").strip()

        engine = str(form.get("engine") or "").strip().lower()
        tier = str(form.get("tier") or "").strip().lower()
        chapter_id = str(form.get("chapter_id") or "").strip()
        panel_flag = self._truthy(form.get("panel_mode"))
        upscale_flag = self._truthy(form.get("upscale"))
        p_params = {k[2:]: str(form[k]) for k in form.keys()
                    if k.startswith("p_") and not hasattr(form[k], "read")}
        catalog = ENGINES_CATALOG.get(engine) if engine else None
        if engine and catalog is None:
            raise HTTPException(status_code=400, detail="unknown engine; GET capabilities")
        if tier and tier not in ("fast", "balanced", "quality"):
            raise HTTPException(status_code=400, detail="tier must be fast/balanced/quality")
        if catalog is not None:
            unknown = [k for k in p_params if k not in {prm["key"] for prm in catalog["params"]}]
            if unknown:
                raise HTTPException(status_code=400, detail=f"unknown params for {engine}: {unknown}")
            feats = catalog["features"]
            if panel_flag and not feats["panel_mode"]:
                raise HTTPException(status_code=400, detail=f"{engine} does not support panel mode")
            if upscale_flag and not feats["upscale"]:
                raise HTTPException(status_code=400, detail=f"{engine} does not support upscale")
            if chapter_id and not feats["chapter"]:
                raise HTTPException(status_code=400, detail=f"{engine} does not support chapter chaining")
            if not tier:
                tier = DEFAULT_TIER

        raw = await image.read()
        await image.close()
        if not raw:
            raise HTTPException(status_code=400, detail="empty image")
        if len(raw) > MAX_PAGE_BYTES:
            raise HTTPException(status_code=413, detail="page too large")
        ref_bytes = []
        for rf in (form.getlist("refs") if hasattr(form, "getlist") else []):
            if not hasattr(rf, "read"):
                continue
            rb = await rf.read()
            await rf.close()
            if not rb:
                continue
            if len(rb) > MAX_PAGE_BYTES:
                raise HTTPException(status_code=413, detail="reference too large")
            ref_bytes.append(rb)
        if ref_bytes and (catalog is None or not catalog["features"]["refs"]):
            raise HTTPException(status_code=400, detail="reference images need an engine with refs support")
        if len(ref_bytes) > 3:
            raise HTTPException(status_code=400, detail="max 3 reference images")

        fields = self._engine_fields(catalog, engine, tier, style, depth_bool,
                                     chapter_id, panel_flag, upscale_flag, p_params)
        if catalog is None:  # legacy prototype contract always meant mcv2enh
            engine = "mcv2enh"
        params, errors = self._parsers[engine](fields)
        if errors:
            raise HTTPException(status_code=400, detail="; ".join(errors))
        depth = vars(parse_depth_params(fields)[0])

        try:
            job_id = self._store.submit(
                engine, raw, params, fields, ref_bytes=ref_bytes or None,
                client_job_id=client_job_id, depth=depth)
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc))
        record = self._store.job(job_id) or {}
        return JSONResponse({"job_id": job_id, "status": STATUS_MAP.get(record.get("status", "queued"), "queued")},
                            status_code=200 if record.get("status") in ("done", "failed", "cancelled")
                            else 202)

    def _engine_fields(self, catalog, engine, tier, style, depth_bool, chapter_id,
                       panel_flag, upscale_flag, p_params) -> dict:
        """Desktop-owned expansion: tier map + engine fixed fields + p_ params."""
        if catalog is None:  # legacy prototype contract
            return {"model": "mcv2enh", "enh_style": style, "enh_quality": "draft",
                    "enable_depth_shading": "true" if depth_bool else "false"}
        fields = {"model": engine}
        fields.update(catalog["tier_map"].get(tier, {}))
        fields.update(p_params)
        if engine == "mcv2enh":
            fields["enh_style"] = style
            fields["enable_depth_shading"] = "true" if depth_bool else "false"
            if chapter_id:  # engine-side chain: continue the most recent session
                fields["enh_chain"] = "true"
        elif engine == "flux2klein":
            if chapter_id:
                fields["f2_chapter_id"] = chapter_id
            if panel_flag:
                fields["f2_panel_mode"] = "true"
            if upscale_flag:
                fields["f2_panel_upscale"] = "true"
        return fields

    # ---- status / result / ack / cancel ----

    def _status_route(self, job_id: str, wait: int = 0):
        deadline = time.time() + max(0, min(int(wait), 10))
        while True:
            record = self._store.job(job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="unknown or evicted job")
            status = STATUS_MAP.get(record["status"], record["status"])
            if status in ("done", "failed", "cancelled") or time.time() >= deadline:
                prog = record.get("progress") or {}
                frac = prog.get("done", 0) / prog["total"] if prog.get("total") else 0
                body = {"job_id": job_id, "status": status,
                        "result_available": status == "done",
                        "progress": {"stage": prog.get("label", status),
                                     "frac": round(float(frac), 3)} if prog else None,
                        "queued_ahead": max(0, self._store.queue_depth() - 1)}
                snap = record.get("snapshot") or {}
                run_block = {k: snap[k] for k in
                             ("id", "pipeline", "seed", "panel_seeds", "wall_secs",
                              "terminal_status", "error", "restoration_profile")
                             if k in snap}
                if run_block:
                    body["run"] = run_block  # additive; old clients ignore
                if status == "failed":
                    body["error"] = record.get("error", "job failed")[:200]
                return body
            time.sleep(0.5)  # threadpool-bounded sync poll (3-device prototype scale)

    def _result_route(self, job_id: str):
        record = self._store.job(job_id)
        if record is None:
            if self._store.gone_state(job_id) == "acked":  # gateway contract: explicit Gone
                raise HTTPException(status_code=410, detail="result removed after ack")
            raise HTTPException(status_code=404, detail="unknown or evicted job")
        status = STATUS_MAP.get(record["status"], record["status"])
        if status == "failed":
            raise HTTPException(status_code=409, detail=f"job failed: {record.get('error')}")
        if status != "done":
            raise HTTPException(status_code=409, detail="not done yet; keep polling")
        result_file = self._store.result_url(job_id)
        if not result_file:
            raise HTTPException(status_code=502, detail="result file missing")
        return FileResponse(self._store._runs_dir / result_file, media_type="image/png",
                            headers={"Content-Disposition":
                                     f'attachment; filename="{job_id}.png"'})

    def _ack_route(self, job_id: str, body: dict = None):
        try:
            response, cleanup = self._store.ack(job_id)
        except KeyError:
            print(f"[phone-api] ack {job_id}: unknown or evicted", flush=True)
            raise HTTPException(status_code=404, detail="unknown or evicted job")
        except PermissionError:
            record = self._store.job(job_id)
            status = record["status"] if record else "?"
            print(f"[phone-api] ack {job_id}: rejected status={status}", flush=True)
            raise HTTPException(status_code=409, detail="job not done; ack after save only")
        for f in cleanup.get("files", []):
            self._store.delete_run_file(f)
        print(f"[phone-api] ack {job_id}: ok", flush=True)
        return response

    def _cancel_route(self, job_id: str):
        result = self._store.cancel(job_id)
        if result is None:
            raise HTTPException(status_code=404, detail="unknown or evicted job")
        if result["state"] in ("done", "error"):
            raise HTTPException(status_code=409, detail=f"job already {result['state']}")
        return result
