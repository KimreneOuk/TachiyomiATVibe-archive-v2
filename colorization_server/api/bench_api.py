"""Bench API: the experimentation surface — one page through several engines.

Thin router over the SAME JobStore the phone uses (one queue, one retention
policy, /runs/ static). Unlike the phone contract there are no tiers: the UI
sends each engine's raw form keys directly. BENCH_CATALOG owns the per-engine
param schema so the UI renders controls generically; adding an engine is a
server-only change. The phone capabilities catalog is untouched.
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.jobs import JobStore, QueueFull
from config import MAX_PAGE_BYTES
from engines.depth_shader import parse_depth_params
from engines.mcv2_enhanced import STYLES
from engines.registry import EngineRegistry
from pipeline.artifacts import pipelines_catalog

# Depth shading is a shared post-pass for any bench engine (JobStore seam).
DEPTH_PARAMS = [
    {"key": "enable_depth_shading", "label": "Enable depth shading", "type": "toggle", "default": False},
    {"key": "depth_shading_strength", "label": "Strength", "type": "range",
     "min": 0, "max": 1, "step": 0.05, "default": 0.35},
    {"key": "depth_specular_strength", "label": "Specular", "type": "range",
     "min": 0, "max": 1, "step": 0.05, "default": 0.25},
    {"key": "depth_light_direction", "label": "Light", "type": "select",
     "default": "auto", "options": ["auto", "top-left", "top-right", "top", "front"]},
]

BENCH_CATALOG = {
    "mcv2enh": {
        "label": "MCV2 Enhanced",
        "accepts_refs": False,
        "params": [
            {"key": "enh_style", "label": "Style", "type": "select",
             "default": "neutral", "options": list(STYLES)},
            {"key": "enh_quality", "label": "Quality", "type": "select",
             "default": "standard", "options": ["draft", "standard", "ultra"]},
            {"key": "enh_hints", "label": "CLIP hints", "type": "toggle", "default": True},
            {"key": "enh_deherron", "label": "Deherron", "type": "toggle", "default": True},
            {"key": "enh_deherron_strength", "label": "Deherron strength", "type": "range",
             "min": 0, "max": 1, "step": 0.05, "default": 0.55},
            {"key": "enh_saturation", "label": "Saturation (0 = preset)", "type": "range",
             "min": 0, "max": 2, "step": 0.05, "default": 0},
            {"key": "enh_denoise_sigma", "label": "Denoise sigma (-1 = preset)", "type": "range",
             "min": -1, "max": 60, "step": 1, "default": -1},
            {"key": "enh_cel", "label": "Cel shading (-1 = preset)", "type": "range",
             "min": -1, "max": 1, "step": 0.05, "default": -1},
            {"key": "enh_guided_filter", "label": "Guided filter", "type": "toggle", "default": True},
            {"key": "enh_hard_masks", "label": "Hard masks", "type": "toggle", "default": True},
            {"key": "enh_neutral", "label": "Neutral balance", "type": "toggle", "default": True},
            {"key": "enh_skin", "label": "Skin protection", "type": "toggle", "default": True},
            {"key": "enh_fill", "label": "Fill whites", "type": "toggle", "default": True},
        ],
    },
    "mcv2official": {
        "label": "MCV2 Official (plain)",
        "accepts_refs": False,
        "params": [
            {"key": "off_infer_size", "label": "Infer size", "type": "select",
             "default": 768, "options": [512, 576, 640, 768, 896, 1024]},
            {"key": "off_denoise_sigma", "label": "Denoise sigma (0 = off)", "type": "range",
             "min": 0, "max": 60, "step": 1, "default": 15},
        ],
    },
    "mangalight": {
        "label": "Manga Light",
        "accepts_refs": False,
        "params": [
            {"key": "ml_recipe", "label": "Recipe", "type": "select",
             "default": "branch", "options": ["branch", "upstream"]},
            {"key": "ml_denoise_mode", "label": "Denoise", "type": "select",
             "default": "FFDNET", "options": ["FFDNET", "NONE"]},
            {"key": "infer_size", "label": "Infer size (upstream recipe)", "type": "select",
             "default": 768, "options": [512, 640, 768, 896, 1024]},
            {"key": "use_sam", "label": "Use SAM", "type": "toggle", "default": True},
        ],
    },
    "flux2klein": {
        "label": "FLUX.2 Klein",
        "accepts_refs": True,
        "params": [
            {"key": "f2_engine", "label": "Engine", "type": "select",
             "default": "nvfp4", "options": ["fp8", "nvfp4"]},
            {"key": "f2_encoder", "label": "Text encoder", "type": "select",
             "default": "fp4", "options": ["fp4", "bf16"]},
            {"key": "f2_prompt", "label": "Prompt", "type": "text", "default": ""},
            {"key": "f2_steps", "label": "Steps", "type": "range",
             "min": 1, "max": 4, "step": 1, "default": 2},
            {"key": "f2_megapixels", "label": "Megapixels", "type": "range",
             "min": 0.5, "max": 2.0, "step": 0.1, "default": 1.0},
            {"key": "f2_seed", "label": "Seed (empty = random)", "type": "text", "default": ""},
            {"key": "f2_draft_refine", "label": "Draft refine (MCV2 draft, then FLUX recolours it)", "type": "toggle",
             "default": False},
            {"key": "f2_draft_source", "label": "Draft source", "type": "select",
             "default": "mcv2enh", "options": ["mcv2official", "mcv2enh"]},
            {"key": "f2_draft_style", "label": "Draft style (enhanced)", "type": "select",
             "default": "neutral", "options": list(STYLES)},
            {"key": "f2_kv_cache", "label": "KV cache (refine)", "type": "toggle", "default": False},
            {"key": "f2_panel_mode", "label": "Panel mode", "type": "toggle", "default": False},
            {"key": "f2_panel_upscale", "label": "Panel upscale", "type": "toggle", "default": False},
            {"key": "f2_pipeline", "label": "Pipeline", "type": "select",
             "default": "legacy_v0", "options": ["legacy_v0", "pipeline_v1", "pipeline_v2", "pipeline_v3"]},
            {"key": "f2_capture_raw", "label": "Capture raw stages", "type": "toggle", "default": True},
            {"key": "f2_evaluations", "label": "V2 evaluations (pipeline_v2 only)",
             "type": "text", "default": ""},
            {"key": "f2_strength", "label": "V2 strength: native | native_grid:N | sigma:x",
             "type": "text", "default": ""},
            {"key": "f2_draft_chroma", "label": "V2 draft chroma 0.0-1.0",
             "type": "text", "default": ""},
            {"key": "f2_restoration_variant", "label": "V1 restoration variant (pipeline_v1 only)",
             "type": "text", "default": ""},
        ],
    },
}


class BenchApi:
    def __init__(self, store: JobStore, registry: EngineRegistry, parsers: dict):
        self._store = store
        self._registry = registry
        self._parsers = parsers  # engine id -> parse(form_fields) -> (params, errors)

    def register(self, app: FastAPI) -> None:
        app.get("/api/bench/engines")(self._engines_route)
        app.post("/api/bench/jobs")(self._jobs_route)
        app.get("/api/bench/jobs/{job_id}")(self._job_route)
        app.get("/api/bench/history")(self._history_route)
        app.post("/api/bench/jobs/{job_id}/cancel")(self._cancel_route)

    def _engines_route(self):
        health = self._registry.engines_health()
        engines = []
        for eid, spec in BENCH_CATALOG.items():
            state = health.get(eid, {})
            engines.append({
                "id": eid,
                "label": spec["label"],
                "params": spec["params"],
                "accepts_refs": spec["accepts_refs"],
                "resident": bool(state.get("resident")),
                "warm": bool(state.get("warm")) if state.get("warm") is not None else bool(state.get("resident")),
                "estimate_mb": state.get("estimate_mb", 0),
            })
        return {"engines": engines, "pipelines": pipelines_catalog(),
                "depth_params": DEPTH_PARAMS,
                "queue_depth": self._store.queue_depth(),
                "queue_max": self._store.queue_max}

    async def _jobs_route(self, request: Request):
        form = await request.form()
        image = form.get("image")
        if image is None or not hasattr(image, "read"):
            raise HTTPException(status_code=400, detail="missing image")
        raw = await image.read()
        await image.close()
        if not raw:
            raise HTTPException(status_code=400, detail="empty image")
        if len(raw) > MAX_PAGE_BYTES:
            raise HTTPException(status_code=413, detail="page too large")

        requested = [m.strip().lower() for m in str(form.get("engines") or "").split(",")]
        selected = []
        for m in requested:  # dedupe, preserve queue order
            if m and m not in selected:
                selected.append(m)
        unknown = [m for m in selected if m not in BENCH_CATALOG]
        if unknown:
            raise HTTPException(status_code=400, detail=f"unknown engines: {unknown}; GET /api/bench/engines")
        if not selected:
            raise HTTPException(status_code=400, detail="no engines selected")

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
        if len(ref_bytes) > 3:
            raise HTTPException(status_code=400, detail="max 3 reference images")
        if ref_bytes and not any(BENCH_CATALOG[m]["accepts_refs"] for m in selected):
            raise HTTPException(status_code=400,
                                detail=f"references need an engine with refs support (got {selected})")

        fields = {k: str(form[k]) for k in form.keys()
                  if k != "engines" and not hasattr(form[k], "read")}
        depth, depth_errors = parse_depth_params(fields)
        if depth_errors:
            raise HTTPException(status_code=400, detail="; ".join(depth_errors))

        jobs, errors = {}, {}
        for m in selected:
            params, param_errors = self._parsers[m](fields)
            if param_errors:
                errors[m] = "; ".join(param_errors)
                continue
            # "model" makes the dedupe signature engine-specific when the same
            # form drives several engines at once
            engine_fields = {"model": m, **fields}
            refs_for_engine = ref_bytes if BENCH_CATALOG[m]["accepts_refs"] else None
            try:
                jobs[m] = self._store.submit(
                    m, raw, params, engine_fields,
                    ref_bytes=refs_for_engine or None, depth=vars(depth))
            except QueueFull as exc:
                errors[m] = str(exc)
        return JSONResponse({"jobs": jobs, "errors": errors})

    def _job_route(self, job_id: str):
        record = self._store.job(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown or evicted job")
        return record

    def _history_route(self):
        return {"history": self._store.history()}

    def _cancel_route(self, job_id: str):
        result = self._store.cancel(job_id)
        if result is None:
            raise HTTPException(status_code=404, detail="unknown or evicted job")
        if result["state"] in ("done", "error"):
            raise HTTPException(status_code=409, detail=f"job already {result['state']}")
        return result
