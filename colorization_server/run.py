"""Unified colorization service entry point.

One command starts everything: ComfyUI (spawned or adopted) plus this
process, which serves the phone API, the MCT2 studio API and the web UI on
one fixed port. Without --lan the service binds loopback only; --lan opts
into the trusted private Wi-Fi surface (RFC1918-only, no auth by design).
"""
import argparse
import os
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api.jobs import JobStore
from api.phone_api import PhoneApi
from api.studio_api import StudioApi, studio_lifespan
from comfy.client import ComfyUIClient
from comfy.backend_handoff import ComfyBackendHandoff
from comfy.supervisor import ComfyUISupervisor
from config import COMFY_DESKTOP_ADDRESS, MAX_PAGE_BYTES, RUNS_DIR, SERVICE_BIND, SERVICE_PORT
from engines.registry import EngineRegistry
from studio.batch_session import studio_busy


def _is_private_ip(ip: str) -> bool:
    """RFC1918 check: only private LANs may be served."""
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    return (a == 10 or (a == 172 and 16 <= b <= 31)
            or (a == 192 and b == 168))


def _primary_lan_ip():
    """Best-effort non-loopback IPv4 of this machine (no packet sent)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("100.100.100.100", 80))  # unroutable; selects default route
            ip = s.getsockname()[0]
        finally:
            s.close()
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def _styles_json() -> list[dict]:
    from core.presets import all_styles_json  # vendored ColorComic presets

    return all_styles_json()


def _mount_cast(app: FastAPI) -> None:
    """Cast API: CPU-only v3 analysis/hint surface; generation stays gated.

    Registered ahead of the studio UI mount so route order keeps /api/cast
    reachable; mask cache cap is env-tunable bytes (eviction answers 410).
    """
    from api.cast_api import CastApi
    from config import STUDIO_DATA_DIR
    from pipeline.cast.adapters import CachedMagiv2DetectorAdapter
    from pipeline.cast.magiv2_runtime import Magiv2Runtime
    from pipeline.cast.review import CastReview

    def _env_int(name: str, default: int) -> int:
        try:
            return max(1, int(os.getenv(name, str(default))))
        except (TypeError, ValueError):
            return default

    runtime = Magiv2Runtime()
    review = CastReview(runtime, STUDIO_DATA_DIR / "cast_banks")

    def detect_objects(image, _device):
        return runtime.detect_objects(image)

    detector = CachedMagiv2DetectorAdapter(
        detect_fn=detect_objects if not runtime.unavailable_reason() else None,
    )
    CastApi(
        detector=detector,
        bank_store=review,
        review=review,
        analysis_cache_bytes=_env_int("LAN_CAST_ANALYSIS_CACHE_BYTES", 256 * 1024 * 1024),
        max_decoded_pixels=_env_int("LAN_CAST_MAX_DECODED_PIXELS", 40_000_000),
        max_upload_bytes=_env_int("LAN_CAST_MAX_UPLOAD_BYTES", MAX_PAGE_BYTES),
        max_json_bytes=_env_int("LAN_CAST_MAX_JSON_BYTES", 2 * 1024 * 1024),
        max_regions=_env_int("LAN_CAST_MAX_REGIONS", 512),
    ).register(app)


def build() -> tuple[FastAPI, ComfyUISupervisor]:
    app = FastAPI(title="Unified colorization service — phone gateway + MCT2 studio",
                  lifespan=studio_lifespan)
    client = ComfyUIClient()
    supervisor = ComfyUISupervisor(client)
    styles = _styles_json()

    if os.getenv("CS_MOCK_ENGINES"):  # e2e suite: no models, no ComfyUI child
        from api.bench_api import BenchApi
        from engines.mock import mock_aux, mock_engines, mock_parsers
        from pipeline.artifacts import PIPELINE_LEGACY_V0, PIPELINE_V1
        from pipeline.clean_post import run_pipeline_v1
        from pipeline.dispatch import PipelineDispatcher

        parsers = mock_parsers()
        engine_entries = mock_engines()
        registry = EngineRegistry(engine_entries, aux=mock_aux())
        # Mock build exercises the same dispatch seam as the real one, so
        # integration tests cannot diverge from production routing.
        dispatcher = PipelineDispatcher()
        mock_flux = engine_entries["flux2klein"]["service"]
        dispatcher.register(
            PIPELINE_LEGACY_V0,
            lambda img, p, prog, refs=None: registry.run_serialized(
                mock_flux.run, img, p, prog, refs=refs))
        dispatcher.register(
            PIPELINE_V1,
            lambda img, p, prog, refs=None: registry.run_serialized(
                run_pipeline_v1, mock_flux, img, p, prog, refs=refs))
        engine_entries["flux2klein"]["run"] = dispatcher.run
        store = JobStore(registry=registry)
        PhoneApi(store, registry, styles, parsers).register(app)
        _mount_shared(app, registry, store)
        BenchApi(store, registry, parsers).register(app)
        _mount_cast(app)
        return app, supervisor

    from api.bench_api import BenchApi
    from engines.depth_shader import DepthShaderService
    from engines.draft_service import DraftService
    from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, parse_flux2_params
    from engines.flux3_pdd import Flux3PddEngine, Flux3PddParams, parse_flux3_params
    from engines.mangalight import MangaLightParams, MangaLightService, parse_mangalight_params
    from engines.mcv2_enhanced import Mcv2EnhParams, Mcv2EnhService, parse_mcv2enh_params
    from engines.mcv2_official import Mcv2OfficialParams, Mcv2OfficialService, parse_mcv2official_params
    from pipeline.artifacts import PIPELINE_LEGACY_V0, PIPELINE_V1
    from pipeline.clean_post import run_pipeline_v1
    from pipeline.dispatch import PipelineDispatcher
    from pipeline.panel_studio import PanelStudioService

    panel_studio = PanelStudioService()
    mcv2official = Mcv2OfficialService()
    mcv2enh = Mcv2EnhService()

    draft_service = DraftService(mcv2official, mcv2enh, runs_dir=RUNS_DIR)
    engine = Flux2KleinEngine(
        client,
        panel_detector=panel_studio.detect,
        panel_upscaler=panel_studio.upscale,
        draft_providers=draft_service.providers,
    )
    draft_service.make_room = engine.make_room

    flux3_client = ComfyUIClient(server_address=COMFY_DESKTOP_ADDRESS)
    flux3_engine = Flux3PddEngine(flux3_client)
    mangalight = MangaLightService()
    depth = DepthShaderService()

    dispatcher = PipelineDispatcher()
    engines = {
        "mcv2enh": {
            "run": mcv2enh.run,
            "parse": parse_mcv2enh_params,
            "rebuild": lambda d: Mcv2EnhParams(**d),
            "resident": mcv2enh.resident,
            "estimate_mb": mcv2enh.estimate_mb,
            "unload": mcv2enh.unload,
            "service": mcv2enh,
        },
        "mcv2official": {
            "run": mcv2official.run,
            "parse": parse_mcv2official_params,
            "rebuild": lambda d: Mcv2OfficialParams(**d),
            "resident": mcv2official.resident,
            "estimate_mb": mcv2official.estimate_mb,
            "unload": mcv2official.unload,
            "service": mcv2official,
        },
        "mangalight": {
            "run": mangalight.run,
            "parse": parse_mangalight_params,
            "rebuild": lambda d: MangaLightParams(**d),
            "resident": mangalight.resident,
            "estimate_mb": mangalight.estimate_mb,
            "unload": mangalight.unload,
            "service": mangalight,
        },
        "flux2klein": {
            "run": dispatcher.run,
            "parse": parse_flux2_params,
            "rebuild": lambda d: Flux2KleinParams(**d),
            "resident": engine.resident,
            "estimate_mb": engine.estimate_mb,
            "unload": engine.unload,
            "unload_idle": engine.unload_idle,
            "service": engine,
            # weights live in the ComfyUI child: the sweeper must not "unload"
            # this engine (it would wipe ComfyUI's whole warm cache)
            "proxy": True,
        },
    }
    engines["flux3pdd"] = {
        "run": flux3_engine.run, "parse": parse_flux3_params,
        "rebuild": lambda d: Flux3PddParams(**d),
        "resident": flux3_engine.resident, "estimate_mb": flux3_engine.estimate_mb,
        "unload": flux3_engine.unload, "unload_idle": flux3_engine.unload_idle,
        "service": flux3_engine, "proxy": True,
    }
    registry = EngineRegistry(engines, aux={
        "depth": {"resident": depth.resident, "estimate_mb": depth.estimate_mb,
                  "unload": depth.unload, "service": depth},
    })
    handoff = ComfyBackendHandoff(registry.exec_lock, {
        "flux2klein": (client, engine.unload_idle),
        "flux3pdd": (flux3_client, flux3_engine.unload_idle),
    })
    dispatcher.register(
        PIPELINE_LEGACY_V0,
        lambda img, p, prog, refs=None: handoff.run(
            "flux2klein", engine.run, img, p, prog, refs=refs))
    dispatcher.register(
        PIPELINE_V1,
        lambda img, p, prog, refs=None: handoff.run(
            "flux2klein", run_pipeline_v1, engine, img, p, prog, refs=refs))

    def run_flux3(image_bytes, params, progress, refs=None, *, cancel_check=None):
        return handoff.run("flux3pdd", flux3_engine.run, image_bytes, params, progress,
                           refs=refs, cancel_check=cancel_check)

    engines["flux3pdd"]["run"] = run_flux3
    store = JobStore(registry=registry)

    parsers = {"mcv2enh": parse_mcv2enh_params, "flux2klein": parse_flux2_params,
               "flux3pdd": parse_flux3_params,
               "mcv2official": parse_mcv2official_params,
               "mangalight": parse_mangalight_params}
    PhoneApi(store, registry, styles, parsers).register(app)
    # shared mounts must precede StudioApi: its frontend mount at "/" would
    # shadow every route registered after it (Starlette matches in order)
    _mount_shared(app, registry, store)
    BenchApi(store, registry, parsers).register(app)
    _mount_cast(app)
    # Studio drives the dispatcher, not the raw engine: run() resolves the
    # pipeline, resolve() powers the preflight; lifecycle stays on the engine
    StudioApi(dispatcher, client, flux3_backend_errors=flux3_engine.backend_errors,
              flux3_run=run_flux3, flux3_client=flux3_client).register(app)
    return app, supervisor


def _mount_shared(app: FastAPI, registry: EngineRegistry, store: JobStore) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")

    @app.get("/api/health")
    def health():
        # busy spans every generation surface: phone/bench jobs hold
        # registry.busy, studio SSE batches hold the run guard instead.
        return {"engines": registry.engines_health(),
                "queue_depth": store.queue_depth(),
                "busy": bool(registry.busy or store.in_flight() > 0 or studio_busy())}

    @app.post("/api/unload/{engine}")
    def unload_engine(engine: str):
        try:
            result = registry.unload_engine(engine)
        except (ValueError, RuntimeError) as exc:
            from fastapi import HTTPException
            raise HTTPException(status_code=409, detail=str(exc))
        result["engines"] = registry.engines_health()
        return result

    @app.post("/api/unload")
    def unload_all():
        return {"unloaded": registry.unload_idle(), "engines": registry.engines_health()}


def main():
    ap = argparse.ArgumentParser(description="Unified colorization service")
    ap.add_argument("--lan", action="store_true",
                    help="opt-in: bind 0.0.0.0 (LAN). Refuses without it.")
    ap.add_argument("--no-comfy", action="store_true",
                    help="do not start ComfyUI (it is already running elsewhere)")
    args = ap.parse_args()

    bind = SERVICE_BIND
    if args.lan:
        bind = "0.0.0.0"
    elif bind == "0.0.0.0":
        print("[service] refusing to bind LAN without --lan (opt-in)", flush=True)
        sys.exit(2)
    if args.lan:
        ip = _primary_lan_ip()
        if ip is None or not _is_private_ip(ip):
            print(f"[service] FATAL: detected address {ip} is not a private "
                  "LAN IP — refusing to serve; connect to a private "
                  "Wi-Fi/LAN and relaunch", flush=True)
            sys.exit(2)

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((bind if bind != "0.0.0.0" else "", SERVICE_PORT))
    except OSError:
        print(f"[service] FATAL: fixed port {SERVICE_PORT} is already in use "
              "— the port never changes by design; free it or stop the "
              "other program, then relaunch", flush=True)
        sys.exit(2)
    finally:
        probe.close()

    app, supervisor = build()
    if not args.no_comfy:
        state = supervisor.ensure_running()
        print(f"[service] ComfyUI engine: {state}", flush=True)

    print(f"[service] unified API on http://{bind}:{SERVICE_PORT} "
          "(phone /lan/v1 + /api/lan/v1; studio /api/* + UI)", flush=True)
    if args.lan:
        print(f"[service] phone entry — enter this desktop IP in the app: "
              f"http://{_primary_lan_ip() or '<desktop-ip>'}:{SERVICE_PORT}/lan/v1", flush=True)
    print("[service] WARNING: plaintext HTTP with NO authentication on --lan — "
          "trusted private Wi-Fi only.", flush=True)
    try:
        uvicorn.run(app, host=bind, port=SERVICE_PORT, log_level="warning")
    finally:
        supervisor.stop()


if __name__ == "__main__":
    main()
