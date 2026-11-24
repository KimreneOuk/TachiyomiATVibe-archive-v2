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
import uuid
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
from comfy.supervisor import ComfyUISupervisor
from config import RUNS_DIR, SERVICE_BIND, SERVICE_PORT
from engines.registry import EngineRegistry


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


def build() -> tuple[FastAPI, ComfyUISupervisor]:
    app = FastAPI(title="Unified colorization service — phone gateway + MCT2 studio",
                  lifespan=studio_lifespan)
    client = ComfyUIClient()
    supervisor = ComfyUISupervisor(client)
    styles = _styles_json()

    if os.getenv("CS_MOCK_ENGINES"):  # e2e suite: no models, no ComfyUI child
        from api.bench_api import BenchApi
        from engines.mock import mock_aux, mock_engines, mock_parsers

        parsers = mock_parsers()
        registry = EngineRegistry(mock_engines(), aux=mock_aux())
        store = JobStore(registry=registry)
        PhoneApi(store, registry, styles, parsers).register(app)
        _mount_shared(app, registry, store)
        BenchApi(store, registry, parsers).register(app)
        return app, supervisor

    from api.bench_api import BenchApi
    from engines.depth_shader import DepthShaderService
    from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, parse_flux2_params
    from engines.mangalight import MangaLightParams, MangaLightService, parse_mangalight_params
    from engines.mcv2_enhanced import Mcv2EnhParams, Mcv2EnhService, parse_mcv2enh_params
    from engines.mcv2_official import Mcv2OfficialParams, Mcv2OfficialService, parse_mcv2official_params
    from engines.mcv2_ops import encode_png_bgr
    from pipeline.panel_studio import PanelStudioService

    panel_studio = PanelStudioService()
    mcv2official = Mcv2OfficialService()
    mcv2enh = Mcv2EnhService()

    def _stage_writer(stamp: str, label: str, png: bytes, stages: list) -> None:
        name = f"draftstages_{stamp}_{label}.png"
        (RUNS_DIR / name).write_bytes(png)
        stages.append({"label": label, "url": f"/runs/{name}"})

    def mcv2_draft(image_bytes: bytes, progress, params) -> tuple[bytes, dict]:
        # draft recipe stays fixed: defaults = FFDNet sigma 15, infer size 768
        stamp, stages = uuid.uuid4().hex[:8], []

        def sink(label: str, bgr) -> None:
            _stage_writer(stamp, label, encode_png_bgr(bgr), stages)

        meta, png = mcv2official.run(image_bytes, Mcv2OfficialParams(), progress,
                                     stage_sink=sink)
        meta["stages"] = stages
        return png, meta

    def mcv2enh_draft(image_bytes: bytes, progress, params) -> tuple[bytes, dict]:
        # whole-page draft preset (panel detector module/weights were never
        # ported; standard quality would crash into that missing import)
        stamp, stages = uuid.uuid4().hex[:8], []
        style = getattr(params, "draft_style", "neutral")
        meta, png = mcv2enh.run(image_bytes,
                                Mcv2EnhParams(quality="draft", style=style), progress)
        _stage_writer(stamp, "mcv2enh_draft", png, stages)
        meta["stages"] = stages
        return png, meta

    engine = Flux2KleinEngine(client, panel_detector=panel_studio.detect,
                              panel_upscaler=panel_studio.upscale,
                              draft_providers={"mcv2official": mcv2_draft,
                                               "mcv2enh": mcv2enh_draft})
    mangalight = MangaLightService()
    depth = DepthShaderService()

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
            "run": engine.run,
            "parse": parse_flux2_params,
            "rebuild": lambda d: Flux2KleinParams(**d),
            "resident": engine.resident,
            "estimate_mb": engine.estimate_mb,
            "unload": engine.unload,
            "service": engine,
            # weights live in the ComfyUI child: the sweeper must not "unload"
            # this engine (it would wipe ComfyUI's whole warm cache)
            "proxy": True,
        },
    }
    registry = EngineRegistry(engines, aux={
        "depth": {"resident": depth.resident, "estimate_mb": depth.estimate_mb,
                  "unload": depth.unload, "service": depth},
    })
    store = JobStore(registry=registry)

    parsers = {"mcv2enh": parse_mcv2enh_params, "flux2klein": parse_flux2_params,
               "mcv2official": parse_mcv2official_params,
               "mangalight": parse_mangalight_params}
    PhoneApi(store, registry, styles, parsers).register(app)
    # shared mounts must precede StudioApi: its frontend mount at "/" would
    # shadow every route registered after it (Starlette matches in order)
    _mount_shared(app, registry, store)
    BenchApi(store, registry, parsers).register(app)
    StudioApi(engine, client).register(app)
    return app, supervisor


def _mount_shared(app: FastAPI, registry: EngineRegistry, store: JobStore) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")

    @app.get("/api/health")
    def health():
        return {"engines": registry.engines_health(),
                "queue_depth": store.queue_depth()}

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
