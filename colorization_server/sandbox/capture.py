"""Supervised GPU capture session (Phase 1).

Double-gated: refuses without --allow-gpu-capture AND runs only while the
studio is idle. ComfyUI weights live in a separate shared process, so:
  - This standalone harness CANNOT acquire the server's in-process
    EngineRegistry exec lock. Pre-run HTTP queue/status probes (/queue,
    /system_stats, /api/health, /api/status) are non-atomic point-in-time
    checks (disclosed explicitly; never claimed fully safe), failing closed
    whenever busy or unobservable.
  - Capture NEVER calls engine.unload() / free_memory() on ComfyUI at
    session start or teardown (doing so would evict user models and
    manufacture an artificial cold classification).
  - Warm/cold is 'unknown' unless externally verifiable; measured evidence
    is recorded verbatim.

Ingests exact bytes from the capture side's RunArtifacts manifest
(pipeline/artifacts.py) into FrozenStore:
  bw_orig (input_page cross-checked against pages.json) +
  flux_raw + mcv2_raw + mcv2_prepared + final + optional palette_card
plus optional verbatim reference images (pages/<pid>/refs/*), actual
submitted/effective settings, model-supported bounds/capabilities, seed,
palette, refs_fingerprint, references_status, hints_fingerprint, and
workflow_sha256s (explicit null/unknown when absent).

Stage files are redirected under the bundle (DraftService runs_dir +
artifacts_runs_dir) so a capture session writes nothing into the repo's
runs/ directory.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import math
import time
from pathlib import Path
from typing import Any

from pipeline.artifacts import STAGE_FINAL, STAGE_FLUX_RAW
from sandbox.frozen_store import FrozenStore, FrozenStoreError, PageSpec
from sandbox.vram_sampler import GpuPeakSampler, poll_nvidia_smi
from sandbox.warm_state import WarmEvidence, collect_evidence, warm_label

CONTENTION_DISCLOSURE = (
    "Standalone capture cannot acquire the server's in-process "
    "EngineRegistry._exec_lock; HTTP queue/status checks (ComfyUI /queue, "
    "/system_stats; server /api/health incl. busy+queue_depth, /api/status) "
    "are non-atomic point-in-time probes and CANNOT detect in-flight Studio "
    "SSE batches (which bypass JobStore and do not set registry.busy) or jobs "
    "submitted concurrently after the check. Never guarantees GPU exclusivity."
)

_STR_CFG_FIELDS = frozenset({
    "engine", "encoder", "prompt", "draft_source", "draft_style", "pipeline",
})
_INT_CFG_FIELDS = frozenset({"steps"})
_FLOAT_CFG_FIELDS = frozenset({"megapixels", "cfg"})
_BOOL_CFG_FIELDS = frozenset({
    "panel_mode", "panel_upscale", "draft_refine", "kv_cache",
    "capture_raw", "chain_reset",
})


class CaptureRefused(RuntimeError):
    """Capture is doubly gated: CLI flag + contention/observability guard."""


def assert_capture_allowed(allow_gpu: bool) -> None:
    if not allow_gpu:
        raise CaptureRefused(
            "GPU capture refused: pass --allow-gpu-capture and run only in the "
            "supervised session while the studio is idle")


def _utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_http_get(url: str, timeout: float = 3.0):
    import requests
    return requests.get(url, timeout=timeout)


def _file_sha256(path: Path) -> str | None:
    try:
        p = Path(path)
        if p.is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        pass
    return None


def resolve_capture_addresses(
    comfy_address: str | None = None,
    server_address: str | None = None,
) -> tuple[str, str]:
    from config import COMFY_ADDRESS, SERVICE_PORT

    effective_comfy = comfy_address or COMFY_ADDRESS
    effective_server = (
        server_address if server_address is not None
        else f"127.0.0.1:{SERVICE_PORT}"
    )
    return effective_comfy, effective_server


def collect_model_capabilities() -> dict[str, Any]:
    """Read live model capabilities, bounds, defaults, and workflow provenance
    from the shipped modules — never hardcodes or invents unsupported options."""
    from config import (F2_ENCODERS, F2_ENGINES, PROMPT_DEFAULT,
                        REFINE_WORKFLOW_FILE, WORKFLOW_FILE)
    from engines.flux2_klein import (DRAFT_SOURCES, DRAFT_STYLES,
                                   Flux2KleinParams, MAX_REFS,
                                   REFINE_MAX_MEGAPIXELS,
                                   REFINE_SCHEDULE_STEPS, REFINE_STEPS)
    from engines.mcv2_enhanced import Mcv2EnhParams, QUALITIES, STYLES
    from engines.mcv2_official import Mcv2OfficialParams, SIZES
    from pipeline.artifacts import pipelines_catalog

    default_flux = Flux2KleinParams()
    default_official = Mcv2OfficialParams()
    default_enh = Mcv2EnhParams()
    return {
        "engines": dict(F2_ENGINES),
        "encoders": dict(F2_ENCODERS),
        "prompt_default": PROMPT_DEFAULT,
        "draft_sources": list(DRAFT_SOURCES),
        "draft_styles": list(DRAFT_STYLES),
        "max_refs": int(MAX_REFS),
        "bounds": {
            "steps": {
                "min": 1,
                "max": 4,
                "refine_effective_steps": int(REFINE_STEPS),
                "refine_schedule_steps": int(REFINE_SCHEDULE_STEPS),
            },
            "megapixels": {
                "min": 0.25,
                "max": 2.0,
                "refine_max_megapixels": float(REFINE_MAX_MEGAPIXELS),
            },
            "cfg": {"min": 0.0, "max": 2.0},
            "seed": {"min": 0, "max": 10 ** 14, "nullable_in_model": True},
        },
        "model_defaults": dict(vars(default_flux)),
        "capture_defaults": {
            "seed_when_omitted": 1,
            "draft_refine": True,
            "panel_mode": False,
            "capture_raw": True,
        },
        "capture_constraints": {
            "panel_mode": False,
            "capture_raw": True,
        },
        "draft_subpass_capabilities": {
            "mcv2enh": {
                "styles": list(STYLES),
                "qualities_supported_by_engine": list(QUALITIES),
                "fixed_in_flux_draft_service": {
                    "quality": "draft",
                    "hints_when_no_ref_hints": True,
                },
                "model_defaults": {
                    k: v for k, v in vars(default_enh).items()
                    if k != "ref_hints"
                },
                "accepts_palette": True,
                "supports_ref_hints": True,
            },
            "mcv2official": {
                "infer_sizes_supported_by_engine": list(SIZES),
                "fixed_in_flux_draft_service": dict(vars(default_official)),
                "accepts_palette": False,
                "supports_ref_hints": False,
            },
        },
        "pipelines": pipelines_catalog(),
        "workflows": {
            "img2img": {
                "path": str(WORKFLOW_FILE),
                "sha256": _file_sha256(WORKFLOW_FILE),
            },
            "refine": {
                "path": str(REFINE_WORKFLOW_FILE),
                "sha256": _file_sha256(REFINE_WORKFLOW_FILE),
            },
        },
    }


def check_contention(
    comfy_address: str,
    *,
    server_address: str | None = None,
    allow_no_server: bool = False,
    http_get=None,
    timeout: float = 3.0,
) -> dict:
    """Fail-closed point-in-time contention check against ComfyUI and server.

    Note: HTTP checks are non-atomic and cannot observe the server's
    in-process EngineRegistry._exec_lock or active Studio SSE sessions.
    """
    if not isinstance(comfy_address, str) or not comfy_address.strip():
        raise CaptureRefused("ComfyUI address is required for contention check")
    comfy_address = comfy_address.strip()

    srv_addr = server_address.strip() if isinstance(server_address, str) else ""
    if not srv_addr and not allow_no_server:
        raise CaptureRefused(
            "Server address is required for contention check unless "
            "--allow-no-server is passed; standalone ComfyUI mode cannot verify "
            "whether the unified server is active"
        )

    get = http_get or _default_http_get

    # 1. ComfyUI /queue (always required)
    q_url = f"http://{comfy_address}/queue"
    try:
        q_resp = get(q_url, timeout=timeout)
        if getattr(q_resp, "status_code", 200) != 200:
            raise CaptureRefused(
                f"ComfyUI queue check failed at {q_url} "
                f"(HTTP {getattr(q_resp, 'status_code', '?')})")
        q_data = q_resp.json()
    except CaptureRefused:
        raise
    except Exception as exc:
        raise CaptureRefused(
            f"ComfyUI queue unobservable at {q_url}: {type(exc).__name__}: {exc}") from exc

    if not isinstance(q_data, dict) or not isinstance(q_data.get("queue_running"), list) \
            or not isinstance(q_data.get("queue_pending"), list):
        raise CaptureRefused(
            f"ComfyUI queue response malformed at {q_url}: {q_data!r}")
    running = len(q_data["queue_running"])
    pending = len(q_data["queue_pending"])
    if running > 0 or pending > 0:
        raise CaptureRefused(
            f"ComfyUI busy at {comfy_address}: {running} running, {pending} pending")

    # 2. ComfyUI /system_stats (always required; provides device VRAM evidence)
    s_url = f"http://{comfy_address}/system_stats"
    try:
        s_resp = get(s_url, timeout=timeout)
        if getattr(s_resp, "status_code", 200) != 200:
            raise CaptureRefused(
                f"ComfyUI system_stats check failed at {s_url} "
                f"(HTTP {getattr(s_resp, 'status_code', '?')})")
        stats_data = s_resp.json()
        if not isinstance(stats_data, dict):
            raise ValueError("non-dict system_stats")
    except CaptureRefused:
        raise
    except Exception as exc:
        raise CaptureRefused(
            f"ComfyUI system_stats unobservable at {s_url}: {type(exc).__name__}: {exc}") from exc

    # 3. Unified server /api/health + /api/status (fail closed when busy or unobservable)
    srv_health_rec: dict[str, Any] | None = None
    srv_status_rec: dict[str, Any] | None = None
    health_data: dict[str, Any] | None = None
    if srv_addr:
        h_url = f"http://{srv_addr}/api/health"
        try:
            h_resp = get(h_url, timeout=timeout)
        except Exception as exc:
            if allow_no_server:
                srv_health_rec = {
                    "address": srv_addr,
                    "reachable": False,
                    "status": (
                        "unreachable (explicitly allowed via --allow-no-server: "
                        f"{type(exc).__name__})"
                    ),
                }
            else:
                raise CaptureRefused(
                    f"Server health unobservable at {h_url} ({type(exc).__name__}: {exc}); "
                    "verify service idle or pass --allow-no-server only if running standalone ComfyUI"
                ) from exc
        else:
            code = getattr(h_resp, "status_code", 200)
            if code != 200:
                raise CaptureRefused(
                    f"Server health check failed at {h_url} (HTTP {code})")
            try:
                health_data = h_resp.json()
            except Exception as exc:
                raise CaptureRefused(
                    f"Server health returned invalid JSON at {h_url}: {exc}") from exc
            if not isinstance(health_data, dict) or "queue_depth" not in health_data \
                    or isinstance(health_data["queue_depth"], bool) \
                    or not isinstance(health_data["queue_depth"], int):
                raise CaptureRefused(
                    f"Server health response malformed at {h_url}: {health_data!r}")
            busy = health_data.get("busy")
            if type(busy) is not bool:
                raise CaptureRefused(
                    f"Server health at {h_url} missing boolean 'busy' field "
                    f"(fail-closed against active worker / older server): {health_data!r}")
            if busy is not False:
                raise CaptureRefused(
                    f"Server at {srv_addr} reports busy=True (active job in progress)")
            qd = int(health_data["queue_depth"])
            if qd > 0:
                raise CaptureRefused(
                    f"Server JobStore busy at {srv_addr}: queue_depth={qd}")
            srv_health_rec = {
                "address": srv_addr,
                "reachable": True,
                "busy": busy,
                "queue_depth": qd,
                "engines": health_data.get("engines", {}),
            }

            st_url = f"http://{srv_addr}/api/status"
            try:
                st_resp = get(st_url, timeout=timeout)
                if getattr(st_resp, "status_code", 200) != 200:
                    raise CaptureRefused(
                        f"Server status check failed at {st_url} "
                        f"(HTTP {getattr(st_resp, 'status_code', '?')})")
                st_data = st_resp.json()
                if not isinstance(st_data, dict):
                    raise ValueError("non-dict /api/status")
            except CaptureRefused:
                raise
            except Exception as exc:
                raise CaptureRefused(
                    f"Server status unobservable at {st_url}: {type(exc).__name__}: {exc}") from exc
            comfy_conn = st_data.get("comfy_connected")
            if type(comfy_conn) is not bool or comfy_conn is not True:
                raise CaptureRefused(
                    f"Server at {srv_addr} reports comfy_connected={comfy_conn!r} "
                    "(expected boolean True)")
            srv_status_rec = dict(st_data)
    else:
        srv_health_rec = {
            "address": None,
            "reachable": False,
            "status": "skipped (empty server_address explicitly allowed via --allow-no-server)",
        }

    return {
        "checked_utc": _utcnow(),
        "atomic": False,
        "safe_claim": "non_atomic_point_in_time_only",
        "disclosure": CONTENTION_DISCLOSURE,
        "comfy_queue": {"address": comfy_address, "running": running, "pending": pending},
        "comfy_system_stats": stats_data,
        "server_health": srv_health_rec,
        "server_status": srv_status_rec,
        "_raw_health": health_data,
    }


def _build_engine(stages_dir: Path, comfy_address: str | None = None):
    """The run.py engine wiring, minus panel services, with all artifact
    writes redirected under the bundle."""
    from comfy.client import ComfyUIClient
    from engines.draft_service import DraftService
    from engines.flux2_klein import Flux2KleinEngine
    from engines.mcv2_enhanced import Mcv2EnhService
    from engines.mcv2_official import Mcv2OfficialService

    client = ComfyUIClient(server_address=comfy_address) if comfy_address else ComfyUIClient()
    mcv2_official = Mcv2OfficialService()
    mcv2_enh = Mcv2EnhService()
    draft = DraftService(mcv2_official, mcv2_enh, runs_dir=stages_dir)
    engine = Flux2KleinEngine(client,
                              draft_providers=draft.providers,
                              artifacts_runs_dir=stages_dir)
    draft.make_room = engine.make_room
    return engine, mcv2_official, mcv2_enh


def _compact_draft_meta(draft_meta: Any) -> dict | None:
    if not isinstance(draft_meta, dict):
        return None
    skip = {"stages"}
    return {k: v for k, v in draft_meta.items() if k not in skip}


def _has_usable_palette(palette: dict | None) -> bool:
    if not isinstance(palette, dict) or not palette:
        return False
    pal_entries = palette.get("palette")
    swatch_entries = palette.get("swatches")
    if isinstance(pal_entries, dict) and any(bool(v) for v in pal_entries.values()):
        return True
    if isinstance(swatch_entries, dict) and any(bool(v) for v in swatch_entries.values()):
        return True
    return False


def _count_decodable_refs(
    references: list[tuple[str, bytes, str | None]] | None,
) -> int:
    if not references:
        return 0
    from engines.image_codec import decode_bgr

    decoded = 0
    for _, rdata, _ in references:
        try:
            decode_bgr(rdata)
        except Exception:
            continue
        decoded += 1
    return decoded


def _evaluate_references_status(
    *,
    requested_count: int,
    palette_refs_count: int | None,
    decoded_refs_count: int | None = None,
    refs_fp: str | None,
    palette: dict | None,
    hints_fp: str | None,
    effective: dict | None,
    submitted_params: dict | None,
    draft_meta: Any,
) -> dict[str, Any]:
    """Classify whether requested references were actually applied, partially
    applied (e.g. only a subset decoded/consumed, prompt palette extracted but
    draft subpass ignored/skipped hints), not consumed (e.g. undecodable/empty
    palette or engine reported 0), or unverified/unknown — never silently assert
    applied."""
    if requested_count == 0:
        return {
            "state": "none_requested",
            "requested_count": 0,
            "decoded_count": 0,
            "consumed_count": 0,
            "palette_applied": False,
            "draft_hints_applied": False,
            "reasons": [],
        }

    reasons: list[str] = []
    draft_refine_val: bool | None = None
    if isinstance(effective, dict) and isinstance(effective.get("draft_refine"), bool):
        draft_refine_val = effective["draft_refine"]
    elif isinstance(submitted_params, dict) and isinstance(submitted_params.get("draft_refine"), bool):
        draft_refine_val = submitted_params["draft_refine"]
    elif isinstance(draft_meta, dict) and draft_meta:
        draft_refine_val = True

    draft_ignored_reason = (
        draft_meta.get("palette")
        if isinstance(draft_meta, dict)
        and isinstance(draft_meta.get("palette"), str)
        and draft_meta["palette"].startswith("ignored")
        else None
    )
    palette_applied = _has_usable_palette(palette)
    if draft_refine_val is False:
        draft_hints_applied: bool | None = False
    elif draft_refine_val is True:
        draft_hints_applied = hints_fp is not None
    else:
        draft_hints_applied = True if hints_fp is not None else None

    if palette_refs_count is not None and decoded_refs_count is not None:
        consumed_count: int | None = min(palette_refs_count, decoded_refs_count)
    elif palette_refs_count == 0 or decoded_refs_count == 0:
        consumed_count = 0
    else:
        consumed_count = None

    if palette_refs_count == 0:
        state = "not_consumed"
        reasons.append(
            f"engine reported palette_refs=0 despite {requested_count} requested reference(s)"
        )
    elif decoded_refs_count == 0:
        state = "not_consumed"
        reasons.append(
            f"0/{requested_count} requested reference(s) decoded as valid images"
        )
    elif palette_refs_count is None or refs_fp is None:
        state = "unknown"
        reasons.append(
            "engine metadata omitted palette_refs/refs_fingerprint; reference consumption unverified"
        )
    elif decoded_refs_count is None:
        state = "unknown"
        reasons.append(
            "reference image decoding not verified; cannot confirm all input refs were consumed"
        )
    elif not palette_applied:
        state = "not_consumed"
        reasons.append(
            "references were read/hashed but yielded no usable colour palette swatches"
        )
    elif decoded_refs_count < requested_count:
        state = "partial"
        reasons.append(
            f"only {decoded_refs_count}/{requested_count} requested reference(s) decoded as valid images"
        )
    elif palette_refs_count < requested_count:
        state = "partial"
        reasons.append(
            f"engine consumed {palette_refs_count}/{requested_count} requested reference(s)"
        )
    elif draft_refine_val is None or draft_hints_applied is None:
        state = "unknown"
        reasons.append(
            "draft_refine / draft hints status unknown (missing effective and draft metadata)"
        )
    elif draft_refine_val is True and not draft_hints_applied:
        state = "partial"
        reasons.append(
            draft_ignored_reason
            or "draft subpass produced no hints_fingerprint (CLIP unavailable or no matched regions)"
        )
    else:
        state = "applied"

    return {
        "state": state,
        "requested_count": requested_count,
        "decoded_count": decoded_refs_count,
        "consumed_count": consumed_count,
        "palette_applied": palette_applied,
        "draft_hints_applied": draft_hints_applied,
        "reasons": reasons,
    }


def ingest_artifacts(
    store: FrozenStore,
    page_id: str,
    *,
    scan_bytes: bytes,
    returned_bytes: bytes,
    manifest: dict,
    meta: dict | None = None,
    submitted_params: dict | None = None,
    seed_source: str | None = None,
    references: list[tuple[str, bytes, str | None]] | None = None,
) -> dict[str, Any]:
    """Freeze one run's artifacts manifest into the bundle.

    manifest is a pipeline.artifacts RunArtifacts.manifest() dict:
    {pipeline, run_id, page_mode, seed|panel_seeds, captured:[{stage, url,
    path, bytes, label?}|{stage, capture_error}], unavailable, wall_secs}.
    Panel-mode manifests are refused (no full-page raw exists; the sandbox
    never fabricates one). The engine-returned bytes are recorded as the
    STAGE_FINAL entry (offline capture; JobStore registers the same stage
    id for bench jobs).

    Optional ``meta``, ``submitted_params``, and ``references`` preserve the
    exact configuration, reference bytes/hashes, palette summary, hints
    fingerprint, references_status, and workflow hashes when genuinely
    available (null/empty explicit otherwise).
    """
    if manifest.get("page_mode") != "full":
        raise FrozenStoreError(
            f"page {page_id}: capture manifest page_mode is "
            f"{manifest.get('page_mode')!r} — benchmark capture requires a "
            "full-page pass (panel_mode off)")
    files: dict[str, bytes] = {"scan": scan_bytes}
    file_prov: dict[str, dict] = {}
    for entry in manifest.get("captured", []):
        stage = entry.get("stage", "")
        if stage.startswith(f"{STAGE_FLUX_RAW}_panel_"):
            raise FrozenStoreError(
                f"page {page_id}: panel raw {stage!r} in a capture manifest")
        key = {
            "input_page": "scan",
            "flux_raw": "raw_flux",
            "mcv2_raw": "draft",
            "mcv2_prepared": "refine_input",
            "final": "shipped",
            "palette": "palette_card",
        }.get(stage)
        if key is None:
            continue
        path = entry.get("path")
        if entry.get("capture_error") or not path or not Path(path).is_file():
            continue  # honest gap: stage missing, recorded in unavailable/errors
        data = Path(path).read_bytes()
        if "bytes" in entry and len(data) != int(entry["bytes"]):
            raise FrozenStoreError(
                f"page {page_id}: stage {stage} byte count mismatch "
                f"(manifest {entry['bytes']}, disk {len(data)})")
        if key in files:
            # duplicate or pre-seeded (scan): the bytes must agree — this is
            # the bw_orig cross-check between pages.json and the engine's
            # own input_page capture
            if files[key] != data:
                raise FrozenStoreError(
                    f"page {page_id}: stage {stage} bytes differ from the "
                    "pages.json scan — the engine did not receive the "
                    "vetted bytes verbatim")
            continue
        files[key] = data
        file_prov[key] = {"stage_id": stage,
                          "source_run_id": manifest.get("run_id")}
    # The engine returns the delivered PNG directly; record it as final.
    files.setdefault("shipped", returned_bytes)
    file_prov.setdefault("shipped", {"stage_id": STAGE_FINAL,
                                     "source_run_id": manifest.get("run_id")})

    effective = (dict(meta["effective"])
                 if isinstance(meta, dict) and isinstance(meta.get("effective"), dict)
                 else None)
    palette = (dict(meta["palette"])
               if isinstance(meta, dict) and isinstance(meta.get("palette"), dict)
               else None)
    refs_fp = (meta.get("refs_fingerprint")
               if isinstance(meta, dict) and meta.get("refs_fingerprint")
               else None)
    palette_refs_count = (int(meta["palette_refs"])
                          if isinstance(meta, dict) and meta.get("palette_refs") is not None
                          else None)
    if isinstance(meta, dict):
        if meta.get("chained"):
            raise FrozenStoreError(
                f"page {page_id}: capture forbids chapter ref chaining "
                "(use explicit ref_path/ref_paths so consumed reference bytes are captured)")
        if not references and (
            (palette_refs_count is not None and palette_refs_count > 0)
            or refs_fp is not None
        ):
            raise FrozenStoreError(
                f"page {page_id}: engine consumed references "
                f"(palette_refs={palette_refs_count}, refs_fingerprint={refs_fp!r}) "
                "without captured reference bytes — refusing to misreport no-ref")

    decoded_refs_count: int | None = None
    if references:
        decoded_refs_count = _count_decodable_refs(references)
        if isinstance(meta, dict) and meta.get("palette_decoded_refs") is not None:
            decoded_refs_count = min(
                decoded_refs_count, int(meta["palette_decoded_refs"]))

    draft_meta = meta.get("draft") if isinstance(meta, dict) else None
    hints_fp = (draft_meta.get("hints_fingerprint")
                if isinstance(draft_meta, dict) and draft_meta.get("hints_fingerprint")
                else None)
    wf_hashes = (list(meta["workflow_sha256s"])
                 if isinstance(meta, dict) and meta.get("workflow_sha256s")
                 else None)
    seed = (meta.get("seed") if isinstance(meta, dict) and meta.get("seed") is not None
            else manifest.get("seed"))

    references_status = _evaluate_references_status(
        requested_count=len(references) if references else 0,
        palette_refs_count=palette_refs_count,
        decoded_refs_count=decoded_refs_count,
        refs_fp=refs_fp,
        palette=palette,
        hints_fp=hints_fp,
        effective=effective,
        submitted_params=submitted_params,
        draft_meta=draft_meta,
    )

    params_prov: dict[str, Any] = {
        "pipeline": manifest.get("pipeline"),
        "page_mode": manifest.get("page_mode"),
        "submitted": dict(submitted_params) if submitted_params is not None else None,
        "effective": effective,
    }
    if seed_source is not None:
        params_prov["seed_source"] = seed_source
    compact_draft = _compact_draft_meta(draft_meta)
    if compact_draft is not None:
        params_prov["draft_meta"] = compact_draft

    store.capture_page(
        page_id,
        files,
        provenance={
            "source_run_id": manifest.get("run_id"),
            "seed": seed,
            "params": params_prov,
            "references_status": references_status,
            "refs_fingerprint": refs_fp,
            "palette": palette,
            "palette_refs_count": palette_refs_count,
            "hints_fingerprint": hints_fp,
            "workflow_sha256s": wf_hashes,
            "artifacts_unavailable": manifest.get("unavailable", {}),
            "artifacts_wall_secs": manifest.get("wall_secs", {}),
            "files": file_prov,
        },
        references=references,
    )
    return references_status


def _validate_config_entries(
    cfg_dict: dict[str, Any],
    *,
    page_id: str,
    src_label: str,
    allowed_fields: set[str],
) -> None:
    if "seed" in cfg_dict:
        raise FrozenStoreError(
            f"page {page_id}: specify seed via seed/--seed/PageSpec.seed, "
            f"not inside {src_label} config")
    unknown = set(cfg_dict) - allowed_fields
    if unknown:
        raise FrozenStoreError(
            f"page {page_id}: unknown {src_label} config keys: {sorted(unknown)}")
    for k, v in cfg_dict.items():
        if v is None:
            raise FrozenStoreError(
                f"page {page_id}: {src_label} config key {k!r} cannot be null")
        if k == "chapter_id":
            if not isinstance(v, str):
                raise FrozenStoreError(
                    f"page {page_id}: {src_label} config 'chapter_id' must be a string")
            if v:
                raise FrozenStoreError(
                    f"page {page_id}: Phase 1 capture refuses {src_label} chapter_id "
                    "ref chaining (use explicit ref_path/ref_paths)")
        elif k in _STR_CFG_FIELDS:
            if not isinstance(v, str) or not v.strip():
                raise FrozenStoreError(
                    f"page {page_id}: {src_label} config {k!r} must be a non-empty string")
        elif k in _INT_CFG_FIELDS:
            if isinstance(v, bool) or not isinstance(v, int):
                raise FrozenStoreError(
                    f"page {page_id}: {src_label} config {k!r} must be an integer (got {v!r})")
        elif k in _FLOAT_CFG_FIELDS:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise FrozenStoreError(
                    f"page {page_id}: {src_label} config {k!r} must be a finite number (got {v!r})")
        elif k in _BOOL_CFG_FIELDS:
            if not isinstance(v, bool):
                raise FrozenStoreError(
                    f"page {page_id}: {src_label} config {k!r} must be a boolean (got {v!r})")
    if cfg_dict.get("chain_reset"):
        raise FrozenStoreError(
            f"page {page_id}: Phase 1 capture refuses {src_label} chain_reset "
            "(chapter ref chaining disabled)")


def _resolve_page_params(
    spec: PageSpec,
    index: int,
    *,
    seed: int | None,
    seed_base: int | None,
    capture_config: dict[str, Any] | None,
    params_cls,
    max_refs: int,
) -> tuple[Any, str]:
    """Resolve one page's capture parameters and seed.

    Seed precedence & conflict rules:
      - ``--seed`` and ``--seed-base`` are mutually exclusive.
      - If both ``PageSpec.seed`` (from pages.json, top-level or per-page)
        AND CLI ``--seed`` / ``--seed-base`` are specified, they MUST agree
        (``PageSpec.seed == seed`` or ``PageSpec.seed == seed_base + index``);
        any mismatch raises ``FrozenStoreError`` rather than silently overriding.
      - Otherwise the specified source applies (``pages.json``, ``cli --seed``,
        or ``cli --seed-base (B + i)``), falling back to ``capture_default (1)``
        when neither is provided.
    """
    if len(spec.ref_paths) > max_refs:
        raise FrozenStoreError(
            f"page {spec.page_id}: at most {max_refs} references supported by engine "
            f"(got {len(spec.ref_paths)})")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise FrozenStoreError(
            f"page {spec.page_id}: --seed must be a non-negative integer (got {seed!r})")
    if seed_base is not None and (isinstance(seed_base, bool) or not isinstance(seed_base, int) or seed_base < 0):
        raise FrozenStoreError(
            f"page {spec.page_id}: --seed-base must be a non-negative integer (got {seed_base!r})")
    if spec.seed is not None and (isinstance(spec.seed, bool) or not isinstance(spec.seed, int) or spec.seed < 0):
        raise FrozenStoreError(
            f"page {spec.page_id}: PageSpec.seed must be a non-negative integer or null (got {spec.seed!r})")
    if seed is not None and seed_base is not None:
        raise FrozenStoreError(
            f"page {spec.page_id}: specify either --seed or --seed-base, not both")
    if seed is not None and spec.seed is not None and spec.seed != seed:
        raise FrozenStoreError(
            f"page {spec.page_id}: conflicting seed (CLI {seed} vs PageSpec {spec.seed})")
    if seed_base is not None and spec.seed is not None and spec.seed != (seed_base + index):
        raise FrozenStoreError(
            f"page {spec.page_id}: conflicting seed (CLI --seed-base {seed_base} + {index} = "
            f"{seed_base + index} vs PageSpec {spec.seed})")

    if capture_config is not None and not isinstance(capture_config, dict):
        raise FrozenStoreError(
            f"page {spec.page_id}: CLI capture_config must be a mapping or None "
            f"(got {type(capture_config).__name__})")
    if not isinstance(spec.config, dict):
        raise FrozenStoreError(
            f"page {spec.page_id}: PageSpec config must be a dict "
            f"(got {type(spec.config).__name__})")

    raw_cli = dict(capture_config) if capture_config is not None else {}
    raw_spec = dict(spec.config)

    allowed_fields = {f.name for f in dataclasses.fields(params_cls)}
    _validate_config_entries(
        raw_cli, page_id=spec.page_id, src_label="CLI", allowed_fields=allowed_fields)
    _validate_config_entries(
        raw_spec, page_id=spec.page_id, src_label="PageSpec", allowed_fields=allowed_fields)

    if spec.seed is not None and seed is not None:
        page_seed = spec.seed
        seed_source = "pages.json (matches cli --seed)"
    elif spec.seed is not None and seed_base is not None:
        page_seed = spec.seed
        seed_source = f"pages.json (matches cli --seed-base {seed_base} + {index})"
    elif spec.seed is not None:
        page_seed = spec.seed
        seed_source = "pages.json"
    elif seed is not None:
        page_seed = seed
        seed_source = "cli --seed"
    elif seed_base is not None:
        page_seed = seed_base + index
        seed_source = f"cli --seed-base ({seed_base} + {index})"
    else:
        page_seed = 1
        seed_source = "capture_default (1)"

    for k, v in raw_spec.items():
        if k in raw_cli and raw_cli[k] != v:
            raise FrozenStoreError(
                f"page {spec.page_id}: conflicting config {k!r} "
                f"(CLI {raw_cli[k]!r} vs PageSpec {v!r})")

    merged = {
        "draft_refine": True,
        "panel_mode": False,
        "capture_raw": True,
        **raw_cli,
        **raw_spec,
        "seed": page_seed,
    }
    if merged.get("panel_mode"):
        raise FrozenStoreError(
            f"page {spec.page_id}: Phase 1 capture requires panel_mode=False")
    if not merged.get("capture_raw", True):
        raise FrozenStoreError(
            f"page {spec.page_id}: Phase 1 capture requires capture_raw=True")
    try:
        params = params_cls(**merged)
    except TypeError as exc:
        raise FrozenStoreError(
            f"page {spec.page_id}: invalid capture config: {exc}") from exc
    errs = params.errors()
    if errs:
        raise FrozenStoreError(
            f"page {spec.page_id}: {'; '.join(errs)}")
    return params, seed_source


def validate_capture_request(
    pages: list[PageSpec],
    *,
    seed: int | None = None,
    seed_base: int | None = None,
    capture_config: dict[str, Any] | None = None,
    existing_pages: dict[str, Any] | set[str] | None = None,
) -> list[tuple[Any, str]]:
    """Validate duplicate/already-captured page IDs, seed precedence, live
    model parameter bounds, and scan/reference image decodability for the
    entire requested page set before bundle creation, HTTP contention checks,
    or engine/GPU initialization."""
    from engines.flux2_klein import Flux2KleinParams, MAX_REFS
    from engines.image_codec import decode_bgr

    if not pages:
        raise FrozenStoreError("capture requires at least one page")

    seen: set[str] = set()
    duplicates: list[str] = []
    already_captured: list[str] = []
    existing = set(existing_pages or ())
    for spec in pages:
        pid = spec.page_id
        if pid in seen:
            duplicates.append(pid)
        seen.add(pid)
        if pid in existing:
            already_captured.append(pid)
    if duplicates:
        raise FrozenStoreError(
            f"duplicate page_id(s) in capture request: {sorted(set(duplicates))}")
    if already_captured:
        raise FrozenStoreError(
            f"page(s) already captured in bundle (write-once): {sorted(already_captured)}")

    resolved = [
        _resolve_page_params(
            spec, i, seed=seed, seed_base=seed_base,
            capture_config=capture_config, params_cls=Flux2KleinParams,
            max_refs=MAX_REFS)
        for i, spec in enumerate(pages)
    ]

    for spec in pages:
        try:
            decode_bgr(Path(spec.scan_path).read_bytes())
        except Exception as exc:
            raise FrozenStoreError(
                f"page {spec.page_id}: scan image {spec.scan_path} cannot be decoded: {exc}"
            ) from exc
        for idx, rp in enumerate(spec.ref_paths):
            try:
                decode_bgr(Path(rp).read_bytes())
            except Exception as exc:
                raise FrozenStoreError(
                    f"page {spec.page_id}: reference {idx} ({rp}) cannot be decoded: {exc}"
                ) from exc

    return resolved


def run_capture(
    store: FrozenStore,
    pages: list[PageSpec],
    *,
    seed: int | None = None,
    seed_base: int | None = None,
    capture_config: dict[str, Any] | None = None,
    allow_gpu: bool = False,
    comfy_address: str | None = None,
    server_address: str | None = None,
    allow_no_server: bool = False,
    gpu_index: int | None = None,
    http_get=None,
    gpu_poll_fn=None,
) -> dict:
    assert_capture_allowed(allow_gpu)

    # Validate duplicates, write-once collisions, seed rules, live model
    # bounds, and image decodability up front before any HTTP/FS/GPU work.
    resolved = validate_capture_request(
        pages,
        seed=seed,
        seed_base=seed_base,
        capture_config=capture_config,
        existing_pages=store.manifest.get("pages", {}),
    )

    effective_comfy, effective_server = resolve_capture_addresses(
        comfy_address=comfy_address,
        server_address=server_address,
    )

    # Pre-session contention probe BEFORE creating capture_stages/ or
    # constructing _build_engine (non-atomic; fail closed if busy/unobservable).
    # Do NOT call engine.unload() / free_memory() here — shared ComfyUI must
    # never have user models evicted or cold state manufactured.
    pre_probe = check_contention(
        effective_comfy,
        server_address=effective_server,
        allow_no_server=allow_no_server,
        http_get=http_get,
    )

    stages_dir = store.root / "capture_stages"
    engine = mcv2_official = mcv2_enh = sampler = None
    session: dict[str, Any] = {
        "pages": {},
        "gpu": None,
        "contention_check": {k: v for k, v in pre_probe.items() if k != "_raw_health"},
        "model_capabilities": None,
    }
    generations = 0
    try:
        stages_dir.mkdir(parents=True, exist_ok=True)
        engine, mcv2_official, mcv2_enh = _build_engine(stages_dir, comfy_address=comfy_address)
        if comfy_address:
            engine._comfy.server_address = comfy_address
            if hasattr(engine._comfy, "base_url"):
                engine._comfy.base_url = f"http://{comfy_address}"

        effective_comfy = getattr(engine._comfy, "server_address", effective_comfy)
        session["model_capabilities"] = collect_model_capabilities()

        sampler = GpuPeakSampler(
            poll_fn=gpu_poll_fn or poll_nvidia_smi,
            gpu_id=gpu_index,
        )
        sampler.start()

        for spec, (params, seed_source) in zip(pages, resolved):
            probe = check_contention(
                effective_comfy,
                server_address=effective_server,
                allow_no_server=allow_no_server,
                http_get=http_get,
            )
            ev: WarmEvidence = collect_evidence(
                engine,
                mcv2enh=mcv2_enh,
                mcv2official=mcv2_official,
                generations_this_session=generations,
                comfy_system_stats=probe.get("comfy_system_stats"),
                server_health=probe.get("_raw_health"),
                external_cold_verified=False,
            )
            scan_bytes = spec.scan_path.read_bytes()
            ref_items: list[tuple[str, bytes, str | None]] = []
            for idx, rp in enumerate(spec.ref_paths):
                suffix = rp.suffix.lower() or ".png"
                ref_items.append((f"ref_{idx}{suffix}", rp.read_bytes(), str(rp)))
            refs_arg = [data for _, data, _ in ref_items] if ref_items else None

            t0 = time.monotonic()
            meta, shipped = engine.run(
                scan_bytes, params, lambda *a, **k: None, refs=refs_arg)
            t1 = time.monotonic()
            wall = round(t1 - t0, 3)
            manifest = meta.get("artifacts")
            if not isinstance(manifest, dict):
                raise FrozenStoreError(
                    f"page {spec.page_id}: engine ran without an artifacts "
                    "manifest — capture requires capture_raw")
            references_status = ingest_artifacts(
                store,
                spec.page_id,
                scan_bytes=scan_bytes,
                returned_bytes=shipped,
                manifest=manifest,
                meta=meta,
                submitted_params=vars(params),
                seed_source=seed_source,
                references=ref_items,
            )
            store.manifest["pages"][spec.page_id]["timings"] = {
                "wall_secs": wall,
                "stage_secs": meta.get("stage_secs", {}),
                "artifacts_wall_secs": manifest.get("wall_secs", {}),
            }
            store.manifest["pages"][spec.page_id]["warm_evidence"] = ev.to_dict()
            store.manifest["pages"][spec.page_id]["warm_label"] = warm_label(ev)
            store.manifest["pages"][spec.page_id]["vram"] = {
                "window_peak_used_mb": sampler.window_peak_mb(t0, t1, gpu_index=gpu_index),
                "comfy_vram_free_mb": ev.comfy_vram_free_mb,
                "comfy_vram_total_mb": ev.comfy_vram_total_mb,
                "gpu_index": gpu_index if gpu_index is not None else "unselected",
                "method": "separate-process nvidia-smi poll (per listed GPU, "
                          "device-wide) + ComfyUI /system_stats",
            }
            store.sync()
            session["pages"][spec.page_id] = {
                "warm_label": store.manifest["pages"][spec.page_id]["warm_label"],
                "wall_secs": wall,
                "seed": store.manifest["pages"][spec.page_id].get("seed"),
                "refs_count": len(ref_items),
                "references_status": references_status,
            }
            generations += 1
    finally:
        # Stop sampler cleanly and park local in-process models back to CPU on
        # normal exit or error; NEVER call engine.unload() / free_memory() on
        # the shared ComfyUI.
        if sampler is not None:
            try:
                sampler.stop()
            except Exception:
                pass
        for local_svc in (mcv2_enh, mcv2_official):
            if local_svc is not None and hasattr(local_svc, "park"):
                try:
                    local_svc.park("cpu")
                except Exception:
                    pass
        try:
            from engines import clip_device
            clip_device.park("cpu")
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if sampler is not None:
            try:
                session["gpu"] = sampler.report()
            except Exception:
                pass
    return session
