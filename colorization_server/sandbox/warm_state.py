"""Evidence-based warm/cold labeling for capture sessions.

Cold is NEVER inferred from page order or from a fresh standalone
Flux2KleinEngine instance whose in-process ``_last_generation_ts`` starts as
None while ComfyUI runs in an external shared process. Capture must NOT call
``engine.unload()`` / ``free_memory()`` to manufacture a cold start.

Therefore, warm/cold is ``'unknown'`` unless externally verifiable; measured
evidence (process-local hints, ComfyUI ``/system_stats`` VRAM, server
``/api/health`` hints, local MCV2 residency, and session generation count) is
always recorded verbatim.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True)
class WarmEvidence:
    flux_warm: bool | None           # True only when session-observed warm; False only when externally verified cold; else None
    flux_warm_age_secs: float | None
    mcv2enh_resident: bool
    mcv2official_resident: bool
    generations_this_session: int
    local_flux_warm_hint: bool | None = None
    external_cold_verified: bool = False
    comfy_vram_free_mb: int | None = None
    comfy_vram_total_mb: int | None = None
    server_flux_warm_hint: bool | None = None
    observability_note: str = (
        "ComfyUI runs in a separate shared process; model cache residency "
        "and eviction are not externally verifiable over HTTP"
    )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def warm_label(ev: WarmEvidence) -> str:
    """'cold' only when external ComfyUI coldness is explicitly verified AND
    every local engine is cold AND this session has run nothing; 'warm' when
    flux_warm is verified True; otherwise 'unknown' — never manufacture 'cold'
    from an unverified standalone engine instance."""
    if (ev.external_cold_verified is True
            and ev.flux_warm is False
            and not ev.mcv2enh_resident
            and not ev.mcv2official_resident
            and ev.generations_this_session == 0):
        return "cold"
    if ev.flux_warm is True:
        return "warm"
    return "unknown"


def _extract_comfy_vram_mb(stats: dict | None) -> tuple[int | None, int | None]:
    if not isinstance(stats, dict):
        return None, None
    devices = stats.get("devices")
    if not isinstance(devices, list) or not devices:
        return None, None
    dev = next((d for d in devices if isinstance(d, dict) and d.get("type") == "cuda"), devices[0])
    if not isinstance(dev, dict):
        return None, None
    try:
        free_b = dev.get("vram_free")
        total_b = dev.get("vram_total")
        free_mb = int(free_b) // (1024 * 1024) if free_b is not None else None
        total_mb = int(total_b) // (1024 * 1024) if total_b is not None else None
        return free_mb, total_mb
    except (TypeError, ValueError):
        return None, None


def collect_evidence(
    flux_engine,
    mcv2enh=None,
    mcv2official=None,
    generations_this_session: int = 0,
    *,
    comfy_system_stats: dict | None = None,
    server_health: dict | None = None,
    external_cold_verified: bool = False,
) -> WarmEvidence:
    """Measured pre-run state. Safe against engines that omit the methods.

    A fresh local ``Flux2KleinEngine`` returns ``warm() == False`` solely
    because *this* process has not generated yet; without external ComfyUI
    verification, ``flux_warm`` remains ``None`` (``'unknown'``) so we never
    fabricate ``'cold'``.
    """
    def call(obj, meth):
        try:
            return bool(getattr(obj, meth)()) if obj is not None and hasattr(obj, meth) else False
        except Exception:
            return False

    local_hint: bool | None = None
    warm_age: float | None = None
    if flux_engine is not None and hasattr(flux_engine, "warm"):
        try:
            local_hint = bool(flux_engine.warm())
            age = flux_engine.warm_age_secs() if hasattr(flux_engine, "warm_age_secs") else None
            warm_age = float(age) if age is not None else None
        except Exception:
            local_hint = None

    gens = int(generations_this_session)
    if gens > 0 and local_hint is True:
        flux_warm: bool | None = True
    elif external_cold_verified is True and local_hint is False:
        flux_warm = False
    else:
        flux_warm = None

    comfy_free_mb, comfy_total_mb = _extract_comfy_vram_mb(comfy_system_stats)
    server_warm_hint: bool | None = None
    if isinstance(server_health, dict):
        f2 = (server_health.get("engines") or {}).get("flux2klein")
        if isinstance(f2, dict) and "warm" in f2 and f2["warm"] is not None:
            server_warm_hint = bool(f2["warm"])

    return WarmEvidence(
        flux_warm=flux_warm,
        flux_warm_age_secs=warm_age,
        mcv2enh_resident=call(mcv2enh, "resident"),
        mcv2official_resident=call(mcv2official, "resident"),
        generations_this_session=gens,
        local_flux_warm_hint=local_hint,
        external_cold_verified=bool(external_cold_verified),
        comfy_vram_free_mb=comfy_free_mb,
        comfy_vram_total_mb=comfy_total_mb,
        server_flux_warm_hint=server_warm_hint,
    )
