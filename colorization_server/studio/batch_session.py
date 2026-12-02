"""Studio batch sessions: the MCT2 web UI's generation loop, driving the one
Flux2KleinEngine instead of its own ComfyUI driver.

Ported from the retired manga_coloring_tool_2/generator.py: session folders,
settings.txt, per-image save/watermark, auto-ref chaining (last saved output
becomes the next page's reference), library history. Cancellation is the
studio-wide event shared with /api/cancel.
"""
import hashlib
import math
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from config import F2_ENCODERS, F2_ENGINES, OUTPUT_BASE_DIR, TEMP_INPUTS_DIR
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams
from engines.flux3_pdd import (
    MEGAPIXELS_DEFAULT as F3_MEGAPIXELS_DEFAULT,
    PROMPT_NO_REFERENCE as F3_PROMPT_NO_REFERENCE,
    PROMPT_WITH_REFERENCE as F3_PROMPT_WITH_REFERENCE,
    Flux3PddParams,
)
from comfy.client import ComfyCancelled
from pipeline.artifacts import PIPELINE_LEGACY_V0
from pipeline.dispatch import PipelineUnavailable
from pipeline.run_snapshot import finalize_snapshot, make_snapshot
from studio import image_utils, library_manager, steganography
from studio.cast_guidance import CastPageGuidance


class StudioRunGuard:
    """Single-flight admission for studio batches: one active run, its own
    cancel event, and a busy fact that survives client disconnects."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: threading.Event | None = None

    def admit(self) -> threading.Event | None:
        """The new run's cancel event, or None while another run is active."""
        with self._lock:
            if self._active is not None:
                return None
            self._active = threading.Event()
            return self._active

    def release(self, event: threading.Event) -> None:
        with self._lock:
            if self._active is event:
                self._active = None

    def cancel_active(self) -> bool:
        with self._lock:
            if self._active is None:
                return False
            self._active.set()
            return True

    def busy(self) -> bool:
        with self._lock:
            return self._active is not None


_RUNS = StudioRunGuard()


def admit_studio_run() -> threading.Event | None:
    """Admit one studio batch (the /api/generate 409 gate); None = busy."""
    return _RUNS.admit()


def release_studio_run(event: threading.Event) -> None:
    _RUNS.release(event)


def studio_busy() -> bool:
    """Server-side idle truth for queue resume: set at admission, cleared when
    the run's generator finishes or its client disconnects."""
    return _RUNS.busy()


def request_cancel() -> str:
    """Cancels the ACTIVE studio run only; honest no-op when none is running."""
    if not _RUNS.cancel_active():
        return "No hay generación activa que cancelar."
    return "🛑 Cancelando… la imagen actual puede terminar de procesarse antes de detenerse."


def _engine_key(filename: str, table: dict[str, str], kind: str) -> str:
    """Map a checkpoint filename (studio UI) back to its engine/encoder key."""
    if filename in table:
        return filename
    for key, fname in table.items():
        if fname == filename:
            return key
    raise ValueError(f"unknown {kind} checkpoint: '{filename}'")


def _seed_or_none(raw: str | None) -> tuple[int | None, str]:
    """(seed, error) — empty means random, exactly the shipped default."""
    raw = (raw or "").strip()
    if raw == "":
        return None, ""
    try:
        return int(raw), ""
    except ValueError:
        return None, f"seed must be an integer (got '{raw}')"


def _num_or_none(raw: str | None, cast, label: str) -> tuple[Any, str]:
    """(value, error) — empty means unset, exactly the v2 no-defaults
    contract; a malformed value is REJECTED, never silently dropped."""
    raw = (raw or "").strip()
    if raw == "":
        return None, ""
    try:
        return cast(raw), ""
    except ValueError:
        return None, f"{label} must be a number (got '{raw}')"


def _f3_megapixels_or_default(raw: str | float | int | None) -> tuple[float, str]:
    """(megapixels, error) — None/empty preserves the FLUX.3 default (0.7 MP);
    malformed or non-finite values are rejected cleanly in preflight."""
    if raw is None:
        return F3_MEGAPIXELS_DEFAULT, ""
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped == "":
            return F3_MEGAPIXELS_DEFAULT, ""
        try:
            val = float(stripped)
        except ValueError:
            return F3_MEGAPIXELS_DEFAULT, f"f3_megapixels must be a number (got '{stripped}')"
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return F3_MEGAPIXELS_DEFAULT, f"f3_megapixels must be a number (got '{raw}')"
    if not math.isfinite(val):
        return F3_MEGAPIXELS_DEFAULT, "f3_megapixels must be a finite number"
    return val, ""


FLUX3_MODEL = "flux3pdd"


def _flux3_preflight(f3_steps, seed_value, draft_refine, panel_mode, panel_upscale,
                     flux3_backend_errors, f3_megapixels=None) -> list[str]:
    """FLUX.3 selections bypass the FLUX.2 pipeline machinery entirely: the
    fixed PDD workflow takes prompt/seed/steps/megapixels, so the FLUX.2-only
    toggles are rejected instead of silently ignored."""
    errors: list[str] = []
    if draft_refine:
        errors.append("FLUX.3 does not support draft refine (fixed PDD workflow)")
    if panel_mode:
        errors.append("FLUX.3 does not support panel mode")
    if panel_upscale:
        errors.append("FLUX.3 does not support panel upscale")
    f3_mp_value, f3_mp_error = _f3_megapixels_or_default(f3_megapixels)
    if f3_mp_error:
        errors.append(f3_mp_error)
    probe = Flux3PddParams(
        megapixels=f3_mp_value,
        steps=(f3_steps or "").strip() or None,
        seed=seed_value,
    )
    errors.extend(probe.errors())
    if flux3_backend_errors is not None:
        errors.extend(flux3_backend_errors())
    return errors


def studio_preflight(engine, *, pipeline: str, seed: str, steps, cfg, megapixels,
                     unet_name: Optional[str], encoder_name: Optional[str],
                     draft_source: str, draft_style: str, draft_refine: bool = False,
                     evaluations: str = "", strength: str = "",
                     draft_chroma: str = "", restoration_variant: str = "",
                     panel_mode: bool = False, panel_upscale: bool = False,
                     model_engine: str = "flux2klein", f3_steps: str = "",
                     f3_megapixels: Optional[str | float] = None,
                     flux3_backend_errors=None) -> list[str]:
    """Validation shared by the studio handler (returns HTTP 400 before the
    SSE stream exists and before any upload is persisted) and by
    batch_process (defense in depth). Unknown/unavailable pipelines and
    invalid settings are rejected here — never after a page is read."""
    errors: list[str] = []
    seed_value, seed_error = _seed_or_none(seed)
    if seed_error:
        errors.append(seed_error)
    if (model_engine or "").strip().lower() == FLUX3_MODEL:
        return errors + _flux3_preflight(f3_steps, seed_value, draft_refine,
                                         panel_mode, panel_upscale,
                                         flux3_backend_errors,
                                         f3_megapixels=f3_megapixels)
    resolved = (pipeline or PIPELINE_LEGACY_V0).strip().lower()
    resolve = getattr(engine, "resolve", None)
    if resolve is not None:  # duck-typed: the dispatcher owns availability
        try:
            resolve(resolved)
        except (KeyError, PipelineUnavailable) as exc:
            errors.append(f"pipeline: {exc}")
    eval_value, eval_error = _num_or_none(evaluations, int, "evaluations")
    chroma_value, chroma_error = _num_or_none(draft_chroma, float, "draft_chroma")
    if eval_error:
        errors.append(eval_error)
    if chroma_error:
        errors.append(chroma_error)
    try:
        engine_key = _engine_key(unet_name or "nvfp4", F2_ENGINES, "diffusion engine")
        encoder_key = _engine_key(encoder_name or "fp4", F2_ENCODERS, "text encoder")
    except ValueError as exc:
        return errors + [str(exc)]
    probe = Flux2KleinParams(
        engine=engine_key, encoder=encoder_key,
        steps=int(steps), megapixels=float(megapixels), cfg=float(cfg),
        draft_refine=bool(draft_refine),
        draft_source=(draft_source or "mcv2enh").strip().lower(),
        draft_style=(draft_style or "neutral").strip().lower(),
        seed=seed_value, pipeline=resolved,
        evaluations=eval_value,
        strength=(strength or "").strip().lower() or None,
        draft_chroma=chroma_value,
        restoration_variant=(restoration_variant or "").strip().lower() or None)
    return errors + probe.errors()


def _prepare_session_output_dir(folder_name_input: str, preset_name: str) -> Tuple[Path, str]:
    """Crea y devuelve la carpeta de salida versionada cronológica."""
    if preset_name:
        safe_preset = image_utils.sanitize_name(preset_name)
        folder_name_input = f"{folder_name_input}_{safe_preset}"

    safe_folder = image_utils.sanitize_name(folder_name_input)
    chrono_base = image_utils.create_chronological_path(OUTPUT_BASE_DIR)
    target_dir = image_utils.get_versioned_path(chrono_base / safe_folder)
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir, safe_folder


def _write_settings_txt(target_dir: Path, params: Dict[str, Any]) -> None:
    try:
        settings_path = target_dir / "settings.txt"
        with open(settings_path, "w", encoding="utf-8") as f:
            for key, val in params.items():
                f.write(f"{key}: {val}\n")
    except Exception as e:
        print(f"[batch_session] Could not create settings.txt: {e}")


def batch_process(
    engine: Flux2KleinEngine,
    list_of_images: Optional[List[Any]],
    ref_image_input: Any,
    prompt_text: str,
    use_ref: bool,
    folder_name_input: str,
    steps: int,
    auto_ref_switch: bool,
    cfg: float = 1.0,
    megapixels: float = 1.0,
    embed_watermark: bool = False,
    use_folder_mode: bool = False,
    folder_path_input: str = "",
    preset_name: str = "",
    output_format: str = "png",
    unet_name: Optional[str] = None,
    encoder_name: Optional[str] = None,
    panel_mode: bool = False,
    panel_upscale: bool = False,
    draft_refine: bool = False,
    draft_source: str = "mcv2enh",
    draft_style: str = "neutral",
    pipeline: str = PIPELINE_LEGACY_V0,
    seed: str = "",
    evaluations: str = "",
    strength: str = "",
    draft_chroma: str = "",
    restoration_variant: str = "",
    model_engine: str = "flux2klein",
    f3_steps: str = "",
    flux3_run=None,
    flux3_backend_errors=None,
    *,
    f3_megapixels: Optional[str | float] = None,
    prompt_is_default: bool = False,
    cast_page_guidance: Optional[dict[str, CastPageGuidance]] = None,
    cancel_event: threading.Event | None = None,
) -> Generator[Tuple[List[Any], str, Optional[str], Dict[str, Any]], None, None]:
    """Procesa un lote de imágenes y hace yield del estado tras cada imagen.

    Single-flight: direct callers are admitted here; the /api/generate handler
    admits earlier (before uploads persist) and passes its event in. A second
    batch while one is active yields a rejection event, never a shared cancel.
    """
    cancel = cancel_event if cancel_event is not None else admit_studio_run()
    if cancel is None:
        yield [], "❌ Ya hay una generación en curso: espera a que termine o cancélala.", None, \
            _stats_dict(0, 0, time.time(), "", "Error")
        return
    try:
        yield from _run_batch(cancel, engine, list_of_images, ref_image_input, prompt_text,
                              use_ref, folder_name_input, steps, auto_ref_switch, cfg,
                              megapixels, embed_watermark, use_folder_mode, folder_path_input,
                              preset_name, output_format, unet_name, encoder_name, panel_mode,
                              panel_upscale, draft_refine, draft_source, draft_style, pipeline,
                              seed, evaluations, strength, draft_chroma, restoration_variant,
                              model_engine, f3_steps, flux3_run, flux3_backend_errors,
                              f3_megapixels=f3_megapixels, prompt_is_default=prompt_is_default,
                              cast_page_guidance=cast_page_guidance)
    finally:
        release_studio_run(cancel)


def _run_batch(
    cancel: threading.Event,
    engine: Flux2KleinEngine,
    list_of_images: Optional[List[Any]],
    ref_image_input: Any,
    prompt_text: str,
    use_ref: bool,
    folder_name_input: str,
    steps: int,
    auto_ref_switch: bool,
    cfg: float = 1.0,
    megapixels: float = 1.0,
    embed_watermark: bool = False,
    use_folder_mode: bool = False,
    folder_path_input: str = "",
    preset_name: str = "",
    output_format: str = "png",
    unet_name: Optional[str] = None,
    encoder_name: Optional[str] = None,
    panel_mode: bool = False,
    panel_upscale: bool = False,
    draft_refine: bool = False,
    draft_source: str = "mcv2enh",
    draft_style: str = "neutral",
    pipeline: str = PIPELINE_LEGACY_V0,
    seed: str = "",
    evaluations: str = "",
    strength: str = "",
    draft_chroma: str = "",
    restoration_variant: str = "",
    model_engine: str = "flux2klein",
    f3_steps: str = "",
    flux3_run=None,
    flux3_backend_errors=None,
    *,
    f3_megapixels: Optional[str | float] = None,
    prompt_is_default: bool = False,
    cast_page_guidance: Optional[dict[str, CastPageGuidance]] = None,
) -> Generator[Tuple[List[Any], str, Optional[str], Dict[str, Any]], None, None]:
    """Procesa un lote de imágenes y hace yield del estado tras cada imagen."""

    # Defense in depth: the handler already returned HTTP 400 before any
    # upload was persisted; repeat here so a bypassed handler still fails
    # before a single page is read.
    preflight_errors = studio_preflight(
        engine, pipeline=pipeline, seed=seed, steps=steps, cfg=cfg,
        megapixels=megapixels, unet_name=unet_name, encoder_name=encoder_name,
        draft_source=draft_source, draft_style=draft_style,
        draft_refine=draft_refine, evaluations=evaluations, strength=strength,
        draft_chroma=draft_chroma, restoration_variant=restoration_variant,
        panel_mode=panel_mode, panel_upscale=panel_upscale,
        model_engine=model_engine, f3_steps=f3_steps,
        f3_megapixels=f3_megapixels,
        flux3_backend_errors=flux3_backend_errors)
    if preflight_errors:
        yield [], f"❌ Rechazo previo: {'; '.join(preflight_errors)}", None, \
            _stats_dict(0, 0, time.time(), "", "Error")
        return

    # Preflight passed, so these parse clean; the v2 fields stay explicit
    # (None when the form left them empty — no defaults enter the params).
    eval_value, _ = _num_or_none(evaluations, int, "evaluations")
    strength_value = (strength or "").strip().lower() or None
    chroma_value, _ = _num_or_none(draft_chroma, float, "draft_chroma")
    variant_value = (restoration_variant or "").strip().lower() or None
    seed_value = _seed_or_none(seed)[0]
    f3_steps_value = (f3_steps or "").strip() or None
    f3_mp_value, _ = _f3_megapixels_or_default(f3_megapixels)
    flux3_mode = (model_engine or "").strip().lower() == FLUX3_MODEL

    # --- Recopilar imágenes según el modo ---
    if use_folder_mode and folder_path_input:
        folder_path = Path(folder_path_input.strip())
        if not folder_path.is_dir():
            yield [], f"❌ La carpeta '{folder_path}' no existe.", None, {}
            return
        image_paths = image_utils.collect_images_from_folder(folder_path)
        if not image_paths:
            yield [], f"❌ No se encontraron imágenes en '{folder_path.name}'.", None, {}
            return
        input_source = str(folder_path)
        if not folder_name_input or folder_name_input == "manga_chapter_01":
            folder_name_input = folder_path.name
    elif list_of_images:
        image_paths = None
        input_source = "archivos_sueltos"
    else:
        yield [], "❌ No hay imágenes de origen.", None, {}
        return

    target_dir, safe_folder = _prepare_session_output_dir(folder_name_input, preset_name)
    _write_settings_txt(target_dir, {"Mode": preset_name or "Standard"})

    def _get_orig_name(f: Any) -> str:
        orig = getattr(f, "orig_name", None)
        if orig:
            return orig
        return Path(getattr(f, "name", str(f))).name

    if image_paths is not None:
        class FakeFile:
            def __init__(self, path):
                self.name = str(path)
        sorted_images = [FakeFile(p) for p in image_paths]
    else:
        sorted_images = sorted(list_of_images, key=lambda f: _get_orig_name(f).lower())

    engine_key = _engine_key(unet_name or "nvfp4", F2_ENGINES, "diffusion engine")
    encoder_key = _engine_key(encoder_name or "fp4", F2_ENCODERS, "text encoder")

    gallery = []
    total = len(sorted_images)
    last_saved: Optional[str] = None
    current_ref: Optional[str] = None
    if use_ref and ref_image_input and Path(str(ref_image_input)).exists():
        current_ref = str(ref_image_input)
    session_start = time.time()
    done_count = 0

    for i, img_file in enumerate(sorted_images):
        if cancel.is_set():
            yield gallery, "🛑 CANCELADO POR EL USUARIO.", last_saved, _stats_dict(done_count, total, session_start, "", "Cancelado")
            return

        original_name = _get_orig_name(img_file)
        yield (gallery, f"Procesando: {original_name}", last_saved,
               _stats_dict(done_count, total, session_start, original_name, "Procesando"))

        try:
            page_bytes = Path(img_file.name).read_bytes()
            ref_bytes = Path(current_ref).read_bytes() if current_ref else None
            # Immutable per-image snapshot: submitted settings + input hash at
            # admission; every later SSE event and the gallery carry this
            # truth-at-send, and late events can never mutate it.
            if flux3_mode:
                effective_prompt = prompt_text
                if prompt_is_default or (cast_page_guidance is not None and not effective_prompt.strip()):
                    effective_prompt = (
                        F3_PROMPT_WITH_REFERENCE
                        if ref_bytes is not None
                        else F3_PROMPT_NO_REFERENCE
                    )
                if cast_page_guidance is not None:
                    digest = hashlib.sha256(page_bytes).hexdigest()
                    if digest not in cast_page_guidance or ref_bytes is not None:
                        raise ValueError("Cast guidance does not match the captured page or includes an image reference")
                    cast_record = cast_page_guidance[digest]
                    guidance = cast_record["text"]
                    if guidance:
                        effective_prompt = f"{effective_prompt.rstrip()}\n\n{guidance}"
                params = Flux3PddParams(
                    megapixels=f3_mp_value,
                    prompt=effective_prompt,
                    steps=f3_steps_value,
                    seed=seed_value,
                )
                snap = make_snapshot(
                    run_id=uuid.uuid4().hex[:8], pipeline=FLUX3_MODEL,
                    submitted=dict(
                        vars(params),
                        engine=FLUX3_MODEL,
                        quantization="nvfp4",
                        f3_steps=f3_steps_value or "8",
                        prompt_is_default=bool(prompt_is_default),
                        use_ref=bool(use_ref),
                        auto_ref=bool(auto_ref_switch),
                        ref_path=str(current_ref) if current_ref else "",
                        **({"reference_mode": "cast_prompt", "base_prompt": prompt_text,
                            "cast_guidance": guidance, "cast_boxes": cast_record.get("boxes", []),
                            "cast_bank_revision": cast_record.get("bank_revision"),
                            "cast_set_id": cast_record.get("set_id", "")} if cast_page_guidance is not None else {}),
                    ),
                    image_bytes=page_bytes,
                    ref_bytes=[ref_bytes] if ref_bytes is not None else None)
            else:
                params = Flux2KleinParams(
                    engine=engine_key, encoder=encoder_key, prompt=prompt_text,
                    steps=int(steps), megapixels=float(megapixels), cfg=float(cfg),
                    panel_mode=bool(panel_mode), panel_upscale=bool(panel_upscale),
                    draft_refine=bool(draft_refine),
                    draft_source=(draft_source or "mcv2enh").strip().lower(),
                    draft_style=(draft_style or "neutral").strip().lower(),
                    seed=_seed_or_none(seed)[0],
                    pipeline=(pipeline or PIPELINE_LEGACY_V0).strip().lower(),
                    evaluations=eval_value, strength=strength_value,
                    draft_chroma=chroma_value,
                    restoration_variant=variant_value)
                snap = make_snapshot(
                    run_id=uuid.uuid4().hex[:8], pipeline=params.pipeline,
                    submitted=dict(
                        vars(params),
                        prompt_is_default=bool(prompt_is_default),
                        use_ref=bool(use_ref),
                        auto_ref=bool(auto_ref_switch),
                        ref_path=str(current_ref) if current_ref else "",
                    ),
                    image_bytes=page_bytes,
                    ref_bytes=[ref_bytes] if ref_bytes is not None else None)
            stage: Dict[str, Any] = {"done": 0, "total": 1, "label": "queued"}

            def track(done, total, label):
                stage.update(done=done, total=total, label=label)

            run_started = time.time()
            run_refs = [ref_bytes] if ref_bytes is not None else None
            if flux3_mode:
                # The serialized studio entry (run.py) takes the registry exec
                # lock; the cancel event aborts the desktop backend's poll.
                engine_meta, img_bytes = flux3_run(
                    page_bytes, params, track, refs=run_refs,
                    cancel_check=cancel.is_set)
            else:
                engine_meta, img_bytes = engine.run(page_bytes, params, track, refs=run_refs)
            snap = finalize_snapshot(
                snap, meta=engine_meta, terminal_status="done",
                wall_secs=round(time.time() - run_started, 2))

            if cancel.is_set():
                break

            if img_bytes:
                pil_img = image_utils.bytes_to_pil(img_bytes)
                orig_ext = Path(original_name).suffix

                save_path = image_utils.save_image_in_format(
                    pil_img, target_dir, original_name, orig_ext, output_format)

                if embed_watermark:
                    try:
                        steganography.embed_watermark(str(save_path), str(save_path))
                    except Exception as wm_err:
                        print(f"[batch_session] Watermark error in {save_path.name}: {wm_err}")

                last_saved = str(save_path)
                done_count += 1
                gallery.append({
                    "output": str(save_path),
                    "original": str(img_file.name),
                    "reference": str(current_ref) if current_ref else "",
                    "name": save_path.name,
                    "stages": (engine_meta or {}).get("draft", {}).get("stages") or [],
                    "run": snap,  # immutable settings/seed/fingerprint snapshot
                    "artifacts": (engine_meta or {}).get("artifacts"),
                })

                if auto_ref_switch:
                    current_ref = last_saved

                wm_tag = " 🔏" if embed_watermark else ""
                yield (gallery, f"✅ Guardado{wm_tag}: {save_path.name}", last_saved,
                       _stats_dict(done_count, total, session_start, original_name, "Guardado"))

        except ComfyCancelled:
            cancel.set()
            break
        except Exception as exc:
            yield (gallery, f"❌ Error en {original_name}:\n{exc}", last_saved,
                   _stats_dict(done_count, total, session_start, original_name, "Error"))

    status = "cancelado" if cancel.is_set() else "completado"
    total_elapsed_secs = int(time.time() - session_start)
    total_duration_str = _format_duration(total_elapsed_secs)
    avg_per_image = (total_elapsed_secs / done_count) if done_count > 0 else 0

    _write_settings_txt(target_dir, {
        "Project": "Manga Coloring Tool 2",
        "Session Name": safe_folder,
        "Colorization Mode": preset_name or "Standard",
        "Output Format": output_format.upper(),
        "Completed Images": f"{done_count}/{total}",
        "Total Time": total_duration_str,
        "Average Time Per Image": f"{avg_per_image:.2f}s",
        "Status": status.capitalize(),
        "Completed At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    try:
        library_manager.add_history_entry(
            session_name=safe_folder,
            input_source=input_source if use_folder_mode else "archivos_sueltos",
            output_folder=str(target_dir),
            num_images=done_count,
            status=status,
        )
    except (OSError, ValueError) as exc:
        # Session bookkeeping must not fail a completed generation (same
        # contract as RunArtifacts capture): report persistent storage failures
        # in the final SSE status after bounded retries are exhausted.
        history_note = f" (aviso: historial no guardado — {exc})"
    else:
        history_note = ""

    final = (
        f"🛑 CANCELADO POR EL USUARIO — {done_count}/{total} imágenes (Tiempo: {total_duration_str})"
        if cancel.is_set()
        else f"✨ COMPLETADO — {done_count}/{total} imágenes en {total_duration_str} → {target_dir}"
    )
    yield gallery, final + history_note, last_saved, _stats_dict(done_count, total, session_start, "", "Finalizado" if not cancel.is_set() else "Cancelado")


def _format_duration(seconds: int) -> str:
    if seconds < 0:
        seconds = 0
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _stats_dict(done: int, total: int, start: float, current_file: str = "", stage: str = "") -> Dict[str, Any]:
    elapsed_secs = int(time.time() - start)
    avg = (elapsed_secs / done) if done > 0 else 0
    remaining_secs = int(avg * (total - done))

    eta_str = _format_duration(remaining_secs) if done > 0 else "--:--"
    percent = int((done / total) * 100) if total > 0 else 0

    return {
        "done": done,
        "total": total,
        "percent": percent,
        "elapsed": _format_duration(elapsed_secs),
        "eta": eta_str,
        "current_file": current_file,
        "stage": stage,
        "text": f"Completadas: **{done}/{total}** | Tiempo: {_format_duration(elapsed_secs)} | ETA: {eta_str}",
    }


def ensure_studio_dirs() -> None:
    from config import BACKUP_DIR, LIBRARY_DIR

    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_INPUTS_DIR.mkdir(parents=True, exist_ok=True)
