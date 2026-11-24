"""Studio batch sessions: the MCT2 web UI's generation loop, driving the one
Flux2KleinEngine instead of its own ComfyUI driver.

Ported from the retired manga_coloring_tool_2/generator.py: session folders,
settings.txt, per-image save/watermark, auto-ref chaining (last saved output
becomes the next page's reference), library history. Cancellation is the
studio-wide event shared with /api/cancel.
"""
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from config import F2_ENCODERS, F2_ENGINES, OUTPUT_BASE_DIR, TEMP_INPUTS_DIR
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams
from comfy.client import ComfyCancelled
from studio import image_utils, library_manager, steganography

_cancel_event = threading.Event()


def request_cancel() -> str:
    """Solicits cancellation of the in-flight studio generation."""
    _cancel_event.set()
    return "🛑 Cancelando… la imagen actual puede terminar de procesarse antes de detenerse."


def _reset_cancel() -> None:
    _cancel_event.clear()


def _engine_key(filename: str, table: dict[str, str], kind: str) -> str:
    """Map a checkpoint filename (studio UI) back to its engine/encoder key."""
    if filename in table:
        return filename
    for key, fname in table.items():
        if fname == filename:
            return key
    raise ValueError(f"unknown {kind} checkpoint: '{filename}'")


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
    draft_source: str = "mcv2official",
    draft_style: str = "neutral",
) -> Generator[Tuple[List[Any], str, Optional[str], Dict[str, Any]], None, None]:
    """Procesa un lote de imágenes y hace yield del estado tras cada imagen."""
    _reset_cancel()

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
        if _cancel_event.is_set():
            yield gallery, "🛑 CANCELADO POR EL USUARIO.", last_saved, _stats_dict(done_count, total, session_start, "", "Cancelado")
            return

        original_name = _get_orig_name(img_file)
        yield (gallery, f"Procesando: {original_name}", last_saved,
               _stats_dict(done_count, total, session_start, original_name, "Procesando"))

        try:
            params = Flux2KleinParams(
                engine=engine_key, encoder=encoder_key, prompt=prompt_text,
                steps=int(steps), megapixels=float(megapixels), cfg=float(cfg),
                panel_mode=bool(panel_mode), panel_upscale=bool(panel_upscale),
                draft_refine=bool(draft_refine),
                draft_source=(draft_source or "mcv2official").strip().lower(),
                draft_style=(draft_style or "neutral").strip().lower())
            ref_bytes = Path(current_ref).read_bytes() if current_ref else None
            engine_meta, img_bytes = engine.run(
                Path(img_file.name).read_bytes(), params, lambda d, t, label: None,
                refs=[ref_bytes] if ref_bytes is not None else None)

            if _cancel_event.is_set():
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
                    "name": save_path.name,
                    "stages": (engine_meta or {}).get("draft", {}).get("stages") or [],
                })

                if auto_ref_switch:
                    current_ref = last_saved

                wm_tag = " 🔏" if embed_watermark else ""
                yield (gallery, f"✅ Guardado{wm_tag}: {save_path.name}", last_saved,
                       _stats_dict(done_count, total, session_start, original_name, "Guardado"))

        except ComfyCancelled:
            _cancel_event.set()
            break
        except Exception as exc:
            yield (gallery, f"❌ Error en {original_name}:\n{exc}", last_saved,
                   _stats_dict(done_count, total, session_start, original_name, "Error"))

    status = "cancelado" if _cancel_event.is_set() else "completado"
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

    library_manager.add_history_entry(
        session_name=safe_folder,
        input_source=input_source if use_folder_mode else "archivos_sueltos",
        output_folder=str(target_dir),
        num_images=done_count,
        status=status,
    )

    final = (
        f"🛑 CANCELADO POR EL USUARIO — {done_count}/{total} imágenes (Tiempo: {total_duration_str})"
        if _cancel_event.is_set()
        else f"✨ COMPLETADO — {done_count}/{total} imágenes en {total_duration_str} → {target_dir}"
    )
    yield gallery, final, last_saved, _stats_dict(done_count, total, session_start, "", "Finalizado" if not _cancel_event.is_set() else "Cancelado")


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
