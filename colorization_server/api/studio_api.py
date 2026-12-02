"""Studio API: the MCT2 web UI's routes, served by the unified service.

Ported from the retired manga_coloring_tool_2/server.py. Generation goes
through studio.batch_session -> the selected engine: the FLUX.2 Klein
dispatcher or the FLUX.3 PDD runner (same engines as the phone path). The
built React frontend is mounted at "/".
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from comfy.client import ComfyUIClient
from config import (
    COMFY_DESKTOP_ADDRESS,
    IMAGE_EXTENSIONS,
    OUTPUT_BASE_DIR,
    PACKAGE_DIR,
    PROMPT_DEFAULT,
    TEMP_INPUTS_DIR,
)
from engines.flux2_klein import Flux2KleinEngine
from engines.flux3_pdd import PROMPT_NO_REFERENCE, PROMPT_WITH_REFERENCE
from studio import cbz_converter, image_utils, library_manager, manga_reader, steganography
from studio.cast_guidance import parse_cast_guidance
from studio.batch_session import (
    admit_studio_run,
    batch_process,
    ensure_studio_dirs,
    release_studio_run,
    request_cancel,
    studio_busy,
    studio_preflight,
)


@asynccontextmanager
async def studio_lifespan(app):
    ensure_studio_dirs()
    yield


class StudioApi:
    def __init__(self, engine: Flux2KleinEngine, client: ComfyUIClient,
                 flux3_backend_errors=None, flux3_run=None, flux3_client=None):
        self._engine = engine
        self._client = client
        # FLUX.3 PDD surface: availability probe (handler-level rejection),
        # registry-serialized studio run callable, and optional Desktop ComfyUI
        # client for /api/status health, all wired in run.py. None keeps
        # FLUX.2-only tests constructing the API unchanged.
        self._flux3_backend_errors = flux3_backend_errors
        self._flux3_run = flux3_run
        self._flux3_client = flux3_client
        self._reader = manga_reader.reader

    def register(self, app: FastAPI) -> None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[
                "http://127.0.0.1:8760", "http://localhost:8760",
                "http://127.0.0.1:8761", "http://localhost:8761",
                "http://127.0.0.1:5173", "http://localhost:5173",
            ],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @app.get("/api/status")
        def get_server_status():
            ok = self._client.is_healthy()
            if self._flux3_client is not None:
                f3_ok = bool(self._flux3_client.is_healthy())
                f3_addr = self._flux3_client.server_address
            elif self._flux3_backend_errors is not None:
                try:
                    f3_ok = len(self._flux3_backend_errors()) == 0
                except Exception:
                    f3_ok = False
                f3_addr = COMFY_DESKTOP_ADDRESS
            else:
                f3_ok = False
                f3_addr = COMFY_DESKTOP_ADDRESS
            return {
                "comfy_connected": ok,
                "comfy_address": self._client.server_address,
                "flux3_connected": f3_ok,
                "flux3_address": f3_addr,
                "default_prompts": {
                    "flux2": PROMPT_DEFAULT,
                    "flux3_no_ref": PROMPT_NO_REFERENCE,
                    "flux3_with_ref": PROMPT_WITH_REFERENCE,
                },
                "studio_busy": studio_busy(),
            }

        app.post("/api/generate")(self.generate_batch_endpoint)
        app.post("/api/cancel")(self.cancel_generation)

        @app.post("/api/extract-palette")
        async def extract_palette(file: Optional[UploadFile] = File(None), image_path: Optional[str] = Form(None)):
            temp_path = None
            try:
                if file:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                        shutil.copyfileobj(file.file, tmp)
                        temp_path = tmp.name
                    path_to_open = temp_path
                elif image_path and os.path.exists(image_path):
                    path_to_open = image_path
                else:
                    raise HTTPException(status_code=400, detail="Se requiere imagen o ruta válida.")

                with open(path_to_open, "rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                    source.seek(0)
                    with Image.open(source) as img:
                        img = img.convert("RGB").resize((150, 150))
                        quantized = img.quantize(colors=6, method=Image.Quantize.MEDIANCUT)
                        palette = quantized.getpalette()[:18]

                    hex_colors = []
                    for i in range(0, len(palette), 3):
                        hex_colors.append(f"#{palette[i]:02x}{palette[i+1]:02x}{palette[i+2]:02x}")

                return {"colors": hex_colors, "source_digest": digest}
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass

        @app.get("/api/pick_folder")
        def pick_folder():
            """Abre el explorador de archivos nativo del SO para seleccionar una carpeta."""
            try:
                if sys.platform == "win32":
                    ps_cmd = (
                        "Add-Type -AssemblyName System.Windows.Forms; "
                        "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                        "$f.Description = 'Select Manga Folder'; "
                        "$f.ShowNewFolderButton = $true; "
                        "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $f.SelectedPath }"
                    )
                    res = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd],
                                                  text=True, timeout=120)
                    return {"folder_path": res.strip()}
                if sys.platform == "darwin":
                    script = 'osascript -e "posix path of (choose folder with prompt \\"Select Manga Folder\\")"'
                    return {"folder_path": subprocess.check_output(script, shell=True, text=True).strip()}
                try:
                    return {"folder_path": subprocess.check_output(
                        ["zenity", "--file-selection", "--directory"], text=True).strip()}
                except Exception:
                    return {"folder_path": subprocess.check_output(
                        ["kdialog", "--getexistingdirectory"], text=True).strip()}
            except Exception as e:
                return {"folder_path": "", "error": str(e)}

        @app.get("/api/scan_folder")
        def scan_folder(folder_path: str):
            p = Path(folder_path.strip())
            if not p.is_dir():
                return {"images": [], "total": 0, "error": f"La carpeta '{folder_path}' no existe."}
            images = image_utils.collect_images_from_folder(p)
            return {"images": [{"name": img.name, "full_path": str(img),
                                "url": f"/api/media?path={urllib.parse.quote(str(img))}"}
                               for img in images],
                    "total": len(images)}

        @app.get("/api/history")
        def get_history():
            return {"history": library_manager.load_history(),
                    "favorites": library_manager.load_favorites(),
                    "library_gallery": library_manager.get_library_gallery()}

        @app.post("/api/history/toggle-fav")
        def toggle_favorite(session_id: str = Form(...)):
            is_fav, msg = library_manager.toggle_favorite(session_id)
            return {"is_favorite": is_fav, "message": msg}

        @app.post("/api/history/export-cbz")
        def export_cbz_from_history(session_id: str = Form(...)):
            history = library_manager.load_history()
            entry = next((h for h in history if h.get("id") == session_id), None)
            if not entry:
                raise HTTPException(status_code=404, detail="Sesión no encontrada.")
            output_folder = entry.get("output_folder", "")
            session_name = entry.get("session_name", "")

            if not os.path.isdir(output_folder):
                lib_copy1 = library_manager.LIBRARY_DIR / session_name
                lib_copy2 = library_manager.LIBRARY_DIR / f"{session_name}_{session_id}"
                out_copy = OUTPUT_BASE_DIR / session_name
                if lib_copy1.is_dir():
                    output_folder = str(lib_copy1)
                elif lib_copy2.is_dir():
                    output_folder = str(lib_copy2)
                elif out_copy.is_dir():
                    output_folder = str(out_copy)
                else:
                    raise HTTPException(status_code=404, detail=f"Carpeta '{session_name}' no encontrada localmente.")

            try:
                cbz_path = cbz_converter.create_cbz(output_folder)
                return {"message": f"CBZ creado exitosamente: {cbz_path}", "cbz_path": cbz_path}
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))

        @app.post("/api/reader/load")
        async def load_reader(mode: str = Form(...), folder_path: Optional[str] = Form(None),
                              cbz_file: Optional[UploadFile] = File(None)):
            if mode == "folder":
                if not folder_path:
                    raise HTTPException(status_code=400, detail="Ruta de carpeta requerida.")
                msg = self._reader.load_from_folder(folder_path)
            elif mode == "cbz":
                if not cbz_file:
                    raise HTTPException(status_code=400, detail="Archivo .cbz requerido.")
                temp_cbz = tempfile.NamedTemporaryFile(delete=False, suffix=".cbz")
                shutil.copyfileobj(cbz_file.file, temp_cbz)
                temp_cbz.close()
                msg = self._reader.load_from_cbz(temp_cbz.name)
            else:
                raise HTTPException(status_code=400, detail="Modo de fuente no válido.")

            pages_media_urls = [f"/api/media?path={p}" for p in self._reader.pages]
            return {"message": msg, "total_pages": self._reader.total_pages(),
                    "current_page": self._reader.current_page + 1,
                    "source_name": self._reader.source_name, "pages": pages_media_urls}

        @app.post("/api/watermark/verify")
        async def verify_watermark(file: Optional[UploadFile] = File(None), image_path: Optional[str] = Form(None)):
            temp_path, path_to_check = None, None
            try:
                if file:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                        shutil.copyfileobj(file.file, tmp)
                        temp_path = tmp.name
                    path_to_check = temp_path
                elif image_path and os.path.exists(image_path):
                    path_to_check = image_path
                else:
                    raise HTTPException(status_code=400, detail="Imagen requerida.")
                return steganography.detect_watermark(path_to_check)
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass

        @app.post("/api/watermark/stress")
        async def stress_watermark(file: Optional[UploadFile] = File(None), image_path: Optional[str] = Form(None)):
            temp_path, path_to_check = None, None
            try:
                if file:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                        shutil.copyfileobj(file.file, tmp)
                        temp_path = tmp.name
                    path_to_check = temp_path
                elif image_path and os.path.exists(image_path):
                    path_to_check = image_path
                else:
                    raise HTTPException(status_code=400, detail="Imagen requerida.")
                return {"markdown": steganography.stress_test_watermark(path_to_check)}
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass

        @app.get("/api/backup/export")
        def export_backup():
            try:
                zip_path = library_manager.export_backup()
                return FileResponse(zip_path, filename=os.path.basename(zip_path), media_type="application/zip")
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))

        @app.post("/api/backup/import")
        async def import_backup(file: UploadFile = File(...)):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp:
                shutil.copyfileobj(file.file, tmp)
                temp_zip = tmp.name
            try:
                msg = library_manager.import_backup(temp_zip)
                return {"message": msg}
            finally:
                if os.path.exists(temp_zip):
                    os.unlink(temp_zip)

        @app.get("/api/backup/list")
        def list_backups():
            return {"info_markdown": library_manager.get_backup_info()}

        @app.get("/api/media")
        def serve_media(path: str):
            if not path:
                raise HTTPException(status_code=400, detail="Ruta no especificada.")
            clean_path = os.path.normpath(urllib.parse.unquote(path))
            if not os.path.isfile(clean_path):
                raise HTTPException(status_code=404, detail="Archivo no encontrado.")
            ext = Path(clean_path).suffix.lower()
            if ext not in IMAGE_EXTENSIONS.union({".cbz", ".zip"}):
                raise HTTPException(status_code=403, detail="Acceso denegado: solo se permite servir archivos multimedia.")
            return FileResponse(clean_path)

        self._mount_frontend(app)

    # ---- generation (SSE) ----

    async def generate_batch_endpoint(
        self,
        files: Optional[List[UploadFile]] = File(None),
        ref_file: Optional[UploadFile] = File(None),
        ref_path: Optional[str] = Form(None),
        prompt: str = Form("colour"),
        use_ref: bool = Form(True),
        folder_name: str = Form("manga_chapter_01"),
        steps: int = Form(4),
        auto_ref: bool = Form(False),
        cfg: float = Form(1.0),
        megapixels: float = Form(1.0),
        watermark: bool = Form(False),
        use_folder_mode: bool = Form(False),
        folder_path_input: str = Form(""),
        preset_name: str = Form(""),
        output_format: str = Form("png"),
        unet_name: str = Form(""),
        encoder_name: str = Form(""),
        panel_mode: bool = Form(False),
        panel_upscale: bool = Form(False),
        draft_refine: bool = Form(False),
        draft_source: str = Form("mcv2enh"),
        draft_style: str = Form("neutral"),
        pipeline: str = Form("legacy_v0"),
        seed: str = Form(""),
        evaluations: str = Form(""),
        strength: str = Form(""),
        draft_chroma: str = Form(""),
        restoration_variant: str = Form(""),
        engine: str = Form("flux2klein"),
        f3_steps: str = Form(""),
        f3_megapixels: Optional[str] = Form(None),
        prompt_is_default: bool = Form(False),
        cast_page_guidance: Optional[str] = Form(None),
    ):
        """Ejecuta la generación en lote transmitiendo eventos Server-Sent Events (SSE)."""
        cast_guidance = None
        if cast_page_guidance is not None:
            try:
                if engine != "flux3pdd" or use_folder_mode or not files or use_ref or auto_ref or ref_file or ref_path:
                    raise ValueError("Cast prompt guidance requires FLUX.3 page uploads without image references or chaining.")
                cast_guidance = parse_cast_guidance(cast_page_guidance, len(files))
                digests = set()
                for uploaded in files:
                    digests.add(hashlib.file_digest(uploaded.file, "sha256").hexdigest())
                    uploaded.file.seek(0)
                if digests != cast_guidance.keys():
                    raise ValueError("Cast guidance does not match the uploaded pages.")
            except (ValueError, TypeError) as exc:
                return JSONResponse(status_code=400, content={"error": str(exc)})
        # Validate BEFORE anything is persisted or streamed: a rejected
        # request must return an immediate HTTP 400 — not a 200 SSE stream
        # carrying an error event — and must leave no uploads on disk.
        preflight_errors = studio_preflight(
            self._engine, pipeline=pipeline, seed=seed, steps=steps, cfg=cfg,
            megapixels=megapixels, unet_name=unet_name or None,
            encoder_name=encoder_name or None, draft_source=draft_source,
            draft_style=draft_style, draft_refine=draft_refine,
            evaluations=evaluations, strength=strength, draft_chroma=draft_chroma,
            restoration_variant=restoration_variant, panel_mode=panel_mode,
            panel_upscale=panel_upscale, model_engine=engine, f3_steps=f3_steps,
            f3_megapixels=f3_megapixels,
            flux3_backend_errors=self._flux3_backend_errors)
        if preflight_errors:
            return JSONResponse(
                status_code=400,
                content={"error": "; ".join(preflight_errors)})

        # Single-flight admission: reject a second batch BEFORE anything is
        # persisted or streamed — busy stays true until the run's generator
        # finishes or its client disconnects (queue-resume idle signal).
        cancel_event = admit_studio_run()
        if cancel_event is None:
            return JSONResponse(
                status_code=409,
                content={"error": "Ya hay una generación en curso: espera a que "
                                  "termine o cancélala."})

        temp_input_files = []
        temp_ref_path = None

        try:
            if ref_file:
                safe_ref_name = f"ref_{image_utils.sanitize_filename(ref_file.filename or 'ref.png')}.png"
                ref_dest = TEMP_INPUTS_DIR / safe_ref_name
                with open(ref_dest, "wb") as tmp:
                    shutil.copyfileobj(ref_file.file, tmp)
                temp_ref_path = str(ref_dest)
            elif ref_path and os.path.exists(ref_path):
                temp_ref_path = ref_path

            if not use_folder_mode and files:
                for f in files:
                    safe_stem = image_utils.sanitize_filename(f.filename or "input.png")
                    ext = Path(f.filename or "input.png").suffix or ".png"
                    target_path = TEMP_INPUTS_DIR / f"{safe_stem}{ext}"
                    if target_path.exists():
                        target_path = image_utils.get_versioned_path(target_path)
                    with open(target_path, "wb") as tmp:
                        shutil.copyfileobj(f.file, tmp)

                    class UploadedFileRef:
                        def __init__(self, path, orig_name):
                            self.name = str(path)
                            self.orig_name = orig_name
                    temp_input_files.append(UploadedFileRef(target_path, f.filename))
        except Exception:
            release_studio_run(cancel_event)
            raise

        def sse_event_stream():
            try:
                gen = batch_process(
                    self._engine,
                    list_of_images=temp_input_files if not use_folder_mode else None,
                    ref_image_input=temp_ref_path,
                    prompt_text=prompt,
                    use_ref=use_ref,
                    folder_name_input=folder_name,
                    steps=steps,
                    auto_ref_switch=auto_ref,
                    cfg=cfg,
                    megapixels=megapixels,
                    embed_watermark=watermark,
                    use_folder_mode=use_folder_mode,
                    folder_path_input=folder_path_input,
                    preset_name=preset_name,
                    output_format=output_format,
                    unet_name=unet_name or None,
                    encoder_name=encoder_name or None,
                    panel_mode=panel_mode,
                    panel_upscale=panel_upscale,
                    draft_refine=draft_refine,
                    draft_source=draft_source,
                    draft_style=draft_style,
                    pipeline=pipeline,
                    seed=seed,
                    evaluations=evaluations,
                    strength=strength,
                    draft_chroma=draft_chroma,
                    restoration_variant=restoration_variant,
                    model_engine=engine,
                    f3_steps=f3_steps,
                    flux3_run=self._flux3_run,
                    flux3_backend_errors=self._flux3_backend_errors,
                    f3_megapixels=f3_megapixels,
                    prompt_is_default=prompt_is_default,
                    cast_page_guidance=cast_guidance,
                    cancel_event=cancel_event,
                )

                for gallery_list, status_msg, last_saved, stats_msg in gen:
                    gallery_payload = []
                    for item in gallery_list:
                        out_p = item.get("output", "")
                        orig_p = item.get("original", "")
                        name = item.get("name", "")
                        ref_p = item.get("reference", "") or (
                            item.get("run", {}).get("submitted", {}).get("ref_path", "")
                            if isinstance(item.get("run"), dict) else ""
                        )
                        gallery_payload.append({
                            "url": f"/api/media?path={urllib.parse.quote(out_p)}" if out_p else "",
                            "name": name,
                            "full_path": out_p,
                            "original_url": f"/api/media?path={urllib.parse.quote(orig_p)}" if orig_p else "",
                            "reference_url": f"/api/media?path={urllib.parse.quote(ref_p)}" if ref_p else "",
                            "reference_path": ref_p,
                            "stages": item.get("stages") or [],
                            "run": item.get("run"),            # immutable settings snapshot
                            "artifacts": item.get("artifacts"),  # capture manifest
                        })

                    data = {
                        "status": status_msg,
                        "stats": stats_msg if isinstance(stats_msg, dict) else {"text": str(stats_msg)},
                        "last_saved": last_saved,
                        "gallery": gallery_payload,
                    }
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except Exception as exc:
                err_data = {"status": f"❌ Error: {exc}", "stats": {"stage": "Error"},
                            "terminal_error": True}
                yield f"data: {json.dumps(err_data, ensure_ascii=False)}\n\n"
            finally:
                # Runs on completion, error, and client-disconnect close alike:
                # the busy fact is cleared exactly when the server is idle again.
                release_studio_run(cancel_event)

        return StreamingResponse(sse_event_stream(), media_type="text/event-stream")

    async def cancel_generation(self):
        return {"message": request_cancel()}

    # ---- frontend ----

    @staticmethod
    def _mount_frontend(app: FastAPI) -> None:
        dist_dir = PACKAGE_DIR / "ui" / "dist"
        if dist_dir.exists():
            app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="static")
        else:
            @app.get("/")
            def index_fallback():
                return JSONResponse({
                    "message": "Unified colorization service is running.",
                    "notice": "Build the frontend with 'cd ui && npm run build' to view the React interface.",
                })
