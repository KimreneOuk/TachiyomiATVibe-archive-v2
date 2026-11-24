"""Single source of truth for the unified colorization service.

Every port, path, node id, checkpoint filename, tier map and default prompt
lives here — the engines, APIs and the launcher read config, never each
other's constants. LAN_* env overrides keep the ported gateway tests valid.
"""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent  # tachiyomiATVIBE


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None or not str(v).strip() else str(v).strip()


# --- this service (one process; ComfyUI is its supervised child) ---------
SERVICE_PORT = int(_env("LAN_PORT", "8760"))          # fixed by design; no fallback
SERVICE_BIND = _env("LAN_BIND", "127.0.0.1")          # run.py --lan flips to 0.0.0.0
RUNS_DIR = Path(_env("LAN_RUNS_DIR", str(PACKAGE_DIR / "runs")))
QUEUE_MAX = int(_env("LAN_QUEUE_MAX", "3"))
RETENTION_JOBS = int(_env("LAN_RETENTION_JOBS", "20"))
MAX_PAGE_BYTES = int(_env("LAN_MAX_PAGE_BYTES", str(32 * 1024 * 1024)))

# --- ComfyUI engine ------------------------------------------------------
COMFY_HOST = "127.0.0.1"
COMFY_PORT = 8188
COMFY_ADDRESS = f"{COMFY_HOST}:{COMFY_PORT}"
# The ComfyUI portable install (with its model checkpoints) deliberately
# stays at its historical home inside the retired MCT2 tool dir; only this
# service spawns it, as a supervised child.
COMFY_PORTABLE_DIR = REPO_DIR / "manga_coloring_tool_2" / "ComfyUI_windows_portable"
COMFY_PYTHON = COMFY_PORTABLE_DIR / "python_embeded" / "python.exe"
COMFY_MAIN = COMFY_PORTABLE_DIR / "ComfyUI" / "main.py"

# --- shared workflow -----------------------------------------------------
WORKFLOW_FILE = PACKAGE_DIR / "workflows" / "workflow_api_img2img.json"

# Workflow node ids (see workflows/workflow_api_img2img.json).
NODE_MAIN = "76"
NODE_REF = "81"
NODE_PROMPT = "92:74"
NODE_STEPS = "92:62"
NODE_CFG = "92:63"
NODE_VAE = "92:72"
NODE_UNET = "92:70"
NODE_CLIP = "92:71"
NODES_MEGAPIXELS = ("92:80", "92:85")
POS_TAIL = "92:84:77"  # tail of the positive ReferenceLatent chain (CFGGuider)
NEG_TAIL = "92:84:76"  # tail of the negative ReferenceLatent chain

# --- FLUX.2 Klein checkpoints (ComfyUI model dirs) -----------------------
F2_ENGINES = {
    "fp8": "flux-2-klein-4b-fp8.safetensors",
    "nvfp4": "flux-2-klein-4b-nvfp4.safetensors",
}
F2_ENCODERS = {
    "fp4": "qwen_3_4b_fp4_flux2.safetensors",
    "bf16": "qwen_3_4b.safetensors",
}

# MCT2's byte-exact prompt defaults: no-ref tiers share one prompt, ref
# presets switch the prompt only ('Style Transfer' fast, lowercase otherwise).
PROMPT_DEFAULT = "colour, high-quality, high-definition, high-resolution, accuracy, consistency"
PROMPT_REF_FAST = "Style Transfer"
PROMPT_REF = "style transfer"

# Desktop-owned tier maps: the phone names a tier, the desktop expands it.
# MCT2 presets (fast=1 step @1.0MP, balanced=2 @1.0, quality=3 @2.0) and
# ColorComic presets (draft/standard/ultra).
FLUX_TIERS = {
    "fast": {"f2_steps": "1", "f2_megapixels": "1.0"},
    "balanced": {"f2_steps": "2", "f2_megapixels": "1.0"},
    "quality": {"f2_steps": "3", "f2_megapixels": "2.0"},
}
MCV2ENH_TIERS = {
    "fast": {"enh_quality": "draft"},
    "balanced": {"enh_quality": "standard"},
    "quality": {"enh_quality": "ultra"},
}
DEFAULT_TIER = "balanced"

# --- engines/pipeline asset paths ---------------------------------------
MODELS_LOCAL = REPO_DIR / "models_local"
COLORCOMIC_WEIGHTS = MODELS_LOCAL / "colorcomic_weights"
COLORCOMIC_DIR = PACKAGE_DIR / "colorcomic"  # vendored ColorComic clone (core/, models/, vendor/)

# --- bench engines (legacy experimentation engines) ----------------------
FFDNET_ONNX = MODELS_LOCAL / "ffdnet_export" / "ffdnet_fp32.onnx"
MANGALIGHT_WEIGHTS_DIR = MODELS_LOCAL / "manga-light-original"
MANGALIGHT_UPSTREAM = PACKAGE_DIR / "engines" / "mangalight_upstream" / "inference.py"

# --- studio data (library, history, colored output) lives in the package
# so the unified service is the single home for all coloring work ---------
STUDIO_DATA_DIR = PACKAGE_DIR / "studio_data"
OUTPUT_BASE_DIR = STUDIO_DATA_DIR / "Colored Manga"
LIBRARY_DIR = STUDIO_DATA_DIR / "library"
HISTORY_FILE = STUDIO_DATA_DIR / "history.json"
FAVORITES_FILE = STUDIO_DATA_DIR / "favorites.json"
BACKUP_DIR = STUDIO_DATA_DIR / "backups"
TEMP_INPUTS_DIR = STUDIO_DATA_DIR / "temp_inputs"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
