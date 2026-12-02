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

# --- ComfyUI Desktop (FLUX.3 PDD backend) --------------------------------
# The FLUX.3 Klein base + turbo PDD weights and the Flux3PDDLoader custom
# node live in the ComfyUI Desktop install; FLUX.2 stays on the portable
# child above. Each engine talks to exactly one of the two.
COMFY_DESKTOP_PORT = 8189
COMFY_DESKTOP_ADDRESS = f"{COMFY_HOST}:{COMFY_DESKTOP_PORT}"

# --- shared workflows -----------------------------------------------------
WORKFLOW_FILE = PACKAGE_DIR / "workflows" / "workflow_api_img2img.json"
REFINE_WORKFLOW_FILE = PACKAGE_DIR / "workflows" / "workflow_api_refine.json"

# Workflow node ids, shared by both templates (see workflows/*.json).
NODE_MAIN = "76"            # LoadImage: the page, or the MCV2 draft when refining
NODE_REF = "81"             # LoadImage: the page, as the refine run's only reference
NODE_PROMPT = "92:74"
NODE_STEPS = "92:62"
NODE_SIGMA_SPLIT = "92:87"  # SplitSigmas: a refine run keeps the schedule's 5-step tail
NODE_CFG = "92:63"
NODE_UNET = "92:70"
NODE_CLIP = "92:71"
NODE_KV_CACHE = "92:88"
NODE_SAMPLER = "92:64"      # SamplerCustomAdvanced (consumes SplitSigmas low sigmas)

# --- native reference conditioning (opt-in; nodes injected at queue time) ---
# Both chains mirror the original MCT2 graph: LoadImage -> scale -> VAEEncode
# -> ReferenceLatent on each branch, chained after the template's own RLs.
PLAIN_REF_NODES = {"image": "81", "scale": "92:85", "encode": "92:84:78",
                   "rl_pos": "92:84:77", "rl_neg": "92:84:76"}
REFINE_REF_NODES = {"image": "82", "scale": "92:89", "encode": "92:89:78",
                    "rl_pos": "92:89:77", "rl_neg": "92:89:76"}

# --- pipeline_v2 (experimental; availability gated on baseline approval) ---
NODE_MANUAL_SIGMAS = "92:90"  # ManualSigmas: only in the v2 refine template variant
V2_REFINE_WORKFLOW_FILE = PACKAGE_DIR / "workflows" / "workflow_api_refine_v2.json"

# --- FLUX.2 Klein checkpoints (ComfyUI model dirs) -----------------------
F2_ENGINES = {
    "fp8": "flux-2-klein-4b-fp8.safetensors",
    "nvfp4": "flux-2-klein-4b-nvfp4.safetensors",
}
F2_ENCODERS = {
    "fp4": "qwen_3_4b_fp4_flux2.safetensors",
    "bf16": "qwen_3_4b.safetensors",
}

# MCT2's no-ref prompt, byte-exact. Reference art steers colour through the
# generated palette prompt (engines/cover_palette.py), not through this text.
PROMPT_DEFAULT = "colour, high-quality, high-definition, high-resolution, accuracy, consistency"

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
