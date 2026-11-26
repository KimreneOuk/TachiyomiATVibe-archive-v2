"""Knobs of the quick draft tool. Everything a user may want to change lives here."""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
UI_DIR = PACKAGE_DIR / "ui"
PORT = int(os.getenv("QUICK_DRAFT_PORT", "8761"))

OUTPUT_SUBFOLDER = "quick draft"       # created inside the Windows Downloads folder
DEFAULT_SATURATION = 0.5               # 1.0 = the model's colours untouched
INFER_SIZE, DENOISE_SIGMA = 768, 15    # the fixed quick-draft recipe
IDLE_PARK_SECS = 120                   # model moves off the GPU after this much idle time

MAX_ITEMS = 100                        # pages kept in one session
PREVIEW_LONG_SIDE = 900                # large before/after view
THUMB_LONG_SIDE = 240                  # list thumbnails
