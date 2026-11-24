"""Shared test plumbing: package import path + synthetic page bytes."""
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))


def make_png(color=(200, 120, 90), size=(64, 64), mode="RGB") -> bytes:
    buf = BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return buf.getvalue()
