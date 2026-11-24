"""Generation engines — the ONE implementation per model.

Importing any engine module makes the vendored ColorComic clone importable
(`core.*`, `models.schemas`, `vendor.*`): the clone is kept byte-identical
upstream code, so its absolute imports must resolve from its own root.
"""
import sys

from config import COLORCOMIC_DIR

if str(COLORCOMIC_DIR) not in sys.path:
    sys.path.insert(0, str(COLORCOMIC_DIR))
