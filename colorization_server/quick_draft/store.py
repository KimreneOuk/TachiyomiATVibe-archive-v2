"""Session state: the pages added this run and the saturation applied to their drafts."""
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from engines.image_codec import decode_bgr, encode_png_bgr, scale_chroma
from quick_draft.config import DEFAULT_SATURATION, MAX_ITEMS, PREVIEW_LONG_SIDE, THUMB_LONG_SIDE

WEBP = [cv2.IMWRITE_WEBP_QUALITY, 88]


class SessionFull(Exception):
    """The session already holds its maximum number of pages."""


@dataclass
class Item:
    id: str
    name: str
    status: str = "queued"            # queued | running | done | error
    error: str = ""
    seconds: float = 0.0
    width: int = 0
    height: int = 0
    device: str = ""
    saved_path: str = ""
    rev: int = 0                      # bumps when the draft appears; the browser caches by it
    src_bytes: bytes = field(default=b"", repr=False)          # released once drafted
    original: bytes = field(default=b"", repr=False)           # WebP preview of the uploaded page
    draft_png: bytes = field(default=b"", repr=False)          # full size, the model's own colours
    thumb: np.ndarray | None = field(default=None, repr=False)  # small copy of the draft


def _fit(bgr: np.ndarray, long_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return bgr
    return cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _webp(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".webp", bgr, WEBP)
    if not ok:
        raise RuntimeError("webp encode failed")
    return buf.tobytes()


def _tinted(bgr: np.ndarray, saturation: float) -> np.ndarray:
    return bgr if saturation >= 0.999 else scale_chroma(bgr, saturation)


class ItemStore:
    """Owns the session's items. One saturation setting applies to every draft."""

    def __init__(self, saturation: float = DEFAULT_SATURATION, max_items: int = MAX_ITEMS):
        self._items: dict[str, Item] = {}
        self._lock = threading.Lock()
        self._saturation = saturation
        self._max_items = max_items

    @property
    def saturation(self) -> float:
        return self._saturation

    def set_saturation(self, value: float) -> float:
        self._saturation = min(1.0, max(0.0, float(value)))
        return self._saturation

    def __len__(self) -> int:
        return len(self._items)

    def add(self, name: str, data: bytes) -> Item:
        """Decode once up front; a page that cannot be decoded raises ValueError."""
        bgr = decode_bgr(data)
        with self._lock:
            if len(self._items) >= self._max_items:
                raise SessionFull(f"session full: {self._max_items} pages max")
            item = Item(id=uuid.uuid4().hex[:12], name=Path(name).name or "page", src_bytes=data,
                        width=bgr.shape[1], height=bgr.shape[0],
                        original=_webp(_fit(bgr, PREVIEW_LONG_SIDE)))
            self._items[item.id] = item
        return item

    def get(self, item_id: str) -> Item | None:
        return self._items.get(item_id)

    def next_queued(self) -> Item | None:
        """The oldest queued page, marked running so nobody else takes it."""
        with self._lock:
            for item in self._items.values():
                if item.status == "queued":
                    item.status = "running"
                    return item
        return None

    def finish(self, item: Item, png: bytes, meta: dict) -> None:
        draft = decode_bgr(png)
        with self._lock:
            item.draft_png, item.thumb = png, _fit(draft, THUMB_LONG_SIDE).copy()
            item.width, item.height = draft.shape[1], draft.shape[0]
            item.seconds = round(float(meta.get("seconds", 0)), 1)
            item.device = str(meta.get("device", ""))
            item.src_bytes = b""
            item.status, item.rev = "done", item.rev + 1

    def fail(self, item: Item, message: str) -> None:
        with self._lock:
            item.src_bytes = b""
            item.status, item.error = "error", message
            item.rev += 1

    def remove(self, item_id: str) -> bool:
        """False while the page is being drafted."""
        with self._lock:
            item = self._items.get(item_id)
            if item is None or item.status == "running":
                return False
            del self._items[item_id]
            return True

    def clear_finished(self) -> int:
        with self._lock:
            gone = [key for key, item in self._items.items() if item.status in ("done", "error")]
            for key in gone:
                del self._items[key]
        return len(gone)

    def done(self) -> list[Item]:
        with self._lock:
            return [item for item in self._items.values() if item.status == "done"]

    def busy(self) -> bool:
        with self._lock:
            return any(item.status in ("queued", "running") for item in self._items.values())

    def public(self) -> list[dict]:
        with self._lock:
            items = list(self._items.values())
        return [{"id": i.id, "name": i.name, "status": i.status, "error": i.error,
                 "seconds": i.seconds, "width": i.width, "height": i.height, "device": i.device,
                 "savedPath": i.saved_path, "rev": i.rev} for i in items]

    def thumbnail(self, item: Item, saturation: float) -> bytes:
        return _webp(_tinted(item.thumb, saturation))

    def preview(self, item: Item, saturation: float) -> bytes:
        return _webp(_fit(_tinted(decode_bgr(item.draft_png), saturation), PREVIEW_LONG_SIDE))

    def final_png(self, item: Item) -> bytes:
        """The file that gets saved: full size at the session's saturation."""
        if self._saturation >= 0.999:
            return item.draft_png
        return encode_png_bgr(scale_chroma(decode_bgr(item.draft_png), self._saturation))
