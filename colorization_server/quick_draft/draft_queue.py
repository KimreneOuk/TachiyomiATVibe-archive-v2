"""Drafts queued pages one at a time with plain MCV2, and moves the model off the GPU when idle."""
import threading
import time

from quick_draft.config import DENOISE_SIGMA, IDLE_PARK_SECS, INFER_SIZE


class PlainMcv2Draft:
    """The server's plain MCV2 engine behind the three things the queue needs."""

    def __init__(self):
        from engines.mcv2_official import Mcv2OfficialService  # lazy: torch and model code load here
        self._service = Mcv2OfficialService()

    @property
    def need_bytes(self) -> int:
        from engines.mcv2_enhanced import VRAM_NEED_BYTES
        return VRAM_NEED_BYTES

    def draft(self, image_bytes: bytes) -> tuple[dict, bytes]:
        from engines.mcv2_official import Mcv2OfficialParams
        return self._service.run(image_bytes, Mcv2OfficialParams(INFER_SIZE, DENOISE_SIGMA),
                                 lambda *_: None)

    def park(self, device: str) -> None:
        self._service.park(device)


def _gpu_has_room(need_bytes: int) -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    return free >= need_bytes


class DraftQueue:
    """One worker thread. The model loads on first use; it returns to the GPU whenever
    there is room and parks on the CPU after ``IDLE_PARK_SECS`` without work."""

    def __init__(self, store, drafter_factory=PlainMcv2Draft, gpu_has_room=_gpu_has_room):
        self._store = store
        self._factory = drafter_factory
        self._has_room = gpu_has_room
        self._drafter = None
        self._device = ""              # "", then "cuda" or "cpu" once the model has run
        self._parked = False
        self._wake = threading.Event()
        self._stop = threading.Event()

    def status(self) -> dict:
        return {"loaded": self._drafter is not None, "device": self._device, "parked": self._parked}

    def start(self) -> None:
        threading.Thread(target=self._loop, name="quick-draft", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def wake(self) -> None:
        self._wake.set()

    def _loop(self) -> None:
        idle_since = time.monotonic()
        while not self._stop.is_set():
            item = self._store.next_queued()
            if item is None:
                if self._park_due(idle_since):
                    self._drafter.park("cpu")
                    self._parked, self._device = True, "cpu"
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            idle_since = time.monotonic()
            self._draft(item)

    def _park_due(self, idle_since: float) -> bool:
        return (self._drafter is not None and not self._parked and self._device == "cuda"
                and time.monotonic() - idle_since >= IDLE_PARK_SECS)

    def _ensure_ready(self) -> None:
        if self._drafter is None:
            self._drafter = self._factory()
        elif self._device == "cpu" and self._has_room(self._drafter.need_bytes):
            self._drafter.park("cuda")
            self._parked, self._device = False, "cuda"

    def _draft(self, item) -> None:
        try:
            self._ensure_ready()
            meta, png = self._drafter.draft(item.src_bytes)
        except Exception as exc:
            self._store.fail(item, f"{type(exc).__name__}: {exc}")
            return
        self._device = "cpu" if str(meta.get("device", "")).startswith("cpu") else "cuda"
        self._store.finish(item, png, meta)
