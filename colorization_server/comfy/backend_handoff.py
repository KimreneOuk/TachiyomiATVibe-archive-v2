"""Coordinate cache handoff between Studio's ComfyUI backends."""
from collections.abc import Callable

from comfy.client import ComfyError, ComfyUIClient


class ComfyBackendHandoff:
    def __init__(self, exec_lock, backends: dict[str, tuple[ComfyUIClient, Callable[[], None]]]):
        self._exec_lock = exec_lock
        self._backends = backends
        self._active: str | None = None

    def run(self, name: str, inference: Callable, *args, **kwargs):
        with self._exec_lock:
            current = self._active
            target, _ = self._backends[name]
            if current is not None and current != name:
                source, release = self._backends[current]
                if source.server_address != target.server_address:
                    try:
                        target.require_idle_queue()
                        release()
                        source.require_idle_queue()
                    except ComfyError as exc:
                        raise ComfyError(f"Cannot switch ComfyUI from {source.server_address} "
                                         f"to {target.server_address}: {exc}") from exc
                    print(f"[comfy] native cache release accepted by {source.server_address} "
                          f"before switching to {target.server_address}", flush=True)
            # A failed inference can still leave weights cached on its backend.
            self._active = name
            return inference(*args, **kwargs)
