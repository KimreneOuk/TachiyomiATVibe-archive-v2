"""ComfyUI process supervisor: start the portable engine as a child, adopt one
that is already running, restart it if it dies.

The service holds no weights itself; everything GPU lives in this child, so
the launcher story is one command whether or not ComfyUI is already up.
"""
import subprocess
import threading
import time

from config import COMFY_ADDRESS, COMFY_MAIN, COMFY_PORT, COMFY_PYTHON
from comfy.client import ComfyUIClient

HEALTH_TIMEOUT_SECS = 240.0  # first cold start compiles custom nodes; be patient
RESTART_DELAY_SECS = 5.0
MAX_RESTARTS = 3


class ComfyUISupervisor:
    def __init__(self, client: ComfyUIClient):
        self._client = client
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._restarts = 0
        self._monitor: threading.Thread | None = None

    def ensure_running(self) -> str:
        """Start (or adopt) ComfyUI and return what happened; blocks until healthy."""
        with self._lock:
            if self._client.is_healthy(timeout=3):
                return "already-running"
            self._spawn_locked()
            if self._wait_healthy():
                self._start_monitor()
                return "started"
            self._stop_child()
            raise RuntimeError(
                f"ComfyUI did not become healthy at http://{COMFY_ADDRESS} within "
                f"{int(HEALTH_TIMEOUT_SECS)}s — check its console output")

    def _spawn_locked(self) -> None:
        cmd = [str(COMFY_PYTHON), str(COMFY_MAIN),
               "--port", str(COMFY_PORT), "--listen", "127.0.0.1"]
        self._proc = subprocess.Popen(
            cmd, cwd=str(COMFY_MAIN.parent.parent),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _wait_healthy(self) -> bool:
        deadline = time.time() + HEALTH_TIMEOUT_SECS
        while time.time() < deadline:
            if self._client.is_healthy(timeout=3):
                return True
            time.sleep(1.0)
        return False

    def _start_monitor(self) -> None:
        if self._monitor is not None and self._monitor.is_alive():
            return

        def _watch():
            while True:
                proc = self._proc
                if proc is None:
                    return
                code = proc.wait()
                print(f"[comfy-supervisor] ComfyUI exited (code {code})", flush=True)
                if self._restarts >= MAX_RESTARTS:
                    print("[comfy-supervisor] restart budget exhausted; "
                          "leaving ComfyUI down", flush=True)
                    return
                time.sleep(RESTART_DELAY_SECS)
                with self._lock:
                    self._restarts += 1
                    print(f"[comfy-supervisor] restarting ComfyUI "
                          f"(attempt {self._restarts}/{MAX_RESTARTS})", flush=True)
                    self._spawn_locked()

        self._monitor = threading.Thread(target=_watch, daemon=True, name="comfy-supervisor")
        self._monitor.start()

    def _stop_child(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def stop(self) -> None:
        with self._lock:
            self._stop_child()
