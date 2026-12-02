"""One ComfyUI HTTP driver for the whole service: upload, queue, poll, fetch.

Merges the two drivers this service replaces (MCT2's comfy_api client with
its retry session, the bench's polling wait with dead-poll detection) into a
single seam. Cancellation is cooperative: every poll cycle calls cancel_check
so a running job aborts between stages, never mid-forward.
"""
import time
import uuid
from collections.abc import Callable
from typing import Any

import requests
from requests.adapters import HTTPAdapter, Retry

from config import COMFY_ADDRESS

POLL_SECS = 1.0
DEAD_POLL_LIMIT = 90  # ~90s of "prompt nowhere" => ComfyUI restarted; fail instead of wedging
RUN_TIMEOUT_SECS = 900


class ComfyError(RuntimeError):
    pass


class ComfyUIClient:
    def __init__(self, server_address: str = COMFY_ADDRESS, client_id: str | None = None):
        self.server_address = server_address
        self.base_url = f"http://{server_address}"
        self.client_id = client_id or uuid.uuid4().hex[:12]
        self.session = requests.Session()
        retries = Retry(total=3, backoff_factor=0.3, status_forcelist=[500, 502, 503, 504])
        self.session.mount("http://", HTTPAdapter(max_retries=retries))

    def is_healthy(self, timeout: float = 5.0) -> bool:
        try:
            return self.session.get(f"{self.base_url}/system_stats", timeout=timeout).ok
        except requests.RequestException:
            return False

    def object_info(self, class_type: str, timeout: float = 10.0) -> dict | None:
        """Node definition for one class ('/object_info/<class>'); None when
        the node or the backend is unavailable — callers fail closed."""
        try:
            resp = self.session.get(f"{self.base_url}/object_info/{class_type}", timeout=timeout)
            if not resp.ok:
                return None
            return resp.json().get(class_type)
        except (requests.RequestException, ValueError):
            return None

    def upload_bytes(self, data: bytes, name_hint: str = "input.png") -> str:
        """Upload raw image bytes; returns the server-side filename."""
        name = f"svc_{self.client_id}_{uuid.uuid4().hex[:6]}_{name_hint}"
        try:
            resp = self.session.post(f"{self.base_url}/upload/image",
                                     files={"image": (name, data)}, timeout=120)
        except requests.RequestException as exc:
            raise ComfyError(f"ComfyUI upload failed: {exc}") from exc
        if not resp.ok:
            raise ComfyError(f"ComfyUI upload failed ({resp.status_code}): {resp.text[:300]}")
        return resp.json()["name"]

    def queue_prompt(self, workflow: dict) -> str:
        try:
            resp = self.session.post(f"{self.base_url}/prompt",
                                     json={"prompt": workflow, "client_id": self.client_id},
                                     timeout=60)
        except requests.RequestException as exc:
            raise ComfyError(f"ComfyUI queue failed: {exc}") from exc
        if not resp.ok:
            raise ComfyError(f"ComfyUI rejected the prompt ({resp.status_code}): {resp.text[:500]}")
        return resp.json()["prompt_id"]

    def wait_for_output(self, prompt_id: str, cancel_check: Callable[[], bool] | None = None,
                        progress: Callable[..., None] | None = None) -> dict:
        """Poll history until the prompt finishes; returns the output image entry.

        cancel_check returning True aborts with ComfyCancelled; ComfyUI going
        away mid-job (restart) is detected via dead polls and raised.
        """
        deadline = time.time() + RUN_TIMEOUT_SECS
        dead_polls = 0
        while time.time() < deadline:
            time.sleep(POLL_SECS)
            if cancel_check is not None and cancel_check():
                self._abort_prompt(prompt_id)
                raise ComfyCancelled("cancelled while sampling")
            if progress is not None:
                try:
                    progress(0, 1, "sampling")
                except Exception:
                    self._abort_prompt(prompt_id)
                    raise
            try:
                hist = self.session.get(f"{self.base_url}/history/{prompt_id}", timeout=10).json()
            except requests.RequestException:
                hist = {}
            entry = hist.get(prompt_id)
            if entry:
                if entry.get("status", {}).get("status_str") == "error":
                    raise ComfyError("ComfyUI reported an error for this prompt")
                for node_out in entry.get("outputs", {}).values():
                    for img in node_out.get("images", []):
                        if img.get("type") == "output":
                            return img
                return self._first_output(entry)
            dead_polls = 0 if (entry is not None or self._in_queue(prompt_id)) else dead_polls + 1
            if dead_polls >= DEAD_POLL_LIMIT:
                raise ComfyError(
                    "ComfyUI no longer has this prompt queued or in history; "
                    "it likely restarted mid-job")
        self._abort_prompt(prompt_id)
        raise ComfyError(f"generation timed out after {RUN_TIMEOUT_SECS}s")

    @staticmethod
    def _first_output(entry: dict) -> dict:
        for node_out in entry.get("outputs", {}).values():
            for img in node_out.get("images", []):
                return img
        raise ComfyError("ComfyUI history has no output images")

    def _in_queue(self, prompt_id: str) -> bool:
        return self._queue_state(prompt_id) != ""

    def _queue_state(self, prompt_id: str) -> str:
        """'running', 'pending', or '' once finished/unknown: abort decisions
        fail closed (a state-fetch error aborts nothing), while dead-poll
        counting keeps treating either queued state as present."""
        try:
            q = self.session.get(f"{self.base_url}/queue", timeout=10).json()
        except requests.RequestException:
            return ""
        for item in q.get("queue_running", []) or []:
            if item and item[1] == prompt_id:
                return "running"
        for item in q.get("queue_pending", []) or []:
            if item and item[1] == prompt_id:
                return "pending"
        return ""

    def fetch_image(self, img: dict) -> bytes:
        try:
            resp = self.session.get(f"{self.base_url}/view", params={
                "filename": img["filename"],
                "subfolder": img.get("subfolder", ""),
                "type": img.get("type", "output"),
            }, timeout=120)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            raise ComfyError(f"ComfyUI download failed: {exc}") from exc

    def interrupt(self, timeout: float = 15.0) -> bool:
        try:
            return self.session.post(f"{self.base_url}/interrupt", timeout=timeout).ok
        except requests.RequestException:
            return False

    def delete_queued(self, prompt_id: str, timeout: float = 15.0) -> bool:
        """Targeted removal of a PENDING prompt (POST /queue delete); a prompt
        that started running in the meantime is untouched server-side, so a
        lost race degrades to a no-op, never to a cross-prompt kill."""
        try:
            return self.session.post(f"{self.base_url}/queue",
                                     json={"delete": [prompt_id]},
                                     timeout=timeout).ok
        except requests.RequestException:
            return False

    def _abort_prompt(self, prompt_id: str) -> None:
        """Stop a waiter-less prompt without touching another job's: /interrupt
        only while OUR prompt holds the running slot, targeted /queue delete while
        pending behind another, no-op once finished."""
        state = self._queue_state(prompt_id)
        if state == "running":
            self.interrupt()
        elif state == "pending":
            self.delete_queued(prompt_id)

    def require_idle_queue(self, timeout: float = 3.0) -> None:
        """Require a successful snapshot with no running or pending prompts."""
        try:
            response = self.session.get(f"{self.base_url}/queue", timeout=timeout)
            response.raise_for_status()
            queue = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ComfyError(f"Cannot verify ComfyUI queue at {self.server_address}") from exc
        if not isinstance(queue, dict) or not all(
            isinstance(queue.get(key), list) for key in ("queue_running", "queue_pending")
        ):
            raise ComfyError(f"Invalid ComfyUI queue state at {self.server_address}")
        if queue["queue_running"] or queue["queue_pending"]:
            raise ComfyError(f"ComfyUI at {self.server_address} has running or queued work")

    def _request_free(self, timeout: float) -> None:
        response = self.session.post(f"{self.base_url}/free",
                                     json={"unload_models": True, "free_memory": True},
                                     timeout=timeout)
        response.raise_for_status()

    def free_idle_memory(self, timeout: float = 3.0) -> None:
        """Ask the idle ComfyUI worker to unload models and release its cache."""
        self.require_idle_queue(timeout)
        try:
            self._request_free(timeout)
        except requests.RequestException as exc:
            raise ComfyError(f"ComfyUI at {self.server_address} did not accept the memory release") from exc

    def free_memory(self, timeout: float = 10.0) -> None:
        """Ask ComfyUI to unload models and free its cache (best-effort)."""
        try:
            self._request_free(timeout)
        except requests.RequestException:
            pass


class ComfyCancelled(Exception):
    """Raised at a poll boundary when cancel_check fired."""
