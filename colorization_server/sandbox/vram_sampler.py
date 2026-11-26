"""Separate-process GPU peak sampler with explicit device identity.

FLUX weights live in the ComfyUI child process, so no in-process torch
number may be presented as FLUX VRAM. The only truthful in-harness figure
is device-wide memory sampled by a separate process (nvidia-smi poll).
When nvidia-smi is absent or fails, the report says "unavailable" with the
reason — no substitute estimate is ever invented.

Device identity (review Finding 7): the poll queries nvidia-smi's own
index column and keys every sample by it. With ``gpu_id`` set, ``-i`` is
passed AND the returned index is verified to match — a selected device is
verified, never assumed. Without ``gpu_id``, every listed GPU is sampled
and reported per-index; nothing is silently attributed to "first GPU".

The poll function is injectable so tests never invoke the real binary.
"""
from __future__ import annotations

import subprocess
import threading
import time


def poll_nvidia_smi(gpu_id: int | None = None, command: str = "nvidia-smi",
                    timeout_s: float = 5.0) -> dict[int, tuple[int, int]]:
    """One sample: {gpu_index: (used_mb, total_mb)}.

    With ``gpu_id``, ``-i`` selects the device and the returned index is
    verified against it. Without it, every GPU nvidia-smi lists is
    returned — never silently first-only. Raises on any failure — the
    caller turns that into an explicit 'unavailable'. CSV values may carry
    locale thousands separators ("7,564"), so fields split on nvidia-smi's
    ", " delimiter before the separators are stripped.
    """
    argv = [command, "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits"]
    if gpu_id is not None:
        argv += ["-i", str(gpu_id)]
    out = subprocess.run(argv, capture_output=True, text=True,
                         timeout=timeout_s, check=True)
    result: dict[int, tuple[int, int]] = {}
    for line in out.stdout.strip().splitlines():
        # nvidia-smi separates fields with ", "; values may carry locale
        # thousands separators — strip them after splitting on the field
        # delimiter, never before.
        fields = [f.strip().replace(",", "") for f in line.split(", ")]
        if len(fields) < 3 or not all(f.isdigit() for f in fields[:3]):
            raise ValueError(f"unparseable nvidia-smi output: {out.stdout!r}")
        index, used, total = int(fields[0]), int(fields[1]), int(fields[2])
        if gpu_id is not None and index != gpu_id:
            raise ValueError(
                f"nvidia-smi -i {gpu_id} reported index {index} — "
                "device identity not verifiable")
        result[index] = (used, total)
    if not result:
        raise ValueError(f"nvidia-smi listed no GPUs: {out.stdout!r}")
    return result


class GpuPeakSampler:
    """Polls nvidia-smi from a separate process every ``interval_s`` seconds
    until stopped, keyed by GPU index. ``report()`` is labeled and honest
    about its scope and device selection."""

    def __init__(self, interval_s: float = 0.5, poll_fn=poll_nvidia_smi,
                 gpu_id: int | None = None):
        self._interval_s = interval_s
        self._poll_fn = poll_fn
        self._gpu_id = gpu_id
        # samples: gpu_index -> [{"t", "used_mb", "total_mb"}, ...]
        self._samples: dict[int, list[dict]] = {}
        self._error: str | None = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def gpu_id(self) -> int | None:
        return self._gpu_id

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="gpu-peak-sampler")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval_s * 4)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                polled = (self._poll_fn(gpu_id=self._gpu_id)
                          if (self._gpu_id is not None and self._poll_fn is poll_nvidia_smi)
                          else self._poll_fn())
                ts = time.monotonic()
                with self._lock:
                    for index, (used, total) in polled.items():
                        self._samples.setdefault(index, []).append(
                            {"t": ts, "used_mb": used, "total_mb": total})
                    self._error = None
            except Exception as exc:  # noqa: BLE001 — any failure is 'unavailable'
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self._interval_s)

    def _peak(self, index: int, t0: float | None = None,
              t1: float | None = None) -> int | None:
        with self._lock:
            rows = list(self._samples.get(index, []))
        if t0 is not None or t1 is not None:
            rows = [s for s in rows
                    if (t0 is None or s["t"] >= t0) and (t1 is None or s["t"] <= t1)]
        return max((s["used_mb"] for s in rows), default=None)

    def report(self) -> dict:
        """Labeled result: separate-process per-index peak, or explicit
        'unavailable' with the reason. Never an estimate; never a silent
        first-GPU attribution."""
        with self._lock:
            samples_snap = {idx: list(rows) for idx, rows in self._samples.items()}
            error_snap = self._error
        if error_snap is not None and not samples_snap:
            return {"gpu_peak": "unavailable",
                    "gpu_peak_method": "separate-process nvidia-smi poll",
                    "gpu_peak_reason": error_snap}
        if not samples_snap:
            return {"gpu_peak": "unavailable",
                    "gpu_peak_method": "separate-process nvidia-smi poll",
                    "gpu_peak_reason": "no samples collected"}
        out: dict = {
            "gpu_peak": "measured",
            "gpu_peak_method": "separate-process nvidia-smi poll "
                               "(device-wide per listed GPU, all processes)",
            "gpu_index": self._gpu_id if self._gpu_id is not None else "unselected",
            "scope_note": "device-wide: includes every process on the GPU(s); "
                          "FLUX per-stage VRAM is not attributable from this harness",
        }
        peaks = {}
        for idx in sorted(samples_snap):
            rows = samples_snap[idx]
            peaks[idx] = max((s["used_mb"] for s in rows), default=None)
        out["per_gpu_peak_used_mb"] = peaks
        if self._gpu_id is not None:
            out["gpu_peak_used_mb"] = peaks.get(self._gpu_id)
            out["gpu_total_mb"] = max(
                (s["total_mb"] for s in samples_snap.get(self._gpu_id, [])),
                default=None,
            )
        elif len(peaks) == 1:
            only = next(iter(peaks))
            out["gpu_peak_used_mb"] = peaks[only]
            out["gpu_total_mb"] = max(s["total_mb"] for s in samples_snap[only])
        else:
            # No device selected: the honest top line is the max across all
            # listed GPUs, explicitly labeled as such.
            out["gpu_peak_used_mb"] = max(p for p in peaks.values() if p is not None)
            out["gpu_total_mb"] = max(s["total_mb"]
                                      for rows in samples_snap.values() for s in rows)
            out["scope_note"] = ("no --gpu-index given: peak is the max across all "
                                 "listed GPUs (per-GPU values reported); not "
                                 "attributed to any single device — " + out["scope_note"])
        out["gpu_samples"] = sum(len(rows) for rows in samples_snap.values())
        return out

    def window_peak_mb(self, t0: float, t1: float,
                       gpu_index: int | None = None) -> int | None:
        """Peak used within a monotonic-time window (per-page attribution).
        With no selected/indexed GPU this spans all sampled GPUs and is the
        value the report's scope_note already qualifies."""
        if gpu_index is not None:
            return self._peak(gpu_index, t0, t1)
        with self._lock:
            indices = list(self._samples.keys())
        peaks = [self._peak(idx, t0, t1) for idx in indices]
        peaks = [p for p in peaks if p is not None]
        return max(peaks) if peaks else None
