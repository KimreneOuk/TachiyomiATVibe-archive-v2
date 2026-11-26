"""One job store for every surface: queue, worker, dedupe, ack, retention.

Merges the bench registry's single-worker execution discipline (cooperative
cancel at progress boundaries, depth seam, park/swap) with the gateway's
phone-facing semantics (content-hash + client_job_id dedupe, bounded queue,
until-ack retention with tombstones, result deletion). The depth shading
seam runs after engine inference for jobs that asked for it — the composite
is untouched otherwise.
"""
import hashlib
import queue
import secrets
import threading
import time
import uuid
from pathlib import Path

from config import QUEUE_MAX, RETENTION_JOBS, RUNS_DIR
from engines.registry import EngineRegistry
from pipeline.artifacts import STAGE_FINAL
from pipeline.run_snapshot import finalize_snapshot, make_snapshot


class JobCancelled(Exception):
    """Raised at a progress boundary when the job was asked to cancel."""


class QueueFull(Exception):
    """In-flight jobs hit the queue bound; the phone offers retry."""


class JobStore:
    def __init__(self, runs_dir: Path = RUNS_DIR, registry: EngineRegistry | None = None,
                 queue_max: int = QUEUE_MAX, retention_jobs: int = RETENTION_JOBS):
        self._runs_dir = runs_dir
        self._registry = registry
        self._queue_max = queue_max
        self._retention = retention_jobs
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, dict] = {}
        self._client_ids: dict[str, str] = {}  # dedupe key -> job id
        self._jobs_lock = threading.RLock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._history: list[dict] = []
        threading.Thread(target=self._worker, daemon=True, name="job-worker").start()

    # ---- submission (gateway semantics folded in) ----

    def submit(self, engine_name: str, image_bytes: bytes, params, fields: dict,
               ref_bytes: list[bytes] | None = None, client_job_id: str = "",
               depth: dict | None = None) -> str:
        """Queue a job. Dedupe: same key + same content/options hash reuses the
        previous job; a reused key with different content creates a new one.

        `fields` feeds the dedupe signature; `depth` is a parsed DepthParams
        dict (route-side type conversion) applied post-inference when enabled."""
        signature = self._signature(image_bytes, fields, ref_bytes)
        dedupe_key = client_job_id or signature
        with self._jobs_lock:
            if self._in_flight() >= self._queue_max:
                raise QueueFull("queue full; poll or retry later")
            prev = self._client_ids.get(dedupe_key)
            prev_rec = self._jobs.get(prev) if prev else None
            if prev_rec is not None and prev_rec["kind"] == "job" \
                    and prev_rec.get("hash") == signature:
                return prev
            job_id = uuid.uuid4().hex[:12]
            record = {
                "kind": "job", "id": job_id, "model": engine_name,
                "status": "queued",
                "params": vars(params) if not isinstance(params, dict) else params,
                "fields": fields, "depth": depth or {}, "hash": signature,
                "client_job_id": dedupe_key,
                "image_bytes": image_bytes, "ref_bytes": ref_bytes,
                "submitted_at": time.time(),
                "progress": {"done": 0, "total": 1, "label": "queued"},
                "error": "", "acked": False,
            }
            self._jobs[job_id] = record
            self._client_ids[dedupe_key] = job_id
            self._evict_locked()
            if not isinstance(params, dict) and hasattr(params, "pipeline"):
                # admission-time snapshot: hashes of the actual bytes + a
                # frozen copy of the submitted settings (flux jobs only —
                # engines without a pipeline id get no invented label)
                record["snapshot"] = make_snapshot(
                    run_id=job_id,
                    pipeline=getattr(params, "pipeline", ""),
                    submitted=record["params"], image_bytes=image_bytes,
                    ref_bytes=ref_bytes)
        if self._registry is not None:
            self._registry.touch(engine_name)
        self._queue.put(job_id)
        return job_id

    @staticmethod
    def _signature(image_bytes: bytes, fields: dict, ref_bytes) -> str:
        hasher = hashlib.sha256(image_bytes)
        for key in sorted(fields):
            hasher.update(f"{key}={fields[key]}".encode())
        for rb in ref_bytes or []:
            hasher.update(rb)
        return hasher.hexdigest()

    def _in_flight(self) -> int:
        return sum(1 for r in self._jobs.values() if r["kind"] == "job"
                   and r["status"] in ("queued", "running"))

    def in_flight(self) -> int:
        with self._jobs_lock:
            return self._in_flight()

    def _evict_locked(self):
        finished = [jid for jid, r in self._jobs.items()
                    if r["kind"] == "job" and r["status"] in ("done", "failed", "cancelled")
                    and not r.get("acked")]
        live_tombs = sum(1 for r in self._jobs.values() if r["kind"] == "tomb")
        over = len(finished) + live_tombs - self._retention
        for jid in finished[:max(0, over)]:
            r = self._jobs.pop(jid)
            self._client_ids.pop(r.get("client_job_id", ""), None)
            self._jobs[jid] = {"kind": "tomb", "state": "evicted"}
        tombs = [jid for jid, r in self._jobs.items() if r["kind"] == "tomb"]
        for jid in tombs[:-self._retention]:
            self._jobs.pop(jid, None)

    # ---- reads ----

    def job(self, job_id: str) -> dict | None:
        with self._jobs_lock:
            record = self._jobs.get(job_id)
            if record is None or record["kind"] != "job":
                return None
            return {k: v for k, v in record.items()
                    if not k.startswith("_") and k not in ("image_bytes", "ref_bytes")}

    def gone_state(self, job_id: str) -> str | None:
        """Why a job id no longer resolves: 'acked' (result removed) or
        'evicted' (retention). None when the id is simply unknown."""
        rec = self._jobs.get(job_id)
        if rec is not None and rec.get("kind") == "tomb":
            return rec.get("state")
        return None

    def result_url(self, job_id: str) -> str:
        """The /runs-relative filename of a finished job's result."""
        record = self._jobs.get(job_id)
        if record is None or record["kind"] != "job":
            return ""
        return (record.get("result") or {}).get("url", "").rsplit("/", 1)[-1]

    def stage_files(self, job_id: str) -> list[str]:
        record = self._jobs.get(job_id)
        if record is None or record["kind"] != "job":
            return []
        return list((record.get("result") or {}).get("stage_files") or [])

    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def queue_max(self) -> int:
        return self._queue_max

    @property
    def retention_jobs(self) -> int:
        return self._retention

    def history(self) -> list[dict]:
        return list(self._history)

    # ---- cancel / ack (gateway semantics) ----

    def cancel(self, job_id: str) -> dict | None:
        """Cooperative cancel. Queued: stops immediately. Running: flags the
        job; the engine aborts at its next progress boundary (truthful — a
        mid-forward cancel waits for the current stage/step to finish)."""
        with self._jobs_lock:
            record = self._jobs.get(job_id)
            if record is None or record["kind"] != "job":
                return None
            status = record["status"]
            if status in ("done", "error"):
                return {"state": status}
            record["cancel_requested"] = True
            prog = record.get("progress") or {}
            record["progress"] = {**prog, "cancel_requested": True}
            if status == "cancelled":
                return {"state": "cancelled"}
            if status == "queued":
                record["status"] = "cancelled"
                record["error"] = "cancelled before start"
                if isinstance(record.get("snapshot"), dict):
                    record["snapshot"] = finalize_snapshot(
                        record["snapshot"], terminal_status="cancelled",
                        error="cancelled before start")
                record["image_bytes"] = None
                record["ref_bytes"] = None
                return {"state": "cancelled"}
            return {"state": "cancelling"}

    def ack(self, job_id: str) -> tuple[dict, dict]:
        """Mark a done job as delivered and delete its result files.

        Returns (response, cleanup) — cleanup names the files to unlink after
        the lock is released."""
        with self._jobs_lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec["kind"] != "job":
                state = rec.get("state") if rec else None
                if state == "acked":
                    return {"acked": True, "deleted": True}, {}
                raise KeyError("unknown or evicted job")
            if rec["status"] not in ("done", "failed", "cancelled"):
                raise PermissionError("job not done; ack after save only")
            if rec.get("acked"):
                return {"acked": True, "deleted": True}, {}
            rec["acked"] = True
            result_files = [self.result_url(job_id)] + self.stage_files(job_id)
            ckey = rec.get("client_job_id", "")
            self._jobs.pop(job_id, None)
            self._client_ids.pop(ckey, None)
            self._jobs[job_id] = {"kind": "tomb", "state": "acked"}
            self._evict_locked()
        return {"acked": True, "deleted": True}, {"files": [f for f in result_files if f]}

    def delete_run_file(self, filename: str) -> bool:
        """Unlink a file under runs/ — basename-validated, no traversal."""
        if not filename:
            return False
        clean = Path(filename).name
        if clean in (".", ".."):
            return False
        runs_resolved = self._runs_dir.resolve()
        target = (runs_resolved / clean).resolve()
        if not target.is_relative_to(runs_resolved) or target == runs_resolved:
            return False
        try:
            existed = target.is_file()
            target.unlink(missing_ok=True)
            return existed
        except OSError:
            return False

    # ---- worker ----

    def _worker(self):
        while True:
            job_id = self._queue.get()
            with self._jobs_lock:
                record = self._jobs.get(job_id)
            if record is None or record["kind"] != "job":
                continue
            if record["status"] == "cancelled":
                record["image_bytes"] = None
                record["ref_bytes"] = None
                continue
            try:
                self._run_job(record)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"

    def _run_job(self, record: dict):
        registry = self._registry
        engine_name = record["model"]
        engine = registry.engine(engine_name)
        params = engine["rebuild"](record["params"])
        errors = params.errors() if hasattr(params, "errors") else []
        if errors:
            raise ValueError("; ".join(errors))
        record["status"] = "running"
        registry.set_busy(True)
        if record.get("cancel_requested"):  # raced: cancelled between pickup and start
            record["status"] = "cancelled"
            record["error"] = "cancelled before start"
            registry.set_busy(False)
            return

        def progress(done, total, label=""):
            if record.get("cancel_requested"):
                raise JobCancelled(f"cancelled at '{label}'")
            record["progress"] = {"done": done, "total": total, "label": label}

        t_pickup = time.time()
        svc = engine.get("service")
        try:
            was_resident = bool(engine["resident"]())
        except Exception:
            was_resident = None
        meta, png_bytes = {}, b""
        try:
            run_kwargs = {"refs": record["ref_bytes"]} if record.get("ref_bytes") else {}
            meta, png_bytes = registry.run_serialized(
                engine["run"], record["image_bytes"], params, progress, **run_kwargs)
            meta["queue_secs"] = round(max(0.0, t_pickup - record.get("submitted_at", t_pickup)), 1)
            if was_resident is False:
                meta["load_secs"] = round(float(getattr(svc, "last_load_secs", 0.0) or 0.0), 1)
            elif was_resident is True:
                meta["load_secs"] = 0.0
            meta, png_bytes = self._apply_depth_seam(record, meta, png_bytes, progress)
        except JobCancelled:
            self._fail(record, "cancelled", "cancelled mid-run")
            return
        except Exception as exc:
            self._fail(record, "error", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            registry.set_busy(False)
            registry.park_aux("depth")
            registry.park_proxy_cache(engine_name)
        if record.get("cancel_requested"):
            # Cancel arrived during the final stages: the result exists but is
            # discarded undelivered, matching the user's ask truthfully.
            self._fail(record, "cancelled", "cancelled after inference (output discarded)")
            return
        record["image_bytes"] = None
        record["ref_bytes"] = None
        try:
            name = f"{engine_name}_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:4]}.png"
            (self._runs_dir / name).write_bytes(png_bytes)
            self._register_final_artifact(meta, name, len(png_bytes), engine_name)
            meta["output_secs"] = 0.0
            meta["wall_secs"] = round(time.time() - record.get("submitted_at", t_pickup), 1)
            if isinstance(record.get("snapshot"), dict):
                record["snapshot"] = finalize_snapshot(
                    record["snapshot"], meta=meta, terminal_status="done",
                    wall_secs=meta.get("wall_secs"))
            entry = {"url": f"/runs/{name}", "model": engine_name, **meta}
            record["status"] = "done"
            record["result"] = entry
            self._history.insert(0, entry)
            del self._history[24:]
        except Exception as exc:
            self._fail(record, "error", f"output write failed: {exc}")
            raise

    def _register_final_artifact(self, meta: dict, filename: str, n_bytes: int,
                                 engine_name: str) -> None:
        """Add the delivered result to a pipeline artifact manifest (final stage).

        Registration only — ack still deletes exactly the result file and
        nothing else, so stage artifacts persist for UI history and
        benchmark comparison (cleanup ownership is a separate decision)."""
        manifest = meta.get("artifacts")
        if not isinstance(manifest, dict):
            return  # engines without a capture manifest keep meta untouched
        manifest.setdefault("captured", []).append({
            "stage": STAGE_FINAL, "label": engine_name, "url": f"/runs/{filename}",
            "path": str(self._runs_dir / filename), "bytes": n_bytes,
        })

    def _apply_depth_seam(self, record: dict, meta: dict, png_bytes: bytes,
                          progress) -> tuple[dict, bytes]:
        """Post-inference depth-to-normal shading for depth-enabled jobs only."""
        import cv2
        import numpy as np

        dp_dict = record.get("depth") or {}
        if not dp_dict.get("enabled"):
            meta["depth"] = "off"
            return meta, png_bytes
        depth_engine = self._registry.aux_service("depth")
        dsvc = depth_engine["service"]
        self._registry.touch("depth")
        shaded_bgr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        src_bgr = cv2.imdecode(np.frombuffer(record["image_bytes"] or b"", np.uint8),
                               cv2.IMREAD_COLOR)  # gating masks derive from the ORIGINAL scan
        passes = {k: bool(dp_dict.get(k, True)) for k in ("ao", "fog", "ink_shadow", "bloom")}
        shaded, note = dsvc.shade(shaded_bgr, float(dp_dict["strength"]),
                                  float(dp_dict["specular"]), str(dp_dict["light"]),
                                  src_bgr=src_bgr, passes=passes)
        if record.get("cancel_requested"):
            raise JobCancelled("cancelled after depth shading (before output)")
        ok, buf = cv2.imencode(".png", shaded)
        if not ok:
            raise RuntimeError("png encode failed after depth shading")
        meta["depth"] = note
        return meta, buf.tobytes()

    def _fail(self, record: dict, status: str, error: str) -> None:
        record["status"] = status
        record["error"] = error
        if isinstance(record.get("snapshot"), dict):
            # failed/cancelled snapshots carry only admission facts — the
            # run's own meta never existed, so no effective/seed is invented
            record["snapshot"] = finalize_snapshot(
                record["snapshot"], terminal_status=status, error=error)
        record["image_bytes"] = None
        record["ref_bytes"] = None


def new_job_id() -> str:
    return secrets.token_hex(6)
