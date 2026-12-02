"""Engine lifecycle registry: residency, health, unload, park/swap.

One queue-feeder owns the exec lock; everything with weights (engines and
aux services like the depth shader) registers here so health reporting and
the idle sweeper have a single place to look. Proxy engines (FLUX.2 whose
weights live in the ComfyUI child) are never swept — freeing them here
would wipe ComfyUI's whole warm cache; the park/swap discipline hands the
GPU to whoever just ran instead.
"""
import threading
import time

IDLE_UNLOAD_SECS = 900.0  # auto-unload engines idle longer than this


class EngineRegistry:
    def __init__(self, engines: dict, aux: dict | None = None):
        self._engines = engines  # name -> {"run","parse","rebuild","resident","estimate_mb","unload"?,...}
        self._aux = aux or {}    # non-job lifecycle services, same key shape
        self._last_used: dict[str, float] = {}
        self._exec_lock = threading.RLock()
        self._busy = False
        threading.Thread(target=self._idle_sweeper, daemon=True, name="idle-unload").start()

    @property
    def exec_lock(self) -> threading.RLock:
        return self._exec_lock

    def set_busy(self, busy: bool) -> None:
        self._busy = busy

    @property
    def busy(self) -> bool:
        return self._busy

    def touch(self, name: str) -> None:
        self._last_used[name] = time.time()

    def _lifecycle(self) -> dict:
        return {**self._engines, **self._aux}

    def engines_health(self) -> dict:
        out = {}
        now = time.time()
        for name, engine in self._lifecycle().items():
            entry = {"resident": engine["resident"](), "estimate_mb": engine["estimate_mb"]()}
            if engine is not self._engines.get(name):
                entry["aux"] = True
                entry["parked"] = bool(getattr(engine.get("service"), "_parked", False))
            last = self._last_used.get(name)
            if last is not None:
                entry["idle_secs"] = int(now - last)
            entry["load_secs"] = getattr(engine.get("service"), "last_load_secs", 0.0)
            svc = engine.get("service")
            if callable(getattr(svc, "warm", None)):
                entry["warm"] = svc.warm()
                age = svc.warm_age_secs()
                if age is not None:
                    entry["warm_age_secs"] = int(age)
            out[name] = entry
        return out

    def engine(self, name: str) -> dict | None:
        return self._engines.get(name)

    def aux_service(self, name: str) -> dict | None:
        return self._aux.get(name)

    def run_serialized(self, fn, *args, **kwargs):
        """Run a callable serialized with inference under the exec lock.

        Does not hold the jobs lock, so progress polling and cancellation
        stay responsive."""
        with self._exec_lock:
            return fn(*args, **kwargs)

    def unload_engine(self, name: str) -> dict:
        """Manual unload; refused while any job is queued or running."""
        engine = self._lifecycle().get(name)
        if engine is None:
            raise ValueError(f"unknown engine '{name}'")
        if self._busy:
            raise RuntimeError("jobs are queued or running; unload refused")
        unload = engine.get("unload")
        if unload is None:
            raise ValueError(f"engine '{name}' cannot be unloaded")
        unload()
        self._last_used.pop(name, None)
        return {"unloaded": name}

    def unload_idle(self) -> list[str]:
        done = []
        for name in list(self._lifecycle()):
            try:
                if self._lifecycle()[name]["resident"]():
                    self.unload_engine(name)
                    done.append(name)
            except (ValueError, RuntimeError):
                pass
        return done

    def _idle_sweeper(self):
        while True:
            time.sleep(30)
            self._sweep_once()

    def _sweep_once(self, now: float | None = None) -> list[str]:
        now = time.time() if now is None else now
        if self._busy:
            return []
        unloaded = []
        with self._exec_lock:
            if self._busy:
                return []
            for name, engine in self._lifecycle().items():
                if engine.get("proxy"):
                    continue
                last = self._last_used.get(name)
                idle = (now - last) if last else None
                if engine.get("unload") is not None and idle is not None and idle > IDLE_UNLOAD_SECS:
                    try:
                        engine["unload"]()
                        self._last_used.pop(name, None)
                        unloaded.append(name)
                        print(f"[registry] unloaded idle engine '{name}' "
                              f"(idle {int(idle)}s)", flush=True)
                    except Exception as exc:
                        print(f"[registry] idle unload of '{name}' failed: {exc}", flush=True)
        return unloaded

    def park_proxy_cache(self, finished_model: str) -> None:
        """Free a warm proxy engine's external cache once a different engine
        takes the worker — the swap half of the park/swap discipline."""
        if self._engines.get(finished_model, {}).get("proxy"):
            return
        with self._exec_lock:
            for name, engine in self._engines.items():
                if name == finished_model or not engine.get("proxy"):
                    continue
                svc = engine.get("service")
                if svc is None or not callable(getattr(svc, "warm", None)) or not svc.warm():
                    continue
                try:
                    release = engine.get("unload_idle", engine["unload"])
                    release()
                    print(f"[registry] parked proxy engine '{name}' "
                          f"(cache freed for '{finished_model}')", flush=True)
                except Exception as exc:
                    print(f"[registry] parking proxy '{name}' failed: {exc}", flush=True)

    def park_aux(self, name: str) -> None:
        svc = self._aux.get(name, {}).get("service")
        if svc is not None and svc.resident():
            try:
                svc.park()
            except Exception as exc:
                print(f"[registry] {name} park failed: {exc}", flush=True)
