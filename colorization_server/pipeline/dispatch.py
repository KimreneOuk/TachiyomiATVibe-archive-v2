"""Load-bearing pipeline dispatch: every flux run resolves its callable here.

The pipeline registry is not a validation sidecar — the only path from a
flux job to an engine callable runs through PipelineDispatcher.run (the
engines-dict entry and the studio surface both point at it). Unknown or
unavailable pipeline ids are rejected explicitly, never silently routed to
legacy_v0. Non-FLUX engines keep dispatching through the EngineRegistry and
never touch this seam.
"""
from pipeline.artifacts import PIPELINE_LEGACY_V0, PipelineSpec, get_pipeline


class PipelineUnavailable(RuntimeError):
    """Requested pipeline is unknown or not available in this build."""


class PipelineDispatcher:
    def __init__(self):
        self._runners: dict[str, callable] = {}

    def register(self, pipeline_id: str, runner: callable) -> None:
        """Wire a shipped pipeline to its run callable (build-time only).

        Registering an id the registry marks unavailable is a config bug."""
        spec = get_pipeline(pipeline_id)
        if not spec.available:
            raise ValueError(f"cannot register a runner for unavailable pipeline '{pipeline_id}'")
        self._runners[pipeline_id] = runner

    def resolve(self, pipeline_id: str) -> tuple[PipelineSpec, callable]:
        try:
            spec = get_pipeline(pipeline_id)
        except KeyError as exc:  # uniform caller handling: unknown ≡ unavailable
            raise PipelineUnavailable(str(exc)) from exc
        if not spec.available:
            raise PipelineUnavailable(
                f"pipeline '{pipeline_id}' unavailable: {spec.unavailable_reason or 'not available'}")
        runner = self._runners.get(pipeline_id)
        if runner is None:
            raise PipelineUnavailable(
                f"pipeline '{pipeline_id}' is available but has no registered runner")
        return spec, runner

    def run(self, image_bytes: bytes, params, progress, refs=None) -> tuple[dict, bytes]:
        """Engine-entry shape: params select the pipeline, the registry picks
        the callable. Params without a pipeline field mean legacy_v0."""
        _, runner = self.resolve(getattr(params, "pipeline", PIPELINE_LEGACY_V0))
        return runner(image_bytes, params, progress, refs=refs)
