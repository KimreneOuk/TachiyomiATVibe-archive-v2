"""Typed pipeline registry + run-artifact capture (Phase 1: legacy_v0, Phase 2: pipeline_v1 experimental).

RunArtifacts records, per run, the exact bytes a stage produced (verbatim
writes, no re-encode), honest wall times for stages this process observes,
and the actual generation seed. Roadmap stages that were not captured are
listed under "unavailable" with a reason — never silently omitted, never
invented. Capture is strictly additive: sinks write extra files plus one
meta["artifacts"] manifest; the delivered image bytes are untouched.

The sink is call-local: run() creates it per invocation, so concurrent
runs (studio bypasses JobStore; serialization is enforced at dispatcher
registration) can never share capture state.
"""
import uuid
from dataclasses import dataclass, field
from pathlib import Path

PIPELINE_LEGACY_V0 = "legacy_v0"
PIPELINE_V1 = "pipeline_v1"
PIPELINE_V2 = "pipeline_v2"

# Stage identifiers (the capture contract; benchmark consumers key on these).
STAGE_INPUT_PAGE = "input_page"      # the page exactly as received, pre-anything
STAGE_FLUX_RAW = "flux_raw"          # exact bytes fetched from ComfyUI, pre-restore
STAGE_MCV2_RAW = "mcv2_raw"          # MCV2 draft output (labels: mcv2_draft / mcv2enh_draft)
STAGE_MCV2_PREPARED = "mcv2_prepared"  # chroma-prepped refine input (label: refine_input)
STAGE_MASKS = "masks"                # MCV2 hard masks — unavailable, see flux2_klein
STAGE_FINAL = "final"                # the delivered result PNG

# Legacy UI stage labels -> canonical stage ids (the UI keeps its labels;
# the manifest carries both via the "label" field).
DRAFT_STAGE_IDS = {
    "mcv2_draft": STAGE_MCV2_RAW,
    "mcv2enh_draft": STAGE_MCV2_RAW,
    "refine_input": STAGE_MCV2_PREPARED,
}


# ---- forward-compatible pipeline schemas -----------------------------------
# Frozen interchange shapes for planned stages. Phase 1 has no producers for
# these; they exist so benchmark and pipeline-v1+ code target one typed shape.

@dataclass
class PanelBox:
    x: int
    y: int
    width: int
    height: int


@dataclass
class PageAnalysis:
    """Panel geometry + page metrics as produced by a page-analysis stage."""
    page_w: int
    page_h: int
    panels: list[PanelBox] = field(default_factory=list)
    detector: str = ""

    def to_dict(self) -> dict:
        return {
            "page_w": self.page_w, "page_h": self.page_h, "detector": self.detector,
            "panels": [vars(b) for b in self.panels],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PageAnalysis":
        return cls(page_w=d["page_w"], page_h=d["page_h"], detector=d.get("detector", ""),
                   panels=[PanelBox(**b) for b in d.get("panels", [])])


@dataclass
class HintDot:
    x: float                      # page-normalized
    y: float
    rgb: tuple[int, int, int]
    patch: int                    # patch side, in model-grid pixels
    label: str | None = None


@dataclass
class HintSet:
    """Normalized hint dots steering generation (CLIP/palette derived)."""
    page_w: int
    page_h: int
    points: list[HintDot] = field(default_factory=list)
    source: str = ""              # e.g. "clip", "palette"

    def to_dict(self) -> dict:
        return {
            "page_w": self.page_w, "page_h": self.page_h, "source": self.source,
            "points": [{"x": p.x, "y": p.y, "rgb": list(p.rgb),
                        "patch": p.patch, "label": p.label} for p in self.points],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HintSet":
        return cls(page_w=d["page_w"], page_h=d["page_h"], source=d.get("source", ""),
                   points=[HintDot(x=p["x"], y=p["y"], rgb=tuple(p["rgb"]),
                                   patch=p["patch"], label=p.get("label"))
                           for p in d.get("points", [])])


@dataclass
class CharacterSwatch:
    rgb: tuple[int, int, int]
    hex: str
    weight: float
    label: str = ""


@dataclass
class CharacterProfile:
    name: str
    swatches: list[CharacterSwatch] = field(default_factory=list)
    refs: int = 0                 # how many reference pages contributed


@dataclass
class CharacterBank:
    """Per-scope character colour memory for identity-consistent colorization."""
    scope: str                    # chapter / series key
    characters: list[CharacterProfile] = field(default_factory=list)

    def to_dict(self) -> dict:
        def swatch(s: CharacterSwatch) -> dict:
            return {"rgb": list(s.rgb), "hex": s.hex, "weight": s.weight, "label": s.label}

        return {"scope": self.scope,
                "characters": [{"name": c.name, "refs": c.refs,
                                "swatches": [swatch(s) for s in c.swatches]}
                               for c in self.characters]}

    @classmethod
    def from_dict(cls, d: dict) -> "CharacterBank":
        chars = []
        for c in d.get("characters", []):
            chars.append(CharacterProfile(
                name=c["name"], refs=c.get("refs", 0),
                swatches=[CharacterSwatch(rgb=tuple(s["rgb"]), hex=s["hex"],
                                          weight=s["weight"], label=s.get("label", ""))
                          for s in c.get("swatches", [])]))
        return cls(scope=d["scope"], characters=chars)


@dataclass
class PipelineConfig:
    """Generation settings of one pipeline revision. legacy_v0 carries the
    shipped defaults verbatim — do not drift these."""
    engine: str = "nvfp4"
    encoder: str = "fp4"
    prompt: str = ("colour, high-quality, high-definition, "
                   "high-resolution, accuracy, consistency")
    steps: int = 2
    megapixels: float = 1.0
    cfg: float = 1.0
    seed_policy: str = "random"   # "random" | "pinned"
    kv_cache: bool = False

    def to_dict(self) -> dict:
        return vars(self).copy()


# ---- pipeline registry ------------------------------------------------------

@dataclass(frozen=True)
class PipelineSpec:
    id: str
    available: bool
    summary: str
    unavailable_reason: str = ""
    config: PipelineConfig | None = None
    name: str = ""                # short display label (Studio UI)
    stage_differences: str = ""   # user-described intent; empty when nothing to claim
    experimental: bool = False


LEGACY_V0 = PipelineSpec(
    id=PIPELINE_LEGACY_V0,
    available=True,
    summary=("Shipped FLUX.2 Klein pipeline: palette/chapter refs, optional MCV2 "
             "draft refine, ComfyUI generation, restore_native_ink, optional "
             "panel stitch. Settings preserved exactly."),
    name="Legacy (shipped FLUX.2 Klein)",
    config=PipelineConfig(),
)

# Pipeline ids and one-line intents are the user's explicit descriptions.
_V1_SUMMARY = "Clean post-processing pipeline."
_V2_SUMMARY = "Decoupled FLUX pipeline."
_V3_SUMMARY = "MAGIv2 cast pipeline."
_NOT_IMPLEMENTED = "not implemented in this build"


def _planned(user_intent: str) -> str:
    # Review correction: never imply fallback. Selection is rejected, full
    # stop — nothing runs until an available pipeline is chosen explicitly.
    return (f"User-described intent: {user_intent}. Not implemented in this "
            "build — selecting it is rejected; no pipeline runs until an "
            "available one is selected.")


V1 = PipelineSpec(
    id=PIPELINE_V1,
    available=True,
    experimental=True,
    summary=_V1_SUMMARY,
    unavailable_reason="",
    config=PipelineConfig(),
    name="Clean post",
    stage_differences=(
        "Experimental Stage 6 isolation adapter: preserves legacy_v0 draft, "
        "FLUX pass, and refine-only restoration scope without mutating vendored "
        "globals. Named restoration variants are selectable per run "
        "(restoration_variant): unset delivers the fetched FLUX bytes verbatim "
        "(raw_flux — the user-directed fidelity default, never undo what flux "
        "did); the shipped parity profile stays selectable for comparisons. "
        "No quality claims are attached to any variant; the default is a "
        "delivery policy, not a quality ranking."
    ),
)
V2 = PipelineSpec(
    id=PIPELINE_V2,
    available=False,
    experimental=True,
    summary=_V2_SUMMARY,
    unavailable_reason=("implemented in this build; experimental — availability "
                        "gated on baseline approval (no unmeasured defaults)"),
    name="Decoupled FLUX",
    stage_differences=(
        "User-described intent: Decoupled FLUX pipeline. Implemented in this "
        "build as an experimental refine sampler: exact 1-4 model evaluations "
        "in every strength mode (native walk, native_grid backbone tail, "
        "off-grid rescaled sigma — labeled per run), with start sigma and "
        "draft weight reported as run facts rather than promised controls. "
        "Selecting it is rejected; availability is gated on baseline approval, "
        "and no pipeline runs until an available one is selected. legacy_v0 "
        "and pipeline_v1 are untouched."
    ),
)
V3 = PipelineSpec(id="pipeline_v3", available=False, summary=_V3_SUMMARY,
                  unavailable_reason=_NOT_IMPLEMENTED, name="MAGIv2 cast",
                  stage_differences=_planned("MAGIv2 cast pipeline"))

PIPELINE_REGISTRY = {s.id: s for s in (LEGACY_V0, V1, V2, V3)}


def get_pipeline(pipeline_id: str) -> PipelineSpec:
    spec = PIPELINE_REGISTRY.get(pipeline_id)
    if spec is None:
        raise KeyError(f"unknown pipeline '{pipeline_id}'; known: {sorted(PIPELINE_REGISTRY)}")
    return spec


def _restoration_variants_block() -> dict:
    """v1 restoration variant catalog, computed from the clean_post catalog —
    the served list the UI mirrors (never a hardcoded duplicate). Status is
    factual only: exactly one "default" (the delivery default), everything
    else "experimental" (selectable, not promoted); no quality claims."""
    from dataclasses import fields as dc_fields

    from pipeline.clean_post import (RESTORATION_VARIANTS, RestorationConfig,
                                     SHIPPED_CONFIG, V1_DEFAULT_CONFIG)

    axes = [f.name for f in dc_fields(RestorationConfig)]
    default_key = next(k for k, v in RESTORATION_VARIANTS.items()
                       if v is V1_DEFAULT_CONFIG)
    variants = []
    for key in sorted(RESTORATION_VARIANTS):
        cfg = RESTORATION_VARIANTS[key]
        changes = {a: getattr(cfg, a) for a in axes
                   if getattr(cfg, a) != getattr(SHIPPED_CONFIG, a)}
        variants.append({"key": key,
                         "status": "default" if key == default_key else "experimental",
                         "changes": changes})
    return {"default": default_key, "variants": variants}


def pipelines_catalog() -> list[dict]:
    """Catalog projection for the phone capabilities and bench engines routes
    (one registry, one projection — Studio UI consumes the same fields)."""
    from pipeline.capabilities import advertised_sampling_capabilities

    out = []
    for s in PIPELINE_REGISTRY.values():
        entry = {"id": s.id, "name": s.name, "available": s.available,
                 "experimental": s.experimental,
                 "summary": s.summary, "unavailable_reason": s.unavailable_reason,
                 "stage_differences": s.stage_differences}
        if s.id == "pipeline_v2":
            entry["sampling_capabilities"] = advertised_sampling_capabilities()
        if s.id == "pipeline_v1":
            entry["restoration_variants"] = _restoration_variants_block()
        out.append(entry)
    return out


# ---- per-run artifact sink ---------------------------------------------------

class RunArtifacts:
    """Captures one run's stage artifacts into runs/ (flat names) and renders
    the meta["artifacts"] manifest.

    Capture failures are recorded as entries with "capture_error" and never
    raised — an instrumentation problem must not fail a legacy generation.
    """

    def __init__(self, runs_dir: Path, pipeline: str = PIPELINE_LEGACY_V0,
                 run_id: str | None = None):
        self._runs_dir = Path(runs_dir)
        self._pipeline = pipeline
        self._run_id = run_id or uuid.uuid4().hex[:8]
        self._page_mode = "full"
        self._seeds: list[int] = []
        self._entries: list[dict] = []
        self._unavailable: dict[str, str] = {}
        self._timings: dict[str, float] = {}

    @property
    def run_id(self) -> str:
        return self._run_id

    def set_page_mode(self, mode: str) -> None:
        if mode not in ("full", "panel"):
            raise ValueError(f"page_mode must be 'full' or 'panel', got '{mode}'")
        self._page_mode = mode

    # -- exact-byte capture ---------------------------------------------------

    def capture_input_page(self, png_bytes: bytes) -> None:
        """Capture the page exactly as received — closes the provenance chain
        (benchmark scan_path is cross-checkable via the input sha256)."""
        self._write(STAGE_INPUT_PAGE, png_bytes)

    def capture_flux_raw(self, png_bytes: bytes) -> None:
        """Capture the exact bytes a generation returned. Full-page passes get
        "flux_raw"; panel passes get "flux_raw_panel_<n>" — a panel run has no
        full-page raw and none is fabricated."""
        if self._page_mode == "full":
            stage = STAGE_FLUX_RAW
        else:
            seen = sum(1 for e in self._entries if e["stage"].startswith(f"{STAGE_FLUX_RAW}_panel_"))
            stage = f"{STAGE_FLUX_RAW}_panel_{seen + 1}"
        self._write(stage, png_bytes)

    def _write(self, stage: str, png_bytes: bytes) -> None:
        name = f"{stage}_{self._run_id}.png"
        try:
            self._runs_dir.mkdir(parents=True, exist_ok=True)
            (self._runs_dir / name).write_bytes(png_bytes)  # verbatim, no re-encode
        except OSError as exc:
            self._entries.append({"stage": stage, "capture_error": str(exc)})
            return
        self._entries.append({"stage": stage, "url": f"/runs/{name}",
                              "path": str(self._runs_dir / name), "bytes": len(png_bytes)})

    def register_existing(self, stage: str, url: str, label: str | None = None) -> None:
        """Register a stage file an earlier pipeline step already wrote on disk
        (draft stages, the final result). Missing files become capture errors."""
        name = url.rsplit("/", 1)[-1] if url else ""
        entry: dict = {"stage": stage}
        if label:
            entry["label"] = label
        if not name:
            entry["capture_error"] = "no url provided"
            self._entries.append(entry)
            return
        path = self._runs_dir / name
        entry["url"] = url
        entry["path"] = str(path)
        try:
            entry["bytes"] = path.stat().st_size
        except OSError as exc:
            entry["capture_error"] = str(exc)
        self._entries.append(entry)

    # -- seed / timings / unavailability ---------------------------------------

    def record_seed(self, seed: int) -> None:
        self._seeds.append(int(seed))

    def add_timing(self, stage: str, secs: float) -> None:
        self._timings[stage] = self._timings.get(stage, 0.0) + float(secs)

    def mark_unavailable(self, stage: str, reason: str) -> None:
        if stage not in self._unavailable:
            self._unavailable[stage] = reason

    # -- manifest ---------------------------------------------------------------

    def manifest(self) -> dict:
        out: dict = {"pipeline": self._pipeline, "run_id": self._run_id,
                     "page_mode": self._page_mode}
        if self._seeds:
            if self._page_mode == "full":
                out["seed"] = self._seeds[0]
            else:
                out["panel_seeds"] = {str(i + 1): s for i, s in enumerate(self._seeds)}
        out["captured"] = list(self._entries)
        if self._unavailable:
            out["unavailable"] = dict(self._unavailable)
        if self._timings:
            out["wall_secs"] = {k: round(v, 2) for k, v in self._timings.items()}
        return out
