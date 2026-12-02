"""FLUX.2 Klein 4B engine: the page is the only reference image.
Cover art steers colour as a palette and instruction; draft is starting latent.
"""
import json
import random
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

from PIL import Image

from comfy.client import ComfyUIClient
from config import (
    F2_ENCODERS,
    F2_ENGINES,
    NODE_CFG,
    NODE_CLIP,
    NODE_KV_CACHE,
    NODE_MAIN,
    NODE_MANUAL_SIGMAS,
    NODE_PROMPT,
    NODE_REF,
    NODE_SAMPLER,
    NODE_SIGMA_SPLIT,
    NODE_STEPS,
    NODE_UNET,
    PLAIN_REF_NODES,
    PROMPT_DEFAULT,
    REFINE_REF_NODES,
    REFINE_WORKFLOW_FILE,
    RUNS_DIR,
    V2_REFINE_WORKFLOW_FILE,
    WORKFLOW_FILE,
)
from engines.cover_palette import (
    AuthorPaletteStore,
    CoverPalette,
    PALETTE_DOMINANT,
    PALETTE_LEGACY,
)
from engines.draft_chroma import restore_native_ink
from engines.image_codec import decode_bgr, encode_png_bgr
from engines.mcv2_enhanced import STYLES as DRAFT_STYLES
from pipeline.artifacts import (
    DRAFT_STAGE_IDS,
    PIPELINE_LEGACY_V0,
    PIPELINE_V1,
    PIPELINE_V2,
    RunArtifacts,
    STAGE_MASKS,
    get_pipeline,
)
from pipeline.panel_pipeline import NoPanelsDetected, run_panel_pipeline
from pipeline.capabilities import sampling_capabilities
from pipeline.clean_post import get_restoration_config
from pipeline.run_snapshot import canonical_sha256, refs_fingerprint
from pipeline.schedule import seq_len_for_image
from pipeline import v2_sampling

MAX_REFS = 3
CHAPTER_STORE_MAX = 8
DRAFT_SOURCES = ("mcv2official", "mcv2enh")
# The 8-step schedule's last 5 steps, starting at sigma 0.94, where FLUX
# re-decides colour while the draft keeps the parts together.
REFINE_STEPS = 5
REFINE_MAX_MEGAPIXELS = 0.8   # the scan's line art comes back at native size anyway
REFINE_SCHEDULE_STEPS = 8     # starts at step 3 / sigma 0.94 for the 5-step tail


class ChapterRefStore:
    """Per-chapter memory of the last colored page: page N+1 takes its palette from it."""

    def __init__(self, max_chapters: int = CHAPTER_STORE_MAX):
        self._pages: OrderedDict[str, bytes] = OrderedDict()
        self._max = max_chapters

    def last(self, chapter_id: str) -> bytes | None:
        return self._pages.get(chapter_id)

    def put(self, chapter_id: str, png_bytes: bytes) -> None:
        self._pages[chapter_id] = png_bytes
        self._pages.move_to_end(chapter_id)
        while len(self._pages) > self._max:
            self._pages.popitem(last=False)

    def reset(self, chapter_id: str) -> None:
        self._pages.pop(chapter_id, None)


CHAPTER_REFS = ChapterRefStore()


@dataclass
class Flux2KleinParams:
    engine: str = "nvfp4"
    encoder: str = "fp4"
    prompt: str = PROMPT_DEFAULT
    steps: int = 2
    megapixels: float = 1.0
    cfg: float = 1.0
    chapter_id: str = ""
    chain_reset: bool = False
    panel_mode: bool = False
    panel_upscale: bool = False
    draft_refine: bool = False
    draft_source: str = "mcv2enh"
    draft_style: str = "neutral"
    palette_mode: str = PALETTE_LEGACY  # opt-in "dominant" adds MCT2 median-cut swatches
    native_reference: bool = False      # opt-in: explicit refs also condition FLUX as latents
    kv_cache: bool = False
    seed: int | None = None        # pinned noise seed; None = random as shipped
    capture_raw: bool = True       # Phase 1 artifact capture; off = no manifest
    pipeline: str = PIPELINE_LEGACY_V0  # dispatch key; unknown ids reject pre-queue
    # pipeline_v2 sampling (experimental). v2 ships NO defaults: all three are
    # required explicitly, and any of them set on another pipeline is rejected
    # rather than silently ignored.
    evaluations: int | None = None
    strength: str | None = None
    draft_chroma: float | None = None
    # pipeline_v1 Stage 6 restoration (experimental). None/"" = the shipped
    # profile, byte-identical to today; a set value on another pipeline is
    # rejected rather than silently ignored. Resolved through the clean_post
    # variant catalog — the single source of variant names.
    restoration_variant: str | None = None

    def errors(self) -> list[str]:
        bad = []
        if self.engine not in F2_ENGINES:
            bad.append(f"engine must be one of {sorted(F2_ENGINES)}")
        if self.encoder not in F2_ENCODERS:
            bad.append(f"encoder must be one of {sorted(F2_ENCODERS)}")
        if self.draft_source not in DRAFT_SOURCES:
            bad.append(f"draft_source must be one of {DRAFT_SOURCES}")
        if self.draft_style not in DRAFT_STYLES:
            bad.append(f"draft_style must be one of {DRAFT_STYLES}")
        # FLUX.2 Klein is the 4-step distilled checkpoint; more steps is
        # outside the model's design, not a slow-but-fine extra.
        if not 1 <= int(self.steps) <= 4:
            bad.append("steps must be 1-4")
        if not 0.25 <= float(self.megapixels) <= 2.0:
            bad.append("megapixels must be 0.25-2.0")
        if not 0.0 <= float(self.cfg) <= 2.0:
            bad.append("cfg must be 0.0-2.0")
        # pinned seeds live in the shipped random space: random.randint(1, 10^14)
        if self.seed is not None and not 0 <= int(self.seed) <= 10 ** 14:
            bad.append("seed must be within 0..10^14 (shipped random space)")
        try:
            spec = get_pipeline(self.pipeline)
        except KeyError:
            bad.append(f"unknown pipeline '{self.pipeline}'; "
                       "GET /api/bench/engines for the catalog")
        else:
            if not spec.available:
                bad.append(f"pipeline '{self.pipeline}' unavailable: "
                           f"{spec.unavailable_reason or 'not available'}")
        wants_v2 = (self.evaluations, self.strength, self.draft_chroma) != (None, None, None)
        if wants_v2 and self.pipeline != PIPELINE_V2:
            bad.append("evaluations/strength/draft_chroma require "
                       "pipeline 'pipeline_v2'")
        if self.pipeline == PIPELINE_V2:
            # v2 sampling lives on the refine template: the plain pass never
            # applies it, so a plain-pass request would advertise settings it
            # silently drops — rejected, never ignored.
            if not self.draft_refine:
                bad.append("pipeline_v2 sampling applies to the draft-refine "
                           "pass; set draft_refine=true")
            if self.panel_mode:
                bad.append("pipeline_v2 sampling does not support panel mode "
                           "(per-panel schedules are not recorded yet)")
            if any(v is None for v in (self.evaluations, self.strength, self.draft_chroma)):
                bad.append("pipeline_v2 ships no defaults: evaluations, strength "
                           "and draft_chroma must be set explicitly")
            else:
                try:
                    caps = sampling_capabilities()
                    lo, hi = caps["refine_pass_v2"]["evaluations_bounds"]
                    backbone_lo, backbone_hi = caps["refine_pass_v2"]["backbone_bounds"]
                except (RuntimeError, OSError, KeyError) as exc:
                    # Template drift surfaces as a bounded rejection — never a
                    # 500, never a faked capability block.
                    bad.append(f"v2 capability check failed: {exc} — sampling "
                               "templates drifted; fix the templates (no "
                               "fallback is faked)")
                    return bad
                spec = v2_sampling.SamplingSpec(
                    evaluations=int(self.evaluations), strength=str(self.strength),
                    draft_chroma=float(self.draft_chroma))
                bad.extend(v2_sampling.validate(
                    spec, max_evaluations=hi, max_backbone=backbone_hi))
                try:
                    mode, _ = v2_sampling.parse_strength(str(self.strength))
                except ValueError:
                    mode = None  # invalid strength already reported by validate()
                if mode == v2_sampling.STRENGTH_SIGMA and not V2_REFINE_WORKFLOW_FILE.exists():
                    bad.append("sigma strength requires "
                               "workflows/workflow_api_refine_v2.json (missing)")
        wants_restoration = bool((self.restoration_variant or "").strip())
        if wants_restoration and self.pipeline != PIPELINE_V1:
            bad.append("restoration_variant requires pipeline 'pipeline_v1'")
        if self.pipeline == PIPELINE_V1 and wants_restoration:
            try:
                get_restoration_config(self.restoration_variant)
            except (KeyError, ValueError) as exc:
                bad.append(str(exc))
        if self.palette_mode not in (PALETTE_LEGACY, PALETTE_DOMINANT):
            bad.append(f"unknown palette_mode {self.palette_mode!r} "
                       "(expected 'legacy' or 'dominant')")
        if self.native_reference and self.panel_mode:
            bad.append("native_reference does not support panel mode")
        return bad


def _flag(form, name: str) -> bool:
    raw = (form.get(name) or "").strip().lower()
    return raw in ("true", "1", "yes", "on")


def parse_flux2_params(form) -> tuple[Flux2KleinParams, list[str]]:
    def num(name, default, cast):
        raw = (form.get(name) or "").strip()
        if raw == "":
            return default
        try:
            return cast(raw)
        except ValueError:
            return default

    capture_raw = (form.get("f2_capture_raw") or "").strip().lower()
    p = Flux2KleinParams(
        engine=(form.get("f2_engine") or "nvfp4").strip().lower(),
        encoder=(form.get("f2_encoder") or "fp4").strip().lower(),
        prompt=(form.get("f2_prompt") or "").strip() or PROMPT_DEFAULT,
        steps=num("f2_steps", 2, int),
        megapixels=num("f2_megapixels", 1.0, float),
        cfg=num("f2_cfg", 1.0, float),
        chapter_id=(form.get("f2_chapter_id") or "").strip(),
        chain_reset=_flag(form, "f2_chain_reset"),
        panel_mode=_flag(form, "f2_panel_mode"),
        panel_upscale=_flag(form, "f2_panel_upscale"),
        draft_refine=_flag(form, "f2_draft_refine"),
        draft_source=(form.get("f2_draft_source") or "mcv2enh").strip().lower(),
        draft_style=(form.get("f2_draft_style") or "neutral").strip().lower(),
        kv_cache=_flag(form, "f2_kv_cache"),
        seed=num("f2_seed", None, int),
        capture_raw=True if capture_raw == "" else _flag(form, "f2_capture_raw"),
        pipeline=((form.get("f2_pipeline") or "").strip().lower() or PIPELINE_LEGACY_V0),
        evaluations=num("f2_evaluations", None, int),
        strength=(form.get("f2_strength") or "").strip().lower() or None,
        draft_chroma=num("f2_draft_chroma", None, float),
        palette_mode=(form.get("f2_palette_mode") or "").strip().lower() or PALETTE_LEGACY,
        native_reference=_flag(form, "f2_native_reference"),
        restoration_variant=(form.get("f2_restoration_variant") or "").strip().lower() or None,
    )
    return p, p.errors()


def _reference_chain(ids: dict, reference_name: str) -> dict:
    """The original MCT2 reference chain, renumbered per template: LoadImage
    -> scale -> VAEEncode -> ReferenceLatent on both conditioning branches."""
    return {
        ids["image"]: {"class_type": "LoadImage", "inputs": {"image": reference_name}},
        ids["scale"]: {"class_type": "ImageScaleToTotalPixels",
                       "inputs": {"upscale_method": "bicubic", "megapixels": 1.0,
                                  "resolution_steps": 1, "image": [ids["image"], 0]}},
        ids["encode"]: {"class_type": "VAEEncode",
                        "inputs": {"pixels": [ids["scale"], 0], "vae": ["92:72", 0]}},
        ids["rl_pos"]: {"class_type": "ReferenceLatent",
                        "inputs": {"conditioning": ["92:79:77", 0],
                                   "latent": [ids["encode"], 0]}},
        ids["rl_neg"]: {"class_type": "ReferenceLatent",
                        "inputs": {"conditioning": ["92:79:76", 0],
                                   "latent": [ids["encode"], 0]}},
    }


def _flatten_ref(image_bytes: bytes) -> bytes:
    """Composite any alpha channel over white (MCT2's ref prep) — transparent
    pixels would otherwise read as black inside the palette."""
    try:
        img = Image.open(BytesIO(image_bytes))
        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
        if not has_alpha:
            return image_bytes
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img.convert("RGB"), mask=img.convert("RGBA").split()[3])
        out = BytesIO()
        bg.save(out, "PNG")
        return out.getvalue()
    except Exception:
        return image_bytes


class Flux2KleinEngine:
    def __init__(self, client: ComfyUIClient, panel_detector=None, panel_upscaler=None,
                 workflow_path=WORKFLOW_FILE, cancel_check=None, draft_providers=None,
                 refine_workflow_path=REFINE_WORKFLOW_FILE, palettes: AuthorPaletteStore | None = None,
                 artifacts_runs_dir: Path | None = None):
        self._workflow_path = workflow_path
        self._refine_workflow_path = refine_workflow_path
        self._comfy = client
        self._panel_detector = panel_detector   # detect(image_bytes) -> {"panels": [...]}
        self._panel_upscaler = panel_upscaler   # upscale(png_bytes, device) -> (bytes, ...)
        # draft seam: source name -> (page_bytes, progress, params, palette) -> (png, meta);
        # wired to the MCV2 services at build time so this engine stays decoupled
        self._draft_providers = draft_providers
        self._palettes = palettes if palettes is not None else AuthorPaletteStore(make_room=self.make_room)
        self._cancel_check = cancel_check or (lambda: False)
        self._artifacts_runs_dir = artifacts_runs_dir  # tests inject a temp dir
        self.last_load_secs = 0.0
        self._last_generation_ts: float | None = None
        self._tls = threading.local()  # per-run vram notes; no shared run state

    # ---- lifecycle: weights live in the ComfyUI process, not in this one ----

    def resident(self) -> bool:
        return False

    def estimate_mb(self) -> int:
        return 0

    def unload(self):
        self._comfy.free_memory()
        # After a free the cache state is unknown: warmth must not be presumed.
        self._last_generation_ts = None

    def unload_idle(self):
        self._comfy.free_idle_memory()
        self._last_generation_ts = None

    def make_room(self, need_bytes: int) -> str | None:
        """Offload ComfyUI's models when the GPU has less than ``need_bytes`` free
        for work that runs in this process (palette, MCV2 draft)."""
        import torch

        if not torch.cuda.is_available():
            return None
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        if free >= need_bytes:
            return None
        note = f"offloaded ComfyUI: {round(free / (1024**3), 2)} GB free < {round(need_bytes / (1024**3), 2)} GB needed"
        self.unload()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            time.sleep(0.2)
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            if free >= need_bytes:
                break
        if free < need_bytes:
            note += f" (still short: {round(free / (1024**3), 2)} GB free of {round(need_bytes / (1024**3), 2)} GB needed)"
        else:
            note += f" (freed to {round(free / (1024**3), 2)} GB)"
        notes = getattr(self._tls, "notes", None)
        if notes is not None:
            notes.append(note)  # attributed only when a run is live on THIS thread
        return note

    def warm(self) -> bool:
        """Best-effort residency hint: a generation succeeded since the last
        free, so ComfyUI's cache is presumed hot. RAM-pressure eviction inside
        ComfyUI is not observable from this process."""
        return self._last_generation_ts is not None

    def warm_age_secs(self) -> float | None:
        last = self._last_generation_ts
        return None if last is None else time.time() - last

    def comfy_reachable(self) -> bool:
        return self._comfy.is_healthy(timeout=3)

    # ---- job entry ----

    def run(self, image_bytes: bytes, p: Flux2KleinParams, progress, refs=None, *,
            restore_fn=None) -> tuple[dict, bytes]:
        t0 = time.time()
        self._tls.notes = []
        self._tls.sampling = None
        # Per-call sink and workflow-hash list: two concurrent runs (studio
        # bypasses JobStore; the dispatcher's exec-lock registration makes
        # that safe) each capture into their own state — nothing bleeds
        # across runs, and a failed run retains nothing.
        sink = (RunArtifacts(self._artifacts_runs_dir or RUNS_DIR,
                             pipeline=getattr(p, "pipeline", PIPELINE_LEGACY_V0))
                if p.capture_raw else None)
        wf_hashes: list[str] = []
        run_seeds: list[int] = []  # actual generated seeds — capture-independent
        try:
            if not self.comfy_reachable():
                raise RuntimeError(
                    f"ComfyUI backend is not reachable at http://{self._comfy.server_address} — "
                    "the engine is starting or unavailable; retry shortly")
            if p.native_reference and p.panel_mode:
                # Loud rejection behind the params gate: requested-but-ignored
                # would silently drop the user's reference conditioning.
                raise RuntimeError("native_reference does not support panel mode")
            if p.native_reference and not refs:
                raise RuntimeError("native_reference requires explicit reference "
                                   "images; none were submitted with the run")
            if sink is not None:
                sink.capture_input_page(image_bytes)
            palette, ref_count, chained, used_refs = self._palette_refs(p, refs)
            # Native conditioning consumes the FIRST explicit reference only —
            # a chained generated page is never fed back as a reference.
            reference_name = None
            if p.native_reference and refs and used_refs:
                reference_name = self._comfy.upload_bytes(used_refs[0], "reference.png")
            secs = {"palette": round(time.time() - t0, 2)}
            draft_png, draft_meta = None, None
            if p.draft_refine:
                provider = (self._draft_providers or {}).get(p.draft_source)
                if provider is None:
                    raise RuntimeError(f"draft refine unavailable: no '{p.draft_source}' "
                                       "draft provider is wired into the FLUX.2 service")
                progress(0, 1, f"draft pass: {p.draft_source}")
                t = time.time()
                draft_png, draft_meta = provider(image_bytes, progress, p, palette)
                secs["draft"] = round(time.time() - t, 2)
                if sink is not None and draft_meta:
                    for stage in draft_meta.get("stages") or []:
                        label = stage.get("label") or "draft_stage"
                        sink.register_existing(
                            DRAFT_STAGE_IDS.get(label, label), stage.get("url", ""), label=label)
            gen = self._effective(p, palette, refine=draft_png is not None)
            if sink is not None:
                sink.set_page_mode("panel" if p.panel_mode else "full")
            t = time.time()
            panel_meta, panel_fallback = {}, False
            if p.panel_mode and p.pipeline == PIPELINE_V2:
                # Defense in depth behind the params gate: each panel would
                # overwrite the run's sampling record (last panel wins), so
                # per-panel v2 schedules are unsupported until they are
                # recorded — fail loudly, never mis-record.
                raise RuntimeError(
                    "pipeline_v2 sampling does not support panel mode yet "
                    "(per-panel schedules are not recorded); run full-page v2 "
                    "or panel mode on legacy_v0/pipeline_v1")
            if p.panel_mode:
                # Panel-less pages (webtoon strips, single-image spreads) must still
                # colorize: a client that asked for panels gets a noted full pass.
                try:
                    png_bytes, panel_meta = run_panel_pipeline(
                        self, image_bytes, draft_png, gen, progress,
                        sink=sink, wf_hashes=wf_hashes, run_seeds=run_seeds,
                        restore_fn=restore_fn)
                except NoPanelsDetected:
                    panel_fallback = True
                    if sink is not None:
                        sink.set_page_mode("full")
            if not p.panel_mode or panel_fallback:
                if panel_fallback:
                    progress(0, 1, "no panels detected — full pass")
                png_bytes = self._generate(image_bytes, gen, progress, init_png=draft_png,
                                           sink=sink, wf_hashes=wf_hashes, run_seeds=run_seeds,
                                           restore_fn=restore_fn,
                                           reference_name=reference_name)
            secs["generate"] = round(time.time() - t, 2)
            meta = self._meta(gen, t0, palette_refs=ref_count, chained=chained,
                              palette=palette, refine=draft_png is not None)
            if reference_name is not None:
                meta["native_reference"] = True  # reference latents actually injected
            meta.update(panel_meta)
            if panel_fallback:
                meta["panel_fallback"] = True
            meta["stage_secs"] = secs
            if draft_meta is not None:
                meta["draft"] = draft_meta
            if used_refs:
                # over the refs actually consumed: flattened, capped at
                # MAX_REFS, chapter-chain resolved — never the raw submission
                meta["refs_fingerprint"] = refs_fingerprint(used_refs)
            meta["effective"] = dict(vars(gen))  # full post-clamp configuration
            if wf_hashes:
                meta["workflow_sha256s"] = list(wf_hashes)
            # Actual generated seeds, independent of artifact capture: a
            # random draw exists only after the workflow is built, and
            # turning capture off must not cost that fact. seed=0 is a valid
            # pinned seed and is recorded verbatim.
            if run_seeds:
                if p.panel_mode and not panel_fallback:
                    meta["panel_seeds"] = {str(i + 1): s for i, s in enumerate(run_seeds)}
                else:
                    meta["seed"] = run_seeds[0]
            if sink is not None:
                for stage, s in secs.items():
                    sink.add_timing(stage, s)
                # No invented telemetry: name what this build cannot capture.
                sink.mark_unavailable(
                    STAGE_MASKS,
                    "MCV2 hard masks are computed inside vendored core/postprocessor.py "
                    "and are not exposed; derive lineart/bubble/gutter/paper from the "
                    "shipped thresholds (engines/draft_chroma.py, core.masks) instead")
                sink.mark_unavailable(
                    "gpu_peak",
                    "FLUX runs in the ComfyUI child process; per-run VRAM attribution "
                    "is not observable from this process (no NVML binding installed)")
                meta["artifacts"] = sink.manifest()
            if p.chapter_id:
                CHAPTER_REFS.put(p.chapter_id, png_bytes)
            # Success-only warm hint: failures leave the old value — a failed
            # generation must never fabricate a warm flag.
            self._last_generation_ts = time.time()
            return meta, png_bytes
        finally:
            self._tls.notes = None  # exceptions retain nothing
            self._tls.sampling = None

    def _palette_refs(self, p: Flux2KleinParams, refs) -> tuple[CoverPalette | None, int, bool, list[bytes]]:
        """Explicit references, else the chapter's last page. Either way they
        are read for colour; none of them is ever a generation input.
        Returns the refs actually used (flattened, capped) for fingerprinting."""
        chained = False
        if refs:
            palette_refs = [_flatten_ref(r) for r in list(refs)[:MAX_REFS]]
        elif p.chapter_id:
            if p.chain_reset:
                CHAPTER_REFS.reset(p.chapter_id)
            last = CHAPTER_REFS.last(p.chapter_id)
            palette_refs, chained = ([last], True) if last is not None else ([], False)
        else:
            palette_refs = []
        return (self._palettes.for_refs(palette_refs, mode=p.palette_mode), len(palette_refs), chained,
                palette_refs)

    def _effective(self, p: Flux2KleinParams, palette: CoverPalette | None, *,
                   refine: bool) -> Flux2KleinParams:
        """What one generation runs with: the palette's instruction, refine's clamps."""
        prompt = p.prompt
        if palette is not None:
            prompt = palette.prompt if prompt == PROMPT_DEFAULT else f"{palette.prompt} {prompt}"
        if not refine:
            return replace(p, prompt=prompt)
        if p.pipeline == PIPELINE_V2:
            # v2: the user's evaluations ARE the walk length (exact count);
            # the v0 tail clamp does not apply.
            return replace(p, prompt=prompt, steps=int(p.evaluations),
                           megapixels=min(p.megapixels, REFINE_MAX_MEGAPIXELS))
        return replace(p, prompt=prompt, steps=REFINE_STEPS,
                       megapixels=min(p.megapixels, REFINE_MAX_MEGAPIXELS))

    def _meta(self, gen: Flux2KleinParams, t0: float, *, palette_refs: int, chained: bool,
              palette: CoverPalette | None, refine: bool) -> dict:
        meta = {
            "seconds": round(time.time() - t0, 1),
            "engine": gen.engine,
            "unet": F2_ENGINES[gen.engine],
            "steps": gen.steps,
            "megapixels": gen.megapixels,
            "backend": f"comfyui@{self._comfy.server_address}",
            "reference": "page",
            "palette_refs": palette_refs,
            "chained": bool(chained),
            "chapter": gen.chapter_id or None,
        }
        if palette is not None:
            meta["palette"] = palette.summary()
        if gen.palette_mode != PALETTE_LEGACY:
            meta["palette_mode"] = gen.palette_mode
        if refine:
            if gen.pipeline == PIPELINE_V2:
                sampling = getattr(self._tls, "sampling", None)
                if sampling is not None:
                    meta["sampling"] = sampling
                meta["refine"] = {"kv_cache": gen.kv_cache}
            else:
                meta["refine"] = {"from_step": REFINE_SCHEDULE_STEPS - gen.steps,
                                  "kv_cache": gen.kv_cache}
        notes = getattr(self._tls, "notes", None) or []
        if notes:
            meta["vram"] = list(notes)
        return meta

    # ---- one ComfyUI generation (shared by full pass and per-panel) ----

    def _generate(self, page_bytes: bytes, gen: Flux2KleinParams, progress, *,
                  init_png: bytes | None = None,
                  sink: RunArtifacts | None = None,
                  wf_hashes: list[str] | None = None,
                  run_seeds: list[int] | None = None,
                  restore_fn=None,
                  reference_name: str | None = None) -> bytes:
        progress(0, 1, "uploading")
        page_name = self._comfy.upload_bytes(page_bytes, "page.png")
        refine = init_png is not None
        main_name = page_name if not refine else self._comfy.upload_bytes(init_png, "draft.png")
        seq_len = None
        if refine and gen.pipeline == PIPELINE_V2:
            # the scheduler reads GetImageSize of the SCALED draft: seq_len
            # follows the actual per-run geometry, never a nominal constant
            with Image.open(BytesIO(init_png)) as im:
                seq_len = seq_len_for_image(im.size[0], im.size[1], gen.megapixels)
        progress(0, 1, "queueing flux2")
        prompt_id = self._queue_prompt(main_name, page_name, gen, refine=refine,
                                       sink=sink, wf_hashes=wf_hashes,
                                       run_seeds=run_seeds, seq_len=seq_len,
                                       reference_name=reference_name)
        progress(0, 1, "flux2 sampling")
        img = self._comfy.wait_for_output(prompt_id, cancel_check=self._cancel_check, progress=progress)
        png = self._comfy.fetch_image(img)
        if sink is not None:
            sink.capture_flux_raw(png)  # exact fetched bytes, verbatim
        if restore_fn is not None:
            t = time.time()
            restored = restore_fn(decode_bgr(png), decode_bgr(page_bytes), refine)
            if restored is not None:
                progress(0, 1, "restoring line art")
                png = encode_png_bgr(restored)
                if sink is not None:
                    sink.add_timing("ink_restore", time.time() - t)
        elif refine:
            progress(0, 1, "restoring line art")
            t = time.time()
            png = encode_png_bgr(restore_native_ink(decode_bgr(png), decode_bgr(page_bytes)))
            if sink is not None:
                sink.add_timing("ink_restore", time.time() - t)
        return png

    def _queue_prompt(self, main_name: str, page_name: str, gen: Flux2KleinParams, *,
                      refine: bool, sink: RunArtifacts | None = None,
                      wf_hashes: list[str] | None = None,
                      run_seeds: list[int] | None = None,
                      seq_len: int | None = None,
                      reference_name: str | None = None) -> str:
        template = self._refine_workflow_path if refine else self._workflow_path
        if refine and gen.pipeline == PIPELINE_V2:
            mode, _ = v2_sampling.parse_strength(gen.strength)
            if mode == v2_sampling.STRENGTH_SIGMA:
                template = V2_REFINE_WORKFLOW_FILE
        wf = json.loads(template.read_text(encoding="utf-8"))
        wf[NODE_MAIN]["inputs"]["image"] = main_name
        if refine:
            wf[NODE_REF]["inputs"]["image"] = page_name
        if reference_name is not None:
            ids = REFINE_REF_NODES if refine else PLAIN_REF_NODES
            wf.update(_reference_chain(ids, reference_name))
            wf[NODE_CFG]["inputs"]["positive"] = [ids["rl_pos"], 0]
            wf[NODE_CFG]["inputs"]["negative"] = [ids["rl_neg"], 0]
        wf[NODE_UNET]["inputs"]["unet_name"] = F2_ENGINES[gen.engine]
        wf[NODE_CLIP]["inputs"]["clip_name"] = F2_ENCODERS[gen.encoder]
        wf[NODE_PROMPT]["inputs"]["text"] = gen.prompt
        wf[NODE_CFG]["inputs"]["cfg"] = float(gen.cfg)
        seed = gen.seed if gen.seed is not None else random.randint(1, 10 ** 14)
        if run_seeds is not None:
            run_seeds.append(int(seed))  # actual seed, capture or not
        if sink is not None:
            sink.record_seed(int(seed))  # manifest seed (sandbox contract)
        for node in wf.values():
            if node.get("class_type") == "ImageScaleToTotalPixels":
                node["inputs"]["megapixels"] = float(gen.megapixels)
            elif node.get("class_type") == "RandomNoise":
                node["inputs"]["noise_seed"] = int(seed)
        if refine and gen.pipeline == PIPELINE_V2:
            spec = v2_sampling.SamplingSpec(
                evaluations=int(gen.evaluations), strength=gen.strength,
                draft_chroma=float(gen.draft_chroma))
            wf, facts = v2_sampling.apply_refine_patches(
                wf, spec, seq_len=seq_len,
                node_steps=NODE_STEPS, node_sigma_split=NODE_SIGMA_SPLIT,
                node_sampler=NODE_SAMPLER, node_manual_sigmas=NODE_MANUAL_SIGMAS)
            # actual applied settings for _meta (cleared with the TLS notes)
            self._tls.sampling = v2_sampling.effective_meta(spec, facts)
        else:
            wf[NODE_STEPS]["inputs"]["steps"] = REFINE_SCHEDULE_STEPS if refine else int(gen.steps)
            if refine:
                # Keep the schedule's last `steps` steps: SplitSigmas splits at step index.
                wf[NODE_SIGMA_SPLIT]["inputs"]["step"] = int(REFINE_SCHEDULE_STEPS - gen.steps)
        if refine and gen.kv_cache:
            wf[NODE_CFG]["inputs"]["model"] = [NODE_KV_CACHE, 0]
        if wf_hashes is not None:
            wf_hashes.append(canonical_sha256(wf))  # fingerprint of the queued workflow
        return self._comfy.queue_prompt(wf)
