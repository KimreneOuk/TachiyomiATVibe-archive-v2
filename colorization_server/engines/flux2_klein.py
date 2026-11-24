"""FLUX.2 Klein 4B engine — THE one generation implementation.

Every surface (phone gateway, MCT2 studio UI, panel pipeline) generates
through this module, so quality parity between surfaces holds by
construction. Inference runs in the supervised ComfyUI child; this process
holds no model weights, so resident() stays False and unload() frees
ComfyUI's cache.

Reference mode is MCT2's: explicit refs win, else the chapter store's last
colored page (auto_ref chain), else the page itself. Uploaded refs are
alpha-flattened over white exactly like MCT2's image_utils did.
"""
import json
import random
import time
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO

from PIL import Image

from comfy.client import ComfyUIClient
from engines.mcv2_enhanced import STYLES as DRAFT_STYLES
from config import (
    F2_ENCODERS,
    F2_ENGINES,
    NEG_TAIL,
    NODE_CFG,
    NODE_CLIP,
    NODE_MAIN,
    NODE_PROMPT,
    NODE_REF,
    NODE_STEPS,
    NODE_UNET,
    NODE_VAE,
    NODES_MEGAPIXELS,
    POS_TAIL,
    PROMPT_DEFAULT,
    WORKFLOW_FILE,
)
from pipeline.panel_pipeline import NoPanelsDetected, run_panel_pipeline

MAX_REFS = 3
CHAPTER_STORE_MAX = 8
DRAFT_SOURCES = ("mcv2official", "mcv2enh")


class ChapterRefStore:
    """Per-chapter memory of the last colored page (MCT2's auto_ref chain)."""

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
    draft_source: str = "mcv2official"
    draft_style: str = "neutral"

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
        draft_source=(form.get("f2_draft_source") or "mcv2official").strip().lower(),
        draft_style=(form.get("f2_draft_style") or "neutral").strip().lower(),
    )
    return p, p.errors()


def _flatten_ref(image_bytes: bytes) -> bytes:
    """Composite any alpha channel over white (MCT2's ref prep) — transparent
    pixels otherwise become black artifacts inside ComfyUI."""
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
                 workflow_path=WORKFLOW_FILE, cancel_check=None, draft_providers=None):
        self._workflow_path = workflow_path
        self._comfy = client
        self._panel_detector = panel_detector   # detect(image_bytes) -> {"panels": [...]}
        self._panel_upscaler = panel_upscaler   # upscale(png_bytes, device) -> (bytes, ...)
        # draft_refine seam: source name -> (image_bytes, progress) -> (png, meta);
        # wired to the MCV2 services at build time so this engine stays decoupled
        self._draft_providers = draft_providers
        self._cancel_check = cancel_check or (lambda: False)
        self.last_load_secs = 0.0
        self._last_generation_ts: float | None = None

    # ---- lifecycle: weights live in the ComfyUI process, not in this one ----

    def resident(self) -> bool:
        return False

    def estimate_mb(self) -> int:
        return 0

    def unload(self):
        self._comfy.free_memory()
        # After a free the cache state is unknown: warmth must not be presumed.
        self._last_generation_ts = None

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

    def run(self, image_bytes: bytes, p: Flux2KleinParams, progress, refs=None) -> tuple[dict, bytes]:
        t0 = time.time()
        if not self.comfy_reachable():
            raise RuntimeError(
                f"ComfyUI backend is not reachable at http://{self._comfy.server_address} — "
                "the engine is starting or unavailable; retry shortly")
        draft_meta = None
        if p.draft_refine:
            provider = (self._draft_providers or {}).get(p.draft_source)
            if provider is None:
                draft_meta = {"skipped": f"no draft provider for {p.draft_source}"}
                progress(0, 1, "draft unavailable — direct refine")
            else:
                progress(0, 1, f"draft pass: {p.draft_source}")
                image_bytes, draft_meta = provider(image_bytes, progress, p)
        # Coarse-to-fine: the draft (not the raw page) becomes the generation
        # input; refs and the chapter chain resolve against it so conditioning
        # stays consistent.
        ref_images, chained = self._resolve_refs(p, refs, image_bytes)
        progress(0, 1, "uploading")
        panel_fallback = False
        if p.panel_mode:
            # Panel-less pages (webtoon strips, single-image spreads) must still
            # colorize: a client that asked for panels gets a noted full pass.
            try:
                meta, png_bytes = run_panel_pipeline(self, image_bytes, ref_images, chained, p, progress, t0)
            except NoPanelsDetected:
                panel_fallback = True
        if not p.panel_mode or panel_fallback:
            if panel_fallback:
                progress(0, 1, "no panels detected — full pass")
            png_bytes = self._generate(image_bytes, ref_images, p, progress)
            meta = self._meta(p, len(ref_images), chained, t0)
            if p.panel_upscale and self._panel_upscaler is not None:
                png_bytes, _, _, _ = self._panel_upscaler(png_bytes, "auto")
                meta["upscaled"] = True
            if panel_fallback:
                meta["panel_fallback"] = True
        if draft_meta is not None:
            meta["draft"] = draft_meta
        if p.chapter_id:
            CHAPTER_REFS.put(p.chapter_id, png_bytes)
        self._last_generation_ts = time.time()
        return meta, png_bytes

    def _resolve_refs(self, p: Flux2KleinParams, refs, image_bytes) -> tuple[list, bool]:
        """MCT2 reference resolution: explicit refs, else chapter chain, else self."""
        if refs:
            return [_flatten_ref(r) for r in list(refs)[:MAX_REFS]], False
        if p.chapter_id:
            if p.chain_reset:
                CHAPTER_REFS.reset(p.chapter_id)
            chained = CHAPTER_REFS.last(p.chapter_id)
            if chained is not None:
                return [chained], True
        return [image_bytes], False

    def _meta(self, p: Flux2KleinParams, ref_count: int, chained: bool, t0: float) -> dict:
        return {
            "seconds": round(time.time() - t0, 1),
            "engine": p.engine,
            "unet": F2_ENGINES[p.engine],
            "steps": p.steps,
            "megapixels": p.megapixels,
            "backend": f"comfyui@{self._comfy.server_address}",
            "refs": int(ref_count),
            "chained": bool(chained),
            "chapter": p.chapter_id or None,
        }

    # ---- one ComfyUI generation (shared by full pass and per-panel) ----

    def _generate(self, image_bytes: bytes, ref_images: list, p: Flux2KleinParams, progress) -> bytes:
        progress(0, 1, "uploading")
        main_name = self._comfy.upload_bytes(image_bytes)
        if len(ref_images) == 1 and ref_images[0] is image_bytes:
            ref_names = [main_name]  # MCT2 no-ref mode: node 81 = the page itself
        else:
            ref_names = [self._comfy.upload_bytes(r) for r in ref_images]
        progress(0, 1, "queueing flux2")
        prompt_id = self._queue_prompt(main_name, ref_names, p)
        progress(0, 1, "flux2 sampling")
        img = self._comfy.wait_for_output(prompt_id, cancel_check=self._cancel_check, progress=progress)
        return self._comfy.fetch_image(img)

    def _queue_prompt(self, main_name: str, ref_names: list, p: Flux2KleinParams) -> str:
        wf = json.loads(self._workflow_path.read_text(encoding="utf-8"))
        wf[NODE_MAIN]["inputs"]["image"] = main_name
        wf[NODE_REF]["inputs"]["image"] = ref_names[0]
        # Additional references: clone the 81 -> scale -> VAEEncode -> ReferenceLatent
        # branch per ref and re-point the CFGGuider conditioning tails.
        pos_tail, neg_tail = POS_TAIL, NEG_TAIL
        scale_src = wf[NODES_MEGAPIXELS[1]]["inputs"]
        for k, ref_name in enumerate(ref_names[1:], start=2):
            load_id, scale_id = f"f2r{k}_load", f"f2r{k}_scale"
            vae_id, pos_id, neg_id = f"f2r{k}_vae", f"f2r{k}_pos", f"f2r{k}_neg"
            wf[load_id] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
            wf[scale_id] = {"class_type": "ImageScaleToTotalPixels",
                            "inputs": {**scale_src, "image": [load_id, 0]}}
            wf[vae_id] = {"class_type": "VAEEncode",
                          "inputs": {"pixels": [scale_id, 0], "vae": [NODE_VAE, 0]}}
            wf[pos_id] = {"class_type": "ReferenceLatent",
                          "inputs": {"conditioning": [pos_tail, 0], "latent": [vae_id, 0]}}
            wf[neg_id] = {"class_type": "ReferenceLatent",
                          "inputs": {"conditioning": [neg_tail, 0], "latent": [vae_id, 0]}}
            pos_tail, neg_tail = pos_id, neg_id
        wf[NODE_CFG]["inputs"]["positive"] = [pos_tail, 0]
        wf[NODE_CFG]["inputs"]["negative"] = [neg_tail, 0]
        wf[NODE_UNET]["inputs"]["unet_name"] = F2_ENGINES[p.engine]
        wf[NODE_CLIP]["inputs"]["clip_name"] = F2_ENCODERS[p.encoder]
        wf[NODE_PROMPT]["inputs"]["text"] = p.prompt
        wf[NODE_STEPS]["inputs"]["steps"] = int(p.steps)
        wf[NODE_CFG]["inputs"]["cfg"] = float(p.cfg)
        for node in NODES_MEGAPIXELS:
            wf[node]["inputs"]["megapixels"] = float(p.megapixels)
        for node in wf.values():
            if node.get("class_type") == "RandomNoise":
                node["inputs"]["noise_seed"] = random.randint(1, 10 ** 14)
        return self._comfy.queue_prompt(wf)
