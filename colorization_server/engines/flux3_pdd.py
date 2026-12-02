"""FLUX.3 Klein base + turbo PDD image edit: an API-format port of the ComfyUI
workflow "FLUX.3 Klein Base NVFP4 Turbo PDD Image Edit", node for node. The
workflow file is the recipe; a job only substitutes its inputs (page, optional
references, output size, step count, seed and prompt text).
"""
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent.parent / "workflows" / "workflow_api_flux3_pdd.json"
# Prompt text is the user's wording rather than the workflow's; which one a job
# gets is decided by whether it carries a reference image.
# The bubble rule closes both, so it is written once.
PROMPT_BUBBLES = (
    "Preserve all speech bubbles, dialogue, lettering, punctuation, and sound effects exactly. "
    "Keep bubbles white with crisp borders and do not blur, redraw, or replace the text."
)
PROMPT_NO_REFERENCE = "\n\n".join([
    "Colorize <ref_image_0> into a polished, professionally hand-colored Japanese manga page.",
    "Independently determine appropriate colors for each character based on their visual appearance, design and context. Maintain consistent hair colors, eye colors, skin tones and clothing colors for the same character across every panel.",
    "Apply rich but balanced colors, artistic anime-style cel shading, coherent directional lighting, natural shadows and subtle highlights. Ensure natural skin tones throughout connected body regions, even when separated by accessories, straps or overlapping line art.",
    "Fully colorize and enhance existing background elements with believable material colors, environmental lighting and atmospheric depth. Where backgrounds are intentionally blank, abstract or minimally drawn, preserve their simplicity using white space, subtle gradients or appropriate atmospheric tones. Never invent scenery, architecture or objects that are absent from the original artwork.",
    "Preserve the original line art, character designs, anatomy, facial expressions, poses, composition and panel layout. Keep speech bubbles white, lettering unchanged and panel gutters clean.",
    "The finished page features expressive, harmonious colors and artistic depth while faithfully retaining the original manga artist's style and visual storytelling.",
    PROMPT_BUBBLES,
])

PROMPT_WITH_REFERENCE = "\n\n".join([
    "Colorize the first image using the second image exclusively as a character color reference. Match each corresponding character's hair color, eye color, skin tone and clothing palette consistently across all panels.",
    "Apply rich anime-style cel shading, natural skin tones, expressive lighting, controlled highlights and harmonious colors. Render the existing environments with distinct material colors, natural shadows and subtle atmospheric depth. Undrawn backgrounds retain their original white space, abstract tones or simple gradients.",
    "The result is a fully colored Japanese manga page with the original character designs, facial features, hairstyles, expressions, anatomy, line art, background geometry, composition, panel layout and lettering preserved.",
    PROMPT_BUBBLES,
])

NODE_PAGE = "76"
NODE_OUTPUT_SIZE = "138"
NODE_PROMPT = "104"
NODE_REFS = "136"
NODE_PDD = "201"
NODE_SEED = "204"
# The workflow's loader nodes carry the exact weight filenames the desktop
# backend must serve; availability is checked against its own /object_info
# combos (see Flux3PddEngine.backend_errors).
LOADER_NODES = ("101", "102", "103", "201")
# The FLUX.3 PDD Loader's own list: jumps on its 128-step training grid.
# 8 and 4 were trained; 2 is a quick composition preview with low detail.
PDD_STEPS = ("8", "4", "2")
# Output size in megapixels, counted as ComfyUI's "Scale image to megapixels"
# node counts them. 1.5 MP is the largest this GPU has run (65 pages); nothing
# above it has been exercised, so it is not offered.
MEGAPIXELS_MIN = 0.25
MEGAPIXELS_MAX = 1.5
MEGAPIXELS_STEP = 0.05
MEGAPIXELS_DEFAULT = 0.7  # the workflow's saved value


@dataclass
class Flux3PddParams:
    megapixels: float = MEGAPIXELS_DEFAULT
    prompt: str = ""
    steps: str | None = None  # None keeps the workflow's saved step count
    seed: int | None = None   # None lets ComfyUI draw a fresh noise seed

    def errors(self):
        errors = [] if MEGAPIXELS_MIN <= self.megapixels <= MEGAPIXELS_MAX else [
            f"megapixels must be between {MEGAPIXELS_MIN} and {MEGAPIXELS_MAX}"]
        if self.steps is not None and self.steps not in PDD_STEPS:
            errors.append("steps must be one of " + ", ".join(PDD_STEPS))
        if self.seed is not None and not 0 <= self.seed <= 10**14:
            errors.append("seed must be within 0..10^14 (shipped random space)")
        return errors


def parse_flux3_params(form):
    try:
        mp = float(form.get("f3_megapixels") or MEGAPIXELS_DEFAULT)
    except (TypeError, ValueError):
        return Flux3PddParams(), ["megapixels must be a number"]
    params = Flux3PddParams(
        megapixels=mp,
        prompt=str(form.get("f3_prompt") or "").strip(),
        steps=str(form.get("f3_steps") or "").strip() or None,
    )
    return params, params.errors()


class Flux3PddEngine:
    def __init__(self, client, workflow_path=WORKFLOW):
        self._comfy = client
        self._workflow = workflow_path
        self._last_generation_ts = None
        self.last_load_secs = 0.0

    def resident(self):
        return False

    def estimate_mb(self):
        return 0

    def warm(self):
        return self._last_generation_ts is not None

    def warm_age_secs(self):
        return None if self._last_generation_ts is None else time.time() - self._last_generation_ts

    def unload(self):
        self._comfy.free_memory()
        self._last_generation_ts = None

    def unload_idle(self):
        self._comfy.free_idle_memory()
        self._last_generation_ts = None

    def run(self, image_bytes, params, progress, refs=None, *, cancel_check=None):
        errors = params.errors()
        if errors:
            raise ValueError("; ".join(errors))
        if not self._comfy.is_healthy(timeout=3):
            raise RuntimeError("ComfyUI backend is unavailable")
        started = time.time()
        progress(0, 1, "uploading")
        workflow = json.loads(self._workflow.read_text(encoding="utf-8"))
        steps = params.steps or workflow[NODE_PDD]["inputs"]["steps"]
        if steps not in PDD_STEPS:
            raise ValueError(f"the workflow's step count {steps!r} is not a PDD schedule")
        workflow[NODE_PDD]["inputs"]["steps"] = steps
        workflow[NODE_PAGE]["inputs"]["image"] = self._comfy.upload_bytes(image_bytes, "page.png")
        workflow[NODE_OUTPUT_SIZE]["inputs"]["megapixels"] = params.megapixels
        workflow[NODE_PROMPT]["inputs"]["text"] = params.prompt or (
            PROMPT_WITH_REFERENCE if refs else PROMPT_NO_REFERENCE)
        workflow[NODE_SEED]["inputs"]["noise_seed"] = (params.seed if params.seed is not None
                                                       else random.randint(0, 2**53 - 1))
        for index, ref in enumerate(refs or [], 1):
            if index > 3:
                raise ValueError("at most three references are supported")
            node_id = f"reference_{index}"
            workflow[node_id] = {"class_type": "LoadImage", "inputs": {
                "image": self._comfy.upload_bytes(ref, f"reference_{index}.png")}}
            workflow[NODE_REFS]["inputs"][f"images.image{index}"] = [node_id, 0]
        progress(0, 1, "queueing FLUX.3 PDD")
        prompt_id = self._comfy.queue_prompt(workflow)
        output = self._comfy.wait_for_output(prompt_id, cancel_check=cancel_check, progress=progress)
        result = self._comfy.fetch_image(output)
        self._last_generation_ts = time.time()
        return {"engine": "flux3pdd", "steps": int(steps),
                "megapixels": params.megapixels,
                "seed": int(workflow[NODE_SEED]["inputs"]["noise_seed"]),
                "refs": len(refs or []),
                "seconds": round(time.time() - started, 1)}, result

    def backend_errors(self) -> list[str]:
        """Availability of the FLUX.3 PDD stack on this engine's backend:
        reachable, PDD loader node installed, every workflow weight served.
        Empty list = ready. Only FLUX.3 selections are probed, so a missing
        desktop stack never blocks a FLUX.2 run."""
        address = self._comfy.server_address
        if not self._comfy.is_healthy(timeout=3):
            return [f"FLUX.3 backend unreachable — ComfyUI Desktop is not responding "
                    f"at {address}; start it (it serves the FLUX.3 weights) and retry"]
        errors = []
        workflow = json.loads(self._workflow.read_text(encoding="utf-8"))
        for node_id in LOADER_NODES:
            node = workflow[node_id]
            class_type = node["class_type"]
            key = next(k for k in node["inputs"] if k.endswith("_name"))
            filename = node["inputs"][key]
            info = self._comfy.object_info(class_type)
            if info is None:
                errors.append(
                    f"FLUX.3 node '{class_type}' is not installed on ComfyUI Desktop "
                    f"at {address} — the PDD custom node pack is missing or ComfyUI "
                    "needs a restart")
                continue
            choices = (info.get("input", {}).get("required", {}).get(key) or [None])[0]
            if not isinstance(choices, list) or filename not in choices:
                errors.append(
                    f"FLUX.3 weight '{filename}' ({class_type}.{key}) is not available "
                    f"on ComfyUI Desktop at {address} — copy the file into the matching "
                    "model folder and refresh")
        return errors
