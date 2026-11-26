"""Capability adapter: advertised v2 sampling controls, validated from the
real workflows (CPU-only, read-only).

The user direction this implements: model-specific steps/schedule limits
belong in ONE adapter, validated from the real model/workflow artifacts; UI
derives controls from what this advertises; runs report what was actually
applied. Bounds sources are kept separate and honest:
  - node schema       : Flux2Scheduler advertises steps 1..4096
  - distilled envelope: Klein is a 4-step distilled checkpoint (engine's own
                        errors() wording)
  - legacy_v0 runtime : refine forces backbone 8 + 5-step tail
Raises loudly on drift: a template that stops matching the recorded contract
fails startup instead of advertising stale limits.
"""
import json
from functools import lru_cache
from pathlib import Path

from pipeline.schedule import DISTILLED_STEPS_MAX, DISTILLED_STEPS_MIN

REPO_DEFAULT = Path(__file__).resolve().parents[1] / "workflows"

# engine constants (engines/flux2_klein.py) -- re-stated for validation.
LEGACY_V0 = {"refine_backbone_steps": 8, "refine_tail_steps": 5}
# integration node allocation for the sigma mode (must stay free in the
# refine template; validated at build time below).
MANUAL_SIGMAS_NODE = "92:90"
SAMPLER_NODE = "92:64"
SCHEDULER_NODE = "92:62"
SPLIT_NODE = "92:87"
GETSIZE_NODE = "92:81"
EMPTY_LATENT_NODE = "92:66"


def _load(workflows: Path, name: str) -> dict:
    return json.loads((workflows / f"{name}.json").read_text(encoding="utf-8"))


def sampling_capabilities(workflows_dir: Path = REPO_DEFAULT) -> dict:
    """Build and VALIDATE the capability block from the real templates."""
    return _build_sampling_capabilities(Path(workflows_dir))


@lru_cache(maxsize=4)
def _build_sampling_capabilities(workflows_dir: Path) -> dict:
    plain = _load(workflows_dir, "workflow_api_img2img")
    refine = _load(workflows_dir, "workflow_api_refine")

    if plain[SCHEDULER_NODE]["class_type"] != "Flux2Scheduler":
        raise RuntimeError("plain template: Flux2Scheduler moved")
    if plain[SCHEDULER_NODE]["inputs"]["width"] != [GETSIZE_NODE, 0] or \
            plain[SCHEDULER_NODE]["inputs"]["height"] != [GETSIZE_NODE, 1]:
        raise RuntimeError("plain template: scheduler no longer follows GetImageSize")
    if plain[EMPTY_LATENT_NODE]["class_type"] != "EmptyFlux2LatentImage":
        raise RuntimeError("plain template: empty-latent start moved")
    if refine.get(SCHEDULER_NODE, {}).get("class_type") != "Flux2Scheduler":
        raise RuntimeError("refine template: Flux2Scheduler moved")
    if refine.get(SPLIT_NODE, {}).get("class_type") != "SplitSigmas":
        raise RuntimeError("refine template: SplitSigmas moved")
    if refine.get(SAMPLER_NODE, {}).get("inputs", {}).get("sigmas") != [SPLIT_NODE, 1]:
        raise RuntimeError("refine template: sampler no longer consumes SplitSigmas low")
    if MANUAL_SIGMAS_NODE in refine:
        raise RuntimeError(f"refine template: node id {MANUAL_SIGMAS_NODE} "
                           "no longer free for the v2 ManualSigmas allocation")

    return {
        "scheduler": {
            "node": "Flux2Scheduler",
            "schema_steps": "1..4096",       # node schema bound
            "distilled_steps": "1..4",       # engine's stated checkpoint envelope
            "seq_len_source": "GetImageSize of the scaled image (per-run)",
            "resolution_note": "mu is steps- and seq_len-dependent; schedules "
                               "for different step counts are not nested",
        },
        "plain_pass": {
            "steps": "1..4",
            "semantics": "full native schedule walk, sigma 1.0 -> 0.0",
        },
        "refine_pass_v2": {
            "evaluations_bounds": [DISTILLED_STEPS_MIN, DISTILLED_STEPS_MAX],
            "backbone_bounds": [2, 8],
            "evaluations": "exact 1..4 in every mode (computational property "
                           "of the walk list; not a quality or independence claim)",
            "draft_weight": "exact per run: 1 - start_sigma (CONST.noise_scaling "
                            "x0 = sigma*noise + (1-sigma)*latent); at native "
                            "sigma 1.0 the draft latent is eliminated from the "
                            "starting state with weight exactly 0",
            "conditioning_evidence": "draft-as-latent + page-ReferenceLatent is "
                                     "exercised in this service ONLY by legacy_v0's "
                                     "(backbone 8, 5-step tail, draft weight 0.0625); "
                                     "every other combination is UNEXERCISED for this "
                                     "task -- no training or empirical evidence",
            "strength_modes": {
                "native": "full walk of the native E-step schedule (schedule "
                          "values from the documented scheduler math; NOT a "
                          "validation claim); start sigma 1.0 -> draft weight 0",
                "native_grid": "exactly E evaluations walking a longer backbone's "
                               "tail (backbone E+1..8); sigma values from native "
                               "schedules, trajectory family UNEXERCISED except "
                               "the legacy_v0 (8,5) entry",
                "experimental_rescaled": "exactly E evaluations at an arbitrary "
                                         "start sigma (0,1]; native E-schedule "
                                         "rescaled -- monotone, ends at 0, values "
                                         "OFF-GRID; experimental",
            },
            "defaults": "pending baseline: no v2 default replaces shipped v0 "
                        "behavior until the conditioning strategy is baseline-"
                        "tested and the coordinator approves defaults",
            "rejected_controls": {
                "start_step_index": "derives evaluations (N-k) -- breaks exact counts",
                "denoise_fraction": "SplitSigmasDenoise quantizes at N<=4 (banker's "
                                    "rounding): advertises values that lie",
                "set_first_sigma": "non-monotone walk when start < first native "
                                   "intermediate",
                "basic_scheduler": "constant-shift ModelSamplingFlux space, not the "
                                   "native empirical-mu schedule",
            },
            "reported_per_run": ["requested", "taxonomy", "evaluations",
                                 "backbone_steps", "start_sigma", "draft_weight",
                                 "seq_len", "walk_sigmas"],
        },
        "legacy_v0_refine": {
            **LEGACY_V0,
            "semantics": "8-step backbone tail (NOT native N-step sampling); "
                         "preserved byte-identical; start sigma ~0.94 at the "
                         "0.8MP cap",
        },
        "integration": {
            "sampler_node": SAMPLER_NODE,
            "scheduler_node": SCHEDULER_NODE,
            "split_node": SPLIT_NODE,
            "manual_sigmas_node": MANUAL_SIGMAS_NODE,
            "manual_sigmas_requires": "v2 template variant "
                                      "(workflow_api_refine_v2.json) with the "
                                      "ManualSigmas node wired to the sampler",
        },
    }


def advertised_sampling_capabilities() -> dict:
    """Cached projection for catalog routes (templates are static in prod;
    drift still fails the first build after any template change)."""
    return sampling_capabilities()
