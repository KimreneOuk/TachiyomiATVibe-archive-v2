"""V2 sampling parameterization: exact evaluation counts x separate strength.

Ready-to-integrate form of the rev3 design as pure functions over the real
workflow dicts. Node ids arrive as arguments (defaults match config.py; the
integration tests pin those defaults against the live config module so the
patch cannot drift). No calibration or quality claims anywhere; errors()
wording references the advertised capability bounds passed in by the caller.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from config import NODE_SAMPLER, NODE_SIGMA_SPLIT, NODE_STEPS
from pipeline.schedule import (
    DISTILLED_STEPS_MAX,
    DISTILLED_STEPS_MIN,
    grid_tail_walk,
    native_full_walk,
    rescaled_walk,
)

STRENGTH_NATIVE = "native"
STRENGTH_NATIVE_GRID = "native_grid"
STRENGTH_SIGMA = "sigma"
_GRID_RE = re.compile(r"^native_grid:(\d+)$")
_SIGMA_RE = re.compile(r"^sigma:(\d+(?:\.\d*)?)$")


@dataclass(frozen=True)
class SamplingSpec:
    """The v2 refine request: exact evaluation count + separate strength +
    independent draft-side chroma. NO defaults: v2 requires an explicit
    choice until baselines exist (capabilities.defaults policy)."""
    evaluations: int
    strength: str
    draft_chroma: float

    def requested(self) -> dict:
        return {"evaluations": int(self.evaluations),
                "strength": self.strength,
                "draft_chroma": float(self.draft_chroma)}


def parse_strength(raw: str) -> tuple[str, int | float | None]:
    s = (raw or "").strip().lower()
    if s == STRENGTH_NATIVE:
        return STRENGTH_NATIVE, None
    m = _GRID_RE.match(s)
    if m:
        return STRENGTH_NATIVE_GRID, int(m.group(1))
    m = _SIGMA_RE.match(s)
    if m:
        return STRENGTH_SIGMA, float(m.group(1))
    raise ValueError(
        f"strength must be 'native', 'native_grid:<N>' or 'sigma:<x>'; "
        f"got {raw!r}")


def validate(spec: SamplingSpec, *, max_evaluations: int = DISTILLED_STEPS_MAX,
             max_backbone: int = 8) -> list[str]:
    """Bounds come from the caller (capabilities-driven, not literals).
    Wording references the advertised envelope, per the user direction."""
    bad: list[str] = []
    if not DISTILLED_STEPS_MIN <= int(spec.evaluations) <= max_evaluations:
        bad.append(f"evaluations must be {DISTILLED_STEPS_MIN}..{max_evaluations} "
                   "(advertised envelope; exact count honored in every mode)")
    try:
        mode, payload = parse_strength(spec.strength)
    except ValueError as exc:
        bad.append(str(exc))
        return bad
    if mode == STRENGTH_NATIVE_GRID and \
            not spec.evaluations < int(payload) <= max_backbone:
        bad.append(f"native_grid backbone must be {spec.evaluations + 1}.."
                   f"{max_backbone} (the tail keeps exactly {spec.evaluations} "
                   "evaluations)")
    if mode == STRENGTH_SIGMA and not 0.0 < float(payload) <= 1.0:
        bad.append("sigma strength must be in (0.0, 1.0]")
    if not 0.0 <= float(spec.draft_chroma) <= 1.0:
        bad.append("draft_chroma must be 0.0-1.0")
    return bad


def resolve(spec: SamplingSpec, seq_len: int) -> dict:
    """Walk facts for the spec at the run's seq_len. The evaluation count is
    exact in every mode; start sigma and draft weight are reported outputs."""
    mode, payload = parse_strength(spec.strength)
    if mode == STRENGTH_NATIVE:
        return native_full_walk(spec.evaluations, seq_len)
    if mode == STRENGTH_NATIVE_GRID:
        return grid_tail_walk(spec.evaluations, int(payload), seq_len)
    return rescaled_walk(spec.evaluations, float(payload), seq_len)


def effective_meta(spec: SamplingSpec, facts: dict) -> dict:
    """meta['sampling'] body: ACTUAL applied settings -- evaluations
    recomputed from the walk, never echoed from the request."""
    return {
        "requested": spec.requested(),
        "taxonomy": facts["taxonomy"],
        "evaluations": len(facts["walk_sigmas"]) - 1,
        "backbone_steps": facts["backbone_steps"],
        "start_sigma": round(facts["start_sigma"], 4),
        "draft_weight": round(facts["draft_weight"], 4),
        "seq_len": facts["seq_len"],
        "walk_sigmas": [round(s, 4) for s in facts["walk_sigmas"]],
    }


def apply_refine_patches(
    wf: dict,
    spec: SamplingSpec,
    *,
    seq_len: int,
    node_steps: str = NODE_STEPS,
    node_sigma_split: str = NODE_SIGMA_SPLIT,
    node_sampler: str = NODE_SAMPLER,
    node_manual_sigmas: str | None = None,
) -> tuple[dict, dict]:
    """Patch a COPY of the real refine template for the spec. Returns
    (patched_workflow, facts). Raises with integration guidance when the
    sigma mode's ManualSigmas node (v2 template variant) is missing or the
    sampler is not yet wired to it."""
    mode, payload = parse_strength(spec.strength)
    facts = resolve(spec, seq_len)
    wf = copy.deepcopy(wf)

    if mode == STRENGTH_SIGMA:
        if node_manual_sigmas is None or node_manual_sigmas not in wf:
            raise ValueError(
                "sigma strength requires the v2 template variant "
                "(workflow_api_refine_v2.json) carrying the ManualSigmas "
                f"node {node_manual_sigmas!r}; the shipped template has none")
        wiring = wf[node_sampler]["inputs"].get("sigmas")
        if wiring != [node_manual_sigmas, 0]:
            raise ValueError(
                "v2 template variant must wire the sampler's sigmas input to "
                f"[{node_manual_sigmas!r}, 0]; found {wiring!r}")
        wf[node_manual_sigmas]["inputs"]["sigmas"] = ", ".join(
            f"{s:.6f}" for s in facts["walk_sigmas"])
        # the native scheduler keeps running but nothing consumes its sigmas
        # in this variant; leave it untouched (fewer diffs, honest graph).
        return wf, facts

    wf[node_steps]["inputs"]["steps"] = int(facts["backbone_steps"])
    wf[node_sigma_split]["inputs"]["step"] = int(facts["split_step"])
    return wf, facts


def legacy_v0_refine_patch(
    wf: dict,
    *,
    backbone: int,
    tail: int,
    node_steps: str = NODE_STEPS,
    node_sigma_split: str = NODE_SIGMA_SPLIT,
) -> dict:
    """Byte-equivalent re-implementation of the shipped v0 refine patch
    (engines/flux2_klein.py: steps <- backbone, split <- backbone - tail).
    Used by the integration tests to prove v0 behavior is untouched."""
    wf = copy.deepcopy(wf)
    wf[node_steps]["inputs"]["steps"] = int(backbone)
    wf[node_sigma_split]["inputs"]["step"] = int(backbone - tail)
    return wf
