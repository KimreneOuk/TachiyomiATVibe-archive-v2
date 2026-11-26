"""Exact float32 mirrors of the ComfyUI scheduling math relevant to v2.

Sources of truth (read-only, validated against the real install and against
prior-session executed runs — the polish_ladder results.json sigmas match
this mirror to all four recorded decimals):
  ComfyUI/comfy_extras/nodes_flux.py:185-234
    generalized_time_snr_shift, compute_empirical_mu, get_schedule,
    Flux2Scheduler (seq_len = width*height/256)
  ComfyUI/comfy_extras/nodes_custom_sampler.py:204-252
    SplitSigmas (index split), SplitSigmasDenoise (fraction split,
    python round() = banker's rounding)
  ComfyUI/comfy_extras/nodes_post_processing.py:249-255
    ImageScaleToTotalPixels (total = megapixels * 1024 * 1024,
    per-axis round to resolution_steps)
  ComfyUI/comfy/model_sampling.py:86-97 (CONST) + model_base.py:160
    ModelSampling(ModelSamplingFlux, CONST): start state =
    sigma*noise + (1-sigma)*latent  ->  draft weight = 1 - start_sigma
  ComfyUI/comfy/model_sampling.py:416-450
    ModelSamplingFlux (constant shift; the BasicScheduler / legacy-KSampler
    sigma space -- NOT the native Flux2Scheduler space)

Nothing here loads a model or touches a GPU: every function is a pure
function of ints/floats. No calibration or quality claims: "native"
describes schedule VALUES only, never a validation claim.
"""
import math

import torch

# Above this token count compute_empirical_mu switches from the interpolated
# fit to the linear high-res fit (behavior changes shape).
HIGH_RES_BRANCH_SEQ_LEN = 4300
_SEQ_PER_PIXEL = 256  # Flux2Scheduler: seq_len = (width*height)/(16*16)

# Klein's distilled design envelope, stated in the engine itself
# (engines/flux2_klein.py errors(): "steps must be 1-4" -- "the 4-step
# distilled checkpoint"). The Flux2Scheduler NODE schema allows 1..4096;
# capabilities.py advertises both facts separately and validation reads
# its bounds from the capability block, not from these constants directly.
DISTILLED_STEPS_MIN = 1
DISTILLED_STEPS_MAX = 4

# legacy_v0's shipped refine contract (engines/flux2_klein.py constants).
LEGACY_V0_BACKBONE = 8
LEGACY_V0_TAIL = 5


def scaled_dims(width: int, height: int, megapixels: float,
                resolution_steps: int = 1) -> tuple[int, int]:
    """Exact ImageScaleToTotalPixels math: total = megapixels * 1024^2."""
    total = megapixels * 1024 * 1024
    scale_by = math.sqrt(total / (width * height))
    return (round(width * scale_by / resolution_steps) * resolution_steps,
            round(height * scale_by / resolution_steps) * resolution_steps)


def seq_len_for_image(width: int, height: int, megapixels: float) -> int:
    """The token count Flux2Scheduler actually sees for a run (it is wired to
    GetImageSize of the scaled image, so this -- not a nominal constant --
    determines the schedule)."""
    w, h = scaled_dims(width, height, megapixels)
    return round(w * h / _SEQ_PER_PIXEL)


def generalized_time_snr_shift(t: float, mu: float) -> float:
    if t <= 0.0:
        return 0.0  # torch computes (1/0 - 1) = inf; exp(mu)/(exp(mu)+inf) = 0
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1))


def compute_empirical_mu(seq_len: int, num_steps: int) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if seq_len > HIGH_RES_BRANCH_SEQ_LEN:
        return a2 * seq_len + b2
    m_200 = a2 * seq_len + b2
    m_10 = a1 * seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return a * num_steps + b


def get_schedule(num_steps: int, seq_len: int) -> list[float]:
    """The exact sigma list Flux2Scheduler produces: sigmas[0]=1 (full noise),
    sigmas[-1]=0 (clean). mu depends on BOTH steps and seq_len, so schedules
    for different step counts are NOT nested slices of one another."""
    mu = compute_empirical_mu(seq_len, num_steps)
    t = torch.linspace(1, 0, num_steps + 1)
    return [generalized_time_snr_shift(float(x), mu) for x in t]


def native_full_walk(evaluations: int, seq_len: int) -> dict:
    """Full walk of the native E-step schedule, sigma 1.0 -> 0.0.

    Naming caveat: "native" describes the SCHEDULE -- values from the
    model's documented Flux2Scheduler math. It is NOT a validation claim:
    no training or empirical evidence covers this draft-conditioned task at
    this walk. Draft fact (exact, CONST.noise_scaling): at start sigma 1.0
    the draft latent is eliminated from the starting state with weight
    exactly 0.
    """
    _check_evaluations(evaluations)
    schedule = get_schedule(evaluations, seq_len)
    return _facts("native", evaluations, evaluations, 0, seq_len, schedule,
                  schedule)


def grid_tail_walk(evaluations: int, backbone_steps: int, seq_len: int) -> dict:
    """Exactly ``evaluations`` calls walking the tail of a native backbone
    schedule: sigmas[backbone-evals:]. Every walked sigma is a native-grid
    value of that backbone; the trajectory family is production-exercised
    ONLY for legacy_v0's (8, 5). Start sigma comes from the per-E ladder
    (reported, never a free input).
    """
    _check_evaluations(evaluations)
    if not evaluations < backbone_steps <= 8:
        raise ValueError(
            f"backbone_steps must be {evaluations + 1}..{max_backbone_steps()} "
            f"(the tail keeps exactly {evaluations} evaluations); "
            f"got {backbone_steps}")
    schedule = get_schedule(backbone_steps, seq_len)
    walk = schedule[backbone_steps - evaluations:]
    return _facts("native_grid", evaluations, backbone_steps,
                  backbone_steps - evaluations, seq_len, schedule, walk)


def rescaled_walk(evaluations: int, start_sigma: float, seq_len: int) -> dict:
    """EXPERIMENTAL: exactly ``evaluations`` calls at an arbitrary continuous
    strength -- the native E-step schedule rescaled by ``start_sigma``.
    Monotone, ends at 0, shape preserved; values are OFF-GRID (outside the
    documented schedule placement). Reported verbatim; never advertised as
    validated. Avoids the SetFirstSigma trap (non-monotone walk when the
    injected start is below the first native intermediate)."""
    _check_evaluations(evaluations)
    if not 0.0 < float(start_sigma) <= 1.0:
        raise ValueError("sigma strength must be in (0.0, 1.0]")
    schedule = get_schedule(evaluations, seq_len)
    walk = [float(start_sigma) * s for s in schedule]
    walk[-1] = 0.0  # keep the exact clean endpoint despite float scaling
    return _facts("experimental_rescaled", evaluations, evaluations, None,
                  seq_len, schedule, walk)


def refine_tail_schedule(total_steps: int, refine_steps: int,
                         seq_len: int) -> dict:
    """legacy_v0's shipped refine mechanism (8-step backbone, 5-step tail):
    kept ONLY for v0 parity and as a labeled experimental alternative. Not
    native N-step sampling and not part of the v2 parameterization."""
    if total_steps < 2:
        raise ValueError("total_steps must be >= 2 (a schedule is steps+1 sigmas)")
    if not 1 <= refine_steps <= total_steps - 1:
        raise ValueError(
            f"refine_steps must be 1..{total_steps - 1}; got {refine_steps}")
    schedule = get_schedule(total_steps, seq_len)
    walk = schedule[total_steps - refine_steps:]
    return _facts("legacy_v0_tail", refine_steps, total_steps,
                  total_steps - refine_steps, seq_len, schedule, walk)


def split_sigmas_denoise(schedule: list[float], denoise: float) -> dict:
    """Exact mirror of SplitSigmasDenoise (nodes_custom_sampler.py:244-250).
    Fraction controls quantize at Klein's small N (banker's rounding) and
    are documented, not offered: at N=2, 0.25 is a NO-OP walk ([0.0]) and
    0.75 is a FULL walk; at N=3, 0.5 and 0.75 are identical."""
    steps = max(len(schedule) - 1, 0)
    total_steps = round(steps * denoise)  # banker's rounding, as shipped
    if total_steps == 0:
        return {"evaluations": 0, "walk_sigmas": [schedule[-1]],
                "start_sigma": schedule[-1]}
    walk = schedule[-(total_steps + 1):]
    return {"evaluations": total_steps, "walk_sigmas": walk,
            "start_sigma": walk[0]}


def model_sampling_flux_sigmas(num_steps: int, shift: float = 2.02) -> list[float]:
    """The sigma space BasicScheduler / legacy KSampler would use (constant
    ModelSamplingFlux shift). Materially different from the native schedule
    -- proof that BasicScheduler(...) is NOT native Klein sampling."""
    t = torch.linspace(1, 0, num_steps + 1)
    return [0.0 if float(x) <= 0.0 else shift / (shift + (1 / float(x) - 1))
            for x in t]


def max_backbone_steps() -> int:
    return 8


def _check_evaluations(evaluations: int) -> None:
    if not DISTILLED_STEPS_MIN <= int(evaluations) <= DISTILLED_STEPS_MAX:
        raise ValueError(
            f"evaluations must be {DISTILLED_STEPS_MIN}..{DISTILLED_STEPS_MAX} "
            "(advertised envelope; exact count honored in every mode)")


def _facts(taxonomy: str, evaluations: int, backbone: int, split: int | None,
           seq_len: int, schedule: list[float], walk: list[float]) -> dict:
    return {
        "taxonomy": taxonomy,
        "evaluations": len(walk) - 1,      # exact, recomputed from the walk
        "backbone_steps": backbone,
        "split_step": split,
        "seq_len": seq_len,
        "schedule": schedule,
        "walk_sigmas": walk,
        "start_sigma": walk[0],
        "noise_scale": abs(walk[0] - walk[-1]),
        # exact start-state composition (CONST.noise_scaling:
        # x0 = sigma*noise + (1-sigma)*latent)
        "draft_weight": 1.0 - walk[0],
    }
