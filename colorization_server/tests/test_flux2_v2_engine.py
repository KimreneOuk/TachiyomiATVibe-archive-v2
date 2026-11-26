"""Engine-level v2 wiring: v2 refine runs through the real _queue_prompt path
land the sampled schedule on the right nodes and report actual applied
settings; v0 on the same harness is byte-identical to shipped."""
import io
import random

from conftest import make_png
from PIL import Image

import config
from config import WORKFLOW_FILE
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams
from pipeline.schedule import grid_tail_walk, seq_len_for_image
from test_flux2_parity import (  # reuse the shared fakes/harness
    FakeComfyClient,
    FakePaletteStore,
    PAGE,
    noop,
)

OUT_PNG = make_png(color=(90, 200, 120))
DRAFT_PNG = make_png(color=(200, 120, 40))


def make_v2_engine(tmp_path):
    client = FakeComfyClient()

    def provider(image_bytes, progress, params, palette):
        return DRAFT_PNG, {"stages": []}

    eng = Flux2KleinEngine(client, workflow_path=WORKFLOW_FILE,
                           draft_providers={"mcv2enh": provider},
                           palettes=FakePaletteStore(),
                           artifacts_runs_dir=tmp_path)
    return eng, client


def _draft_seq_len(megapixels):
    with Image.open(io.BytesIO(DRAFT_PNG)) as im:
        return seq_len_for_image(im.size[0], im.size[1], megapixels)


def test_v2_refine_native_grid_queues_backbone_tail_and_reports_sampling(tmp_path):
    random.seed(11)
    eng, comfy = make_v2_engine(tmp_path)
    p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2,
                         strength="native_grid:8", draft_chroma=0.8,
                         draft_refine=True, seed=12345)
    meta, _ = eng.run(PAGE, p, noop)
    wf = comfy.workflows[0]
    assert wf[config.NODE_STEPS]["inputs"]["steps"] == 8
    assert wf[config.NODE_SIGMA_SPLIT]["inputs"]["step"] == 6
    facts = grid_tail_walk(2, 8, _draft_seq_len(0.8))
    assert meta["sampling"]["taxonomy"] == "native_grid"
    assert meta["sampling"]["evaluations"] == 2
    assert meta["sampling"]["start_sigma"] == round(facts["start_sigma"], 4)
    assert meta["sampling"]["draft_weight"] == round(facts["draft_weight"], 4)
    assert len(meta["sampling"]["walk_sigmas"]) == 3
    assert meta["effective"]["evaluations"] == 2
    assert meta["effective"]["strength"] == "native_grid:8"
    assert meta["refine"] == {"kv_cache": False}      # no v0 from_step on v2
    assert meta["seed"] == 12345


def test_v2_refine_sigma_mode_queues_manual_sigmas(tmp_path):
    random.seed(5)
    eng, comfy = make_v2_engine(tmp_path)
    p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=4,
                         strength="sigma:0.5", draft_chroma=0.8,
                         draft_refine=True, seed=77)
    meta, _ = eng.run(PAGE, p, noop)
    wf = comfy.workflows[0]
    manual = [float(x) for x in
              wf[config.NODE_MANUAL_SIGMAS]["inputs"]["sigmas"].split(",")]
    assert len(manual) == 5 and manual[0] == 0.5 and manual[-1] == 0.0
    assert wf[config.NODE_SAMPLER]["inputs"]["sigmas"] == [
        config.NODE_MANUAL_SIGMAS, 0]
    assert meta["sampling"]["taxonomy"] == "experimental_rescaled"
    assert meta["sampling"]["evaluations"] == 4
    assert meta["sampling"]["start_sigma"] == 0.5
    assert meta["sampling"]["draft_weight"] == 0.5


def test_v0_refine_on_the_same_harness_is_unchanged(tmp_path):
    random.seed(3)
    eng, comfy = make_v2_engine(tmp_path)
    meta, _ = eng.run(PAGE, Flux2KleinParams(draft_refine=True, seed=99), noop)
    wf = comfy.workflows[0]
    assert wf[config.NODE_STEPS]["inputs"]["steps"] == 8
    assert wf[config.NODE_SIGMA_SPLIT]["inputs"]["step"] == 3
    assert meta["refine"] == {"from_step": 3, "kv_cache": False}
    assert "sampling" not in meta
    assert config.NODE_MANUAL_SIGMAS not in wf


# --- review findings F6/F7 + panel-mode latent bug ---------------------------

def test_v2_plain_pass_is_rejected_not_silently_dropped():
    """F6: v2 settings validate on the refine template only; a plain-pass
    request would advertise them while silently running the stock scheduler."""
    p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2, strength="native",
                         draft_chroma=0.8, draft_refine=False)
    errs = p.errors()
    assert any("draft-refine" in e and "draft_refine=true" in e for e in errs)
    assert not any("ships no defaults" in e for e in errs)  # spec itself is complete


def test_v2_panel_mode_is_rejected_until_per_panel_recording_exists():
    """Each panel would overwrite the run's sampling record (last panel wins);
    unsupported until per-panel schedules are recorded — rejected explicitly."""
    p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2, strength="native",
                         draft_chroma=0.8, draft_refine=True, panel_mode=True)
    errs = p.errors()
    assert any("panel mode" in e and "not recorded" in e for e in errs)


def test_v2_valid_refine_spec_hits_only_the_gate():
    p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2,
                         strength="native_grid:8", draft_chroma=0.8,
                         draft_refine=True)
    errs = p.errors()
    assert len(errs) == 1 and "unavailable" in errs[0]


def test_v2_template_drift_is_bounded_rejection_never_runtime_crash():
    """F7: template drift inside the capability check must surface as a
    normal validation error on every surface — never a 500, never a fake."""
    def drifted():
        raise RuntimeError("refine template: SplitSigmas moved")

    import engines.flux2_klein as ek
    original = ek.sampling_capabilities
    ek.sampling_capabilities = drifted
    try:
        p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2,
                             strength="native", draft_chroma=0.8,
                             draft_refine=True)
        errs = p.errors()
    finally:
        ek.sampling_capabilities = original
    joined = "; ".join(errs)
    assert "unavailable" in joined
    assert "capability check failed" in joined and "SplitSigmas" in joined


def test_v2_invalid_strength_reports_instead_of_crashing():
    """validate() reports the bad strength; the sigma-file pre-check that
    re-parses strength must not turn that report into an uncaught ValueError."""
    p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2, strength="garbage",
                         draft_chroma=0.8, draft_refine=True)
    errs = p.errors()
    assert any("strength must be" in e for e in errs)


def test_v2_panel_mode_fails_loudly_at_run_level_before_any_queue(tmp_path):
    """Defense in depth behind the params gate: even a bypassed admission
    fails before a single workflow is queued, never mis-recording samples."""
    eng, comfy = make_v2_engine(tmp_path)
    p = Flux2KleinParams(pipeline="pipeline_v2", evaluations=2, strength="native",
                         draft_chroma=0.8, draft_refine=True, panel_mode=True)
    raised = None
    try:
        eng.run(PAGE, p, noop)
    except RuntimeError as exc:
        raised = str(exc)
    assert raised is not None and "panel mode" in raised
    assert comfy.workflows == []
