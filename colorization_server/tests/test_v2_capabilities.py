"""Capability adapter tests: derive from the REAL repo workflows and fail
loudly on drift (mutated copies in tmp_path)."""
import json
from pathlib import Path

import pytest

import config
from pipeline.capabilities import MANUAL_SIGMAS_NODE, sampling_capabilities


@pytest.fixture
def wf_pair(tmp_path):
    for name in ("workflow_api_img2img.json", "workflow_api_refine.json"):
        src = Path(config.PACKAGE_DIR) / "workflows" / name
        (tmp_path / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path


def test_capabilities_build_from_real_templates():
    caps = sampling_capabilities()
    assert caps["scheduler"]["distilled_steps"] == "1..4"
    assert caps["scheduler"]["schema_steps"] == "1..4096"
    assert caps["refine_pass_v2"]["evaluations_bounds"] == [1, 4]
    assert caps["refine_pass_v2"]["backbone_bounds"] == [2, 8]
    assert caps["legacy_v0_refine"]["refine_backbone_steps"] == 8
    assert caps["refine_pass_v2"]["evaluations"].startswith("exact 1..4")
    assert set(caps["refine_pass_v2"]["strength_modes"]) == {
        "native", "native_grid", "experimental_rescaled"}
    assert "pending baseline" in caps["refine_pass_v2"]["defaults"]
    assert caps["integration"]["manual_sigmas_node"] == MANUAL_SIGMAS_NODE


def _write(tmp_path, name, wf):
    (tmp_path / name).write_text(json.dumps(wf), encoding="utf-8")


def _mutate(tmp_path, name, fn):
    wf = json.loads((tmp_path / name).read_text(encoding="utf-8"))
    fn(wf)
    _write(tmp_path, name, wf)


def test_scheduler_node_moved_fails_loudly(wf_pair):
    _mutate(wf_pair, "workflow_api_img2img.json",
            lambda wf: wf["92:62"].__setitem__("class_type", "KSampler"))
    with pytest.raises(RuntimeError, match="Flux2Scheduler moved"):
        sampling_capabilities(wf_pair)


def test_getimagesize_rewired_fails_loudly(wf_pair):
    _mutate(wf_pair, "workflow_api_img2img.json",
            lambda wf: wf["92:62"]["inputs"].__setitem__("width", 1024))
    with pytest.raises(RuntimeError, match="GetImageSize"):
        sampling_capabilities(wf_pair)


def test_split_sigmas_removed_fails_loudly(wf_pair):
    _mutate(wf_pair, "workflow_api_refine.json",
            lambda wf: wf.pop("92:87"))
    with pytest.raises(RuntimeError, match="SplitSigmas moved"):
        sampling_capabilities(wf_pair)


def test_sampler_wiring_changed_fails_loudly(wf_pair):
    _mutate(wf_pair, "workflow_api_refine.json",
            lambda wf: wf["92:64"]["inputs"].__setitem__("sigmas", ["92:62", 0]))
    with pytest.raises(RuntimeError, match="no longer consumes SplitSigmas"):
        sampling_capabilities(wf_pair)


def test_manual_sigmas_node_no_longer_free_fails_loudly(wf_pair):
    _mutate(wf_pair, "workflow_api_refine.json",
            lambda wf: wf.__setitem__(MANUAL_SIGMAS_NODE, {"class_type": "X",
                                                           "inputs": {}}))
    with pytest.raises(RuntimeError, match="no longer free"):
        sampling_capabilities(wf_pair)
