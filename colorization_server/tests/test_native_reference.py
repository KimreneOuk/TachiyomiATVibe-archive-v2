"""Opt-in native reference conditioning: explicit refs also condition FLUX as
ReferenceLatents in BOTH templates. Legacy default injects nothing. Static
graph checks run against the real workflow files; no server, no GPU.
"""
import copy
import json

import cv2
import numpy as np
import pytest
from unittest.mock import patch

from conftest import make_png
from config import (
    NODE_CFG,
    PLAIN_REF_NODES,
    REFINE_REF_NODES,
    REFINE_WORKFLOW_FILE,
    WORKFLOW_FILE,
)
from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, _reference_chain

ORIGINAL = WORKFLOW_FILE.parents[2] / "manga_coloring_tool_2" / "workflow_api_img2img.json"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_plain_injection_is_verbatim_original_graph():
    template = _load(WORKFLOW_FILE)
    original = _load(ORIGINAL)
    wf = copy.deepcopy(template)
    wf.update(_reference_chain(PLAIN_REF_NODES, "reference.png"))
    wf[NODE_CFG]["inputs"]["positive"] = [PLAIN_REF_NODES["rl_pos"], 0]
    wf[NODE_CFG]["inputs"]["negative"] = [PLAIN_REF_NODES["rl_neg"], 0]
    for node in wf.values():
        if node.get("class_type") == "ImageScaleToTotalPixels":
            node["inputs"]["megapixels"] = 1.0
    for nid in PLAIN_REF_NODES.values():
        want = copy.deepcopy(original[nid])
        if nid == PLAIN_REF_NODES["image"]:
            want["inputs"]["image"] = "reference.png"
        got = {"class_type": wf[nid]["class_type"], "inputs": wf[nid]["inputs"]}
        expect = {"class_type": want["class_type"], "inputs": want["inputs"]}
        assert got == expect, nid                      # verbatim MCT2 semantics


def test_refine_injection_preserves_page_conditioning():
    for path in (REFINE_WORKFLOW_FILE, REFINE_WORKFLOW_FILE.parent / "workflow_api_refine_v2.json"):
        template = _load(path)
        wf = copy.deepcopy(template)
        wf.update(_reference_chain(REFINE_REF_NODES, "reference.png"))
        wf[NODE_CFG]["inputs"]["positive"] = [REFINE_REF_NODES["rl_pos"], 0]
        wf[NODE_CFG]["inputs"]["negative"] = [REFINE_REF_NODES["rl_neg"], 0]
        assert wf["92:79:77"]["inputs"]["latent"] == template["92:79:77"]["inputs"]["latent"]
        assert wf["92:79:76"]["inputs"]["latent"] == template["92:79:76"]["inputs"]["latent"]
        assert wf["92:84:78"]["inputs"] == template["92:84:78"]["inputs"]
        assert wf["81"]["inputs"] == template["81"]["inputs"]   # node 81 stays the page
        assert wf["92:64"]["inputs"]["latent_image"] == template["92:64"]["inputs"]["latent_image"]
        assert wf["92:63"]["inputs"]["positive"] == [REFINE_REF_NODES["rl_pos"], 0]
        assert wf["92:63"]["inputs"]["negative"] == [REFINE_REF_NODES["rl_neg"], 0]
        dangling = [f"{nid}.{k}->{v[0]}" for nid, node in wf.items()
                    for k, v in node.get("inputs", {}).items()
                    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)
                    and v[1] == 0 and v[0] not in wf]
        assert not dangling, dangling


class FakeComfy:
    server_address = "127.0.0.1:8188"

    def __init__(self):
        self.uploads = []
        self.workflow = None

    def is_healthy(self, timeout=3):
        return True

    def upload_bytes(self, raw, name_hint="image.png"):
        name = f"{len(self.uploads)}_{name_hint}"
        self.uploads.append((name, raw))
        return name

    def queue_prompt(self, wf):
        self.workflow = wf
        return "pid"

    def wait_for_output(self, pid, cancel_check=None, progress=None):
        return "out"

    def fetch_image(self, ref):
        return make_png(color=(100, 150, 200), size=(64, 64))


def _make_engine(tmp_path):
    comfy = FakeComfy()
    engine = Flux2KleinEngine(comfy, workflow_path=WORKFLOW_FILE,
                              refine_workflow_path=REFINE_WORKFLOW_FILE,
                              draft_providers={}, artifacts_runs_dir=tmp_path)
    return engine, comfy


def _ref_png():
    ref = np.zeros((80, 80, 3), dtype=np.uint8)
    ref[:40, :] = (180, 50, 40)
    ref[40:, :] = (20, 140, 220)
    ok, buf = cv2.imencode(".png", ref)
    assert ok
    return buf.tobytes()


def test_run_routes_reference_upload_and_meta(tmp_path):
    engine, comfy = _make_engine(tmp_path)
    page = make_png(color=(255, 255, 255), size=(64, 64))
    ref = _ref_png()
    params = Flux2KleinParams(native_reference=True)
    with patch("engines.cover_palette.active", return_value=_FakeCtx(_Unavailable())):
        meta, _ = engine.run(page, params, lambda d, t, l: None, refs=[ref])
    assert meta.get("native_reference") is True
    assert any(raw == ref for _, raw in comfy.uploads)       # reference uploaded
    wf = comfy.workflow
    for nid in PLAIN_REF_NODES.values():
        assert nid in wf
    assert wf[PLAIN_REF_NODES["image"]]["inputs"]["image"] in {name for name, _ in comfy.uploads}
    assert wf[NODE_CFG]["inputs"]["positive"] == [PLAIN_REF_NODES["rl_pos"], 0]


def test_legacy_default_injects_nothing(tmp_path):
    engine, comfy = _make_engine(tmp_path)
    page = make_png(color=(255, 255, 255), size=(64, 64))
    ref = _ref_png()
    with patch("engines.cover_palette.active",
               return_value=_FakeCtx(_Unavailable())):
        meta, _ = engine.run(page, Flux2KleinParams(), lambda d, t, l: None, refs=[ref])
    assert "native_reference" not in meta
    template_ids = set(_load(WORKFLOW_FILE))
    assert set(comfy.workflow) == template_ids               # graph unmodified


class _FakeCtx:
    def __init__(self, obj):
        self._obj = obj

    def __enter__(self):
        return self._obj

    def __exit__(self, *exc):
        return False


class _Unavailable:
    available = False

    def classify(self, img, bboxes):
        return []


def test_snapshot_carries_mode_and_reference_facts():
    from pipeline.run_snapshot import finalize_snapshot, make_snapshot
    snap = make_snapshot(run_id="r", pipeline="legacy_v0", submitted={},
                         image_bytes=b"page", ref_bytes=[b"ref"])
    out = finalize_snapshot(snap, meta={"palette_mode": "dominant",
                                        "native_reference": True,
                                        "refs_fingerprint": "abc"},
                            terminal_status="done")
    assert out["palette_mode"] == "dominant"
    assert out["native_reference"] is True
    assert out["fingerprints"]["refs_used"] == "abc"
    legacy = finalize_snapshot(make_snapshot(run_id="r", pipeline="legacy_v0",
                                             submitted={}, image_bytes=b"p",
                                             ref_bytes=None),
                               meta={}, terminal_status="done")
    assert "palette_mode" not in legacy and "native_reference" not in legacy


def test_parse_flux2_params_api_seam():
    from engines.flux2_klein import parse_flux2_params
    p, errors = parse_flux2_params({"f2_palette_mode": "dominant",
                                    "f2_native_reference": "true"})
    assert errors == []
    assert p.palette_mode == "dominant" and p.native_reference is True
    p, errors = parse_flux2_params({})                       # shipped defaults
    assert errors == [] and p.palette_mode == "legacy" and p.native_reference is False
    p, errors = parse_flux2_params({"f2_palette_mode": "bogus"})
    assert any("palette_mode" in e for e in errors)
    p, errors = parse_flux2_params({"f2_native_reference": "true",
                                    "f2_panel_mode": "true"})
    assert any("panel mode" in e for e in errors)            # rejected pre-queue


def test_run_rejects_unsupported_and_missing_reference(tmp_path):
    engine, comfy = _make_engine(tmp_path)
    page = make_png(color=(255, 255, 255), size=(64, 64))
    ref = _ref_png()
    with patch("engines.cover_palette.active",
               return_value=_FakeCtx(_Unavailable())):
        with pytest.raises(RuntimeError, match="panel mode"):
            engine.run(page, Flux2KleinParams(native_reference=True, panel_mode=True),
                       lambda d, t, l: None, refs=[ref])
        with pytest.raises(RuntimeError, match="requires explicit reference"):
            engine.run(page, Flux2KleinParams(native_reference=True),
                       lambda d, t, l: None, refs=None)
    assert comfy.uploads == [] and comfy.workflow is None    # nothing queued
