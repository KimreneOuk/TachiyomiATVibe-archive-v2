"""RunArtifacts + pipeline registry: verbatim capture, honest unavailability,
typed forward-compatible schemas (Phase 1 + Phase 2 contract).
"""
import json

import pytest

from conftest import make_png

from pipeline.artifacts import (
    PIPELINE_LEGACY_V0,
    PIPELINE_REGISTRY,
    PIPELINE_V1,
    CharacterBank,
    CharacterProfile,
    CharacterSwatch,
    HintDot,
    HintSet,
    PageAnalysis,
    PanelBox,
    PipelineConfig,
    RunArtifacts,
    STAGE_FLUX_RAW,
    STAGE_MCV2_PREPARED,
    STAGE_MCV2_RAW,
    get_pipeline,
    pipelines_catalog,
)

PNG = make_png()


def test_capture_writes_exact_bytes_flat_names(tmp_path):
    sink = RunArtifacts(tmp_path, run_id="abcd1234")
    sink.capture_flux_raw(PNG)
    name = f"{STAGE_FLUX_RAW}_abcd1234.png"
    assert (tmp_path / name).read_bytes() == PNG  # verbatim, no re-encode
    entry = sink.manifest()["captured"][0]
    assert entry["stage"] == STAGE_FLUX_RAW
    assert entry["url"] == f"/runs/{name}"
    assert entry["bytes"] == len(PNG)


def test_manifest_full_mode_shape(tmp_path):
    sink = RunArtifacts(tmp_path)
    sink.set_page_mode("full")
    sink.record_seed(12345)
    sink.capture_flux_raw(PNG)
    sink.add_timing("generate", 1.5)
    sink.add_timing("generate", 0.25)
    sink.mark_unavailable("gpu_peak", "separate process")
    m = sink.manifest()
    assert m["pipeline"] == "legacy_v0" and m["page_mode"] == "full"
    assert m["seed"] == 12345
    assert m["wall_secs"] == {"generate": 1.75}  # accumulated, honest
    assert m["unavailable"] == {"gpu_peak": "separate process"}
    json.dumps(m)  # manifest must be JSON-safe for meta/history


def test_panel_mode_no_full_raw_no_fabrication(tmp_path):
    sink = RunArtifacts(tmp_path, run_id="abcd1234")
    sink.set_page_mode("panel")
    sink.record_seed(1)
    sink.record_seed(2)
    sink.capture_flux_raw(PNG)
    sink.capture_flux_raw(PNG)
    m = sink.manifest()
    stages = [e["stage"] for e in m["captured"]]
    assert stages == [f"{STAGE_FLUX_RAW}_panel_1", f"{STAGE_FLUX_RAW}_panel_2"]
    assert STAGE_FLUX_RAW not in stages          # no fabricated full-page raw
    assert "seed" not in m
    assert m["panel_seeds"] == {"1": 1, "2": 2}


def test_capture_failure_recorded_never_raised(tmp_path):
    occupied = tmp_path / "occupied"
    occupied.write_bytes(b"not a dir")           # writes under this path fail
    sink = RunArtifacts(occupied)
    sink.capture_flux_raw(PNG)
    entry = sink.manifest()["captured"][0]
    assert entry["stage"] == STAGE_FLUX_RAW
    assert "capture_error" in entry and "url" not in entry


def test_register_existing_missing_file_is_capture_error(tmp_path):
    sink = RunArtifacts(tmp_path)
    sink.register_existing(STAGE_MCV2_RAW, "/runs/absent.png", label="mcv2_draft")
    entry = sink.manifest()["captured"][0]
    assert entry["stage"] == STAGE_MCV2_RAW and "capture_error" in entry


def test_register_existing_real_file(tmp_path):
    (tmp_path / "draftstages_x_mcv2_draft.png").write_bytes(PNG)
    sink = RunArtifacts(tmp_path)
    sink.register_existing(STAGE_MCV2_RAW, "/runs/draftstages_x_mcv2_draft.png",
                          label="mcv2_draft")
    entry = sink.manifest()["captured"][0]
    assert entry["bytes"] == len(PNG) and entry["label"] == "mcv2_draft"


def test_register_existing_empty_url(tmp_path):
    sink = RunArtifacts(tmp_path)
    sink.register_existing(STAGE_MCV2_PREPARED, "")
    assert "capture_error" in sink.manifest()["captured"][0]


def test_registry_legacy_v0_and_experimental_v1_available_v2_v3_not():
    legacy = get_pipeline(PIPELINE_LEGACY_V0)
    assert legacy.available is True and legacy.experimental is False
    cfg = legacy.config
    assert isinstance(cfg, PipelineConfig)
    # shipped defaults preserved verbatim
    assert cfg.engine == "nvfp4" and cfg.encoder == "fp4"
    assert cfg.prompt == ("colour, high-quality, high-definition, "
                          "high-resolution, accuracy, consistency")
    assert (cfg.steps, cfg.megapixels, cfg.cfg) == (2, 1.0, 1.0)

    v1 = get_pipeline(PIPELINE_V1)
    assert v1.available is True and v1.experimental is True
    assert v1.unavailable_reason == ""

    for pid in ("pipeline_v2", "pipeline_v3"):
        spec = PIPELINE_REGISTRY[pid]
        assert spec.available is False and spec.unavailable_reason

    catalog = {entry["id"]: entry for entry in pipelines_catalog()}
    assert catalog[PIPELINE_LEGACY_V0]["experimental"] is False
    assert catalog[PIPELINE_V1]["available"] is True
    assert catalog[PIPELINE_V1]["experimental"] is True


def test_get_pipeline_unknown_is_keyerror():
    with pytest.raises(KeyError):
        get_pipeline("v9")


def test_page_analysis_roundtrip():
    pa = PageAnalysis(page_w=200, page_h=400,
                      panels=[PanelBox(x=1, y=2, width=3, height=4)], detector="onnx")
    assert PageAnalysis.from_dict(json.loads(json.dumps(pa.to_dict()))) == pa


def test_hint_set_roundtrip():
    hs = HintSet(page_w=64, page_h=64, source="clip",
                 points=[HintDot(x=0.5, y=0.25, rgb=(255, 128, 0), patch=7, label="hair")])
    assert HintSet.from_dict(json.loads(json.dumps(hs.to_dict()))) == hs


def test_character_bank_roundtrip():
    bank = CharacterBank(scope="chapter-12", characters=[
        CharacterProfile(name="hero", refs=2,
                         swatches=[CharacterSwatch(rgb=(200, 120, 90),
                                                   hex="#c8785a", weight=0.9,
                                                   label="hair")]),
    ])
    assert CharacterBank.from_dict(json.loads(json.dumps(bank.to_dict()))) == bank
