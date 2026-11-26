"""Phase 2 `pipeline_v1` tests: isolated Stage 6 restoration adapter, V0-V6
parity without mutating vendored globals, legacy_v0/no-draft preservation,
verbatim raw capture pre-restore, panel mode, and genuine registry wiring.
"""
from dataclasses import replace
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_png

from engines.flux2_klein import Flux2KleinEngine, Flux2KleinParams, parse_flux2_params
from engines.image_codec import decode_bgr, encode_png_bgr
import core.postprocessor as pp_mod
import run as server_run
from pipeline.artifacts import (
    PIPELINE_LEGACY_V0,
    PIPELINE_V1,
    STAGE_FLUX_RAW,
    STAGE_INPUT_PAGE,
    get_pipeline,
)
from pipeline.clean_post import (
    RESTORATION_VARIANTS,
    SHIPPED_CONFIG,
    V1_DEFAULT_CONFIG,
    get_restoration_config,
    restore_clean,
    run_pipeline_v1,
)
from pipeline.dispatch import PipelineDispatcher
from sandbox.restoration_variants import run_variant
from studio.batch_session import studio_preflight


def _synthetic_manga_pair(w: int = 1280, h: int = 960) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic high-res (>1024 px) scan + colorized raw pair exercising ink lines,
    speech bubble interior, gutter borders, gray=234 threshold, and midtone color."""
    page = np.full((h, w, 3), 185, dtype=np.uint8)
    # White gutters around border
    page[:40, :] = 250
    page[-40:, :] = 248
    page[:, :40] = 249
    page[:, -40:] = 250
    # Interior speech bubble (white interior with dark ink border)
    cv2.rectangle(page, (140, 120), (420, 320), (242, 242, 242), thickness=-1)
    cv2.rectangle(page, (140, 120), (420, 320), (20, 20, 20), thickness=4)
    # Crossed diagonal ink strokes and a gray=234 patch
    cv2.line(page, (100, 400), (1100, 860), (25, 25, 25), thickness=5)
    cv2.line(page, (500, 150), (900, 750), (40, 40, 40), thickness=3)
    page[500:620, 600:760] = (234, 234, 234)
    page[650:820, 200:500] = (140, 140, 140)

    # Colorized raw output with vivid color bleed across edges and bubbles
    raw = np.full((h, w, 3), (70, 175, 225), dtype=np.uint8)
    raw[:h // 2, :w // 2] = (210, 95, 65)
    raw[300:700, 400:950] = (90, 210, 130)
    # Slight bleed inside lines/bubbles so restoration has observable effect
    cv2.circle(raw, (280, 220), 60, (60, 110, 230), thickness=-1)
    return page, raw


class RecordingComfy:
    server_address = "fake:8188"

    def __init__(self, raw_png: bytes):
        self.raw_png = raw_png
        self.workflows = []
        self.uploads = []

    def is_healthy(self, timeout=5.0):
        return True

    def upload_bytes(self, data, name_hint="input.png"):
        self.uploads.append((name_hint, data))
        return name_hint

    def queue_prompt(self, workflow):
        self.workflows.append(workflow)
        return "pid-1"

    def wait_for_output(self, prompt_id, cancel_check=None, progress=None):
        return {"filename": "out.png", "type": "output"}

    def fetch_image(self, img):
        return self.raw_png

    def free_memory(self):
        pass


def noop(*_a, **_k):
    pass


def test_restore_clean_parity_v0_to_v6_without_mutating_vendored_global():
    page_bgr, raw_bgr = _synthetic_manga_pair(1280, 960)
    assert pp_mod._GUIDED_FILTER_MAX_EDGE == 1024

    pairs = [
        ("V0", SHIPPED_CONFIG),
        ("V1", RESTORATION_VARIANTS["filter_native"]),
        ("V2", RESTORATION_VARIANTS["filter_off"]),
        ("V3", RESTORATION_VARIANTS["undilated_mask"]),
        ("V4", RESTORATION_VARIANTS["soft_paste"]),
        ("V5", RESTORATION_VARIANTS["flux_l"]),
        ("V6", RESTORATION_VARIANTS["no_paper_fade"]),
    ]
    for vid, cfg in pairs:
        expected = run_variant(vid, raw_bgr, page_bgr)
        actual = restore_clean(raw_bgr, page_bgr, cfg)
        assert np.array_equal(actual, expected), f"parity mismatch on {vid}"
        # Vendored module constant must remain completely untouched
        assert pp_mod._GUIDED_FILTER_MAX_EDGE == 1024

    # High-res native vs 1024-capped actually differ on >1024 px input
    assert not np.array_equal(
        restore_clean(raw_bgr, page_bgr, RESTORATION_VARIANTS["shipped"]),
        restore_clean(raw_bgr, page_bgr, RESTORATION_VARIANTS["filter_native"]),
    )


def test_restoration_variant_lookup_and_v1_default_contract():
    # "Never undo what flux did": unset runs resolve to the bypass profile…
    assert V1_DEFAULT_CONFIG is RESTORATION_VARIANTS["raw_flux"]
    assert V1_DEFAULT_CONFIG.bypass is True
    assert V1_DEFAULT_CONFIG.apply_without_draft is False
    # …while the shipped parity baseline stays selectable as explicit opt-out.
    assert get_restoration_config("shipped") == SHIPPED_CONFIG
    assert get_restoration_config("Filter_Native").filter_max_edge is None
    assert get_restoration_config("filter_off").guided_filter is False
    assert get_restoration_config("flux_l").l_channel is False
    with pytest.raises(KeyError):
        get_restoration_config("unknown_variant")


def test_composite_variant_matches_tested_knobs_and_behaves_as_named():
    composite = get_restoration_config("flux_l_undilated_nofade")
    assert composite == replace(SHIPPED_CONFIG, l_channel=False,
                                paste_line_dilate=0, paper_fade=False)

    page_bgr, raw_bgr = _synthetic_manga_pair(256, 256)
    out = restore_clean(raw_bgr, page_bgr, composite)
    shipped = restore_clean(raw_bgr, page_bgr, SHIPPED_CONFIG)
    assert not np.array_equal(out, shipped)
    # Every named axis contributes: the composite differs from each one-axis variant
    for key in ("flux_l", "undilated_mask", "no_paper_fade"):
        assert not np.array_equal(
            out, restore_clean(raw_bgr, page_bgr, RESTORATION_VARIANTS[key]))

    # Byte parity with the sandbox-tested knob combination (l off, dilate 0, no fade)
    from sandbox.restoration_variants import Knobs, restore_knobbed
    knobs = replace(Knobs(), line_dilate=0, l_channel=False, paper_fade=False)
    assert np.array_equal(out, restore_knobbed(raw_bgr, page_bgr, knobs))

    # Undilated paste exactness: ink/bubble/gutter pixels are the scan's own pixels
    from core import masks
    from engines.draft_chroma import LINE_GRAY
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    scan = (masks.lineart_mask(gray, LINE_GRAY, dilate=0)
            | masks.bubble_mask(gray) | masks.gutter_mask(gray))
    assert scan.any()
    assert np.array_equal(out[scan], page_bgr[scan])


def test_raw_flux_variant_delivers_verbatim_bytes_and_records_bypass(tmp_path):
    page_bgr, raw_bgr = _synthetic_manga_pair(128, 128)
    page_png = encode_png_bgr(page_bgr)
    raw_png = encode_png_bgr(raw_bgr)
    draft_png = encode_png_bgr(raw_bgr)

    def fake_draft(img_bytes, progress, params, palette):
        return draft_png, {"engine": "mcv2enh", "stages": []}

    eng = Flux2KleinEngine(RecordingComfy(raw_png),
                           draft_providers={"mcv2enh": fake_draft},
                           artifacts_runs_dir=tmp_path)
    p = Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=True, seed=3,
                         restoration_variant="raw_flux")
    assert p.errors() == []
    meta, out = run_pipeline_v1(eng, page_png, p, noop)
    # "Never undo what flux did": the delivered bytes ARE the fetched FLUX bytes
    assert out == raw_png
    assert meta["restoration_profile"]["variant"] == "raw_flux"
    assert meta["restoration_profile"]["bypass"] is True
    assert "ink_restore" not in meta["artifacts"]["wall_secs"]
    raw_entry = [e for e in meta["artifacts"]["captured"] if e["stage"] == STAGE_FLUX_RAW][0]
    assert raw_entry["bytes"] == len(raw_png)

    # legacy_v0 on the same engine still restores (baseline preserved)
    _, out_v0 = eng.run(page_png, Flux2KleinParams(draft_refine=True, seed=3), noop)
    assert out_v0 != raw_png

    # Direct restore_clean on a bypass config is a loud error, never shipped processing
    with pytest.raises(ValueError):
        restore_clean(raw_bgr, page_bgr, get_restoration_config("raw_flux"))

    # Plain pass keeps its refine-only scope: untouched, honest profile
    meta_plain, out_plain = run_pipeline_v1(
        eng, page_png,
        Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=False, seed=3,
                         restoration_variant="raw_flux"), noop)
    assert out_plain == raw_png
    assert meta_plain["restoration_profile"]["bypass"] is True


def test_pipeline_v1_draft_refine_isolates_stage6_and_captures_raw_verbatim(tmp_path):
    page_bgr, raw_bgr = _synthetic_manga_pair(256, 256)
    page_png = encode_png_bgr(page_bgr)
    raw_png = encode_png_bgr(raw_bgr)
    draft_png = encode_png_bgr(raw_bgr)

    comfy_v0 = RecordingComfy(raw_png)
    comfy_v1 = RecordingComfy(raw_png)

    def fake_draft(img_bytes, progress, params, palette):
        return draft_png, {"engine": "mcv2enh", "stages": []}

    eng_v0 = Flux2KleinEngine(comfy_v0, draft_providers={"mcv2enh": fake_draft},
                              artifacts_runs_dir=tmp_path / "v0")
    eng_v1 = Flux2KleinEngine(comfy_v1, draft_providers={"mcv2enh": fake_draft},
                              artifacts_runs_dir=tmp_path / "v1")

    p_v0 = Flux2KleinParams(pipeline=PIPELINE_LEGACY_V0, draft_refine=True, seed=42)
    p_v1 = Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=True, seed=42)

    meta_v0, out_v0 = eng_v0.run(page_png, p_v0, noop)
    meta_v1, out_v1 = run_pipeline_v1(
        eng_v1, page_png, p_v1, noop,
        config=RESTORATION_VARIANTS["filter_off"],
    )

    # Draft + FLUX workflow stayed identical (only Stage 6 changed)
    assert meta_v0["workflow_sha256s"] == meta_v1["workflow_sha256s"]
    assert meta_v1["pipeline"] == PIPELINE_V1
    assert meta_v1["artifacts"]["pipeline"] == PIPELINE_V1
    assert "ink_restore" in meta_v1["artifacts"]["wall_secs"]
    assert meta_v1["restoration_profile"]["guided_filter"] is False

    # STAGE_FLUX_RAW is captured verbatim BEFORE Stage 6 restoration
    raw_entry = [e for e in meta_v1["artifacts"]["captured"] if e["stage"] == STAGE_FLUX_RAW][0]
    assert (tmp_path / "v1" / raw_entry["url"].rsplit("/", 1)[-1]).read_bytes() == raw_png
    assert out_v1 != raw_png
    assert np.array_equal(
        decode_bgr(out_v1),
        restore_clean(raw_bgr, page_bgr, RESTORATION_VARIANTS["filter_off"]),
    )
    # Different Stage 6 config diverges from legacy_v0 output while V0 stays intact
    assert out_v1 != out_v0


def test_pipeline_v1_preserves_no_draft_behavior_by_default_and_allows_explicit_opt_in(tmp_path):
    page_bgr, raw_bgr = _synthetic_manga_pair(128, 128)
    page_png = encode_png_bgr(page_bgr)
    raw_png = encode_png_bgr(raw_bgr)

    eng = Flux2KleinEngine(RecordingComfy(raw_png), artifacts_runs_dir=tmp_path)

    # Default V1 (apply_without_draft=False): no-draft pass is NOT altered
    meta_default, out_default = run_pipeline_v1(
        eng, page_png, Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=False, seed=7), noop,
        config=RESTORATION_VARIANTS["filter_off"],
    )
    assert out_default == raw_png
    assert "ink_restore" not in meta_default["artifacts"].get("wall_secs", {})
    assert meta_default["restoration_profile"]["apply_without_draft"] is False

    # Explicit experimental opt-in (apply_without_draft=True): restores no-draft pass
    # while still capturing verbatim pre-restore flux_raw
    exp_cfg = replace(RESTORATION_VARIANTS["flux_l"], apply_without_draft=True)
    meta_opt, out_opt = run_pipeline_v1(
        eng, page_png, Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=False, seed=7), noop,
        config=exp_cfg,
    )
    assert out_opt != raw_png
    assert "ink_restore" in meta_opt["artifacts"]["wall_secs"]
    assert meta_opt["restoration_profile"]["apply_without_draft"] is True
    raw_entry = [e for e in meta_opt["artifacts"]["captured"] if e["stage"] == STAGE_FLUX_RAW][0]
    assert (tmp_path / raw_entry["url"].rsplit("/", 1)[-1]).read_bytes() == raw_png
    assert np.array_equal(decode_bgr(out_opt), restore_clean(raw_bgr, page_bgr, exp_cfg))

    # Subsequent legacy_v0 call on the SAME engine instance stays completely stateless/unchanged
    _, out_legacy = eng.run(
        page_png, Flux2KleinParams(pipeline=PIPELINE_LEGACY_V0, draft_refine=False, seed=7), noop
    )
    assert out_legacy == raw_png


# --- per-run restoration_variant selection (single-source catalog) -----------

def test_restoration_variant_requires_pipeline_v1():
    p = Flux2KleinParams(restoration_variant="shipped")
    assert any("restoration_variant requires pipeline 'pipeline_v1'" in e
               for e in p.errors())
    # unset stays clean on the default pipeline (compat: v0 untouched)
    assert Flux2KleinParams().errors() == []


def test_restoration_variant_unknown_name_rejected_with_known_list():
    p = Flux2KleinParams(pipeline=PIPELINE_V1, restoration_variant="nope")
    errs = p.errors()
    assert any("unknown restoration variant 'nope'" in e and "known:" in e
               for e in errs)
    assert not any("unavailable" in e for e in errs)  # v1 itself is available


def test_restoration_variant_resolves_from_params_and_echoes_applied_name(tmp_path):
    page_bgr, raw_bgr = _synthetic_manga_pair(128, 128)
    page_png = encode_png_bgr(page_bgr)
    raw_png = encode_png_bgr(raw_bgr)
    draft_png = encode_png_bgr(raw_bgr)

    def fake_draft(img_bytes, progress, params, palette):
        return draft_png, {"engine": "mcv2enh", "stages": []}

    eng = Flux2KleinEngine(RecordingComfy(raw_png),
                           draft_providers={"mcv2enh": fake_draft},
                           artifacts_runs_dir=tmp_path)

    # Variant selected on params (the production dispatch path — no explicit
    # config): the refine pass applies the catalog profile, applied name +
    # axes recorded.
    meta, out = run_pipeline_v1(
        eng, page_png,
        Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=True, seed=7,
                         restoration_variant="Flux_L"), noop)
    assert meta["restoration_profile"]["variant"] == "flux_l"
    assert meta["restoration_profile"]["l_channel"] is False
    assert np.array_equal(
        decode_bgr(out),
        restore_clean(raw_bgr, page_bgr, RESTORATION_VARIANTS["flux_l"]))

    # Unset = raw_flux ("never undo what flux did"): verbatim delivery, with
    # telemetry that distinguishes the default resolution from a selection.
    meta_unset, out_unset = run_pipeline_v1(
        eng, page_png,
        Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=False, seed=7), noop)
    assert meta_unset["restoration_profile"]["variant"] == "raw_flux"
    assert meta_unset["restoration_profile"]["defaulted"] is True
    assert out_unset == raw_png          # bypass: untouched regardless of mode

    # Explicit config injection (tests/direct callers) records "custom".
    meta_custom, _ = run_pipeline_v1(
        eng, page_png,
        Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=False, seed=7), noop,
        config=RESTORATION_VARIANTS["filter_native"])
    assert meta_custom["restoration_profile"]["variant"] == "custom"


def test_unset_variant_defaults_to_raw_flux_and_shipped_stays_explicit(tmp_path):
    """User directive 'Never undo what flux did': the unset pipeline_v1 refine
    run delivers the fetched FLUX bytes verbatim (defaulted telemetry), while
    an explicit 'shipped' selection still restores as the comparison baseline."""
    page_bgr, raw_bgr = _synthetic_manga_pair(128, 128)
    page_png = encode_png_bgr(page_bgr)
    raw_png = encode_png_bgr(raw_bgr)

    def fake_draft(img_bytes, progress, params, palette):
        return encode_png_bgr(raw_bgr), {"engine": "mcv2enh", "stages": []}

    eng = Flux2KleinEngine(RecordingComfy(raw_png),
                           draft_providers={"mcv2enh": fake_draft},
                           artifacts_runs_dir=tmp_path)

    meta_def, out_def = run_pipeline_v1(
        eng, page_png,
        Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=True, seed=3), noop)
    assert out_def == raw_png
    prof = meta_def["restoration_profile"]
    assert (prof["variant"], prof["bypass"], prof["defaulted"]) == \
        ("raw_flux", True, True)

    meta_ship, out_ship = run_pipeline_v1(
        eng, page_png,
        Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=True, seed=3,
                         restoration_variant="shipped"), noop)
    assert out_ship != raw_png           # explicit opt-out restores
    prof_s = meta_ship["restoration_profile"]
    assert (prof_s["variant"], prof_s["defaulted"]) == ("shipped", False)

    # legacy_v0 on the same engine is untouched by the v1 default: still restores
    _, out_v0 = eng.run(page_png, Flux2KleinParams(draft_refine=True, seed=3), noop)
    assert out_v0 != raw_png


def test_catalog_publishes_v1_restoration_variants_from_the_single_source():
    from dataclasses import fields as dc_fields

    from pipeline.artifacts import pipelines_catalog
    from pipeline.clean_post import RESTORATION_VARIANTS, RestorationConfig, SHIPPED_CONFIG

    v1 = [e for e in pipelines_catalog() if e["id"] == PIPELINE_V1][0]
    block = v1["restoration_variants"]
    assert block["default"] == "raw_flux"
    served = {v["key"]: v for v in block["variants"]}
    assert set(served) == set(RESTORATION_VARIANTS)          # no duplicated names
    assert served["raw_flux"]["status"] == "default"
    assert served["shipped"]["changes"] == {}
    axes = [f.name for f in dc_fields(RestorationConfig)]
    for key, v in served.items():
        # binary vocabulary: exactly one default, everything else experimental
        assert v["status"] == ("default" if key == block["default"]
                               else "experimental")
        # changes are computed from the real config deltas, not literals
        expected = {a: getattr(RESTORATION_VARIANTS[key], a) for a in axes
                    if getattr(RESTORATION_VARIANTS[key], a) != getattr(SHIPPED_CONFIG, a)}
        assert v["changes"] == expected
    # factual axes only: no evaluative wording can enter a computed delta
    for v in block["variants"]:
        assert set(v) == {"key", "status", "changes"}


def test_pipeline_v1_panel_mode_passes_restore_fn_and_captures_panel_raws(tmp_path):
    page_bgr, raw_panel_bgr = _synthetic_manga_pair(128, 128)
    page_png = encode_png_bgr(page_bgr)
    raw_panel_png = encode_png_bgr(raw_panel_bgr[:32, :64])
    draft_png = encode_png_bgr(page_bgr)

    seen_calls = []

    def tracking_restore(raw_crop, page_crop, is_refine):
        seen_calls.append((raw_crop.shape, page_crop.shape, is_refine))
        return restore_clean(raw_crop, page_crop, RESTORATION_VARIANTS["undilated_mask"])

    def fake_draft(img_bytes, progress, params, palette):
        return draft_png, {"engine": "mcv2enh", "stages": []}

    eng = Flux2KleinEngine(
        RecordingComfy(raw_panel_png),
        panel_detector=lambda _img: {"panels": [
            {"x": 0, "y": 0, "width": 64, "height": 32},
            {"x": 0, "y": 64, "width": 64, "height": 32},
        ]},
        draft_providers={"mcv2enh": fake_draft},
        artifacts_runs_dir=tmp_path,
    )
    p = Flux2KleinParams(pipeline=PIPELINE_V1, draft_refine=True, panel_mode=True, seed=9)
    meta, _ = eng.run(page_png, p, noop, restore_fn=tracking_restore)

    assert len(seen_calls) == 2
    assert all(is_ref is True for _, _, is_ref in seen_calls)
    stages = [e["stage"] for e in meta["artifacts"]["captured"]]
    assert stages == [STAGE_INPUT_PAGE, f"{STAGE_FLUX_RAW}_panel_1", f"{STAGE_FLUX_RAW}_panel_2"]
    for entry in meta["artifacts"]["captured"][1:]:
        assert (tmp_path / entry["url"].rsplit("/", 1)[-1]).read_bytes() == raw_panel_png
    assert "ink_restore" in meta["artifacts"]["wall_secs"]


def test_genuine_registry_wiring_in_build_and_preflight(monkeypatch, tmp_path):
    spec = get_pipeline(PIPELINE_V1)
    assert spec.available is True and spec.experimental is True

    dispatcher = PipelineDispatcher()
    dispatcher.register(PIPELINE_LEGACY_V0, lambda *a, **k: ({"pipeline": PIPELINE_LEGACY_V0}, b"v0"))
    dispatcher.register(PIPELINE_V1, lambda *a, **k: ({"pipeline": PIPELINE_V1}, b"v1"))
    assert studio_preflight(
        dispatcher, pipeline=PIPELINE_V1, seed="", steps=2, cfg=1.0,
        megapixels=1.0, unet_name=None, encoder_name=None,
        draft_source="mcv2enh", draft_style="neutral",
    ) == []
    assert parse_flux2_params({"f2_pipeline": PIPELINE_V1})[1] == []

    monkeypatch.setenv("CS_MOCK_ENGINES", "1")
    monkeypatch.setattr(server_run, "RUNS_DIR", tmp_path)
    app, _ = server_run.build()
    with TestClient(app) as client:
        caps = client.get("/api/lan/v1/capabilities").json()
        by_id = {p["id"]: p for p in caps["pipelines"]}
        assert by_id[PIPELINE_LEGACY_V0]["available"] is True
        assert by_id[PIPELINE_LEGACY_V0]["experimental"] is False
        assert by_id[PIPELINE_V1]["available"] is True
        assert by_id[PIPELINE_V1]["experimental"] is True

        bench_caps = client.get("/api/bench/engines").json()
        assert bench_caps["pipelines"] == caps["pipelines"]

        # Mock submit through BenchApi exercises run.py's registered PIPELINE_V1 runner
        resp = client.post(
            "/api/bench/jobs",
            files={"image": ("page.png", make_png(), "image/png")},
            data={"engines": "flux2klein", "f2_pipeline": PIPELINE_V1},
        )
        assert resp.status_code == 200, resp.text
        job_id = resp.json()["jobs"]["flux2klein"]
        rec = {}
        for _ in range(40):
            rec = client.get(f"/api/bench/jobs/{job_id}").json()
            if rec["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert rec["status"] == "done", rec
        assert rec["result"]["pipeline"] == PIPELINE_V1
        assert "restoration_profile" in rec["result"]
