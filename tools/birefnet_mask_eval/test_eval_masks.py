"""Offline unit and smoke tests for the BiRefNet evaluation harness."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HARNESS_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import distill_mask  # noqa: E402
import eval_masks  # noqa: E402
import hayai_inpaint  # noqa: E402
import pipeline_bridge  # noqa: E402
import server  # noqa: E402
import setup_model  # noqa: E402


MOCK_PREDICT_PY = """
import numpy as np

def load_model(variant="coverage", device="cpu", root=None):
    return {"variant": variant, "device": device, "root": str(root)}

def predict_mask(model, rgb):
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
    h, w = rgb.shape[:2]
    # Simulate an empty mask when the crop is completely white (e.g., upper-left pixel is 254).
    if int(rgb[0, 0, 0]) == 254:
        return np.zeros((h, w), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    y1, y2 = max(0, h // 4), max(1, (3 * h) // 4)
    x1, x2 = max(0, w // 4), max(1, (3 * w) // 4)
    if model["variant"] == "glyph":
        y1, y2 = max(0, h // 3), max(1, (2 * h) // 3)
        x1, x2 = max(0, w // 3), max(1, (2 * w) // 3)
    mask[y1:y2, x1:x2] = 255
    return mask
"""


class TestEvalMasksHarness(unittest.TestCase):
    def test_setup_model_plan(self) -> None:
        plan = setup_model.build_download_plan(
            variants="both", with_detector=True, with_paddle_det=True, with_aot=True, with_hayai=True, with_distill=True
        )
        local_names = [item[3] for item in plan]
        self.assertIn("config.json", local_names)
        self.assertIn("modeling.py", local_names)
        self.assertIn("predict.py", local_names)
        self.assertIn("manga-text-mask-birefnet-coverage.safetensors", local_names)
        self.assertIn("manga-text-mask-birefnet-glyph.safetensors", local_names)
        self.assertIn("detector-v4-s_int8.onnx", local_names)
        self.assertIn("manga_det_v0.2_fp16.onnx", local_names)
        self.assertIn("aot.onnx", local_names)
        self.assertIn("hayai/hayai_inpaint_nano_512.onnx", local_names)
        self.assertIn("hayai/config.json", local_names)
        self.assertIn("distill/comic-text-mask-distill-int8.onnx", local_names)
        self.assertIn("distill/config.json", local_names)
        self.assertIn("distill/LICENSE", local_names)
        self.assertIn("distill/THIRD_PARTY_NOTICES.md", local_names)

    def test_distill_letterbox_small_and_extreme_aspect_split(self) -> None:
        class MockDistillSession:
            def __init__(self) -> None:
                self.calls = 0

            def run(self, outputs, feeds):
                self.calls += 1
                img = feeds["image"]
                self.assert_dtype = img.dtype
                self.assert_shape = img.shape
                # Predict foreground where pixel intensity < 128
                prob = np.where(img[:, 0] < 128, 0.9, 0.1).astype(np.float32)[:, None, :, :]
                return [prob]

        sess = MockDistillSession()
        masker = distill_mask.DistillTextMaskOnnxPy(Path("mock_distill.onnx"), session=sess)

        # Tiny <32px crop should pad internally and return exact (16, 40) mask
        tiny = np.full((16, 40, 3), 240, dtype=np.uint8)
        tiny[4:12, 10:30] = 20
        m_tiny = masker.predict_crop(tiny)
        self.assertEqual(m_tiny.shape, (16, 40))
        self.assertEqual(sess.calls, 1)
        self.assertEqual(sess.assert_dtype, np.uint8)
        self.assertEqual(sess.assert_shape, (1, 3, 256, 256))
        self.assertGreater(int(np.count_nonzero(m_tiny[5:11, 12:28])), 0)

        # Extreme >6:1 strip (24x240) should split into multiple overlapping windows
        sess.calls = 0
        strip = np.full((24, 240, 3), 240, dtype=np.uint8)
        strip[6:18, 20:220] = 15
        m_strip = masker.predict_crop(strip)
        self.assertEqual(m_strip.shape, (24, 240))
        self.assertGreater(sess.calls, 1)
        self.assertGreater(int(np.count_nonzero(m_strip[8:16, 25:215])), 0)

    def test_server_multi_mask_inpaint_comparison(self) -> None:
        class MockDistillSession:
            def run(self, outputs, feeds):
                img = feeds["image"]
                prob = np.where(img[:, 0] > 0, 0.9, 0.0).astype(np.float32)[:, None, :, :]
                return [prob]

        class MockHayaiSession:
            def run(self, outputs, feeds):
                img = feeds["img"]
                hm = feeds["hole_mask"]
                out = np.where(hm > 0.5, 0.95, img)
                return [out.astype(np.float32)]

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            (wdir / "predict.py").write_text(MOCK_PREDICT_PY, encoding="utf-8")
            rgb = np.full((200, 200, 3), 80, dtype=np.uint8)
            state = server.EvalEngineState(wdir, device="cpu")
            state.distill_masker = distill_mask.DistillTextMaskOnnxPy(
                Path("mock_distill.onnx"), session=MockDistillSession()
            )
            state.hayai_inpainter = hayai_inpaint.HayaiInpaintOnnxPy(
                Path("mock_hayai.onnx"), crop_size=512, device="cpu", session=MockHayaiSession()
            )
            res = server.run_pipeline(
                state,
                {
                    "image_b64": server.encode_rgb_b64(rgb),
                    "boxes": [{"bbox": [40, 40, 120, 120], "label": 2}],
                    "mask_variants": ["distill", "coverage"],
                    "include_baseline": False,
                    "include_box_mask": True,
                    "include_hayai": True,
                    "inpaint_mask_sources": ["distill", "coverage", "box"],
                    "inpaint_dilate": 2,
                    "stroke_dilate": 3,
                    "inpaint_feather": 0,
                },
            )
            self.assertEqual(res["inpaint_mask_sources"], ["distill", "coverage", "box"])
            self.assertIn("hayai:distill", res["full_overlays"])
            self.assertIn("hayai:coverage", res["full_overlays"])
            self.assertIn("hayai:box", res["full_overlays"])
            self.assertEqual(len(res["inpaint_metrics"]), 3)
            dilates = {r["mask_source"]: r["dilate_px"] for r in res["inpaint_metrics"]}
            self.assertEqual(dilates, {"distill": 3, "coverage": 2, "box": 2})
            self.assertIn("hayai:distill", res["crops"][0]["inpaints"])
            self.assertIn("hayai:coverage", res["crops"][0]["inpaints"])
            self.assertIn("hayai:box", res["crops"][0]["inpaints"])

    def test_hayai_roi_clustering_bitexact_and_white_skip(self) -> None:
        class MockHayaiSession:
            def run(self, outputs, feeds):
                img = feeds["img"]
                hm = feeds["hole_mask"]
                self.last_shapes = (img.shape, hm.shape)
                # Fill holes with constant gray 0.8 (different R/B slightly to exercise bw_snap)
                out = img.copy()
                out[:, 0, :, :] = np.where(hm[:, 0] > 0.5, 0.82, img[:, 0, :, :])
                out[:, 1, :, :] = np.where(hm[:, 0] > 0.5, 0.80, img[:, 1, :, :])
                out[:, 2, :, :] = np.where(hm[:, 0] > 0.5, 0.78, img[:, 2, :, :])
                return [out.astype(np.float32)]

        # Create a 700x600 grayscale manga-like image:
        # 1) Plain white bubble patch around (60..140, 60..140)
        # 2) Screentone / textured artwork patch around (400..520, 400..500)
        rgb = np.full((600, 700, 3), 120, dtype=np.uint8)
        rgb[40:180, 40:180] = 252
        yy, xx = np.ogrid[:600, :700]
        checker = ((yy // 3 + xx // 3) % 2) * 80 + 80
        rgb[380:540, 380:560] = checker[380:540, 380:560, None]

        mask = np.zeros((600, 700), dtype=np.uint8)
        mask[80:115, 80:125] = 255    # inside white bubble
        mask[430:470, 430:490] = 255   # inside textured art

        mock_sess = MockHayaiSession()
        engine = hayai_inpaint.HayaiInpaintOnnxPy(
            Path("mock.onnx"), crop_size=512, device="cpu", session=mock_sess
        )

        # Without white-bubble skip: both clusters run through neural session
        out_full, stats_full = engine.inpaint_page(
            rgb, mask, mask_source="coverage", dilate_px=2, feather_px=1, bw_snap=True, skip_white_bubbles=False
        )
        self.assertEqual(stats_full.num_rois, 2)  # (80..490)=410 > 368 max_span, so 2 ROIs
        self.assertEqual(stats_full.skipped_white_rois, 0)
        self.assertEqual(mock_sess.last_shapes, ((1, 3, 512, 512), (1, 1, 512, 512)))
        # Bit-exact outside dilated mask (e.g., corner pixel)
        self.assertTrue(np.array_equal(out_full[0:10, 0:10], rgb[0:10, 0:10]))
        # B&W chroma snap guarantees R==G==B on grayscale page
        self.assertEqual(int(out_full[450, 450, 0]), int(out_full[450, 450, 2]))

        # With white-bubble skip: white bubble is fast-filled and only textured art hits ONNX
        out_skip, stats_skip = engine.inpaint_page(
            rgb, mask, mask_source="coverage", dilate_px=2, feather_px=1, bw_snap=True, skip_white_bubbles=True
        )
        self.assertEqual(stats_skip.skipped_white_rois, 1)
        self.assertEqual(stats_skip.num_rois, 1)
        self.assertGreaterEqual(int(out_skip[95, 100, 0]), 245)

    def test_server_raw_box_inpaint_without_birefnet(self) -> None:
        class MockHayaiSession:
            def run(self, outputs, feeds):
                img = feeds["img"]
                hm = feeds["hole_mask"]
                out = np.where(hm > 0.5, 0.9, img)
                return [out.astype(np.float32)]

        rgb = np.full((240, 240, 3), 100, dtype=np.uint8)
        state = server.EvalEngineState(Path("."), device="cpu")
        state.hayai_inpainter = hayai_inpaint.HayaiInpaintOnnxPy(
            Path("mock.onnx"), crop_size=512, device="cpu", session=MockHayaiSession()
        )
        res = server.run_pipeline(
            state,
            {
                "image_b64": server.encode_rgb_b64(rgb),
                "boxes": [{"bbox": [40, 40, 120, 120], "label": 2}],
                "variant": "none",
                "include_baseline": False,
                "include_hayai": True,
                "inpaint_mask_source": "box",
                "inpaint_dilate": 2,
                "inpaint_feather": 0,
            },
        )
        self.assertEqual(res["metrics"], [])
        self.assertEqual(res["inpaint_mask_source"], "box")
        self.assertIn("hayai", res["full_overlays"])
        self.assertIn("box", res["full_overlays"])
        self.assertEqual(len(res["inpaint_metrics"]), 1)
        self.assertEqual(res["inpaint_metrics"][0]["mask_source"], "box")
        self.assertEqual(len(res["crops"]), 1)
        self.assertIn("box_b64", res["crops"][0])
        self.assertIn("hayai_b64", res["crops"][0])

    def test_end_to_end_smoke_with_empty_fallback_and_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = root / "weights"
            weights_dir.mkdir()
            (weights_dir / "predict.py").write_text(MOCK_PREDICT_PY, encoding="utf-8")

            pages_dir = root / "pages"
            pages_dir.mkdir()
            img_arr = np.full((200, 200, 3), 240, dtype=np.uint8)
            # Crop 1 region at [10, 10, 60, 60] with pad=4 -> top-left corner (6,6) is 254 -> empty mask fallback
            img_arr[6:64, 6:64] = 254
            # Crop 2 region at [50, 50, 120, 120] overlaps Crop 1 and has normal pixels at (46,46)
            img_arr[46:124, 46:124] = 30
            page_path = pages_dir / "page_01.png"
            Image.fromarray(img_arr).save(page_path)

            baseline_dir = root / "baseline"
            baseline_dir.mkdir()
            base_mask = np.zeros((200, 200), dtype=np.uint8)
            base_mask[55:115, 55:115] = 255
            Image.fromarray(base_mask).save(baseline_dir / "page_01.png")

            boxes_path = root / "boxes.json"
            boxes_path.write_text(
                json.dumps(
                    [
                        {
                            "page": "page_01.png",
                            "boxes": [[10, 10, 60, 60], [50, 50, 120, 120]],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            out_dir = root / "outputs"
            rc = eval_masks.main(
                [
                    "--input",
                    str(pages_dir),
                    "--boxes",
                    str(boxes_path),
                    "--output",
                    str(out_dir),
                    "--weights-dir",
                    str(weights_dir),
                    "--variant",
                    "both",
                    "--device",
                    "cpu",
                    "--crop-pad",
                    "4",
                    "--baseline-masks",
                    str(baseline_dir),
                ]
            )
            self.assertEqual(rc, 0)

            page_out = out_dir / "page_01"
            self.assertTrue((page_out / "contact_sheet.png").is_file())
            self.assertTrue((page_out / "full_overlay_coverage.png").is_file())
            self.assertTrue((page_out / "full_overlay_glyph.png").is_file())
            self.assertTrue((page_out / "mask_coverage.png").is_file())
            self.assertTrue((page_out / "mask_glyph.png").is_file())
            self.assertTrue((page_out / "mask_baseline.png").is_file())

            cov_mask = np.asarray(Image.open(page_out / "mask_coverage.png"))
            # Fallback box [10:60, 10:60] should be preserved in the stitched union mask.
            self.assertEqual(int(cov_mask[15, 15]), 255)
            # Center of crop 2 ([50, 50, 120, 120]) should also be foreground.
            self.assertEqual(int(cov_mask[85, 85]), 255)
            # And coverage should have strictly more fg pixels than glyph since mock glyph is smaller.
            gly_mask = np.asarray(Image.open(page_out / "mask_glyph.png"))
            self.assertGreater(int(np.count_nonzero(cov_mask)), int(np.count_nonzero(gly_mask)))

            metrics_csv = out_dir / "metrics.csv"
            self.assertTrue(metrics_csv.is_file())
            with metrics_csv.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["page"], "page_01.png")
                self.assertEqual(row["num_crops"], "2")
                self.assertEqual(row["empty_masks"], "1")
                self.assertNotEqual(row["pixel_iou"], "")
                self.assertNotEqual(row["fg_area_delta_px"], "")

    def test_pipeline_bridge_json_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            boxes_path = Path(tmp) / "boxes.json"
            boxes_path.write_text(
                json.dumps(
                    {
                        "chapter/01.jpg": {
                            "boxes": [{"bbox": [10.4, 20.6, 50.1, 60.9], "label": 2}],
                        },
                        "*": [[0, 0, 10, 10]],
                    }
                ),
                encoding="utf-8",
            )
            loaded = pipeline_bridge.load_boxes_json(boxes_path)
            matched = pipeline_bridge.match_page_boxes(Path("/some/dir/01.jpg"), loaded)
            self.assertIsNotNone(matched)
            self.assertEqual(matched.boxes, [(10, 21, 50, 61)])
            self.assertEqual(matched.labels, [2])
            fallback = pipeline_bridge.match_page_boxes(Path("/other/99.png"), loaded)
            self.assertIsNotNone(fallback)
            self.assertEqual(fallback.boxes, [(0, 0, 10, 10)])
            self.assertTrue(
                pipeline_bridge._is_geometric_duplicate((10, 10, 100, 100), (12, 12, 99, 98))
            )

    def test_expand_white_halo_absorbs_halo_and_skips_white_bubble(self) -> None:
        # Screentone checkerboard outside [24:72, 24:72], solid white halo inside, dark glyph at core.
        screentone = np.zeros((96, 96, 3), dtype=np.uint8)
        screentone[::2, ::2] = 255
        screentone[24:72, 24:72] = 255
        screentone[32:64, 32:64] = 10
        seed = np.zeros((96, 96), dtype=np.uint8)
        seed[33:63, 33:63] = 255

        expanded = distill_mask.expand_white_halo(screentone, seed, max_halo_px=12, white_luma=205.0)
        self.assertEqual(int(expanded[26, 26]), 255)
        self.assertEqual(int(expanded[10, 10]), 0)

        # Plain white bubble should remain unexpanded.
        bubble = np.full((128, 128, 3), 255, dtype=np.uint8)
        bubble[6:122, 6:122] = 255
        bubble[52:76, 56:72] = 15
        bubble_seed = np.zeros((128, 128), dtype=np.uint8)
        bubble_seed[52:76, 56:72] = 255
        untouched = distill_mask.expand_white_halo(bubble, bubble_seed, max_halo_px=12, white_luma=205.0)
        self.assertTrue(np.array_equal(untouched, bubble_seed))

    def test_server_run_pipeline_applies_white_halo_on_distill(self) -> None:
        from types import SimpleNamespace

        page = np.zeros((96, 96, 3), dtype=np.uint8)
        page[::2, ::2] = 255
        page[22:74, 22:74] = 255
        page[32:64, 32:64] = 12
        img_b64 = server.encode_rgb_b64(page)

        class FakeDistill:
            def predict_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
                h, w = crop_rgb.shape[:2]
                out = np.zeros((h, w), dtype=np.uint8)
                out[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 255
                return out

        class FakeState(server.EvalEngineState):
            def get_distill(self):
                return FakeDistill(), 1.0

        with tempfile.TemporaryDirectory() as tmp:
            state = FakeState(weights_dir=Path(tmp), device="cpu")
            base_req = {
                "image_b64": img_b64,
                "boxes": [{"bbox": [16, 16, 80, 80], "label": 2}],
                "mask_variants": ["distill"],
                "include_baseline": False,
                "include_aot": False,
                "include_hayai": False,
                "crop_pad": 8,
            }
            res_raw = server.run_pipeline(state, {**base_req, "expand_white_halo": False})
            res_halo = server.run_pipeline(
                state, {**base_req, "expand_white_halo": True, "white_halo_px": 12}
            )

        self.assertEqual(res_raw["metrics"][0]["halo_px"], 0)
        self.assertEqual(res_halo["metrics"][0]["halo_px"], 12)
        self.assertGreater(res_halo["metrics"][0]["fg_pixels"], res_raw["metrics"][0]["fg_pixels"])
        self.assertEqual(
            res_halo["crops"][0]["variants"]["distill"]["fg_pixels"],
            res_halo["metrics"][0]["fg_pixels"],
        )


if __name__ == "__main__":
    unittest.main()
