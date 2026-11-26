"""CPU-only tests for pipeline.cast.adapters (no model weight loads or downloads)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline.cast.adapters import (
    AdapterCapabilities,
    CachedMagiv2DetectorAdapter,
    CachedMagiv2EmbedderAdapter,
    HardwareProfile,
    RegionClassifierBridge,
    adapt_batch_and_device,
    inspect_cast_runtime,
    probe_hardware,
)


def test_detector_adapter_reports_missing_local_weights_honestly(tmp_path):
    det_empty = CachedMagiv2DetectorAdapter(hub_dir=tmp_path)
    caps = det_empty.capabilities(probe_hardware(cuda_available=False, cpu_count=4))
    assert caps.available is False
    assert caps.supported_outputs == ()
    assert "not cached locally" in caps.unavailable_reason
    with pytest.raises(RuntimeError, match="not cached locally"):
        det_empty.detect(np.zeros((32, 32, 3), dtype=np.uint8))

    real_det = CachedMagiv2DetectorAdapter()
    if real_det._find_snapshot() is None:
        real_caps = real_det.capabilities(probe_hardware(cuda_available=False, cpu_count=4))
        assert real_caps.available is False
        assert real_caps.metadata["model_loaded"] is False


def test_detector_adapter_schema_drift_and_injected_detect(tmp_path):
    snap = tmp_path / "models--ragavsachdeva--magiv2" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"\x00" * 128)
    (snap / "config.json").write_text(json.dumps({"architectures": ["Magiv2Model"]}), encoding="utf-8")

    det = CachedMagiv2DetectorAdapter(hub_dir=tmp_path)
    with pytest.raises(ValueError, match="config schema drift"):
        det.capabilities(probe_hardware(cuda_available=False, cpu_count=2))

    # Cached weights without an injected callable must NOT claim availability
    (snap / "config.json").write_text(
        json.dumps({"architectures": ["Magiv2Model"], "detection_model_config": {}}),
        encoding="utf-8",
    )
    hw = probe_hardware(cuda_available=False, cpu_count=2)
    det_cached = CachedMagiv2DetectorAdapter(hub_dir=tmp_path)
    caps_cached = det_cached.capabilities(hw)
    assert caps_cached.available is False
    assert "no detect callable" in caps_cached.unavailable_reason
    assert caps_cached.metadata["config_validated"] is True
    assert caps_cached.metadata["callable_ready"] is False
    with pytest.raises(RuntimeError):
        det_cached.detect(np.zeros((32, 32, 3), dtype=np.uint8))

    det_ready = CachedMagiv2DetectorAdapter(hub_dir=tmp_path, detect_fn=lambda img, dev: [])
    assert det_ready.capabilities(hw).available is True

    inj = CachedMagiv2DetectorAdapter(
        hub_dir=tmp_path / "absent",
        detect_fn=lambda img, dev: [{"label": "character", "bbox": (1, 2, 10, 20), "dev": dev}],
    )
    assert inj.capabilities().available is True
    out = inj.detect(np.zeros((32, 32, 3), dtype=np.uint8))
    assert out == [{"label": "character", "bbox": (1, 2, 10, 20), "dev": "cpu"}]


def test_embedder_adapter_validates_real_cache_without_loading_weights(tmp_path):
    emb = CachedMagiv2EmbedderAdapter()
    real_snap = emb._find_snapshot()
    if real_snap is not None:
        low_vram = probe_hardware(
            cuda_available=True,
            free_vram_bytes=700 * 1024 * 1024,
            total_vram_bytes=8 * 1024 * 1024 * 1024,
            cpu_count=8,
        )
        caps_cpu = emb.capabilities(low_vram)
        # Cached weights alone are not runnable: no embed_fn injected here
        assert caps_cpu.available is False
        assert "no embed callable" in caps_cpu.unavailable_reason
        assert caps_cpu.recommended_device == "cpu"
        assert caps_cpu.metadata["model_loaded"] is False
        assert caps_cpu.metadata["config_validated"] is True
        assert caps_cpu.metadata["callable_ready"] is False
        assert caps_cpu.metadata["default_convert_to_grayscale"] is True
        assert caps_cpu.metadata["hidden_size"] == 768

        emb_ready = CachedMagiv2EmbedderAdapter(
            embed_fn=lambda b, d, m: np.zeros((len(b), 768), dtype=np.float32)
        )
        caps_ready = emb_ready.capabilities(low_vram)
        assert caps_ready.available is True
        assert caps_ready.supported_outputs == ("l2_embedding_768",)
        assert caps_ready.max_batch_size >= 1

        with pytest.raises(RuntimeError, match="no embed callable is injected"):
            emb.embed([np.zeros((16, 16, 3), dtype=np.uint8)])

    absent = CachedMagiv2EmbedderAdapter(hub_dir=tmp_path)
    assert absent.capabilities(probe_hardware(cuda_available=False)).available is False


def test_embedder_adapter_schema_drift_and_batched_normalization(tmp_path):
    snap = tmp_path / "models--ragavsachdeva--magiv2-crop-embedder" / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"\x00" * 1024)
    (snap / "configuration_magiv2.py").write_text("", encoding="utf-8")
    (snap / "modelling_magiv2.py").write_text("", encoding="utf-8")
    (snap / "config.json").write_text(
        json.dumps({
            "architectures": ["Magiv2Model"],
            "crop_embedding_model_config": {"hidden_size": 4, "image_size": 224},
            "crop_embedding_image_preprocessing_config": {"size": {"height": 112, "width": 112}},
        }),
        encoding="utf-8",
    )
    emb_mismatch = CachedMagiv2EmbedderAdapter(hub_dir=tmp_path)
    with pytest.raises(ValueError, match="config mismatch"):
        emb_mismatch.capabilities(probe_hardware(cuda_available=False, cpu_count=2))

    (snap / "config.json").write_text(
        json.dumps({
            "architectures": ["Magiv2Model"],
            "crop_embedding_model_config": {"hidden_size": 4, "image_size": 224, "num_channels": 3, "num_hidden_layers": 2},
            "crop_embedding_image_preprocessing_config": {"size": {"height": 224, "width": 224}},
        }),
        encoding="utf-8",
    )
    seen_batches: list[int] = []

    def fake_embed(batch, device, max_batch):
        seen_batches.append(len(batch))
        return np.tile(np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32), (len(batch), 1))

    hw = probe_hardware(cuda_available=False, cpu_count=2)
    emb_ok = CachedMagiv2EmbedderAdapter(hub_dir=tmp_path, embed_fn=fake_embed, hw=hw)
    vecs = emb_ok.embed([1, 2, 3, 4, 5])
    assert seen_batches == [2, 2, 1]
    assert vecs.shape == (5, 4)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)

    empty = emb_ok.embed([])
    assert empty.shape == (0, 4)

    # Loud failures on malformed embed_fn outputs
    bad_dim = CachedMagiv2EmbedderAdapter(
        hub_dir=tmp_path,
        embed_fn=lambda b, d, m: np.ones((len(b), 8), dtype=np.float32),
        hw=hw,
    )
    with pytest.raises(ValueError, match="validated hidden_size 4"):
        bad_dim.embed([1])

    bad_rows = CachedMagiv2EmbedderAdapter(
        hub_dir=tmp_path,
        embed_fn=lambda b, d, m: np.ones((1, 4), dtype=np.float32),
        hw=hw,
    )
    with pytest.raises(ValueError, match="rows for batch of 2"):
        bad_rows.embed([1, 2])

    bad_nan = CachedMagiv2EmbedderAdapter(
        hub_dir=tmp_path,
        embed_fn=lambda b, d, m: np.full((len(b), 4), np.nan, dtype=np.float32),
        hw=hw,
    )
    with pytest.raises(ValueError, match="non-finite"):
        bad_nan.embed([1])


def test_hardware_adaptation_and_runtime_inspection(tmp_path):
    dev, batch = adapt_batch_and_device(
        HardwareProfile(cuda_available=False, free_vram_bytes=0, total_vram_bytes=0, cpu_count=6),
        weights_bytes=500_000_000,
        activation_per_item_bytes=16_000_000,
    )
    assert (dev, batch) == ("cpu", 6)

    bridge = RegionClassifierBridge(None)
    assert bridge.capabilities().available is False

    class FakeClf:
        available = True
        labels = ("hair", "skin")
        _device = "cpu"

        def classify(self, img, boxes):
            return [("hair", 0.9) for _ in boxes]

    snap = inspect_cast_runtime(classifier=FakeClf(), hub_dir=tmp_path)
    assert snap["detector"]["available"] is False
    assert snap["embedder"]["available"] is False
    assert snap["classifier"]["available"] is True
    assert snap["classifier"]["labels"] == ["hair", "skin"]
