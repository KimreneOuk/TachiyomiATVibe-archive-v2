"""Hardware-adaptive detector, crop-embedder, and classifier capability adapters.

All capability reporting inspects local artifacts / runtime objects honestly:
- Never hardcodes availability or claims unsupported outputs.
- Validates cached HuggingFace model config schemas loudly on drift.
- Never downloads weights or loads model weights onto GPU/CPU during inspection.
- Adapts recommended execution device and max batch size to observed hardware.
"""
from __future__ import annotations

import inspect
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np


DEFAULT_HF_HUB_DIR = Path.home() / ".cache" / "huggingface" / "hub"


@dataclass(frozen=True)
class HardwareProfile:
    cuda_available: bool
    free_vram_bytes: int
    total_vram_bytes: int
    cpu_count: int


def probe_hardware(
    *,
    cuda_available: bool | None = None,
    free_vram_bytes: int | None = None,
    total_vram_bytes: int | None = None,
    cpu_count: int | None = None,
) -> HardwareProfile:
    """Inspect current CPU/GPU headroom without loading any model weights."""
    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    if cuda_available is False:
        return HardwareProfile(False, 0, 0, cpus)

    has_cuda = bool(cuda_available) if cuda_available is not None else False
    free_b = int(free_vram_bytes or 0)
    total_b = int(total_vram_bytes or 0)

    if cuda_available is None or free_vram_bytes is None or total_vram_bytes is None:
        try:
            import torch

            detected_cuda = bool(torch.cuda.is_available())
            if cuda_available is None:
                has_cuda = detected_cuda
            if has_cuda and detected_cuda and (free_vram_bytes is None or total_vram_bytes is None):
                f, t = torch.cuda.mem_get_info()
                if free_vram_bytes is None:
                    free_b = int(f)
                if total_vram_bytes is None:
                    total_b = int(t)
        except Exception:
            if cuda_available is None:
                has_cuda = False

    return HardwareProfile(
        cuda_available=has_cuda,
        free_vram_bytes=max(0, free_b),
        total_vram_bytes=max(0, total_b),
        cpu_count=cpus,
    )


@dataclass(frozen=True)
class AdapterCapabilities:
    adapter_id: str
    role: str  # "detector" | "embedder" | "classifier"
    supported_inputs: tuple[str, ...]
    supported_outputs: tuple[str, ...]
    labels: tuple[str, ...]
    available: bool
    unavailable_reason: str = ""
    recommended_device: str = "cpu"
    max_batch_size: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "role": self.role,
            "supported_inputs": list(self.supported_inputs),
            "supported_outputs": list(self.supported_outputs),
            "labels": list(self.labels),
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "recommended_device": self.recommended_device,
            "max_batch_size": self.max_batch_size,
            "metadata": dict(self.metadata),
        }


class CharacterDetectorAdapter(Protocol):
    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities: ...
    def detect(self, image: Any, *, context: Any = None) -> list[dict[str, Any]]: ...


class CropEmbedderAdapter(Protocol):
    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities: ...
    def embed(self, crops: Sequence[Any]) -> np.ndarray: ...


class RegionClassifierAdapter(Protocol):
    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities: ...
    def classify(self, page_bgr: np.ndarray, bboxes: list[tuple[int, int, int, int]]) -> list[tuple[str, float]]: ...


def adapt_batch_and_device(
    hw: HardwareProfile,
    *,
    weights_bytes: int,
    activation_per_item_bytes: int,
    safety_headroom_bytes: int = 1_000_000_000,
    max_cuda_batch: int = 32,
    max_cpu_batch: int = 16,
) -> tuple[str, int]:
    """Choose execution device and safe batch size for current hardware."""
    item_bytes = max(1, int(activation_per_item_bytes))
    usable_vram = int(hw.free_vram_bytes) - int(safety_headroom_bytes) - int(weights_bytes)
    if hw.cuda_available and usable_vram >= item_bytes:
        batch = max(1, min(int(max_cuda_batch), usable_vram // item_bytes))
        return "cuda", int(batch)
    cpu_batch = max(1, min(int(max_cpu_batch), max(1, int(hw.cpu_count))))
    return "cpu", int(cpu_batch)


def _find_weights_file(snap: Path) -> Path | None:
    for fname in ("model.safetensors", "pytorch_model.bin"):
        candidate = snap / fname
        if candidate.is_file():
            return candidate
    return None


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D embeddings array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("embeddings contain non-finite values")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    out = arr / safe
    return np.where(norms > 1e-8, out, 0.0).astype(np.float32)


class CachedMagiv2EmbedderAdapter:
    """Adapter for local ``ragavsachdeva/magiv2-crop-embedder``.

    Inspects cached config and preprocessing schema without loading weights or
    claiming detection/OCR support. ``embed()`` requires an injected callable
    (tests/cleared runtime) unless explicitly wired; weight loading is never
    performed silently on import or capability check.
    """

    ADAPTER_ID = "magiv2_crop_embedder"
    CACHE_DIR_NAME = "models--ragavsachdeva--magiv2-crop-embedder"

    def __init__(
        self,
        hub_dir: Path | None = None,
        *,
        embed_fn: Callable[[list[Any], str, int], np.ndarray] | None = None,
        hw: HardwareProfile | None = None,
    ):
        self._hub_dir = Path(hub_dir) if hub_dir is not None else DEFAULT_HF_HUB_DIR
        self._embed_fn = embed_fn
        self._hw = hw

    def _find_snapshot(self) -> tuple[Path, Path] | None:
        base = self._hub_dir / self.CACHE_DIR_NAME / "snapshots"
        if not base.is_dir():
            return None
        for snap in sorted(base.iterdir()):
            if not snap.is_dir():
                continue
            weights = _find_weights_file(snap)
            if (snap / "config.json").is_file() and weights is not None:
                return snap, weights
        return None

    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities:
        hw = hw or self._hw or probe_hardware()
        found = self._find_snapshot()
        if found is None:
            if self._embed_fn is None:
                return AdapterCapabilities(
                    adapter_id=self.ADAPTER_ID,
                    role="embedder",
                    supported_inputs=(),
                    supported_outputs=(),
                    labels=(),
                    available=False,
                    unavailable_reason="ragavsachdeva/magiv2-crop-embedder not found in local HF cache",
                    recommended_device="cpu",
                    max_batch_size=1,
                    metadata={"model_loaded": False, "config_validated": False},
                )
            dev, batch = adapt_batch_and_device(
                hw,
                weights_bytes=0,
                activation_per_item_bytes=16 * 1024 * 1024,
            )
            return AdapterCapabilities(
                adapter_id=self.ADAPTER_ID,
                role="embedder",
                supported_inputs=("pil_crop_rgb", "pil_crop_gray", "bgr_crop_ndarray"),
                supported_outputs=("l2_embedding",),
                labels=(),
                available=True,
                recommended_device=dev,
                max_batch_size=batch,
                metadata={"model_loaded": False, "config_validated": False, "injected": True},
            )

        snap, weights_path = found
        cfg_path = snap / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        architectures = cfg.get("architectures") or []
        if "Magiv2Model" not in architectures:
            raise ValueError(
                f"magiv2-crop-embedder config schema drift at {cfg_path}: "
                f"expected architecture 'Magiv2Model', got {architectures!r}"
            )
        for required_py in ("configuration_magiv2.py", "modelling_magiv2.py"):
            if not (snap / required_py).is_file():
                raise ValueError(
                    f"magiv2-crop-embedder snapshot incomplete at {snap}: missing {required_py}"
                )

        embed_cfg = cfg.get("crop_embedding_model_config")
        preproc_cfg = cfg.get("crop_embedding_image_preprocessing_config")
        if not isinstance(embed_cfg, dict) or not isinstance(preproc_cfg, dict):
            raise ValueError(
                f"magiv2-crop-embedder config schema drift at {cfg_path}: "
                "missing crop_embedding_model_config or crop_embedding_image_preprocessing_config"
            )

        for key in ("hidden_size", "image_size"):
            if key not in embed_cfg:
                raise ValueError(
                    f"magiv2-crop-embedder config schema drift at {cfg_path}: "
                    f"missing crop_embedding_model_config.{key}"
                )

        hidden_size = int(embed_cfg["hidden_size"])
        image_size = int(embed_cfg["image_size"])
        num_channels = int(embed_cfg.get("num_channels", 3))
        num_layers = int(embed_cfg.get("num_hidden_layers", 12))
        patch_size = max(1, int(embed_cfg.get("patch_size", 16)))

        size_obj = preproc_cfg.get("size")
        if not isinstance(size_obj, dict) or "height" not in size_obj or "width" not in size_obj:
            raise ValueError(
                f"magiv2-crop-embedder config schema drift at {cfg_path}: "
                "crop_embedding_image_preprocessing_config.size must carry height/width"
            )
        proc_h = int(size_obj["height"])
        proc_w = int(size_obj["width"])
        if proc_h != image_size or proc_w != image_size:
            raise ValueError(
                f"magiv2-crop-embedder config mismatch at {cfg_path}: "
                f"preprocessor size {(proc_h, proc_w)} != model image_size {image_size}"
            )

        weights_bytes = weights_path.stat().st_size
        seq_tokens = (image_size // patch_size) ** 2 + 1
        activation_per_item = max(
            4 * 1024 * 1024,
            (image_size * image_size * num_channels * 4) + (seq_tokens * hidden_size * max(1, num_layers) * 16),
        )
        device, batch = adapt_batch_and_device(
            hw,
            weights_bytes=weights_bytes,
            activation_per_item_bytes=activation_per_item,
        )
        # Cached weights alone are not a runnable embedder: without an
        # injected embed_fn, embed() would raise, not load weights.
        if self._embed_fn is None:
            return AdapterCapabilities(
                adapter_id=self.ADAPTER_ID,
                role="embedder",
                supported_inputs=(),
                supported_outputs=(),
                labels=(),
                available=False,
                unavailable_reason=(
                    "magiv2-crop-embedder weights are cached but no embed callable is "
                    "injected; weight loading requires coordinator clearance"
                ),
                recommended_device="cpu",
                max_batch_size=1,
                metadata={
                    "snapshot": snap.name,
                    "hidden_size": hidden_size,
                    "image_size": image_size,
                    "num_channels": num_channels,
                    "num_hidden_layers": num_layers,
                    "patch_size": patch_size,
                    "preprocessor_size": [proc_h, proc_w],
                    "default_convert_to_grayscale": True,
                    "weights_bytes": weights_bytes,
                    "activation_per_item_bytes": activation_per_item,
                    "model_loaded": False,
                    "config_validated": True,
                    "callable_ready": False,
                },
            )
        return AdapterCapabilities(
            adapter_id=self.ADAPTER_ID,
            role="embedder",
            supported_inputs=(
                f"pil_crop_rgb_{proc_w}x{proc_h}",
                f"pil_crop_gray_{proc_w}x{proc_h}",
            ),
            supported_outputs=(f"l2_embedding_{hidden_size}",),
            labels=(),
            available=True,
            unavailable_reason="",
            recommended_device=device,
            max_batch_size=batch,
            metadata={
                "snapshot": snap.name,
                "hidden_size": hidden_size,
                "image_size": image_size,
                "num_channels": num_channels,
                "num_hidden_layers": num_layers,
                "patch_size": patch_size,
                "preprocessor_size": [proc_h, proc_w],
                "default_convert_to_grayscale": True,
                "weights_bytes": weights_bytes,
                "activation_per_item_bytes": activation_per_item,
                "model_loaded": False,
                "config_validated": True,
                "callable_ready": self._embed_fn is not None,
            },
        )

    def embed(self, crops: Sequence[Any]) -> np.ndarray:
        caps = self.capabilities()
        if not caps.available:
            raise RuntimeError(caps.unavailable_reason)
        if self._embed_fn is None:
            raise RuntimeError(
                "magiv2-crop-embedder weight loading is disabled in CPU/read-only mode; "
                "supply an injected embed_fn or obtain coordinator clearance"
            )
        items = list(crops)
        hidden_size = caps.metadata.get("hidden_size")
        if not items:
            dim = int(hidden_size) if hidden_size is not None else 0
            return np.zeros((0, dim), dtype=np.float32)

        batch_size = max(1, int(caps.max_batch_size))
        chunks: list[np.ndarray] = []
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            raw = self._embed_fn(batch, caps.recommended_device, batch_size)
            arr = _l2_normalize_rows(np.asarray(raw, dtype=np.float32))
            if arr.shape[0] != len(batch):
                raise ValueError(
                    f"embed_fn returned {arr.shape[0]} rows for batch of {len(batch)} crops"
                )
            if hidden_size is not None and arr.shape[1] != int(hidden_size):
                raise ValueError(
                    f"embed_fn returned dim {arr.shape[1]} != validated hidden_size {hidden_size}"
                )
            chunks.append(arr)
        return np.concatenate(chunks, axis=0)


class CachedMagiv2DetectorAdapter:
    """Honest capability adapter for ``ragavsachdeva/magiv2`` full detector.

    Validates whether actual detector weights exist in the local HF cache.
    Never claims character/panel/text detection when weights are absent, and
    never silently falls back to ``magiv2-crop-embedder``.
    """

    ADAPTER_ID = "magiv2_full_detector"
    CACHE_DIR_NAME = "models--ragavsachdeva--magiv2"

    def __init__(
        self,
        hub_dir: Path | None = None,
        *,
        detect_fn: Callable[[Any, str], list[dict[str, Any]]] | None = None,
        hw: HardwareProfile | None = None,
    ):
        self._hub_dir = Path(hub_dir) if hub_dir is not None else DEFAULT_HF_HUB_DIR
        self._detect_fn = detect_fn
        self._hw = hw

    def _find_snapshot(self) -> tuple[Path, Path] | None:
        base = self._hub_dir / self.CACHE_DIR_NAME / "snapshots"
        if not base.is_dir():
            return None
        for snap in sorted(base.iterdir()):
            if not snap.is_dir():
                continue
            weights = _find_weights_file(snap)
            if (snap / "config.json").is_file() and weights is not None:
                return snap, weights
        return None

    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities:
        hw = hw or self._hw or probe_hardware()
        found = self._find_snapshot()
        if found is None and self._detect_fn is None:
            return AdapterCapabilities(
                adapter_id=self.ADAPTER_ID,
                role="detector",
                supported_inputs=(),
                supported_outputs=(),
                labels=(),
                available=False,
                unavailable_reason=(
                    "ragavsachdeva/magiv2 detector weights are not cached locally; "
                    "cached magiv2-crop-embedder provides crop embeddings only (no character bboxes)"
                ),
                recommended_device="cpu",
                max_batch_size=1,
                metadata={"model_loaded": False, "config_validated": False},
            )

        if found is not None:
            snap, weights_path = found
            cfg_path = snap / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            det_cfg = cfg.get("detection_model_config")
            if not isinstance(det_cfg, dict):
                raise ValueError(
                    f"magiv2 detector config schema drift at {cfg_path}: missing detection_model_config"
                )
            weights_bytes = weights_path.stat().st_size
            device, batch = adapt_batch_and_device(
                hw,
                weights_bytes=weights_bytes,
                activation_per_item_bytes=128 * 1024 * 1024,
                max_cuda_batch=4,
                max_cpu_batch=2,
            )
            meta = {
                "snapshot": snap.name,
                "weights_bytes": weights_bytes,
                "model_loaded": False,
                "config_validated": True,
                "callable_ready": self._detect_fn is not None,
            }
            # Cached weights alone are not a runnable detector: without an
            # injected detect_fn, detect() would raise, not load weights.
            if self._detect_fn is None:
                meta["unavailable_reason"] = (
                    "magiv2 detector weights are cached but no detect callable is "
                    "injected; weight loading requires coordinator clearance"
                )
                return AdapterCapabilities(
                    adapter_id=self.ADAPTER_ID,
                    role="detector",
                    supported_inputs=(),
                    supported_outputs=(),
                    labels=(),
                    available=False,
                    unavailable_reason=meta["unavailable_reason"],
                    recommended_device="cpu",
                    max_batch_size=1,
                    metadata=meta,
                )
        else:
            device, batch = "cpu", 1
            meta = {"model_loaded": False, "config_validated": False, "injected": True}

        return AdapterCapabilities(
            adapter_id=self.ADAPTER_ID,
            role="detector",
            supported_inputs=("page_rgb", "page_bgr"),
            supported_outputs=("panel_boxes", "character_boxes", "text_boxes"),
            labels=("panel", "character", "text"),
            available=True,
            unavailable_reason="",
            recommended_device=device,
            max_batch_size=batch,
            metadata=meta,
        )

    def detect(self, image: Any, *, context: Any = None) -> list[dict[str, Any]]:
        caps = self.capabilities()
        if not caps.available:
            raise RuntimeError(caps.unavailable_reason)
        if self._detect_fn is None:
            raise RuntimeError(
                "ragavsachdeva/magiv2 weight loading is disabled in CPU/read-only mode; "
                "supply an injected detect_fn or obtain coordinator clearance"
            )
        return list(self._detect_fn(image, caps.recommended_device))


class RegionClassifierBridge:
    """Adapt an existing RegionClassifier instance (duck-typed) to AdapterCapabilities."""

    def __init__(self, classifier: Any, *, adapter_id: str = "region_classifier"):
        self._classifier = classifier
        self._adapter_id = adapter_id

    def capabilities(self, hw: HardwareProfile | None = None) -> AdapterCapabilities:
        if self._classifier is None:
            return AdapterCapabilities(
                adapter_id=self._adapter_id,
                role="classifier",
                supported_inputs=(),
                supported_outputs=(),
                labels=(),
                available=False,
                unavailable_reason="no region classifier supplied",
            )
        avail = bool(getattr(self._classifier, "available", True))
        if not avail:
            reason = str(getattr(self._classifier, "unavailable_reason", "") or "region classifier reports available=False")
            return AdapterCapabilities(
                adapter_id=self._adapter_id,
                role="classifier",
                supported_inputs=(),
                supported_outputs=(),
                labels=(),
                available=False,
                unavailable_reason=reason,
            )
        labels = tuple(str(x) for x in getattr(self._classifier, "labels", ()))
        device = str(getattr(self._classifier, "_device", "cpu") or "cpu")
        return AdapterCapabilities(
            adapter_id=self._adapter_id,
            role="classifier",
            supported_inputs=("page_bgr_with_bboxes",),
            supported_outputs=("region_labels",),
            labels=labels,
            available=True,
            recommended_device=device,
            max_batch_size=1,
            metadata={"has_classify": callable(getattr(self._classifier, "classify", None))},
        )

    def classify(self, page_bgr: np.ndarray, bboxes: list[tuple[int, int, int, int]]) -> list[tuple[str, float]]:
        caps = self.capabilities()
        if not caps.available:
            raise RuntimeError(caps.unavailable_reason)
        return self._classifier.classify(page_bgr, bboxes)


def inspect_cast_runtime(
    *,
    detector: Any = None,
    embedder: Any = None,
    classifier: Any = None,
    hub_dir: Path | None = None,
    hw: HardwareProfile | None = None,
) -> dict[str, dict[str, Any]]:
    """Return honest capability snapshot for cast runtime components without loading weights."""
    hw = hw or probe_hardware()
    det = detector if detector is not None else CachedMagiv2DetectorAdapter(hub_dir=hub_dir, hw=hw)
    emb = embedder if embedder is not None else CachedMagiv2EmbedderAdapter(hub_dir=hub_dir, hw=hw)
    clf = classifier if hasattr(classifier, "capabilities") else RegionClassifierBridge(classifier)

    def _caps_dict(adapter: Any) -> dict[str, Any]:
        sig = inspect.signature(adapter.capabilities)
        c = adapter.capabilities(hw) if len(sig.parameters) >= 1 else adapter.capabilities()
        return c.to_dict() if hasattr(c, "to_dict") else dict(c)

    return {
        "hardware": {
            "cuda_available": hw.cuda_available,
            "free_vram_bytes": hw.free_vram_bytes,
            "total_vram_bytes": hw.total_vram_bytes,
            "cpu_count": hw.cpu_count,
        },
        "detector": _caps_dict(det),
        "embedder": _caps_dict(emb),
        "classifier": _caps_dict(clf),
    }


def validate_finite_float(value: float, name: str) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f
