"""Panel detection (int8 ONNX YOLO) and bounded Real-ESRGAN upscaling.

Wired into the FLUX.2 engine as panel_detector/panel_upscaler and exposed to
the studio UI through its own routes. Heavy deps (onnxruntime, torch) import
lazily inside the methods so plain full-pass jobs never pay for them.
"""
from pathlib import Path

import cv2
import numpy as np

from config import COLORCOMIC_WEIGHTS


class PanelStudioService:
    def __init__(self, weights_dir: Path = COLORCOMIC_WEIGHTS):
        self._weights_dir = weights_dir
        self._detector = None

    @staticmethod
    def _decode(image_bytes: bytes) -> np.ndarray:
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The image could not be decoded")
        if image.shape[0] * image.shape[1] > 24_000_000:
            raise ValueError("Image exceeds the 24-megapixel panel studio limit")
        return image

    def detect(self, image_bytes: bytes) -> dict:
        from core.panel_detector import _sort_reading_order
        from models.schemas import PanelRegion

        image = self._decode(image_bytes)
        if self._detector is None:
            path = self._weights_dir / "panel_detector" / "manga_panel_detector_int8.onnx"
            self._detector = _OnnxPanelDetector(path)
        panels = self._detector.detect(image, style="manga")
        return {"width": image.shape[1], "height": image.shape[0],
                "panels": [{"x": p.x, "y": p.y, "width": p.width, "height": p.height}
                           for p in panels]}

    def upscale(self, image_bytes: bytes, device: str = "cpu") -> tuple[bytes, bool, str, str]:
        import torch

        requested = device.strip().lower()
        if requested not in ("auto", "cuda", "cpu"):
            raise ValueError("Upscaler device must be auto, cuda, or cpu")
        image = self._decode(image_bytes)
        path = self._weights_dir / "RealESRGAN_x4plus_anime_6B.pth"
        if not path.is_file():
            raise FileNotFoundError(f"Real-ESRGAN weights not found: {path}")
        height, width = image.shape[:2]
        reduced = max(height, width) > 1024
        if reduced:
            ratio = 1024 / max(height, width)
            image = cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                               interpolation=cv2.INTER_AREA)

        selected, reason = requested, ""
        if requested in ("auto", "cuda"):
            if not torch.cuda.is_available():
                if requested == "cuda":
                    raise ValueError("CUDA was requested but is unavailable")
                selected, reason = "cpu", "cuda_unavailable"
            else:
                try:
                    free, _ = torch.cuda.mem_get_info()
                    reserved = torch.cuda.memory_reserved()
                    output_bytes = image.shape[0] * image.shape[1] * 16 * 3 * 2
                    estimated_headroom = 512 * 1024 * 1024 + output_bytes
                    if free < estimated_headroom or reserved + estimated_headroom > 2 * 1024**3:
                        torch.cuda.empty_cache()
                        free, _ = torch.cuda.mem_get_info()
                        reserved = torch.cuda.memory_reserved()
                except RuntimeError as exc:
                    if requested == "cuda":
                        raise ValueError(f"Cannot check CUDA memory: {exc}") from exc
                    selected, reason = "cpu", "cuda_unavailable"
                else:
                    if free < estimated_headroom or reserved + estimated_headroom > 2 * 1024**3:
                        if requested == "cuda":
                            raise ValueError("Insufficient CUDA headroom for the upscaler; use Auto or unload idle models")
                        selected, reason = "cpu", "low_cuda_headroom"
                    else:
                        selected = "cuda"
        if selected == "auto":
            selected = "cpu"

        try:
            result = self._run_upscaler(image, path, selected)
        except torch.cuda.OutOfMemoryError:
            if requested != "auto" or selected != "cuda":
                raise
            torch.cuda.empty_cache()
            selected, reason = "cpu", "cuda_out_of_memory"
            result = self._run_upscaler(image, path, selected)
        ok, encoded = cv2.imencode(".png", result)
        if not ok:
            raise RuntimeError("Failed to encode upscaled panel")
        return encoded.tobytes(), reduced, selected, reason

    @staticmethod
    def _run_upscaler(image: np.ndarray, path: Path, device: str) -> np.ndarray:
        from core.upscaler import Upscaler

        upscaler = Upscaler(model_path=str(path), model_url="", scale=4, tile=128, device=device)
        try:
            return upscaler.upscale(image)
        finally:
            upscaler.unload()


class _OnnxPanelDetector:
    """YOLO panel detection on a CPU ONNX session (Android-compatible model)."""

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        if not model_path.is_file():
            raise FileNotFoundError(f"Panel detector weights not found: {model_path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self._session = ort.InferenceSession(str(model_path), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def detect(self, image: np.ndarray, *, style: str = "western"):
        from core.panel_detector import _sort_reading_order
        from models.schemas import PanelRegion

        height, width = image.shape[:2]
        if not height or not width:
            raise ValueError("empty page image")
        ratio = min(640 / width, 640 / height)
        new_w, new_h = max(1, int(width * ratio)), max(1, int(height * ratio))
        pad_x, pad_y = (640 - new_w) // 2, (640 - new_h) // 2
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        raw = np.asarray(self._session.run(None, {self._input_name: tensor})[0])
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] < 5:
            raise ValueError(f"Unexpected panel model output shape: {raw.shape}")
        rows = raw[0]
        valid = np.isfinite(rows[:, :5]).all(axis=1) & (rows[:, 4] >= 0.5)
        rows = rows[valid]
        boxes = []
        for cx, cy, bw, bh, score in rows[:, :5]:
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bw / 2
            if x2 > x1 and y2 > y1:
                boxes.append((float(x1), float(y1), float(x2), float(y2), float(score)))
        kept = _nms(boxes, 0.45)
        panels = []
        for x1, y1, x2, y2, _ in kept:
            x1, x2 = np.clip([(x1 - pad_x) / ratio, (x2 - pad_x) / ratio], 0, width)
            y1, y2 = np.clip([(y1 - pad_y) / ratio, (y2 - pad_y) / ratio], 0, height)
            ix1, iy1 = int(np.floor(x1)), int(np.floor(y1))
            ix2, iy2 = int(np.ceil(x2)), int(np.ceil(y2))
            if ix2 > ix1 and iy2 > iy1:
                panels.append(PanelRegion(index=0, x=ix1, y=iy1, width=ix2-ix1, height=iy2-iy1))
        panels = _sort_reading_order(panels, style)
        for index, panel in enumerate(panels):
            panel.index = index
        return panels


def _nms(boxes, threshold):
    kept = []
    for box in sorted(boxes, key=lambda item: item[4], reverse=True):
        x1, y1, x2, y2, _ = box
        area = (x2-x1) * (y2-y1)
        for other in kept:
            a1, b1, a2, b2, _ = other
            intersection = max(0, min(x2, a2)-max(x1, a1)) * max(0, min(y2, b2)-max(y1, b1))
            union = area + (a2-a1)*(b2-b1) - intersection
            if union > 0 and intersection / union > threshold:
                break
        else:
            kept.append(box)
    return kept
