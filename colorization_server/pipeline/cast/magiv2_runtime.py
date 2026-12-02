"""Lazy, serialized inference against the pinned MAGIv2 checkpoint."""
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from pipeline.cast.adapters import DEFAULT_HF_HUB_DIR

REVISION = "fbc890fec52977142e8ee00bfe26e9458b65517c"
EMBEDDER_ID = f"magiv2:{REVISION}"


class Magiv2Runtime:
    def __init__(self, snapshot: Path | None = None):
        self.snapshot = snapshot or (
            DEFAULT_HF_HUB_DIR / "models--ragavsachdeva--magiv2" / "snapshots" / REVISION
        )
        self._model = None
        self._lock = RLock()

    def unavailable_reason(self) -> str:
        if not (self.snapshot / "pytorch_model.bin").is_file():
            return "The MAGIv2 detector checkpoint is not installed."
        return ""

    def _load(self):
        reason = self.unavailable_reason()
        if reason:
            raise RuntimeError(reason)
        if self._model is None:
            from transformers import AutoConfig, AutoModel, ConditionalDetrConfig, ViTMAEConfig

            config = AutoConfig.from_pretrained(
                self.snapshot, trust_remote_code=True, local_files_only=True,
            )
            config.disable_ocr = True
            detection_config = config.detection_model_config.to_dict()
            detection_config["use_pretrained_backbone"] = False
            config.detection_model_config = ConditionalDetrConfig.from_dict(detection_config)
            config.crop_embedding_model_config = ViTMAEConfig.from_dict(
                config.crop_embedding_model_config.to_dict(),
            )
            self._model = AutoModel.from_pretrained(
                self.snapshot, config=config, trust_remote_code=True,
                local_files_only=True, weights_only=True,
            ).eval()
        return self._model

    @staticmethod
    def _gray_rgb(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)

    def _predict_page(self, page: np.ndarray) -> dict:
        import torch

        with self._lock, torch.inference_mode():
            return self._load().predict_detections_and_associations([self._gray_rgb(page)])[0]

    @staticmethod
    def _clip_box(box, width, height):
        x0, y0, x1, y1 = box
        left, top = max(0, int(x0)), max(0, int(y0))
        right, bottom = min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1)))
        if right > left and bottom > top:
            return left, top, right - left, bottom - top
        return None

    def detect_objects(self, page: np.ndarray) -> list[dict]:
        height, width = page.shape[:2]
        result = self._predict_page(page)
        objects = []
        for label in ("character", "panel", "text"):
            for raw_box in result[label + "s"]:
                box = self._clip_box(raw_box, width, height)
                if box:
                    objects.append({"label": label, "bbox": box})
        return objects

    def detect_cast(self, page: np.ndarray) -> tuple[list[dict], list[dict]]:
        height, width = page.shape[:2]
        result = self._predict_page(page)
        detections, speakers = [], []
        detection_ids, group_ids = {}, {}
        for index, (raw_box, label) in enumerate(zip(
            result["characters"], result["character_cluster_labels"], strict=True,
        )):
            box = self._clip_box(raw_box, width, height)
            if box:
                detection_id = len(detections) + 1
                detection_ids[index] = detection_id
                group_id = group_ids.setdefault(int(label), len(group_ids) + 1)
                detections.append({"id": detection_id, "bbox": box, "group_id": group_id})

        for text_index, character_index in result["text_character_associations"]:
            detection_id = detection_ids.get(character_index)
            if detection_id is not None and result["is_essential_text"][text_index]:
                box = self._clip_box(result["texts"][text_index], width, height)
                if box:
                    speakers.append({"text_bbox": box, "detection_id": detection_id})
        return detections, speakers

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        import torch

        with self._lock, torch.inference_mode():
            model = self._load()
            images = [self._gray_rgb(crop) for crop in crops]
            boxes = [[[0, 0, image.shape[1], image.shape[0]]] for image in images]
            embeddings = model.predict_crop_embeddings(images, boxes, batch_size=8)
            return np.concatenate([row.detach().cpu().numpy() for row in embeddings], axis=0)
