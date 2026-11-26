"""Device placement for the vendored CLIP models.
Parks CLIP models in RAM when idle and wakes them on GPU during classification.
"""
from contextlib import contextmanager

import gc

import torch

import core.character_memory as character_memory
import core.guided_colorist as guided_colorist
from core.region_classifier import RegionClassifier

PARKED = "cpu"
ACTIVE = "cuda"
CLIP_NEED_BYTES = 1_000_000_000  # 1 GB headroom for CLIP load


def shared_classifier() -> RegionClassifier:
    """The one region classifier every guided pipeline shares."""
    return guided_colorist._get_classifier()


def park(device: str) -> None:
    """Move both CLIP models to ``device`` and release what they vacated."""
    if device == ACTIVE and not torch.cuda.is_available():
        device = PARKED
    classifier = guided_colorist._shared_classifier
    if classifier is not None and classifier._model is not None:
        classifier._model.to(device)
        classifier._text_embeds = classifier._text_embeds.to(device)
        classifier._device = device
    if character_memory._CLIP_MODEL is not None:
        character_memory._CLIP_MODEL.to(device)
        character_memory._CLIP_DEVICE = device
    _release()


def drop() -> None:
    """Forget both models and free their memory; the next use reloads them."""
    with guided_colorist._classifier_lock:
        guided_colorist._shared_classifier = None
    character_memory._CLIP_MODEL = None
    character_memory._CLIP_PROCESSOR = None
    gc.collect()
    _release()


def _release() -> None:
    """Hand cached allocator blocks back to the driver (other processes need them)."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def active():
    """CLIP on the GPU for the block, parked back in RAM on exit."""
    park(ACTIVE)
    try:
        yield shared_classifier()
    finally:
        park(PARKED)
