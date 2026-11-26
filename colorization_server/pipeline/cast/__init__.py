"""Feature-local Phase 4 (pipeline_v3) cast & canonical hint routing package.

Self-contained CPU/mockable implementation; ``pipeline_v3`` remains gated as
unavailable in ``pipeline.artifacts`` until shared integration and baselines
are explicitly approved.
"""
from .adapters import (
    AdapterCapabilities,
    CachedMagiv2DetectorAdapter,
    CachedMagiv2EmbedderAdapter,
    CharacterDetectorAdapter,
    CropEmbedderAdapter,
    HardwareProfile,
    RegionClassifierAdapter,
    RegionClassifierBridge,
    adapt_batch_and_device,
    inspect_cast_runtime,
    probe_hardware,
)
from .bank import (
    CharacterBank,
    CharacterProfile,
    CharacterRefCrop,
    CharacterSwatch,
    load_bank_json,
    make_stable_character_id,
    save_bank_json,
)
from .hints import (
    DEFAULT_PATCH,
    UPDATABLE_HINT_FIELDS,
    VALID_HINT_SOURCES,
    HintDot,
    HintSet,
    apply_hint_edits,
    hint_set_fingerprint,
    to_mcv2_hint_points,
    v3_snapshot_provenance,
)
from .router import (
    CHARACTER_LABELS,
    AnalyzedRegion,
    CharacterMatch,
    PageAnalysis,
    analyze_page,
    match_crop_to_bank,
    route_hints,
)

__all__ = [
    "AdapterCapabilities",
    "AnalyzedRegion",
    "CHARACTER_LABELS",
    "CachedMagiv2DetectorAdapter",
    "CachedMagiv2EmbedderAdapter",
    "CharacterBank",
    "CharacterDetectorAdapter",
    "CharacterMatch",
    "CharacterProfile",
    "CharacterRefCrop",
    "CharacterSwatch",
    "CropEmbedderAdapter",
    "DEFAULT_PATCH",
    "HardwareProfile",
    "HintDot",
    "HintSet",
    "PageAnalysis",
    "RegionClassifierAdapter",
    "RegionClassifierBridge",
    "UPDATABLE_HINT_FIELDS",
    "VALID_HINT_SOURCES",
    "adapt_batch_and_device",
    "analyze_page",
    "apply_hint_edits",
    "hint_set_fingerprint",
    "inspect_cast_runtime",
    "load_bank_json",
    "make_stable_character_id",
    "match_crop_to_bank",
    "probe_hardware",
    "route_hints",
    "save_bank_json",
    "to_mcv2_hint_points",
    "v3_snapshot_provenance",
]
