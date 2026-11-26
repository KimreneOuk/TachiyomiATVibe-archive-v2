"""Draft service: generates MCV2 drafts for FLUX.2 Klein refine.
Pre-colorizes with official/enhanced MCV2, parks devices, and preps chroma.
"""
import uuid
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from config import RUNS_DIR
from engines import clip_device
from engines.clip_device import CLIP_NEED_BYTES
from engines.cover_hints import cover_hint_points, dominant_grid_points
from engines.cover_palette import CoverPalette, PALETTE_DOMINANT, PALETTE_LEGACY, swatch_card
from engines.draft_chroma import CHROMA, INK_GRAY, PAPER_GRAY, prep_for_refine
from engines.image_codec import decode_bgr, encode_png_bgr
from engines.mcv2_enhanced import Mcv2EnhParams, VRAM_NEED_BYTES
from engines.mcv2_official import Mcv2OfficialParams
from pipeline.run_snapshot import hint_fingerprint

DRAFT_NEED_BYTES = VRAM_NEED_BYTES + CLIP_NEED_BYTES  # 1.7 GB + 1 GB


class DraftService:
    """Manages MCV2 draft generation stages for FLUX.2 refine."""

    def __init__(self, official, enh, make_room: Callable[[int], str | None] | None = None,
                 runs_dir: Path = RUNS_DIR):
        self._official = official
        self._enh = enh
        self.make_room = make_room
        self._runs_dir = Path(runs_dir)
        self._runs_dir.mkdir(parents=True, exist_ok=True)

    def _stage_writer(self, stamp: str, label: str, png: bytes, stages: list) -> None:
        name = f"draftstages_{stamp}_{label}.png"
        (self._runs_dir / name).write_bytes(png)
        stages.append({"label": label, "url": f"/runs/{name}"})

    def _refine_input(self, image_bytes: bytes, draft_png: bytes, stamp: str, stages: list,
                      page_bgr: np.ndarray | None = None,
                      chroma: float | None = None) -> tuple[bytes, str]:
        if page_bgr is None:
            page_bgr = decode_bgr(image_bytes)
        draft_bgr = decode_bgr(draft_png)
        h, w = page_bgr.shape[:2]
        if draft_bgr.shape[:2] != (h, w):
            draft_bgr = cv2.resize(draft_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
        keep_chroma = CHROMA if chroma is None else float(chroma)
        prepped_bgr = prep_for_refine(draft_bgr, page_bgr, chroma=keep_chroma)
        prepped_png = encode_png_bgr(prepped_bgr)
        self._stage_writer(stamp, "refine_input", prepped_png, stages)
        note = (f"neutral on ink <{INK_GRAY} and paper >{PAPER_GRAY}, "
                f"remaining chroma x{keep_chroma}")
        return prepped_png, note

    def plain_draft(self, image_bytes: bytes, progress, params,
                    palette: CoverPalette | None = None) -> tuple[bytes, dict]:
        stamp, stages = uuid.uuid4().hex[:8], []

        def sink(label: str, bgr) -> None:
            self._stage_writer(stamp, label, encode_png_bgr(bgr), stages)

        if self.make_room is not None:
            self.make_room(VRAM_NEED_BYTES)
        self._official.park("cuda")
        meta, draft_png = self._official.run(image_bytes, Mcv2OfficialParams(), progress, stage_sink=sink)
        self._official.park("cpu")
        meta["stages"] = stages
        if palette is not None:
            meta["palette"] = "ignored: the plain MCV2 draft has no hint channel"
        refine_png, refine_note = self._refine_input(
            image_bytes, draft_png, stamp, stages,
            chroma=getattr(params, "draft_chroma", None))
        meta["chroma_prep"] = refine_note
        return refine_png, meta

    def guided_draft(self, image_bytes: bytes, progress, params,
                     palette: CoverPalette | None = None) -> tuple[bytes, dict]:
        stamp, stages = uuid.uuid4().hex[:8], []
        grid = []
        if self.make_room is not None:
            self.make_room(DRAFT_NEED_BYTES)
        hints = None
        page_bgr = decode_bgr(image_bytes)
        if palette is not None:
            card = swatch_card(palette)
            self._stage_writer(stamp, "palette", encode_png_bgr(card), stages)

            for diag_name, diag_bytes in getattr(palette, "diagnostics", ()):
                self._stage_writer(stamp, diag_name, diag_bytes, stages)

            def diag_sink(label: str, bgr: np.ndarray) -> None:
                self._stage_writer(stamp, label, encode_png_bgr(bgr), stages)

            with clip_device.active() as classifier:
                hints = cover_hint_points(page_bgr, classifier, palette, diagnostic_sink=diag_sink)

            # Opt-in: the MCT2 median-cut swatches join as fixed-grid guidance
            # dots — an experimental approximation of ours that can colour
            # unrelated objects; unassigned regions stay model-chosen.
            if getattr(params, "palette_mode", PALETTE_LEGACY) == PALETTE_DOMINANT:
                grid = dominant_grid_points(page_bgr, palette, occupied_cells=hints or ())
            hints = (hints or []) + grid

        self._enh.park("cuda")
        style = getattr(params, "draft_style", "neutral")
        chapter_id = getattr(params, "chapter_id", "")
        chain = bool(chapter_id) and not bool(getattr(params, "chain_reset", False))
        p_enh = Mcv2EnhParams(
            quality="draft",
            style=style,
            chain=chain,
            hints=hints is None,
            ref_hints=hints,
        )
        meta, draft_png = self._enh.run(image_bytes, p_enh, progress)
        self._enh.park("cpu")
        self._stage_writer(stamp, "mcv2enh_draft", draft_png, stages)
        meta["stages"] = stages
        if hints:  # guidance actually fed to the draft pass; unknown stays absent
            meta["hints_fingerprint"] = hint_fingerprint(hints)
        if grid:
            meta["dominant_hints"] = len(grid)  # count only — guidance, not enforcement
        refine_png, refine_note = self._refine_input(
            image_bytes, draft_png, stamp, stages, page_bgr=page_bgr,
            chroma=getattr(params, "draft_chroma", None))
        meta["chroma_prep"] = refine_note
        return refine_png, meta

    @property
    def providers(self) -> dict:
        return {"mcv2official": self.plain_draft, "mcv2enh": self.guided_draft}
