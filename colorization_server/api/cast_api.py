"""Cast review, hint authoring and named character-bank endpoints."""
from __future__ import annotations

import io
import hashlib
import json
import os
import threading
from typing import Any, Optional

import numpy as np
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from PIL import Image

from config import MAX_PAGE_BYTES
from engines.image_codec import decode_bgr
from pipeline.cast.adapters import (
    CachedMagiv2DetectorAdapter,
    CachedMagiv2EmbedderAdapter,
    HardwareProfile,
    inspect_cast_runtime,
)
from pipeline.cast.bank import CharacterBank
from pipeline.cast.hints import HintSet, apply_hint_edits, hint_set_fingerprint, v3_snapshot_provenance
from pipeline.cast.router import PageAnalysis, analyze_page, route_hints


class InMemoryBankStore:
    """Default bank store keyed by scope; swap for disk persistence at integration."""

    def __init__(self) -> None:
        self._banks: dict[str, CharacterBank] = {}
        self._lock = threading.Lock()

    def load(self, scope: str) -> CharacterBank | None:
        with self._lock:
            return self._banks.get(scope)

    def save(self, bank: CharacterBank) -> None:
        with self._lock:
            self._banks[bank.scope] = bank


class _CacheOverflow(Exception):
    """Single analysis exceeds the whole cache byte budget."""


class _AnalysisCache:
    """Hard byte-capped in-memory (PageAnalysis, masks) store, opaque ids.

    Full-res per-region masks are the memory driver, so the cap is bytes:
    inserting evicts oldest entries until the item fits, and an item larger
    than the whole budget is REFUSED (_CacheOverflow) — total never exceeds
    the budget. Nothing here touches disk.
    """

    def __init__(self, max_bytes: int = 256 * 1024 * 1024) -> None:
        self._max_bytes = max(1, int(max_bytes))
        self._items: dict[str, tuple[int, tuple[PageAnalysis, dict[str, np.ndarray]]]] = {}
        self._total = 0
        self._counter = 0
        self._lock = threading.Lock()
        self.last_put_bytes = 0

    @property
    def byte_budget(self) -> int:
        return self._max_bytes

    def _usage(self, masks: dict[str, np.ndarray]) -> int:
        return sum(int(np.asarray(m).nbytes) for m in masks.values()) + 4096

    def put(self, analysis: PageAnalysis, masks: dict[str, np.ndarray]) -> str:
        with self._lock:
            usage = self._usage(masks)
            if usage > self._max_bytes:
                raise _CacheOverflow(
                    f"analysis mask footprint {usage} bytes exceeds the cast "
                    f"cache byte budget {self._max_bytes}"
                )
            while self._items and self._total + usage > self._max_bytes:
                oldest = next(iter(self._items))
                self._total -= self._items.pop(oldest)[0]
            self._counter += 1
            key = f"an_{self._counter}"
            self._items[key] = (usage, (analysis, masks))
            self._total += usage
            self.last_put_bytes = usage
            return key

    def get(self, analysis_id: Any) -> tuple[PageAnalysis, dict[str, np.ndarray]] | None:
        if not analysis_id:
            return None
        with self._lock:
            found = self._items.get(str(analysis_id))
            return found[1] if found is not None else None

    def gone_detail(self, analysis_id: Any) -> str:
        return (
            f"analysis_id '{analysis_id}' expired or was evicted from the in-memory "
            f"cast cache (byte budget {self._max_bytes}). Cached masks are gone, so "
            "hints_fingerprint cannot be resolved until re-analysis; the hint_set "
            "submitted with this request is unaffected."
        )


def _rgb_entry(entry: Any) -> tuple[int, int, int]:
    if isinstance(entry, str):
        h = entry.strip().lstrip("#")
        if len(h) != 6:
            raise ValueError(f"bad hex colour {entry!r}")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    if isinstance(entry, (list, tuple)) and len(entry) == 3:
        return (int(entry[0]), int(entry[1]), int(entry[2]))
    if isinstance(entry, dict) and isinstance(entry.get("rgb"), (list, tuple)) and len(entry["rgb"]) == 3:
        rgb = entry["rgb"]
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    raise ValueError(f"unsupported palette entry {entry!r}")


def _palette_from_raw(raw: Any) -> dict[str, list[tuple[int, int, int]]] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("fallback_palette must be an object of label -> entries")
    out: dict[str, list[tuple[int, int, int]]] = {}
    for label, entries in raw.items():
        if not isinstance(entries, list):
            raise ValueError(f"palette entries for '{label}' must be a list")
        out[str(label)] = [_rgb_entry(e) for e in entries]
    return out or None


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise HTTPException(status_code=400, detail="expected a list of ids")
    return [str(v) for v in value]


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(v, dict) for v in value):
        raise HTTPException(status_code=400, detail="expected a list of objects")
    return value


def _size_guard(limit: int, label: str):
    """Reject oversized requests from headers before any body is parsed."""
    def guard(request: Request) -> None:
        raw = request.headers.get("content-length")
        if raw is not None and raw.isdigit() and int(raw) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"{label} exceeds {limit} bytes (Content-Length)",
            )
    return guard


class CastApi:
    """v3 cast endpoints; every adapter, store and limit is injectable.

    Routes run as sync handlers (FastAPI threadpool) so CPU segmentation and
    hint routing never block the event loop serving generation polling.
    Limits are route-local: Content-Length is refused before body parsing
    (chunked transfer-encoding without a length is a server-level concern
    and is documented as such, not faked).
    """

    def __init__(
        self,
        *,
        detector: Any = None,
        embedder: Any = None,
        classifier: Any = None,
        bank_store: Any = None,
        review: Any = None,
        hw: HardwareProfile | None = None,
        analysis_cache_bytes: int = 256 * 1024 * 1024,
        max_decoded_pixels: int = 40_000_000,
        max_upload_bytes: int = MAX_PAGE_BYTES,
        max_json_bytes: int = 2 * 1024 * 1024,
        max_hint_points: int = 512,
        max_regions: int = 512,
        max_list_entries: int = 512,
    ) -> None:
        self._detector = detector if detector is not None else CachedMagiv2DetectorAdapter()
        self._embedder = embedder if embedder is not None else CachedMagiv2EmbedderAdapter()
        self._classifier = classifier
        self._bank_store = bank_store if bank_store is not None else InMemoryBankStore()
        self._review = review
        # Capability reporting never initializes CUDA: default to a CPU-only
        # profile; hardware adaptation happens only inside cleared model runs.
        self._hw = hw if hw is not None else HardwareProfile(
            cuda_available=False, free_vram_bytes=0, total_vram_bytes=0,
            cpu_count=os.cpu_count() or 1,
        )
        self._analyses = _AnalysisCache(analysis_cache_bytes)
        self._max_decoded_pixels = max(1, int(max_decoded_pixels))
        self._max_upload_bytes = max(1, int(max_upload_bytes))
        self._max_json_bytes = max(1, int(max_json_bytes))
        self._max_hint_points = max(1, int(max_hint_points))
        self._max_regions = max(1, int(max_regions))
        self._max_list_entries = max(1, int(max_list_entries))

    def register(self, app: FastAPI) -> None:
        app.get("/api/cast/capabilities")(self._capabilities_route)
        app.post(
            "/api/cast/analyze",
            dependencies=[Depends(_size_guard(self._max_upload_bytes, "upload"))],
        )(self._analyze_route)
        app.post(
            "/api/cast/hints/edit",
            dependencies=[Depends(_size_guard(self._max_json_bytes, "JSON body"))],
        )(self._edit_route)
        app.post(
            "/api/cast/hints/route",
            dependencies=[Depends(_size_guard(self._max_json_bytes, "JSON body"))],
        )(self._route_route)
        app.get("/api/cast/bank")(self._bank_get_route)
        app.put(
            "/api/cast/bank",
            dependencies=[Depends(_size_guard(self._max_json_bytes, "JSON body"))],
        )(self._bank_put_route)
        if self._review is not None:
            app.get("/api/cast/review/bank")(self._review_bank_route)
            guards = [Depends(_size_guard(self._max_upload_bytes, "upload"))]
            app.post("/api/cast/review/references", dependencies=guards)(self._review_reference_route)
            app.post("/api/cast/review/analyze", dependencies=guards)(self._review_analyze_route)
            app.post("/api/cast/review/extract", dependencies=guards)(self._review_extract_route)
            app.post("/api/cast/review/profile", dependencies=[Depends(_size_guard(self._max_json_bytes, "JSON body"))])(self._review_profile_route)
            app.post("/api/cast/review/reference-set", dependencies=[Depends(_size_guard(self._max_json_bytes, "JSON body"))])(self._review_set_route)
            app.get("/api/cast/review/crop")(self._review_crop_route)

    @staticmethod
    def _review_text(value: str, label: str, limit: int = 200) -> str:
        value = value.strip()
        if not value or len(value) > limit:
            raise HTTPException(status_code=400, detail=f"{label} must contain 1 to {limit} characters")
        return value

    def _review_bank_route(self, scope: str = "") -> dict:
        scope = self._review_text(scope, "Bank scope")
        return {**self._review.bank(scope), "unavailable_reason": self._review.unavailable_reason()}

    def _review_profile_route(self, changes: dict = Body(...)) -> dict:
        scope = self._review_text(str(changes.get("scope", "")), "Bank scope")
        try:
            return self._review.update_profile(scope, str(changes.get("id", "")), changes)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _review_set_route(self, changes: dict = Body(...)) -> dict:
        scope = self._review_text(str(changes.get("scope", "")), "Bank scope")
        try:
            return self._review.update_reference_set(scope, changes)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _review_crop_route(self, scope: str, character_id: str, crop_id: str):
        try:
            image = self._review.crop_image(self._review_text(scope, "Bank scope"), character_id, crop_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def _review_reference_route(
        self, scope: str = Form(...), name: str = Form(...),
        files: list[UploadFile] = File(...), replace_crop: str = Form(""), character_id: str = Form(""),
    ) -> dict:
        scope = self._review_text(scope, "Bank scope")
        name = self._review_text(name, "Character name", 100)
        if not 1 <= len(files) <= 12:
            raise HTTPException(status_code=400, detail="Upload between 1 and 12 reference crops")
        examples = []
        remaining = self._max_upload_bytes
        for file in files:
            raw = self._read_bounded(file.file, remaining)
            remaining -= len(raw)
            examples.append((raw, self._decode_page(raw)))
        try:
            return self._review.add_examples(scope, name, examples, character_id=character_id, replace_crop=replace_crop)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (RuntimeError, ImportError, OSError) as exc:
            raise HTTPException(status_code=503, detail=f"MAGIv2 could not embed references: {exc}") from exc

    def _review_analyze_route(self, scope: str = Form(...), image: UploadFile = File(...)) -> dict:
        scope = self._review_text(scope, "Bank scope")
        raw = self._read_bounded(image.file, self._max_upload_bytes)
        raster = self._decode_page(raw)
        try:
            return {**self._review.analyze(scope, raster), "page_digest": hashlib.sha256(raw).hexdigest()}
        except (RuntimeError, ImportError, OSError, ValueError) as exc:
            raise HTTPException(status_code=503, detail=f"MAGIv2 could not analyze the page: {exc}") from exc

    def _review_extract_route(self, scope: str = Form(...), boxes: str = Form(...), name: str = Form(""),
                              image: UploadFile = File(...)) -> Response:
        scope = self._review_text(scope, "Bank scope")
        try:
            requested = json.loads(boxes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="boxes must be a JSON list") from exc
        if not isinstance(requested, list) or not 1 <= len(requested) <= self._max_hint_points:
            raise HTTPException(status_code=400, detail=f"Send between 1 and {self._max_hint_points} boxes")
        raw = self._read_bounded(image.file, self._max_upload_bytes)
        raster = self._decode_page(raw)
        try:
            archive, filename = self._review.extract_boxes(scope, raster, requested, name)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(archive, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    def _limits(self) -> dict[str, Any]:
        return {
            "max_upload_bytes": self._max_upload_bytes,
            "max_decoded_pixels": self._max_decoded_pixels,
            "max_json_bytes": self._max_json_bytes,
            "max_hint_points": self._max_hint_points,
            "max_regions": self._max_regions,
            "max_list_entries": self._max_list_entries,
            "analysis_cache_bytes": self._analyses.byte_budget,
            "analysis_cache_behavior": (
                "hard byte cap; oldest evicted to fit; single analyses larger "
                "than the budget are refused (413)"
            ),
            "request_size_enforcement": (
                "Content-Length refused before body parse; chunked bodies "
                "without a length are bounded only by the server, not here"
            ),
        }

    def _capabilities_route(self) -> dict[str, Any]:
        runtime = inspect_cast_runtime(
            detector=self._detector, embedder=self._embedder,
            classifier=self._classifier, hw=self._hw,
        )
        runtime["limits"] = self._limits()
        return runtime

    @staticmethod
    def _read_bounded(file_like: Any, limit: int) -> bytes:
        """Stream the upload in chunks; abort at the first byte over budget."""
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = file_like.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"page too large (>{limit} bytes)",
                )
            chunks.append(chunk)
        return b"".join(chunks)

    def _decode_page(self, raw: bytes) -> np.ndarray:
        # Header preflight first: a tiny compressed file may declare a huge
        # raster; never let cv2 decode past the pixel budget. PIL's own bomb
        # guard raises past its threshold — mapped to the same 413 below.
        import warnings

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as probe:
                    width, height = probe.size
        except Image.DecompressionBombError as exc:
            raise HTTPException(status_code=413, detail=f"declared raster exceeds the cast analysis cap: {exc}")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"undecodable image: {exc}")
        if width * height > self._max_decoded_pixels:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"decoded image {width}x{height} = {width * height} pixels exceeds "
                    f"the {self._max_decoded_pixels}-pixel cast analysis cap; downscale "
                    "the page or raise LAN_CAST_MAX_DECODED_PIXELS"
                ),
            )
        try:
            return decode_bgr(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"undecodable image: {exc}")

    def _analyze_route(
        self,
        image: Optional[UploadFile] = File(None),
        bank_scope: str = Form(""),
        fallback_palette: str = Form(""),
        include_uncertain: str = Form(""),
    ) -> dict[str, Any]:
        if image is None:
            raise HTTPException(status_code=400, detail="missing image")
        raw = self._read_bounded(image.file, self._max_upload_bytes)
        image.file.close()
        if not raw:
            raise HTTPException(status_code=400, detail="empty image")
        page_bgr = self._decode_page(raw)

        scope = bank_scope.strip()
        if len(scope) > 200:
            raise HTTPException(status_code=400, detail="bank_scope too long")
        bank = self._bank_store.load(scope) if scope else None
        try:
            palette = _palette_from_raw(fallback_palette)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid fallback_palette: {exc}")
        uncertain = include_uncertain.strip().lower() in ("1", "true", "yes")

        try:
            analysis, masks = analyze_page(
                page_bgr, bank=bank, classifier=self._classifier,
                detector=self._detector, embedder=self._embedder,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=503, detail=f"cast analysis unavailable: {exc}")
        hint_set = route_hints(
            analysis, bank, fallback_palette=palette,
            masks=masks, include_uncertain=uncertain,
        )
        try:
            analysis_id = self._analyses.put(analysis, masks)
        except _CacheOverflow as exc:
            raise HTTPException(status_code=413, detail=str(exc))
        return {
            "analysis_id": analysis_id,
            "analysis": analysis.to_dict(),
            "hints": hint_set.to_dict(),
            "hints_fingerprint": hint_set_fingerprint(hint_set, masks),
            "masks_resolved": True,
            "cache": {
                "mask_bytes": self._analyses.last_put_bytes,
                "byte_budget": self._analyses.byte_budget,
                "cached": True,
            },
            "v3_provenance": v3_snapshot_provenance(
                hint_set=hint_set, bank=bank, analysis=analysis, masks=masks,
            ),
        }
    def _hint_set_from_body(self, body: dict[str, Any]) -> HintSet:
        if not isinstance(body.get("hint_set"), dict):
            raise HTTPException(status_code=400, detail="hint_set object required")
        points = body["hint_set"].get("points")
        if isinstance(points, list) and len(points) > self._max_hint_points:
            raise HTTPException(
                status_code=413,
                detail=f"hint_set has {len(points)} points, over the {self._max_hint_points} cap",
            )
        try:
            return HintSet.from_dict(body["hint_set"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid hint_set: {exc}")

    def _bounded(self, value: Any, label: str) -> Any:
        if isinstance(value, list) and len(value) > self._max_list_entries:
            raise HTTPException(
                status_code=413,
                detail=f"{label} has {len(value)} entries, over the {self._max_list_entries} cap",
            )
        return value

    def _fingerprint_or_none(self, edited: HintSet, masks: dict[str, np.ndarray]) -> str | None:
        # Fingerprint only when every active mask resolves server-side; a
        # partial hash would break the byte-stability contract.
        try:
            return hint_set_fingerprint(edited, masks)
        except KeyError:
            return None

    def _edit_route(self, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        hint_set = self._hint_set_from_body(body)
        try:
            edited = apply_hint_edits(
                hint_set,
                updates=_dict_list(self._bounded(body.get("updates"), "updates")),
                additions=_dict_list(self._bounded(body.get("additions"), "additions")),
                disable_ids=_str_list(self._bounded(body.get("disable_ids"), "disable_ids")),
                delete_ids=_str_list(self._bounded(body.get("delete_ids"), "delete_ids")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid edits: {exc}")
        masks: dict[str, np.ndarray] | None = None
        if body.get("analysis_id"):
            found = self._analyses.get(body["analysis_id"])
            if found is None:
                raise HTTPException(status_code=410, detail=self._analyses.gone_detail(body["analysis_id"]))
            masks = found[1]
        active_refs = [p.mask_ref for p in edited.active_points() if p.mask_ref]
        masks_resolved = masks is not None and all(ref in masks for ref in active_refs)
        fingerprint = self._fingerprint_or_none(edited, masks) if masks_resolved else None
        return {
            "hints": edited.to_dict(),
            "hints_fingerprint": fingerprint,
            "masks_resolved": masks_resolved,
        }

    def _analysis_from_body(self, body: dict[str, Any]) -> tuple[PageAnalysis, dict[str, np.ndarray]]:
        if body.get("analysis_id"):
            found = self._analyses.get(body["analysis_id"])
            if found is None:
                raise HTTPException(status_code=410, detail=self._analyses.gone_detail(body["analysis_id"]))
            if len(found[0].regions) > self._max_regions:
                raise HTTPException(
                    status_code=413,
                    detail=(f"stored analysis has {len(found[0].regions)} regions, over "
                            f"the {self._max_regions} cap; raise LAN_CAST_MAX_REGIONS"),
                )
            return found
        if isinstance(body.get("analysis"), dict):
            regions = body["analysis"].get("regions")
            if isinstance(regions, list) and len(regions) > self._max_regions:
                raise HTTPException(
                    status_code=413,
                    detail=f"analysis has {len(regions)} regions, over the {self._max_regions} cap",
                )
            try:
                return PageAnalysis.from_dict(body["analysis"]), {}
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"invalid analysis: {exc}")
        raise HTTPException(status_code=400, detail="provide analysis_id or analysis")

    def _route_route(self, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        analysis, masks = self._analysis_from_body(body)
        existing = self._hint_set_from_body(body) if body.get("hint_set") else None
        scope = str(body.get("bank_scope") or "").strip()
        bank = self._bank_store.load(scope) if scope else None
        try:
            palette = _palette_from_raw(body.get("fallback_palette"))
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid fallback_palette: {exc}")
        routed = route_hints(
            analysis, bank, fallback_palette=palette,
            existing_hints=existing, masks=masks,
            include_uncertain=bool(body.get("include_uncertain")),
        )
        resolved = bool(body.get("analysis_id"))
        # Honest claim: every ACTIVE mask reference must actually resolve in
        # the current mask set; a preserved stale ref makes this False.
        active_refs = [p.mask_ref for p in routed.active_points() if p.mask_ref]
        masks_resolved = resolved and all(ref in masks for ref in active_refs)
        fingerprint = None
        if resolved and masks_resolved:
            fingerprint = self._fingerprint_or_none(routed, masks)
        return {
            "hints": routed.to_dict(),
            "hints_fingerprint": fingerprint,
            "masks_resolved": masks_resolved,
        }

    def _bank_get_route(self, scope: str = "") -> dict[str, Any]:
        scope = scope.strip()
        if not scope:
            raise HTTPException(status_code=400, detail="scope query parameter required")
        bank = self._bank_store.load(scope)
        return {"scope": scope, "bank": bank.to_dict() if bank is not None else None}

    def _bank_put_route(self, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw = body.get("bank")
        if not isinstance(raw, dict):
            raise HTTPException(status_code=400, detail="bank object required")
        characters = raw.get("characters")
        if isinstance(characters, list) and len(characters) > self._max_list_entries:
            raise HTTPException(
                status_code=413,
                detail=f"bank has {len(characters)} characters, over the {self._max_list_entries} cap",
            )
        try:
            bank = CharacterBank.from_dict(raw)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid bank: {exc}")
        self._bank_store.save(bank)
        return {"saved": True, "bank": bank.to_dict()}
