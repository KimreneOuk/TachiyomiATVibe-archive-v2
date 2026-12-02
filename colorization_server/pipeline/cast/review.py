"""Store named character examples and match detected page crops."""
import hashlib
import io
import threading
import re
import zipfile
from uuid import uuid4
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import cv2
from engines.cover_palette import describe_rgb

from pipeline.cast.bank import CharacterBank, CharacterProfile, CharacterRefCrop, CharacterSwatch, load_bank_json, save_bank_json
from pipeline.cast.magiv2_runtime import EMBEDDER_ID
from pipeline.cast.router import match_crop_to_bank

UNMATCHED_FOLDER = "Other"
_UNSAFE_FOLDER_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _folder_name(text: str) -> str:
    return _UNSAFE_FOLDER_CHARS.sub("_", text).strip(" .")[:60]


def _clamp_bbox(value, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Clip a bbox to the page; None when nothing of it remains."""
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise ValueError("Each box needs a bbox of four numbers")
    x, y, w, h = (round(v) for v in value)
    x, y, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    return None if right <= x or bottom <= y else (x, y, right - x, bottom - y)


class CastReview:
    def __init__(self, runtime, bank_dir: Path):
        self._runtime = runtime
        self._bank_dir = bank_dir
        self._lock = threading.RLock()

    def unavailable_reason(self) -> str:
        return self._runtime.unavailable_reason()

    def _path(self, scope: str) -> Path:
        return self._bank_dir / (hashlib.sha256(scope.encode()).hexdigest() + ".json")

    def load(self, scope: str) -> CharacterBank | None:
        with self._lock:
            path = self._path(scope)
            return load_bank_json(path) if path.is_file() else None

    def save(self, bank: CharacterBank) -> None:
        with self._lock:
            self._save(bank)

    def _save(self, bank: CharacterBank) -> None:
        self._bank_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self._bank_dir, delete=False) as file:
            temporary = Path(file.name)
        try:
            save_bank_json(temporary, bank)
            temporary.replace(self._path(bank.scope))
        finally:
            temporary.unlink(missing_ok=True)

    def _crop_path(self, scope: str, digest: str) -> Path:
        return self._path(scope).with_suffix("") / f"{digest}.jpg"

    def crop_image(self, scope: str, character_id: str, crop_id: str) -> bytes:
        with self._lock:
            bank = self.load(scope)
            profile = bank.get(character_id) if bank else None
            for crop in profile.ref_crops if profile else ():
                if crop.crop_id == crop_id and re.fullmatch(r"[0-9a-f]{64}", crop.ref_sha256):
                    path = self._crop_path(scope, crop.ref_sha256)
                    if path.is_file():
                        return path.read_bytes()
            raise KeyError("Reference crop image unavailable")

    def _prune_crops(self, bank: CharacterBank, candidates: set[str]) -> None:
        retained = {crop.ref_sha256 for c in bank.characters for crop in c.ref_crops}
        for digest in candidates - retained:
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                self._crop_path(bank.scope, digest).unlink(missing_ok=True)

    def update_profile(self, scope: str, character_id: str, changes: dict) -> dict:
        with self._lock:
            bank = self.load(scope) or CharacterBank(scope=scope)
            profile = bank.get(character_id) if character_id else CharacterProfile(name="", character_id=f"char_{uuid4().hex}")
            if profile is None:
                raise KeyError("Character profile not found")
            old_crops = {crop.ref_sha256 for crop in profile.ref_crops}
            if changes.get("delete") is True:
                if not bank.remove_card(character_id):
                    raise KeyError("Character profile not found")
                for reference_set in bank.reference_sets.values():
                    reference_set["palettes"].pop(character_id, None)
            else:
                name = changes.get("name", profile.name)
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
                    raise ValueError("Character name must contain 1 to 100 characters")
                if any(c.character_id != profile.character_id and c.name.casefold() == name.strip().casefold() for c in bank.characters):
                    raise ValueError("A character with that name already exists")
                profile.name = name.strip()
                if "swatches" in changes:
                    set_id = changes.get("set_id")
                    reference_set = bank.reference_sets.get(set_id) if set_id else None
                    if set_id and reference_set is None:
                        raise KeyError("Reference set not found")
                    swatches = changes["swatches"]
                    if not isinstance(swatches, dict) or not swatches.keys() <= {"hair", "skin", "eyes", "clothing"}:
                        raise ValueError("Invalid swatch roles")
                    existing = ([CharacterSwatch.from_dict(s) for s in reference_set["palettes"].get(profile.character_id, [])]
                                if reference_set else profile.swatches)
                    updated = [s for s in existing if s.label not in swatches]
                    for label, value in swatches.items():
                        if value is None:
                            continue
                        color = value.get("hex") if isinstance(value, dict) else None
                        description = value.get("description", "") if isinstance(value, dict) else None
                        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color) or not isinstance(description, str) or len(description) > 50:
                            raise ValueError("Invalid character swatch")
                        rgb = tuple(bytes.fromhex(color[1:]))
                        updated.append(CharacterSwatch(rgb, color.lower(), 1, label,
                                                       description=description.strip() or describe_rgb(rgb, label)))
                    if reference_set:
                        reference_set["palettes"][profile.character_id] = [s.to_dict() for s in updated]
                        if digest := changes.get("source_digest"):
                            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                                raise ValueError("Invalid palette source digest")
                            reference_set["source_digest"] = digest
                    else:
                        profile.swatches = updated
                if crop_id := changes.get("remove_crop"):
                    if all(c.crop_id != crop_id for c in profile.ref_crops):
                        raise KeyError("Reference crop not found")
                    profile.ref_crops = [c for c in profile.ref_crops if c.crop_id != crop_id]
                    profile.refs = len(profile.ref_crops)
                bank.upsert_card(profile)
            self._save(bank)
            if changes.get("delete") or changes.get("remove_crop"):
                self._prune_crops(bank, old_crops)
            return {**self._summary(bank), "edited_id": profile.character_id}

    def update_reference_set(self, scope: str, changes: dict) -> dict:
        with self._lock:
            bank = self.load(scope) or CharacterBank(scope=scope)
            set_id = changes.get("id") or ""
            if set_id and set_id not in bank.reference_sets:
                raise KeyError("Reference set not found")
            if changes.get("delete") is True:
                if not set_id:
                    raise ValueError("Select a saved reference set")
                del bank.reference_sets[set_id]
            else:
                name = changes.get("name")
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
                    raise ValueError("Reference set name must contain 1 to 100 characters")
                if not set_id:
                    set_id = uuid4().hex
                    source_id = changes.get("source_id")
                    if source_id:
                        source = bank.reference_sets.get(source_id)
                        if source is None:
                            raise KeyError("Reference set not found")
                        bank.reference_sets[set_id] = {**source, "palettes": dict(source["palettes"])}
                    else:
                        bank.reference_sets[set_id] = {"palettes": {
                            c.character_id: [s.to_dict() for s in c.swatches] for c in bank.characters if c.swatches}}
                bank.reference_sets[set_id]["name"] = name.strip()
            bank.revision += 1
            self._save(bank)
            return {"id": set_id}

    def add_examples(self, scope: str, name: str, examples: list[tuple[bytes, np.ndarray]], *,
                     character_id: str = "", replace_crop: str = "") -> dict:
        digests = [hashlib.sha256(raw).hexdigest() for raw, _ in examples]
        embeddings = self._runtime.embed([image for _, image in examples])
        with self._lock:
            bank = self.load(scope) or CharacterBank(scope=scope)
            profile = bank.get(character_id) if character_id else next(
                (card for card in bank.characters if card.name.casefold() == name.casefold()),
                CharacterProfile(name=name),
            )
            if profile is None:
                raise ValueError("Character profile not found")
            existing = {crop.ref_sha256 for crop in profile.ref_crops}
            old_crops = set(existing)
            if replace_crop:
                if len(examples) != 1 or not any(c.crop_id == replace_crop for c in profile.ref_crops):
                    raise ValueError("Select one image and an existing crop to replace")
                profile.ref_crops = [c for c in profile.ref_crops if c.crop_id != replace_crop]
                existing = {c.ref_sha256 for c in profile.ref_crops}
                if digests[0] in existing:
                    raise ValueError("That image is already a reference crop for this character")
            additions = []
            for (_, image), digest, embedding in zip(examples, digests, embeddings, strict=True):
                if digest not in existing:
                    additions.append(CharacterRefCrop(
                        crop_id="", ref_sha256=digest,
                        bbox=(0, 0, image.shape[1], image.shape[0]),
                        embedder_id=EMBEDDER_ID, embedding=embedding.tolist(),
                    ))
                    existing.add(digest)
            if len(profile.ref_crops) + len(additions) > 32:
                raise ValueError("Use at most 32 reference crops per character.")
            for digest, (_, image) in zip(digests, examples, strict=True):
                path = self._crop_path(scope, digest)
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    ok, encoded = cv2.imencode(".jpg", image)
                    if not ok:
                        raise ValueError("Could not save reference preview")
                    path.write_bytes(encoded.tobytes())
            if additions or replace_crop:
                profile.ref_crops.extend(additions)
                profile.refs = len(profile.ref_crops)
                bank.upsert_card(profile)
                self._save(bank)
                if replace_crop:
                    self._prune_crops(bank, old_crops)
            return self._summary(bank)

    @staticmethod
    def _summary(bank: CharacterBank) -> dict:
        return {"characters": [
            {"id": card.character_id, "name": card.name, "references": len(card.ref_crops)}
            for card in bank.characters
        ]}

    def bank(self, scope: str) -> dict:
        bank = self.load(scope) or CharacterBank(scope=scope)
        return {"revision": bank.revision, "reference_sets": bank.reference_sets, "characters": [
            {"id": c.character_id, "name": c.name, "references": len(c.ref_crops),
             "swatches": [s.to_dict() for s in c.swatches], "crops": [
                 {"id": r.crop_id, "available": bool(re.fullmatch(r"[0-9a-f]{64}", r.ref_sha256)) and self._crop_path(scope, r.ref_sha256).is_file()}
                 for r in c.ref_crops]}
            for c in bank.characters]}

    def analyze(self, scope: str, page: np.ndarray) -> dict:
        bank = self.load(scope)
        compatible = CharacterBank(scope=scope, characters=[
            CharacterProfile(
                name=card.name, character_id=card.character_id,
                ref_crops=[ref for ref in card.ref_crops if ref.embedder_id == EMBEDDER_ID],
            ) for card in (bank.characters if bank else [])
        ])
        detections, speakers = self._runtime.detect_cast(page)
        crops = [page[y:y+h, x:x+w] for x, y, w, h in (item["bbox"] for item in detections)]
        embeddings = self._runtime.embed(crops) if crops and any(c.ref_crops for c in compatible.characters) else [None] * len(detections)
        names = {card.character_id: card.name for card in compatible.characters}
        for detection, embedding in zip(detections, embeddings, strict=True):
            match = match_crop_to_bank(embedding, compatible)
            detection.update({
                "character_id": match.character_id,
                "name": names.get(match.character_id),
                "score": match.confidence, "reason": match.reason,
            })
        return {"width": page.shape[1], "height": page.shape[0], "detections": detections,
                "speaker_links": speakers, "bank_revision": bank.revision if bank else 1}

    def extract_boxes(self, scope: str, page: np.ndarray, boxes: list[dict], name: str = "") -> tuple[bytes, str]:
        """Crop every box from the page into a zip with one folder per character."""
        height, width = page.shape[:2]
        bank = self.load(scope)
        names = {card.character_id: card.name for card in (bank.characters if bank else [])}
        taken: set[str] = set()
        folder_by_character: dict[str, str] = {}

        def folder_for(character_id: str) -> str:
            if character_id not in names:
                return UNMATCHED_FOLDER
            if character_id not in folder_by_character:
                base = _folder_name(names[character_id]) or "Unnamed"
                if base.casefold() == UNMATCHED_FOLDER.casefold():
                    base = f"{base} ({character_id})"
                candidate, suffix = base, 2
                while candidate.casefold() in taken:
                    candidate, suffix = f"{base} ({suffix})", suffix + 1
                taken.add(candidate.casefold())
                folder_by_character[character_id] = candidate
            return folder_by_character[character_id]

        taken.add(UNMATCHED_FOLDER.casefold())
        folders: dict[str, list[tuple[int, int, np.ndarray]]] = {}
        for box in boxes:
            if not isinstance(box, dict):
                raise ValueError("Each box must be an object with a bbox and character_id")
            clipped = _clamp_bbox(box.get("bbox"), width, height)
            if clipped is None:
                continue
            x, y, w, h = clipped
            folders.setdefault(folder_for(box.get("character_id") or ""), []).append((y, x, page[y:y+h, x:x+w]))
        if not folders:
            raise ValueError("No boxes fall inside the page")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for folder, members in folders.items():
                for index, (_, _, crop) in enumerate(sorted(members, key=lambda member: member[:2]), start=1):
                    ok, encoded = cv2.imencode(".png", crop)
                    if not ok:
                        raise ValueError("Could not encode a box crop")
                    archive.writestr(f"{folder}/{index:02d}.png", encoded.tobytes())
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name[:100]).stem).strip("._") or "page"
        return buffer.getvalue(), f"{stem}_boxes.zip"
