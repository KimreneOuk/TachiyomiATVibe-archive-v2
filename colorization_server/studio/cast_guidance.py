"""Validate captured cast guidance before Studio admits a generation run."""
from __future__ import annotations

import json
import re
from typing import TypedDict


class CastBox(TypedDict):
    character_id: str
    bbox: list[int]


class CastPageGuidance(TypedDict, total=False):
    text: str
    boxes: list[CastBox]
    set_id: str
    bank_revision: int


def parse_cast_guidance(raw: str, page_count: int) -> dict[str, CastPageGuidance]:
    pages = json.loads(raw)
    if not isinstance(pages, dict) or not 1 <= len(pages) <= page_count:
        raise ValueError("Provide cast guidance for each uploaded page.")
    result = {}
    for digest, page in pages.items():
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid cast guidance page digest.")
        if isinstance(page, str):
            page = {"text": page}
        if not isinstance(page, dict) or not page.keys() <= {"text", "boxes", "set_id", "bank_revision"}:
            raise ValueError("Invalid cast guidance record.")
        text = page.get("text")
        boxes = page.get("boxes", [])
        set_id = page.get("set_id", "")
        revision = page.get("bank_revision", 1)
        if (not isinstance(text, str) or len(text) > 8000
                or not isinstance(set_id, str) or len(set_id) > 100
                or type(revision) is not int or revision < 1
                or not isinstance(boxes, list) or len(boxes) > 512):
            raise ValueError("Invalid cast guidance metadata.")
        for box in boxes:
            if not isinstance(box, dict) or box.keys() != {"character_id", "bbox"}:
                raise ValueError("Invalid cast box record.")
            character = box["character_id"]
            bbox = box["bbox"]
            if (not isinstance(character, str) or not 1 <= len(character) <= 100
                    or not isinstance(bbox, list) or len(bbox) != 4
                    or any(type(n) is not int or n < 0 for n in bbox) or min(bbox[2:]) < 1):
                raise ValueError("Invalid cast box coordinates.")
        result[digest] = page
    return result
