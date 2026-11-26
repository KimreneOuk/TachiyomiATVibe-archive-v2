"""CPU-only tests for pipeline.cast.bank (CharacterBank, stable IDs, crop provenance)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline import artifacts as v0_artifacts
from pipeline.cast.bank import (
    CharacterBank,
    CharacterProfile,
    CharacterRefCrop,
    CharacterSwatch,
    load_bank_json,
    make_stable_character_id,
    save_bank_json,
)


def _unit(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    return (arr / float(np.linalg.norm(arr))).tolist()


def test_v0_character_bank_deserializes_into_cast_bank():
    v0_bk = v0_artifacts.CharacterBank(
        scope="ch-01",
        characters=[
            v0_artifacts.CharacterProfile(
                name="Hero",
                refs=1,
                swatches=[v0_artifacts.CharacterSwatch(rgb=(12, 34, 56), hex="#0c2238", weight=1.0, label="hair")],
            )
        ],
    )
    raw = json.loads(json.dumps(v0_bk.to_dict()))
    bk = CharacterBank.from_dict(raw)
    assert bk.scope == "ch-01"
    assert bk.bank_id.startswith("bank_")
    assert bk.revision == 1
    assert len(bk.characters) == 1
    assert bk.characters[0].character_id.startswith("char_")
    assert bk.characters[0].swatches[0].swatch_id.startswith("sw_")


def test_stable_ids_collision_disambiguation_and_crop_provenance():
    id_a = make_stable_character_id(" Akira ", scope="chapter-21", ref_crop_hashes=["b", "a"])
    id_b = make_stable_character_id("akira", scope="chapter-21", ref_crop_hashes=["a", "b"])
    assert id_a == id_b and id_a.startswith("char_") and len(id_a) == 17

    dup_bank = CharacterBank(
        scope="ch1",
        characters=[CharacterProfile(name="Twin"), CharacterProfile(name="Twin")],
    )
    assert len({c.character_id for c in dup_bank.characters}) == 2

    hero = CharacterProfile(
        name="Akira",
        refs=2,
        swatches=[
            CharacterSwatch(rgb=(220, 220, 240), hex="#dcdcf0", weight=0.3, label="hair"),
            CharacterSwatch(rgb=(20, 30, 70), hex="#141e46", weight=0.7, label="hair"),
        ],
        ref_crops=[
            CharacterRefCrop("", "aaa111", (0, 0, 50, 50), embedder_id="magiv2_crop_embedder", embedding=_unit([1.0, 0.0])),
            CharacterRefCrop("", "bbb222", (10, 10, 40, 40), embedder_id="magiv2_crop_embedder", embedding=_unit([0.96, 0.28])),
        ],
    )
    bank = CharacterBank(scope="ch21", characters=[hero], embedder_id="magiv2_crop_embedder")
    # Darkest-first swatch ordering
    ordered = bank.characters[0].swatches_for_label("hair")
    assert [s.hex for s in ordered] == ["#141e46", "#dcdcf0"]

    mean_vec = bank.characters[0].mean_embedding()
    assert mean_vec is not None
    assert np.isclose(np.linalg.norm(mean_vec), 1.0, atol=1e-5)

    # Roundtrip preserves IDs & embedding sha256
    restored = CharacterBank.from_dict(json.loads(json.dumps(bank.to_dict())))
    assert restored.characters[0].character_id == bank.characters[0].character_id
    assert len(restored.characters[0].ref_crops[0].embedding_sha256) == 64

    # Inconsistent embedding dimensions fail loudly
    broken = CharacterProfile(
        name="Broken",
        ref_crops=[
            CharacterRefCrop("", "r1", (0, 0, 1, 1), embedding=[1.0, 0.0]),
            CharacterRefCrop("", "r2", (0, 0, 1, 1), embedding=[1.0, 0.0, 0.0]),
        ],
    )
    with pytest.raises(ValueError, match="inconsistent embedding dimensions"):
        broken.mean_embedding()


def test_upsert_remove_and_json_file_roundtrip(tmp_path):
    bank = CharacterBank(scope="ch09")
    card = CharacterProfile(name="Kuro", notes="initial")
    bank.upsert_card(card)
    assert bank.revision == 2
    cid = card.character_id

    bank.upsert_card(CharacterProfile(name="Kuro", character_id=cid, notes="updated"))
    assert bank.revision == 3
    assert bank.get(cid).notes == "updated"

    path = tmp_path / "cast" / "bank.json"
    save_bank_json(path, bank)
    loaded = load_bank_json(path)
    assert loaded.to_dict() == bank.to_dict()

    assert loaded.remove_card(cid) is True
    assert loaded.revision == 4
    assert loaded.remove_card(cid) is False
