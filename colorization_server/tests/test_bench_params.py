"""Bench engine param parsers: defaults, bounds and field-name precedence."""
from engines.mangalight import parse_mangalight_params
from engines.mcv2_official import parse_mcv2official_params


def test_mcv2official_defaults_and_bounds():
    p, errors = parse_mcv2official_params({})
    assert (p.infer_size, p.denoise_sigma) == (768, 15) and errors == []

    p, errors = parse_mcv2official_params({"off_infer_size": "512", "off_denoise_sigma": "0"})
    assert (p.infer_size, p.denoise_sigma) == (512, 0) and errors == []

    p, errors = parse_mcv2official_params({"off_infer_size": "700"})
    assert "infer_size" in " ".join(errors)

    p, errors = parse_mcv2official_params({"off_denoise_sigma": "-1"})
    assert "denoise_sigma" in " ".join(errors)


def test_mangalight_defaults_and_ml_key_precedence():
    p, errors = parse_mangalight_params({})
    assert (p.recipe, p.denoise_mode, p.infer_size, p.use_sam) == ("branch", "FFDNET", 768, True)
    assert errors == []

    # ml_ keys win over the legacy bare keys, which still work alone
    p, errors = parse_mangalight_params({"denoise_mode": "FFDNET", "ml_denoise_mode": "NONE"})
    assert p.denoise_mode == "NONE" and errors == []
    p, _ = parse_mangalight_params({"denoise_mode": "NONE"})
    assert p.denoise_mode == "NONE"

    p, errors = parse_mangalight_params({"ml_recipe": "upstream", "infer_size": "1024",
                                         "use_sam": "false"})
    assert (p.recipe, p.infer_size, p.use_sam) == ("upstream", 1024, False) and errors == []

    p, errors = parse_mangalight_params({"ml_recipe": "bogus", "infer_size": "700"})
    joined = " ".join(errors)
    assert "recipe" in joined and "infer_size" in joined


def test_flux2_draft_refine_flag():
    from engines.flux2_klein import parse_flux2_params

    p, errors = parse_flux2_params({"f2_draft_refine": "true"})
    assert p.draft_refine is True and errors == []

    p, _ = parse_flux2_params({"f2_draft_refine": "false"})
    assert p.draft_refine is False

    p, _ = parse_flux2_params({})
    assert p.draft_refine is False

    p, errors = parse_flux2_params({"f2_draft_source": "mcv2enh"})
    assert p.draft_source == "mcv2enh" and errors == []

    p, errors = parse_flux2_params({"f2_draft_source": "bogus"})
    assert "draft_source" in " ".join(errors)

    p, errors = parse_flux2_params({"f2_draft_style": "webtoon"})
    assert p.draft_style == "webtoon" and errors == []

    p, errors = parse_flux2_params({"f2_draft_style": "nope"})
    assert "draft_style" in " ".join(errors)
