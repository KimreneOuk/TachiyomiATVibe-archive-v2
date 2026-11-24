"""Real param parsers for the phone's two engines.

engines.mcv2_enhanced imports torch via the vendored core package — heavy,
so it is unit-tested here rather than inside the mock e2e subprocess.
"""
from engines.depth_shader import parse_depth_params
from engines.mcv2_enhanced import parse_mcv2enh_params


def test_mcv2enh_defaults():
    p, errs = parse_mcv2enh_params({})
    assert errs == []
    assert p.style == "neutral" and p.quality == "standard"
    assert p.chain is False and p.reset_session is False
    assert p.hints is True and p.denoise_sigma == -1


def test_mcv2enh_tier_and_chain_fields():
    p, errs = parse_mcv2enh_params({"model": "mcv2enh", "enh_quality": "ultra",
                                    "enh_style": "shonen", "enh_chain": "true",
                                    "enh_denoise_sigma": "0"})
    assert errs == []
    assert p.quality == "ultra" and p.style == "shonen"
    assert p.chain is True and p.denoise_sigma == 0


def test_mcv2enh_rejects_unknown_style_and_quality():
    _, errs = parse_mcv2enh_params({"enh_style": "nope"})
    assert any("style" in e for e in errs)
    _, errs = parse_mcv2enh_params({"enh_quality": "mega"})
    assert any("quality" in e for e in errs)


def test_mcv2enh_boolean_never_silently_true():
    p, errs = parse_mcv2enh_params({"enh_chain": "false"})
    assert errs == [] and p.chain is False


def test_depth_disabled_by_default_and_inert():
    p, errs = parse_depth_params({})
    assert errs == [] and p.enabled is False


def test_depth_enabled_fields_parse():
    p, errs = parse_depth_params({"enable_depth_shading": "1",
                                  "depth_shading_strength": "0.5",
                                  "depth_specular_strength": "0.2"})
    assert errs == []
    assert p.enabled is True and p.strength == 0.5 and p.specular == 0.2
    assert p.light == "auto"  # default when no direction field is sent
    assert set(("ao", "fog", "ink_shadow", "bloom")) <= set(vars(p))


def test_depth_disabled_ignores_bad_strength():
    p, errs = parse_depth_params({"enable_depth_shading": "0",
                                  "depth_shading_strength": "999"})
    assert errs == [] and p.enabled is False
