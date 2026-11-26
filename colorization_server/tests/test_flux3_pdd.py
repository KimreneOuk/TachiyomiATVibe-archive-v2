from api.phone_api import ENGINES_CATALOG
from engines.flux3_pdd import (
    MEGAPIXELS_DEFAULT,
    PDD_STEPS,
    PROMPT_BUBBLES,
    PROMPT_NO_REFERENCE,
    PROMPT_WITH_REFERENCE,
    Flux3PddEngine,
    parse_flux3_params,
)


class FakeComfy:
    server_address = "fake"

    def __init__(self):
        self.uploads = []
        self.workflow = None

    def is_healthy(self, timeout):
        return True

    def upload_bytes(self, data, name_hint):
        self.uploads.append(data)
        return name_hint

    def queue_prompt(self, workflow):
        self.workflow = workflow
        return "id"

    def wait_for_output(self, prompt_id, progress):
        return {"filename": "result.png"}

    def fetch_image(self, image):
        return b"result"


def run(params, refs=None):
    comfy = FakeComfy()
    meta, result = Flux3PddEngine(comfy).run(b"page", params, lambda *args: None, refs=refs)
    return comfy, meta, result


def graph_steps(comfy):
    return comfy.workflow["201"]["inputs"]["steps"]


def test_page_only_job_keeps_the_workflow_step_count_without_reference():
    params, errors = parse_flux3_params({})
    assert not errors
    comfy, meta, result = run(params)
    assert result == b"result"
    assert meta["steps"] == int(PDD_STEPS[0]) and meta["refs"] == 0
    graph = comfy.workflow
    assert graph["201"]["inputs"]["steps"] == PDD_STEPS[0]
    assert graph["205"]["inputs"]["sigmas"] == ["201", 1]
    assert graph["202"]["inputs"]["model"] == ["201", 0]
    assert graph["136"]["inputs"]["images.image0"] == ["138", 0]
    assert "images.image1" not in graph["136"]["inputs"]
    assert graph["104"]["inputs"]["text"] == PROMPT_NO_REFERENCE
    assert comfy.uploads == [b"page"]


def test_selected_steps_override_the_workflow_for_every_offered_count():
    for steps in PDD_STEPS:
        params, errors = parse_flux3_params({"f3_steps": steps})
        assert not errors and params.steps == steps
        comfy, meta, _ = run(params)
        assert graph_steps(comfy) == steps
        assert meta["steps"] == int(steps)


def test_step_counts_outside_the_pdd_schedule_are_rejected():
    for steps in ("6", "3", "0", "8.0", "16"):
        _, errors = parse_flux3_params({"f3_steps": steps})
        assert errors == ["steps must be one of 8, 4, 2"], steps


def test_reference_is_optional_and_attached_when_provided():
    params, errors = parse_flux3_params({"f3_megapixels": "0.5", "f3_steps": "4"})
    assert not errors
    comfy, meta, _ = run(params, refs=[b"ref"])
    graph = comfy.workflow
    assert meta["refs"] == 1 and meta["steps"] == 4
    assert graph["136"]["inputs"]["images.image1"] == ["reference_1", 0]
    assert graph["104"]["inputs"]["text"] == PROMPT_WITH_REFERENCE
    assert comfy.uploads == [b"page", b"ref"]
    assert graph["138"]["inputs"]["megapixels"] == 0.5


def test_every_reference_count_gets_the_reference_prompt_word_for_word():
    params, errors = parse_flux3_params({})
    assert not errors
    comfy, meta, _ = run(params, refs=[b"ref", b"ref", b"ref"])
    assert meta["refs"] == 3
    assert comfy.workflow["104"]["inputs"]["text"] == PROMPT_WITH_REFERENCE
    assert comfy.workflow["136"]["inputs"]["images.image3"] == ["reference_3", 0]


def test_an_explicit_prompt_overrides_both_default_prompts():
    for refs in (None, [b"ref"]):
        params, errors = parse_flux3_params({"f3_prompt": "  paint it red  "})
        assert not errors
        comfy, _, _ = run(params, refs=refs)
        assert comfy.workflow["104"]["inputs"]["text"] == "paint it red"


def test_default_prompts_never_name_a_lettered_image():
    for prompt in (PROMPT_NO_REFERENCE, PROMPT_WITH_REFERENCE):
        assert "Image A" not in prompt and "Image B" not in prompt
        assert prompt == prompt.strip() and "\n\n\n" not in prompt


def test_default_prompts_end_with_the_bubble_rule():
    for prompt in (PROMPT_NO_REFERENCE, PROMPT_WITH_REFERENCE):
        assert prompt.endswith("\n\n" + PROMPT_BUBBLES)
    assert PROMPT_BUBBLES == (
        "Preserve all speech bubbles, dialogue, lettering, punctuation, and sound effects exactly. "
        "Keep bubbles white with crisp borders and do not blur, redraw, or replace the text."
    )


def test_megapixels_are_limited_to_the_offered_range():
    for value in ("0.25", "1.0", "1.5"):
        params, errors = parse_flux3_params({"f3_megapixels": value})
        assert not errors and params.megapixels == float(value), value
    for value in ("0.2", "1.55", "2.0"):
        _, errors = parse_flux3_params({"f3_megapixels": value})
        assert errors == ["megapixels must be between 0.25 and 1.5"], value


def test_catalog_offers_steps_only_to_flux3_and_disables_chaining():
    spec = ENGINES_CATALOG["flux3pdd"]
    steps = next(p for p in spec["params"] if p["key"] == "f3_steps")
    assert steps["options"] == list(PDD_STEPS) and steps["default"] == PDD_STEPS[0]
    for engine, other in ENGINES_CATALOG.items():
        offered = {p["key"] for p in other["params"]}
        assert ("f3_steps" in offered) == (engine == "flux3pdd"), engine
    assert spec["features"]["refs"] is True
    assert spec["features"]["chapter"] is False
    assert parse_flux3_params({"f3_megapixels": "bad"})[1]


def test_catalog_sells_the_size_as_a_plain_range_without_presets():
    spec = ENGINES_CATALOG["flux3pdd"]
    assert spec["tiers"] == [] and spec["tier_map"] == {}
    size = next(p for p in spec["params"] if p["key"] == "f3_megapixels")
    assert (size["type"], size["min"], size["max"], size["step"]) == ("range", 0.25, 1.5, 0.05)
    assert size["default"] == str(MEGAPIXELS_DEFAULT)
    for engine, other in ENGINES_CATALOG.items():
        offered = {p["key"] for p in other["params"]}
        assert ("f3_megapixels" in offered) == (engine == "flux3pdd"), engine


def test_switching_comfy_proxy_does_not_unload_the_new_model():
    from engines.registry import EngineRegistry

    class Warm:
        def warm(self):
            return True

    unloaded = []
    def proxy(name):
        return {"proxy": True, "service": Warm(), "unload": lambda: unloaded.append(name)}
    registry = EngineRegistry({"flux2klein": proxy("flux2"), "flux3pdd": proxy("flux3")})
    registry.park_proxy_cache("flux3pdd")
    assert unloaded == []
    registry.park_proxy_cache("mcv2enh")
    assert unloaded == ["flux2", "flux3"]
