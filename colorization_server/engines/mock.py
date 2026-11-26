"""Mock engines for the e2e suite: no models, no ComfyUI, no inference.

Selected only when CS_MOCK_ENGINES is set (run.py build()). Each run() logs a
submission record (engine, params, refs, image size) to the CS_MOCK_LOG JSONL
file so tests can assert the full parse+route path. CS_MOCK_DELAY seconds of
sleep per run keeps the queue bound observable.
"""
import json
import os
import time
from io import BytesIO

from PIL import Image

LOG_FILE = os.getenv("CS_MOCK_LOG", "")
RUN_DELAY = float(os.getenv("CS_MOCK_DELAY", "0"))

_PNG = BytesIO()
Image.new("RGB", (64, 64), (90, 200, 120)).save(_PNG, "PNG")
OUTPUT_PNG = _PNG.getvalue()


class MockParams:
    """Duck-typed params container with the errors() seam JobStore calls."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def errors(self) -> list[str]:
        return []


def _log(record: dict) -> None:
    if not LOG_FILE:
        return
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# resident sizes per engine name; engines absent from the dict report cold/0 MB
_RESIDENT_MB = {"mcv2enh": 2048, "mcv2official": 1600, "mangalight": 288}


class MockEngine:
    def __init__(self, name: str, draft_providers=None):
        self._name = name
        # draft_refine seam: source name -> (image_bytes, progress, params, palette) -> (png, meta)
        self._draft_providers = draft_providers
        self.last_load_secs = 0.0

    def resident(self) -> bool:
        return self._name in _RESIDENT_MB

    def estimate_mb(self) -> int:
        return _RESIDENT_MB.get(self._name, 0)

    def unload(self) -> None:
        pass

    def warm(self) -> bool:
        return True  # flux2klein proxy hint; mcv2enh resident() already True

    def warm_age_secs(self) -> float | None:
        return 12

    def run(self, image_bytes: bytes, params, progress, refs=None, *,
            restore_fn=None) -> tuple[dict, bytes]:
        if image_bytes == b"MOCK-FAIL":
            raise RuntimeError("mock failure requested")
        draft_meta = None
        if getattr(params, "draft_refine", False):
            provider = (self._draft_providers or {}).get(
                getattr(params, "draft_source", "mcv2enh"))
            if provider is not None:
                image_bytes, draft_meta = provider(image_bytes, progress, params, None)
        progress(0, 1, "mock")
        if RUN_DELAY:
            time.sleep(RUN_DELAY)
        _log({"engine": self._name, "params": dict(vars(params)),
              "refs": len(refs or []), "image_len": len(image_bytes),
              "draft": draft_meta is not None})
        return {"engine": self._name, "steps": getattr(params, "steps", None),
                "draft": draft_meta}, OUTPUT_PNG


class MockDepthShader:
    """Stands in for the depth aux service (shade returns the input untouched)."""

    last_load_secs = 0.0

    def resident(self) -> bool:
        return False

    def estimate_mb(self) -> int:
        return 0

    def unload(self) -> None:
        pass

    def shade(self, bgr, strength, specular, light, src_bgr=None, passes=None):
        return bgr, "mock-depth"


def mock_engines() -> dict:
    def entry(name: str, engine: MockEngine | None = None, **extra) -> dict:
        providers = extra.pop("draft_providers", None)
        e = engine or MockEngine(name, draft_providers=providers)
        return {
            "run": e.run, "rebuild": lambda d: MockParams(**d),
            "resident": e.resident,
            "estimate_mb": e.estimate_mb, "unload": e.unload,
            "service": e, **extra,
        }

    official = MockEngine("mcv2official")
    enh = MockEngine("mcv2enh")

    def f2_draft(image_bytes: bytes, progress, params, palette=None) -> tuple[bytes, dict]:
        meta, png = official.run(image_bytes, MockParams(infer_size=768, denoise_sigma=15), progress)
        meta["stages"] = [{"label": "ffdnnet", "url": "/runs/mock_ffdnet.png"},
                          {"label": "mcv2_draft", "url": "/runs/mock_draft.png"}]
        return png, meta

    def f2_draft_enh(image_bytes: bytes, progress, params, palette=None) -> tuple[bytes, dict]:
        style = getattr(params, "draft_style", "neutral")
        meta, png = enh.run(image_bytes, MockParams(style=style, quality="draft"), progress)
        meta["stages"] = [{"label": "mcv2enh_draft", "url": "/runs/mock_enh_draft.png"}]
        meta["style"] = style
        return png, meta

    return {
        "mcv2enh": entry("mcv2enh", enh),
        "mcv2official": entry("mcv2official", official),
        "mangalight": entry("mangalight"),
        "flux3pdd": entry("flux3pdd", proxy=True),
        "flux2klein": entry(
            "flux2klein",
            draft_providers={"mcv2official": f2_draft, "mcv2enh": f2_draft_enh},
            # weights live in the ComfyUI child: the sweeper must not "unload"
            # this engine (it would wipe ComfyUI's whole warm cache)
            proxy=True),
    }


def mock_aux() -> dict:
    depth = MockDepthShader()
    return {"depth": {"resident": depth.resident, "estimate_mb": depth.estimate_mb,
                      "unload": depth.unload, "service": depth}}


def mock_parse_mcv2enh(form) -> tuple[MockParams, list[str]]:
    """Mirrors the real parser's field normalization minus the heavy import."""
    p = MockParams(
        quality=(form.get("enh_quality") or "draft").strip().lower(),
        style=(form.get("enh_style") or "neutral").strip().lower(),
        chain=(form.get("enh_chain") or "").strip().lower() in ("true", "1", "yes", "on"),
        enable_depth_shading=(form.get("enable_depth_shading") or "").strip().lower()
        in ("true", "1", "yes", "on"),
    )
    return p, []


def mock_parse_mcv2official(form) -> tuple[MockParams, list[str]]:
    sizes = (512, 576, 640, 768, 896, 1024)
    infer_size = int((form.get("off_infer_size") or "768").strip() or 768)
    denoise_sigma = int((form.get("off_denoise_sigma") or "15").strip() or 15)
    errors = []
    if infer_size not in sizes:
        errors.append(f"infer_size must be one of {sizes}")
    if not 0 <= denoise_sigma <= 255:
        errors.append("denoise_sigma must be 0..255")
    return MockParams(infer_size=infer_size, denoise_sigma=denoise_sigma), errors


def mock_parse_mangalight(form) -> tuple[MockParams, list[str]]:
    recipes, modes, sizes = ("branch", "upstream"), ("FFDNET", "NONE"), (512, 640, 768, 896, 1024)
    recipe = (form.get("ml_recipe") or "branch").strip().lower()
    denoise_mode = (form.get("ml_denoise_mode") or "FFDNET").strip().upper()
    infer_size = int((form.get("infer_size") or "768").strip() or 768)
    errors = []
    if recipe not in recipes:
        errors.append(f"recipe must be one of {recipes}")
    if denoise_mode not in modes:
        errors.append(f"denoise_mode must be one of {modes}")
    if infer_size not in sizes:
        errors.append(f"infer_size must be one of {sizes}")
    return MockParams(recipe=recipe, denoise_mode=denoise_mode,
                      infer_size=infer_size,
                      use_sam=(form.get("use_sam") or "true").strip().lower()
                      not in ("false", "0", "off")), errors


def mock_parsers() -> dict:
    from engines.flux2_klein import parse_flux2_params  # real parser (light deps)
    from engines.flux3_pdd import parse_flux3_params

    return {
        "mcv2enh": mock_parse_mcv2enh,
        "mcv2official": mock_parse_mcv2official,
        "mangalight": mock_parse_mangalight,
        "flux2klein": parse_flux2_params,
        "flux3pdd": parse_flux3_params,
    }
