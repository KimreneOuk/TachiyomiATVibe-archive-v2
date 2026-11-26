"""FLUX.2 Klein panel pipeline: detect -> geometry -> per-panel generation ->
feathered stitch (-> optional Real-ESRGAN upscale).
"""
import cv2
import numpy as np

from engines.image_codec import decode_bgr, encode_png_bgr

BLEED_FRACTION = 0.06   # manga art intentionally breaks panel borders
BLEED_CLAMP_PX = 48     # never swallow a neighbouring panel across the gutter
IOU_MERGE = 0.5         # duplicate detection of the same panel
CONTAINMENT_MERGE = 0.85  # a box almost fully inside another is a sub-region
FEATHER_PX = 24


class NoPanelsDetected(ValueError):
    """Panel mode was requested but the detector found no panels on the page."""


def run_panel_pipeline(engine, image_bytes, draft_png, p, progress, *,
                       sink=None, wf_hashes=None, run_seeds=None,
                       restore_fn=None) -> tuple[bytes, dict]:
    """Returns the stitched page and its panel meta; the engine adds the rest.
    Draft crops are starting latents in refine mode with B&W crops as reference.
    ``sink``/``wf_hashes``/``run_seeds`` thread the engine's per-run capture
    state through each panel generation (pass-through only — panel code owns
    none of it). Optional ``restore_fn`` is forwarded only when non-None to
    preserve compatibility with duck-typed test engines."""
    if engine._panel_detector is None:
        raise RuntimeError("panel mode unavailable: no panel detector wired into the FLUX.2 service")
    page = decode_bgr(image_bytes)
    draft = None if draft_png is None else decode_bgr(draft_png)
    if draft is not None and draft.shape[:2] != page.shape[:2]:
        raise RuntimeError("draft refine: the draft is not the page's size")
    progress(0, 1, "detecting panels")
    detected = engine._panel_detector(image_bytes)
    boxes = [(int(b["x"]), int(b["y"]), int(b["width"]), int(b["height"]))
             for b in detected.get("panels", [])]
    if not boxes:
        raise NoPanelsDetected("no panels detected on this page")
    boxes = _merge_boxes(_bleed_expand(boxes, page.shape[1], page.shape[0]))
    total = len(boxes)
    colored = page.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        progress(i, total, f"panel {i + 1}/{total}")
        init = None if draft is None else encode_png_bgr(draft[y:y + h, x:x + w])
        # The generation runs at megapixels (supersampled vs the native crop);
        # paste maps it back onto the page, optional upscale adds density.
        gen_kwargs = {
            "init_png": init,
            "sink": sink,
            "wf_hashes": wf_hashes,
            "run_seeds": run_seeds,
        }
        if restore_fn is not None:
            gen_kwargs["restore_fn"] = restore_fn
        panel_png = engine._generate(
            encode_png_bgr(page[y:y + h, x:x + w]), p,
            lambda d, t, label, _i=i, _n=total: progress(_i, _n, label),
            **gen_kwargs,
        )
        panel_img = decode_bgr(panel_png)
        if panel_img.shape[:2] != (h, w):
            panel_img = cv2.resize(panel_img, (w, h), interpolation=cv2.INTER_AREA)
        _feather_paste(colored, panel_img, x, y, w, h)
        progress(i + 1, total, f"panel {i + 1}/{total} done")
    png_bytes = encode_png_bgr(colored)
    meta = {"panel_mode": True, "panels": total}
    if p.panel_upscale:
        if engine._panel_upscaler is None:
            raise RuntimeError("panel upscale unavailable: no upscaler wired into the FLUX.2 service")
        progress(total, total, "upscaling")
        png_bytes, _, _, _ = engine._panel_upscaler(png_bytes, "auto")
        meta["upscaled"] = True
    return png_bytes, meta


def _bleed_expand(boxes, page_w: int, page_h: int) -> list[tuple[int, int, int, int]]:
    expanded = []
    for x, y, w, h in boxes:
        bx = min(int(BLEED_FRACTION * w), BLEED_CLAMP_PX)
        by = min(int(BLEED_FRACTION * h), BLEED_CLAMP_PX)
        x0, y0 = max(0, x - bx), max(0, y - by)
        x1, y1 = min(page_w, x + w + bx), min(page_h, y + h + by)
        expanded.append((x0, y0, x1 - x0, y1 - y0))
    return expanded


def _area(b) -> int:
    return max(0, b[2]) * max(0, b[3])


def _inter_area(a, b) -> int:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def _iou(a, b) -> float:
    inter = _inter_area(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _merge_boxes(boxes) -> list[tuple[int, int, int, int]]:
    """Union-merge duplicates and containment-nested boxes until stable."""
    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        for b in merged:
            target = None
            for o in out:
                inter = _inter_area(b, o)
                smaller = min(_area(b), _area(o))
                if _iou(b, o) >= IOU_MERGE or (smaller and inter / smaller >= CONTAINMENT_MERGE):
                    target = o
                    break
            if target is None:
                out.append(list(b))
                continue
            x0, y0 = min(target[0], b[0]), min(target[1], b[1])
            x1, y1 = max(target[0] + target[2], b[0] + b[2]), max(target[1] + target[3], b[1] + b[3])
            target[:] = [x0, y0, x1 - x0, y1 - y0]
            changed = True
        merged = out
    return [tuple(b) for b in merged]


def _feather_paste(page: np.ndarray, panel: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    f = max(1, min(FEATHER_PX, w // 4, h // 4))
    alpha = np.ones((h, w), np.float32)
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    alpha[:f, :] *= ramp[:, None]
    alpha[-f:, :] *= ramp[::-1][:, None]
    alpha[:, :f] *= ramp[None, :]
    alpha[:, -f:] *= ramp[::-1][None, :]
    region = page[y:y + h, x:x + w].astype(np.float32)
    blended = panel.astype(np.float32) * alpha[..., None] + region * (1.0 - alpha[..., None])
    page[y:y + h, x:x + w] = blended.astype(np.uint8)
