"""FLUX.2 Klein panel pipeline: detect -> geometry -> per-panel generation ->
feathered stitch (-> optional Real-ESRGAN upscale).

One job; each panel is one ComfyUI generation, so progress() between panels
(and every poll inside one) is a cancellation boundary. Boxes come from the
int8 ONNX detector; bleed margin + IoU merge keep overflow art inside crops
and give every pixel exactly one owning panel.
"""
import cv2
import numpy as np

BLEED_FRACTION = 0.06   # manga art intentionally breaks panel borders
BLEED_CLAMP_PX = 48     # never swallow a neighbouring panel across the gutter
IOU_MERGE = 0.5         # duplicate detection of the same panel
CONTAINMENT_MERGE = 0.85  # a box almost fully inside another is a sub-region
FEATHER_PX = 24


class NoPanelsDetected(ValueError):
    """Panel mode was requested but the detector found no panels on the page."""


def run_panel_pipeline(engine, image_bytes, ref_images, chained, p, progress, t0) -> tuple[dict, bytes]:
    if engine._panel_detector is None:
        raise RuntimeError("panel mode unavailable: no panel detector wired into the FLUX.2 service")
    page = _decode(image_bytes)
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
        crop = page[y:y + h, x:x + w]
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            raise RuntimeError(f"panel {i + 1}/{total} crop encode failed")
        # The generation runs at megapixels (supersampled vs the native crop);
        # paste maps it back onto the page, optional upscale adds density.
        panel_png = engine._generate(buf.tobytes(), ref_images, p,
                                     lambda d, t, label, _i=i, _n=total: progress(_i, _n, label))
        panel_img = _decode(panel_png)
        if panel_img.shape[:2] != (h, w):
            panel_img = cv2.resize(panel_img, (w, h), interpolation=cv2.INTER_AREA)
        _feather_paste(colored, panel_img, x, y, w, h)
        progress(i + 1, total, f"panel {i + 1}/{total} done")
    ok, stitched = cv2.imencode(".png", colored)
    if not ok:
        raise RuntimeError("stitched page encode failed")
    png_bytes = stitched.tobytes()
    meta = engine._meta(p, len(ref_images), chained, t0)
    meta["panel_mode"] = True
    meta["panels"] = total
    if p.panel_upscale:
        if engine._panel_upscaler is None:
            raise RuntimeError("panel upscale unavailable: no upscaler wired into the FLUX.2 service")
        progress(total, total, "upscaling")
        png_bytes, _, _, _ = engine._panel_upscaler(png_bytes, "auto")
        meta["upscaled"] = True
    return meta, png_bytes


def _decode(image_bytes: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("page image could not be decoded")
    return image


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
