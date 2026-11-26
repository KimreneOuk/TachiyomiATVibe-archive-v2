"""Page regions matched to the author's cover palette.
A region's tone picks the swatch; paper and non-hair/clothing ink are untouched.
"""
import math
from typing import Callable
import cv2
import numpy as np

from engines.cover_palette import TONED_LABELS, CoverPalette, Swatch
from engines.mcv2_enhanced import HintPoint
from core.color_director import hex_to_bgr
from core.region_segmenter import segment_regions

DARK_GRAY = 70        # mean gray under this is an ink fill
PAPER_GRAY = 238      # mean gray from here up is paper
PATCH = 32            # side of a hint patch, in model-grid pixels
MIN_CONFIDENCE = 0.30
LARGE_REGION = 0.008  # regions this big get extra points so the colour carries across


def swatch_for(mean_gray: float, label: str, swatches: tuple[Swatch, ...]) -> Swatch | None:
    """The swatch a page region of this tone is painted with, or None to leave it alone."""
    if mean_gray >= PAPER_GRAY or (mean_gray < DARK_GRAY and label not in TONED_LABELS):
        return None
    return swatches[_tone_index(mean_gray, len(swatches))]


def _tone_index(mean_gray: float, count: int) -> int:
    """Where a tone between ink and paper sits in the swatch order, darkest first."""
    if count <= 1:
        return 0
    span = PAPER_GRAY - DARK_GRAY
    idx = int(round((mean_gray - DARK_GRAY) / span * (count - 1)))
    return max(0, min(count - 1, idx))


def cover_hint_points(page_bgr, classifier, palette: CoverPalette,
                      diagnostic_sink: Callable[[str, np.ndarray], None] | None = None) -> list[HintPoint]:
    """Segment and label a B&W page; hint every region that has a cover swatch."""
    if not palette.swatches or not classifier.available:
        return []
    seg = segment_regions(page_bgr)
    if not seg.regions:
        return []
    tags = classifier.classify(page_bgr, [r.bbox for r in seg.regions])
    if not tags:
        return []

    if diagnostic_sink is not None:
        box_img = page_bgr.copy()
        for region, (label, conf) in zip(seg.regions, tags):
            x, y, bw, bh = region.bbox
            is_active = conf >= MIN_CONFIDENCE and label in palette.swatches
            color = (0, 220, 100) if is_active else (80, 80, 160)
            thickness = 2 if is_active else 1
            cv2.rectangle(box_img, (x, y), (x + bw, y + bh), color, thickness)
            cv2.putText(box_img, f"{label} {conf:.2f}", (x + 2, max(12, y + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        diagnostic_sink("region_boxes", box_img)

    h, w = page_bgr.shape[:2]
    points = []
    for region, (label, conf) in zip(seg.regions, tags):
        swatches = palette.swatches.get(label)
        if not swatches or conf < MIN_CONFIDENCE:
            continue
        swatch = swatch_for(region.mean_gray, label, swatches)
        if swatch is None:
            continue
        r, g, b = hex_to_bgr(swatch.hex)[::-1]
        spots = [region.interior_point]
        if region.frac > LARGE_REGION:
            spots += seg.interior_points(region)
        points += [HintPoint(x / w, y / h, (r, g, b), PATCH, label=label) for x, y in spots]

    if diagnostic_sink is not None and points:
        hint_img = page_bgr.copy()
        for pt in points:
            px = int(pt.x * w)
            py = int(pt.y * h)
            bgr = (pt.rgb[2], pt.rgb[1], pt.rgb[0])
            radius = max(5, pt.patch // 4)
            cv2.circle(hint_img, (px, py), radius, bgr, -1)
            cv2.circle(hint_img, (px, py), radius + 1, (255, 255, 255), 1)
        diagnostic_sink("hint_dots", hint_img)

    return points


def dominant_grid_points(page_bgr, palette, occupied_cells=()) -> list[HintPoint]:
    """EXPERIMENTAL grid placement of ours, not the original tool's: dominant
    swatches darkest-first on a fixed grid. It may put a colour on an unrelated
    object. Cells holding a semantic dot are skipped; the ink/paper skip is a
    footprint MEAN — best effort, not a guarantee against tinting."""
    swatches = palette.swatches.get("dominant", ())
    if not swatches:
        return []
    n = len(swatches)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    h, w = page_bgr.shape[:2]
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    taken = {(int(pt.x * cols), int(pt.y * rows)) for pt in occupied_cells}
    half = PATCH // 2
    points = []
    for i, swatch in enumerate(swatches):
        row, col = divmod(i, cols)
        if (col, row) in taken:
            continue
        cx = int((col + 0.5) * w / cols)
        cy = int((row + 0.5) * h / rows)
        x0, x1 = max(0, cx - half), min(w, cx + half)
        y0, y1 = max(0, cy - half), min(h, cy + half)
        mean = float(gray[y0:y1, x0:x1].mean())
        if mean < DARK_GRAY or mean > PAPER_GRAY:
            continue
        r, g, b = hex_to_bgr(swatch.hex)[::-1]
        points.append(HintPoint(cx / w, cy / h, (r, g, b), PATCH, label="dominant"))
    return points
