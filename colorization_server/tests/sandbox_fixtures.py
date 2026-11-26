"""Shared synthetic fixtures for the sandbox tests.

Imported as a plain top-level module (`from sandbox_fixtures import ...`),
never through a package namespace — pytest's prepend import mode puts the
tests directory on sys.path, so this works regardless of whether any other
`tests` package exists on the interpreter's path (review Finding 5).

synth_scan is TRUE grayscale: every cv2 primitive receives an explicit
(v, v, v) tuple. Plain-int scalars would become Scalar(v, 0, 0) — pure
blue — which silently colored earlier fixtures and broke monochrome
assumptions.
"""
import cv2
import numpy as np


def synth_scan(h: int = 256, w: int = 200) -> np.ndarray:
    """Gray 'manga page': gutters, a tone patch crossed by a thin ink line,
    a hard checker patch (dominates the edge normalization, so the thin
    line's L-blend weight drops below 1 on its dilation ring), a bubble."""
    page = np.full((h, w, 3), 250, dtype=np.uint8)
    page[:12, :] = 252            # top gutter band
    page[-12:, :] = 252           # bottom gutter band
    page[40:100, 100:170] = 140   # tone region (the thin line crosses it)
    for y in range(16, 56, 8):    # hard checker: strongest edge on the page
        for x in range(10, 50, 8):
            page[y:y + 4, x:x + 4] = 0 if (x // 8 + y // 8) % 2 == 0 else 255
    cv2.line(page, (0, 120), (w - 1, 120), (20, 20, 20), 2)      # ink line
    cv2.line(page, (110, 20), (110, h - 20), (20, 20, 20), 2)    # thin line in tone
    cv2.circle(page, (160, 200), 30, (255, 255, 255), -1)        # bubble interior
    cv2.circle(page, (160, 200), 30, (20, 20, 20), 2)            # bubble outline
    return page


def synth_raw(scan: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """A fake FLUX output for `scan`: lower resolution, colored, blurred."""
    rng = np.random.default_rng(7)
    h, w = scan.shape[:2]
    sh, sw = max(8, int(h * scale)), max(8, int(w * scale))
    small = cv2.resize(scan, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    bgr = small.copy() if small.ndim == 3 else cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    bgr[(gray >= 100) & (gray <= 180)] = (140, 180, 180)  # tone -> teal
    bgr[(gray > 60) & (gray < 100)] = (90, 90, 200)       # under line -> warm
    bgr[gray < 60] = (60, 60, 60)                         # ink stays dark
    bgr = cv2.GaussianBlur(bgr, (3, 3), 0)
    noise = rng.normal(0, 2.0, bgr.shape).astype(np.float32)
    bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    bgr[gray >= 235] = (248, 250, 252)  # slight paper tint for the fade
    return bgr


def flat_colored(h, w, bgr_color, gray_value=100):
    """A uniformly mid-gray scan and a uniformly colored raw."""
    scan = np.full((h, w, 3), gray_value, dtype=np.uint8)
    raw = np.zeros((h, w, 3), dtype=np.uint8)
    raw[:] = bgr_color
    return scan, raw
