"""Author palette: reference cover art reduced to colour swatches and a prompt.
Two extractors: the shipped legacy one, and an opt-in variant that adds the
original tool's median-cut dominants; only CLIP-labelled groups carry meaning.
"""
import hashlib
import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from engines.clip_device import CLIP_NEED_BYTES, active
from engines.image_codec import decode_bgr, encode_png_bgr
from core.color_director import hex_to_bgr
from core.region_segmenter import segment_regions

COVER_LINE_LOW = 40        # gray under this is ink; low, so dark cover fills stay regions
MIN_CONFIDENCE = 0.30      # softmax confidence below which a CLIP label is noise
EDGE_MAGNITUDE = 160.0     # Sobel magnitude that makes a pixel an edge
MAX_EDGE_DENSITY = 0.35    # share of a region's outline band that may be edges
CLIP_LEVEL = 8             # channel values this close to 0 or 255 count as out-of-gamut
MAX_CLIPPED_SHARE = 0.6    # above it a region is a flat title box, not drawn material
MIN_CHROMA = 8.0           # below it (CIELAB chroma) a region is paper, ink or gray
MAX_CHROMA = 128.0         # beyond it a region is oversaturated title art
MIN_SAMPLES = 30
DISTINCT_DELTA_E = 15.0    # swatches closer than this in CIELAB are one colour
MAX_SWATCHES = 3
MAX_DOMINANT = 5
DOMINANT = "dominant"      # the uncategorised fallback's only swatch group
DOMINANT_MAX_EDGE = 400    # legacy fallback only: tiles of a small copy, no CLIP
_TILE = 10
_MCT2_COLORS = 6           # Manga Coloring Tool 2's dominant-colour count

PALETTE_LEGACY = "legacy"      # shipped extraction, byte-exact behaviour
PALETTE_DOMINANT = "dominant"  # legacy regions + MCT2 median-cut swatches

TONED_LABELS = ("hair", "clothing")   # their dark / dominant / light swatches stay apart
_CLOTHING_KEYS = ("clothing_primary", "clothing_secondary", "clothing_accent")

# Region classes worth a swatch, and the noun the prompt attaches their colours to.
_LABEL_TEXT = {
    "skin": "skin", "hair": "hair", "clothing": "clothing",
    "background": "backgrounds", "sky": "sky", "foliage": "foliage",
    "stone": "stone", "wood": "wood", "metal": "metal",
    "water": "water", "fire": "fire",
}


@dataclass(frozen=True)
class Swatch:
    lab: tuple[float, float, float]   # OpenCV 8-bit LAB
    hex: str
    share: float                      # fraction of its label's sampled area
    name: str                         # colour words for the prompt


@dataclass(frozen=True)
class CoverPalette:
    palette: dict[str, str]                   # ColorComic keys -> "#rrggbb", plus *_dark / *_light
    swatches: dict[str, tuple[Swatch, ...]]   # per label, darkest first
    prompt: str
    source: str
    diagnostics: tuple[tuple[str, bytes], ...] = ()

    def summary(self) -> dict:
        """JSON-ready view for job meta."""
        return {
            "source": self.source,
            "palette": dict(self.palette),
            "swatches": {label: [f"{s.name} {s.hex}" for s in tones]
                         for label, tones in self.swatches.items()},
        }


class _Sample(NamedTuple):
    label: str
    frac: float                      # region area / page area
    lab: tuple[float, float, float]  # median OpenCV 8-bit LAB


def _render_ref_boxes(cover: np.ndarray, seg, tags) -> np.ndarray:
    diag = cover.copy()
    for region, (label, conf) in zip(seg.regions, tags):
        x, y, w, h = region.bbox
        is_valid = label in _LABEL_TEXT and conf >= MIN_CONFIDENCE
        color = (0, 220, 100) if is_valid else (80, 80, 160)
        thickness = 2 if is_valid else 1
        cv2.rectangle(diag, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(diag, f"{label} {conf:.2f}", (x + 2, max(14, y + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return diag


def _labelled_region_samples(covers, classifier):
    """CLIP-labelled region samples plus the first cover's box diagnostic."""
    samples, diagnostics = [], []
    if classifier.available:
        for idx, cover in enumerate(covers):
            c_samples, c_diag = _region_samples_with_diag(cover, classifier)
            samples.extend(c_samples)
            if idx == 0 and c_diag is not None:
                diagnostics.append(("ref_region_boxes", encode_png_bgr(c_diag)))
    return samples, diagnostics


def extract_cover_palette(covers: Sequence[np.ndarray], classifier) -> CoverPalette:
    """Shipped legacy extraction: CLIP regions, else tile-median dominants."""
    samples, diagnostics = _labelled_region_samples(covers, classifier)
    if samples:
        by_label: dict[str, list[_Sample]] = {}
        for sample in samples:
            by_label.setdefault(sample.label, []).append(sample)
        swatches = {label: _cluster(group, label) for label, group in by_label.items()}
        return CoverPalette(_palette(swatches), swatches, _prompt(swatches),
                            f"cover regions ({len(samples)} labelled)",
                            diagnostics=tuple(diagnostics))
    reason = "CLIP unavailable" if not classifier.available else "no labelled regions"
    tiles = _tile_samples(covers)
    swatches = {DOMINANT: _cluster(tiles, DOMINANT, MAX_DOMINANT)} if tiles else {}
    return CoverPalette(_palette(swatches), swatches, _prompt(swatches),
                        f"dominant colours ({reason})",
                        diagnostics=tuple(diagnostics))


def extract_cover_palette_dominant(covers: Sequence[np.ndarray], classifier) -> CoverPalette:
    """Legacy regions PLUS the tool's median-cut buckets after our deltaE
    merge — the merged set is ours, not the tool's verbatim six."""
    samples, diagnostics = _labelled_region_samples(covers, classifier)
    swatches: dict[str, tuple[Swatch, ...]] = {}
    if samples:
        by_label: dict[str, list[_Sample]] = {}
        for sample in samples:
            by_label.setdefault(sample.label, []).append(sample)
        swatches = {label: _cluster(group, label) for label, group in by_label.items()}
    dominants = _dominant_samples(covers)
    if dominants:
        swatches[DOMINANT] = _cluster(dominants, DOMINANT, _MCT2_COLORS)
    if samples:
        source = f"cover regions ({len(samples)} labelled) + dominant colours"
    else:
        reason = "CLIP unavailable" if not classifier.available else "no labelled regions"
        source = f"dominant colours ({reason})"
    return CoverPalette(_palette(swatches), swatches, _prompt(swatches),
                        source, diagnostics=tuple(diagnostics))


_EXTRACTORS = {
    PALETTE_LEGACY: extract_cover_palette,
    PALETTE_DOMINANT: extract_cover_palette_dominant,
}


_MISSING = object()       # cache lookup: "no entry" is not the same as "no palette"


class AuthorPaletteStore:
    """Content-addressed LRU of CoverPalette, one entry per reference set.
    Extracts with active() CLIP parked in RAM before and after.
    """

    def __init__(self, max_entries: int = 8, make_room=None):
        self._entries: OrderedDict[str, CoverPalette | None] = OrderedDict()
        self._max = max_entries
        self._make_room = make_room

    def for_refs(self, refs: Sequence[bytes], *, mode: str = PALETTE_LEGACY) -> CoverPalette | None:
        if not refs:
            return None
        extract = _EXTRACTORS.get(mode)
        if extract is None:
            raise ValueError(f"unknown palette mode {mode!r}")
        digest = hashlib.sha256()
        for ref in refs:
            digest.update(ref)
        key = f"{mode}:{digest.hexdigest()}"
        cached = self._entries.get(key, _MISSING)
        if cached is not _MISSING:
            self._entries.move_to_end(key)
            return cached
        covers = _decode_all(refs)
        palette = None
        if covers:
            if self._make_room is not None:
                self._make_room(CLIP_NEED_BYTES)
            with active() as classifier:
                extracted = extract(covers, classifier)
            palette = extracted if extracted.swatches else None
        self._entries[key] = palette
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
        return palette


def swatch_card(palette: CoverPalette) -> np.ndarray:
    """Labelled card showing one row per region class with swatch blocks for gallery/stages."""
    if not palette.swatches:
        card = np.full((120, 640, 3), 245, dtype=np.uint8)
        cv2.putText(card, "No swatches in cover palette", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
        return card

    row_h = 60
    margin = 16
    h = max(120, len(palette.swatches) * row_h + margin * 2)
    card = np.full((h, 640, 3), 248, dtype=np.uint8)
    y = margin

    for label, tones in palette.swatches.items():
        cv2.putText(card, str(label).capitalize(), (margin, y + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        x = 140
        for s in tones:
            bgr = hex_to_bgr(s.hex)
            cv2.rectangle(card, (x, y + 6), (x + 130, y + row_h - 6), bgr, -1)
            cv2.rectangle(card, (x, y + 6), (x + 130, y + row_h - 6), (200, 200, 200), 1)
            lum = 0.299 * bgr[2] + 0.587 * bgr[1] + 0.114 * bgr[0]
            txt_col = (255, 255, 255) if lum < 128 else (20, 20, 20)
            name_ascii = s.name.encode("ascii", "replace").decode("ascii")[:14]
            cv2.putText(card, name_ascii, (x + 6, y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, txt_col, 1, cv2.LINE_AA)
            cv2.putText(card, s.hex.upper(), (x + 6, y + 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, txt_col, 1, cv2.LINE_AA)
            x += 140
        y += row_h

    return card


# ---- region sampling ----


def _region_samples_with_diag(cover: np.ndarray, classifier) -> tuple[list[_Sample], np.ndarray | None]:
    seg = segment_regions(cover, line_low=COVER_LINE_LOW)
    if not seg.regions:
        return [], None
    small = _at_label_scale(cover, seg)
    tags = classifier.classify(small, [_scaled(r.bbox, seg.scale) for r in seg.regions])
    if not tags:
        return [], None
    diag_bgr = _render_ref_boxes(cover, seg, tags)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    edges = _edge_map(gray)
    clipped = _title_fill(small)
    samples = []
    for region, (label, conf) in zip(seg.regions, tags):
        if label not in _LABEL_TEXT or conf < MIN_CONFIDENCE:
            continue
        x, y, w, h = _scaled(region.bbox, seg.scale)
        box = (slice(y, y + h), slice(x, x + w))
        member = seg.labels[box] == region.label_id
        # Sample well inside the region: its boundary ring carries line gradients
        inside = cv2.erode(member.astype(np.uint8), _KERNEL).astype(bool)
        if inside.sum() < MIN_SAMPLES:
            continue
        # Lettering is thin strokes wrapped in edges; title boxes are flat, out-of-gamut fills
        lettering = edges[box][_band(member)].mean() > MAX_EDGE_DENSITY
        title_box = clipped[box][inside].mean() > MAX_CLIPPED_SHARE
        if lettering or title_box:
            continue
        pixels = lab[box][inside]
        pixels = pixels[_chroma(pixels) >= MIN_CHROMA]
        if len(pixels) < MIN_SAMPLES:
            continue
        median = _median_lab(pixels)
        if _chroma(np.asarray(median)) > MAX_CHROMA:
            continue
        samples.append(_Sample(label, region.frac, median))
    return samples, diag_bgr


def _region_samples(cover: np.ndarray, classifier) -> list[_Sample]:
    samples, _ = _region_samples_with_diag(cover, classifier)
    return samples


def _dominant_samples(covers: Sequence[np.ndarray]) -> list[_Sample]:
    """Manga Coloring Tool 2's median-cut buckets, one _Sample each — this is
    the tool's exact output; the later deltaE merge is ours."""
    samples = []
    for cover in covers:
        rgb = cv2.cvtColor(cover, cv2.COLOR_BGR2RGB)
        small = Image.fromarray(rgb).resize((150, 150))
        quantized = small.quantize(colors=_MCT2_COLORS, method=Image.Quantize.MEDIANCUT)
        counts = np.bincount(np.asarray(quantized).ravel(), minlength=_MCT2_COLORS)
        entries = quantized.getpalette()[:3 * _MCT2_COLORS]
        total = float(counts.sum()) or 1.0
        for i in range(_MCT2_COLORS):
            if counts[i] == 0:
                continue
            r, g, b = entries[3 * i:3 * i + 3]
            lab = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2LAB)[0, 0]
            samples.append(_Sample(DOMINANT, float(counts[i]) / total,
                                   tuple(float(v) for v in lab)))
    return samples


def _tile_samples(covers: Sequence[np.ndarray]) -> list[_Sample]:
    """One median per small tile holding enough usable colour (the CLIP-less fallback)."""
    samples = []
    for cover in covers:
        small = _shrink(cover)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = _chroma(lab)
        title = _title_fill(small)
        h, w = chroma.shape
        for y in range(0, h - _TILE + 1, _TILE):
            for x in range(0, w - _TILE + 1, _TILE):
                tile = (slice(y, y + _TILE), slice(x, x + _TILE))
                if title[tile].mean() > MAX_CLIPPED_SHARE:
                    continue
                pixels = lab[tile][(chroma[tile] >= MIN_CHROMA) & (chroma[tile] <= MAX_CHROMA)]
                if len(pixels) >= MIN_SAMPLES:
                    samples.append(_Sample(DOMINANT, 1.0, _median_lab(pixels)))
    return samples


# ---- clustering ----


def _cluster(samples: list[_Sample], label: str, max_swatches: int = MAX_SWATCHES) -> tuple[Swatch, ...]:
    """Greedy area-ordered merge: a sample joins the first cluster within
    DISTINCT_DELTA_E, else opens a new one; smaller distinct leftovers drop."""
    groups: list[list[_Sample]] = []
    for sample in sorted(samples, key=lambda s: -s.frac):
        group = next((g for g in groups
                      if _delta_e(sample.lab, _mean_lab(g)) < DISTINCT_DELTA_E), None)
        if group is not None:
            group.append(sample)
        elif len(groups) < max_swatches:
            groups.append([sample])
    total = sum(s.frac for s in samples)
    swatches = []
    for group in groups:
        lab = _mean_lab(group)
        share = sum(s.frac for s in group) / total
        swatches.append(Swatch(lab, _hex(lab), share, _describe(lab, label)))
    return tuple(sorted(swatches, key=lambda s: s.lab[0]))


def _palette(swatches: dict[str, tuple[Swatch, ...]]) -> dict[str, str]:
    """ColorComic's dict, plus a ``*_dark`` / ``*_light`` tone key per label."""
    palette = {}
    for label, tones in swatches.items():
        by_share = sorted(tones, key=lambda s: -s.share)
        keys = _CLOTHING_KEYS[:len(by_share)] if label == "clothing" else (label,)
        palette.update(zip(keys, (s.hex for s in by_share)))
        palette[f"{label}_dark"], palette[f"{label}_light"] = tones[0].hex, tones[-1].hex
    return palette


# ---- prompt ----

_HEAD = ("Colorize this black-and-white manga page with clean flat cel shading. Keep the panel "
         "layout, composition, poses, facial features, line art and speech bubbles exactly as "
         "drawn, with solid black ink staying pure black and paper, highlights and speech "
         "bubbles staying pure white.")
_TAIL = "Keep every character's colours consistent across all panels and true to this palette."


def _prompt(swatches: dict[str, tuple[Swatch, ...]]) -> str:
    parts = []
    for label, subject in _LABEL_TEXT.items():
        names = [s.name for s in swatches.get(label, ())]
        if not names:
            continue
        parts.append(f"{_join(names)} {subject}")
        if len(names) > 1 and label in TONED_LABELS:
            parts[-1] += f", {_tone_detail(names, label)}"
    lead = ""
    if DOMINANT in swatches:
        lead = f"Use a limited palette built on {_join([s.name for s in swatches[DOMINANT]])}."
    if parts:
        cue = "Use the author's palette from the cover art: " + "; ".join(parts) + "."
        lead = f"{lead} {cue}".strip()
    return f"{_HEAD} {lead} {_TAIL}"


def _tone_detail(names: list[str], label: str) -> str:
    if len(names) == 2:
        return f"the {names[0]} for dark-inked {label} and the {names[1]} for lighter {label}"
    return (f"the {names[0]} for dark-inked {label}, the {names[1]} for mid-toned {label} "
            f"and the {names[2]} for lighter {label}")


def _join(words: list[str]) -> str:
    if len(words) < 3:
        return " and ".join(words)
    return ", ".join(words[:-1]) + f" and {words[-1]}"


_GRAY_WORDS = ((45, "black"), (120, "dark gray"), (185, "gray"),
               (230, "light gray"), (256, "white"))
_SKIN_WORDS = ((135, "deep brown"), (170, "medium brown"), (195, "light brown"),
               (225, "fair"), (256, "pale"))
# (lower CIELAB hue bound in degrees, dark, muted, mid, light)
_HUE_WORDS = (
    (0,   "deep red", "dusty red", "red", "pink"),
    (45,  "burnt orange", "light brown", "orange", "peach"),
    (75,  "olive brown", "khaki", "yellow", "pale gold"),
    (110, "dark olive", "olive", "lime", "pale yellow green"),
    (135, "dark green", "muted green", "green", "pale green"),
    (175, "dark teal", "muted teal", "teal", "pale turquoise"),
    (240, "navy blue", "slate blue", "steel blue", "pale blue"),
    (262, "navy blue", "slate blue", "blue", "pale blue"),
    (318, "deep purple", "muted purple", "purple", "lavender"),
    (345, "plum", "mauve", "magenta", "pink"),
)
_WARM_HUE = 75.0          # red and orange bands: dark and faint there means brown


def describe_rgb(rgb: tuple[int, int, int], label: str) -> str:
    lab = cv2.cvtColor(np.asarray([[rgb]], dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0]
    return _describe(lab, label)


def _describe(lab, label: str) -> str:
    """Colour words for the prompt: hue band, qualified by lightness and chroma."""
    lightness = lab[0]
    if label == "skin":
        return next(word for top, word in _SKIN_WORDS if lightness < top)
    chroma = float(_chroma(np.asarray(lab)))
    if chroma < MIN_CHROMA:
        return next(word for top, word in _GRAY_WORDS if lightness < top)
    hue = math.degrees(math.atan2(lab[2] - 128.0, lab[1] - 128.0)) % 360.0
    _, dark, muted, mid, light = next(row for row in reversed(_HUE_WORDS) if hue >= row[0])
    if lightness < 110.0:
        if hue < _WARM_HUE and chroma < 35.0:
            return "brown" if chroma >= 22.0 else "dark brown"
        return dark
    if lightness >= 195.0:
        return light
    return muted if chroma < 22.0 else mid


# ---- small image helpers ----

_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


def _band(member: np.ndarray) -> np.ndarray:
    """A region grown past its outline, so the outline's edges are counted in its density."""
    return cv2.dilate(member.astype(np.uint8), _KERNEL).astype(bool)


def _delta_e(a, b) -> float:
    """Euclidean distance in L*a*b*; Lab values are OpenCV's 8-bit encoding."""
    return math.dist(_lab_star(a), _lab_star(b))


def _lab_star(lab) -> tuple[float, float, float]:
    return lab[0] * (100.0 / 255.0), lab[1] - 128.0, lab[2] - 128.0


def _chroma(lab: np.ndarray) -> np.ndarray:
    return np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)


def _median_lab(pixels: np.ndarray) -> tuple[float, float, float]:
    return tuple(float(v) for v in np.median(pixels, axis=0))


def _mean_lab(group: list[_Sample]) -> tuple[float, float, float]:
    weights = [s.frac for s in group]
    return tuple(float(v) for v in np.average([s.lab for s in group], axis=0, weights=weights))


def _hex(lab) -> str:
    b, g, r = cv2.cvtColor(np.uint8(np.round([[lab]])), cv2.COLOR_LAB2BGR)[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


def _scaled(bbox: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    return (max(0, int(round(x * scale))), max(0, int(round(y * scale))),
            max(1, int(round(w * scale))), max(1, int(round(h * scale))))


def _at_label_scale(cover: np.ndarray, seg) -> np.ndarray:
    h, w = seg.labels.shape
    if cover.shape[0] == h and cover.shape[1] == w:
        return cover
    return cv2.resize(cover, (w, h), interpolation=cv2.INTER_AREA)


def _shrink(cover: np.ndarray) -> np.ndarray:
    h, w = cover.shape[:2]
    if max(h, w) <= DOMINANT_MAX_EDGE:
        return cover
    scale = DOMINANT_MAX_EDGE / max(h, w)
    return cv2.resize(cover, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _edge_map(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy) > EDGE_MAGNITUDE


def _title_fill(small: np.ndarray) -> np.ndarray:
    """Pixels at the gamut edge: flat title boxes are printed in pure colour."""
    return ((small <= CLIP_LEVEL) | (small >= 255 - CLIP_LEVEL)).any(axis=2)


def _decode_all(refs: Sequence[bytes]) -> list[np.ndarray]:
    covers = []
    for ref in refs:
        try:
            covers.append(decode_bgr(ref))
        except (ValueError, cv2.error):
            print("[cover_palette] skipping an undecodable reference image", flush=True)
    return covers
