"""Shared image ops for the luma-based MCV2-family engines (mangalight).

Verbatim port of the bench mcv2_service helpers: cap-to-1200 FFDNet denoise,
box-filter AreaResampler twin, ink-aware Variant C Lab combine, PNG encode.
Pure functions plus the pinned kornia sRGB<->CIELAB constants — no sessions,
no state. The enhanced engine keeps its own pipeline; these are not merged.
"""
import cv2
import numpy as np

MAX_DENOISE_LONG_SIDE = 1200
MAX_MERGE_PIXELS = 1_500_000
INK_SHADING_STRENGTH = 0.35
INK_EDGE_LOW, INK_EDGE_HIGH = 0.12, 0.45


def cap_resolution(bgr: np.ndarray) -> tuple[np.ndarray, int, int]:
    h, w = bgr.shape[:2]
    long_side = max(w, h)
    if long_side <= MAX_DENOISE_LONG_SIDE:
        return bgr, w, h
    scale = MAX_DENOISE_LONG_SIDE / long_side
    nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR), nw, nh


def ffdnet_denoise(session, bgr: np.ndarray) -> np.ndarray:
    """FFDNet at native (capped) resolution; sigma=25 is baked into the export.

    Matches FfdnetDenoiserEngine: RGB [0,1] NCHW, replicate pad to even dims,
    output channel 0 is the denoised luma."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    eh, ew = h + (h % 2), w + (w % 2)
    plane = np.zeros((1, 3, eh, ew), np.float32)
    plane[0, 0, :h, :w] = rgb[..., 0]
    plane[0, 1, :h, :w] = rgb[..., 1]
    plane[0, 2, :h, :w] = rgb[..., 2]
    if ew > w:
        plane[0, :, :, w] = plane[0, :, :, w - 1]
    if eh > h:
        plane[0, :, h, :] = plane[0, :, h - 1, :]
    out = session.run(None, {"input": plane})[0]
    luma = out[0, 0, :h, :w]
    return np.clip(luma * 255.0 + 0.5, 0, 255).astype(np.uint8)


def area_resample(src: np.ndarray, dw: int, dh: int) -> np.ndarray:
    """Box-filter downsample, numeric twin of AreaResampler.resample."""
    sh, sw = src.shape
    src = src.astype(np.float64)
    sx, sy = sw / dw, sh / dh

    def coverage(n_dst, scale, n_src):
        starts = np.empty(n_dst, np.int64)
        weights = np.zeros((n_dst, int(np.ceil(scale)) + 1))
        totals = np.empty(n_dst)
        for d in range(n_dst):
            x0, x1 = d * scale, (d + 1) * scale
            i0 = min(int(x0), n_src - 1)
            i1 = min(int(x1) + 1, n_src)
            for k, s in enumerate(range(i0, i1)):
                weights[d, k] = np.clip(min(x1, s + 1.0) - max(x0, float(s)), 0.0, 1.0)
            starts[d] = i0
            totals[d] = weights[d].sum()
        return starts, weights, totals

    cstart, cweight, ctot = coverage(dw, sx, sw)
    rstart, rweight, rtot = coverage(dh, sy, sh)
    maxw = cweight.shape[1]
    maxh = rweight.shape[1]
    col_idx = np.clip(cstart[:, None] + np.arange(maxw)[None, :], 0, sw - 1)
    dst = np.empty((dh, dw), np.float64)
    for dy in range(dh):
        rows = src[np.clip(rstart[dy] + np.arange(maxh), 0, sh - 1)]
        acc = np.zeros(dw)
        for j in range(maxh):
            acc += (rows[j][col_idx] * cweight).sum(axis=1) * rweight[dy][j]
        dst[dy] = acc / (rtot[dy] * ctot)
    return np.clip(dst + 0.5, 0, 255).astype(np.uint8)


# kornia-pinned sRGB <-> CIELAB, float32 (shared with the device CPU twin)
WHITE_X, WHITE_Y, WHITE_Z = 0.95047, 1.0, 1.08883
KAPPA, EPS = 903.3, 0.008856
SRGB2XYZ = np.array([[0.412453, 0.357580, 0.180423],
                     [0.212671, 0.715160, 0.072169],
                     [0.019334, 0.119193, 0.950227]], np.float32)
XYZ2SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                     [-0.9692660, 1.8760108, 0.0415560],
                     [0.0556434, -0.2040259, 1.0572252]], np.float32)


def srgb_linearize(c):
    c = np.clip(c, 0, 1)
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92).astype(np.float32)


def f_ratio(v):
    return np.where(v > EPS, np.cbrt(v), (KAPPA * v + 16) / 116)


def rgb_to_lab(rgb):  # rgb: (...,3) float32
    lin = srgb_linearize(rgb)
    xyz = lin @ SRGB2XYZ.T
    fx, fy, fz = f_ratio(xyz[..., 0] / WHITE_X), f_ratio(xyz[..., 1] / WHITE_Y), f_ratio(xyz[..., 2] / WHITE_Z)
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis=-1).astype(np.float32)


def lab_to_rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200

    def f_inv(v):
        cube = v ** 3
        return np.where(cube > EPS, cube, (v * 116 - 16) / KAPPA)

    xyz = np.stack([WHITE_X * f_inv(fx), WHITE_Y * f_inv(fy), WHITE_Z * f_inv(fz)], axis=-1)
    lin = xyz @ XYZ2SRGB.T
    c = np.clip(lin, 0, 1)
    enc = np.where(c > 0.0031308, 1.055 * np.power(c.astype(np.float64), 1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(enc, 0, 1).astype(np.float32)


def smoothstep(lo, hi, v):
    t = np.clip((v - lo) / abs(hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def combine_with_source(src_bgr: np.ndarray, colored_rgb01: np.ndarray) -> np.ndarray:
    """Ink-aware Variant C merge (CpuChromaCombiner, strength 0.35), merge dims
    capped at 1.5MP, result scaled back to the source resolution."""
    h, w = src_bgr.shape[:2]
    mw, mh = w, h
    if w * h > MAX_MERGE_PIXELS:
        shrink = np.sqrt(MAX_MERGE_PIXELS / (w * h))
        mw, mh = max(1, round(w * shrink)), max(1, round(h * shrink))
    orig = cv2.resize(src_bgr, (mw, mh), interpolation=cv2.INTER_LINEAR)
    work8 = np.rint(np.clip(colored_rgb01, 0, 1) * 255).astype(np.uint8)
    colored = cv2.resize(work8, (mw, mh), interpolation=cv2.INTER_LINEAR)
    orig01 = orig[:, :, ::-1].astype(np.float32) / 255.0
    col01 = colored.astype(np.float32) / 255.0
    orig_lab, col_lab = rgb_to_lab(orig01), rgb_to_lab(col01)
    gray = (0.299 * orig01[..., 0] + 0.587 * orig01[..., 1] + 0.114 * orig01[..., 2]).astype(np.float32)
    weight = (INK_SHADING_STRENGTH * smoothstep(INK_EDGE_LOW, INK_EDGE_HIGH, gray))[..., None]
    merged = np.concatenate([orig_lab[..., :1] * (1 - weight) + col_lab[..., :1] * weight,
                             col_lab[..., 1:]], axis=-1)
    out = (np.rint(lab_to_rgb(merged) * 255)).astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    if mw != w or mh != h:
        out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    return out_bgr


def encode_png_bgr(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()
