package eu.kanade.translation.engines.inpainting.distill

import eu.kanade.translation.engines.inpainting.bubble.BubbleMaskBuilder
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure JVM-testable pre/post-processing for `comic-text-mask-distill` (256x256
 * UNet-ResNet18) and geodesic white-halo expansion over manga screentones.
 */
internal object DistillMaskPostProcess {

    const val INPUT_SIZE = 256
    const val MIN_SHORT_SIDE = 32
    const val CROP_PAD = 8
    const val SPLIT_ASPECT = 6.0f
    const val PROB_THRESHOLD = 0.5f
    const val MAX_HALO_PX = 12
    const val WHITE_HALO_LUMA = 205
    const val FINAL_DILATE_RADIUS = 3

    internal data class LetterboxInput(
        val nchwBytes: ByteArray,
        val paddedWidth: Int,
        val paddedHeight: Int,
        val padTop: Int,
        val padLeft: Int,
        val top: Int,
        val left: Int,
        val resizedHeight: Int,
        val resizedWidth: Int,
    )

    internal fun tileSpans(total: Int, tileLen: Int, overlap: Int): List<Pair<Int, Int>> {
        if (total <= tileLen) return listOf(0 to total)
        val step = max(1, tileLen - overlap)
        val spans = ArrayList<Pair<Int, Int>>()
        var pos = 0
        while (true) {
            val end = min(total, pos + tileLen)
            spans.add(pos to end)
            if (end >= total) break
            pos += step
            if (total - pos < tileLen) {
                pos = max(0, total - tileLen)
            }
        }
        return spans
    }

    /**
     * Pads tiny crops to at least [minShortSide], letterboxes into a square
     * [targetSize] canvas, and packs planar uint8 NCHW bytes (`[1,3,S,S]`).
     */
    internal fun prepareLetterbox(
        pixels: IntArray,
        width: Int,
        height: Int,
        targetSize: Int = INPUT_SIZE,
        minShortSide: Int = MIN_SHORT_SIDE,
    ): LetterboxInput {
        require(width > 0 && height > 0 && pixels.size >= width * height) {
            "invalid crop ${width}x$height for pixels size ${pixels.size}"
        }
        val pw = max(width, minShortSide)
        val ph = max(height, minShortSide)
        val padTop = (ph - height) / 2
        val padLeft = (pw - width) / 2

        val padded = if (pw == width && ph == height) {
            pixels
        } else {
            IntArray(pw * ph).also { out ->
                out.fill(0xFF000000.toInt())
                for (y in 0 until height) {
                    pixels.copyInto(out, (y + padTop) * pw + padLeft, y * width, (y + 1) * width)
                }
            }
        }

        val scale = min(targetSize / ph.toFloat(), targetSize / pw.toFloat())
        val nh = (ph * scale).roundToInt().coerceIn(1, targetSize)
        val nw = (pw * scale).roundToInt().coerceIn(1, targetSize)
        val top = (targetSize - nh) / 2
        val left = (targetSize - nw) / 2

        val plane = targetSize * targetSize
        val nchw = ByteArray(3 * plane)
        val downscale = scale < 1.0f
        for (dy in 0 until nh) {
            val dstRow = (top + dy) * targetSize + left
            for (dx in 0 until nw) {
                val rgb = if (downscale) {
                    sampleArea(padded, pw, ph, dx, dy, nw, nh)
                } else {
                    sampleBilinear(padded, pw, ph, dx, dy, nw, nh)
                }
                val idx = dstRow + dx
                nchw[idx] = ((rgb shr 16) and 0xFF).toByte()
                nchw[plane + idx] = ((rgb shr 8) and 0xFF).toByte()
                nchw[2 * plane + idx] = (rgb and 0xFF).toByte()
            }
        }

        return LetterboxInput(
            nchwBytes = nchw,
            paddedWidth = pw,
            paddedHeight = ph,
            padTop = padTop,
            padLeft = padLeft,
            top = top,
            left = left,
            resizedHeight = nh,
            resizedWidth = nw,
        )
    }

    /** Restores a [targetSize]x[targetSize] probability map to a 0/1 binary mask in `width x height`. */
    internal fun unletterboxMask(
        probs: FloatArray,
        origWidth: Int,
        origHeight: Int,
        layout: LetterboxInput,
        targetSize: Int = INPUT_SIZE,
        threshold: Float = PROB_THRESHOLD,
    ): ByteArray {
        val nw = layout.resizedWidth
        val nh = layout.resizedHeight
        val pw = layout.paddedWidth
        val ph = layout.paddedHeight
        val out = ByteArray(origWidth * origHeight)

        for (y in 0 until origHeight) {
            val py = y + layout.padTop
            val srcY = ((py + 0.5f) * nh / ph.toFloat() - 0.5f).coerceIn(0f, (nh - 1).toFloat())
            val y0 = floor(srcY).toInt()
            val y1 = min(nh - 1, y0 + 1)
            val wy = srcY - y0
            val row0 = (layout.top + y0) * targetSize + layout.left
            val row1 = (layout.top + y1) * targetSize + layout.left
            val dstRow = y * origWidth
            for (x in 0 until origWidth) {
                val px = x + layout.padLeft
                val srcX = ((px + 0.5f) * nw / pw.toFloat() - 0.5f).coerceIn(0f, (nw - 1).toFloat())
                val x0 = floor(srcX).toInt()
                val x1 = min(nw - 1, x0 + 1)
                val wx = srcX - x0

                val v00 = probs[row0 + x0]
                val v01 = probs[row0 + x1]
                val v10 = probs[row1 + x0]
                val v11 = probs[row1 + x1]
                val topV = v00 + (v01 - v00) * wx
                val botV = v10 + (v11 - v10) * wx
                val prob = topV + (botV - topV) * wy
                if (prob >= threshold) out[dstRow + x] = 1
            }
        }
        return out
    }

    /**
     * Grows a bare stroke mask outward through solid white font halos (`>= whiteLuma`)
     * while blocking halftone screentone channels (`3x3` opening) and skipping uniform white
     * speech bubbles (`outer clean_frac >= 0.72` or `p20 >= 225 && std <= 22`).
     */
    internal fun expandWhiteHalo(
        pixels: IntArray,
        mask01: ByteArray,
        width: Int,
        height: Int,
        maxHaloPx: Int = MAX_HALO_PX,
        whiteLuma: Int = WHITE_HALO_LUMA,
        skipUniformWhite: Boolean = true,
    ): ByteArray {
        val n = width * height
        if (width <= 0 || height <= 0 || pixels.size < n || mask01.size < n) {
            return ByteArray(max(0, n))
        }
        if (maxHaloPx <= 0 || mask01.none { it != 0.toByte() }) {
            return ByteArray(n) { i -> if (mask01[i] != 0.toByte()) 1 else 0 }
        }

        val gray = IntArray(n)
        val isWhite = ByteArray(n)
        for (i in 0 until n) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val lum = (299 * r + 587 * g + 114 * b + 500) / 1000
            gray[i] = lum
            if (lum >= whiteLuma) isWhite[i] = 1
        }

        // 3x3 opening severs 1-2 px screentone gaps while preserving >=3 px solid white halos.
        val cleanWhite = morphOpen3x3(isWhite, width, height)

        // Bridge up to 1 px anti-aliased edge when maxHaloPx >= 2.
        val bridgeR = if (maxHaloPx == 1) 1 else 2
        val bridged = separableMorph(mask01, width, height, bridgeR, dilate = true)
        var cur = ByteArray(n) { i ->
            if (mask01[i] != 0.toByte() || (bridged[i] != 0.toByte() && cleanWhite[i] != 0.toByte())) 1 else 0
        }
        val domain = ByteArray(n) { i ->
            if (mask01[i] != 0.toByte() || cleanWhite[i] != 0.toByte()) 1 else 0
        }

        val steps = max(0, maxHaloPx - (if (maxHaloPx == 1) 1 else 2))
        repeat(steps) {
            val dil = separableMorph(cur, width, height, radius = 1, dilate = true)
            var changed = false
            for (i in 0 until n) {
                val nv: Byte = if (dil[i] != 0.toByte() && domain[i] != 0.toByte()) 1 else 0
                if (nv != cur[i]) {
                    cur[i] = nv
                    changed = true
                }
            }
            if (!changed) return@repeat
        }
        cur = morphClose3x3(cur, width, height)

        if (skipUniformWhite) {
            val outer = separableMorph(cur, width, height, radius = 5, dilate = true)
            var ringCount = 0
            var cleanRingCount = 0
            var sumLuma = 0L
            var sumSqLuma = 0L
            val hist = IntArray(256)
            for (i in 0 until n) {
                if (outer[i] != 0.toByte() && cur[i] == 0.toByte()) {
                    val lum = gray[i].coerceIn(0, 255)
                    hist[lum]++
                    ringCount++
                    if (cleanWhite[i] != 0.toByte()) cleanRingCount++
                    sumLuma += lum
                    sumSqLuma += lum.toLong() * lum
                }
            }
            if (ringCount >= 16) {
                val cleanFrac = cleanRingCount.toDouble() / ringCount
                val mean = sumLuma.toDouble() / ringCount
                val std = sqrt(max(0.0, sumSqLuma.toDouble() / ringCount - mean * mean))
                val p20 = percentileFromHist(hist, ringCount, 0.20)
                if (cleanFrac >= 0.72 || (p20 >= 225.0 && std <= 22.0)) {
                    return ByteArray(n) { i -> if (mask01[i] != 0.toByte()) 1 else 0 }
                }
            }
        }
        return cur
    }

    /** Applies white-halo expansion and isotropic disk dilation to a single predicted crop mask. */
    internal fun refineCropMask(
        pixels: IntArray,
        rawMask01: ByteArray,
        width: Int,
        height: Int,
        maxHaloPx: Int = MAX_HALO_PX,
        dilateRadius: Int = FINAL_DILATE_RADIUS,
    ): ByteArray {
        val expanded = expandWhiteHalo(
            pixels = pixels,
            mask01 = rawMask01,
            width = width,
            height = height,
            maxHaloPx = maxHaloPx,
        )
        return if (dilateRadius > 0) {
            BubbleMaskBuilder.dilateMaskDisk(expanded, width, height, dilateRadius)
        } else {
            expanded
        }
    }

    private fun morphOpen3x3(src: ByteArray, w: Int, h: Int): ByteArray =
        separableMorph(separableMorph(src, w, h, 1, dilate = false), w, h, 1, dilate = true)

    private fun morphClose3x3(src: ByteArray, w: Int, h: Int): ByteArray =
        separableMorph(separableMorph(src, w, h, 1, dilate = true), w, h, 1, dilate = false)

    internal fun separableMorph(
        src: ByteArray,
        width: Int,
        height: Int,
        radius: Int,
        dilate: Boolean,
    ): ByteArray {
        if (radius <= 0) return src.copyOf()
        val horiz = ByteArray(width * height)
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                val x0 = max(0, x - radius)
                val x1 = min(width - 1, x + radius)
                var hit = !dilate
                for (kx in x0..x1) {
                    val v = src[row + kx] != 0.toByte()
                    if (dilate) {
                        if (v) { hit = true; break }
                    } else {
                        if (!v) { hit = false; break }
                    }
                }
                horiz[row + x] = if (hit) 1 else 0
            }
        }
        val out = ByteArray(width * height)
        for (y in 0 until height) {
            val y0 = max(0, y - radius)
            val y1 = min(height - 1, y + radius)
            val row = y * width
            for (x in 0 until width) {
                var hit = !dilate
                for (ky in y0..y1) {
                    val v = horiz[ky * width + x] != 0.toByte()
                    if (dilate) {
                        if (v) { hit = true; break }
                    } else {
                        if (!v) { hit = false; break }
                    }
                }
                out[row + x] = if (hit) 1 else 0
            }
        }
        return out
    }

    private fun percentileFromHist(hist: IntArray, total: Int, fraction: Double): Double {
        val rank = (total - 1) * fraction
        val loIdx = floor(rank).toInt().coerceIn(0, total - 1)
        val hiIdx = min(total - 1, loIdx + 1)
        val loVal = histValueAt(hist, loIdx)
        val hiVal = histValueAt(hist, hiIdx)
        return loVal + (hiVal - loVal) * (rank - loIdx)
    }

    private fun histValueAt(hist: IntArray, targetIndex: Int): Int {
        var acc = 0
        for (v in 0..255) {
            acc += hist[v]
            if (acc > targetIndex) return v
        }
        return 255
    }

    private fun sampleArea(
        pixels: IntArray,
        sw: Int,
        sh: Int,
        dx: Int,
        dy: Int,
        dw: Int,
        dh: Int,
    ): Int {
        val fx0 = dx * sw.toFloat() / dw
        val fx1 = (dx + 1) * sw.toFloat() / dw
        val fy0 = dy * sh.toFloat() / dh
        val fy1 = (dy + 1) * sh.toFloat() / dh
        val x0 = floor(fx0).toInt().coerceIn(0, sw - 1)
        val x1 = max(x0 + 1, ceil(fx1).toInt().coerceAtMost(sw))
        val y0 = floor(fy0).toInt().coerceIn(0, sh - 1)
        val y1 = max(y0 + 1, ceil(fy1).toInt().coerceAtMost(sh))
        var sr = 0
        var sg = 0
        var sb = 0
        var count = 0
        for (y in y0 until y1) {
            val row = y * sw
            for (x in x0 until x1) {
                val p = pixels[row + x]
                sr += (p shr 16) and 0xFF
                sg += (p shr 8) and 0xFF
                sb += p and 0xFF
                count++
            }
        }
        val inv = 1.0f / max(1, count)
        val r = (sr * inv).roundToInt().coerceIn(0, 255)
        val g = (sg * inv).roundToInt().coerceIn(0, 255)
        val b = (sb * inv).roundToInt().coerceIn(0, 255)
        return (r shl 16) or (g shl 8) or b
    }

    private fun sampleBilinear(
        pixels: IntArray,
        sw: Int,
        sh: Int,
        dx: Int,
        dy: Int,
        dw: Int,
        dh: Int,
    ): Int {
        val sx = ((dx + 0.5f) * sw / dw - 0.5f).coerceIn(0f, (sw - 1).toFloat())
        val sy = ((dy + 0.5f) * sh / dh - 0.5f).coerceIn(0f, (sh - 1).toFloat())
        val x0 = floor(sx).toInt()
        val y0 = floor(sy).toInt()
        val x1 = min(sw - 1, x0 + 1)
        val y1 = min(sh - 1, y0 + 1)
        val wx = sx - x0
        val wy = sy - y0
        val p00 = pixels[y0 * sw + x0]
        val p01 = pixels[y0 * sw + x1]
        val p10 = pixels[y1 * sw + x0]
        val p11 = pixels[y1 * sw + x1]
        val r = bilerp((p00 shr 16) and 0xFF, (p01 shr 16) and 0xFF, (p10 shr 16) and 0xFF, (p11 shr 16) and 0xFF, wx, wy)
        val g = bilerp((p00 shr 8) and 0xFF, (p01 shr 8) and 0xFF, (p10 shr 8) and 0xFF, (p11 shr 8) and 0xFF, wx, wy)
        val b = bilerp(p00 and 0xFF, p01 and 0xFF, p10 and 0xFF, p11 and 0xFF, wx, wy)
        return (r shl 16) or (g shl 8) or b
    }

    private fun bilerp(c00: Int, c01: Int, c10: Int, c11: Int, wx: Float, wy: Float): Int {
        val top = c00 + (c01 - c00) * wx
        val bot = c10 + (c11 - c10) * wx
        return (top + (bot - top) * wy).roundToInt().coerceIn(0, 255)
    }
}
