package eu.kanade.translation.engines.inpainting

import eu.kanade.translation.engines.inpainting.bubble.BubbleMaskBuilder
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure JVM-testable page mask clustering, uniform white-bubble skip fill,
 * and 512x512 ROI compositing shared by `HayaiOnnxInpaintingEngine` and
 * `LiteRTMangaInpaintingEngine`.
 */
internal object MaskClusterProcessor {

    const val DEFAULT_CROP_SIZE = 512
    const val DEFAULT_MIN_CONTEXT = 72
    private const val MIN_COMPONENT_AREA = 4

    internal data class Cluster(
        val x1: Int,
        val y1: Int,
        val x2: Int,
        val y2: Int,
        val componentIds: Set<Int>,
    )

    internal data class ComponentPlan(
        val labels: IntArray,
        val clusters: List<Cluster>,
    )

    internal data class MaskedInpaintStats(
        val skippedWhiteCount: Int,
        val roiCount: Int,
        val monochrome: Boolean,
    )

    /**
     * Executes full-page masked inpainting directly on [workPixels] (`width x height`):
     * 1. Optionally fast-fills uniform white bubbles (`p5 >= 235`, `std <= 12`, `chroma <= 15`).
     * 2. Reflect-pads canvas if `< cropSize`, clusters remaining 8-connected components.
     * 3. Runs [inferSquare] on each cluster (`cropSize` when `<= 368`, resized square if larger).
     * 4. Optionally snaps monochrome pages to pure gray and blends smoothly within the mask.
     * 5. Restores every pixel where `pageMask == 0` bit-exact.
     */
    internal fun runMaskedPageInpainting(
        workPixels: IntArray,
        pageMask: ByteArray,
        width: Int,
        height: Int,
        skipWhiteBubbles: Boolean = true,
        bwSnap: Boolean = true,
        cropSize: Int = DEFAULT_CROP_SIZE,
        minContext: Int = DEFAULT_MIN_CONTEXT,
        inferSquare: (cropPixels: IntArray, cropCtxMask: ByteArray, side: Int) -> IntArray?,
    ): MaskedInpaintStats? {
        val n = width * height
        if (width <= 0 || height <= 0 || workPixels.size < n || pageMask.size < n) return null
        if (pageMask.none { it != 0.toByte() }) {
            return MaskedInpaintStats(skippedWhiteCount = 0, roiCount = 0, monochrome = true)
        }

        val originalPixels = workPixels.copyOf()
        val originalMask = ByteArray(n) { i -> if (pageMask[i] != 0.toByte()) 1 else 0 }
        val remainingMask = originalMask.copyOf()

        val skippedWhite = if (skipWhiteBubbles) {
            fastFillUniformWhiteComponents(workPixels, remainingMask, width, height)
        } else {
            0
        }

        var roiCount = 0
        val isMono = isMonochromePage(workPixels)
        if (remainingMask.any { it != 0.toByte() }) {
            val cw = max(cropSize, width)
            val ch = max(cropSize, height)
            val canvasPixels = if (cw == width && ch == height) {
                workPixels
            } else {
                reflectPadCanvas(workPixels, width, height, cw, ch)
            }
            val canvasMask = if (cw == width && ch == height) {
                remainingMask
            } else {
                zeroPadMask(remainingMask, width, height, cw, ch)
            }

            val plan = clusterMaskComponents(canvasMask, cw, ch, cropSize = cropSize, minContext = minContext)
            val maxSpan = cropSize - 2 * minContext

            for (cluster in plan.clusters) {
                val bw = cluster.x2 - cluster.x1
                val bh = cluster.y2 - cluster.y1
                val cx = (cluster.x1 + cluster.x2) / 2
                val cy = (cluster.y1 + cluster.y2) / 2

                val side = if (bw <= maxSpan && bh <= maxSpan) {
                    cropSize
                } else {
                    min(max(bw, bh) + 2 * minContext, min(cw, ch))
                }
                val rx0 = (cx - side / 2).coerceIn(0, max(0, cw - side))
                val ry0 = (cy - side / 2).coerceIn(0, max(0, ch - side))

                val cropLen = side * side
                val cropPixels = IntArray(cropLen)
                val cropCtxMask = ByteArray(cropLen)
                val cropOwnMask = ByteArray(cropLen)
                for (ly in 0 until side) {
                    val srcRow = (ry0 + ly) * cw + rx0
                    val dstRow = ly * side
                    for (lx in 0 until side) {
                        val sIdx = srcRow + lx
                        val dIdx = dstRow + lx
                        cropPixels[dIdx] = canvasPixels[sIdx]
                        cropCtxMask[dIdx] = canvasMask[sIdx]
                        if (plan.labels[sIdx] in cluster.componentIds) {
                            cropOwnMask[dIdx] = 1
                        }
                    }
                }
                if (cropOwnMask.none { it != 0.toByte() }) continue

                val predCrop = if (side == cropSize) {
                    inferSquare(cropPixels, cropCtxMask, cropSize) ?: return null
                } else {
                    val sqImg = scaleSquareArgb(cropPixels, side, cropSize)
                    val sqMask = scaleSquareMaskNearest(cropCtxMask, side, cropSize)
                    val predSq = inferSquare(sqImg, sqMask, cropSize) ?: return null
                    scaleSquareArgb(predSq, cropSize, side)
                }

                if (bwSnap && isMono) snapMonochrome(predCrop)

                val alpha = BubbleMaskBuilder.featherAlphaFieldInward(cropOwnMask, side, side, rampWidth = 2)
                for (ly in 0 until side) {
                    val cRow = (ry0 + ly) * cw + rx0
                    val lRow = ly * side
                    for (lx in 0 until side) {
                        val lIdx = lRow + lx
                        if (cropOwnMask[lIdx] != 0.toByte()) {
                            val cIdx = cRow + lx
                            canvasPixels[cIdx] = InpaintPixelOps.blendPixel(
                                canvasPixels[cIdx],
                                predCrop[lIdx],
                                alpha[lIdx],
                            )
                            canvasMask[cIdx] = 0
                        }
                    }
                }
                roiCount++
            }

            if (canvasPixels !== workPixels) {
                for (y in 0 until height) {
                    canvasPixels.copyInto(workPixels, y * width, y * cw, y * cw + width)
                }
            }
        }

        // Unmasked pixels outside the original binary mask stay 100% bit-exact.
        for (i in 0 until n) {
            if (originalMask[i] == 0.toByte()) {
                workPixels[i] = originalPixels[i]
            }
        }
        return MaskedInpaintStats(skippedWhiteCount = skippedWhite, roiCount = roiCount, monochrome = isMono)
    }

    /**
     * Groups 8-connected components of [mask01] so every cluster fits within
     * `cropSize - 2 * minContext` while keeping at least [minContext] px around it.
     */
    internal fun clusterMaskComponents(
        mask01: ByteArray,
        width: Int,
        height: Int,
        cropSize: Int = DEFAULT_CROP_SIZE,
        minContext: Int = DEFAULT_MIN_CONTEXT,
    ): ComponentPlan {
        val n = width * height
        if (width <= 0 || height <= 0 || mask01.size < n) {
            return ComponentPlan(IntArray(max(0, n)), emptyList())
        }

        val labels = IntArray(n)
        val queue = IntArray(n)
        var nextId = 1

        data class MutableCluster(
            var x1: Int,
            var y1: Int,
            var x2: Int,
            var y2: Int,
            val ids: MutableSet<Int>,
        )

        val rawClusters = ArrayList<MutableCluster>()
        for (start in 0 until n) {
            if (mask01[start] == 0.toByte() || labels[start] != 0) continue
            val cid = nextId++
            var minX = width
            var minY = height
            var maxX = -1
            var maxY = -1
            var area = 0
            var head = 0
            var tail = 0
            queue[tail++] = start
            labels[start] = cid

            while (head < tail) {
                val idx = queue[head++]
                area++
                val x = idx % width
                val y = idx / width
                if (x < minX) minX = x
                if (y < minY) minY = y
                if (x > maxX) maxX = x
                if (y > maxY) maxY = y

                for (dy in -1..1) {
                    val ny = y + dy
                    if (ny !in 0 until height) continue
                    val row = ny * width
                    for (dx in -1..1) {
                        if (dx == 0 && dy == 0) continue
                        val nx = x + dx
                        if (nx !in 0 until width) continue
                        val ni = row + nx
                        if (mask01[ni] != 0.toByte() && labels[ni] == 0) {
                            labels[ni] = cid
                            queue[tail++] = ni
                        }
                    }
                }
            }

            if (area >= MIN_COMPONENT_AREA) {
                rawClusters.add(MutableCluster(minX, minY, maxX + 1, maxY + 1, mutableSetOf(cid)))
            }
        }

        val maxSpan = max(32, cropSize - 2 * minContext)
        var merged = true
        while (merged) {
            merged = false
            var i = 0
            while (i < rawClusters.size) {
                var j = i + 1
                while (j < rawClusters.size) {
                    val a = rawClusters[i]
                    val b = rawClusters[j]
                    val ux1 = min(a.x1, b.x1)
                    val uy1 = min(a.y1, b.y1)
                    val ux2 = max(a.x2, b.x2)
                    val uy2 = max(a.y2, b.y2)
                    if (ux2 - ux1 <= maxSpan && uy2 - uy1 <= maxSpan) {
                        a.x1 = ux1
                        a.y1 = uy1
                        a.x2 = ux2
                        a.y2 = uy2
                        a.ids.addAll(b.ids)
                        rawClusters.removeAt(j)
                        merged = true
                    } else {
                        j++
                    }
                }
                i++
            }
        }

        val clusters = rawClusters
            .sortedWith(compareBy<MutableCluster> { it.y1 }.thenBy { it.x1 })
            .map { Cluster(it.x1, it.y1, it.x2, it.y2, it.ids) }
        return ComponentPlan(labels, clusters)
    }

    /**
     * Fills components surrounded by uniform white unmasked pixels (`p5 >= 235`,
     * `std <= 12`, `maxChroma <= 15`) with median ring color in-place and clears
     * them from [remainingMask]. Returns how many components were skipped.
     */
    internal fun fastFillUniformWhiteComponents(
        pixels: IntArray,
        remainingMask: ByteArray,
        width: Int,
        height: Int,
        lumaFloor: Double = 235.0,
        stdCeiling: Double = 12.0,
        chromaCeiling: Int = 15,
    ): Int {
        val plan = clusterMaskComponents(remainingMask, width, height, cropSize = width.coerceAtLeast(height), minContext = 0)
        val compBounds = HashMap<Int, IntArray>()
        val n = width * height
        for (i in 0 until n) {
            val cid = plan.labels[i]
            if (cid == 0) continue
            val x = i % width
            val y = i / width
            val b = compBounds.getOrPut(cid) { intArrayOf(x, y, x + 1, y + 1) }
            if (x < b[0]) b[0] = x
            if (y < b[1]) b[1] = y
            if (x + 1 > b[2]) b[2] = x + 1
            if (y + 1 > b[3]) b[3] = y + 1
        }

        var skipped = 0
        val ringRadius = 4
        val ringR2 = ringRadius * ringRadius
        for ((cid, bounds) in compBounds) {
            val x0 = max(0, bounds[0] - 6)
            val y0 = max(0, bounds[1] - 6)
            val x1 = min(width, bounds[2] + 6)
            val y1 = min(height, bounds[3] + 6)
            val lw = x1 - x0
            val lh = y1 - y0
            val localComp = ByteArray(lw * lh)
            for (y in y0 until y1) {
                val pRow = y * width
                val lRow = (y - y0) * lw
                for (x in x0 until x1) {
                    if (plan.labels[pRow + x] == cid) localComp[lRow + (x - x0)] = 1
                }
            }

            val lumaHist = IntArray(256)
            val rHist = IntArray(256)
            val gHist = IntArray(256)
            val bHist = IntArray(256)
            var ringCount = 0
            var sumLuma = 0L
            var sumSqLuma = 0L
            var maxChroma = 0

            for (ly in 0 until lh) {
                val py = y0 + ly
                val pRow = py * width
                for (lx in 0 until lw) {
                    val px = x0 + lx
                    if (remainingMask[pRow + px] != 0.toByte()) continue
                    var nearComp = false
                    outer@ for (dy in -ringRadius..ringRadius) {
                        val ny = ly + dy
                        if (ny !in 0 until lh) continue
                        val nRow = ny * lw
                        for (dx in -ringRadius..ringRadius) {
                            if (dx * dx + dy * dy <= ringR2) {
                                val nx = lx + dx
                                if (nx in 0 until lw && localComp[nRow + nx] != 0.toByte()) {
                                    nearComp = true
                                    break@outer
                                }
                            }
                        }
                    }
                    if (!nearComp) continue

                    val argb = pixels[pRow + px]
                    val r = (argb shr 16) and 0xFF
                    val g = (argb shr 8) and 0xFF
                    val b = argb and 0xFF
                    val chroma = max(r, max(g, b)) - min(r, min(g, b))
                    if (chroma > maxChroma) maxChroma = chroma
                    val lum = ((299 * r + 587 * g + 114 * b + 500) / 1000).coerceIn(0, 255)
                    lumaHist[lum]++
                    rHist[r]++
                    gHist[g]++
                    bHist[b]++
                    sumLuma += lum
                    sumSqLuma += lum.toLong() * lum
                    ringCount++
                }
            }

            if (ringCount < 16 || maxChroma > chromaCeiling) continue
            val mean = sumLuma.toDouble() / ringCount
            val std = sqrt(max(0.0, sumSqLuma.toDouble() / ringCount - mean * mean))
            val p5 = percentileFromHist(lumaHist, ringCount, 0.05)
            if (p5 < lumaFloor || std > stdCeiling) continue

            val medR = InpaintPixelOps.histogramMedian(rHist, ringCount)
            val medG = InpaintPixelOps.histogramMedian(gHist, ringCount)
            val medB = InpaintPixelOps.histogramMedian(bHist, ringCount)
            val fillColor = (0xFF shl 24) or (medR shl 16) or (medG shl 8) or medB
            val alpha = BubbleMaskBuilder.featherAlphaFieldInward(localComp, lw, lh, rampWidth = 2)
            for (ly in 0 until lh) {
                val pRow = (y0 + ly) * width + x0
                val lRow = ly * lw
                for (lx in 0 until lw) {
                    val li = lRow + lx
                    if (localComp[li] != 0.toByte()) {
                        pixels[pRow + lx] = InpaintPixelOps.blendPixel(pixels[pRow + lx], fillColor, alpha[li])
                        remainingMask[pRow + lx] = 0
                    }
                }
            }
            skipped++
        }
        return skipped
    }

    internal fun isMonochromePage(pixels: IntArray): Boolean {
        if (pixels.isEmpty()) return true
        val stride = max(1, pixels.size / 4096)
        var i = 0
        while (i < pixels.size) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val b = p and 0xFF
            if (abs(r - b) > 5) return false
            i += stride
        }
        return true
    }

    internal fun snapMonochrome(pixels: IntArray) {
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val lum = ((299 * r + 587 * g + 114 * b + 500) / 1000).coerceIn(0, 255)
            pixels[i] = (0xFF shl 24) or (lum shl 16) or (lum shl 8) or lum
        }
    }

    internal fun scaleSquareArgb(src: IntArray, srcSide: Int, dstSide: Int): IntArray {
        if (srcSide == dstSide) return src.copyOf()
        val out = IntArray(dstSide * dstSide)
        val downscale = dstSide < srcSide
        for (dy in 0 until dstSide) {
            val dstRow = dy * dstSide
            for (dx in 0 until dstSide) {
                out[dstRow + dx] = if (downscale) {
                    sampleAreaArgb(src, srcSide, dx, dy, dstSide)
                } else {
                    sampleBilinearArgb(src, srcSide, dx, dy, dstSide)
                }
            }
        }
        return out
    }

    internal fun scaleSquareMaskNearest(src: ByteArray, srcSide: Int, dstSide: Int): ByteArray {
        if (srcSide == dstSide) return src.copyOf()
        val out = ByteArray(dstSide * dstSide)
        for (dy in 0 until dstSide) {
            val sy = (dy * srcSide / dstSide).coerceIn(0, srcSide - 1)
            val dstRow = dy * dstSide
            val srcRow = sy * srcSide
            for (dx in 0 until dstSide) {
                val sx = (dx * srcSide / dstSide).coerceIn(0, srcSide - 1)
                out[dstRow + dx] = src[srcRow + sx]
            }
        }
        return out
    }

    private fun sampleAreaArgb(pixels: IntArray, s: Int, dx: Int, dy: Int, d: Int): Int {
        val x0 = floor(dx * s.toFloat() / d).toInt().coerceIn(0, s - 1)
        val x1 = max(x0 + 1, ceil((dx + 1) * s.toFloat() / d).toInt().coerceAtMost(s))
        val y0 = floor(dy * s.toFloat() / d).toInt().coerceIn(0, s - 1)
        val y1 = max(y0 + 1, ceil((dy + 1) * s.toFloat() / d).toInt().coerceAtMost(s))
        var sr = 0
        var sg = 0
        var sb = 0
        var count = 0
        for (y in y0 until y1) {
            val row = y * s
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
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun sampleBilinearArgb(pixels: IntArray, s: Int, dx: Int, dy: Int, d: Int): Int {
        val sx = ((dx + 0.5f) * s / d - 0.5f).coerceIn(0f, (s - 1).toFloat())
        val sy = ((dy + 0.5f) * s / d - 0.5f).coerceIn(0f, (s - 1).toFloat())
        val x0 = floor(sx).toInt()
        val y0 = floor(sy).toInt()
        val x1 = min(s - 1, x0 + 1)
        val y1 = min(s - 1, y0 + 1)
        val wx = sx - x0
        val wy = sy - y0
        val p00 = pixels[y0 * s + x0]
        val p01 = pixels[y0 * s + x1]
        val p10 = pixels[y1 * s + x0]
        val p11 = pixels[y1 * s + x1]
        val r = bilerp((p00 shr 16) and 0xFF, (p01 shr 16) and 0xFF, (p10 shr 16) and 0xFF, (p11 shr 16) and 0xFF, wx, wy)
        val g = bilerp((p00 shr 8) and 0xFF, (p01 shr 8) and 0xFF, (p10 shr 8) and 0xFF, (p11 shr 8) and 0xFF, wx, wy)
        val b = bilerp(p00 and 0xFF, p01 and 0xFF, p10 and 0xFF, p11 and 0xFF, wx, wy)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun bilerp(c00: Int, c01: Int, c10: Int, c11: Int, wx: Float, wy: Float): Int {
        val top = c00 + (c01 - c00) * wx
        val bot = c10 + (c11 - c10) * wx
        return (top + (bot - top) * wy).roundToInt().coerceIn(0, 255)
    }

    private fun reflectPadCanvas(src: IntArray, sw: Int, sh: Int, dw: Int, dh: Int): IntArray {
        val out = IntArray(dw * dh)
        for (y in 0 until dh) {
            val sy = reflectIndex(y, sh)
            val dstRow = y * dw
            val srcRow = sy * sw
            for (x in 0 until dw) {
                out[dstRow + x] = src[srcRow + reflectIndex(x, sw)]
            }
        }
        return out
    }

    private fun zeroPadMask(src: ByteArray, sw: Int, sh: Int, dw: Int, dh: Int): ByteArray {
        val out = ByteArray(dw * dh)
        for (y in 0 until sh) {
            src.copyInto(out, y * dw, y * sw, (y + 1) * sw)
        }
        return out
    }

    private fun reflectIndex(idx: Int, len: Int): Int {
        if (len <= 1) return 0
        var v = idx
        while (v < 0 || v >= len) {
            v = if (v < 0) -v else 2 * len - 2 - v
        }
        return v.coerceIn(0, len - 1)
    }

    private fun percentileFromHist(hist: IntArray, total: Int, fraction: Double): Double {
        val rank = (total - 1) * fraction
        val lo = floor(rank).toInt().coerceIn(0, total - 1)
        val hi = min(total - 1, lo + 1)
        val loV = valueAtRank(hist, lo)
        val hiV = valueAtRank(hist, hi)
        return loV + (hiV - loV) * (rank - lo)
    }

    private fun valueAtRank(hist: IntArray, rank: Int): Int {
        var acc = 0
        for (v in 0..255) {
            acc += hist[v]
            if (acc > rank) return v
        }
        return 255
    }
}
