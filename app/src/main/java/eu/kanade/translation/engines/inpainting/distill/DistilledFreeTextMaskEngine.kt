package eu.kanade.translation.engines.inpainting.distill

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import eu.kanade.translation.engines.inpainting.InpaintBoxGeometry
import eu.kanade.translation.engines.inpainting.bubble.BubbleMaskBuilder
import eu.kanade.translation.engines.runtime.onnx.OnnxModelStore
import eu.kanade.translation.engines.runtime.onnx.OnnxRuntimeProvider
import eu.kanade.translation.util.isFatal
import logcat.LogPriority
import tachiyomi.core.common.util.system.logcat
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * On-device free-text stroke masker running `comic-text-mask-distill-int8.onnx`
 * on CPU ORT plus pure-Kotlin bounded white-halo expansion (`expandWhiteHalo`).
 */
internal class DistilledFreeTextMaskEngine(
    private val deps: Dependencies,
) : AutoCloseable {

    constructor(context: Context) : this(Dependencies.from(context))

    private val inputBuffer = ByteBuffer.allocateDirect(
        3 * DistillMaskPostProcess.INPUT_SIZE * DistillMaskPostProcess.INPUT_SIZE,
    )
    private var session: Dependencies.Session? = null
    private var initialized = false

    @Synchronized
    fun isAvailable(): Boolean {
        if (initialized) return session != null
        initialized = true
        return try {
            val modelFile = deps.resolveModel()
            if (!modelFile.isFile || modelFile.length() == 0L) {
                logcat(LogPriority.WARN) { "[DistillMask] model missing at ${modelFile.absolutePath}" }
                return false
            }
            session = deps.openSession(modelFile)
            logcat(LogPriority.INFO) { "[DistillMask] CPU ORT initialized: ${modelFile.name}" }
            true
        } catch (failure: Throwable) {
            if (failure.isFatal()) throw failure
            logcat(LogPriority.WARN, failure) { "[DistillMask] initialization failed; box fallback will be used" }
            close()
            false
        }
    }

    /**
     * Builds a full-page 0/1 mask covering all [freeTextBoxes] (`label == 2` outside bubbles).
     * Returns null when the engine is unavailable or [freeTextBoxes] is empty.
     */
    @Synchronized
    fun buildPageMask(
        image: Bitmap,
        freeTextBoxes: List<IntArray>,
        dilateRadius: Int = DistillMaskPostProcess.FINAL_DILATE_RADIUS,
    ): ByteArray? {
        if (freeTextBoxes.isEmpty()) return null
        if (!isAvailable()) return null
        val activeSession = session ?: return null
        val pageW = image.width
        val pageH = image.height
        if (pageW <= 0 || pageH <= 0) return null

        val pageMask = ByteArray(pageW * pageH)
        var nonEmptyCrops = 0
        var fallbackCrops = 0

        for (det in freeTextBoxes) {
            if (det.size < 4) continue
            val detW = det[2] - det[0]
            val detH = det[3] - det[1]
            if (detW <= 0 || detH <= 0) continue

            val cx1 = (det[0] - DistillMaskPostProcess.CROP_PAD).coerceIn(0, pageW)
            val cy1 = (det[1] - DistillMaskPostProcess.CROP_PAD).coerceIn(0, pageH)
            val cx2 = (det[2] + DistillMaskPostProcess.CROP_PAD).coerceIn(0, pageW)
            val cy2 = (det[3] + DistillMaskPostProcess.CROP_PAD).coerceIn(0, pageH)
            val cw = cx2 - cx1
            val ch = cy2 - cy1
            if (cw <= 0 || ch <= 0) continue

            val cropPixels = IntArray(cw * ch)
            image.getPixels(cropPixels, 0, cw, cx1, cy1, cw, ch)

            var rawMask = predictCrop(activeSession, cropPixels, cw, ch)
            if (rawMask.none { it != 0.toByte() }) {
                if (detW <= MAX_FALLBACK_BOX_DIM && detH <= MAX_FALLBACK_BOX_DIM &&
                    detW.toLong() * detH <= (pageW.toLong() * pageH * 0.04).toLong()
                ) {
                    val localDet = InpaintBoxGeometry.localizeBox(det, cx1, cy1, cw, ch) ?: continue
                    rawMask = BubbleMaskBuilder.buildRectMask(listOf(localDet), cw, ch, pad = 0, dilateRadius = dilateRadius)
                    fallbackCrops++
                } else {
                    continue
                }
            } else {
                rawMask = DistillMaskPostProcess.refineCropMask(
                    pixels = cropPixels,
                    rawMask01 = rawMask,
                    width = cw,
                    height = ch,
                    dilateRadius = dilateRadius,
                )
            }

            if (rawMask.any { it != 0.toByte() }) {
                nonEmptyCrops++
                for (y in 0 until ch) {
                    val srcRow = y * cw
                    val dstRow = (cy1 + y) * pageW + cx1
                    for (x in 0 until cw) {
                        if (rawMask[srcRow + x] != 0.toByte()) {
                            pageMask[dstRow + x] = 1
                        }
                    }
                }
            }
        }

        logcat(LogPriority.INFO) {
            "[DistillMask] freeTextBoxes=${freeTextBoxes.size} activeCrops=$nonEmptyCrops fallbackCrops=$fallbackCrops"
        }
        return if (pageMask.any { it != 0.toByte() }) pageMask else null
    }

    private fun predictCrop(
        activeSession: Dependencies.Session,
        cropPixels: IntArray,
        w: Int,
        h: Int,
    ): ByteArray {
        val shortSide = max(1, min(w, h))
        val longSide = max(w, h)
        if (longSide / shortSide.toFloat() <= DistillMaskPostProcess.SPLIT_ASPECT) {
            return inferSingle(activeSession, cropPixels, w, h)
        }

        val tileLen = min(longSide, max(64, shortSide * 4))
        val overlap = max(16, tileLen / 4)
        val out = ByteArray(w * h)
        if (w >= h) {
            for ((x0, x1) in DistillMaskPostProcess.tileSpans(w, tileLen, overlap)) {
                val tw = x1 - x0
                val sub = IntArray(tw * h)
                for (y in 0 until h) {
                    cropPixels.copyInto(sub, y * tw, y * w + x0, y * w + x1)
                }
                val subMask = inferSingle(activeSession, sub, tw, h)
                for (y in 0 until h) {
                    val srcRow = y * tw
                    val dstRow = y * w + x0
                    for (x in 0 until tw) {
                        if (subMask[srcRow + x] != 0.toByte()) out[dstRow + x] = 1
                    }
                }
            }
        } else {
            for ((y0, y1) in DistillMaskPostProcess.tileSpans(h, tileLen, overlap)) {
                val th = y1 - y0
                val sub = cropPixels.copyOfRange(y0 * w, y1 * w)
                val subMask = inferSingle(activeSession, sub, w, th)
                for (i in subMask.indices) {
                    if (subMask[i] != 0.toByte()) out[y0 * w + i] = 1
                }
            }
        }
        return out
    }

    private fun inferSingle(
        activeSession: Dependencies.Session,
        pixels: IntArray,
        w: Int,
        h: Int,
    ): ByteArray {
        val prepared = DistillMaskPostProcess.prepareLetterbox(pixels, w, h)
        inputBuffer.clear()
        inputBuffer.put(prepared.nchwBytes)
        inputBuffer.rewind()
        val probs = activeSession.run(inputBuffer)
        return DistillMaskPostProcess.unletterboxMask(probs, w, h, prepared)
    }

    @Synchronized
    override fun close() {
        session?.let { runCatching { it.close() } }
        session = null
        initialized = false
    }

    internal class Dependencies(
        val resolveModel: () -> File,
        val openSession: (File) -> Session,
    ) {
        internal interface Session : AutoCloseable {
            fun run(nchwUint8Input: ByteBuffer): FloatArray
        }

        internal companion object {
            fun from(context: Context): Dependencies {
                val store = OnnxModelStore(context)
                return Dependencies(
                    resolveModel = { store.ensureDistillTextMask() },
                    openSession = { file -> OrtDistillSession.open(file) },
                )
            }
        }
    }

    private class OrtDistillSession(
        private val session: OrtSession,
        private val inputName: String,
        private val outputName: String,
    ) : Dependencies.Session {

        override fun run(nchwUint8Input: ByteBuffer): FloatArray {
            val shape = longArrayOf(
                1L,
                3L,
                DistillMaskPostProcess.INPUT_SIZE.toLong(),
                DistillMaskPostProcess.INPUT_SIZE.toLong(),
            )
            val tensor = OnnxTensor.createTensor(
                OnnxRuntimeProvider.environment,
                nchwUint8Input,
                shape,
                OnnxJavaType.UINT8,
            )
            return try {
                session.run(mapOf(inputName to tensor)).use { result ->
                    val outTensor = result[outputName].orElse(result[0]) as OnnxTensor
                    val buf = outTensor.floatBuffer
                    FloatArray(DistillMaskPostProcess.INPUT_SIZE * DistillMaskPostProcess.INPUT_SIZE).also { dst ->
                        buf.rewind()
                        buf.get(dst)
                    }
                }
            } finally {
                tensor.close()
            }
        }

        override fun close() {
            session.close()
        }

        companion object {
            fun open(modelFile: File): OrtDistillSession {
                val session = OnnxRuntimeProvider.createSessionWithFallback(
                    modelPath = modelFile.absolutePath,
                    useAccelerator = false,
                    useXnnpack = true,
                    disableIntraOpSpinning = true,
                )
                val inputName = session.inputNames.firstOrNull() ?: "image"
                val outputName = session.outputNames.firstOrNull() ?: "mask"
                return OrtDistillSession(session, inputName, outputName)
            }
        }
    }

    private companion object {
        const val MAX_FALLBACK_BOX_DIM = 300
    }
}
