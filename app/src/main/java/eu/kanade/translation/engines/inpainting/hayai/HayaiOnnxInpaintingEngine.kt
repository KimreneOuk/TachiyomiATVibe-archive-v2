package eu.kanade.translation.engines.inpainting.hayai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import eu.kanade.translation.engines.inpainting.InpaintPadOps
import eu.kanade.translation.engines.inpainting.MaskClusterProcessor
import eu.kanade.translation.engines.inpainting.PushPullGradient
import eu.kanade.translation.engines.runtime.onnx.OnnxModelStore
import eu.kanade.translation.engines.runtime.onnx.OnnxRuntimeProvider
import eu.kanade.translation.util.isFatal
import logcat.LogPriority
import tachiyomi.core.common.util.system.logcat
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.roundToInt

/**
 * CPU ONNX Runtime execution engine for `JustANormalTinkerer/hayai-inpaint-nano`
 * (`hayai_inpaint_nano_512.onnx`, static `[1,3,512,512]` `[0,1]` unmasked RGB +
 * `[1,1,512,512]` `{0,1}` mask -> `rgb_comp`).
 */
class HayaiOnnxInpaintingEngine internal constructor(
    private val deps: Dependencies,
) : AutoCloseable {

    constructor(context: Context) : this(Dependencies.from(context))

    private var session: Dependencies.Session? = null
    private var initialized = false

    private val imgBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(3 * MODEL_PIXELS * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
    private val maskBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(MODEL_PIXELS * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()

    private val paddedSourcePixels = IntArray(MODEL_PIXELS)
    private val paddedMaskPixels = IntArray(MODEL_PIXELS)

    @Synchronized
    fun isAvailable(): Boolean {
        if (initialized) return session != null
        initialized = true
        return try {
            val modelFile = deps.resolveModel()
            if (!modelFile.isFile || modelFile.length() == 0L) {
                logcat(LogPriority.WARN) { "[HayaiInpaint] model missing at ${modelFile.absolutePath}" }
                return false
            }
            session = deps.openSession(modelFile)
            logcat(LogPriority.INFO) { "[HayaiInpaint] CPU ORT initialized: ${modelFile.name}" }
            true
        } catch (failure: Throwable) {
            if (failure.isFatal()) throw failure
            logcat(LogPriority.WARN, failure) { "[HayaiInpaint] initialization failed" }
            close()
            false
        }
    }

    /**
     * Inpaints an arbitrary full-page binary [pageMask] (`0`/`1`) on [image] via
     * [MaskClusterProcessor.runMaskedPageInpainting], mutating and returning [image].
     */
    @Synchronized
    fun inpaintMaskedPage(
        image: Bitmap,
        pageMask: ByteArray,
        skipWhiteBubbles: Boolean = true,
    ): Bitmap? {
        if (!isAvailable()) return null
        val activeSession = session ?: return null
        val pageW = image.width
        val pageH = image.height
        val n = pageW * pageH
        if (pageW <= 0 || pageH <= 0 || pageMask.size < n) return image
        if (pageMask.none { it != 0.toByte() }) return image

        val pixels = IntArray(n)
        image.getPixels(pixels, 0, pageW, 0, 0, pageW, pageH)
        val stats = MaskClusterProcessor.runMaskedPageInpainting(
            workPixels = pixels,
            pageMask = pageMask,
            width = pageW,
            height = pageH,
            skipWhiteBubbles = skipWhiteBubbles,
            bwSnap = true,
            cropSize = MODEL_INPUT_SIZE,
            minContext = MIN_CONTEXT,
        ) { cropPixels, cropCtxMask, _ ->
            runModelSquare(activeSession, cropPixels, cropCtxMask)
        } ?: return null

        image.setPixels(pixels, 0, pageW, 0, 0, pageW, pageH)
        logcat(LogPriority.INFO) {
            "[HayaiInpaint] page=${pageW}x$pageH skippedWhite=${stats.skippedWhiteCount} " +
                "rois=${stats.roiCount} bw=${stats.monochrome}"
        }
        return image
    }

    /** Inpaints one square tile (`side <= 512`) for `QUALITY` speech bubbles. */
    @Synchronized
    fun inpaintMaskedSquare(
        image: Bitmap,
        localMask: ByteArray,
        crop: IntArray,
        side: Int,
    ): IntArray? {
        if (side !in 1..MODEL_INPUT_SIZE) return null
        if (localMask.size != side * side) return null
        if (crop.size < 4 || crop[2] - crop[0] != side || crop[3] - crop[1] != side) return null
        if (crop[0] < 0 || crop[1] < 0) return null
        if (!isAvailable()) return null
        val activeSession = session ?: return null

        val sourceSquare = IntArray(side * side)
        image.getPixels(sourceSquare, 0, side, crop[0], crop[1], side, side)
        val isMono = MaskClusterProcessor.isMonochromePage(sourceSquare)

        val rawOut = if (side == MODEL_INPUT_SIZE) {
            runModelSquare(activeSession, sourceSquare, localMask)
        } else {
            val bg = PushPullGradient.localRingMedian(sourceSquare, side, side, localMask, PushPullGradient.DEFAULT_RING)
            val localMaskPixels = IntArray(side * side) { i -> if (localMask[i] != 0.toByte()) 0xFFFFFFFF.toInt() else 0 }
            InpaintPadOps.padSquareInto(sourceSquare, side, bg, paddedSourcePixels)
            InpaintPadOps.padSquareInto(localMaskPixels, side, 0, paddedMaskPixels)
            val byteMask = ByteArray(MODEL_PIXELS) { i -> if ((paddedMaskPixels[i] and 0xFF) > 127) 1 else 0 }
            val fullOut = runModelSquare(activeSession, paddedSourcePixels, byteMask)
            InpaintPadOps.cropSquare(fullOut, side)
        }
        if (isMono) MaskClusterProcessor.snapMonochrome(rawOut)
        return rawOut
    }

    private fun runModelSquare(
        activeSession: Dependencies.Session,
        rgb512: IntArray,
        mask512: ByteArray,
    ): IntArray {
        imgBuffer.clear()
        maskBuffer.clear()
        val plane = MODEL_PIXELS
        for (i in 0 until plane) {
            val p = rgb512[i]
            imgBuffer.put(i, ((p shr 16) and 0xFF) / 255.0f)
            imgBuffer.put(plane + i, ((p shr 8) and 0xFF) / 255.0f)
            imgBuffer.put(2 * plane + i, (p and 0xFF) / 255.0f)
            maskBuffer.put(i, if (mask512[i] != 0.toByte()) 1.0f else 0.0f)
        }
        imgBuffer.rewind()
        maskBuffer.rewind()

        val nchwOut = activeSession.run(imgBuffer, maskBuffer)
        val outPixels = IntArray(plane)
        for (i in 0 until plane) {
            val r = (nchwOut[i] * 255.0f).roundToInt().coerceIn(0, 255)
            val g = (nchwOut[plane + i] * 255.0f).roundToInt().coerceIn(0, 255)
            val b = (nchwOut[2 * plane + i] * 255.0f).roundToInt().coerceIn(0, 255)
            outPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return outPixels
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
            fun run(imgNchw: FloatBuffer, maskNchw: FloatBuffer): FloatArray
        }

        internal companion object {
            fun from(context: Context): Dependencies {
                val store = OnnxModelStore(context)
                return Dependencies(
                    resolveModel = { store.ensureHayaiInpaintNano() },
                    openSession = { file -> OrtHayaiSession.open(file) },
                )
            }
        }
    }

    private class OrtHayaiSession(
        private val session: OrtSession,
    ) : Dependencies.Session {

        override fun run(imgNchw: FloatBuffer, maskNchw: FloatBuffer): FloatArray {
            val env = OnnxRuntimeProvider.environment
            val imgTensor = OnnxTensor.createTensor(
                env,
                imgNchw,
                longArrayOf(1L, 3L, MODEL_INPUT_SIZE.toLong(), MODEL_INPUT_SIZE.toLong()),
            )
            val maskTensor = OnnxTensor.createTensor(
                env,
                maskNchw,
                longArrayOf(1L, 1L, MODEL_INPUT_SIZE.toLong(), MODEL_INPUT_SIZE.toLong()),
            )
            return try {
                session.run(mapOf("img" to imgTensor, "hole_mask" to maskTensor)).use { result ->
                    val outTensor = result["rgb_comp"].orElse(result[0]) as OnnxTensor
                    val buf = outTensor.floatBuffer
                    FloatArray(3 * MODEL_PIXELS).also { dst ->
                        buf.rewind()
                        buf.get(dst)
                    }
                }
            } finally {
                imgTensor.close()
                maskTensor.close()
            }
        }

        override fun close() {
            session.close()
        }

        companion object {
            fun open(modelFile: File): OrtHayaiSession {
                val session = OnnxRuntimeProvider.createSessionWithFallback(
                    modelPath = modelFile.absolutePath,
                    useAccelerator = false,
                    useXnnpack = true,
                    disableIntraOpSpinning = true,
                )
                return OrtHayaiSession(session)
            }
        }
    }

    private companion object {
        const val MODEL_INPUT_SIZE = 512
        const val MODEL_PIXELS = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE
        const val MIN_CONTEXT = 72
    }
}
