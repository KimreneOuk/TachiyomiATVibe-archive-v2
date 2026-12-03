package eu.kanade.translation.engines.inpainting.aot

import android.graphics.Bitmap
import eu.kanade.translation.engines.inpainting.FreeTextRoute
import eu.kanade.translation.engines.inpainting.InpaintBoxGeometry
import eu.kanade.translation.engines.inpainting.InpaintPixelOps
import eu.kanade.translation.engines.inpainting.InpaintingMode
import eu.kanade.translation.engines.inpainting.RegionBackend
import eu.kanade.translation.engines.inpainting.RegionDispatch
import eu.kanade.translation.engines.inpainting.aot.NeuralInpaintingCoordinator.Companion.REPORT_AOT_CONTEXT
import eu.kanade.translation.engines.inpainting.aot.NeuralInpaintingCoordinator.Companion.REPORT_FREE_TEXT_DILATE
import eu.kanade.translation.engines.inpainting.aot.NeuralInpaintingCoordinator.Companion.REPORT_FREE_TEXT_FEATHER
import eu.kanade.translation.engines.inpainting.aot.NeuralInpaintingCoordinator.Companion.REPORT_FREE_TEXT_PAD
import eu.kanade.translation.engines.inpainting.aot.NeuralInpaintingCoordinator.Companion.REPORT_INPAINT_CONTEXT
import eu.kanade.translation.engines.inpainting.bubble.BubbleMaskBuilder
import eu.kanade.translation.engines.inpainting.opencv.OpenCvInpaintEngine
import eu.kanade.translation.engines.inpainting.resolveDispatch
import eu.kanade.translation.engines.inpainting.resolveFreeTextRoute
import kotlinx.coroutines.CancellationException
import logcat.LogPriority
import tachiyomi.core.common.util.system.logcat

/**
 * Region routing stage: bubble vs free-text split, Distill stroke/halo
 * masking, and the free-text execution routes (delegate / ONNX / classical).
 */

internal fun NeuralInpaintingCoordinator.runInpaintRegions(
    image: Bitmap,
    boxes: List<IntArray>,
    labels: List<Int>? = null,
    dispatch: RegionDispatch = InpaintingMode.QUALITY.resolveDispatch(neuralAvailable = true),
    blocks: List<eu.kanade.translation.model.TranslationBlock>? = null,
): Bitmap {
    lastRunDegraded = false
    lastBubbleRoute = null
    if (boxes.isEmpty()) return image.copy(Bitmap.Config.ARGB_8888, true)
    val fixedSess = fixedSession
    val dynamicSess = dynamicSession
    var result = image.copy(Bitmap.Config.ARGB_8888, true)

    val bubbleBoxes = mutableListOf<IntArray>()
    val textBoxes = mutableListOf<IntArray>()
    val textLabels = mutableListOf<Int>()

    if (labels != null && labels.size == boxes.size) {
        for (i in boxes.indices) {
            val lbl = labels[i]
            if (lbl == 0) {
                bubbleBoxes.add(boxes[i])
            } else {
                textBoxes.add(boxes[i])
                textLabels.add(lbl)
            }
        }
    } else {
        for (box in boxes) {
            textBoxes.add(box)
            textLabels.add(2)
        }
    }

    val bubbleTextBoxes = mutableListOf<IntArray>()
    val freeTextDetectorBoxes = mutableListOf<IntArray>()

    for (i in textBoxes.indices) {
        val box = textBoxes[i]
        val lbl = textLabels[i]
        val parent = InpaintBoxGeometry.findParentBubble(box, bubbleBoxes)
        if (parent != null || InpaintBoxGeometry.overlapsAnyBubble(box, bubbleBoxes)) {
            bubbleTextBoxes.add(box)
        } else if (lbl == 2) {
            freeTextDetectorBoxes.add(box)
        } else {
            bubbleTextBoxes.add(box)
        }
    }

    val distilledMask = if (freeTextDetectorBoxes.isNotEmpty()) {
        freeTextMaskProvider?.invoke(result, freeTextDetectorBoxes)
    } else {
        null
    }
    val effectiveFreeTextMask = distilledMask
        ?: if (freeTextDetectorBoxes.isNotEmpty()) {
            buildFallbackFreeTextMask(freeTextDetectorBoxes, result.width, result.height)
        } else {
            null
        }

    logcat(LogPriority.INFO) {
        "[inpaint] pipeline=distill_free_text bubbleText=${bubbleTextBoxes.size} " +
            "freeDets=${freeTextDetectorBoxes.size} distillMask=${distilledMask != null} " +
            "dispatch=$dispatch fixed=${fixedSess != null} qnn=${fixedQnnSession != null} nnapi=${fixedNnapiSession != null} " +
            "dynamic=${dynamicSess != null} model=$neuralModel bubbleDelegate=${bubbleNeuralFill != null} " +
            "freeTextDelegate=${freeTextNeuralFill != null}"
    }

    result = inpaintReportBubbles(result, bubbleTextBoxes, blocks, dispatch)

    val dispatchNeuralFreeText = dispatch.freeText == RegionBackend.NEURAL
    val freeTextRoute = resolveFreeTextRoute(
        dispatchNeural = dispatchNeuralFreeText,
        delegateAvailable = freeTextNeuralFill != null,
        onnxInitialized = isInitialized(),
    )

    activeFreeTextMask = effectiveFreeTextMask
    try {
        if (freeTextRoute == FreeTextRoute.NEURAL_DELEGATE && freeTextDetectorBoxes.isNotEmpty()) {
            val delegate = requireNotNull(freeTextNeuralFill)
            val allBoxes = freeTextDetectorBoxes.distinctBy { "${it[0]},${it[1]},${it[2]},${it[3]}" }
            val filled = try {
                delegate(result, allBoxes)
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                logcat(LogPriority.WARN, e) { "[inpaint] free-text neural delegate failed; classical fallback" }
                null
            }
            if (filled != null) {
                result = filled
                lastAcceptedRoute = "free_text_delegate"
            } else if (effectiveFreeTextMask != null) {
                result = inpaintMaskedFreeTextFast(result, effectiveFreeTextMask, reason = "neural_delegate_failed")
            }
        } else if (freeTextDetectorBoxes.isNotEmpty()) {
            when (freeTextRoute) {
                FreeTextRoute.NEURAL_ONNX -> {
                    val freeTextGroups = InpaintBoxGeometry.clusterFreeTextGroups(
                        freeTextDetectorBoxes.map { listOf(it.copyOf()) },
                        REPORT_AOT_CONTEXT,
                    )
                    for (group in freeTextGroups) {
                        if (group.isNotEmpty()) result = inpaintReportFreeTextNeural(result, group)
                    }
                }
                FreeTextRoute.CLASSICAL -> if (effectiveFreeTextMask != null) {
                    result = inpaintMaskedFreeTextFast(
                        result,
                        effectiveFreeTextMask,
                        reason = if (!dispatchNeuralFreeText) "fast_mode" else "no_neural_session",
                    )
                }
                else -> Unit
            }
        }
    } finally {
        activeFreeTextMask = null
    }

    return result
}

private fun buildFallbackFreeTextMask(
    detectorBoxes: List<IntArray>,
    width: Int,
    height: Int,
): ByteArray? {
    val realistic = detectorBoxes.filter { det ->
        if (det.size < 4) return@filter false
        val detW = det[2] - det[0]
        val detH = det[3] - det[1]
        detW in 1..300 && detH in 1..300 &&
            (detW.toLong() * detH <= (width.toLong() * height * 0.04).toLong())
    }
    if (realistic.isEmpty()) return null
    val mask = BubbleMaskBuilder.buildFixedPillMask(
        realistic,
        width,
        height,
        REPORT_FREE_TEXT_PAD,
        REPORT_FREE_TEXT_DILATE,
    )
    return mask.takeIf { m -> m.any { it != 0.toByte() } }
}

internal fun NeuralInpaintingCoordinator.inpaintMaskedFreeTextFast(
    image: Bitmap,
    pageMask: ByteArray,
    reason: String = "neural_exhausted",
): Bitmap {
    val w = image.width
    val h = image.height
    if (w <= 0 || h <= 0 || pageMask.none { it != 0.toByte() }) return image
    val clusters = InpaintBoxGeometry.componentClusters(pageMask, w, h, gap = REPORT_INPAINT_CONTEXT)
    for (cluster in clusters) {
        val bx1 = (cluster[0] - REPORT_INPAINT_CONTEXT).coerceIn(0, w)
        val by1 = (cluster[1] - REPORT_INPAINT_CONTEXT).coerceIn(0, h)
        val bx2 = (cluster[2] + REPORT_INPAINT_CONTEXT).coerceIn(0, w)
        val by2 = (cluster[3] + REPORT_INPAINT_CONTEXT).coerceIn(0, h)
        val cropW = bx2 - bx1
        val cropH = by2 - by1
        if (cropW <= 0 || cropH <= 0) continue

        val localMask = ByteArray(cropW * cropH)
        for (y in 0 until cropH) {
            pageMask.copyInto(localMask, y * cropW, (by1 + y) * w + bx1, (by1 + y) * w + bx2)
        }
        if (localMask.none { it != 0.toByte() }) continue

        val original = IntArray(cropW * cropH)
        image.getPixels(original, 0, cropW, bx1, by1, cropW, cropH)
        val work = original.copyOf()
        val classicalBackend = OpenCvInpaintEngine.inpaintPixelsWithBackend(work, localMask, cropW, cropH)
        if (reason != "fast_mode" || classicalBackend == OpenCvInpaintEngine.Backend.PUSH_PULL_EMERGENCY) {
            lastRunDegraded = true
        }
        val alpha = BubbleMaskBuilder.featherAlphaField(localMask, cropW, cropH, REPORT_FREE_TEXT_FEATHER)
        InpaintPixelOps.compositeInto(original, work, alpha, work)
        image.setPixels(work, 0, cropW, bx1, by1, cropW, cropH)
        logcat(LogPriority.INFO) {
            "[inpaint] route=${classicalBackend.routeLabel} reason=$reason crop=${cropW}x$cropH"
        }
    }
    return image
}

internal fun NeuralInpaintingCoordinator.inpaintReportFreeTextNeural(image: Bitmap, boxes: List<IntArray>): Bitmap {
    val crop = InpaintBoxGeometry.centeredReportCrop(boxes, image.width, image.height, REPORT_AOT_CONTEXT)
        ?: return image
    val side = crop[2] - crop[0]
    if (side <= 0 || crop[3] - crop[1] != side) return image
    val pageMask = activeFreeTextMask
    val maskBytes = if (pageMask != null && pageMask.size == image.width * image.height) {
        ByteArray(side * side).also { local ->
            for (y in 0 until side) {
                pageMask.copyInto(local, y * side, (crop[1] + y) * image.width + crop[0], (crop[1] + y) * image.width + crop[2])
            }
        }
    } else {
        val localBoxes = boxes.mapNotNull { InpaintBoxGeometry.localizeBox(it, crop[0], crop[1], side, side) }
        BubbleMaskBuilder.buildFixedPillMask(localBoxes, side, side, REPORT_FREE_TEXT_PAD, REPORT_FREE_TEXT_DILATE)
    }
    if (maskBytes.none { it != 0.toByte() }) return image

    var memoryFallbackReason: String? = null
    val candidate = neuralFillSquare(
        image = image,
        localMaskBytes = maskBytes,
        crop = crop,
        side = side,
        logTag = "report",
        logExtra = "boxes=${boxes.size}",
        onMemoryRejected = { reason -> memoryFallbackReason = reason },
    )
    if (candidate == null) {
        val fallbackPageMask = pageMask ?: buildFallbackFreeTextMask(boxes, image.width, image.height)
        return if (fallbackPageMask != null) {
            inpaintMaskedFreeTextFast(image, fallbackPageMask, reason = memoryFallbackReason ?: "neural_exhausted")
        } else {
            image
        }
    }
    compositeNeuralTile(image, candidate, maskBytes, crop, side)
    return image
}
