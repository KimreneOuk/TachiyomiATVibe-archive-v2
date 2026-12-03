package eu.kanade.translation.engines.inpainting.hayai

import eu.kanade.translation.engines.inpainting.MaskClusterProcessor
import io.kotest.matchers.shouldBe
import org.junit.jupiter.api.Test

class MaskClusterProcessorTest {

    @Test
    fun `runMaskedPageInpainting skips uniform white components and keeps screentone bit-exact outside mask`() {
        val w = 640
        val h = 640
        val white = 0xFFFFFFFF.toInt()
        val paper = 0xFFF2F2F2.toInt()
        val toneDark = 0xFF555555.toInt()
        val toneLight = 0xFFDDDDDD.toInt()

        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            when {
                x in 60 until 120 && y in 60 until 120 -> white // uniform white bubble area
                x in 300 until 420 && y in 300 until 420 && (x + y) % 2 == 0 -> toneDark
                x in 300 until 420 && y in 300 until 420 -> toneLight
                else -> paper
            }
        }

        val mask = ByteArray(w * h)
        // White component [80..95, 80..95] surrounded by pure white -> should be skipped cleanly.
        for (y in 80 until 95) for (x in 80 until 95) {
            pixels[y * w + x] = 0xFF101010.toInt()
            mask[y * w + x] = 1
        }
        // Screentone component [340..360, 340..360] -> must invoke neural inferSquare once.
        for (y in 340 until 360) for (x in 340 until 360) {
            pixels[y * w + x] = 0xFF101010.toInt()
            mask[y * w + x] = 1
        }
        val original = pixels.copyOf()

        var inferCalls = 0
        val stats = MaskClusterProcessor.runMaskedPageInpainting(
            workPixels = pixels,
            pageMask = mask,
            width = w,
            height = h,
            skipWhiteBubbles = true,
            bwSnap = true,
        ) { _, _, side ->
            inferCalls++
            // Emit slightly green-tinted candidate so bwSnap proves monochrome snapping works.
            IntArray(side * side) { 0xFF909690.toInt() }
        }!!

        stats.skippedWhiteCount shouldBe 1
        stats.roiCount shouldBe 1
        stats.monochrome shouldBe true
        inferCalls shouldBe 1

        // Screentone masked interior became snapped neutral gray (R == G == B).
        val p = pixels[350 * w + 350]
        ((p shr 16) and 0xFF) shouldBe ((p shr 8) and 0xFF)
        (p and 0xFF) shouldBe ((p shr 8) and 0xFF)

        // Every pixel outside mask stays 100% bit-exact.
        for (i in mask.indices) {
            if (mask[i] == 0.toByte()) {
                pixels[i] shouldBe original[i]
            }
        }
    }
}
