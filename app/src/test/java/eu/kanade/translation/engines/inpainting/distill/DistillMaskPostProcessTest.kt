package eu.kanade.translation.engines.inpainting.distill

import io.kotest.matchers.collections.shouldHaveSize
import io.kotest.matchers.ints.shouldBeGreaterThanOrEqual
import io.kotest.matchers.shouldBe
import org.junit.jupiter.api.Test

class DistillMaskPostProcessTest {

    @Test
    fun `expandWhiteHalo absorbs bounded white halo on screentone without leaking`() {
        val w = 96
        val h = 96
        val black = 0xFF000000.toInt()
        val white = 0xFFFFFFFF.toInt()
        val darkGlyph = 0xFF0A0A0A.toInt()

        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            when {
                x in 32 until 64 && y in 32 until 64 -> darkGlyph
                x in 24 until 72 && y in 24 until 72 -> white
                (x + y) % 2 == 0 -> white
                else -> black
            }
        }
        val seed = ByteArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if (x in 33 until 63 && y in 33 until 63) 1 else 0
        }

        val expanded = DistillMaskPostProcess.expandWhiteHalo(pixels, seed, w, h, maxHaloPx = 12, whiteLuma = 205)
        expanded[26 * w + 26] shouldBe 1.toByte()
        expanded[10 * w + 10] shouldBe 0.toByte()
    }

    @Test
    fun `expandWhiteHalo skips plain white speech bubbles cleanly`() {
        val w = 128
        val h = 128
        val white = 0xFFFFFFFF.toInt()
        val darkInk = 0xFF101010.toInt()

        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if (x in 56 until 72 && y in 52 until 76) darkInk else white
        }
        val seed = ByteArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if (x in 56 until 72 && y in 52 until 76) 1 else 0
        }

        val result = DistillMaskPostProcess.expandWhiteHalo(pixels, seed, w, h, maxHaloPx = 12, whiteLuma = 205)
        result.contentEquals(seed) shouldBe true
    }

    @Test
    fun `letterbox and unletterbox roundtrip preserves geometry on small crops`() {
        val w = 18
        val h = 14
        val pixels = IntArray(w * h) { 0xFF202020.toInt() }
        val layout = DistillMaskPostProcess.prepareLetterbox(pixels, w, h)
        layout.paddedWidth shouldBeGreaterThanOrEqual DistillMaskPostProcess.MIN_SHORT_SIDE
        layout.paddedHeight shouldBeGreaterThanOrEqual DistillMaskPostProcess.MIN_SHORT_SIDE

        val probs = FloatArray(DistillMaskPostProcess.INPUT_SIZE * DistillMaskPostProcess.INPUT_SIZE)
        // Mark center region inside 256x256 canvas as positive.
        for (dy in 2 until layout.resizedHeight - 2) {
            for (dx in 2 until layout.resizedWidth - 2) {
                probs[(layout.top + dy) * DistillMaskPostProcess.INPUT_SIZE + layout.left + dx] = 0.9f
            }
        }
        val restored = DistillMaskPostProcess.unletterboxMask(probs, w, h, layout)
        restored.size shouldBe w * h
        restored[7 * w + 9] shouldBe 1.toByte()
    }

    @Test
    fun `tileSpans covers extreme aspect ratio strips seamlessly`() {
        val spans = DistillMaskPostProcess.tileSpans(total = 320, tileLen = 128, overlap = 32)
        spans shouldHaveSize 3
        spans shouldBe listOf(0 to 128, 96 to 224, 192 to 320)
    }
}
