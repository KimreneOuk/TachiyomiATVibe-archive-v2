package eu.kanade.translation.engines.inpainting.aot

import android.graphics.Bitmap
import eu.kanade.translation.engines.inpainting.RegionBackend
import eu.kanade.translation.engines.inpainting.RegionDispatch
import io.kotest.matchers.shouldBe
import io.kotest.matchers.shouldNotBe
import io.mockk.every
import io.mockk.just
import io.mockk.mockk
import io.mockk.runs
import org.junit.jupiter.api.Test
import tachiyomi.domain.translation.NeuralInpaintModel

class NeuralInpaintingCoordinatorFreeTextTest {

    @Test
    fun `freeTextMaskProvider supplies activeFreeTextMask to neural delegate and clears afterwards`() {
        val w = 32
        val h = 32
        val bitmap = mockk<Bitmap>(relaxed = true) {
            every { width } returns w
            every { height } returns h
            every { copy(any(), any()) } answers { this@mockk }
            every { getPixels(any(), any(), any(), any(), any(), any(), any()) } just runs
            every { setPixels(any(), any(), any(), any(), any(), any(), any()) } just runs
        }

        val expectedMask = ByteArray(w * h).also { it[10 * w + 10] = 1 }
        var seenProviderBoxes: List<IntArray>? = null
        var seenMaskInsideDelegate: ByteArray? = null

        val coordinator = NeuralInpaintingCoordinator(neuralModel = NeuralInpaintModel.HAYAI_NANO)
        coordinator.freeTextMaskProvider = { _, boxes ->
            seenProviderBoxes = boxes
            expectedMask
        }
        coordinator.freeTextNeuralFill = { img, _ ->
            seenMaskInsideDelegate = coordinator.activeFreeTextMask
            img
        }

        coordinator.inpaintRegions(
            image = bitmap,
            boxes = listOf(intArrayOf(4, 4, 20, 20)),
            labels = listOf(2),
            dispatch = RegionDispatch(RegionBackend.SMOOTH_DIFFUSION, RegionBackend.NEURAL),
        )

        seenProviderBoxes?.size shouldBe 1
        seenMaskInsideDelegate shouldBe expectedMask
        coordinator.activeFreeTextMask shouldBe null
        coordinator.lastAcceptedRoute shouldBe "free_text_delegate"
    }

    @Test
    fun `missing freeTextMaskProvider falls back to detector box mask inside activeFreeTextMask`() {
        val w = 200
        val h = 200
        val bitmap = mockk<Bitmap>(relaxed = true) {
            every { width } returns w
            every { height } returns h
            every { copy(any(), any()) } answers { this@mockk }
        }

        var capturedMask: ByteArray? = null
        val coordinator = NeuralInpaintingCoordinator(neuralModel = NeuralInpaintModel.LAMA_LITERT_GPU)
        coordinator.freeTextMaskProvider = { _, _ -> null }
        coordinator.freeTextNeuralFill = { img, _ ->
            capturedMask = coordinator.activeFreeTextMask?.copyOf()
            img
        }

        coordinator.inpaintRegions(
            image = bitmap,
            boxes = listOf(intArrayOf(20, 20, 40, 40)),
            labels = listOf(2),
            dispatch = RegionDispatch(RegionBackend.SMOOTH_DIFFUSION, RegionBackend.NEURAL),
        )

        capturedMask shouldNotBe null
        capturedMask!![30 * w + 30] shouldBe 1.toByte()
        coordinator.activeFreeTextMask shouldBe null
    }
}
