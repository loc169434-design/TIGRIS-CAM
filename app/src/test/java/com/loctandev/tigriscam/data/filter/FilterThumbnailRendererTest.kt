package com.loctandev.tigriscam.data.filter

import kotlin.math.roundToInt
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class FilterThumbnailRendererTest {
    private val renderer = FilterThumbnailRenderer()

    @Test
    fun applyHaldLut_identityLut_returnsUnchangedPixels() {
        val identityHald = buildIdentityHaldPixels()
        val samplePixels =
            intArrayOf(
                argb(255, 0, 0, 0),
                argb(255, 255, 255, 255),
                argb(255, 255, 0, 0),
                argb(255, 0, 255, 0),
                argb(255, 0, 0, 255),
                argb(180, 123, 45, 210),
                argb(64, 17, 200, 99),
                argb(0, 212, 175, 55)
            )

        val rendered = renderer.applyHaldLut(samplePixels, identityHald)

        assertArrayEquals(samplePixels, rendered)
    }

    @Test
    fun applyHaldLut_grayscaleLut_outputsGrayPixels() {
        val grayscaleHald = buildGrayscaleHaldPixels()
        val samplePixels =
            intArrayOf(
                argb(255, 220, 40, 20),
                argb(255, 35, 190, 60),
                argb(255, 25, 70, 230),
                argb(128, 212, 175, 55),
                argb(255, 0, 0, 0),
                argb(255, 255, 255, 255)
            )

        val rendered = renderer.applyHaldLut(samplePixels, grayscaleHald)

        for (i in rendered.indices) {
            val inputAlpha = (samplePixels[i] ushr 24) and 0xFF
            val outPixel = rendered[i]
            val outAlpha = (outPixel ushr 24) and 0xFF
            val outR = (outPixel ushr 16) and 0xFF
            val outG = (outPixel ushr 8) and 0xFF
            val outB = outPixel and 0xFF

            assertEquals(inputAlpha, outAlpha)
            assertEquals(outR, outG)
            assertEquals(outG, outB)
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun applyHaldLut_invalidHaldSize_throwsIllegalArgumentException() {
        val samplePixels = intArrayOf(argb(255, 100, 150, 200))
        val invalidHald = IntArray(64)

        renderer.applyHaldLut(samplePixels, invalidHald)
    }

    private fun buildIdentityHaldPixels(): IntArray =
        IntArray(HaldLutMath.HALD_PIXEL_COUNT) { index ->
            val x = index % HaldLutMath.HALD_IMAGE_DIMENSION
            val y = index / HaldLutMath.HALD_IMAGE_DIMENSION
            val coords = HaldLutMath.rgbIndicesForPixel(x, y)
            val r = HaldLutMath.quantizeChannel(coords.r)
            val g = HaldLutMath.quantizeChannel(coords.g)
            val b = HaldLutMath.quantizeChannel(coords.b)
            argb(255, r, g, b)
        }

    private fun buildGrayscaleHaldPixels(): IntArray =
        IntArray(HaldLutMath.HALD_PIXEL_COUNT) { index ->
            val x = index % HaldLutMath.HALD_IMAGE_DIMENSION
            val y = index / HaldLutMath.HALD_IMAGE_DIMENSION
            val coords = HaldLutMath.rgbIndicesForPixel(x, y)
            val r = HaldLutMath.quantizeChannel(coords.r)
            val g = HaldLutMath.quantizeChannel(coords.g)
            val b = HaldLutMath.quantizeChannel(coords.b)
            val luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).roundToInt().coerceIn(0, 255)
            argb(255, luma, luma, luma)
        }

    private fun argb(a: Int, r: Int, g: Int, b: Int): Int =
        ((a and 0xFF) shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)
}
