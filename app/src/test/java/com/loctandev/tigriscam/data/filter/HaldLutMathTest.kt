package com.loctandev.tigriscam.data.filter

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HaldLutMathTest {
    @Test
    fun pixelIndex_originAndMaxCorner_returnsExpectedLinearIndices() {
        assertEquals(0, HaldLutMath.pixelIndex(0, 0))
        assertEquals(511, HaldLutMath.pixelIndex(511, 0))
        assertEquals(512, HaldLutMath.pixelIndex(0, 1))
        assertEquals(262_143, HaldLutMath.pixelIndex(511, 511))
    }

    @Test
    fun rgbIndicesForPixel_originAndMaxCorner_returnsExpectedCubeCoords() {
        assertEquals(
            HaldLutMath.HaldRgbIndex(0, 0, 0),
            HaldLutMath.rgbIndicesForPixel(0, 0)
        )
        assertEquals(
            HaldLutMath.HaldRgbIndex(63, 63, 63),
            HaldLutMath.rgbIndicesForPixel(511, 511)
        )
    }

    @Test
    fun rgbIndicesForPixel_primaryAxesAndStrides_matchesHald8Layout() {
        // index = 63 -> r = 63, g = 0, b = 0
        assertEquals(
            HaldLutMath.HaldRgbIndex(63, 0, 0),
            HaldLutMath.rgbIndicesForPixel(63, 0)
        )
        // index = 64 -> r = 0, g = 1, b = 0
        assertEquals(
            HaldLutMath.HaldRgbIndex(0, 1, 0),
            HaldLutMath.rgbIndicesForPixel(64, 0)
        )
        // y = 8, x = 0 -> index = 4096 -> r = 0, g = 0, b = 1
        assertEquals(
            HaldLutMath.HaldRgbIndex(0, 0, 1),
            HaldLutMath.rgbIndicesForPixel(0, 8)
        )
    }

    @Test
    fun pixelIndexForRgb_roundTripCoordinates_matchesLinearPixelIndex() {
        val samplePixels =
            listOf(
                0 to 0,
                63 to 0,
                64 to 0,
                0 to 8,
                257 to 193,
                511 to 511
            )
        for ((x, y) in samplePixels) {
            val rgb = HaldLutMath.rgbIndicesForPixel(x, y)
            assertEquals(
                HaldLutMath.pixelIndex(x, y),
                HaldLutMath.pixelIndexForRgb(rgb.r, rgb.g, rgb.b)
            )
        }
    }

    @Test
    fun quantizeChannel_endpointsAndThirds_scalesExactZeroTo255() {
        assertEquals(0, HaldLutMath.quantizeChannel(0))
        assertEquals(4, HaldLutMath.quantizeChannel(1))
        assertEquals(85, HaldLutMath.quantizeChannel(21))
        assertEquals(170, HaldLutMath.quantizeChannel(42))
        assertEquals(255, HaldLutMath.quantizeChannel(63))
    }

    @Test
    fun validateDimensions_validAndInvalidSizes_returnsExpectedResult() {
        assertTrue(HaldLutMath.validateDimensions(512, 512))
        assertFalse(HaldLutMath.validateDimensions(256, 256))
        assertFalse(HaldLutMath.validateDimensions(512, 256))
        assertFalse(HaldLutMath.validateDimensions(0, 512))
    }
}
