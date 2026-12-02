package com.loctandev.tigriscam.gl

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class HaldCubeLoaderTest {

    @Test
    fun cubeCoordsForPixelIndex_originIndex_returnsBlackZeroZeroZero() {
        val coords = HaldCubeLoader.cubeCoordsForPixelIndex(0)
        assertEquals(Triple(0, 0, 0), coords)
    }

    @Test
    fun cubeCoordsForPixelIndex_maxIndex_returnsWhite63_63_63() {
        val coords = HaldCubeLoader.cubeCoordsForPixelIndex(HaldCubeLoader.HALD_PIXEL_COUNT - 1)
        assertEquals(Triple(63, 63, 63), coords)
    }

    @Test
    fun cubeCoordsForPixelIndex_primaryAxes_matchStrides1And64And4096() {
        // Pure red max at index = 63 (x=63, y=0)
        assertEquals(Triple(63, 0, 0), HaldCubeLoader.cubeCoordsForPixelIndex(63))

        // Pure green max at index = 63 * 64 = 4032 (y=7, x=448)
        val greenIndex = 63 * 64
        assertEquals(HaldCubeLoader.pixelIndexForBitmapCoords(448, 7), greenIndex)
        assertEquals(Triple(0, 63, 0), HaldCubeLoader.cubeCoordsForPixelIndex(greenIndex))

        // Pure blue max at index = 63 * 4096 = 258048 (y=504, x=0)
        val blueIndex = 63 * 4096
        assertEquals(HaldCubeLoader.pixelIndexForBitmapCoords(0, 504), blueIndex)
        assertEquals(Triple(0, 0, 63), HaldCubeLoader.cubeCoordsForPixelIndex(blueIndex))
    }

    @Test
    fun cubeIndex_roundTripsAllHald8Coordinates_matchesRowMajorPixelIndex() {
        for (y in 0 until HaldCubeLoader.HALD_IMAGE_SIZE step 7) {
            for (x in 0 until HaldCubeLoader.HALD_IMAGE_SIZE step 11) {
                val pixelIndex = HaldCubeLoader.pixelIndexForBitmapCoords(x, y)
                val (r, g, b) = HaldCubeLoader.cubeCoordsForPixelIndex(pixelIndex)
                assertEquals(pixelIndex, HaldCubeLoader.cubeIndex(r, g, b))
            }
        }
    }

    @Test
    fun packArgbPixelsToRgbaBytes_identityHald8_placesRgbaBytesAtExactCubeOffsets() {
        val pixels = IntArray(HaldCubeLoader.HALD_PIXEL_COUNT) { index ->
            val (r, g, b) = HaldCubeLoader.cubeCoordsForPixelIndex(index)
            val r8 = (r * 255) / 63
            val g8 = (g * 255) / 63
            val b8 = (b * 255) / 63
            (0xAA shl 24) or (r8 shl 16) or (g8 shl 8) or b8
        }

        val rgbaBytes = HaldCubeLoader.packArgbPixelsToRgbaBytes(pixels)
        assertEquals(HaldCubeLoader.CUBE_RGBA_BYTE_COUNT, rgbaBytes.size)

        // Black (0, 0, 0) -> offset 0
        assertRgbaAt(rgbaBytes, texelIndex = 0, r = 0, g = 0, b = 0)

        // Pure Red (63, 0, 0) -> offset 63 * 4
        assertRgbaAt(rgbaBytes, texelIndex = 63, r = 255, g = 0, b = 0)

        // Pure Green (0, 63, 0) -> offset (63 * 64) * 4
        assertRgbaAt(rgbaBytes, texelIndex = 63 * 64, r = 0, g = 255, b = 0)

        // Pure Blue (0, 0, 63) -> offset (63 * 4096) * 4
        assertRgbaAt(rgbaBytes, texelIndex = 63 * 4096, r = 0, g = 0, b = 255)

        // Arbitrary point (r=17, g=42, b=9)
        val arbitraryTexel = HaldCubeLoader.cubeIndex(17, 42, 9)
        assertRgbaAt(
            rgbaBytes,
            texelIndex = arbitraryTexel,
            r = (17 * 255) / 63,
            g = (42 * 255) / 63,
            b = (9 * 255) / 63
        )

        // White (63, 63, 63) -> last texel
        assertRgbaAt(
            rgbaBytes,
            texelIndex = HaldCubeLoader.HALD_PIXEL_COUNT - 1,
            r = 255,
            g = 255,
            b = 255
        )
    }

    @Test
    fun packArgbPixelsToRgbaBytes_wrongInputSize_throwsIllegalArgumentException() {
        assertThrows(IllegalArgumentException::class.java) {
            HaldCubeLoader.packArgbPixelsToRgbaBytes(IntArray(100))
        }
    }

    private fun assertRgbaAt(rgbaBytes: ByteArray, texelIndex: Int, r: Int, g: Int, b: Int) {
        val offset = texelIndex * 4
        assertEquals(r, rgbaBytes[offset].toInt() and 0xFF)
        assertEquals(g, rgbaBytes[offset + 1].toInt() and 0xFF)
        assertEquals(b, rgbaBytes[offset + 2].toInt() and 0xFF)
        assertEquals(255, rgbaBytes[offset + 3].toInt() and 0xFF)
    }
}
