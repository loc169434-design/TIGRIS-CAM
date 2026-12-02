package com.loctandev.tigriscam.data.filter

import kotlin.math.roundToInt

/**
 * Pure JVM coordinate math for standard Hald level 8 (512x512 = 64x64x64) 3D-LUT images.
 */
object HaldLutMath {
    const val CUBE_SIZE = 64
    const val HALD_IMAGE_DIMENSION = 512
    const val HALD_PIXEL_COUNT = HALD_IMAGE_DIMENSION * HALD_IMAGE_DIMENSION
    const val BLUE_SLICE_STRIDE = CUBE_SIZE * CUBE_SIZE
    const val MAX_CHANNEL_VALUE = 255

    /** Discrete 3D cube coordinates in [0, 63]. */
    data class HaldRgbIndex(val r: Int, val g: Int, val b: Int)

    /** Returns the row-major linear pixel index for ([x], [y]) in a 512x512 Hald8 image. */
    fun pixelIndex(x: Int, y: Int): Int {
        require(x in 0 until HALD_IMAGE_DIMENSION) { "x out of Hald8 bounds: $x" }
        require(y in 0 until HALD_IMAGE_DIMENSION) { "y out of Hald8 bounds: $y" }
        return y * HALD_IMAGE_DIMENSION + x
    }

    /** Computes the Hald8 (r, g, b) cube indices in [0, 63] for pixel ([x], [y]). */
    fun rgbIndicesForPixel(x: Int, y: Int): HaldRgbIndex {
        val index = pixelIndex(x, y)
        val r = index % CUBE_SIZE
        val g = (index / CUBE_SIZE) % CUBE_SIZE
        val b = index / BLUE_SLICE_STRIDE
        return HaldRgbIndex(r = r, g = g, b = b)
    }

    /** Returns the row-major pixel index corresponding to discrete cube coordinates ([r], [g], [b]). */
    fun pixelIndexForRgb(r: Int, g: Int, b: Int): Int {
        require(r in 0 until CUBE_SIZE) { "r out of cube bounds: $r" }
        require(g in 0 until CUBE_SIZE) { "g out of cube bounds: $g" }
        require(b in 0 until CUBE_SIZE) { "b out of cube bounds: $b" }
        return b * BLUE_SLICE_STRIDE + g * CUBE_SIZE + r
    }

    /** Scales a cube coordinate in [0, 63] to an 8-bit channel value in [0, 255]. */
    fun quantizeChannel(cubeCoord: Int): Int {
        require(cubeCoord in 0 until CUBE_SIZE) { "cubeCoord out of bounds: $cubeCoord" }
        return ((cubeCoord * MAX_CHANNEL_VALUE.toDouble()) / (CUBE_SIZE - 1)).roundToInt()
    }

    /** Returns true if [width] and [height] match the exact 512x512 Hald8 dimensions. */
    fun validateDimensions(width: Int, height: Int): Boolean =
        width == HALD_IMAGE_DIMENSION && height == HALD_IMAGE_DIMENSION
}
