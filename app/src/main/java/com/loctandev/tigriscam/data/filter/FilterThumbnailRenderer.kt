package com.loctandev.tigriscam.data.filter

import android.graphics.Bitmap
import kotlin.math.roundToInt

/**
 * Applies a 512x512 Hald level 8 (64x64x64) 3D-LUT to a sample [Bitmap] on CPU using
 * trilinear interpolation to generate filter thumbnail previews.
 */
class FilterThumbnailRenderer {
    /**
     * Renders a filtered copy of [sample] using the 512x512 Hald8 [hald] LUT bitmap.
     */
    fun render(sample: Bitmap, hald: Bitmap): Bitmap {
        require(!sample.isRecycled) { "Sample bitmap must not be recycled" }
        require(!hald.isRecycled) { "Hald LUT bitmap must not be recycled" }
        require(sample.width > 0 && sample.height > 0) {
            "Sample bitmap must have positive dimensions, got ${sample.width}x${sample.height}"
        }
        require(HaldLutMath.validateDimensions(hald.width, hald.height)) {
            "Hald8 bitmap must be ${HaldLutMath.HALD_IMAGE_DIMENSION}x" +
                "${HaldLutMath.HALD_IMAGE_DIMENSION}, got ${hald.width}x${hald.height}"
        }

        val samplePixels = extractArgbPixels(sample)
        val haldPixels = extractArgbPixels(hald)
        val filteredPixels = applyHaldLut(samplePixels, haldPixels)

        return Bitmap.createBitmap(sample.width, sample.height, Bitmap.Config.ARGB_8888).apply {
            setPixels(filteredPixels, 0, sample.width, 0, 0, sample.width, sample.height)
        }
    }

    /**
     * Applies row-major Hald8 LUT [haldPixels] (`index = b * 4096 + g * 64 + r`) onto
     * ARGB_8888 [samplePixels] via trilinear interpolation, preserving each pixel's alpha.
     */
    internal fun applyHaldLut(samplePixels: IntArray, haldPixels: IntArray): IntArray {
        require(haldPixels.size == HaldLutMath.HALD_PIXEL_COUNT) {
            "Expected ${HaldLutMath.HALD_PIXEL_COUNT} Hald8 pixels, got ${haldPixels.size}"
        }

        val output = IntArray(samplePixels.size)
        val cubeMax = HaldLutMath.CUBE_SIZE - 1
        val coordScale = cubeMax / CHANNEL_MAX_FLOAT

        for (i in samplePixels.indices) {
            val argb = samplePixels[i]
            val alphaMask = argb and ALPHA_MASK
            val rIn = (argb ushr RED_SHIFT) and CHANNEL_MASK
            val gIn = (argb ushr GREEN_SHIFT) and CHANNEL_MASK
            val bIn = argb and CHANNEL_MASK

            val rf = rIn * coordScale
            val gf = gIn * coordScale
            val bf = bIn * coordScale

            val r0 = rf.toInt().coerceIn(0, cubeMax)
            val r1 = if (r0 < cubeMax) r0 + 1 else cubeMax
            val dr = rf - r0

            val g0 = gf.toInt().coerceIn(0, cubeMax)
            val g1 = if (g0 < cubeMax) g0 + 1 else cubeMax
            val dg = gf - g0

            val b0 = bf.toInt().coerceIn(0, cubeMax)
            val b1 = if (b0 < cubeMax) b0 + 1 else cubeMax
            val db = bf - b0

            val base00 = b0 * HaldLutMath.BLUE_SLICE_STRIDE + g0 * HaldLutMath.CUBE_SIZE
            val base01 = b0 * HaldLutMath.BLUE_SLICE_STRIDE + g1 * HaldLutMath.CUBE_SIZE
            val base10 = b1 * HaldLutMath.BLUE_SLICE_STRIDE + g0 * HaldLutMath.CUBE_SIZE
            val base11 = b1 * HaldLutMath.BLUE_SLICE_STRIDE + g1 * HaldLutMath.CUBE_SIZE

            val c000 = haldPixels[base00 + r0]
            val c100 = haldPixels[base00 + r1]
            val c010 = haldPixels[base01 + r0]
            val c110 = haldPixels[base01 + r1]
            val c001 = haldPixels[base10 + r0]
            val c101 = haldPixels[base10 + r1]
            val c011 = haldPixels[base11 + r0]
            val c111 = haldPixels[base11 + r1]

            val rOut =
                trilinearChannel(
                    c000 = (c000 ushr RED_SHIFT) and CHANNEL_MASK,
                    c100 = (c100 ushr RED_SHIFT) and CHANNEL_MASK,
                    c010 = (c010 ushr RED_SHIFT) and CHANNEL_MASK,
                    c110 = (c110 ushr RED_SHIFT) and CHANNEL_MASK,
                    c001 = (c001 ushr RED_SHIFT) and CHANNEL_MASK,
                    c101 = (c101 ushr RED_SHIFT) and CHANNEL_MASK,
                    c011 = (c011 ushr RED_SHIFT) and CHANNEL_MASK,
                    c111 = (c111 ushr RED_SHIFT) and CHANNEL_MASK,
                    dr = dr,
                    dg = dg,
                    db = db
                )
            val gOut =
                trilinearChannel(
                    c000 = (c000 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    c100 = (c100 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    c010 = (c010 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    c110 = (c110 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    c001 = (c001 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    c101 = (c101 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    c011 = (c011 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    c111 = (c111 ushr GREEN_SHIFT) and CHANNEL_MASK,
                    dr = dr,
                    dg = dg,
                    db = db
                )
            val bOut =
                trilinearChannel(
                    c000 = c000 and CHANNEL_MASK,
                    c100 = c100 and CHANNEL_MASK,
                    c010 = c010 and CHANNEL_MASK,
                    c110 = c110 and CHANNEL_MASK,
                    c001 = c001 and CHANNEL_MASK,
                    c101 = c101 and CHANNEL_MASK,
                    c011 = c011 and CHANNEL_MASK,
                    c111 = c111 and CHANNEL_MASK,
                    dr = dr,
                    dg = dg,
                    db = db
                )

            output[i] = alphaMask or (rOut shl RED_SHIFT) or (gOut shl GREEN_SHIFT) or bOut
        }
        return output
    }

    private fun extractArgbPixels(bitmap: Bitmap): IntArray {
        val width = bitmap.width
        val height = bitmap.height
        val pixels = IntArray(width * height)
        val softwareBitmap =
            if (bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)
                    ?: error("Failed to convert bitmap to ARGB_8888")
            }
        try {
            softwareBitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        } finally {
            if (softwareBitmap !== bitmap) {
                softwareBitmap.recycle()
            }
        }
        return pixels
    }

    private fun trilinearChannel(
        c000: Int,
        c100: Int,
        c010: Int,
        c110: Int,
        c001: Int,
        c101: Int,
        c011: Int,
        c111: Int,
        dr: Float,
        dg: Float,
        db: Float
    ): Int {
        val c00 = c000 + (c100 - c000) * dr
        val c10 = c010 + (c110 - c010) * dr
        val c01 = c001 + (c101 - c001) * dr
        val c11 = c011 + (c111 - c011) * dr

        val c0 = c00 + (c10 - c00) * dg
        val c1 = c01 + (c11 - c01) * dg

        val value = c0 + (c1 - c0) * db
        return value.roundToInt().coerceIn(0, HaldLutMath.MAX_CHANNEL_VALUE)
    }

    companion object {
        private const val ALPHA_MASK = -0x1000000
        private const val CHANNEL_MASK = 0xFF
        private const val RED_SHIFT = 16
        private const val GREEN_SHIFT = 8
        private const val CHANNEL_MAX_FLOAT = 255f
    }
}
