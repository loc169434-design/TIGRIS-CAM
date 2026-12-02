package com.loctandev.tigriscam.capture

import kotlin.math.roundToInt

/**
 * Pure-JVM geometry helpers for EXIF orientation transforms and offscreen GL dimension capping.
 */
object PhotoGeometry {
    const val MAX_OFFSCREEN_EDGE = 4096

    // Standard EXIF orientation constants matching androidx.exifinterface.media.ExifInterface.
    const val ORIENTATION_UNDEFINED = 0
    const val ORIENTATION_NORMAL = 1
    const val ORIENTATION_FLIP_HORIZONTAL = 2
    const val ORIENTATION_ROTATE_180 = 3
    const val ORIENTATION_FLIP_VERTICAL = 4
    const val ORIENTATION_TRANSPOSE = 5
    const val ORIENTATION_ROTATE_90 = 6
    const val ORIENTATION_TRANSVERSE = 7
    const val ORIENTATION_ROTATE_270 = 8

    data class Dimensions(val width: Int, val height: Int)

    /**
     * Returns `true` when [exifOrientation] swaps image width and height.
     */
    fun swapsDimensions(exifOrientation: Int): Boolean = when (exifOrientation) {
        ORIENTATION_TRANSPOSE,
        ORIENTATION_ROTATE_90,
        ORIENTATION_TRANSVERSE,
        ORIENTATION_ROTATE_270
        -> true

        else -> false
    }

    /**
     * Computes upright, aspect-preserving output dimensions capped to `min(4096, maxTextureSize)`.
     */
    fun computeCappedDimensions(
        rawWidth: Int,
        rawHeight: Int,
        exifOrientation: Int,
        maxTextureSize: Int
    ): Dimensions {
        require(rawWidth > 0 && rawHeight > 0) {
            "Image dimensions must be positive: ${rawWidth}x$rawHeight"
        }

        val orientedWidth = if (swapsDimensions(exifOrientation)) rawHeight else rawWidth
        val orientedHeight = if (swapsDimensions(exifOrientation)) rawWidth else rawHeight
        val effectiveMaxEdge = if (maxTextureSize > 0) {
            minOf(MAX_OFFSCREEN_EDGE, maxTextureSize)
        } else {
            MAX_OFFSCREEN_EDGE
        }

        val longestEdge = maxOf(orientedWidth, orientedHeight)
        if (longestEdge <= effectiveMaxEdge) {
            return Dimensions(width = orientedWidth, height = orientedHeight)
        }

        val scale = effectiveMaxEdge.toDouble() / longestEdge.toDouble()
        val cappedWidth = (orientedWidth * scale).roundToInt().coerceIn(1, effectiveMaxEdge)
        val cappedHeight = (orientedHeight * scale).roundToInt().coerceIn(1, effectiveMaxEdge)
        return Dimensions(width = cappedWidth, height = cappedHeight)
    }

    /**
     * Computes a power-of-two `BitmapFactory.Options.inSampleSize` so decoding ultra-high-MP
     * captures avoids OOM while preserving at least [targetMaxEdge] detail on the longest edge.
     */
    fun computeDecodeSampleSize(
        rawWidth: Int,
        rawHeight: Int,
        targetMaxEdge: Int = MAX_OFFSCREEN_EDGE
    ): Int {
        require(rawWidth > 0 && rawHeight > 0) {
            "Image dimensions must be positive: ${rawWidth}x$rawHeight"
        }
        require(targetMaxEdge > 0) { "targetMaxEdge must be positive: $targetMaxEdge" }

        var sampleSize = 1
        while (maxOf(rawWidth / (sampleSize * 2), rawHeight / (sampleSize * 2)) >= targetMaxEdge) {
            sampleSize *= 2
        }
        return sampleSize
    }

    /**
     * Builds a column-major 4x4 texture transform matrix (`uTexMatrix`) in normalized `[0, 1]^2`
     * top-left image space that samples an unrotated input texture to produce an upright output
     * image for the given [exifOrientation].
     */
    fun buildExifTextureMatrix(exifOrientation: Int): FloatArray {
        val m = FloatArray(16)
        m[10] = 1.0f
        m[15] = 1.0f

        when (exifOrientation) {
            ORIENTATION_FLIP_HORIZONTAL -> {
                m[0] = -1.0f
                m[5] = 1.0f
                m[12] = 1.0f
            }

            ORIENTATION_ROTATE_180 -> {
                m[0] = -1.0f
                m[5] = -1.0f
                m[12] = 1.0f
                m[13] = 1.0f
            }

            ORIENTATION_FLIP_VERTICAL -> {
                m[0] = 1.0f
                m[5] = -1.0f
                m[13] = 1.0f
            }

            ORIENTATION_TRANSPOSE -> {
                m[1] = 1.0f
                m[4] = 1.0f
            }

            ORIENTATION_ROTATE_90 -> {
                m[1] = -1.0f
                m[4] = 1.0f
                m[13] = 1.0f
            }

            ORIENTATION_TRANSVERSE -> {
                m[1] = -1.0f
                m[4] = -1.0f
                m[12] = 1.0f
                m[13] = 1.0f
            }

            ORIENTATION_ROTATE_270 -> {
                m[1] = 1.0f
                m[4] = -1.0f
                m[12] = 1.0f
            }

            else -> {
                m[0] = 1.0f
                m[5] = 1.0f
            }
        }
        return m
    }

    /**
     * Applies a column-major 4x4 texture matrix [matrix] to normalized `(u, v)` coordinates.
     */
    fun transformTexCoord(matrix: FloatArray, u: Float, v: Float): Pair<Float, Float> {
        require(matrix.size == 16) { "Matrix must have 16 elements" }
        val outU = matrix[0] * u + matrix[4] * v + matrix[12]
        val outV = matrix[1] * u + matrix[5] * v + matrix[13]
        return outU to outV
    }
}
