package com.loctandev.tigriscam.capture

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PhotoGeometryTest {

    @Test
    fun swapsDimensions_orientationTags_returnsExpectedFlags() {
        assertFalse(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_NORMAL))
        assertFalse(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_FLIP_HORIZONTAL))
        assertFalse(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_ROTATE_180))
        assertFalse(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_FLIP_VERTICAL))

        assertTrue(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_TRANSPOSE))
        assertTrue(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_ROTATE_90))
        assertTrue(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_TRANSVERSE))
        assertTrue(PhotoGeometry.swapsDimensions(PhotoGeometry.ORIENTATION_ROTATE_270))
    }

    @Test
    fun computeCappedDimensions_withinLimitNormalOrientation_preservesExactDimensions() {
        val dims = PhotoGeometry.computeCappedDimensions(
            rawWidth = 4032,
            rawHeight = 3024,
            exifOrientation = PhotoGeometry.ORIENTATION_NORMAL,
            maxTextureSize = 8192
        )
        assertEquals(PhotoGeometry.Dimensions(4032, 3024), dims)
    }

    @Test
    fun computeCappedDimensions_rotate90_swapsWidthAndHeight() {
        val dims = PhotoGeometry.computeCappedDimensions(
            rawWidth = 4032,
            rawHeight = 3024,
            exifOrientation = PhotoGeometry.ORIENTATION_ROTATE_90,
            maxTextureSize = 8192
        )
        assertEquals(PhotoGeometry.Dimensions(3024, 4032), dims)
    }

    @Test
    fun computeCappedDimensions_exceeds4096_capsLongestEdgeTo4096PreservingAspect() {
        val dims = PhotoGeometry.computeCappedDimensions(
            rawWidth = 8000,
            rawHeight = 6000,
            exifOrientation = PhotoGeometry.ORIENTATION_ROTATE_270,
            maxTextureSize = 16384
        )
        assertEquals(PhotoGeometry.Dimensions(3072, 4096), dims)
    }

    @Test
    fun computeCappedDimensions_gpuMaxTextureSmallerThan4096_capsToGpuLimit() {
        val dims = PhotoGeometry.computeCappedDimensions(
            rawWidth = 4032,
            rawHeight = 3024,
            exifOrientation = PhotoGeometry.ORIENTATION_NORMAL,
            maxTextureSize = 2048
        )
        assertEquals(PhotoGeometry.Dimensions(2048, 1536), dims)
    }

    @Test
    fun computeDecodeSampleSize_ultraHighResolution_returnsPowerOfTwoKeepingTargetDetail() {
        assertEquals(1, PhotoGeometry.computeDecodeSampleSize(4032, 3024, 4096))
        assertEquals(1, PhotoGeometry.computeDecodeSampleSize(8000, 6000, 4096))
        assertEquals(2, PhotoGeometry.computeDecodeSampleSize(9216, 6912, 4096))
        assertEquals(2, PhotoGeometry.computeDecodeSampleSize(12000, 9000, 4096))
    }

    @Test
    fun buildExifTextureMatrix_allEightOrientations_mapsCornersToExpectedSourceCoords() {
        // Normal: identity
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_NORMAL,
            topLeft = 0f to 0f,
            topRight = 1f to 0f,
            bottomLeft = 0f to 1f,
            bottomRight = 1f to 1f
        )

        // Flip Horizontal
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_FLIP_HORIZONTAL,
            topLeft = 1f to 0f,
            topRight = 0f to 0f,
            bottomLeft = 1f to 1f,
            bottomRight = 0f to 1f
        )

        // Rotate 180
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_ROTATE_180,
            topLeft = 1f to 1f,
            topRight = 0f to 1f,
            bottomLeft = 1f to 0f,
            bottomRight = 0f to 0f
        )

        // Flip Vertical
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_FLIP_VERTICAL,
            topLeft = 0f to 1f,
            topRight = 1f to 1f,
            bottomLeft = 0f to 0f,
            bottomRight = 1f to 0f
        )

        // Transpose (main diagonal reflection)
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_TRANSPOSE,
            topLeft = 0f to 0f,
            topRight = 0f to 1f,
            bottomLeft = 1f to 0f,
            bottomRight = 1f to 1f
        )

        // Rotate 90 CW: output top-left samples input bottom-left (0, 1)
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_ROTATE_90,
            topLeft = 0f to 1f,
            topRight = 0f to 0f,
            bottomLeft = 1f to 1f,
            bottomRight = 1f to 0f
        )

        // Transverse (anti-diagonal reflection)
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_TRANSVERSE,
            topLeft = 1f to 1f,
            topRight = 1f to 0f,
            bottomLeft = 0f to 1f,
            bottomRight = 0f to 0f
        )

        // Rotate 270 CW: output top-left samples input top-right (1, 0)
        assertMatrixMapsCorners(
            orientation = PhotoGeometry.ORIENTATION_ROTATE_270,
            topLeft = 1f to 0f,
            topRight = 1f to 1f,
            bottomLeft = 0f to 0f,
            bottomRight = 0f to 1f
        )
    }

    private fun assertMatrixMapsCorners(
        orientation: Int,
        topLeft: Pair<Float, Float>,
        topRight: Pair<Float, Float>,
        bottomLeft: Pair<Float, Float>,
        bottomRight: Pair<Float, Float>
    ) {
        val matrix = PhotoGeometry.buildExifTextureMatrix(orientation)
        assertPairEquals(topLeft, PhotoGeometry.transformTexCoord(matrix, 0f, 0f))
        assertPairEquals(topRight, PhotoGeometry.transformTexCoord(matrix, 1f, 0f))
        assertPairEquals(bottomLeft, PhotoGeometry.transformTexCoord(matrix, 0f, 1f))
        assertPairEquals(bottomRight, PhotoGeometry.transformTexCoord(matrix, 1f, 1f))
    }

    private fun assertPairEquals(expected: Pair<Float, Float>, actual: Pair<Float, Float>) {
        assertEquals(expected.first, actual.first, 1e-5f)
        assertEquals(expected.second, actual.second, 1e-5f)
    }
}
