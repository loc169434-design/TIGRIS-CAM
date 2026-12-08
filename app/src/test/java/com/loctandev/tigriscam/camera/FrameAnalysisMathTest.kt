package com.loctandev.tigriscam.camera

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameAnalysisMathTest {

    @Test
    fun shouldAnalyzeFrame_firstFrame_returnsTrue() {
        assertTrue(
            FrameAnalysisMath.shouldAnalyzeFrame(
                lastAnalyzedTimestampMs = Long.MIN_VALUE,
                nowMs = 1_000L
            )
        )
    }

    @Test
    fun shouldAnalyzeFrame_below55MsThreshold_returnsFalse() {
        assertFalse(
            FrameAnalysisMath.shouldAnalyzeFrame(
                lastAnalyzedTimestampMs = 1_000L,
                nowMs = 1_054L
            )
        )
    }

    @Test
    fun shouldAnalyzeFrame_atAndAbove55MsThreshold_returnsTrue() {
        assertTrue(
            FrameAnalysisMath.shouldAnalyzeFrame(
                lastAnalyzedTimestampMs = 1_000L,
                nowMs = 1_055L
            )
        )
        assertTrue(
            FrameAnalysisMath.shouldAnalyzeFrame(
                lastAnalyzedTimestampMs = 1_000L,
                nowMs = 1_150L
            )
        )
    }

    @Test
    fun normalizeRotationDegrees_handlesNegativeAndMultiTurnAngles() {
        assertEquals(0, FrameAnalysisMath.normalizeRotationDegrees(0))
        assertEquals(0, FrameAnalysisMath.normalizeRotationDegrees(360))
        assertEquals(90, FrameAnalysisMath.normalizeRotationDegrees(450))
        assertEquals(270, FrameAnalysisMath.normalizeRotationDegrees(-90))
    }

    @Test
    fun computeUprightDimensions_allQuarterTurns_returnsExpectedSize() {
        assertEquals(
            FrameAnalysisMath.UprightDimensions(320, 240),
            FrameAnalysisMath.computeUprightDimensions(320, 240, 0)
        )
        assertEquals(
            FrameAnalysisMath.UprightDimensions(240, 320),
            FrameAnalysisMath.computeUprightDimensions(320, 240, 90)
        )
        assertEquals(
            FrameAnalysisMath.UprightDimensions(320, 240),
            FrameAnalysisMath.computeUprightDimensions(320, 240, 180)
        )
        assertEquals(
            FrameAnalysisMath.UprightDimensions(240, 320),
            FrameAnalysisMath.computeUprightDimensions(320, 240, 270)
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun computeUprightDimensions_nonPositiveWidth_throwsIllegalArgumentException() {
        FrameAnalysisMath.computeUprightDimensions(0, 240, 0)
    }

    @Test
    fun computeRotationScaleSpec_90And270Degrees_computesIsotropicCenterCropScaleFactors() {
        val spec90 = FrameAnalysisMath.computeRotationScaleSpec(
            srcWidth = 320,
            srcHeight = 240,
            rotationDegrees = 90
        )
        assertEquals(240, spec90.uprightWidth)
        assertEquals(320, spec90.uprightHeight)
        assertEquals(224, spec90.targetWidth)
        assertEquals(224, spec90.targetHeight)
        assertEquals(224f / 240f, spec90.scaleX, 1e-6f)
        assertEquals(224f / 240f, spec90.scaleY, 1e-6f)

        val spec0 = FrameAnalysisMath.computeRotationScaleSpec(
            srcWidth = 320,
            srcHeight = 240,
            rotationDegrees = 0
        )
        assertEquals(320, spec0.uprightWidth)
        assertEquals(240, spec0.uprightHeight)
        assertEquals(224f / 240f, spec0.scaleX, 1e-6f)
        assertEquals(224f / 240f, spec0.scaleY, 1e-6f)
    }

    @Test
    fun packRgbaBytes_tightlyPackedBuffer_copiesExactPixels() {
        val width = 2
        val height = 2
        val raw = byteArrayOf(
            1, 2, 3, 4, 5, 6, 7, 8,
            9, 10, 11, 12, 13, 14, 15, 16
        )

        val packed = FrameAnalysisMath.packRgbaBytes(
            source = ByteBuffer.wrap(raw),
            width = width,
            height = height,
            rowStride = width * 4
        )

        assertArrayEquals(raw, packed)
    }

    @Test
    fun packRgbaBytes_paddedRowStrideWithoutLastRowTrailingPadding_stripsPaddingCleanly() {
        val width = 2
        val height = 2
        val rowStride = 12 // 8 bytes of RGBA + 4 bytes of padding per row
        // Last row has no trailing padding (capacity = 1 * 12 + 8 = 20 bytes)
        val rawWithPadding = byteArrayOf(
            10, 20, 30, 40, 50, 60, 70, 80, -1, -1, -1, -1,
            11, 21, 31, 41, 51, 61, 71, 81
        )
        val directBuffer = ByteBuffer.allocateDirect(rawWithPadding.size).apply {
            put(rawWithPadding)
            flip()
        }

        val packed = FrameAnalysisMath.packRgbaBytes(
            source = directBuffer,
            width = width,
            height = height,
            rowStride = rowStride,
            pixelStride = 4
        )

        val expected = byteArrayOf(
            10, 20, 30, 40, 50, 60, 70, 80,
            11, 21, 31, 41, 51, 61, 71, 81
        )
        assertArrayEquals(expected, packed)
    }

    @Test(expected = IllegalArgumentException::class)
    fun packRgbaBytes_rowStrideSmallerThanWidthTimesPixelStride_throwsIllegalArgumentException() {
        FrameAnalysisMath.packRgbaBytes(
            source = ByteBuffer.allocate(32),
            width = 4,
            height = 2,
            rowStride = 12,
            pixelStride = 4
        )
    }
}
