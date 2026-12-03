package com.loctandev.tigriscam.ai

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TigrisDirectorInterpreterTest {
    @Test
    fun packBitmapToNchwFloatBuffer_knownRgbPixels_packsPlanesRThenGThenBInUnitRange() {
        val width = 2
        val height = 2
        val pixelCount = width * height
        // ARGB pixels: (255, 0, 128), (51, 102, 204), (0, 255, 0), (255, 255, 255)
        val pixels =
            intArrayOf(
                (0xFF shl 24) or (255 shl 16) or (0 shl 8) or 128,
                (0xFF shl 24) or (51 shl 16) or (102 shl 8) or 204,
                (0xFF shl 24) or (0 shl 16) or (255 shl 8) or 0,
                (0xFF shl 24) or (255 shl 16) or (255 shl 8) or 255
            )
        val buffer =
            ByteBuffer.allocateDirect(3 * pixelCount * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder())

        TigrisDirectorInterpreter.packBitmapToNchwFloatBuffer(pixels, width, height, buffer)

        assertEquals(0, buffer.position())
        assertEquals(3 * pixelCount * Float.SIZE_BYTES, buffer.limit())

        val floats = buffer.asFloatBuffer()
        // Plane R (indices 0..3)
        assertEquals(1.0f, floats.get(0), 1e-5f)
        assertEquals(51f / 255f, floats.get(1), 1e-5f)
        assertEquals(0.0f, floats.get(2), 1e-5f)
        assertEquals(1.0f, floats.get(3), 1e-5f)
        // Plane G (indices 4..7)
        assertEquals(0.0f, floats.get(4), 1e-5f)
        assertEquals(102f / 255f, floats.get(5), 1e-5f)
        assertEquals(1.0f, floats.get(6), 1e-5f)
        assertEquals(1.0f, floats.get(7), 1e-5f)
        // Plane B (indices 8..11)
        assertEquals(128f / 255f, floats.get(8), 1e-5f)
        assertEquals(204f / 255f, floats.get(9), 1e-5f)
        assertEquals(0.0f, floats.get(10), 1e-5f)
        assertEquals(1.0f, floats.get(11), 1e-5f)
    }

    @Test
    fun packBitmapToNchwFloatBuffer_repeatedCalls_reusesSameDirectBufferWithoutOverflow() {
        val width = 224
        val height = 224
        val pixelCount = width * height
        val pixels = IntArray(pixelCount) { (0xFF shl 24) or (128 shl 16) or (64 shl 8) or 32 }
        val buffer =
            ByteBuffer.allocateDirect(TigrisDirectorInterpreter.IMAGE_BUFFER_BYTES)
                .order(ByteOrder.nativeOrder())

        TigrisDirectorInterpreter.packBitmapToNchwFloatBuffer(pixels, width, height, buffer)
        // Simulate consumer advancing position before next frame
        buffer.position(buffer.limit())
        TigrisDirectorInterpreter.packBitmapToNchwFloatBuffer(pixels, width, height, buffer)

        assertEquals(0, buffer.position())
        assertEquals(TigrisDirectorInterpreter.IMAGE_BUFFER_BYTES, buffer.limit())
        val floats = buffer.asFloatBuffer()
        assertEquals(128f / 255f, floats.get(0), 1e-5f)
        assertEquals(64f / 255f, floats.get(pixelCount), 1e-5f)
        assertEquals(32f / 255f, floats.get(pixelCount * 2), 1e-5f)
    }

    @Test
    fun buildTelemetryArray_knownAnglesZoomGroupScale_encodesExactSevenFloats() {
        val pitchDeg = 15.0f
        val rollDeg = -10.0f
        val zoomRatio = 2.0f
        val subjectGroupCode = 2
        val shotScaleHint = 0.5f

        val telemetry =
            TigrisDirectorInterpreter.buildTelemetryArray(
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                zoomRatio = zoomRatio,
                subjectGroupCode = subjectGroupCode,
                shotScaleHint = shotScaleHint
            )

        val pitchRad = Math.toRadians(pitchDeg.toDouble())
        val rollRad = Math.toRadians(rollDeg.toDouble())
        assertEquals(7, telemetry.size)
        assertEquals(sin(pitchRad).toFloat(), telemetry[0], 1e-6f)
        assertEquals(cos(pitchRad).toFloat(), telemetry[1], 1e-6f)
        assertEquals(sin(rollRad).toFloat(), telemetry[2], 1e-6f)
        assertEquals(cos(rollRad).toFloat(), telemetry[3], 1e-6f)
        assertEquals((ln(2.0) / ln(2.0)).toFloat(), telemetry[4], 1e-6f)
        assertEquals(2.0f / 3.0f, telemetry[5], 1e-6f)
        assertEquals(0.5f, telemetry[6], 1e-6f)
    }

    @Test
    fun buildTelemetryArray_outOfRangeInputs_clampsSafely() {
        val telemetry =
            TigrisDirectorInterpreter.buildTelemetryArray(
                pitchDeg = 0f,
                rollDeg = 0f,
                zoomRatio = 0f,
                subjectGroupCode = 99,
                shotScaleHint = 1.8f
            )

        assertTrue(telemetry[4].isFinite())
        assertEquals(1.0f, telemetry[5], 1e-6f)
        assertEquals(1.0f, telemetry[6], 1e-6f)
    }

    @Test
    fun bundledMlAssets_allSixFilesExist_andTaxonomyHasEighteenPoses() {
        val mlDir =
            listOf(
                File("src/main/assets/ml"),
                File("app/src/main/assets/ml")
            ).firstOrNull { it.isDirectory }
                ?: error("Could not locate bundled assets/ml directory")

        val expectedFiles =
            listOf(
                "tigris_director_fp16.tflite",
                "tigris_director_meta.json",
                "taxonomy_v1.json",
                "pose_landmarker_lite.task",
                "face_landmarker.task",
                "gesture_recognizer.task"
            )
        for (name in expectedFiles) {
            val file = File(mlDir, name)
            assertTrue("Missing bundled ML asset: $name", file.isFile && file.length() > 0L)
        }

        val taxonomyJson = File(mlDir, "taxonomy_v1.json").readText(Charsets.UTF_8)
        val poses = DirectorTaxonomy.parseTaxonomyPoses(taxonomyJson)
        assertEquals(18, poses.size)
        assertTrue(poses.keys.containsAll(DirectorTaxonomy.POSE_CLASSES))
    }
}
