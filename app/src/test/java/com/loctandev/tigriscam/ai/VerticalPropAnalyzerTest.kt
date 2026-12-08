package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.ui.component.resolveSceneSpotterHint
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VerticalPropAnalyzerTest {

    @Test
    fun analyzePixels_prominentVerticalPoleOnLeft_detectsPropNearExpectedCx() {
        val width = 224
        val height = 224
        val pixels = IntArray(width * height) { rgb(175, 185, 195) }
        // Draw a dark vertical utility pole / tree trunk spanning x = 72..82 (~cx = 0.34f)
        for (y in 8 until height - 8) {
            for (x in 72..82) {
                pixels[y * width + x] = rgb(35, 32, 30)
            }
        }

        val detection = VerticalPropAnalyzer.analyzePixels(pixels, width, height)

        assertTrue("Expected vertical prop detected, got $detection", detection.isDetected)
        assertNotNull(detection.propCx)
        assertEquals(0.34f, detection.propCx!!, 0.05f)
    }

    @Test
    fun analyzePixels_distantThinUtilityPoleAmidStreetTexture_locksVerticalLeanNotClutter() {
        val width = 224
        val height = 224
        // Background with outdoor street/house brightness variation
        val pixels = IntArray(width * height) { idx ->
            val x = idx % width
            val y = idx / width
            val tex = ((x * 13 + y * 17) % 34) - 17
            rgb(
                (168 + tex).coerceIn(0, 255),
                (174 + tex).coerceIn(0, 255),
                (180 + tex).coerceIn(0, 255)
            )
        }
        // Thin 3px distant concrete utility pole at x = 144..146 (~cx = 0.65f)
        for (y in 10 until height - 10) {
            for (x in 144..146) {
                pixels[y * width + x] = rgb(44, 46, 50)
            }
        }

        val detection = VerticalPropAnalyzer.analyzePixels(pixels, width, height)
        assertTrue("Expected thin distant pole detected, got $detection", detection.isDetected)
        assertEquals(0.65f, detection.propCx!!, 0.05f)

        val solution = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = detection,
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.52f, h = 0.56f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("him_hands_pocket", "him_tree_pole_lean"),
            topSceneId = "street_walkway",
            topSceneScore = 0.21f,
            subjectGroupCode = 1,
            zoomRatio = 1.80f
        )
        assertEquals(AffordanceKind.VERTICAL_LEAN, solution.affordanceKind)
        assertEquals("him_tree_pole_lean", solution.rankedPoseIds.first())
    }

    @Test
    fun analyzePixels_uniformFlatSky_doesNotDetectVerticalProp() {
        val width = 224
        val height = 224
        val pixels = IntArray(width * height) { rgb(140, 160, 180) }

        val detection = VerticalPropAnalyzer.analyzePixels(pixels, width, height)

        assertFalse(detection.isDetected)
        assertNull(detection.propCx)
    }

    @Test
    fun snapAnchorAndAutoMirror_placesAndFlipsSilhouetteTowardPoleOnEitherSide() {
        val base = NormalizedAnchor(cx = 0.50f, cy = 0.53f, h = 0.72f)

        // Pole on the LEFT (x = 0.30f): anchor snaps right of pole (~0.43f)
        val snappedLeft = VerticalPropAnalyzer.snapAnchorNextToProp(base, propCx = 0.30f)
        assertTrue(snappedLeft.cx > 0.30f)
        // her_tree_pole_lean natively has pole on LEFT -> no mirror needed
        assertFalse(
            VerticalPropAnalyzer.shouldMirrorPoseForProp(
                poseId = "her_tree_pole_lean",
                propCx = 0.30f,
                anchorCx = snappedLeft.cx
            )
        )
        // him_tree_pole_lean natively has pole on RIGHT -> mirrors so he leans left into pole!
        assertTrue(
            VerticalPropAnalyzer.shouldMirrorPoseForProp(
                poseId = "him_tree_pole_lean",
                propCx = 0.30f,
                anchorCx = snappedLeft.cx
            )
        )

        // Pole on the RIGHT (x = 0.70f): anchor snaps left of pole (~0.57f)
        val snappedRight = VerticalPropAnalyzer.snapAnchorNextToProp(base, propCx = 0.70f)
        assertTrue(snappedRight.cx < 0.70f)
        assertTrue(
            VerticalPropAnalyzer.shouldMirrorPoseForProp(
                poseId = "her_tree_pole_lean",
                propCx = 0.70f,
                anchorCx = snappedRight.cx
            )
        )
        assertFalse(
            VerticalPropAnalyzer.shouldMirrorPoseForProp(
                poseId = "him_tree_pole_lean",
                propCx = 0.70f,
                anchorCx = snappedRight.cx
            )
        )
    }

    @Test
    fun resolveSceneSpotterHint_poleAndClutteredCorners_recommendsMatchingPoseAndZoom() {
        val poleOutput = sampleOutput(
            topSceneId = "street_walkway",
            topSceneScore = 0.45f,
            verticalPropCx = 0.32f,
            verticalPropScore = 0.68f,
            clutterScore = 0.10f
        )
        val maleHint = resolveSceneSpotterHint(
            output = poleOutput,
            selectedPoseId = null,
            preferredCategory = PoseCategory.HIM,
            currentZoomRatio = 1.0f
        )
        assertNotNull(maleHint)
        assertEquals("him_tree_pole_lean", maleHint!!.recommendedPoseId)

        val clutteredUnknown = sampleOutput(
            topSceneId = "open_plaza",
            topSceneScore = 0.19f,
            verticalPropCx = null,
            verticalPropScore = 0.10f,
            clutterScore = 0.24f
        )
        val clutterHint = resolveSceneSpotterHint(
            output = clutteredUnknown,
            selectedPoseId = null,
            preferredCategory = PoseCategory.HIM,
            currentZoomRatio = 1.0f
        )
        assertNotNull(clutterHint)
        assertEquals(CameraZoomPreset.TELEPHOTO, clutterHint!!.recommendedZoomPreset)
        assertEquals("him_portrait_three_quarter", clutterHint.recommendedPoseId)
    }

    private fun rgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

    private fun sampleOutput(
        topSceneId: String,
        topSceneScore: Float,
        verticalPropCx: Float?,
        verticalPropScore: Float,
        clutterScore: Float
    ): DirectorFrameOutput = DirectorFrameOutput(
        timestampMs = 1_000L,
        topSceneId = topSceneId,
        topSceneScore = topSceneScore,
        sceneScores = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 13f },
        shotScale = DirectorShotScale.FULL_BODY,
        shotScaleScore = 0.9f,
        topPoseIds = listOf("him_hands_pocket", "him_tree_pole_lean", "him_sitting_steps"),
        topPoseScores = listOf(0.8f, 0.75f, 0.6f),
        recommendedFilterId = "tiger_gold_200",
        recommendedFilterScore = 0.7f,
        deltaPitchDeg = 0f,
        deltaRollDeg = 0f,
        deltaZoomLog2 = 0f,
        anchor = NormalizedAnchor(),
        poseMatchScore = 0f,
        perception = MediaPipePerception(),
        autoShutterStatus = AutoShutterStatus(),
        inferenceLatencyMs = 8f,
        aiFps = 10f,
        isThrottled = false,
        verticalPropCx = verticalPropCx,
        verticalPropScore = verticalPropScore,
        clutterScore = clutterScore
    )
}
