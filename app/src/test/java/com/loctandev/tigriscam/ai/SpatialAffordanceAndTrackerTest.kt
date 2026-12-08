package com.loctandev.tigriscam.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpatialAffordanceAndTrackerTest {

    @Test
    fun solve_verticalPoleWithMotorbikeBlockingRightSide_docksOntoCleanLeftSide() {
        // Pole at x = 0.45f; normally propCx <= 0.50f prefers right side (0.58f),
        // EXCEPT a parked motorbike blocks [0.50f..0.82f]!
        val motorbike = DetectedSceneObject(
            category = "motorcycle",
            score = 0.86f,
            left = 0.50f,
            top = 0.42f,
            right = 0.82f,
            bottom = 0.90f
        )
        val solution = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(motorbike),
            verticalProp = VerticalPropDetection(propCx = 0.45f, propScore = 0.72f),
            neuralAnchor = NormalizedAnchor(cx = 0.55f, cy = 0.52f, h = 0.60f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("him_hands_pocket", "him_sitting_steps"),
            topSceneId = "street_walkway",
            topSceneScore = 0.48f,
            subjectGroupCode = 1,
            zoomRatio = 1.0f
        )

        assertEquals(AffordanceKind.VERTICAL_LEAN, solution.affordanceKind)
        assertTrue(
            "Expected anchor docked left of pole (< 0.45f) avoiding motorbike, got ${solution.anchor.cx}",
            solution.anchor.cx < 0.45f
        )
        assertEquals("him_tree_pole_lean", solution.rankedPoseIds.first())
    }

    @Test
    fun solve_heavyParkedMotorbikesBlockingHalfFrame_triggersClutterRescue() {
        val bike1 = DetectedSceneObject("motorcycle", 0.9f, 0.08f, 0.4f, 0.38f, 0.9f)
        val bike2 = DetectedSceneObject("motorcycle", 0.85f, 0.56f, 0.4f, 0.86f, 0.9f)

        val solution = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(bike1, bike2),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.22f, cy = 0.52f, h = 0.60f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "street_walkway",
            topSceneScore = 0.44f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )

        assertEquals(AffordanceKind.CLUTTER_RESCUE, solution.affordanceKind)
        assertEquals("her_portrait_side_glow", solution.rankedPoseIds.first())
        // Cleanest gap is between the two motorbikes (~0.45..0.52)
        assertEquals(0.47f, solution.anchor.cx, 0.08f)
    }

    @Test
    fun solve_cleanBenchAndHeatmapPeak_docksSittingAndDecodesOffCenterPeak() {
        val bench = DetectedSceneObject("bench", 0.80f, 0.54f, 0.52f, 0.82f, 0.78f)
        val seatSolution = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(bench),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "park_foliage",
            topSceneScore = 0.60f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.SIT_PROP, seatSolution.affordanceKind)
        assertEquals(0.68f, seatSolution.anchor.cx, 0.04f)
        assertEquals("her_sitting_ledge", seatSolution.rankedPoseIds.first())

        // Open scene with strong 7x7 heatmap peak at row=3, col=2 (cx ≈ 2.5/7 = 0.357f)
        val heatmap = FloatArray(49) { -3f }
        heatmap[3 * 7 + 2] = 4.0f
        val openSolution = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.52f, h = 0.58f),
            anchorHeatmap49 = heatmap,
            neuralTopPoseIds = listOf("him_hands_pocket"),
            topSceneId = "open_plaza",
            topSceneScore = 0.55f,
            subjectGroupCode = 1,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.FREE_STANDING, openSolution.affordanceKind)
        assertEquals(2.5f / 7f, openSolution.anchor.cx, 0.03f)
    }

    @Test
    fun anchorMotionTracker_cameraPansRightBySixPixels_tracksWorldLockedFeature() {
        val width = 224
        val height = 224
        val tracker = AnchorMotionTracker()
        val initialAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.50f, h = 0.56f)

        val frame0 = renderFrameWithFeatureAt(width, height, featureX = 112, featureY = 112)
        val res0 = tracker.update(
            argbPixels = frame0,
            width = width,
            height = height,
            targetAnchor = initialAnchor,
            affordanceKind = AffordanceKind.VERTICAL_LEAN
        )
        assertTrue(res0.isWorldLocked)
        assertEquals(0.50f, res0.anchor.cx, 0.01f)

        // Simulate hand shaking so the tree trunk shifts +7 px to the right (featureX = 119)
        val frame1 = renderFrameWithFeatureAt(width, height, featureX = 119, featureY = 112)
        val res1 = tracker.update(
            argbPixels = frame1,
            width = width,
            height = height,
            targetAnchor = initialAnchor,
            affordanceKind = AffordanceKind.VERTICAL_LEAN
        )
        assertTrue(res1.isWorldLocked)
        assertTrue(
            "Expected world-locked anchor to shift right (> 0.515f), got ${res1.anchor.cx}",
            res1.anchor.cx > 0.515f
        )
    }

    private fun renderFrameWithFeatureAt(
        width: Int,
        height: Int,
        featureX: Int,
        featureY: Int
    ): IntArray {
        val pixels = IntArray(width * height) { rgb(180, 185, 190) }
        for (y in (featureY - 24)..(featureY + 24)) {
            if (y !in 0 until height) continue
            for (x in (featureX - 5)..(featureX + 5)) {
                if (x !in 0 until width) continue
                val stripe = if ((y / 4) % 2 == 0) 28 else 72
                pixels[y * width + x] = rgb(stripe, stripe, stripe)
            }
        }
        return pixels
    }

    private fun rgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)
}
