package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.ui.pose.computePoseOverlayBounds
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ObjectContactDockerAndScaleTest {

    @Test
    fun solve_distantPoleAtEightMeters_scalesSilhouetteDownBelowFirstFloor() {
        val farNeuralAnchor = NormalizedAnchor(cx = 0.42f, cy = 0.72f, h = 0.27f)
        val solution = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(
                propCx = 0.32f,
                propScore = 0.68f,
                propBaseY = 0.86f,
                propWidthFraction = 0.032f,
                groundLineY = 0.86f
            ),
            neuralAnchor = farNeuralAnchor,
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean", "her_standing_hip"),
            topSceneId = "tree_pole_pillar",
            topSceneScore = 0.75f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )

        assertEquals(AffordanceKind.VERTICAL_LEAN, solution.affordanceKind)
        assertTrue(
            "Distant 8m pole silhouette must stay small (<0.38), got ${solution.anchor.h}",
            solution.anchor.h in 0.22f..0.38f
        )
    }

    @Test
    fun solve_closePoleAtTwoMeters_scalesSilhouetteUpRealistically() {
        val nearNeuralAnchor = NormalizedAnchor(cx = 0.45f, cy = 0.58f, h = 0.72f)
        val solution = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(
                propCx = 0.28f,
                propScore = 0.82f,
                propBaseY = 0.95f,
                propWidthFraction = 0.095f,
                groundLineY = 0.95f
            ),
            neuralAnchor = nearNeuralAnchor,
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean"),
            topSceneId = "tree_pole_pillar",
            topSceneScore = 0.80f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )

        assertEquals(AffordanceKind.VERTICAL_LEAN, solution.affordanceKind)
        assertTrue(
            "Close 2m pillar silhouette must scale tall (>=0.72), got ${solution.anchor.h}",
            solution.anchor.h >= 0.72f
        )
    }

    @Test
    fun solve_foregroundTallCoupleOnRooftop_preservesNinetyPercentHeightAndIgnoresRailingBench() {
        val landmarks = List(33) { idx ->
            when (idx) {
                0 -> PoseLandmarkPoint(x = 0.44f, y = 0.07f, visibility = 0.95f)
                11 -> PoseLandmarkPoint(x = 0.34f, y = 0.18f, visibility = 0.95f)
                12 -> PoseLandmarkPoint(x = 0.54f, y = 0.18f, visibility = 0.95f)
                25 -> PoseLandmarkPoint(x = 0.38f, y = 0.72f, visibility = 0.90f)
                26 -> PoseLandmarkPoint(x = 0.50f, y = 0.72f, visibility = 0.90f)
                27 -> PoseLandmarkPoint(x = 0.38f, y = 0.94f, visibility = 0.92f)
                28 -> PoseLandmarkPoint(x = 0.52f, y = 0.94f, visibility = 0.92f)
                else -> PoseLandmarkPoint(x = 0.45f, y = 0.50f, visibility = 0.88f)
            }
        }
        val objects = listOf(
            DetectedSceneObject("person", 0.92f, 0.20f, 0.03f, 0.54f, 0.96f),
            DetectedSceneObject("person", 0.90f, 0.48f, 0.05f, 0.78f, 0.96f),
            // False-positive bench detection on background balcony railing
            DetectedSceneObject("bench", 0.52f, 0.10f, 0.62f, 0.80f, 0.92f)
        )

        val solution = SpatialAffordanceSolver.solve(
            detectedObjects = objects,
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.50f, h = 0.88f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("duo_lean_shoulder", "duo_holding_hands"),
            topSceneId = "rooftop_skyline",
            topSceneScore = 0.70f,
            subjectGroupCode = 2,
            zoomRatio = 1.0f,
            poseLandmarks = listOf(landmarks)
        )

        assertEquals(AffordanceKind.FREE_STANDING, solution.affordanceKind)
        assertTrue(
            "Foreground rooftop couple must retain >=0.88 height, got ${solution.anchor.h}",
            solution.anchor.h >= 0.88f
        )

        val closeBlend = ((solution.anchor.h - 0.72f) / 0.16f).coerceIn(0f, 1f)
        val effectiveTopPx = 180f * (1f - 0.78f * closeBlend)
        val overlayBounds = computePoseOverlayBounds(
            viewportWidthPx = 1080f,
            viewportHeightPx = 1920f,
            bitmapWidth = 594,
            bitmapHeight = 1280,
            heightFraction = solution.anchor.h,
            anchorCx = solution.anchor.cx,
            anchorCy = solution.anchor.cy,
            topInsetPx = effectiveTopPx,
            bottomInsetPx = 20f,
            sideInsetPx = 32f
        )
        assertNotNull(overlayBounds)
        val ratio = overlayBounds!!.heightPx / 1920f
        assertTrue(
            "Rendered overlay height must exceed 88% of viewport, got $ratio",
            ratio >= 0.88f
        )
    }

    @Test
    fun dockPoseToScene_vespaOnRightSidewalk_alignsMirroredHipDirectlyOntoSaddle() {
        val vespaRight = DetectedSceneObject(
            category = "motorcycle",
            score = 0.88f,
            left = 0.37f,
            top = 0.38f,
            right = 0.83f,
            bottom = 0.99f
        )
        val docked = ObjectContactDocker.dockPoseToScene(
            poseId = "her_motorbike_hip_lean",
            baseAnchor = NormalizedAnchor(cx = 0.35f, cy = 0.56f, h = 0.56f),
            affordanceKind = AffordanceKind.VEHICLE_SIDE,
            detectedObjects = listOf(vespaRight),
            verticalPropCx = vespaRight.centerX,
            neuralBodyH = 0.54f,
            viewportAspect = 0.5625f
        )

        assertEquals(true, docked.isMirrored)
        assertNotNull(docked.contactTargetXy)
        val (targetSaddleX, targetSaddleY) = docked.contactTargetXy!!

        // Verify mirrored hip contact (1 - 0.22 = 0.78, v = 0.46) lands on (targetSaddleX, targetSaddleY)
        val spec = ObjectContactDocker.specForPose("her_motorbike_hip_lean")!!
        val effU = 1f - spec.contactU
        val drawWidthNorm = docked.anchor.h * (spec.pngAspect / 0.5625f)
        val renderedHipX = docked.anchor.cx + (effU - 0.50f) * drawWidthNorm
        val renderedHipY = docked.anchor.cy + (spec.contactV - 0.50f) * docked.anchor.h

        assertEquals(targetSaddleX, renderedHipX, 0.015f)
        assertEquals(targetSaddleY, renderedHipY, 0.015f)
    }

    @Test
    fun dockPoseToScene_vespaOnLeftSidewalk_standsOnRightAndFacesLeftIntoSaddle() {
        val vespaLeft = DetectedSceneObject(
            category = "motorcycle",
            score = 0.86f,
            left = 0.14f,
            top = 0.42f,
            right = 0.54f,
            bottom = 0.92f
        )
        val docked = ObjectContactDocker.dockPoseToScene(
            poseId = "her_motorbike_hip_lean",
            baseAnchor = NormalizedAnchor(cx = 0.62f, cy = 0.58f, h = 0.52f),
            affordanceKind = AffordanceKind.VEHICLE_SIDE,
            detectedObjects = listOf(vespaLeft),
            verticalPropCx = vespaLeft.centerX,
            neuralBodyH = 0.50f,
            viewportAspect = 0.5625f
        )

        assertFalse(docked.isMirrored ?: true)
        assertTrue("Subject must stand on open right sidewalk (>0.50)", docked.anchor.cx > 0.50f)
    }

    @Test
    fun solve_grandStaircaseWithStrongPerspective_preservesSmallDepthScaleInsteadOfInflating() {
        val frameOutput = DirectorFrameOutput(
            timestampMs = 1000L,
            topSceneId = "stairs_steps",
            topSceneScore = 0.78f,
            sceneScores = List(20) { if (it == 1) 0.78f else 0.01f },
            shotScale = DirectorShotScale.FULL_BODY,
            shotScaleScore = 0.85f,
            topPoseIds = listOf("her_low_angle_stride", "her_stairs_sit_knees"),
            topPoseScores = listOf(0.82f, 0.74f),
            recommendedFilterId = "tiger_gold_200",
            recommendedFilterScore = 0.65f,
            deltaPitchDeg = 1.5f,
            deltaRollDeg = 0f,
            deltaZoomLog2 = 0f,
            anchor = NormalizedAnchor(cx = 0.50f, cy = 0.68f, h = 0.39f),
            poseMatchScore = 0f,
            perception = MediaPipePerception(),
            autoShutterStatus = AutoShutterStatus(),
            inferenceLatencyMs = 6.0f,
            aiFps = 12f,
            isThrottled = false,
            affordanceKind = AffordanceKind.FREE_STANDING,
            perspectiveGeometry = PerspectiveGeometry(
                vanishingPointX = 0.50f,
                vanishingPointY = 0.24f,
                convergenceScore = 0.82f,
                dominantSide = PerspectiveSide.TUNNEL_CENTER
            ),
            neuralBodyH = 0.39f
        )

        val plan = SceneCameraDirectorSolver.solve(
            output = frameOutput,
            currentPitchDeg = 3.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 3.0f,
            preferredCategory = PoseCategory.HER,
            activeManualPoseId = "her_low_angle_stride"
        )

        assertTrue(
            "Grand staircase must preserve 0.39 depth scale, got ${plan.groundedAnchor.h}",
            plan.groundedAnchor.h <= 0.43f
        )
    }

    @Test
    fun anchorMotionTracker_acrossFarAndCloseupFrames_neverClampsToLegacyRange() {
        val tracker = AnchorMotionTracker()
        val pixels = IntArray(224 * 224) { i ->
            val x = i % 224
            val y = i / 224
            val v = ((x * 3 + y * 5) and 0xFF)
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }

        val farTarget = NormalizedAnchor(cx = 0.36f, cy = 0.76f, h = 0.24f)
        tracker.update(pixels, 224, 224, farTarget, AffordanceKind.VERTICAL_LEAN)
        val farFrame2 = tracker.update(pixels, 224, 224, farTarget, AffordanceKind.VERTICAL_LEAN)
        assertEquals(0.24f, farFrame2.anchor.h, 0.02f)
        assertEquals(0.76f, farFrame2.anchor.cy, 0.02f)

        val closeTarget = NormalizedAnchor(cx = 0.50f, cy = 0.50f, h = 0.91f)
        tracker.update(pixels, 224, 224, closeTarget, AffordanceKind.FREE_STANDING)
        val closeFrame2 = tracker.update(
            pixels,
            224,
            224,
            closeTarget,
            AffordanceKind.FREE_STANDING
        )
        assertEquals(0.91f, closeFrame2.anchor.h, 0.02f)
    }

    @Test
    fun solve_singleWideSideProfileCar_neverTriggersClutterRescueAndSupportsBothCarPoses() {
        val wideCar = DetectedSceneObject(
            category = "car",
            score = 0.90f,
            left = 0.01f,
            top = 0.34f,
            right = 0.99f,
            bottom = 0.90f
        )
        val fullCarSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(wideCar),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.56f, h = 0.62f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "street_walkway",
            topSceneScore = 0.58f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.VEHICLE_SIDE, fullCarSol.affordanceKind)
        assertEquals("car", fullCarSol.primaryPropLabel)
        assertEquals("her_car_hood_casual_lean", fullCarSol.rankedPoseIds.first())
        assertTrue(fullCarSol.rankedPoseIds.contains("her_car_window_portrait"))

        val zoomedCarPortraitSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(wideCar),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.56f, h = 0.66f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "street_walkway",
            topSceneScore = 0.58f,
            subjectGroupCode = 0,
            zoomRatio = 1.40f
        )
        assertEquals(AffordanceKind.VEHICLE_SIDE, zoomedCarPortraitSol.affordanceKind)
        assertEquals("her_car_window_portrait", zoomedCarPortraitSol.rankedPoseIds.first())
    }

    @Test
    fun solve_vintageBicycleAndBistroChairTable_selectContextMatchedPosesAnd3dFacing() {
        // 1. Vintage bicycle outside flower shop -> her_bicycle_basket_stand (never 45-deg biker lean)
        val bicycle = DetectedSceneObject(
            category = "bicycle",
            score = 0.85f,
            left = 0.54f,
            top = 0.28f,
            right = 0.96f,
            bottom = 0.92f
        )
        val bikeSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(bicycle),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.42f, cy = 0.54f, h = 0.68f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "doorway_shopfront",
            topSceneScore = 0.60f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.VEHICLE_SIDE, bikeSol.affordanceKind)
        assertEquals("bicycle", bikeSol.primaryPropLabel)
        assertEquals("her_bicycle_basket_stand", bikeSol.rankedPoseIds.first())

        // 2. Bistro round table on LEFT + rattan chair on RIGHT -> face LEFT toward table!
        val tableLeft = DetectedSceneObject("dining table", 0.80f, 0.26f, 0.43f, 0.58f, 0.86f)
        val chairRight = DetectedSceneObject("chair", 0.84f, 0.48f, 0.35f, 0.76f, 0.82f)
        val facesLeft = ObjectContactDocker.inferSeatFacesLeft(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(tableLeft, chairRight)
        )
        assertEquals(true, facesLeft)

        val cafeSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(tableLeft, chairRight),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.56f, cy = 0.56f, h = 0.64f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "cafe_table",
            topSceneScore = 0.74f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f,
            seatFacesLeft = facesLeft
        )
        assertEquals(AffordanceKind.TABLE_INTERACT, cafeSol.affordanceKind)
        assertEquals("bistro_chair_table", cafeSol.primaryPropLabel)
        assertEquals("her_cafe_chair_table_sit", cafeSol.rankedPoseIds.first())
    }

    @Test
    fun solve_shortFiveStepPorchEntrance_recommendsCenteredSeatedStepsAtEyeLevel() {
        val shortStepsProp = VerticalPropDetection(stairRiserCount = 5, groundLineY = 0.93f)
        val porchSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = shortStepsProp,
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.60f, h = 0.60f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_low_angle_stride"),
            topSceneId = "stairs_steps",
            topSceneScore = 0.70f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.SIT_PROP, porchSol.affordanceKind)
        assertEquals("porch_steps", porchSol.primaryPropLabel)
        assertEquals("her_stairs_sit_knees", porchSol.rankedPoseIds.first())
    }
}
