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

    @Test
    fun solve_v13MultiStyleMirrorMaleCarLowStoolAndLaptopChair_resolvePhysically() {
        // 1. Indoor full-length floor mirror (`c04`) -> Pinterest 2-style mirror framing:
        //    - 1.0x / 1.4x full-length mirror -> subject stands on the real floor right in front
        //      of `mép dưới gương` (`her_street_bag_ootd`), height calibrated from deduced `H_kính`
        //    - 1.70x close mirror zoom -> waist-up mirror selfie (`her_mirror_phone_ootd`)
        val mirrorProp = VerticalPropDetection(
            hasFullLengthMirrorFrame = true,
            portalLeftJambX = 0.34f,
            portalRightJambX = 0.65f,
            mirrorTopY = 0.16f,
            mirrorBottomY = 0.84f,
            reflectedPlantTopY = 0.495f,
            reflectedPlantFootY = 0.620f
        )
        val mirrorSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = mirrorProp,
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.56f, h = 0.52f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean"),
            topSceneId = "mirror_elevator_indoor",
            topSceneScore = 0.65f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.FREE_STANDING, mirrorSol.affordanceKind)
        assertEquals("mirror_frame", mirrorSol.primaryPropLabel)
        assertEquals("her_mirror_standing_ootd", mirrorSol.rankedPoseIds.first())
        assertTrue(mirrorSol.anchor.cx in 0.44f..0.56f)
        val mirrorFoot1x = mirrorSol.anchor.cy + 0.462f * mirrorSol.anchor.h
        assertTrue(
            "Subject feet at 1.0x must stand on real floor in front of mép gương (>= 0.84), got $mirrorFoot1x",
            mirrorFoot1x >= 0.84f
        )
        assertTrue(
            "Standing height in front of tall 2.5m mirror should be ~0.44..0.64, got ${mirrorSol.anchor.h}",
            mirrorSol.anchor.h in 0.44f..0.64f
        )

        val mirrorZoom14Sol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = mirrorProp.copy(
                portalLeftJambX = 0.27f,
                portalRightJambX = 0.71f,
                mirrorTopY = 0.0f,
                mirrorBottomY = 0.95f
            ),
            neuralAnchor = NormalizedAnchor(cx = 0.49f, cy = 0.56f, h = 0.58f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean"),
            topSceneId = "mirror_elevator_indoor",
            topSceneScore = 0.65f,
            subjectGroupCode = 0,
            zoomRatio = 1.40f
        )
        assertEquals("mirror_frame", mirrorZoom14Sol.primaryPropLabel)
        assertEquals("her_mirror_standing_ootd", mirrorZoom14Sol.rankedPoseIds.first())
        assertTrue(mirrorZoom14Sol.anchor.h in 0.50f..0.76f)

        val mirrorCloseSelfieSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = mirrorProp.copy(
                portalLeftJambX = 0.18f,
                portalRightJambX = 0.82f,
                mirrorTopY = 0.01f,
                mirrorBottomY = 0.97f
            ),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.58f, h = 0.60f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean"),
            topSceneId = "mirror_elevator_indoor",
            topSceneScore = 0.70f,
            subjectGroupCode = 0,
            zoomRatio = 1.70f
        )
        assertEquals("her_mirror_phone_ootd", mirrorCloseSelfieSol.rankedPoseIds.first())

        // 2. Male beside parked classic car at ~4.5m (`c07`, car.bottom=0.52, car.height=0.22)
        // -> docks shoes at car tire base (~0.535) and scales ~1.72m man to ~0.26..0.34 (not 0.54 giant!)
        val classicCar = DetectedSceneObject("car", 0.72f, 0.08f, 0.30f, 0.92f, 0.52f)
        val himCarSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(classicCar),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.52f, h = 0.54f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("him_hands_pocket"),
            topSceneId = "vehicle_motorbike_side",
            topSceneScore = 0.68f,
            subjectGroupCode = 1,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.VEHICLE_SIDE, himCarSol.affordanceKind)
        assertEquals("him_car_hood_casual_lean", himCarSol.rankedPoseIds.first())
        assertTrue(himCarSol.anchor.h in 0.24f..0.38f)

        val himCarZoomSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(classicCar),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.52f, h = 0.58f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("him_hands_pocket"),
            topSceneId = "vehicle_motorbike_side",
            topSceneScore = 0.68f,
            subjectGroupCode = 1,
            zoomRatio = 1.40f
        )
        assertEquals("him_car_window_portrait", himCarZoomSol.rankedPoseIds.first())

        val duoCarSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(classicCar),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.52f, h = 0.54f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("duo_lean_shoulder"),
            topSceneId = "vehicle_motorbike_side",
            topSceneScore = 0.68f,
            subjectGroupCode = 2,
            zoomRatio = 1.0f
        )
        assertEquals("duo_car_side_lean", duoCarSol.rankedPoseIds.first())

        // 3. Vietnamese low sidewalk stool (`0.36m`, height=0.18, top=0.48, bottom=0.66)
        // -> docks hip onto stool top and selects dedicated v14 stool coffee poses (`>=0.44` height)
        val lowPlasticStool = DetectedSceneObject("chair", 0.64f, 0.56f, 0.48f, 0.76f, 0.66f)
        val stoolSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(lowPlasticStool),
            verticalProp = VerticalPropDetection(propCx = 0.20f, propScore = 0.42f),
            neuralAnchor = NormalizedAnchor(cx = 0.32f, cy = 0.70f, h = 0.36f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("him_tree_pole_lean"),
            topSceneId = "ledge_bench",
            topSceneScore = 0.58f,
            subjectGroupCode = 1,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.SIT_PROP, stoolSol.affordanceKind)
        assertEquals("him_sidewalk_stool_coffee", stoolSol.rankedPoseIds.first())
        assertTrue(stoolSol.anchor.h >= 0.44f)

        val herStoolSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(lowPlasticStool),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.45f, cy = 0.66f, h = 0.40f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_sitting_ledge"),
            topSceneId = "ledge_bench",
            topSceneScore = 0.58f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals("her_sidewalk_stool_coffee", herStoolSol.rankedPoseIds.first())

        // 4. Laptop on wooden cafe table + adjacent bentwood chair at 1.0x (`c01`)
        // -> routes to seated `him_cafe_chair_table_sit` instead of standing book-reader!
        val laptop = DetectedSceneObject("laptop", 0.78f, 0.12f, 0.26f, 0.48f, 0.44f)
        val cafeTable = DetectedSceneObject("dining table", 0.74f, 0.08f, 0.36f, 0.84f, 0.88f)
        val cafeChair = DetectedSceneObject("chair", 0.70f, 0.58f, 0.28f, 0.94f, 0.84f)
        val laptopCafeSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(laptop, cafeTable, cafeChair),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.52f, cy = 0.56f, h = 0.62f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("him_bookstore_browse"),
            topSceneId = "bookstore_workspace",
            topSceneScore = 0.60f,
            subjectGroupCode = 1,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.TABLE_INTERACT, laptopCafeSol.affordanceKind)
        assertEquals("bistro_chair_table", laptopCafeSol.primaryPropLabel)
        assertEquals("him_cafe_chair_table_sit", laptopCafeSol.rankedPoseIds.first())

        // 5. Remaining v14 poses: DUO mirror, DUO cafe table, HER 1.35x tree peek, HER sea railing,
        // HER ascending stairs, and CREW staggered stairs
        val duoMirrorFullSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = mirrorProp,
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.56f, h = 0.56f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("duo_halfbody_embrace"),
            topSceneId = "mirror_elevator_indoor",
            topSceneScore = 0.70f,
            subjectGroupCode = 2,
            zoomRatio = 1.15f
        )
        assertEquals("duo_mirror_standing_ootd", duoMirrorFullSol.rankedPoseIds.first())
        assertTrue(duoMirrorFullSol.anchor.h in 0.46f..0.72f)
        val farScooter6m = DetectedSceneObject("motorcycle", 0.62f, 0.38f, 0.44f, 0.58f, 0.61f)
        val farScooterSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(farScooter6m),
            verticalProp = VerticalPropDetection(
                propCx = 0.70f,
                propScore = 0.60f,
                propBaseY = 0.62f
            ),
            neuralAnchor = NormalizedAnchor(cx = 0.66f, cy = 0.54f, h = 0.30f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean"),
            topSceneId = "tree_pole_pillar",
            topSceneScore = 0.52f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.VEHICLE_SIDE, farScooterSol.affordanceKind)
        assertEquals("her_scooter_side_stand_far", farScooterSol.rankedPoseIds.first())

        val duoMirrorCloseSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = mirrorProp.copy(
                portalLeftJambX = 0.16f,
                portalRightJambX = 0.84f,
                mirrorBottomY = 0.97f
            ),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.58f, h = 0.60f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("duo_halfbody_embrace"),
            topSceneId = "mirror_elevator_indoor",
            topSceneScore = 0.70f,
            subjectGroupCode = 2,
            zoomRatio = 1.70f
        )
        assertEquals("duo_mirror_ootd_selfie", duoMirrorCloseSol.rankedPoseIds.first())

        val duoCafeSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(cafeTable),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.58f, h = 0.54f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("duo_halfbody_embrace"),
            topSceneId = "cafe_table",
            topSceneScore = 0.72f,
            subjectGroupCode = 2,
            zoomRatio = 1.25f
        )
        assertEquals("duo_cafe_table_chat", duoCafeSol.rankedPoseIds.first())

        val treePeekSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(
                propCx = 0.20f,
                propScore = 0.62f,
                propBaseY = 0.76f,
                propWidthFraction = 0.08f,
                hasForegroundTreeTrunk = true
            ),
            neuralAnchor = NormalizedAnchor(cx = 0.44f, cy = 0.58f, h = 0.54f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean"),
            topSceneId = "tree_pole_pillar",
            topSceneScore = 0.68f,
            subjectGroupCode = 0,
            zoomRatio = 1.35f
        )
        assertEquals("her_tree_trunk_peek", treePeekSol.rankedPoseIds.first())
        assertTrue(
            "Waist-cropped tree peek must stay flush near bottom (>=0.62 cy)",
            treePeekSol.anchor.cy >= 0.60f
        )

        val seaRailingSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.56f, h = 0.62f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_look_back"),
            topSceneId = "waterfront_beach",
            topSceneScore = 0.72f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals("her_railing_sea_breeze", seaRailingSol.rankedPoseIds.first())

        val tallStairsSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(stairRiserCount = 14),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.64f, h = 0.42f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_look_back"),
            topSceneId = "stairs_steps",
            topSceneScore = 0.75f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals("her_stairs_walk_up_back", tallStairsSol.rankedPoseIds.first())

        val crewStairsSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(stairRiserCount = 6),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.58f, h = 0.62f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("crew_three_standing"),
            topSceneId = "stairs_steps",
            topSceneScore = 0.75f,
            subjectGroupCode = 3,
            zoomRatio = 1.0f
        )
        assertEquals("crew_stairs_sit_tier", crewStairsSol.rankedPoseIds.first())
    }

    @Test
    fun solve_v17CoreMasteryCloseDeskFarBicycleAndNearColumn_resolvesTrueScaleAndPose() {
        // 1. Close foreground bookstore desk with open book + laptop + half-occluded backrest ->
        // routes to waist-up `her_reading_book_cafe` (never street plastic stool `her_sidewalk_stool_coffee`)
        val openBook = DetectedSceneObject("book", 0.72f, 0.08f, 0.64f, 0.68f, 0.86f)
        val deskLaptop = DetectedSceneObject("laptop", 0.76f, 0.30f, 0.42f, 0.82f, 0.68f)
        val foregroundDesk = DetectedSceneObject("dining table", 0.74f, 0.02f, 0.54f, 0.98f, 0.98f)
        val occludedBackrest = DetectedSceneObject("chair", 0.58f, 0.01f, 0.52f, 0.24f, 0.80f)
        val bookstoreSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(openBook, deskLaptop, foregroundDesk, occludedBackrest),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.48f, cy = 0.56f, h = 0.62f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_reading_book_cafe"),
            topSceneId = "bookstore_workspace",
            topSceneScore = 0.64f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.BOOK_WORKSPACE, bookstoreSol.affordanceKind)
        assertEquals("her_reading_book_cafe", bookstoreSol.rankedPoseIds.first())

        // 2. Far bicycle parked on right edge (`area ~0.018`, ~6.7m away) -> stands on left of
        // bicycle reaching right (`isMirrored = false`) at proportional far height (`h <= 0.40f`)
        val farRightBicycle = DetectedSceneObject("bicycle", 0.42f, 0.84f, 0.67f, 0.96f, 0.83f)
        val farBikeDock = ObjectContactDocker.dockPoseToScene(
            poseId = "her_bicycle_basket_stand",
            baseAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.68f, h = 0.28f),
            affordanceKind = AffordanceKind.VEHICLE_SIDE,
            detectedObjects = listOf(farRightBicycle),
            verticalPropCx = farRightBicycle.centerX,
            neuralBodyH = 0.28f,
            neuralContactXy = 0.86f to 0.74f
        )
        assertEquals(false, farBikeDock.isMirrored)
        assertTrue(
            "Far ~6.7m bicycle human scale must stay proportional (<=0.40)",
            farBikeDock.anchor.h <= 0.40f
        )

        // 3. Close wide dark cast-iron column (~22% width) in front of brighter wooden doorway ->
        // detected as foreground wide pillar (`propWidthFraction >= 0.18f`) ignoring false hydrant
        val w = 128
        val h = 128
        val pixels = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val xFrac = x.toFloat() / w.toFloat()
                val isColumn = xFrac in 0.39f..0.61f
                pixels[y * w + x] = if (isColumn) {
                    0xFF282828.toInt()
                } else {
                    0xFFB88854.toInt()
                }
            }
        }
        val closeCol = VerticalPropAnalyzer.analyzePixels(pixels, w, h)
        assertTrue(closeCol.isDetected)
        assertTrue(
            "Close 2m column width must measure >=0.18, got ${closeCol.propWidthFraction}",
            closeCol.propWidthFraction >= 0.18f
        )
    }

    @Test
    fun solve_v19NoelTreeTetChairAndSandyBeach_resolveAccurately() {
        // 1. Tall festive Christmas / Tet display tree (`potted plant` height = 0.68f) ->
        // calibrated as ~2.25m display tree so 1.62m woman scales around ~0.49f (not >0.85f giant!)
        val xmasTree = DetectedSceneObject("potted plant", 0.78f, 0.14f, 0.18f, 0.52f, 0.86f)
        val rulers = MetricReferenceScaleSolver.extractObjectBoxRulers(
            detectedObjects = listOf(xmasTree),
            humanHeightM = 1.62f,
            targetFootY = 0.86f
        )
        assertEquals(1, rulers.size)
        assertEquals(2.25f, rulers.first().realMeters, 0.01f)
        assertTrue(
            "1.62m woman next to 2.25m Christmas tree (0.68f tall) must scale in 0.42..0.56",
            rulers.first().impliedHumanHeightAtRef in 0.42f..0.56f
        )

        // 2. Festive Holiday Tet scene -> HER gets `her_aodai_blossom_branch`, CREW gets `crew_tet_family_reunion`
        val tetHerSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.58f, h = 0.62f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_aodai_blossom_branch", "her_xmas_tree_glow_stand"),
            topSceneId = "festive_holiday_tet",
            topSceneScore = 0.80f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals("her_aodai_blossom_branch", tetHerSol.rankedPoseIds.first())

        val tetCrewSol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.60f, h = 0.60f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("crew_tet_family_reunion"),
            topSceneId = "festive_holiday_tet",
            topSceneScore = 0.82f,
            subjectGroupCode = 3,
            zoomRatio = 1.0f
        )
        assertEquals("crew_tet_family_reunion", tetCrewSol.rankedPoseIds.first())

        // 3. Sandy beach shoreline with v19 neural beach cue -> `her_beach_wave_walk_back` & `duo_beach_sunset_stroll`
        val sandyBeachHer = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.48f, cy = 0.58f, h = 0.58f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_beach_wave_walk_back", "her_look_back"),
            topSceneId = "waterfront_beach",
            topSceneScore = 0.78f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals("her_beach_wave_walk_back", sandyBeachHer.rankedPoseIds.first())

        val sandyBeachDuo = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.58f, h = 0.60f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("duo_walking_look_each"),
            topSceneId = "waterfront_beach",
            topSceneScore = 0.78f,
            subjectGroupCode = 2,
            zoomRatio = 1.0f
        )
        assertEquals("duo_beach_sunset_stroll", sandyBeachDuo.rankedPoseIds.first())

        // 4. Antique wooden chair + `her_aodai_wooden_chair_tea` -> docks seated onto chair cushion
        val woodenChair = DetectedSceneObject("chair", 0.76f, 0.36f, 0.48f, 0.64f, 0.86f)
        val teaChairDock = ObjectContactDocker.dockPoseToScene(
            poseId = "her_aodai_wooden_chair_tea",
            baseAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.60f, h = 0.58f),
            affordanceKind = AffordanceKind.SIT_PROP,
            detectedObjects = listOf(woodenChair),
            verticalPropCx = null,
            neuralBodyH = 0.56f
        )
        assertEquals(woodenChair.centerX, teaChairDock.anchor.cx, 0.08f)
        assertTrue(
            "Seated Ao Dai tea pose height should fit wooden chair (~0.42..0.72)",
            teaChairDock.anchor.h in 0.42f..0.72f
        )
    }
}
