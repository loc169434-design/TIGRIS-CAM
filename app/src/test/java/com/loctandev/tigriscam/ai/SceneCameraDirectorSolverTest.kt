package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.feature.camera.computeUprightCameraPitchRoll
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SceneCameraDirectorSolverTest {

    @Test
    fun computeUprightCameraPitchRoll_uprightTiltedRolledAndFlat_avoidsGimbalLock() {
        // 1. Upright level portrait: World Up in device coords = (0, 1, 0)
        val uprightMatrix = floatArrayOf(
            1f, 0f, 0f,
            0f, 0f, 1f,
            0f, 1f, 0f
        )
        val (pitch0, roll0) = computeUprightCameraPitchRoll(uprightMatrix)
        assertEquals(0f, pitch0, 0.05f)
        assertEquals(0f, roll0, 0.05f)

        // 2. Back camera tilted UP +12 deg: Uz = -sin(12 deg), Uy = cos(12 deg)
        val upRad = Math.toRadians(12.0)
        val tiltedUpMatrix = floatArrayOf(
            1f, 0f, 0f,
            0f, 0f, 1f,
            0f, cos(upRad).toFloat(), -sin(upRad).toFloat()
        )
        val (pitchUp, rollUp) = computeUprightCameraPitchRoll(tiltedUpMatrix)
        assertEquals(12f, pitchUp, 0.1f)
        assertEquals(0f, rollUp, 0.1f)

        // 3. Phone rolled clockwise +15 deg: Ux = -sin(15 deg), Uy = cos(15 deg)
        val rollRad = Math.toRadians(15.0)
        val rolledMatrix = floatArrayOf(
            1f, 0f, 0f,
            0f, 0f, 1f,
            -sin(rollRad).toFloat(), cos(rollRad).toFloat(), 0f
        )
        val (pitchRolled, rollClockwise) = computeUprightCameraPitchRoll(rolledMatrix)
        assertEquals(0f, pitchRolled, 0.1f)
        assertEquals(15f, rollClockwise, 0.1f)

        // 4. Flat on desk (screen up): World Up = (0, 0, +1) -> pitch = -90 deg, roll = 0 deg
        val flatMatrix = floatArrayOf(
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f
        )
        val (pitchFlat, rollFlat) = computeUprightCameraPitchRoll(flatMatrix)
        assertEquals(-90f, pitchFlat, 0.1f)
        assertEquals(0f, rollFlat, 0.1f)
    }

    @Test
    fun solve_distantVerticalPole_autoFillsMirroredLeanPoseAndZoomsIn() {
        val output = sampleOutput(
            topSceneId = "tree_pole_pillar",
            affordanceKind = AffordanceKind.VERTICAL_LEAN,
            anchor = NormalizedAnchor(cx = 0.41f, cy = 0.52f, h = 0.58f),
            verticalPropCx = 0.28f,
            verticalPropScore = 0.34f
        )

        val plan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = -6.0f,
            currentRollDeg = 5.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HIM
        )

        assertEquals("him_tree_pole_lean", plan.recommendedPoseId)
        assertTrue("Expected pole on left of subject to mirror lean pose", plan.isPoseMirrored)
        assertEquals(1.25f, plan.targetZoomRatio, 0.06f)
        assertFalse(plan.isCameraAngleMatched)
        assertTrue(plan.effectiveDeltaPitchDeg > 4.0f)
        assertTrue(plan.perspectiveRollZDeg < -2.0f)
    }

    @Test
    fun solve_cafeTableAlignedAngle_locksAngleMatchAndSelectsTableFocalLength() {
        val tableObj = DetectedSceneObject(
            category = "dining table",
            score = 0.78f,
            left = 0.18f,
            top = 0.56f,
            right = 0.82f,
            bottom = 0.92f
        )
        val output = sampleOutput(
            topSceneId = "cafe_table",
            affordanceKind = AffordanceKind.TABLE_INTERACT,
            detectedObjects = listOf(tableObj)
        )

        val plan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = -4.5f,
            currentRollDeg = 0.6f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER
        )

        assertEquals("her_cafe_chin_rest", plan.recommendedPoseId)
        assertEquals(1.35f, plan.targetZoomRatio, 0.06f)
        assertEquals(CameraZoomPreset.WIDE, plan.nearestZoomPreset)
        assertTrue(plan.isCameraAngleMatched)
        assertTrue(plan.cameraAngleBadgeVi.contains("Chuẩn góc cảnh"))
    }

    @Test
    fun solve_clutterRescue_switchesTo2xTelephotoAndPortraitPose() {
        val output = sampleOutput(
            topSceneId = "street_walkway",
            affordanceKind = AffordanceKind.CLUTTER_RESCUE
        )

        val plan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = 1.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = null
        )

        assertEquals("her_portrait_side_glow", plan.recommendedPoseId)
        assertEquals(2.0f, plan.targetZoomRatio, 0.01f)
        assertEquals(CameraZoomPreset.TELEPHOTO, plan.nearestZoomPreset)
    }

    @Test
    fun perspectiveGeometryAnalyzer_convergingTunnelRays_selectsPerspectivePoses() {
        val width = 96
        val height = 96
        val pixels = IntArray(width * height) { 0xFF181818.toInt() }
        val vpX = 48f
        val vpY = 38f
        // Draw crisp bright leading lines from 4 foreground/ceiling corners converging toward (48, 38)
        val corners = listOf(
            4f to 90f,
            92f to 90f,
            4f to 14f,
            92f to 14f,
            16f to 92f,
            80f to 92f
        )
        for ((x0, y0) in corners) {
            for (step in 0..80) {
                val t = step / 80f
                val px = (x0 + (vpX - x0) * t).toInt().coerceIn(1, width - 2)
                val py = (y0 + (vpY - y0) * t).toInt().coerceIn(1, height - 2)
                pixels[py * width + px] = 0xFFF2F2F2.toInt()
                pixels[py * width + px + 1] = 0xFFD0D0D0.toInt()
            }
        }

        val geometry = PerspectiveGeometryAnalyzer.analyzeArgb(pixels, width, height)
        assertTrue(
            "Expected strong perspective score, got ${geometry.convergenceScore}",
            geometry.hasStrongPerspective
        )
        assertEquals(0.50f, geometry.vanishingPointX ?: 0f, 0.14f)

        // DUO in tunnel perspective -> duo_pov_follow_me
        val tunnelOut = sampleOutput(
            topSceneId = "corridor_arch",
            affordanceKind = AffordanceKind.FREE_STANDING
        ).copy(perspectiveGeometry = geometry)
        val duoPlan = SceneCameraDirectorSolver.solve(
            output = tunnelOut,
            currentPitchDeg = 1.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.DUO
        )
        assertEquals("duo_pov_follow_me", duoPlan.recommendedPoseId)

        // High-angle camera posture (-10 deg) -> her_high_angle_look_up
        val highAnglePlan = SceneCameraDirectorSolver.solve(
            output = tunnelOut,
            currentPitchDeg = -10.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.1f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER
        )
        assertEquals("her_high_angle_look_up", highAnglePlan.recommendedPoseId)
        assertTrue(highAnglePlan.isCameraAngleMatched)

        // Low-angle hero posture (+6.5 deg) -> him_low_angle_stride
        val lowAnglePlan = SceneCameraDirectorSolver.solve(
            output = tunnelOut,
            currentPitchDeg = 6.5f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 0.9f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HIM
        )
        assertEquals("him_low_angle_stride", lowAnglePlan.recommendedPoseId)
        assertTrue(lowAnglePlan.isCameraAngleMatched)
    }

    @Test
    fun spatialAndTemporalSensitivity_sceneCutBookCupAndSingleMotorbike_snapsImmediately() {
        // 1. notifySceneCut() bypasses 1200ms hysteresis immediately on next frame
        val smoother = DirectorTemporalSmoother(alpha = 0.25f, hysteresisMs = 1200L)
        val firstPoses = FloatArray(DirectorTaxonomy.POSE_CLASSES.size) { -2f }.apply {
            this[0] = 5f
            this[1] = 4f
            this[2] = 3f
        }
        smoother.update(
            rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
            rawShotScaleLogits = FloatArray(3),
            rawPoseLogits = firstPoses,
            rawFilterLogits = FloatArray(6),
            rawCameraReg = FloatArray(6),
            timestampMs = 100L
        )
        smoother.notifySceneCut()
        val cutPoses = FloatArray(DirectorTaxonomy.POSE_CLASSES.size) { -2f }.apply {
            this[26] = 6f // her_cafe_hold_cup
            this[30] = 5f // her_reading_book_cafe
            this[35] = 4f // her_motorbike_hip_lean
        }
        val snapped = smoother.update(
            rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
            rawShotScaleLogits = FloatArray(3),
            rawPoseLogits = cutPoses,
            rawFilterLogits = FloatArray(6),
            rawCameraReg = FloatArray(6),
            timestampMs = 155L
        )
        assertEquals("her_cafe_hold_cup", snapped.topPoseIds.first())

        // 2. Single hero parked motorbike -> VEHICLE_SIDE affordance & her_motorbike_hip_lean
        val oneScooter = DetectedSceneObject("motorcycle", 0.72f, 0.14f, 0.42f, 0.44f, 0.88f)
        val bikeSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(oneScooter),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "street_walkway",
            topSceneScore = 0.55f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertEquals(AffordanceKind.VEHICLE_SIDE, bikeSol.affordanceKind)
        assertEquals("her_motorbike_hip_lean", bikeSol.rankedPoseIds.first())

        // 3. Book / laptop -> BOOK_WORKSPACE affordance & her_reading_book_cafe
        val bookObj = DetectedSceneObject("book", 0.68f, 0.36f, 0.58f, 0.62f, 0.80f)
        val bookSol = SpatialAffordanceSolver.solve(
            detectedObjects = listOf(bookObj),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_standing_hip"),
            topSceneId = "cafe_table",
            topSceneScore = 0.52f,
            subjectGroupCode = 0,
            zoomRatio = 1.2f
        )
        assertEquals(AffordanceKind.BOOK_WORKSPACE, bookSol.affordanceKind)
        assertEquals("her_reading_book_cafe", bookSol.rankedPoseIds.first())
    }

    private fun sampleOutput(
        topSceneId: String,
        affordanceKind: AffordanceKind,
        anchor: NormalizedAnchor = NormalizedAnchor(cx = 0.5f, cy = 0.52f, h = 0.56f),
        verticalPropCx: Float? = null,
        verticalPropScore: Float = 0f,
        detectedObjects: List<DetectedSceneObject> = emptyList()
    ): DirectorFrameOutput = DirectorFrameOutput(
        timestampMs = 2_000L,
        topSceneId = topSceneId,
        topSceneScore = 0.72f,
        sceneScores = List(DirectorTaxonomy.SCENE_CLASSES.size) { 0.07f },
        shotScale = DirectorShotScale.HALF_BODY,
        shotScaleScore = 0.80f,
        topPoseIds = listOf("her_standing_hip", "him_hands_pocket"),
        topPoseScores = listOf(0.75f, 0.65f),
        recommendedFilterId = "portra_velvet",
        recommendedFilterScore = 0.68f,
        deltaPitchDeg = 0f,
        deltaRollDeg = 0f,
        deltaZoomLog2 = 0f,
        anchor = anchor,
        poseMatchScore = 0.5f,
        perception = MediaPipePerception(
            personCount = 1,
            detectedObjects = detectedObjects
        ),
        autoShutterStatus = AutoShutterStatus(),
        inferenceLatencyMs = 5.0f,
        aiFps = 10.0f,
        isThrottled = false,
        verticalPropCx = verticalPropCx,
        verticalPropScore = verticalPropScore,
        affordanceKind = affordanceKind
    )
}
