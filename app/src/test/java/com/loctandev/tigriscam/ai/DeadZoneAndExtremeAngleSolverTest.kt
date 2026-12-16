package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.data.pose.PoseCategory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DeadZoneAndExtremeAngleSolverTest {

    @Test
    fun analyzeAndSolve_pitchBlackCoveredLens_triggersUnshootableBlockedAndSuppressesOverlay() {
        val width = 64
        val height = 64
        val darkPixels = IntArray(width * height) { argb(4, 5, 4) }

        val decision = DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
            argbPixels = darkPixels,
            width = width,
            height = height,
            pitchDeg = 0f,
            rollDeg = 0f,
            subjectGroupCode = 0,
            detectedObjects = emptyList(),
            affordanceKind = AffordanceKind.FREE_STANDING,
            obstacleCoverage = 0f,
            estimatedDistanceMeters = 3.0f
        )

        assertEquals(DeadZoneTriageMode.UNSHOOTABLE_BLOCKED, decision.mode)
        assertTrue(decision.shouldSuppressPoseOverlay)
        assertEquals(DeadZoneAndExtremeAngleSolver.BADGE_DARK_BLOCKED_VI, decision.deadZoneBadgeVi)
        assertNull(decision.recommendedPoseId)
    }

    @Test
    fun analyzeAndSolve_blownOutWhiteGlareAndCloseBlankWallAndExtremeRoll_blocksPoseOverlay() {
        val width = 64
        val height = 64

        // (b) Pure white blown-out glare
        val whitePixels = IntArray(width * height) { argb(251, 252, 250) }
        val glareDecision = DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
            argbPixels = whitePixels,
            width = width,
            height = height,
            pitchDeg = 2f,
            rollDeg = 0f,
            subjectGroupCode = 0,
            detectedObjects = emptyList(),
            affordanceKind = AffordanceKind.FREE_STANDING,
            obstacleCoverage = 0f,
            estimatedDistanceMeters = 3.0f
        )
        assertEquals(DeadZoneTriageMode.UNSHOOTABLE_BLOCKED, glareDecision.mode)
        assertTrue(glareDecision.shouldSuppressPoseOverlay)
        assertEquals(
            DeadZoneAndExtremeAngleSolver.BADGE_WHITE_GLARE_VI,
            glareDecision.deadZoneBadgeVi
        )

        // (c) Featureless < 40cm flat close wall / defocused finger over lens
        val blankWallPixels = IntArray(width * height) { idx ->
            val y = idx / width
            val gray = 118 + (y / 8) // smooth ramp: std < 0.048, grad < 0.011
            argb(gray, gray - 3, gray - 6)
        }
        val closeWallDecision = DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
            argbPixels = blankWallPixels,
            width = width,
            height = height,
            pitchDeg = 0f,
            rollDeg = 0f,
            subjectGroupCode = 0,
            detectedObjects = emptyList(),
            affordanceKind = AffordanceKind.FREE_STANDING,
            obstacleCoverage = 0f,
            estimatedDistanceMeters = 0.5f
        )
        assertEquals(DeadZoneTriageMode.UNSHOOTABLE_BLOCKED, closeWallDecision.mode)
        assertTrue(closeWallDecision.shouldSuppressPoseOverlay)
        assertEquals(
            DeadZoneAndExtremeAngleSolver.BADGE_CLOSE_OR_COVERED_VI,
            closeWallDecision.deadZoneBadgeVi
        )

        // (d) Extreme sideways tilt (abs(rollDeg) > 38f) on a textured scene
        val texturedPixels = buildTexturedCheckerPixels(width, height)
        val tiltedDecision = DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
            argbPixels = texturedPixels,
            width = width,
            height = height,
            pitchDeg = 0f,
            rollDeg = -43.0f,
            subjectGroupCode = 0,
            detectedObjects = emptyList(),
            affordanceKind = AffordanceKind.FREE_STANDING,
            obstacleCoverage = 0f,
            estimatedDistanceMeters = 3.0f
        )
        assertEquals(DeadZoneTriageMode.UNSHOOTABLE_BLOCKED, tiltedDecision.mode)
        assertTrue(tiltedDecision.shouldSuppressPoseOverlay)
        assertEquals(
            DeadZoneAndExtremeAngleSolver.BADGE_EXTREME_TILT_VI,
            tiltedDecision.deadZoneBadgeVi
        )
    }

    @Test
    fun solve_tier2SteepDownwardPitch_selectsCreativeGroundPosesOnlyOnVerifiedGroundSurface() {
        val output = sampleTexturedOutput(isCloseGroundSurfaceFrame = true)

        // DUO at -48 deg on verified ground surface -> duo_ground_sneakers_touch
        val duoPlan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = -48.0f,
            currentRollDeg = 1.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.55f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.DUO
        )
        assertEquals(DeadZoneTriageMode.GROUND_OVERHEAD_CREATIVE, duoPlan.deadZoneTriageMode)
        assertFalse(duoPlan.shouldSuppressPoseOverlay)
        assertEquals("duo_ground_sneakers_touch", duoPlan.recommendedPoseId)
        assertEquals(NormalizedAnchor(0.50f, 0.56f, 0.62f), duoPlan.groundedAnchor)
        assertEquals(CameraZoomPreset.ULTRA_WIDE, duoPlan.nearestZoomPreset)
        assertEquals(
            DeadZoneAndExtremeAngleSolver.BADGE_GROUND_CREATIVE_VI,
            duoPlan.cameraAngleBadgeVi
        )

        // CREW at -52 deg on verified ground surface -> crew_ground_shoe_circle
        val crewPlan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = -52.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.55f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.CREW
        )
        assertEquals(DeadZoneTriageMode.GROUND_OVERHEAD_CREATIVE, crewPlan.deadZoneTriageMode)
        assertEquals("crew_ground_shoe_circle", crewPlan.recommendedPoseId)
        assertEquals(NormalizedAnchor(0.50f, 0.54f, 0.68f), crewPlan.groundedAnchor)

        // HER steep ground (-42 deg <= -34 deg) -> her_ground_shoe_shadow_step
        val herSteepPlan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = -42.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.55f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER
        )
        assertEquals("her_ground_shoe_shadow_step", herSteepPlan.recommendedPoseId)

        // HER moderate high-angle ground (-32 deg in -34..-30) -> her_high_angle_look_up
        val herHighAnglePlan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = -32.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.55f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER
        )
        assertEquals("her_high_angle_look_up", herHighAnglePlan.recommendedPoseId)

        // Upright statue / plaza (`isCloseGroundSurfaceFrame = false`) at -48 deg MUST stay NORMAL!
        val uprightStatueOutput = sampleTexturedOutput(
            topSceneId = "open_plaza",
            isCloseGroundSurfaceFrame = false
        )
        val statueCrewPlan = SceneCameraDirectorSolver.solve(
            output = uprightStatueOutput,
            currentPitchDeg = -48.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.55f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.CREW
        )
        assertEquals(DeadZoneTriageMode.NORMAL, statueCrewPlan.deadZoneTriageMode)
        assertFalse(
            "Statue/plaza at -48 deg must NEVER recommend floating shoe circle!",
            statueCrewPlan.recommendedPoseId in
                DeadZoneAndExtremeAngleSolver.GROUND_CREATIVE_POSE_IDS
        )
    }

    @Test
    fun solve_tier3SteepUpwardSkyPitch_forbidsFullBodyPosesAndLocksBottomFlushAnchor() {
        val output = sampleTexturedOutput(topSceneId = "park_foliage")

        // HER at +32 deg -> her_sky_lookup_canopy_reach, flush to bottom, even if full-body was manual!
        val herSkyPlan = SceneCameraDirectorSolver.solve(
            output = output,
            currentPitchDeg = 32.0f,
            currentRollDeg = 0.5f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER,
            activeManualPoseId = "her_standing_hip"
        )
        assertEquals(DeadZoneTriageMode.SKY_LOW_ANGLE_CREATIVE, herSkyPlan.deadZoneTriageMode)
        assertFalse(herSkyPlan.shouldSuppressPoseOverlay)
        assertEquals("her_sky_lookup_canopy_reach", herSkyPlan.recommendedPoseId)
        assertFalse(DeadZoneAndExtremeAngleSolver.isFullBodyPose(herSkyPlan.recommendedPoseId))
        val expectedFlushAnchor = NormalizedAnchor.fromGroundFoot(
            cx = 0.50f,
            footY = 0.995f,
            bodyHeight = 0.58f,
            headV = 0.037f,
            footV = 0.985f
        )
        assertEquals(expectedFlushAnchor.cx, herSkyPlan.groundedAnchor.cx, 1e-4f)
        assertEquals(expectedFlushAnchor.cy, herSkyPlan.groundedAnchor.cy, 1e-4f)
        assertEquals(expectedFlushAnchor.h, herSkyPlan.groundedAnchor.h, 1e-4f)
        assertTrue(herSkyPlan.groundedAnchor.cy + 0.5f * herSkyPlan.groundedAnchor.h >= 0.99f)
        assertEquals(
            DeadZoneAndExtremeAngleSolver.BADGE_SKY_CREATIVE_VI,
            herSkyPlan.cameraAngleBadgeVi
        )

        // HIM, DUO, CREW at +28 deg -> strictly waist-up / portrait poses, zero full-body poses
        val expectedByCat = mapOf(
            PoseCategory.HIM to "him_portrait_three_quarter",
            PoseCategory.DUO to "duo_halfbody_embrace",
            PoseCategory.CREW to "crew_holiday_party_toast"
        )
        for ((cat, expectedPose) in expectedByCat) {
            val triage = DeadZoneAndExtremeAngleSolver.resolveFromOutput(
                output = output,
                currentPitchDeg = 28.0f,
                currentRollDeg = 0f,
                effectiveCategory = cat
            )
            assertEquals(expectedPose, triage.recommendedPoseId)
            assertTrue(
                "Expected zero full-body poses in Tier 3 ranked list for $cat",
                triage.rankedPoseIds.none { DeadZoneAndExtremeAngleSolver.isFullBodyPose(it) }
            )
        }
    }

    @Test
    fun solve_tier4CrampedCornerRescue_blocksFullBodyAndRecommends2xCloseupPortrait() {
        val heavyObstacleOutput = sampleTexturedOutput(
            obstacleCoverage = 0.78f,
            estimatedDistanceMeters = 2.6f
        )
        val herPlan = SceneCameraDirectorSolver.solve(
            output = heavyObstacleOutput,
            currentPitchDeg = 1.5f,
            currentRollDeg = 0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER
        )
        assertEquals(DeadZoneTriageMode.CRAMPED_CORNER_RESCUE, herPlan.deadZoneTriageMode)
        assertEquals("her_portrait_side_glow", herPlan.recommendedPoseId)
        assertEquals(2.0f, herPlan.targetZoomRatio, 0.01f)
        assertEquals(CameraZoomPreset.TELEPHOTO, herPlan.nearestZoomPreset)
        assertEquals(
            DeadZoneAndExtremeAngleSolver.BADGE_CRAMPED_RESCUE_VI,
            herPlan.cameraAngleBadgeVi
        )

        val closeClutterOutput = sampleTexturedOutput(
            affordanceKind = AffordanceKind.CLUTTER_RESCUE,
            obstacleCoverage = 0.42f,
            estimatedDistanceMeters = 1.45f
        )
        val duoPlan = SceneCameraDirectorSolver.solve(
            output = closeClutterOutput,
            currentPitchDeg = 0f,
            currentRollDeg = 0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.DUO
        )
        assertEquals(DeadZoneTriageMode.CRAMPED_CORNER_RESCUE, duoPlan.deadZoneTriageMode)
        assertEquals("duo_portrait_cheek", duoPlan.recommendedPoseId)
        assertEquals(2.0f, duoPlan.targetZoomRatio, 0.01f)
    }

    private fun sampleTexturedOutput(
        topSceneId: String = "street_walkway",
        affordanceKind: AffordanceKind = AffordanceKind.FREE_STANDING,
        obstacleCoverage: Float = 0.08f,
        estimatedDistanceMeters: Float = 3.2f,
        isCloseGroundSurfaceFrame: Boolean = false
    ): DirectorFrameOutput = DirectorFrameOutput(
        timestampMs = 3_000L,
        topSceneId = topSceneId,
        topSceneScore = 0.76f,
        sceneScores = List(DirectorTaxonomy.SCENE_CLASSES.size) { 0.045f },
        shotScale = DirectorShotScale.FULL_BODY,
        shotScaleScore = 0.82f,
        topPoseIds = listOf("her_standing_hip", "him_hands_pocket", "duo_holding_hands"),
        topPoseScores = listOf(0.78f, 0.64f, 0.58f),
        recommendedFilterId = "portra_velvet",
        recommendedFilterScore = 0.70f,
        deltaPitchDeg = 0f,
        deltaRollDeg = 0f,
        deltaZoomLog2 = 0f,
        anchor = NormalizedAnchor(cx = 0.50f, cy = 0.54f, h = 0.68f),
        poseMatchScore = 0.45f,
        perception = MediaPipePerception(personCount = 1),
        autoShutterStatus = AutoShutterStatus(),
        inferenceLatencyMs = 4.8f,
        aiFps = 11.0f,
        isThrottled = false,
        affordanceKind = affordanceKind,
        obstacleCoverage = obstacleCoverage,
        estimatedDistanceMeters = estimatedDistanceMeters,
        frameLumaStd = 0.21f,
        frameMeanGradientEnergy = 0.075f,
        isCloseGroundSurfaceFrame = isCloseGroundSurfaceFrame
    )

    private fun buildTexturedCheckerPixels(width: Int, height: Int): IntArray =
        IntArray(width * height) { idx ->
            val x = idx % width
            val y = idx / width
            if (((x / 6) + (y / 6)) % 2 == 0) argb(190, 175, 155) else argb(80, 75, 70)
        }

    private fun argb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)
}
