package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.data.pose.PoseCategory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SceneLightingAndCoachTest {

    @Test
    fun analyzePixels_harshSkySunGlareAboveStreet_detectsGlareAndNegativeEvRescue() {
        val w = 224
        val h = 224
        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if (y < 76 && x > 90) {
                // Blazing upper-right sun flare hotspot
                rgb(252, 250, 245)
            } else {
                // Normal afternoon street & shophouse lower frame
                rgb(112, 108, 102)
            }
        }

        val report = SceneLightingAnalyzer.analyzePixels(pixels, w, h)

        assertEquals(LightingCondition.HARSH_SUN_GLARE, report.condition)
        assertEquals(-0.7f, report.recommendedEv, 0.01f)
        assertNotNull(report.coachingBadgeVi)
        assertTrue(report.coachingBadgeVi!!.contains("Chói nắng"))
    }

    @Test
    fun analyzePixels_backlitPersonWithDarkFaceAgainstBrightSunset_detectsBacklightAndBoostsEv() {
        val w = 224
        val h = 224
        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val inPerson = x in 78..146 && y in 52..205
            if (inPerson) {
                // Dark shadowed person silhouette facing away from sun
                rgb(36, 32, 30)
            } else {
                // Bright golden-white sunset background
                rgb(236, 218, 185)
            }
        }
        val landmarks = buildPersonLandmarks(cx = 0.50f, topY = 0.26f, bottomY = 0.90f)

        val report = SceneLightingAnalyzer.analyzePixels(pixels, w, h, listOf(landmarks))

        assertEquals(LightingCondition.HARSH_BACKLIGHT, report.condition)
        assertTrue(report.isSubjectUnderexposed)
        assertEquals(0.7f, report.recommendedEv, 0.01f)
        assertTrue(report.coachingBadgeVi.orEmpty().contains("Ngược sáng"))
    }

    @Test
    fun analyzePixels_goldenHourLeftSideLight_detectsWarmthAndMirrorsPoseTowardKeyLight() {
        val w = 224
        val h = 224
        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            // Warm golden afternoon gradient brighter on the LEFT
            val factor = 1.0f - 0.42f * (x.toFloat() / w.toFloat())
            val r = (228 * factor).toInt().coerceIn(0, 255)
            val g = (176 * factor).toInt().coerceIn(0, 255)
            val b = (118 * factor).toInt().coerceIn(0, 255)
            rgb(r, g, b)
        }

        val report = SceneLightingAnalyzer.analyzePixels(pixels, w, h)

        assertEquals(LightingCondition.GOLDEN_HOUR_GLOW, report.condition)
        assertEquals(LightDirection.FROM_LEFT, report.lightDirection)
        // her_portrait_side_glow natively faces left -> no mirror needed for FROM_LEFT
        assertEquals(
            false,
            SceneLightingAnalyzer.shouldMirrorPoseForKeyLight(
                "her_portrait_side_glow",
                LightDirection.FROM_LEFT
            )
        )
        // When key light moves to RIGHT, her_portrait_side_glow mirrors to face right light
        assertEquals(
            true,
            SceneLightingAnalyzer.shouldMirrorPoseForKeyLight(
                "her_portrait_side_glow",
                LightDirection.FROM_RIGHT
            )
        )
    }

    @Test
    fun analyzePixels_nightNeonLowLight_selectsCineStill800TAndPositiveEv() {
        val w = 224
        val h = 224
        val pixels = IntArray(w * h) { rgb(24, 28, 38) }

        val report = SceneLightingAnalyzer.analyzePixels(pixels, w, h)
        assertEquals(LightingCondition.LOW_LIGHT_NEON, report.condition)
        assertEquals(0.3f, report.recommendedEv, 0.01f)

        val out = sampleFrameOutput(lighting = report, topSceneId = "night_city")
        val plan = SceneCameraDirectorSolver.solve(
            output = out,
            currentPitchDeg = 1.5f,
            currentRollDeg = 0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER
        )
        assertEquals("cinestill_800t", plan.recommendedFilterId)
        assertEquals(0.3f, plan.recommendedEv, 0.01f)
    }

    @Test
    fun subjectPlacementCoach_personOffCenterVsAligned_emitsDirectionalAndMatchedCoaching() {
        val poleAnchor = NormalizedAnchor(cx = 0.38f, cy = 0.57f, h = 0.66f)
        val personFarRight = buildPersonLandmarks(cx = 0.76f, topY = 0.25f, bottomY = 0.88f)

        val offCenterFeedback = SubjectPlacementCoach.evaluate(
            perception = MediaPipePerception(
                personCount = 1,
                poseLandmarks = listOf(personFarRight)
            ),
            targetAnchor = poleAnchor,
            poseMatchScore = 0.54f,
            lighting = SceneLightingReport(),
            hasActivePose = true
        )
        assertEquals(SubjectCoachAction.MOVE_LEFT, offCenterFeedback.action)
        assertTrue(offCenterFeedback.needsHorizontalShift)
        assertTrue(offCenterFeedback.guideVi.orEmpty().contains("bước sang trái"))

        val personAligned = buildPersonLandmarks(cx = 0.40f, topY = 0.24f, bottomY = 0.88f)
        val matchedFeedback = SubjectPlacementCoach.evaluate(
            perception = MediaPipePerception(
                personCount = 1,
                poseLandmarks = listOf(personAligned)
            ),
            targetAnchor = poleAnchor,
            poseMatchScore = 0.84f,
            lighting = SceneLightingReport(),
            hasActivePose = true
        )
        assertEquals(SubjectCoachAction.POSE_MATCHED, matchedFeedback.action)
        assertFalse(matchedFeedback.needsHorizontalShift)
        assertTrue(matchedFeedback.guideVi.orEmpty().contains("Đạt dáng"))
    }

    private fun buildPersonLandmarks(
        cx: Float,
        topY: Float,
        bottomY: Float
    ): List<PoseLandmarkPoint> {
        val span = bottomY - topY
        return List(33) { idx ->
            val y = when (idx) {
                0, 2, 5 -> topY + span * 0.06f
                11, 12 -> topY + span * 0.22f
                13, 14 -> topY + span * 0.38f
                15, 16 -> topY + span * 0.50f
                23, 24 -> topY + span * 0.54f
                25, 26 -> topY + span * 0.76f
                else -> bottomY
            }
            val xOff = if (idx % 2 == 1) -0.05f else 0.05f
            PoseLandmarkPoint(x = (cx + xOff).coerceIn(0.02f, 0.98f), y = y, visibility = 0.95f)
        }
    }

    private fun sampleFrameOutput(
        lighting: SceneLightingReport,
        topSceneId: String = "street_walkway"
    ): DirectorFrameOutput = DirectorFrameOutput(
        timestampMs = 1_000L,
        topSceneId = topSceneId,
        topSceneScore = 0.62f,
        sceneScores = List(DirectorTaxonomy.SCENE_CLASSES.size) { 0.05f },
        shotScale = DirectorShotScale.FULL_BODY,
        shotScaleScore = 0.85f,
        topPoseIds = listOf("her_street_bag_ootd", "her_look_back"),
        topPoseScores = listOf(0.75f, 0.60f),
        recommendedFilterId = "original",
        recommendedFilterScore = 0.30f,
        deltaPitchDeg = 0f,
        deltaRollDeg = 0f,
        deltaZoomLog2 = 0f,
        anchor = NormalizedAnchor(cx = 0.50f, cy = 0.57f, h = 0.66f),
        poseMatchScore = 0f,
        perception = MediaPipePerception(),
        autoShutterStatus = AutoShutterStatus(),
        inferenceLatencyMs = 6f,
        aiFps = 16f,
        isThrottled = false,
        lightingReport = lighting
    )

    private fun rgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)
}
