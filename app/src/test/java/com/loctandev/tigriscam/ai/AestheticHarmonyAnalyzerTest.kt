package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.data.pose.PoseCategory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AestheticHarmonyAnalyzerTest {
    private fun rgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

    @Test
    fun analyzePixels_centeredMountainVista_shiftsSubjectToThirdAndPreservesTwoThirdsView() {
        val width = 96
        val height = 96
        val pixels = IntArray(width * height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val yn = y.toFloat() / height
                pixels[y * width + x] = when {
                    yn < 0.36f -> rgb(208, 226, 244)

                    // Bright misty mountain sky
                    yn < 0.62f -> rgb(74, 118, 92)

                    // Misty pine mountain ridge
                    else -> rgb(118, 92, 68) // Solid wooden terrace floor
                }
            }
        }

        val report = AestheticHarmonyAnalyzer.analyzePixels(
            argbPixels = pixels,
            width = width,
            height = height,
            topSceneId = "mountain_scenic_view",
            affordanceKind = AffordanceKind.FREE_STANDING,
            baseAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.64f, h = 0.52f)
        )

        assertTrue("Expected pleasing composition", report.isPleasing)
        assertNotNull("Expected Rule-of-Thirds shift off center 0.50", report.recommendedThirdCx)
        val shiftedCx = report.recommendedThirdCx ?: 0.50f
        assertTrue(
            "Expected cx near 0.35 or 0.65 (got $shiftedCx)",
            kotlin.math.abs(shiftedCx - 0.35f) < 0.04f ||
                kotlin.math.abs(shiftedCx - 0.65f) < 0.04f
        )
        assertEquals(AestheticHarmonyRule.SCENIC_THIRDS_VIEW, report.activeRule)
        assertEquals("fuji_classic_jade", report.recommendedHarmonyFilterId)
        assertTrue(report.coachingBadgeVi.orEmpty().contains("1/3"))
    }

    @Test
    fun analyzePixels_tangledBranchesInCenterHeadHalo_rescuesSubjectToCleanThirdPocket() {
        val width = 96
        val height = 96
        val pixels = IntArray(width * height) { idx ->
            val y = idx / width
            if (y < height * 0.72f) rgb(225, 220, 212) else rgb(140, 130, 118)
        }
        // Paint dense dark high-frequency tangled branches strictly in center band x in [0.41..0.59]
        for (y in (height * 0.24f).toInt()..(height * 0.60f).toInt()) {
            for (x in (width * 0.41f).toInt()..(width * 0.59f).toInt()) {
                if ((x + y * 2) % 3 == 0) {
                    pixels[y * width + x] = rgb(24, 22, 18)
                }
            }
        }

        val report = AestheticHarmonyAnalyzer.analyzePixels(
            argbPixels = pixels,
            width = width,
            height = height,
            topSceneId = "garden_flowers",
            affordanceKind = AffordanceKind.FREE_STANDING,
            baseAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.64f, h = 0.54f)
        )

        assertEquals(AestheticHarmonyRule.HEAD_CLUTTER_RESCUED, report.activeRule)
        assertNotNull(report.recommendedThirdCx)
        val rescuedCx = report.recommendedThirdCx ?: 0.50f
        assertTrue(
            "Expected rescue away from cluttered center 0.50 (got $rescuedCx)",
            kotlin.math.abs(rescuedCx - 0.50f) >= 0.12f
        )
        assertTrue(report.coachingBadgeVi.orEmpty().contains("né rối đầu"))
    }

    @Test
    fun shouldMirrorForGazeLeadRoom_alignsMountainGazeIntoTwoThirdsOpenView() {
        // Left third (cx=0.35 -> preferGazeRight=true): native right-gaze needs NO mirror
        assertEquals(
            false,
            AestheticHarmonyAnalyzer.shouldMirrorForGazeLeadRoom(
                poseId = "her_cafe_terrace_mountain_gaze",
                preferGazeRight = true
            )
        )
        // Right third (cx=0.65 -> preferGazeRight=false): mirror so pose gazes left into 2/3 view
        assertEquals(
            true,
            AestheticHarmonyAnalyzer.shouldMirrorForGazeLeadRoom(
                poseId = "her_cafe_terrace_mountain_gaze",
                preferGazeRight = false
            )
        )
    }

    @Test
    fun sceneCameraDirectorSolver_v18MountainScenes_selectsNewPosesAndBadges() {
        val harmonyLeftThird = AestheticHarmonyReport(
            harmonyScorePercent = 91,
            isPleasing = true,
            activeRule = AestheticHarmonyRule.SCENIC_THIRDS_VIEW,
            recommendedThirdCx = 0.35f,
            preferGazeRight = true,
            recommendedHarmonyFilterId = "fuji_classic_jade",
            coachingBadgeVi = "Thuận mắt 91% · Bố cục 1/3 mở 2/3 view núi"
        )
        val mountainOut = DirectorFrameOutput(
            timestampMs = 1000L,
            topSceneId = "mountain_scenic_view",
            topSceneScore = 0.78f,
            sceneScores = List(DirectorTaxonomy.SCENE_CLASSES.size) { idx ->
                if (idx == 20) 0.78f else 0.01f
            },
            shotScale = DirectorShotScale.FULL_BODY,
            shotScaleScore = 0.85f,
            topPoseIds = listOf(
                "her_mountain_railing_back_look",
                "her_hillside_meadow_dress_breeze",
                "duo_mountain_cafe_balcony_chill"
            ),
            topPoseScores = listOf(0.84f, 0.79f, 0.76f),
            recommendedFilterId = "original",
            recommendedFilterScore = 0.32f,
            deltaPitchDeg = 0f,
            deltaRollDeg = 0f,
            deltaZoomLog2 = 0f,
            anchor = NormalizedAnchor(cx = 0.35f, cy = 0.62f, h = 0.48f),
            poseMatchScore = 0f,
            perception = MediaPipePerception(),
            autoShutterStatus = AutoShutterStatus(),
            inferenceLatencyMs = 20f,
            aiFps = 10f,
            isThrottled = false,
            aestheticHarmony = harmonyLeftThird
        )

        val herPlan = SceneCameraDirectorSolver.solve(
            output = mountainOut,
            currentPitchDeg = 2.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 3.0f,
            preferredCategory = PoseCategory.HER
        )
        assertEquals("her_mountain_railing_back_look", herPlan.recommendedPoseId)
        assertEquals("fuji_classic_jade", herPlan.recommendedFilterId)
        assertEquals(false, herPlan.isPoseMirrored)
        assertTrue(herPlan.cameraAngleBadgeVi.contains("Góc view núi"))

        val duoPlan = SceneCameraDirectorSolver.solve(
            output = mountainOut,
            currentPitchDeg = 2.0f,
            currentRollDeg = 0.0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 3.0f,
            preferredCategory = PoseCategory.DUO
        )
        assertEquals("duo_mountain_cafe_balcony_chill", duoPlan.recommendedPoseId)
        assertTrue(duoPlan.cameraAngleBadgeVi.contains("Cafe sân núi"))
    }
}
