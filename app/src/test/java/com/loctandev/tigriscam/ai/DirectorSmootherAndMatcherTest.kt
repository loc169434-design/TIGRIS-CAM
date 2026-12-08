package com.loctandev.tigriscam.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DirectorSmootherAndMatcherTest {
    @Test
    fun update_consecutiveFrames_appliesEmaWithAlpha025() {
        val smoother = DirectorTemporalSmoother(alpha = 0.25f, hysteresisMs = 1200L)

        val first =
            smoother.update(
                rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size) { 0f },
                rawShotScaleLogits = FloatArray(3) { 0f },
                rawPoseLogits = FloatArray(DirectorTaxonomy.POSE_CLASSES.size) { 0f },
                rawFilterLogits = FloatArray(6) { 0f },
                rawCameraReg = floatArrayOf(0f, 0f, 0f, 0.2f, 0.4f, 0.6f),
                timestampMs = 0L
            )
        assertEquals(0f, first.deltaPitchDeg, 1e-5f)
        assertEquals(0.2f, first.anchor.cx, 1e-5f)

        val second =
            smoother.update(
                rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size) { 0f },
                rawShotScaleLogits = FloatArray(3) { 0f },
                rawPoseLogits = FloatArray(DirectorTaxonomy.POSE_CLASSES.size) { 0f },
                rawFilterLogits = FloatArray(6) { 0f },
                rawCameraReg = floatArrayOf(12f, -8f, 0.8f, 0.6f, 0.8f, 1.0f),
                timestampMs = 100L
            )
        // EMA = 0.25 * new + 0.75 * old
        assertEquals(3.0f, second.deltaPitchDeg, 1e-5f)
        assertEquals(-2.0f, second.deltaRollDeg, 1e-5f)
        assertEquals(0.2f, second.deltaZoomLog2, 1e-5f)
        assertEquals(0.3f, second.anchor.cx, 1e-5f)
        assertEquals(0.5f, second.anchor.cy, 1e-5f)
        assertEquals(0.7f, second.anchor.h, 1e-5f)
    }

    @Test
    fun update_poseRankChangesBefore1200ms_holdsLockedTopThreeWithoutFlicker() {
        val smoother = DirectorTemporalSmoother(alpha = 1.0f, hysteresisMs = 1200L)

        val initial =
            smoother.update(
                rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
                rawShotScaleLogits = FloatArray(3),
                rawPoseLogits = poseLogitsWithTop3(0, 1, 2),
                rawFilterLogits = FloatArray(6),
                rawCameraReg = FloatArray(6),
                timestampMs = 0L
            )
        assertEquals(
            listOf(
                DirectorTaxonomy.POSE_CLASSES[0],
                DirectorTaxonomy.POSE_CLASSES[1],
                DirectorTaxonomy.POSE_CLASSES[2]
            ),
            initial.topPoseIds
        )

        val at500ms =
            smoother.update(
                rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
                rawShotScaleLogits = FloatArray(3),
                rawPoseLogits = poseLogitsWithTop3(5, 6, 7),
                rawFilterLogits = FloatArray(6),
                rawCameraReg = FloatArray(6),
                timestampMs = 500L
            )
        assertEquals(initial.topPoseIds, at500ms.topPoseIds)

        val at1699ms =
            smoother.update(
                rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
                rawShotScaleLogits = FloatArray(3),
                rawPoseLogits = poseLogitsWithTop3(5, 6, 7),
                rawFilterLogits = FloatArray(6),
                rawCameraReg = FloatArray(6),
                timestampMs = 1699L
            )
        assertEquals(initial.topPoseIds, at1699ms.topPoseIds)

        val at1700ms =
            smoother.update(
                rawSceneLogits = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
                rawShotScaleLogits = FloatArray(3),
                rawPoseLogits = poseLogitsWithTop3(5, 6, 7),
                rawFilterLogits = FloatArray(6),
                rawCameraReg = FloatArray(6),
                timestampMs = 1700L
            )
        assertEquals(
            listOf(
                DirectorTaxonomy.POSE_CLASSES[5],
                DirectorTaxonomy.POSE_CLASSES[6],
                DirectorTaxonomy.POSE_CLASSES[7]
            ),
            at1700ms.topPoseIds
        )
    }

    @Test
    fun update_transientFlickerRevertingBefore1200ms_cancelsPendingSwitch() {
        val smoother = DirectorTemporalSmoother(alpha = 1.0f, hysteresisMs = 1200L)
        val baseIds =
            smoother.update(
                FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
                FloatArray(3),
                poseLogitsWithTop3(0, 1, 2),
                FloatArray(6),
                FloatArray(6),
                timestampMs = 0L
            ).topPoseIds

        // Flicker away at t=200
        smoother.update(
            FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
            FloatArray(3),
            poseLogitsWithTop3(8, 9, 10),
            FloatArray(6),
            FloatArray(6),
            timestampMs = 200L
        )
        // Revert back to original at t=900
        smoother.update(
            FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
            FloatArray(3),
            poseLogitsWithTop3(0, 1, 2),
            FloatArray(6),
            FloatArray(6),
            timestampMs = 900L
        )
        // Change again at t=1100; timer restarted at 1100 so at 1500 it must still hold original
        val at1500 =
            smoother.update(
                FloatArray(DirectorTaxonomy.SCENE_CLASSES.size),
                FloatArray(3),
                poseLogitsWithTop3(8, 9, 10),
                FloatArray(6),
                FloatArray(6),
                timestampMs = 1500L
            )
        assertEquals(baseIds, at1500.topPoseIds)
    }

    @Test
    fun computePoseMatchScore_identicalPoseShiftedAndScaled_returnsNearOne() {
        val template = sampleStandingTemplate()
        val shiftedScaledLandmarks =
            buildMediaPipe33FromTemplate(
                template = template,
                offsetX = 0.15f,
                offsetY = -0.05f,
                scale = 0.6f,
                swapLeftRightForCameraFacing = false
            )

        val score = PoseMatchScorer.computePoseMatchScore(shiftedScaledLandmarks, template)

        assertTrue("Expected score >= 0.98f, got $score", score >= 0.98f)
    }

    @Test
    fun computePoseMatchScore_facingCameraMirroredJoints_matchesViewerCanonicalTemplate() {
        val template = sampleStandingTemplate()
        val cameraFacingLandmarks =
            buildMediaPipe33FromTemplate(
                template = template,
                offsetX = 0f,
                offsetY = 0f,
                scale = 1.0f,
                swapLeftRightForCameraFacing = true
            )

        val score = PoseMatchScorer.computePoseMatchScore(cameraFacingLandmarks, template)

        assertTrue("Expected score >= 0.98f, got $score", score >= 0.98f)
    }

    @Test
    fun computePoseMatchScore_mismatchedLimbs_returnsLowScoreBelowThreshold() {
        val template = sampleStandingTemplate()
        val mismatched =
            buildMediaPipe33FromTemplate(
                template = template,
                offsetX = 0f,
                offsetY = 0f,
                scale = 1.0f,
                swapLeftRightForCameraFacing = false
            ).toMutableList()
        // Raise both wrists high overhead and spread ankles wide
        mismatched[15] = PoseLandmarkPoint(0.25f, 0.05f)
        mismatched[16] = PoseLandmarkPoint(0.75f, 0.05f)
        mismatched[27] = PoseLandmarkPoint(0.20f, 0.95f)
        mismatched[28] = PoseLandmarkPoint(0.80f, 0.95f)

        val score = PoseMatchScorer.computePoseMatchScore(mismatched, template)

        assertTrue("Expected mismatched score < 0.70f, got $score", score < 0.70f)
    }

    @Test
    fun computeMultiPersonPoseMatchScore_duoPoseWithTwoDetectedPeople_returnsHighScore() {
        val personLeft =
            mapOf(
                "head" to CanonicalJointPoint(0.35f, 0.20f),
                "neck" to CanonicalJointPoint(0.35f, 0.26f),
                "l_shoulder" to CanonicalJointPoint(0.28f, 0.30f),
                "r_shoulder" to CanonicalJointPoint(0.42f, 0.30f),
                "l_hip" to CanonicalJointPoint(0.31f, 0.52f),
                "r_hip" to CanonicalJointPoint(0.39f, 0.52f)
            )
        val personRight =
            mapOf(
                "head" to CanonicalJointPoint(0.65f, 0.22f),
                "neck" to CanonicalJointPoint(0.65f, 0.28f),
                "l_shoulder" to CanonicalJointPoint(0.58f, 0.32f),
                "r_shoulder" to CanonicalJointPoint(0.72f, 0.32f),
                "l_hip" to CanonicalJointPoint(0.61f, 0.54f),
                "r_hip" to CanonicalJointPoint(0.69f, 0.54f)
            )
        val duoTemplate =
            CanonicalPoseTemplate(
                id = "duo_holding_hands",
                index = 5,
                category = "DUO",
                shotScale = DirectorShotScale.FULL_BODY,
                displayNameVi = "Nắm tay",
                defaultAnchor = NormalizedAnchor(0.5f, 0.53f, 0.72f),
                skeletonPersons = listOf(personLeft, personRight)
            )
        val detected =
            listOf(
                buildMediaPipe33FromTemplate(
                    personRight,
                    0f,
                    0f,
                    1f,
                    swapLeftRightForCameraFacing = true
                ),
                buildMediaPipe33FromTemplate(
                    personLeft,
                    0f,
                    0f,
                    1f,
                    swapLeftRightForCameraFacing = true
                )
            )

        val score = PoseMatchScorer.computeMultiPersonPoseMatchScore(detected, duoTemplate)

        assertTrue("Expected DUO score >= 0.95f, got $score", score >= 0.95f)
    }

    @Test
    fun computePoseMatchScore_insufficientLandmarks_returnsZero() {
        val template = sampleStandingTemplate()
        val score = PoseMatchScorer.computePoseMatchScore(emptyList(), template)
        assertEquals(0f, score, 1e-6f)
    }

    private fun poseLogitsWithTop3(first: Int, second: Int, third: Int): FloatArray =
        FloatArray(DirectorTaxonomy.POSE_CLASSES.size) { -4f }.apply {
            this[first] = 5f
            this[second] = 4f
            this[third] = 3f
        }

    private fun sampleStandingTemplate(): Map<String, CanonicalJointPoint> = mapOf(
        "head" to CanonicalJointPoint(0.50f, 0.21f),
        "neck" to CanonicalJointPoint(0.50f, 0.27f),
        "l_shoulder" to CanonicalJointPoint(0.43f, 0.30f),
        "r_shoulder" to CanonicalJointPoint(0.57f, 0.29f),
        "l_elbow" to CanonicalJointPoint(0.39f, 0.41f),
        "r_elbow" to CanonicalJointPoint(0.63f, 0.39f),
        "l_wrist" to CanonicalJointPoint(0.44f, 0.49f),
        "r_wrist" to CanonicalJointPoint(0.56f, 0.47f),
        "l_hip" to CanonicalJointPoint(0.45f, 0.51f),
        "r_hip" to CanonicalJointPoint(0.56f, 0.50f),
        "l_knee" to CanonicalJointPoint(0.46f, 0.70f),
        "r_knee" to CanonicalJointPoint(0.55f, 0.69f),
        "l_ankle" to CanonicalJointPoint(0.47f, 0.88f),
        "r_ankle" to CanonicalJointPoint(0.53f, 0.87f)
    )

    private fun buildMediaPipe33FromTemplate(
        template: Map<String, CanonicalJointPoint>,
        offsetX: Float,
        offsetY: Float,
        scale: Float,
        swapLeftRightForCameraFacing: Boolean
    ): List<PoseLandmarkPoint> {
        val list = MutableList(33) { PoseLandmarkPoint(0.5f, 0.5f, visibility = 0.05f) }

        fun setPoint(index: Int, key: String) {
            val pt = template[key] ?: return
            list[index] =
                PoseLandmarkPoint(
                    x = pt.x * scale + offsetX,
                    y = pt.y * scale + offsetY,
                    visibility = 0.99f
                )
        }

        setPoint(0, "head")
        setPoint(if (swapLeftRightForCameraFacing) 12 else 11, "l_shoulder")
        setPoint(if (swapLeftRightForCameraFacing) 11 else 12, "r_shoulder")
        setPoint(if (swapLeftRightForCameraFacing) 14 else 13, "l_elbow")
        setPoint(if (swapLeftRightForCameraFacing) 13 else 14, "r_elbow")
        setPoint(if (swapLeftRightForCameraFacing) 16 else 15, "l_wrist")
        setPoint(if (swapLeftRightForCameraFacing) 15 else 16, "r_wrist")
        setPoint(if (swapLeftRightForCameraFacing) 24 else 23, "l_hip")
        setPoint(if (swapLeftRightForCameraFacing) 23 else 24, "r_hip")
        setPoint(if (swapLeftRightForCameraFacing) 26 else 25, "l_knee")
        setPoint(if (swapLeftRightForCameraFacing) 25 else 26, "r_knee")
        setPoint(if (swapLeftRightForCameraFacing) 28 else 27, "l_ankle")
        setPoint(if (swapLeftRightForCameraFacing) 27 else 28, "r_ankle")
        return list
    }
}
