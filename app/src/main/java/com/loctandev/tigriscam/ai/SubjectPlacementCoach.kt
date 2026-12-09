package com.loctandev.tigriscam.ai

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Discrete live coaching directive when one or more real people are visible in the camera frame.
 */
enum class SubjectCoachAction {
    NO_PERSON,
    POSE_MATCHED,
    MOVE_LEFT,
    MOVE_RIGHT,
    STEP_CLOSER,
    STEP_BACK,
    TURN_TO_LIGHT,
    ADJUST_POSE
}

/**
 * Live person-vs-outline alignment & pose coaching state surfaced on the viewfinder.
 */
data class SubjectPlacementFeedback(
    val action: SubjectCoachAction = SubjectCoachAction.NO_PERSON,
    val detectedPersonCount: Int = 0,
    val subjectCenterX: Float? = null,
    val subjectCenterY: Float? = null,
    val subjectHeight: Float? = null,
    val matchPercent: Int = 0,
    val guideVi: String? = null
) {
    val hasPerson: Boolean
        get() = detectedPersonCount > 0 && action != SubjectCoachAction.NO_PERSON

    val needsHorizontalShift: Boolean
        get() = action == SubjectCoachAction.MOVE_LEFT || action == SubjectCoachAction.MOVE_RIGHT
}

/**
 * Pure-JVM live coach comparing detected MediaPipe human skeletons against the active scene-docked
 * pose anchor `(cx, cy, h)`, pose similarity score, and backlight face exposure.
 */
object SubjectPlacementCoach {
    const val LIVE_POSE_MATCH_THRESHOLD = 0.76f
    private const val HORIZONTAL_SHIFT_TOLERANCE = 0.105f
    private const val TOO_SMALL_HEIGHT_RATIO = 0.62f
    private const val TOO_LARGE_HEIGHT_RATIO = 1.36f
    private const val MIN_LANDMARK_VISIBILITY = 0.32f

    fun evaluate(
        perception: MediaPipePerception,
        targetAnchor: NormalizedAnchor,
        poseMatchScore: Float,
        lighting: SceneLightingReport,
        hasActivePose: Boolean
    ): SubjectPlacementFeedback {
        if (!hasActivePose ||
            perception.personCount <= 0 ||
            perception.poseLandmarks.isEmpty()
        ) {
            return SubjectPlacementFeedback()
        }

        // Compute aggregate bounding box across detected subjects (supports 1 person, DUO, CREW)
        var minX = 1f
        var maxX = 0f
        var minY = 1f
        var maxY = 0f
        var visibleJointCount = 0

        for (person in perception.poseLandmarks) {
            for (pt in person) {
                if (pt.visibility >= MIN_LANDMARK_VISIBILITY &&
                    pt.x in 0f..1f &&
                    pt.y in 0f..1f
                ) {
                    minX = min(minX, pt.x)
                    maxX = max(maxX, pt.x)
                    minY = min(minY, pt.y)
                    maxY = max(maxY, pt.y)
                    visibleJointCount++
                }
            }
        }

        if (visibleJointCount < 4) {
            return SubjectPlacementFeedback()
        }

        val subjectCx = (0.5f * (minX + maxX)).coerceIn(0.05f, 0.95f)
        val subjectCy = (0.5f * (minY + maxY)).coerceIn(0.08f, 0.95f)
        // Add ~10% head-crown & shoe padding above nose / below ankles
        val rawSpanY = (maxY - minY).coerceAtLeast(0.12f)
        val subjectH = (rawSpanY * 1.12f).coerceIn(0.15f, 0.98f)
        val matchPct = (poseMatchScore * 100f).roundToInt().coerceIn(0, 100)
        val dx = subjectCx - targetAnchor.cx

        // 1. Already well-matched in both position and pose geometry!
        if (poseMatchScore >= LIVE_POSE_MATCH_THRESHOLD &&
            abs(dx) <= HORIZONTAL_SHIFT_TOLERANCE * 1.35f
        ) {
            val matchLabel = if (lighting.isSubjectUnderexposed) {
                "Đạt dáng $matchPct% · AI đã bù sáng mặt!"
            } else {
                "Đạt dáng $matchPct% · Giữ yên bấm chụp!"
            }
            return SubjectPlacementFeedback(
                action = SubjectCoachAction.POSE_MATCHED,
                detectedPersonCount = perception.personCount,
                subjectCenterX = subjectCx,
                subjectCenterY = subjectCy,
                subjectHeight = subjectH,
                matchPercent = matchPct,
                guideVi = matchLabel
            )
        }

        // 2. Person standing noticeably off-center from the scene-docked pose outline (e.g. far from pole!)
        if (dx > HORIZONTAL_SHIFT_TOLERANCE) {
            return SubjectPlacementFeedback(
                action = SubjectCoachAction.MOVE_LEFT,
                detectedPersonCount = perception.personCount,
                subjectCenterX = subjectCx,
                subjectCenterY = subjectCy,
                subjectHeight = subjectH,
                matchPercent = matchPct,
                guideVi = "Mẫu bước sang trái vào khung ($matchPct%)"
            )
        }
        if (dx < -HORIZONTAL_SHIFT_TOLERANCE) {
            return SubjectPlacementFeedback(
                action = SubjectCoachAction.MOVE_RIGHT,
                detectedPersonCount = perception.personCount,
                subjectCenterX = subjectCx,
                subjectCenterY = subjectCy,
                subjectHeight = subjectH,
                matchPercent = matchPct,
                guideVi = "Mẫu bước sang phải vào khung ($matchPct%)"
            )
        }

        // 3. Distance mismatch (too far / too close for target shot scale)
        val heightRatio = subjectH / targetAnchor.h.coerceAtLeast(0.30f)
        if (heightRatio < TOO_SMALL_HEIGHT_RATIO) {
            return SubjectPlacementFeedback(
                action = SubjectCoachAction.STEP_CLOSER,
                detectedPersonCount = perception.personCount,
                subjectCenterX = subjectCx,
                subjectCenterY = subjectCy,
                subjectHeight = subjectH,
                matchPercent = matchPct,
                guideVi = "Mẫu tiến gần hơn 1 bước ($matchPct%)"
            )
        }
        if (heightRatio > TOO_LARGE_HEIGHT_RATIO) {
            return SubjectPlacementFeedback(
                action = SubjectCoachAction.STEP_BACK,
                detectedPersonCount = perception.personCount,
                subjectCenterX = subjectCx,
                subjectCenterY = subjectCy,
                subjectHeight = subjectH,
                matchPercent = matchPct,
                guideVi = "Lùi 1 bước lấy trọn chân dài ($matchPct%)"
            )
        }

        // 4. Subject face is dark in harsh backlight -> coach subtle face turn toward rim light
        if (lighting.isSubjectUnderexposed) {
            return SubjectPlacementFeedback(
                action = SubjectCoachAction.TURN_TO_LIGHT,
                detectedPersonCount = perception.personCount,
                subjectCenterX = subjectCx,
                subjectCenterY = subjectCy,
                subjectHeight = subjectH,
                matchPercent = matchPct,
                guideVi = "Mặt hơi tối ngược nắng · Nghiêng mặt đón sáng ($matchPct%)"
            )
        }

        // 5. Right spot & scale -> refine arm/leg posture to match outline
        return SubjectPlacementFeedback(
            action = SubjectCoachAction.ADJUST_POSE,
            detectedPersonCount = perception.personCount,
            subjectCenterX = subjectCx,
            subjectCenterY = subjectCy,
            subjectHeight = subjectH,
            matchPercent = matchPct,
            guideVi = "Đúng vị trí ($matchPct%) · Chỉnh tay/dáng theo khung"
        )
    }
}
