package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.data.pose.PoseCategory
import java.util.Locale
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Complete per-frame AI auto-configuration plan coupling pose silhouette selection, scene-grounded
 * 3D perspective parameters, vanishing-point docking, continuous camera zoom ratio, and target
 * camera elevation/horizon alignment across all 20 scenes and 56 poses.
 */
data class SceneAutoDirectorPlan(
    val recommendedPoseId: String,
    val recommendedFilterId: String?,
    val targetZoomRatio: Float,
    val nearestZoomPreset: CameraZoomPreset,
    val groundedAnchor: NormalizedAnchor,
    val isPoseMirrored: Boolean,
    val perspectiveTiltXDeg: Float,
    val perspectiveRollZDeg: Float,
    val targetPitchDeg: Float,
    val effectiveDeltaPitchDeg: Float,
    val rollErrorDeg: Float,
    val isCameraAngleMatched: Boolean,
    val cameraAngleBadgeVi: String
)

/**
 * Pure-JVM solver computing how TIGRIS CAM automatically fills the pose silhouette (across 56
 * scene-matched & perspective poses) and configures camera focal length + camera angle relative to
 * all 20 real-world scenes.
 */
object SceneCameraDirectorSolver {
    const val ANGLE_MATCH_PITCH_TOLERANCE_DEG = 4.0f
    const val ANGLE_MATCH_ROLL_TOLERANCE_DEG = 2.3f
    const val FLAT_DEVICE_PITCH_CUTOFF_DEG = 48.0f
    const val AUTO_ZOOM_DEADBAND_RATIO = 0.12f
    const val MAX_PERSPECTIVE_TILT_DEG = 9.5f

    private const val MIN_SAFE_ZOOM = 0.55f
    private const val MAX_SAFE_ZOOM = 2.40f
    private const val MAX_GUIDANCE_DELTA_PITCH_DEG = 26.0f
    private const val HIGH_ANGLE_POSTURE_TRIGGER_DEG = -6.8f
    private const val LOW_ANGLE_POSTURE_TRIGGER_DEG = 4.8f

    private val WIDE_ARCHITECTURE_SCENES = setOf(
        "corridor_arch",
        "open_plaza",
        "waterfront_beach",
        "stairs_steps",
        "crosswalk_intersection",
        "rooftop_skyline"
    )

    private val PERSPECTIVE_WALK_SCENES = setOf(
        "corridor_arch",
        "street_walkway",
        "open_plaza",
        "wall_facade",
        "stairs_steps",
        "waterfront_beach",
        "park_foliage",
        "crosswalk_intersection",
        "rooftop_skyline"
    )

    val PERSPECTIVE_POSE_IDS: Set<String> = setOf(
        "her_low_angle_stride",
        "him_low_angle_stride",
        "her_pov_hand_reach",
        "her_high_angle_look_up",
        "him_wall_depth_lean",
        "duo_pov_follow_me"
    )

    fun solve(
        output: DirectorFrameOutput,
        currentPitchDeg: Float,
        currentRollDeg: Float,
        isSensorAvailable: Boolean,
        currentZoomRatio: Float,
        minZoomRatio: Float,
        maxZoomRatio: Float,
        preferredCategory: PoseCategory?,
        activeManualPoseId: String? = null
    ): SceneAutoDirectorPlan {
        val isHandheld = isSensorAvailable && abs(currentPitchDeg) < FLAT_DEVICE_PITCH_CUTOFF_DEG
        val effectiveCategory = inferEffectiveCategory(
            preferredCategory = preferredCategory,
            detectedPersonCount = output.perception.personCount
        )
        val recommendedPoseId = chooseScenePoseId(
            output = output,
            category = effectiveCategory,
            currentPitchDeg = currentPitchDeg,
            currentZoomRatio = currentZoomRatio,
            isHandheld = isHandheld
        )
        val guidingPoseId = activeManualPoseId ?: recommendedPoseId

        val targetZoomRatio = computeSceneTargetZoom(
            output = output,
            poseId = guidingPoseId,
            currentZoomRatio = currentZoomRatio,
            minZoomRatio = minZoomRatio,
            maxZoomRatio = maxZoomRatio
        )
        val nearestPreset = mapZoomToNearestPreset(
            zoomRatio = targetZoomRatio,
            minZoomRatio = minZoomRatio
        )

        val sceneIdealPitchDeg = computeSceneIdealPitchDeg(
            output = output,
            poseId = guidingPoseId
        )
        val effectiveDeltaPitchDeg = if (isHandheld) {
            val sensorDelta = sceneIdealPitchDeg - currentPitchDeg
            val isExplicitPerspectivePose = guidingPoseId in PERSPECTIVE_POSE_IDS
            val neuralWeight = if (isExplicitPerspectivePose) 0.12f else 0.25f
            val neuralClamped = output.deltaPitchDeg.coerceIn(-12f, 12f)
            (sensorDelta * (1f - neuralWeight) + neuralClamped * neuralWeight)
                .coerceIn(-MAX_GUIDANCE_DELTA_PITCH_DEG, MAX_GUIDANCE_DELTA_PITCH_DEG)
        } else {
            0f
        }
        val rollErrorDeg = if (isHandheld) {
            currentRollDeg.coerceIn(-25f, 25f)
        } else {
            0f
        }

        val isCameraAngleMatched = isHandheld &&
            abs(effectiveDeltaPitchDeg) <= ANGLE_MATCH_PITCH_TOLERANCE_DEG &&
            abs(rollErrorDeg) <= ANGLE_MATCH_ROLL_TOLERANCE_DEG

        val groundedAnchor = projectAnchorWithScenePerspective(
            baseAnchor = output.anchor,
            poseId = guidingPoseId,
            affordanceKind = output.affordanceKind,
            perspective = output.perspectiveGeometry,
            effectiveDeltaPitchDeg = effectiveDeltaPitchDeg,
            isHandheld = isHandheld
        )
        val wallOrPropRefCx = resolveReferenceStructureCx(
            output = output,
            poseId = guidingPoseId
        )
        val isMirrored = VerticalPropAnalyzer.shouldMirrorPoseForProp(
            poseId = guidingPoseId,
            propCx = wallOrPropRefCx,
            anchorCx = groundedAnchor.cx
        )
        val perspectiveRollZDeg = if (isHandheld) {
            (-rollErrorDeg * 0.65f).coerceIn(-MAX_PERSPECTIVE_TILT_DEG, MAX_PERSPECTIVE_TILT_DEG)
        } else {
            0f
        }
        val perspectiveTiltXDeg = if (isHandheld) {
            (currentPitchDeg * 0.42f).coerceIn(-MAX_PERSPECTIVE_TILT_DEG, MAX_PERSPECTIVE_TILT_DEG)
        } else {
            0f
        }

        val badgeVi = buildCameraAngleBadgeVi(
            output = output,
            poseId = guidingPoseId,
            targetZoomRatio = targetZoomRatio,
            effectiveDeltaPitchDeg = effectiveDeltaPitchDeg,
            rollErrorDeg = rollErrorDeg,
            isHandheld = isHandheld,
            isAngleMatched = isCameraAngleMatched
        )

        val filterId = output.recommendedFilterId.takeIf {
            it.isNotBlank() && output.recommendedFilterScore >= 0.28f
        }

        return SceneAutoDirectorPlan(
            recommendedPoseId = recommendedPoseId,
            recommendedFilterId = filterId,
            targetZoomRatio = targetZoomRatio,
            nearestZoomPreset = nearestPreset,
            groundedAnchor = groundedAnchor,
            isPoseMirrored = isMirrored,
            perspectiveTiltXDeg = perspectiveTiltXDeg,
            perspectiveRollZDeg = perspectiveRollZDeg,
            targetPitchDeg = sceneIdealPitchDeg,
            effectiveDeltaPitchDeg = effectiveDeltaPitchDeg,
            rollErrorDeg = rollErrorDeg,
            isCameraAngleMatched = isCameraAngleMatched,
            cameraAngleBadgeVi = badgeVi
        )
    }

    internal fun inferEffectiveCategory(
        preferredCategory: PoseCategory?,
        detectedPersonCount: Int
    ): PoseCategory = when {
        preferredCategory != null -> preferredCategory
        detectedPersonCount >= 3 -> PoseCategory.CREW
        detectedPersonCount == 2 -> PoseCategory.DUO
        else -> PoseCategory.HER
    }

    internal fun chooseScenePoseId(
        output: DirectorFrameOutput,
        category: PoseCategory,
        currentPitchDeg: Float = 0f,
        currentZoomRatio: Float = 1.0f,
        isHandheld: Boolean = false
    ): String {
        val isMale = category == PoseCategory.HIM
        val isDuo = category == PoseCategory.DUO
        val isCrew = category == PoseCategory.CREW
        val hasDrinkware = output.primaryPropLabel in setOf("cup", "wine glass", "bowl", "bottle")
        val isDoorway = output.topSceneId == "doorway_shopfront" ||
            output.primaryPropLabel == "doorframe"

        val affordancePose = when (output.affordanceKind) {
            AffordanceKind.CLUTTER_RESCUE -> when {
                isCrew -> "crew_table_toast"
                isDuo -> "duo_portrait_cheek"
                isMale -> "him_portrait_three_quarter"
                else -> "her_portrait_side_glow"
            }

            AffordanceKind.BOOK_WORKSPACE -> when {
                isCrew -> "crew_table_toast"
                isDuo -> "duo_halfbody_embrace"
                isMale -> "him_bookstore_browse"
                else -> "her_reading_book_cafe"
            }

            AffordanceKind.TABLE_INTERACT -> when {
                isCrew -> "crew_table_toast"

                isDuo -> "duo_halfbody_embrace"

                isMale -> if (hasDrinkware) "him_cafe_hold_cup" else "him_cafe_lean_forward"

                isHandheld && currentPitchDeg <= HIGH_ANGLE_POSTURE_TRIGGER_DEG ->
                    "her_high_angle_look_up"

                hasDrinkware -> "her_cafe_hold_cup"

                else -> "her_cafe_chin_rest"
            }

            AffordanceKind.SIT_PROP -> when {
                isCrew -> "crew_four_v_formation"

                isDuo -> "duo_bench_sit_chat"

                isMale -> if (output.topSceneId == "stairs_steps") {
                    "him_stairs_elbow_knee"
                } else {
                    "him_sitting_steps"
                }

                output.topSceneId == "stairs_steps" -> "her_stairs_sit_knees"

                else -> "her_sitting_ledge"
            }

            AffordanceKind.VERTICAL_LEAN -> when {
                isCrew -> "crew_four_v_formation"
                isDuo -> "duo_lean_shoulder"
                isMale -> if (isDoorway) "him_doorway_frame_lean" else "him_tree_pole_lean"
                isDoorway -> "her_doorway_peek_lean"
                else -> "her_tree_pole_lean"
            }

            AffordanceKind.FLORAL_GARDEN -> when {
                isCrew -> "crew_four_v_formation"

                isDuo -> "duo_bench_sit_chat"

                isMale -> "him_street_crouch_cool"

                currentZoomRatio >= 1.45f ||
                    output.shotScale == DirectorShotScale.PORTRAIT_CLOSEUP ->
                    "her_flower_smell_closeup"

                else -> "her_flower_crouch_touch"
            }

            AffordanceKind.VEHICLE_SIDE -> when {
                isCrew -> "crew_four_v_formation"
                isDuo -> "duo_back_to_back_cool"
                isMale -> "him_motorbike_sit_cool"
                else -> "her_motorbike_hip_lean"
            }

            AffordanceKind.FREE_STANDING -> null
        }
        if (affordancePose != null) {
            return affordancePose
        }

        // Camera posture perspective trigger: High-Angle Overhead or Low-Angle Hero
        if (isHandheld && !isCrew) {
            if (!isMale && !isDuo && currentPitchDeg <= HIGH_ANGLE_POSTURE_TRIGGER_DEG) {
                return "her_high_angle_look_up"
            }
            if (currentPitchDeg >= LOW_ANGLE_POSTURE_TRIGGER_DEG &&
                output.topSceneId in PERSPECTIVE_WALK_SCENES &&
                currentZoomRatio <= 1.35f
            ) {
                return when {
                    isDuo -> "duo_pov_follow_me"
                    isMale -> "him_low_angle_stride"
                    else -> "her_low_angle_stride"
                }
            }
        }

        // Scene vanishing-point / leading-lines geometry trigger
        val perspective = output.perspectiveGeometry
        if (perspective.hasStrongPerspective && !isCrew) {
            when (perspective.dominantSide) {
                PerspectiveSide.LEFT_WALL, PerspectiveSide.RIGHT_WALL -> {
                    if (isMale && currentZoomRatio <= 1.35f) {
                        return "him_wall_depth_lean"
                    }
                    if (!isMale && !isDuo) {
                        return if (currentZoomRatio >= 1.12f ||
                            output.shotScale == DirectorShotScale.HALF_BODY
                        ) {
                            "her_pov_hand_reach"
                        } else {
                            "her_wall_cross_legs"
                        }
                    }
                    if (isDuo) {
                        return "duo_pov_follow_me"
                    }
                }

                PerspectiveSide.TUNNEL_CENTER -> {
                    return when {
                        isDuo -> "duo_pov_follow_me"

                        isMale -> "him_low_angle_stride"

                        output.shotScale == DirectorShotScale.HALF_BODY ||
                            currentZoomRatio >= 1.15f -> "her_pov_hand_reach"

                        else -> "her_low_angle_stride"
                    }
                }

                PerspectiveSide.NONE -> Unit
            }
        }

        val categoryPrefix = when (category) {
            PoseCategory.HER -> "her_"
            PoseCategory.HIM -> "him_"
            PoseCategory.DUO -> "duo_"
            PoseCategory.CREW -> "crew_"
        }
        val matchedFromTop = output.topPoseIds.firstOrNull { it.startsWith(categoryPrefix) }
        if (matchedFromTop != null) {
            return matchedFromTop
        }

        return fallbackPoseForScene(
            sceneId = output.topSceneId,
            isMale = isMale,
            isDuo = isDuo,
            isCrew = isCrew
        )
    }

    private fun fallbackPoseForScene(
        sceneId: String,
        isMale: Boolean,
        isDuo: Boolean,
        isCrew: Boolean
    ): String = when (sceneId) {
        "doorway_shopfront" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_lean_shoulder"
            isMale -> "him_doorway_frame_lean"
            else -> "her_doorway_peek_lean"
        }

        "vehicle_motorbike_side" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_back_to_back_cool"
            isMale -> "him_motorbike_sit_cool"
            else -> "her_motorbike_hip_lean"
        }

        "crosswalk_intersection" -> when {
            isCrew -> "crew_three_standing"
            isDuo -> "duo_walking_look_each"
            isMale -> "him_crosswalk_stride"
            else -> "her_crosswalk_stride"
        }

        "garden_flowers" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_bench_sit_chat"
            isMale -> "him_street_crouch_cool"
            else -> "her_flower_crouch_touch"
        }

        "rooftop_skyline" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_back_to_back_cool"
            isMale -> "him_rooftop_railing_lean"
            else -> "her_rooftop_breeze_arms"
        }

        "mirror_elevator_indoor" -> when {
            isCrew -> "crew_three_standing"
            isDuo -> "duo_halfbody_embrace"
            isMale -> "him_mirror_casual_fit"
            else -> "her_mirror_phone_ootd"
        }

        "bookstore_workspace" -> when {
            isCrew -> "crew_table_toast"
            isDuo -> "duo_halfbody_embrace"
            isMale -> "him_bookstore_browse"
            else -> "her_reading_book_cafe"
        }

        "corridor_arch" -> when {
            isCrew -> "crew_three_standing"
            isDuo -> "duo_pov_follow_me"
            isMale -> "him_wall_depth_lean"
            else -> "her_low_angle_stride"
        }

        "cafe_table" -> when {
            isCrew -> "crew_table_toast"
            isDuo -> "duo_halfbody_embrace"
            isMale -> "him_cafe_hold_cup"
            else -> "her_cafe_hold_cup"
        }

        "indoor_window" -> when {
            isCrew -> "crew_table_toast"
            isDuo -> "duo_halfbody_embrace"
            isMale -> "him_cafe_lean_forward"
            else -> "her_window_daydream"
        }

        "stairs_steps" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_bench_sit_chat"
            isMale -> "him_stairs_elbow_knee"
            else -> "her_stairs_sit_knees"
        }

        "ledge_bench" -> when {
            isCrew -> "crew_three_standing"
            isDuo -> "duo_bench_sit_chat"
            isMale -> "him_sitting_steps"
            else -> "her_bench_side_stretch"
        }

        "railing_balcony", "waterfront_beach" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_walking_look_each"
            isMale -> "him_rooftop_railing_lean"
            else -> "her_beach_hat_breeze"
        }

        "tree_pole_pillar" -> when {
            isCrew -> "crew_three_standing"
            isDuo -> "duo_lean_shoulder"
            isMale -> "him_tree_pole_lean"
            else -> "her_tree_pole_lean"
        }

        "wall_facade" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_back_to_back_cool"
            isMale -> "him_arms_crossed_wall"
            else -> "her_wall_cross_legs"
        }

        "night_city" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_back_to_back_cool"
            isMale -> "him_street_crouch_cool"
            else -> "her_street_bag_ootd"
        }

        else -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_walking_look_each"
            isMale -> "him_jacket_over_shoulder"
            else -> "her_street_bag_ootd"
        }
    }

    internal fun computeSceneTargetZoom(
        output: DirectorFrameOutput,
        poseId: String,
        currentZoomRatio: Float,
        minZoomRatio: Float,
        maxZoomRatio: Float
    ): Float {
        val effectiveMin = minZoomRatio.coerceIn(MIN_SAFE_ZOOM, 1.0f)
        val reportedMax = if (maxZoomRatio > 1.05f) maxZoomRatio else MAX_SAFE_ZOOM
        val effectiveMax = reportedMax.coerceIn(1.0f, MAX_SAFE_ZOOM)
        val objects = output.perception.detectedObjects

        when (poseId) {
            "her_low_angle_stride", "him_low_angle_stride" -> {
                val wideTarget = if (effectiveMin <= 0.75f) 0.80f else 1.0f
                return wideTarget.coerceIn(effectiveMin, effectiveMax)
            }

            "duo_pov_follow_me", "her_crosswalk_stride", "him_crosswalk_stride" -> {
                val followTarget = if (effectiveMin <= 0.75f) 0.85f else 1.0f
                return followTarget.coerceIn(effectiveMin, effectiveMax)
            }

            "her_pov_hand_reach" -> return 1.0f.coerceIn(effectiveMin, effectiveMax)

            "her_high_angle_look_up" -> return 1.25f.coerceIn(effectiveMin, effectiveMax)

            "him_wall_depth_lean" -> return 1.05f.coerceIn(effectiveMin, effectiveMax)

            "her_flower_smell_closeup" -> return 1.85f.coerceIn(effectiveMin, effectiveMax)

            "her_mirror_phone_ootd", "him_mirror_casual_fit" ->
                return 1.15f.coerceIn(effectiveMin, effectiveMax)
        }

        val rawTarget = when (output.affordanceKind) {
            AffordanceKind.CLUTTER_RESCUE -> 2.0f

            AffordanceKind.BOOK_WORKSPACE -> 1.35f

            AffordanceKind.TABLE_INTERACT -> {
                val tableArea = objects
                    .filter { it.category == "dining table" }
                    .maxOfOrNull { it.area } ?: 0.14f
                when {
                    tableArea < 0.08f -> 1.50f
                    tableArea > 0.28f -> 1.15f
                    else -> 1.35f
                }
            }

            AffordanceKind.SIT_PROP -> {
                val seatHeight = objects
                    .filter { it.category in setOf("bench", "chair", "couch") }
                    .maxOfOrNull { it.height } ?: 0.28f
                (0.36f / seatHeight.coerceAtLeast(0.15f)).coerceIn(1.0f, 1.45f)
            }

            AffordanceKind.VERTICAL_LEAN -> {
                val verticalHeight = objects
                    .filter {
                        it.category in setOf(
                            "potted plant",
                            "stop sign",
                            "traffic light",
                            "fire hydrant",
                            "parking meter"
                        )
                    }
                    .maxOfOrNull { it.height }
                when {
                    verticalHeight != null && verticalHeight < 0.34f -> 1.35f
                    verticalHeight == null && output.verticalPropScore in 0.20f..0.44f -> 1.25f
                    else -> 1.0f
                }
            }

            AffordanceKind.FLORAL_GARDEN -> 1.20f

            AffordanceKind.VEHICLE_SIDE -> 1.05f

            AffordanceKind.FREE_STANDING -> {
                when {
                    poseId.contains("portrait") ||
                        output.shotScale == DirectorShotScale.PORTRAIT_CLOSEUP -> 1.85f

                    poseId.startsWith("crew_") && effectiveMin <= 0.70f -> 0.70f

                    output.topSceneId in WIDE_ARCHITECTURE_SCENES &&
                        output.deltaZoomLog2 <= -0.35f &&
                        effectiveMin <= 0.70f -> 0.65f

                    output.shotScale == DirectorShotScale.HALF_BODY -> 1.30f

                    else -> {
                        val neuralZoom =
                            currentZoomRatio.coerceAtLeast(0.6f) *
                                2.0f.pow(output.deltaZoomLog2.coerceIn(-0.6f, 0.7f) * 0.55f)
                        neuralZoom.coerceIn(0.85f, 1.45f)
                    }
                }
            }
        }

        val quantized = (rawTarget * 20f).roundToInt() / 20f
        return quantized.coerceIn(effectiveMin, effectiveMax)
    }

    internal fun computeSceneIdealPitchDeg(output: DirectorFrameOutput, poseId: String): Float =
        when (poseId) {
            "her_low_angle_stride", "him_low_angle_stride" -> 6.5f

            "her_high_angle_look_up" -> -9.5f

            "her_flower_crouch_touch", "him_street_crouch_cool" -> -3.5f

            "her_pov_hand_reach", "duo_pov_follow_me" -> 1.0f

            "him_wall_depth_lean" -> 2.0f

            else -> when {
                output.affordanceKind == AffordanceKind.TABLE_INTERACT ||
                    output.affordanceKind == AffordanceKind.BOOK_WORKSPACE ||
                    output.topSceneId in setOf("cafe_table", "bookstore_workspace") -> -4.5f

                output.affordanceKind == AffordanceKind.CLUTTER_RESCUE ||
                    poseId.contains("portrait") ||
                    output.shotScale == DirectorShotScale.PORTRAIT_CLOSEUP -> 1.0f

                output.affordanceKind == AffordanceKind.SIT_PROP ||
                    output.topSceneId in setOf("stairs_steps", "ledge_bench") -> -1.5f

                output.affordanceKind == AffordanceKind.VERTICAL_LEAN ||
                    output.affordanceKind == AffordanceKind.VEHICLE_SIDE ||
                    output.topSceneId in setOf(
                        "tree_pole_pillar",
                        "doorway_shopfront",
                        "vehicle_motorbike_side"
                    ) -> 2.5f

                output.shotScale == DirectorShotScale.FULL_BODY -> 2.0f

                else -> 0.0f
            }
        }

    internal fun mapZoomToNearestPreset(zoomRatio: Float, minZoomRatio: Float): CameraZoomPreset =
        when {
            zoomRatio >= 1.60f -> CameraZoomPreset.TELEPHOTO
            minZoomRatio <= 0.65f && zoomRatio <= 0.78f -> CameraZoomPreset.ULTRA_WIDE
            else -> CameraZoomPreset.WIDE
        }

    private fun resolveReferenceStructureCx(output: DirectorFrameOutput, poseId: String): Float? {
        if (output.verticalPropCx != null) return output.verticalPropCx
        if (poseId == "him_wall_depth_lean") {
            return when (output.perspectiveGeometry.dominantSide) {
                PerspectiveSide.LEFT_WALL -> 0.12f
                PerspectiveSide.RIGHT_WALL -> 0.88f
                else -> null
            }
        }
        return null
    }

    private fun projectAnchorWithScenePerspective(
        baseAnchor: NormalizedAnchor,
        poseId: String,
        affordanceKind: AffordanceKind,
        perspective: PerspectiveGeometry,
        effectiveDeltaPitchDeg: Float,
        isHandheld: Boolean
    ): NormalizedAnchor {
        var resolvedCx = baseAnchor.cx
        var resolvedH = baseAnchor.h

        if (affordanceKind == AffordanceKind.FREE_STANDING && perspective.hasStrongPerspective) {
            val vpX = perspective.vanishingPointX ?: 0.50f
            when {
                poseId == "him_wall_depth_lean" -> {
                    resolvedCx = when (perspective.dominantSide) {
                        PerspectiveSide.LEFT_WALL -> 0.37f
                        PerspectiveSide.RIGHT_WALL -> 0.63f
                        else -> (0.50f + (vpX - 0.50f) * 0.45f)
                    }
                    resolvedH = maxOf(resolvedH, 0.58f)
                }

                poseId in setOf(
                    "duo_pov_follow_me",
                    "her_low_angle_stride",
                    "him_low_angle_stride",
                    "her_pov_hand_reach"
                ) -> {
                    resolvedCx = 0.50f * 0.45f + vpX * 0.55f
                    resolvedH = maxOf(resolvedH, 0.58f)
                }
            }
        }

        if (!isHandheld) {
            return baseAnchor.copy(
                cx = resolvedCx.coerceIn(0.26f, 0.74f),
                h = resolvedH.coerceIn(0.38f, 0.64f)
            )
        }

        val pitchCyShift = (-effectiveDeltaPitchDeg * 0.0028f).coerceIn(-0.045f, 0.045f)
        val minH = when {
            poseId in PERSPECTIVE_POSE_IDS -> 0.56f
            affordanceKind == AffordanceKind.VERTICAL_LEAN -> 0.54f
            affordanceKind == AffordanceKind.VEHICLE_SIDE -> 0.54f
            affordanceKind == AffordanceKind.FLORAL_GARDEN -> 0.50f
            affordanceKind == AffordanceKind.SIT_PROP -> 0.48f
            affordanceKind == AffordanceKind.TABLE_INTERACT -> 0.48f
            affordanceKind == AffordanceKind.BOOK_WORKSPACE -> 0.48f
            affordanceKind == AffordanceKind.CLUTTER_RESCUE -> 0.54f
            else -> 0.44f
        }
        return NormalizedAnchor(
            cx = resolvedCx.coerceIn(0.26f, 0.74f),
            cy = (baseAnchor.cy + pitchCyShift).coerceIn(0.42f, 0.58f),
            h = resolvedH.coerceIn(minH, 0.64f)
        )
    }

    private fun buildCameraAngleBadgeVi(
        output: DirectorFrameOutput,
        poseId: String,
        targetZoomRatio: Float,
        effectiveDeltaPitchDeg: Float,
        rollErrorDeg: Float,
        isHandheld: Boolean,
        isAngleMatched: Boolean
    ): String {
        val zoomTag = String.format(Locale.US, "%.1fx", targetZoomRatio)
        val sceneTag = when {
            poseId in setOf("her_low_angle_stride", "him_low_angle_stride") ->
                "Phối cảnh góc thấp"

            poseId == "her_high_angle_look_up" -> "Phối cảnh góc cao"

            poseId == "her_pov_hand_reach" -> "Phối cảnh POV sâu"

            poseId == "duo_pov_follow_me" -> "Đường dẫn đôi"

            poseId == "him_wall_depth_lean" -> "Tựa tường điểm tụ"

            output.affordanceKind == AffordanceKind.VEHICLE_SIDE -> "Góc bên xe"

            output.affordanceKind == AffordanceKind.FLORAL_GARDEN -> "Góc vườn hoa"

            output.affordanceKind == AffordanceKind.BOOK_WORKSPACE -> "Góc đọc sách"

            output.affordanceKind == AffordanceKind.VERTICAL_LEAN ->
                if (output.topSceneId == "doorway_shopfront") "Góc cửa quán" else "Góc tựa cột"

            output.affordanceKind == AffordanceKind.TABLE_INTERACT -> "Góc bàn cafe"

            output.affordanceKind == AffordanceKind.SIT_PROP -> "Góc ghế/bậc"

            output.affordanceKind == AffordanceKind.CLUTTER_RESCUE -> "Xóa rối $zoomTag"

            output.topSceneId == "crosswalk_intersection" -> "Qua vạch phố"

            output.topSceneId == "rooftop_skyline" -> "Góc sân thượng"

            output.topSceneId == "mirror_elevator_indoor" -> "Góc chụp gương"

            output.perspectiveGeometry.hasStrongPerspective -> "Phối cảnh điểm tụ"

            else -> "Khung $zoomTag"
        }
        if (!isHandheld) {
            return "AI đã căn $sceneTag · $zoomTag"
        }
        if (isAngleMatched) {
            return "Chuẩn góc cảnh · $sceneTag"
        }
        if (abs(effectiveDeltaPitchDeg) > ANGLE_MATCH_PITCH_TOLERANCE_DEG) {
            val deg = abs(effectiveDeltaPitchDeg).roundToInt().coerceAtLeast(1)
            return if (effectiveDeltaPitchDeg > 0f) {
                "Ngẩng máy +$deg° · $sceneTag"
            } else {
                "Chúc máy -$deg° · $sceneTag"
            }
        }
        val rollDeg = abs(rollErrorDeg).roundToInt().coerceAtLeast(1)
        return if (rollErrorDeg > 0f) {
            "Nghiêng trái $rollDeg° cân cảnh"
        } else {
            "Nghiêng phải $rollDeg° cân cảnh"
        }
    }
}
