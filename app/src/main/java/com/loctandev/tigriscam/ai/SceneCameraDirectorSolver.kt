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
    val cameraAngleBadgeVi: String,
    val recommendedEv: Float = 0f,
    val lightingBadgeVi: String? = null,
    val subjectCoach: SubjectPlacementFeedback = SubjectPlacementFeedback(),
    val deadZoneTriageMode: DeadZoneTriageMode = DeadZoneTriageMode.NORMAL,
    val deadZoneBadgeVi: String? = null,
    val shouldSuppressPoseOverlay: Boolean = false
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
        "duo_pov_follow_me",
        "her_ground_shoe_shadow_step",
        "duo_ground_sneakers_touch",
        "crew_ground_shoe_circle",
        "her_sky_lookup_canopy_reach"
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
        val effectiveCategory = inferEffectiveCategory(
            preferredCategory = preferredCategory,
            detectedPersonCount = output.perception.personCount
        )
        val deadZone = DeadZoneAndExtremeAngleSolver.resolveFromOutput(
            output = output,
            currentPitchDeg = if (isSensorAvailable) currentPitchDeg else 0f,
            currentRollDeg = if (isSensorAvailable) currentRollDeg else 0f,
            effectiveCategory = effectiveCategory
        )
        if (deadZone.mode != DeadZoneTriageMode.NORMAL) {
            return buildDeadZonePlan(
                output = output,
                deadZone = deadZone,
                currentPitchDeg = currentPitchDeg,
                currentZoomRatio = currentZoomRatio,
                minZoomRatio = minZoomRatio,
                maxZoomRatio = maxZoomRatio,
                activeManualPoseId = activeManualPoseId
            )
        }

        val isHandheld = isSensorAvailable && abs(currentPitchDeg) < FLAT_DEVICE_PITCH_CUTOFF_DEG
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

        val perspectiveAnchor = projectAnchorWithScenePerspective(
            baseAnchor = output.anchor,
            poseId = guidingPoseId,
            affordanceKind = output.affordanceKind,
            perspective = output.perspectiveGeometry,
            lighting = output.lightingReport,
            effectiveDeltaPitchDeg = effectiveDeltaPitchDeg,
            isHandheld = isHandheld
        )
        val wallOrPropRefCx = resolveReferenceStructureCx(
            output = output,
            poseId = guidingPoseId
        )
        val hasRealPerson = output.perception.poseLandmarks.any { it.size >= 29 } ||
            output.perception.detectedObjects.any { it.category == "person" && it.score >= 0.45f }
        val dockedPlacement = ObjectContactDocker.dockPoseToScene(
            poseId = guidingPoseId,
            baseAnchor = perspectiveAnchor,
            affordanceKind = output.affordanceKind,
            detectedObjects = output.perception.detectedObjects,
            verticalPropCx = wallOrPropRefCx,
            verticalPropWidthFrac = output.verticalPropWidthFrac,
            neuralBodyH = output.neuralBodyH,
            neuralContactXy = output.contactPointXy,
            hasRealPersonInFrame = hasRealPerson,
            hasForegroundDoorwayPortal = output.hasForegroundDoorwayPortal,
            hasFullLengthMirrorFrame = output.hasFullLengthMirrorFrame ||
                output.primaryPropLabel == "mirror_frame",
            mirrorLeftX = output.mirrorLeftX,
            mirrorRightX = output.mirrorRightX,
            mirrorBottomY = output.mirrorBottomY,
            seatFacesLeft = output.seatFacesLeft
        )
        val groundedAnchor = dockedPlacement.anchor
        val isMirrored = dockedPlacement.isMirrored
            ?: if (wallOrPropRefCx != null) {
                VerticalPropAnalyzer.shouldMirrorPoseForProp(
                    poseId = guidingPoseId,
                    propCx = wallOrPropRefCx,
                    anchorCx = groundedAnchor.cx
                )
            } else {
                AestheticHarmonyAnalyzer.shouldMirrorForGazeLeadRoom(
                    poseId = guidingPoseId,
                    preferGazeRight = output.aestheticHarmony.preferGazeRight
                ) ?: SceneLightingAnalyzer.shouldMirrorPoseForKeyLight(
                    poseId = guidingPoseId,
                    lightDirection = output.lightingReport.lightDirection
                ) ?: false
            }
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

        val filterId = chooseSceneAndLightingFilterId(output)
        val subjectCoach = SubjectPlacementCoach.evaluate(
            perception = output.perception,
            targetAnchor = groundedAnchor,
            poseMatchScore = output.poseMatchScore,
            lighting = output.lightingReport,
            hasActivePose = guidingPoseId.isNotBlank()
        )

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
            cameraAngleBadgeVi = badgeVi,
            recommendedEv = output.lightingReport.recommendedEv,
            lightingBadgeVi = output.lightingReport.coachingBadgeVi,
            subjectCoach = subjectCoach
        )
    }

    private fun buildDeadZonePlan(
        output: DirectorFrameOutput,
        deadZone: DeadZoneTriageDecision,
        currentPitchDeg: Float,
        currentZoomRatio: Float,
        minZoomRatio: Float,
        maxZoomRatio: Float,
        activeManualPoseId: String?
    ): SceneAutoDirectorPlan {
        val filterId = chooseSceneAndLightingFilterId(output)
        if (deadZone.mode == DeadZoneTriageMode.UNSHOOTABLE_BLOCKED) {
            val safeZoom = currentZoomRatio.coerceAtLeast(MIN_SAFE_ZOOM)
            return SceneAutoDirectorPlan(
                recommendedPoseId = activeManualPoseId ?: "",
                recommendedFilterId = filterId,
                targetZoomRatio = safeZoom,
                nearestZoomPreset = mapZoomToNearestPreset(safeZoom, minZoomRatio),
                groundedAnchor = output.anchor,
                isPoseMirrored = false,
                perspectiveTiltXDeg = 0f,
                perspectiveRollZDeg = 0f,
                targetPitchDeg = 0f,
                effectiveDeltaPitchDeg = 0f,
                rollErrorDeg = 0f,
                isCameraAngleMatched = false,
                cameraAngleBadgeVi = deadZone.deadZoneBadgeVi.orEmpty(),
                recommendedEv = output.lightingReport.recommendedEv,
                lightingBadgeVi = null,
                subjectCoach = SubjectPlacementFeedback(),
                deadZoneTriageMode = DeadZoneTriageMode.UNSHOOTABLE_BLOCKED,
                deadZoneBadgeVi = deadZone.deadZoneBadgeVi,
                shouldSuppressPoseOverlay = true
            )
        }

        val effectiveMin = minZoomRatio.coerceIn(MIN_SAFE_ZOOM, 1.0f)
        val reportedMax = if (maxZoomRatio > 1.05f) maxZoomRatio else MAX_SAFE_ZOOM
        val effectiveMax = reportedMax.coerceIn(1.0f, MAX_SAFE_ZOOM)
        val triagePose = deadZone.recommendedPoseId ?: "her_portrait_side_glow"
        val resolvedPoseId = when (deadZone.mode) {
            DeadZoneTriageMode.GROUND_OVERHEAD_CREATIVE ->
                if (activeManualPoseId != null &&
                    activeManualPoseId in DeadZoneAndExtremeAngleSolver.GROUND_CREATIVE_POSE_IDS
                ) {
                    activeManualPoseId
                } else {
                    triagePose
                }

            DeadZoneTriageMode.SKY_LOW_ANGLE_CREATIVE,
            DeadZoneTriageMode.CRAMPED_CORNER_RESCUE ->
                if (activeManualPoseId != null &&
                    !DeadZoneAndExtremeAngleSolver.isFullBodyPose(activeManualPoseId)
                ) {
                    activeManualPoseId
                } else {
                    triagePose
                }

            else -> activeManualPoseId ?: triagePose
        }
        val targetZoom = (deadZone.idealZoomRatio ?: currentZoomRatio)
            .coerceIn(effectiveMin, effectiveMax)
        val nearestPreset = mapZoomToNearestPreset(targetZoom, minZoomRatio)
        val lockedAnchor = deadZone.overrideAnchor ?: output.anchor
        val badgeVi = deadZone.deadZoneBadgeVi.orEmpty()
        val subjectCoach = SubjectPlacementCoach.evaluate(
            perception = output.perception,
            targetAnchor = lockedAnchor,
            poseMatchScore = output.poseMatchScore,
            lighting = output.lightingReport,
            hasActivePose = resolvedPoseId.isNotBlank()
        )
        return SceneAutoDirectorPlan(
            recommendedPoseId = resolvedPoseId,
            recommendedFilterId = filterId,
            targetZoomRatio = targetZoom,
            nearestZoomPreset = nearestPreset,
            groundedAnchor = lockedAnchor,
            isPoseMirrored = false,
            perspectiveTiltXDeg = 0f,
            perspectiveRollZDeg = 0f,
            targetPitchDeg = currentPitchDeg,
            effectiveDeltaPitchDeg = 0f,
            rollErrorDeg = 0f,
            isCameraAngleMatched = true,
            cameraAngleBadgeVi = badgeVi,
            recommendedEv = output.lightingReport.recommendedEv,
            lightingBadgeVi = output.lightingReport.coachingBadgeVi,
            subjectCoach = subjectCoach,
            deadZoneTriageMode = deadZone.mode,
            deadZoneBadgeVi = deadZone.deadZoneBadgeVi,
            shouldSuppressPoseOverlay = false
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
        val isBistroChairTable = output.primaryPropLabel == "bistro_chair_table"
        val isTetWoodenChairTea = output.primaryPropLabel == "tet_wooden_chair_tea"
        val isLowSidewalkStool = output.primaryPropLabel == "low_sidewalk_stool"
        val isPorchSteps = output.primaryPropLabel == "porch_steps"
        val isDoorway = output.hasForegroundDoorwayPortal ||
            output.topSceneId == "doorway_shopfront" ||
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

                isDuo -> "duo_cafe_table_chat"

                isMale -> if (output.primaryPropLabel == "laptop") {
                    "him_cafe_lean_forward"
                } else {
                    "him_bookstore_browse"
                }

                else -> "her_reading_book_cafe"
            }

            AffordanceKind.TABLE_INTERACT -> {
                val isMountainCafeTerrace =
                    output.topSceneId in setOf("mountain_scenic_view", "railing_balcony") ||
                        output.aestheticHarmony.mountainVistaStrength >= 0.28f
                val isFloralGardenPatio =
                    output.topSceneId in setOf("garden_flowers", "park_foliage") ||
                        output.aestheticHarmony.floralFramingRatio >= 0.15f
                val isWindowCafe =
                    output.topSceneId == "indoor_window" ||
                        output.primaryReferenceKind == ReferenceAnchorKind.GROUND_WINDOW_SHUTTER
                when {
                    isCrew -> if (isBistroChairTable && currentZoomRatio < 1.38f) {
                        "crew_cafe_patio_gather"
                    } else {
                        "crew_table_toast"
                    }

                    isDuo -> when {
                        isMountainCafeTerrace -> "duo_mountain_cafe_balcony_chill"
                        isBistroChairTable && currentZoomRatio < 1.38f -> "duo_bench_sit_chat"
                        else -> "duo_cafe_table_chat"
                    }

                    isMale -> when {
                        isBistroChairTable -> "him_cafe_chair_table_sit"
                        hasDrinkware -> "him_cafe_hold_cup"
                        else -> "him_cafe_lean_forward"
                    }

                    isTetWoodenChairTea -> "her_aodai_wooden_chair_tea"

                    isBistroChairTable && isFloralGardenPatio -> "her_cafe_garden_chair_chill"

                    isBistroChairTable && isWindowCafe && currentZoomRatio >= 1.24f ->
                        "her_cafe_window_cup_daydream"

                    isBistroChairTable -> "her_cafe_chair_table_sit"

                    isMountainCafeTerrace -> "her_cafe_terrace_mountain_gaze"

                    isWindowCafe -> "her_cafe_window_cup_daydream"

                    isHandheld && currentPitchDeg <= HIGH_ANGLE_POSTURE_TRIGGER_DEG ->
                        "her_high_angle_look_up"

                    hasDrinkware -> "her_cafe_hold_cup"

                    else -> "her_cafe_chin_rest"
                }
            }

            AffordanceKind.SIT_PROP -> when {
                isCrew -> if (isPorchSteps || output.topSceneId == "stairs_steps") {
                    "crew_stairs_sit_tier"
                } else {
                    "crew_four_v_formation"
                }

                isDuo -> if (isLowSidewalkStool) {
                    "duo_sidewalk_stool_chat"
                } else {
                    "duo_bench_sit_chat"
                }

                isMale -> when {
                    isLowSidewalkStool -> "him_sidewalk_stool_coffee"
                    isPorchSteps || output.topSceneId == "stairs_steps" -> "him_stairs_elbow_knee"
                    else -> "him_sitting_steps"
                }

                isLowSidewalkStool -> "her_sidewalk_stool_coffee"

                isTetWoodenChairTea -> "her_aodai_wooden_chair_tea"

                isPorchSteps || output.topSceneId == "stairs_steps" -> "her_stairs_sit_knees"

                output.topSceneId in setOf(
                    "garden_flowers",
                    "park_foliage",
                    "cafe_table",
                    "mountain_scenic_view"
                ) || output.aestheticHarmony.floralFramingRatio >= 0.14f ->
                    "her_cafe_garden_chair_chill"

                else -> "her_sitting_ledge"
            }

            AffordanceKind.VERTICAL_LEAN -> when {
                isCrew -> "crew_four_v_formation"

                isDuo -> "duo_lean_shoulder"

                isMale -> if (isDoorway) "him_doorway_frame_lean" else "him_tree_pole_lean"

                isDoorway -> "her_doorway_peek_lean"

                currentZoomRatio >= 1.26f || output.shotScale != DirectorShotScale.FULL_BODY ->
                    "her_tree_trunk_peek"

                else -> "her_tree_pole_lean"
            }

            AffordanceKind.FLORAL_GARDEN -> when {
                isCrew -> if (output.topSceneId == "festive_holiday_tet") {
                    "crew_tet_family_reunion"
                } else {
                    "crew_four_v_formation"
                }

                isDuo -> if (output.topSceneId == "festive_holiday_tet") {
                    "duo_tet_aodai_stroll"
                } else if (isLowSidewalkStool) {
                    "duo_sidewalk_stool_chat"
                } else {
                    "duo_bench_sit_chat"
                }

                isMale -> if (output.topSceneId == "festive_holiday_tet") {
                    "him_tet_courtyard_stand"
                } else {
                    "him_street_crouch_cool"
                }

                currentZoomRatio >= 1.50f ||
                    output.shotScale == DirectorShotScale.PORTRAIT_CLOSEUP ->
                    "her_flower_smell_closeup"

                currentZoomRatio >= 1.22f ||
                    output.shotScale == DirectorShotScale.HALF_BODY ->
                    if (output.topSceneId == "festive_holiday_tet") {
                        "her_holiday_cafe_warm_cup"
                    } else {
                        "her_bouquet_sun_shield_smile"
                    }

                output.topSceneId == "festive_holiday_tet" ->
                    if (output.topPoseIds.firstOrNull() == "her_xmas_tree_glow_stand" ||
                        output.lightingReport.meanLuma < 0.34f
                    ) {
                        "her_xmas_tree_glow_stand"
                    } else {
                        "her_aodai_blossom_branch"
                    }

                output.topPoseIds.firstOrNull() == "her_flower_crouch_touch" ->
                    "her_flower_crouch_touch"

                else -> "her_floral_branch_gentle_touch"
            }

            AffordanceKind.VEHICLE_SIDE -> when {
                isCrew -> "crew_four_v_formation"

                isDuo -> if (output.primaryPropLabel == "car") {
                    "duo_car_side_lean"
                } else {
                    "duo_back_to_back_cool"
                }

                isMale -> when (output.primaryPropLabel) {
                    "car" -> if (
                        currentZoomRatio >= 1.28f ||
                        output.topPoseIds.firstOrNull() == "him_car_window_portrait"
                    ) {
                        "him_car_window_portrait"
                    } else {
                        "him_car_hood_casual_lean"
                    }

                    "bicycle", "scooter_front_angle" -> "him_jacket_over_shoulder"

                    else -> if (
                        output.topPoseIds.firstOrNull() == "him_scooter_lean_casual" ||
                        output.estimatedDistanceMeters >= 4.2f
                    ) {
                        "him_scooter_lean_casual"
                    } else {
                        "him_motorbike_sit_cool"
                    }
                }

                else -> when (output.primaryPropLabel) {
                    "car" -> if (
                        currentZoomRatio >= 1.28f ||
                        output.topPoseIds.firstOrNull() == "her_car_window_portrait"
                    ) {
                        "her_car_window_portrait"
                    } else {
                        "her_car_hood_casual_lean"
                    }

                    "bicycle", "scooter_front_angle" -> "her_bicycle_basket_stand"

                    else -> if (
                        output.topPoseIds.firstOrNull() == "her_scooter_side_stand_far" ||
                        output.estimatedDistanceMeters >= 4.2f
                    ) {
                        "her_scooter_side_stand_far"
                    } else {
                        "her_motorbike_hip_lean"
                    }
                }
            }

            AffordanceKind.FREE_STANDING -> when {
                output.primaryPropLabel == "mirror_frame" ||
                    output.topSceneId == "mirror_elevator_indoor" -> {
                    val catPrefix = when (category) {
                        PoseCategory.HER -> "her_"
                        PoseCategory.HIM -> "him_"
                        PoseCategory.DUO -> "duo_"
                        PoseCategory.CREW -> "crew_"
                    }
                    val rankedMatch = output.topPoseIds.firstOrNull { it.startsWith(catPrefix) }
                    rankedMatch ?: when {
                        isCrew -> "crew_three_standing"

                        isDuo -> if (currentZoomRatio >= 1.62f) {
                            "duo_mirror_ootd_selfie"
                        } else {
                            "duo_mirror_standing_ootd"
                        }

                        isMale -> if (currentZoomRatio >= 1.62f) {
                            "him_mirror_casual_fit"
                        } else {
                            "him_mirror_standing_ootd"
                        }

                        else -> if (currentZoomRatio >= 1.62f) {
                            "her_mirror_phone_ootd"
                        } else {
                            "her_mirror_standing_ootd"
                        }
                    }
                }

                output.primaryPropLabel == "noel_xmas_tree" -> when {
                    isCrew -> if (currentZoomRatio >= 1.25f) {
                        "crew_holiday_party_toast"
                    } else {
                        "crew_tet_family_reunion"
                    }

                    isDuo -> "duo_xmas_lights_close"

                    isMale -> "him_tet_courtyard_stand"

                    currentZoomRatio >= 1.28f -> "her_holiday_cafe_warm_cup"

                    else -> "her_xmas_tree_glow_stand"
                }

                output.primaryPropLabel == "tet_blossom_courtyard" -> when {
                    isCrew -> "crew_tet_family_reunion"
                    isDuo -> "duo_tet_aodai_stroll"
                    isMale -> "him_tet_courtyard_stand"
                    currentZoomRatio >= 1.28f -> "her_holiday_cafe_warm_cup"
                    else -> "her_aodai_blossom_branch"
                }

                output.primaryPropLabel == "night_fairy_lights" -> when {
                    isCrew -> "crew_holiday_party_toast"
                    isDuo -> "duo_xmas_lights_close"
                    isMale -> "him_hands_pocket"
                    currentZoomRatio >= 1.28f -> "her_holiday_cafe_warm_cup"
                    else -> "her_look_back"
                }

                output.primaryPropLabel == "crosswalk" ||
                    output.topSceneId == "crosswalk_intersection" -> when {
                    isCrew -> "crew_three_standing"
                    isDuo -> "duo_walking_look_each"
                    isMale -> "him_crosswalk_stride"
                    else -> "her_crosswalk_stride"
                }

                else -> null
            }
        }
        if (affordancePose != null) {
            return affordancePose
        }

        // If a real person already fills the frame waist-up / chest-up (no knees/ankles in view),
        // always guide with a matching portrait / half-body pose instead of a tiny full-body one!
        if (isDetectedPersonCloseupOrHalfBody(output.perception)) {
            return when {
                isCrew -> "crew_table_toast"

                isDuo -> "duo_portrait_cheek"

                isMale -> "him_portrait_three_quarter"

                output.lightingReport.condition == LightingCondition.HARSH_SUN_GLARE ->
                    "her_portrait_hand_hair"

                else -> "her_portrait_side_glow"
            }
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

        // Scene vanishing-point / leading-lines geometry trigger (urban alleys/corridors only!)
        val perspective = output.perspectiveGeometry
        val isNaturalOrCafeScene = output.topSceneId in setOf(
            "mountain_scenic_view",
            "festive_holiday_tet",
            "waterfront_beach",
            "garden_flowers",
            "park_foliage",
            "railing_balcony",
            "cafe_table",
            "indoor_window"
        )
        if (perspective.hasStrongPerspective && !isCrew && !isNaturalOrCafeScene) {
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
                    val isNarrowAlleyOrCorridor = output.topSceneId !in setOf(
                        "stairs_steps",
                        "crosswalk_intersection",
                        "open_plaza",
                        "rooftop_skyline",
                        "waterfront_beach"
                    )
                    return when {
                        isDuo -> "duo_pov_follow_me"

                        isMale -> if (isNarrowAlleyOrCorridor) {
                            "him_wall_depth_lean"
                        } else {
                            "him_low_angle_stride"
                        }

                        output.shotScale == DirectorShotScale.HALF_BODY ||
                            currentZoomRatio >= 1.15f -> "her_pov_hand_reach"

                        isNarrowAlleyOrCorridor -> "her_street_bag_ootd"

                        else -> "her_low_angle_stride"
                    }
                }

                PerspectiveSide.NONE -> Unit
            }
        }

        // Harsh sun glare / backlight protective & rim-light pose override in open scenes
        val lightingCond = output.lightingReport.condition
        if (lightingCond == LightingCondition.HARSH_SUN_GLARE && !isCrew) {
            if (output.topSceneId == "waterfront_beach") {
                return when {
                    isDuo -> "duo_beach_sunset_stroll"

                    isMale -> "him_rooftop_railing_lean"

                    currentZoomRatio >= 1.28f ||
                        output.shotScale != DirectorShotScale.FULL_BODY ->
                        "her_beach_hat_breeze"

                    else -> "her_beach_wave_walk_back"
                }
            }
            return when {
                isDuo -> "duo_walking_look_each"
                isMale -> "him_jacket_over_shoulder"
                currentZoomRatio >= 1.35f -> "her_portrait_hand_hair"
                else -> "her_look_back"
            }
        }
        if (lightingCond == LightingCondition.HARSH_BACKLIGHT && !isCrew) {
            if (output.topSceneId == "waterfront_beach") {
                return when {
                    isDuo -> "duo_beach_sunset_stroll"

                    isMale -> "him_rooftop_railing_lean"

                    currentZoomRatio >= 1.28f ||
                        output.shotScale != DirectorShotScale.FULL_BODY ->
                        "her_beach_hat_breeze"

                    else -> "her_beach_wave_walk_back"
                }
            }
            return when {
                isDuo -> "duo_holding_hands"

                isMale -> "him_portrait_three_quarter"

                currentZoomRatio >= 1.30f ||
                    output.shotScale != DirectorShotScale.FULL_BODY -> "her_portrait_side_glow"

                else -> "her_look_back"
            }
        }

        val categoryPrefix = when (category) {
            PoseCategory.HER -> "her_"
            PoseCategory.HIM -> "him_"
            PoseCategory.DUO -> "duo_"
            PoseCategory.CREW -> "crew_"
        }
        val subjectStanding = isDetectedPersonStandingUpright(output.perception.poseLandmarks)
        val matchedFromTop = output.topPoseIds.firstOrNull { cand ->
            cand.startsWith(categoryPrefix) &&
                (!subjectStanding || !isSittingOrCrouchPose(cand))
        }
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

    private fun isSittingOrCrouchPose(poseId: String): Boolean = poseId.contains("sitting") ||
        poseId.contains("bench") ||
        poseId.contains("stool") ||
        poseId.contains("chair_table_sit") ||
        poseId.contains("garden_chair_chill") ||
        poseId.contains("wooden_chair_tea") ||
        poseId.contains("stairs_sit") ||
        poseId.contains("stairs_elbow") ||
        poseId.contains("crouch")

    private fun isDetectedPersonCloseupOrHalfBody(perception: MediaPipePerception): Boolean {
        val personBox = perception.detectedObjects
            .filter { it.category == "person" && it.score >= 0.50f }
            .maxByOrNull { it.area }
        val p = perception.poseLandmarks.firstOrNull { it.size >= 29 }
        if (p != null) {
            val anklesVisible = p[27].visibility >= 0.42f || p[28].visibility >= 0.42f
            val kneesLowOrHidden =
                (p[25].visibility < 0.35f && p[26].visibility < 0.35f) ||
                    maxOf(p[25].y, p[26].y) >= 0.90f
            val shoulderSpan = kotlin.math.abs(p[11].x - p[12].x)
            if (!anklesVisible && kneesLowOrHidden && shoulderSpan >= 0.22f) {
                return true
            }
        }
        return personBox != null &&
            personBox.width >= 0.52f &&
            personBox.height >= 0.62f &&
            personBox.bottom >= 0.94f
    }

    private fun isDetectedPersonStandingUpright(
        poseLandmarks: List<List<PoseLandmarkPoint>>
    ): Boolean {
        val p = poseLandmarks.firstOrNull { it.size >= 29 } ?: return false
        val lShoulder = p[11]
        val rShoulder = p[12]
        val lHip = p[23]
        val rHip = p[24]
        val lKnee = p[25]
        val rKnee = p[26]
        val lAnkle = p[27]
        val rAnkle = p[28]
        if (lHip.visibility < 0.30f && rHip.visibility < 0.30f) return false
        val hasAnkle = lAnkle.visibility >= 0.30f || rAnkle.visibility >= 0.30f
        val hasKnee = lKnee.visibility >= 0.30f || rKnee.visibility >= 0.30f
        if (!hasAnkle && !hasKnee) return false
        val shoulderY = 0.5f * (lShoulder.y + rShoulder.y)
        val hipY = 0.5f * (lHip.y + rHip.y)
        val torsoH = (hipY - shoulderY).coerceAtLeast(0.05f)
        return if (hasAnkle) {
            val ankleY = maxOf(lAnkle.y, rAnkle.y)
            (ankleY - hipY) >= torsoH * 0.95f
        } else {
            val kneeY = maxOf(lKnee.y, rKnee.y)
            (kneeY - hipY) >= torsoH * 0.52f
        }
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
            else -> "her_floral_branch_gentle_touch"
        }

        "mountain_scenic_view" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_mountain_cafe_balcony_chill"
            isMale -> "him_rooftop_railing_lean"
            else -> "her_mountain_railing_back_look"
        }

        "festive_holiday_tet" -> when {
            isCrew -> "crew_tet_family_reunion"
            isDuo -> "duo_tet_aodai_stroll"
            isMale -> "him_tet_courtyard_stand"
            else -> "her_aodai_blossom_branch"
        }

        "waterfront_beach" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_beach_sunset_stroll"
            isMale -> "him_rooftop_railing_lean"
            else -> "her_beach_wave_walk_back"
        }

        "rooftop_skyline" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_back_to_back_cool"
            isMale -> "him_rooftop_railing_lean"
            else -> "her_rooftop_breeze_arms"
        }

        "mirror_elevator_indoor" -> when {
            isCrew -> "crew_three_standing"
            isDuo -> "duo_mirror_ootd_selfie"
            isMale -> "him_mirror_casual_fit"
            else -> "her_mirror_phone_ootd"
        }

        "bookstore_workspace" -> when {
            isCrew -> "crew_table_toast"
            isDuo -> "duo_cafe_table_chat"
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
            isDuo -> "duo_cafe_table_chat"
            isMale -> "him_cafe_hold_cup"
            else -> "her_cafe_hold_cup"
        }

        "indoor_window" -> when {
            isCrew -> "crew_table_toast"
            isDuo -> "duo_halfbody_embrace"
            isMale -> "him_cafe_lean_forward"
            else -> "her_cafe_window_cup_daydream"
        }

        "stairs_steps" -> when {
            isCrew -> "crew_stairs_sit_tier"
            isDuo -> "duo_bench_sit_chat"
            isMale -> "him_stairs_elbow_knee"
            else -> "her_stairs_walk_up_back"
        }

        "ledge_bench" -> when {
            isCrew -> "crew_three_standing"
            isDuo -> "duo_bench_sit_chat"
            isMale -> "him_sitting_steps"
            else -> "her_bench_side_stretch"
        }

        "railing_balcony" -> when {
            isCrew -> "crew_four_v_formation"
            isDuo -> "duo_walking_look_each"
            isMale -> "him_rooftop_railing_lean"
            else -> "her_railing_sea_breeze"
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
            isCrew -> "crew_holiday_party_toast"
            isDuo -> "duo_xmas_lights_close"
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

        // Never auto-zoom in further if a real person already fills >= 46% of the frame height
        // (prevents chopping off the subject's head/forehead when they are already close to lens!)
        val largestPersonHeight = objects
            .filter { it.category == "person" && it.score >= 0.45f }
            .maxOfOrNull { it.height } ?: 0f
        if (largestPersonHeight >= 0.46f) {
            return 1.0f.coerceIn(effectiveMin, effectiveMax)
        }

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

            "her_ground_shoe_shadow_step",
            "duo_ground_sneakers_touch",
            "crew_ground_shoe_circle" -> {
                val wideGround = if (effectiveMin <= 0.75f) 0.65f else 1.0f
                return wideGround.coerceIn(effectiveMin, effectiveMax)
            }

            "her_sky_lookup_canopy_reach" -> return 1.20f.coerceIn(effectiveMin, effectiveMax)

            "him_wall_depth_lean" -> return 1.05f.coerceIn(effectiveMin, effectiveMax)

            "her_flower_smell_closeup" -> return 1.85f.coerceIn(effectiveMin, effectiveMax)

            "her_car_window_portrait",
            "him_car_window_portrait",
            "her_tree_trunk_peek",
            "her_cafe_terrace_mountain_gaze",
            "her_cafe_window_cup_daydream",
            "her_bouquet_sun_shield_smile",
            "her_holiday_cafe_warm_cup",
            "crew_holiday_party_toast" -> return 1.30f.coerceIn(effectiveMin, effectiveMax)

            "duo_cafe_table_chat" -> return 1.25f.coerceIn(effectiveMin, effectiveMax)

            "her_car_hood_casual_lean",
            "him_car_hood_casual_lean",
            "duo_car_side_lean",
            "her_bicycle_basket_stand",
            "her_cafe_chair_table_sit",
            "her_cafe_garden_chair_chill",
            "him_cafe_chair_table_sit",
            "him_sidewalk_stool_coffee",
            "her_sidewalk_stool_coffee",
            "her_railing_sea_breeze",
            "her_mountain_railing_back_look",
            "her_floral_branch_gentle_touch",
            "her_hillside_meadow_dress_breeze",
            "duo_mountain_cafe_balcony_chill",
            "her_stairs_walk_up_back",
            "crew_stairs_sit_tier",
            "her_stairs_sit_knees",
            "him_stairs_elbow_knee",
            "her_xmas_tree_glow_stand",
            "duo_xmas_lights_close",
            "her_aodai_blossom_branch",
            "her_aodai_graceful_walk",
            "her_aodai_wooden_chair_tea",
            "him_tet_courtyard_stand",
            "duo_tet_aodai_stroll",
            "crew_tet_family_reunion",
            "her_beach_wave_walk_back",
            "duo_beach_sunset_stroll" -> return 1.0f.coerceIn(effectiveMin, effectiveMax)

            "her_mirror_phone_ootd",
            "him_mirror_casual_fit",
            "duo_mirror_ootd_selfie" ->
                return currentZoomRatio.coerceAtLeast(1.60f).coerceIn(effectiveMin, effectiveMax)
        }

        if (output.primaryPropLabel == "mirror_frame" || output.hasFullLengthMirrorFrame) {
            return currentZoomRatio.coerceIn(effectiveMin, effectiveMax)
        }

        if (output.hasForegroundDoorwayPortal ||
            output.primaryPropLabel in setOf("bistro_chair_table", "porch_steps") ||
            (poseId == "her_street_bag_ootd" && output.perspectiveGeometry.hasStrongPerspective)
        ) {
            return 1.0f.coerceIn(effectiveMin, effectiveMax)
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

                    verticalHeight == null &&
                        output.perception.poseLandmarks.isEmpty() &&
                        output.verticalPropScore in 0.20f..0.38f &&
                        output.estimatedDistanceMeters < 4.5f -> 1.25f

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

            "her_ground_shoe_shadow_step",
            "duo_ground_sneakers_touch",
            "crew_ground_shoe_circle" -> -45.0f

            "her_sky_lookup_canopy_reach" -> 28.0f

            "her_flower_crouch_touch", "him_street_crouch_cool" -> -3.5f

            "her_pov_hand_reach", "duo_pov_follow_me" -> 1.0f

            "him_wall_depth_lean" -> 2.0f

            "her_cafe_chair_table_sit",
            "her_stairs_sit_knees",
            "him_stairs_elbow_knee" -> 1.5f

            else -> when {
                output.primaryPropLabel in setOf("bistro_chair_table", "porch_steps") -> 1.5f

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

    internal fun chooseSceneAndLightingFilterId(output: DirectorFrameOutput): String? =
        when (output.lightingReport.condition) {
            LightingCondition.HARSH_SUN_GLARE,
            LightingCondition.OVEREXPOSED_WASHOUT -> "portra_velvet"

            LightingCondition.HARSH_BACKLIGHT,
            LightingCondition.GOLDEN_HOUR_GLOW -> "tiger_gold_200"

            LightingCondition.LOW_LIGHT_NEON -> "cinestill_800t"

            LightingCondition.BALANCED -> when {
                output.topSceneId == "night_city" ||
                    output.recommendedFilterId == "cinestill_800t" -> "cinestill_800t"

                output.aestheticHarmony.recommendedHarmonyFilterId != null &&
                    output.recommendedFilterScore < 0.55f ->
                    output.aestheticHarmony.recommendedHarmonyFilterId

                output.topSceneId in setOf(
                    "mountain_scenic_view",
                    "park_foliage",
                    "garden_flowers",
                    "crosswalk_intersection"
                ) && output.recommendedFilterScore < 0.50f -> "fuji_classic_jade"

                output.recommendedFilterId.isNotBlank() &&
                    output.recommendedFilterId != "obsidian_noir" &&
                    output.recommendedFilterScore >= 0.28f -> output.recommendedFilterId

                else -> "portra_velvet"
            }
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
        lighting: SceneLightingReport,
        effectiveDeltaPitchDeg: Float,
        isHandheld: Boolean
    ): NormalizedAnchor {
        var resolvedCx = baseAnchor.cx
        var resolvedH = baseAnchor.h

        // Gently shift open-scene subject away from blinding sun-flare hotspot quadrant
        // (except on sandy shoreline strolls where cx is already anchored on the dry/wet sand side!)
        val isShorelineStrollPose =
            poseId in setOf("duo_beach_sunset_stroll", "her_beach_wave_walk_back")
        if (affordanceKind == AffordanceKind.FREE_STANDING &&
            !isShorelineStrollPose &&
            lighting.condition == LightingCondition.HARSH_SUN_GLARE &&
            lighting.glareHotspotX != null
        ) {
            val glareX = lighting.glareHotspotX
            if (glareX < 0.35f && resolvedCx < 0.52f) {
                resolvedCx = (resolvedCx + 0.08f).coerceAtMost(0.66f)
            } else if (glareX > 0.65f && resolvedCx > 0.48f) {
                resolvedCx = (resolvedCx - 0.08f).coerceAtLeast(0.34f)
            }
        }

        if (affordanceKind == AffordanceKind.FREE_STANDING && perspective.hasStrongPerspective) {
            val vpX = perspective.vanishingPointX ?: 0.50f
            when {
                poseId == "him_wall_depth_lean" -> {
                    resolvedCx = when (perspective.dominantSide) {
                        PerspectiveSide.LEFT_WALL -> 0.37f
                        PerspectiveSide.RIGHT_WALL -> 0.63f
                        else -> (0.50f + (vpX - 0.50f) * 0.45f)
                    }
                }

                poseId in setOf(
                    "duo_pov_follow_me",
                    "her_low_angle_stride",
                    "him_low_angle_stride",
                    "her_pov_hand_reach"
                ) -> {
                    resolvedCx = 0.50f * 0.45f + vpX * 0.55f
                }
            }
        }

        if (!isHandheld) {
            return baseAnchor.copy(
                cx = resolvedCx.coerceIn(0.16f, 0.84f),
                cy = baseAnchor.cy.coerceIn(0.14f, 0.88f),
                h = resolvedH.coerceIn(0.12f, 0.94f)
            )
        }

        val pitchCyShift = (-effectiveDeltaPitchDeg * 0.0020f).coerceIn(-0.030f, 0.030f)
        return NormalizedAnchor(
            cx = resolvedCx.coerceIn(0.16f, 0.84f),
            cy = (baseAnchor.cy + pitchCyShift).coerceIn(0.14f, 0.88f),
            h = resolvedH.coerceIn(0.12f, 0.94f)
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

            poseId in setOf(
                "her_ground_shoe_shadow_step",
                "duo_ground_sneakers_touch",
                "crew_ground_shoe_circle"
            ) -> "Góc chụp giày sáng tạo"

            poseId == "her_sky_lookup_canopy_reach" -> "Góc hất nền trời"

            poseId == "her_pov_hand_reach" -> "Phối cảnh POV sâu"

            poseId == "duo_pov_follow_me" -> "Đường dẫn đôi"

            poseId == "him_wall_depth_lean" -> "Tựa tường điểm tụ"

            poseId in setOf("her_car_window_portrait", "him_car_window_portrait") ->
                "Chân dung bên ô tô"

            poseId in setOf(
                "her_cafe_terrace_mountain_gaze",
                "duo_mountain_cafe_balcony_chill"
            ) -> "Cafe sân núi"

            poseId in setOf(
                "her_mountain_railing_back_look",
                "her_hillside_meadow_dress_breeze"
            ) || output.topSceneId == "mountain_scenic_view" -> "Góc view núi"

            poseId == "her_cafe_window_cup_daydream" -> "Ô cửa quán đẹp"

            poseId == "her_cafe_garden_chair_chill" -> "Ghế vườn cafe"

            poseId in setOf(
                "her_floral_branch_gentle_touch",
                "her_bouquet_sun_shield_smile"
            ) -> "Góc hoa lá"

            poseId in setOf(
                "her_xmas_tree_glow_stand",
                "her_holiday_cafe_warm_cup",
                "duo_xmas_lights_close",
                "crew_holiday_party_toast"
            ) -> "Góc lễ hội Noel"

            poseId in setOf(
                "her_aodai_blossom_branch",
                "her_aodai_graceful_walk",
                "her_aodai_wooden_chair_tea",
                "him_tet_courtyard_stand",
                "duo_tet_aodai_stroll",
                "crew_tet_family_reunion"
            ) || output.topSceneId == "festive_holiday_tet" -> "Góc Tết du xuân"

            poseId in setOf(
                "her_beach_wave_walk_back",
                "duo_beach_sunset_stroll"
            ) || output.topSceneId == "waterfront_beach" -> "Góc biển thoáng"

            output.primaryPropLabel == "low_sidewalk_stool" ||
                poseId in setOf("him_sidewalk_stool_coffee", "her_sidewalk_stool_coffee") ->
                "Góc cafe vỉa hè"

            output.primaryPropLabel == "mirror_frame" ||
                poseId in setOf(
                    "her_mirror_phone_ootd",
                    "him_mirror_casual_fit",
                    "duo_mirror_ootd_selfie"
                ) ->
                "Góc chụp gương"

            output.primaryPropLabel == "crosswalk" ||
                poseId in setOf("her_crosswalk_stride", "him_crosswalk_stride") ->
                "Qua vạch phố"

            output.affordanceKind == AffordanceKind.VEHICLE_SIDE -> when (output.primaryPropLabel) {
                "car" -> "Góc chụp ô tô"
                "bicycle" -> "Góc xe đạp phố"
                else -> "Góc bên xe"
            }

            output.affordanceKind == AffordanceKind.FLORAL_GARDEN -> "Góc vườn hoa"

            output.affordanceKind == AffordanceKind.BOOK_WORKSPACE -> "Góc đọc sách"

            output.affordanceKind == AffordanceKind.VERTICAL_LEAN ->
                if (
                    output.hasForegroundDoorwayPortal ||
                    output.topSceneId == "doorway_shopfront" ||
                    output.primaryPropLabel == "doorframe"
                ) {
                    "Góc cửa quán"
                } else {
                    "Góc tựa cột"
                }

            output.affordanceKind == AffordanceKind.TABLE_INTERACT -> "Góc bàn cafe"

            output.affordanceKind == AffordanceKind.SIT_PROP ->
                if (output.primaryPropLabel == "porch_steps" ||
                    output.topSceneId == "stairs_steps"
                ) {
                    "Góc bậc thềm"
                } else {
                    "Góc ghế/bậc"
                }

            output.affordanceKind == AffordanceKind.CLUTTER_RESCUE -> "Xóa rối $zoomTag"

            output.topSceneId == "crosswalk_intersection" -> "Qua vạch phố"

            output.topSceneId == "rooftop_skyline" -> "Góc sân thượng"

            output.topSceneId == "mirror_elevator_indoor" -> "Góc chụp gương"

            output.perspectiveGeometry.hasStrongPerspective -> "Phối cảnh điểm tụ"

            else -> "Khung $zoomTag"
        }
        val distSuffix = output.distanceBadgeVi
            ?.takeIf { it.isNotBlank() && output.affordanceKind != AffordanceKind.CLUTTER_RESCUE }
            ?.let { " · $it" }
            ?: ""
        val isMirrorOpticsBadge = output.primaryPropLabel == "mirror_frame" &&
            !output.distanceBadgeVi.isNullOrBlank()
        if (isMirrorOpticsBadge && (!isHandheld || isAngleMatched)) {
            // Concise mirror-height & standing-distance badge fits cleanly on one line
            return output.distanceBadgeVi.orEmpty()
        }
        if (!isHandheld) {
            return "AI đã căn $sceneTag · $zoomTag$distSuffix"
        }
        if (isAngleMatched) {
            return "Chuẩn góc cảnh · $sceneTag$distSuffix"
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
