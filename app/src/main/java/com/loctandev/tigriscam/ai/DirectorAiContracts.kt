package com.loctandev.tigriscam.ai

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * Normalized subject bounding anchor predicted by TigrisDirectorNet (`[0, 1]` frame coordinates).
 */
data class NormalizedAnchor(val cx: Float = 0.5f, val cy: Float = 0.5f, val h: Float = 0.65f) {
    companion object {
        // Across bundled 1280px pose PNGs, default opaque artwork spans y = [0.037 .. 0.963]
        private const val DEFAULT_HEAD_V = 0.037f
        private const val DEFAULT_FOOT_V = 0.963f

        /**
         * Constructs a [NormalizedAnchor] whose drawn white shoe/bottom edge lands directly on
         * [footY] (the detected sidewalk/ground plane or bottom frame edge) with true opaque human
         * height [bodyHeight] across the full far-to-near metric range (`0.12f..0.93f`).
         */
        fun fromGroundFoot(
            cx: Float,
            footY: Float,
            bodyHeight: Float,
            headV: Float = DEFAULT_HEAD_V,
            footV: Float = DEFAULT_FOOT_V
        ): NormalizedAnchor {
            val safeBodyH = bodyHeight.coerceIn(0.12f, 0.93f)
            val opaqueSpan = (footV - headV).coerceIn(0.68f, 0.96f)
            val pngH = (safeBodyH / opaqueSpan).coerceIn(0.12f, 0.94f)
            val safeFootY = footY.coerceIn(0.56f, 0.998f)
            val centerToShoeRatio = (footV - 0.50f).coerceIn(0.30f, 0.49f)
            val resolvedCy = (safeFootY - pngH * centerToShoeRatio).coerceIn(0.14f, 0.88f)
            return NormalizedAnchor(
                cx = cx.coerceIn(0.16f, 0.84f),
                cy = resolvedCy,
                h = pngH
            )
        }
    }
}

/**
 * Shot scale classes matching `shot_scale_logits` output indices (`0, 1, 2`).
 */
enum class DirectorShotScale(val index: Int, val hintCode: Float) {
    FULL_BODY(index = 0, hintCode = 0.0f),
    HALF_BODY(index = 1, hintCode = 0.5f),
    PORTRAIT_CLOSEUP(index = 2, hintCode = 1.0f);

    companion object {
        fun fromIndex(index: Int): DirectorShotScale =
            entries.firstOrNull { it.index == index } ?: FULL_BODY

        fun hintFromZoomRatio(zoomRatio: Float): Float = when {
            zoomRatio < 1.1f -> FULL_BODY.hintCode
            zoomRatio < 1.65f -> HALF_BODY.hintCode
            else -> PORTRAIT_CLOSEUP.hintCode
        }
    }
}

/**
 * Pure-JVM representation of a normalized 2D/3D MediaPipe pose landmark.
 */
data class PoseLandmarkPoint(
    val x: Float,
    val y: Float,
    val z: Float = 0f,
    val visibility: Float = 1f,
    val presence: Float = 1f
)

/**
 * Normalized `[0, 1]` bounding box of an object/prop/obstacle detected on the live camera frame.
 */
data class DetectedSceneObject(
    val category: String,
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    val centerX: Float
        get() = 0.5f * (left + right)

    val centerY: Float
        get() = 0.5f * (top + bottom)

    val width: Float
        get() = (right - left).coerceAtLeast(0f)

    val height: Float
        get() = (bottom - top).coerceAtLeast(0f)

    val area: Float
        get() = width * height
}

/**
 * Physical scene interaction affordance resolved by [SpatialAffordanceSolver].
 */
enum class AffordanceKind {
    FREE_STANDING,
    VERTICAL_LEAN,
    SIT_PROP,
    TABLE_INTERACT,
    CLUTTER_RESCUE,
    VEHICLE_SIDE,
    BOOK_WORKSPACE,
    FLORAL_GARDEN
}

/**
 * Aggregated MediaPipe perception results for a single analyzed frame.
 */
data class MediaPipePerception(
    val personCount: Int = 0,
    val poseLandmarks: List<List<PoseLandmarkPoint>> = emptyList(),
    val detectedFaceCount: Int = 0,
    val allEyesOpen: Boolean = true,
    val isOpenPalmDetected: Boolean = false,
    val openPalmScore: Float = 0f,
    val motionDelta: Float = 0f,
    val detectedObjects: List<DetectedSceneObject> = emptyList()
)

/**
 * Trigger mode for hands-free Smart Auto-Shutter.
 */
enum class AutoShutterMode {
    OFF,
    POSE_OR_PALM,
    POSE_ONLY,
    PALM_ONLY
}

/**
 * Discrete step of the Smart Auto-Shutter state machine.
 */
enum class AutoShutterStep {
    IDLE,
    HOLDING,
    COUNTDOWN_3,
    COUNTDOWN_2,
    COUNTDOWN_1,
    FIRE,
    COOLDOWN
}

/**
 * Reason that initiated the current Smart Auto-Shutter countdown or fire event.
 */
enum class AutoShutterTriggerReason {
    POSE_MATCH,
    OPEN_PALM
}

/**
 * Snapshot of the Smart Auto-Shutter state machine for UI rendering and capture triggers.
 */
data class AutoShutterStatus(
    val mode: AutoShutterMode = AutoShutterMode.OFF,
    val step: AutoShutterStep = AutoShutterStep.IDLE,
    val holdProgress: Float = 0f,
    val countdownNumber: Int? = null,
    val triggerReason: AutoShutterTriggerReason? = null,
    val remainingCooldownMs: Long = 0L
) {
    val isTriggerFired: Boolean
        get() = step == AutoShutterStep.FIRE
}

/**
 * Origin of the active `TigrisDirectorNet` `.tflite` weights running on device.
 */
enum class DirectorModelSource {
    BUNDLED,
    OTA
}

/**
 * 4-Tier Dead-Zone and Extreme-Angle triage classification resolved by
 * [DeadZoneAndExtremeAngleSolver].
 */
enum class DeadZoneTriageMode {
    NORMAL,
    UNSHOOTABLE_BLOCKED,
    GROUND_OVERHEAD_CREATIVE,
    SKY_LOW_ANGLE_CREATIVE,
    CRAMPED_CORNER_RESCUE
}

/**
 * Complete smoothed on-device AI director output emitted per analyzed frame.
 */
data class DirectorFrameOutput(
    val timestampMs: Long,
    val topSceneId: String,
    val topSceneScore: Float,
    val sceneScores: List<Float>,
    val shotScale: DirectorShotScale,
    val shotScaleScore: Float,
    val topPoseIds: List<String>,
    val topPoseScores: List<Float>,
    val recommendedFilterId: String,
    val recommendedFilterScore: Float,
    val deltaPitchDeg: Float,
    val deltaRollDeg: Float,
    val deltaZoomLog2: Float,
    val anchor: NormalizedAnchor,
    val poseMatchScore: Float,
    val perception: MediaPipePerception,
    val autoShutterStatus: AutoShutterStatus,
    val inferenceLatencyMs: Float,
    val aiFps: Float,
    val isThrottled: Boolean,
    val modelVersion: Int = RemoteModelUpdater.DEFAULT_BUNDLED_VERSION,
    val modelSource: DirectorModelSource = DirectorModelSource.BUNDLED,
    val verticalPropCx: Float? = null,
    val verticalPropScore: Float = 0f,
    val clutterScore: Float = 0f,
    val affordanceKind: AffordanceKind = AffordanceKind.FREE_STANDING,
    val obstacleCoverage: Float = 0f,
    val primaryPropLabel: String? = null,
    val isWorldLocked: Boolean = false,
    val perspectiveGeometry: PerspectiveGeometry = PerspectiveGeometry(),
    val isSceneCut: Boolean = false,
    val lightingReport: SceneLightingReport = SceneLightingReport(),
    val neuralAffordanceKind: AffordanceKind? = null,
    val contactPointXy: Pair<Float, Float>? = null,
    val verticalPropWidthFrac: Float = 0.045f,
    val neuralBodyH: Float = 0.52f,
    val estimatedDistanceMeters: Float = 3.2f,
    val primaryReferenceKind: ReferenceAnchorKind? = null,
    val distanceBadgeVi: String? = null,
    val hasForegroundDoorwayPortal: Boolean = false,
    val hasFullLengthMirrorFrame: Boolean = false,
    val mirrorLeftX: Float? = null,
    val mirrorRightX: Float? = null,
    val mirrorBottomY: Float? = null,
    val seatFacesLeft: Boolean? = null,
    val aestheticHarmony: AestheticHarmonyReport = AestheticHarmonyReport(),
    val deadZoneTriageMode: DeadZoneTriageMode = DeadZoneTriageMode.NORMAL,
    val deadZoneBadgeVi: String? = null,
    val shouldSuppressPoseOverlay: Boolean = false,
    val frameLumaStd: Float = 0.18f,
    val frameMeanGradientEnergy: Float = 0.06f,
    val isCloseGroundSurfaceFrame: Boolean = false
)

/**
 * Canonical 2D joint coordinate in `[0, 1]` frame space from `taxonomy_v1.json`.
 */
data class CanonicalJointPoint(val x: Float, val y: Float)

/**
 * Canonical pose template loaded from `ml/taxonomy_v1.json`.
 */
data class CanonicalPoseTemplate(
    val id: String,
    val index: Int,
    val category: String,
    val shotScale: DirectorShotScale,
    val displayNameVi: String,
    val defaultAnchor: NormalizedAnchor,
    val skeletonPersons: List<Map<String, CanonicalJointPoint>>
)

/**
 * Ordered class labels and canonical taxonomy parser matching `tigris_director_meta.json`
 * and `taxonomy_v1.json`.
 */
object DirectorTaxonomy {
    val SCENE_CLASSES: List<String> =
        listOf(
            "cafe_table",
            "stairs_steps",
            "ledge_bench",
            "railing_balcony",
            "street_walkway",
            "wall_facade",
            "park_foliage",
            "waterfront_beach",
            "indoor_window",
            "corridor_arch",
            "night_city",
            "open_plaza",
            "tree_pole_pillar",
            "doorway_shopfront",
            "vehicle_motorbike_side",
            "crosswalk_intersection",
            "garden_flowers",
            "rooftop_skyline",
            "mirror_elevator_indoor",
            "bookstore_workspace",
            "mountain_scenic_view",
            "festive_holiday_tet"
        )

    val SHOT_SCALE_CLASSES: List<String> =
        listOf(
            "FULL_BODY",
            "HALF_BODY",
            "PORTRAIT_CLOSEUP"
        )

    val POSE_CLASSES: List<String> =
        listOf(
            "her_standing_hip",
            "her_sitting_ledge",
            "her_look_back",
            "him_hands_pocket",
            "him_sitting_steps",
            "duo_holding_hands",
            "duo_lean_shoulder",
            "crew_three_standing",
            "her_cafe_chin_rest",
            "her_balcony_lean",
            "her_portrait_side_glow",
            "her_portrait_hand_hair",
            "him_cafe_lean_forward",
            "him_railing_look_away",
            "him_portrait_three_quarter",
            "duo_halfbody_embrace",
            "duo_portrait_cheek",
            "crew_table_toast",
            "her_tree_pole_lean",
            "him_tree_pole_lean",
            "her_low_angle_stride",
            "him_low_angle_stride",
            "her_pov_hand_reach",
            "her_high_angle_look_up",
            "him_wall_depth_lean",
            "duo_pov_follow_me",
            "her_cafe_hold_cup",
            "him_cafe_hold_cup",
            "her_doorway_peek_lean",
            "him_doorway_frame_lean",
            "her_reading_book_cafe",
            "him_bookstore_browse",
            "her_window_daydream",
            "her_crosswalk_stride",
            "him_crosswalk_stride",
            "her_motorbike_hip_lean",
            "him_motorbike_sit_cool",
            "her_street_bag_ootd",
            "him_jacket_over_shoulder",
            "her_wall_cross_legs",
            "him_arms_crossed_wall",
            "her_flower_crouch_touch",
            "her_flower_smell_closeup",
            "her_stairs_sit_knees",
            "him_stairs_elbow_knee",
            "her_rooftop_breeze_arms",
            "him_rooftop_railing_lean",
            "her_beach_hat_breeze",
            "her_bench_side_stretch",
            "him_street_crouch_cool",
            "her_mirror_phone_ootd",
            "him_mirror_casual_fit",
            "duo_back_to_back_cool",
            "duo_bench_sit_chat",
            "duo_walking_look_each",
            "crew_four_v_formation",
            "her_car_window_portrait",
            "her_car_hood_casual_lean",
            "her_bicycle_basket_stand",
            "her_cafe_chair_table_sit",
            "him_car_hood_casual_lean",
            "him_car_window_portrait",
            "him_cafe_chair_table_sit",
            "him_sidewalk_stool_coffee",
            "her_sidewalk_stool_coffee",
            "her_railing_sea_breeze",
            "her_stairs_walk_up_back",
            "her_tree_trunk_peek",
            "duo_car_side_lean",
            "duo_cafe_table_chat",
            "duo_mirror_ootd_selfie",
            "crew_stairs_sit_tier",
            "her_mirror_standing_ootd",
            "him_mirror_standing_ootd",
            "duo_mirror_standing_ootd",
            "her_scooter_side_stand_far",
            "him_scooter_lean_casual",
            "her_courtyard_plant_stand",
            "duo_sidewalk_stool_chat",
            "crew_cafe_patio_gather",
            "her_cafe_terrace_mountain_gaze",
            "her_mountain_railing_back_look",
            "her_cafe_garden_chair_chill",
            "her_cafe_window_cup_daydream",
            "her_floral_branch_gentle_touch",
            "her_bouquet_sun_shield_smile",
            "her_hillside_meadow_dress_breeze",
            "duo_mountain_cafe_balcony_chill",
            "her_xmas_tree_glow_stand",
            "her_holiday_cafe_warm_cup",
            "duo_xmas_lights_close",
            "crew_holiday_party_toast",
            "her_aodai_blossom_branch",
            "her_aodai_graceful_walk",
            "her_aodai_wooden_chair_tea",
            "him_tet_courtyard_stand",
            "duo_tet_aodai_stroll",
            "crew_tet_family_reunion",
            "her_beach_wave_walk_back",
            "duo_beach_sunset_stroll",
            "her_ground_shoe_shadow_step",
            "duo_ground_sneakers_touch",
            "crew_ground_shoe_circle",
            "her_sky_lookup_canopy_reach"
        )

    val FILTER_CLASSES: List<String> =
        listOf(
            "original",
            "tiger_gold_200",
            "obsidian_noir",
            "portra_velvet",
            "cinestill_800t",
            "fuji_classic_jade"
        )

    private val json =
        Json {
            ignoreUnknownKeys = true
        }

    /**
     * Maps MediaPipe detected person count + optional user-selected category (`0..3`) to
     * `subject_group_code` (`0 = HER, 1 = HIM, 2 = DUO, 3 = CREW`).
     */
    fun inferSubjectGroupCode(
        personCount: Int,
        defaultSoloCode: Int = 0,
        preferredGroupCode: Int? = null
    ): Int {
        if (preferredGroupCode != null) {
            return preferredGroupCode.coerceIn(0, 3)
        }
        return when {
            personCount <= 1 -> defaultSoloCode.coerceIn(0, 1)
            personCount == 2 -> 2
            else -> 3
        }
    }

    /** Parses canonical pose skeleton templates from `taxonomy_v1.json`. */
    fun parseTaxonomyPoses(rawJson: String): Map<String, CanonicalPoseTemplate> {
        val root = json.decodeFromString(TaxonomyFileDto.serializer(), rawJson)
        return root.poses.associate { dto ->
            val shotScale =
                DirectorShotScale.entries.firstOrNull { it.name == dto.shotScale }
                    ?: DirectorShotScale.FULL_BODY
            val persons =
                dto.skeletonPoints.map { jointMap ->
                    jointMap.mapNotNull { (jointName, coords) ->
                        if (coords.size >= 2) {
                            jointName to CanonicalJointPoint(x = coords[0], y = coords[1])
                        } else {
                            null
                        }
                    }.toMap()
                }
            dto.id to
                CanonicalPoseTemplate(
                    id = dto.id,
                    index = dto.index,
                    category = dto.category,
                    shotScale = shotScale,
                    displayNameVi = dto.displayNameVi,
                    defaultAnchor =
                        NormalizedAnchor(
                            cx = dto.defaultAnchor.cx,
                            cy = dto.defaultAnchor.cy,
                            h = dto.defaultAnchor.h
                        ),
                    skeletonPersons = persons
                )
        }
    }

    @Serializable
    private data class TaxonomyFileDto(val poses: List<TaxonomyPoseDto> = emptyList())

    @Serializable
    private data class TaxonomyPoseDto(
        val id: String,
        val index: Int,
        val category: String,
        @SerialName("shot_scale")
        val shotScale: String,
        @SerialName("display_name_vi")
        val displayNameVi: String,
        @SerialName("default_anchor")
        val defaultAnchor: TaxonomyAnchorDto = TaxonomyAnchorDto(),
        @SerialName("skeleton_points")
        val skeletonPoints: List<Map<String, List<Float>>> = emptyList()
    )

    @Serializable
    private data class TaxonomyAnchorDto(
        val cx: Float = 0.5f,
        val cy: Float = 0.5f,
        val h: Float = 0.65f
    )
}
