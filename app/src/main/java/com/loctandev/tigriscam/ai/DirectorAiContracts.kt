package com.loctandev.tigriscam.ai

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * Normalized subject bounding anchor predicted by TigrisDirectorNet (`[0, 1]` frame coordinates).
 */
data class NormalizedAnchor(val cx: Float = 0.5f, val cy: Float = 0.5f, val h: Float = 0.65f)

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
 * Aggregated MediaPipe perception results for a single analyzed frame.
 */
data class MediaPipePerception(
    val personCount: Int = 0,
    val poseLandmarks: List<List<PoseLandmarkPoint>> = emptyList(),
    val detectedFaceCount: Int = 0,
    val allEyesOpen: Boolean = true,
    val isOpenPalmDetected: Boolean = false,
    val openPalmScore: Float = 0f,
    val motionDelta: Float = 0f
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
    val modelSource: DirectorModelSource = DirectorModelSource.BUNDLED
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
            "open_plaza"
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
            "crew_table_toast"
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

    /** Maps MediaPipe detected person count to `subject_group_code` (`0..3`). */
    fun inferSubjectGroupCode(personCount: Int, defaultSoloCode: Int = 0): Int = when {
        personCount <= 1 -> defaultSoloCode.coerceIn(0, 1)
        personCount == 2 -> 2
        else -> 3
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
