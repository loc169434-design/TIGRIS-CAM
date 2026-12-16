package com.loctandev.tigriscam.ai

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Side of the PNG silhouette where the supporting physical prop (scooter, pole, bench, wall, table)
 * is natively located before horizontal mirroring.
 */
enum class NativePropSide {
    NONE,
    LEFT,
    RIGHT,
    CENTER,
    BOTTOM
}

/**
 * Physical contact mechanism between an interactive pose PNG and a scene object.
 */
enum class PoseInteractionType {
    NONE,
    VEHICLE_HIP_LEAN,
    VEHICLE_SIT,
    CAR_WINDOW_LEAN,
    CAR_BODY_LEAN,
    BICYCLE_HANDLE_TOUCH,
    POLE_LINE_ALIGN,
    POLE_SHOULDER_LEAN,
    SEAT_SIT,
    CAFE_CHAIR_TABLE_SIT,
    TABLE_ELBOW_REST
}

/**
 * Pixel-measured anatomical contact geometry for an interactive pose PNG asset (`1280px` height).
 */
data class PoseContactSpec(
    val type: PoseInteractionType,
    val contactU: Float,
    val contactV: Float,
    val headV: Float,
    val footV: Float,
    val pngAspect: Float,
    val nativeSide: NativePropSide
)

/**
 * Result of docking a specific pose silhouette onto a physical object or ground plane.
 */
data class DockedPosePlacement(
    val anchor: NormalizedAnchor,
    val isMirrored: Boolean?,
    val contactTargetXy: Pair<Float, Float>?
)

/**
 * Pure-JVM anatomical object-contact docker that aligns a pose silhouette's exact body contact
 * point `(contactU, contactV)` (leaning hip on scooter saddle, shoulder on utility pole/doorframe,
 * buttocks on bench seat, elbow on cafe tabletop) onto the real detected object's contact surface
 * with zero air gap and object-calibrated metric human scale.
 */
object ObjectContactDocker {
    private const val DEFAULT_VIEWPORT_ASPECT = 0.68f // Standard 2:3..3:4 portrait camera preview
    private const val SAFE_MIN_CX = 0.16f
    private const val SAFE_MAX_CX = 0.84f
    private const val SAFE_MIN_CY = 0.14f
    private const val SAFE_MAX_CY = 0.88f
    private const val SAFE_MIN_H = 0.12f
    private const val SAFE_MAX_H = 0.94f

    private val VEHICLE_CATEGORIES = setOf("motorcycle", "bicycle", "car")
    private val OBSTACLE_CATEGORIES = setOf(
        "motorcycle",
        "bicycle",
        "car",
        "bus",
        "truck",
        "suitcase"
    )
    private val SEAT_CATEGORIES = setOf("bench", "chair", "couch")
    private val TABLE_CATEGORIES = setOf("dining table")
    private val TABLETOP_PROP_CATEGORIES = setOf(
        "cup",
        "wine glass",
        "bowl",
        "bottle",
        "book",
        "laptop"
    )
    private val WAIST_CROPPED_FLUSH_POSE_IDS = setOf(
        "her_beach_hat_breeze",
        "her_mirror_phone_ootd",
        "him_mirror_casual_fit",
        "her_rooftop_breeze_arms",
        "her_balcony_lean",
        "him_railing_look_away",
        "her_portrait_side_glow",
        "her_portrait_hand_hair",
        "him_portrait_three_quarter",
        "duo_portrait_cheek",
        "duo_halfbody_embrace",
        "duo_back_to_back_cool",
        "her_flower_smell_closeup",
        "him_arms_crossed_wall",
        "her_pov_hand_reach",
        "her_high_angle_look_up",
        "her_window_daydream",
        "him_bookstore_browse",
        "her_tree_trunk_peek",
        "duo_mirror_ootd_selfie",
        "him_car_window_portrait",
        "her_cafe_terrace_mountain_gaze",
        "her_cafe_window_cup_daydream",
        "her_bouquet_sun_shield_smile",
        "her_sky_lookup_canopy_reach"
    )

    private val SPECS: Map<String, PoseContactSpec> = mapOf(
        "her_motorbike_hip_lean" to PoseContactSpec(
            type = PoseInteractionType.VEHICLE_HIP_LEAN,
            contactU = 0.22f,
            contactV = 0.46f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.588f,
            nativeSide = NativePropSide.LEFT
        ),
        "him_motorbike_sit_cool" to PoseContactSpec(
            type = PoseInteractionType.VEHICLE_SIT,
            contactU = 0.62f,
            contactV = 0.51f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.384f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_tree_pole_lean" to PoseContactSpec(
            type = PoseInteractionType.POLE_SHOULDER_LEAN,
            contactU = 0.05f,
            contactV = 0.30f,
            headV = 0.037f,
            footV = 0.961f,
            pngAspect = 0.303f,
            nativeSide = NativePropSide.LEFT
        ),
        "him_tree_pole_lean" to PoseContactSpec(
            type = PoseInteractionType.POLE_SHOULDER_LEAN,
            contactU = 0.95f,
            contactV = 0.28f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.302f,
            nativeSide = NativePropSide.RIGHT
        ),
        "her_doorway_peek_lean" to PoseContactSpec(
            type = PoseInteractionType.POLE_SHOULDER_LEAN,
            contactU = 0.14f,
            contactV = 0.36f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.295f,
            nativeSide = NativePropSide.LEFT
        ),
        "him_doorway_frame_lean" to PoseContactSpec(
            type = PoseInteractionType.POLE_SHOULDER_LEAN,
            contactU = 0.86f,
            contactV = 0.35f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.295f,
            nativeSide = NativePropSide.RIGHT
        ),
        "him_wall_depth_lean" to PoseContactSpec(
            type = PoseInteractionType.POLE_SHOULDER_LEAN,
            contactU = 0.85f,
            contactV = 0.36f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.352f,
            nativeSide = NativePropSide.RIGHT
        ),
        "her_sitting_ledge" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.45f,
            contactV = 0.60f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.613f,
            nativeSide = NativePropSide.LEFT
        ),
        "her_bench_side_stretch" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.72f,
            contactV = 0.65f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.984f,
            nativeSide = NativePropSide.RIGHT
        ),
        "duo_bench_sit_chat" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.50f,
            contactV = 0.58f,
            headV = 0.035f,
            footV = 0.964f,
            pngAspect = 0.731f,
            nativeSide = NativePropSide.CENTER
        ),
        "him_sitting_steps" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.50f,
            contactV = 0.58f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.573f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_stairs_sit_knees" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.54f,
            contactV = 0.61f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.609f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_car_window_portrait" to PoseContactSpec(
            type = PoseInteractionType.CAR_WINDOW_LEAN,
            contactU = 0.80f,
            contactV = 0.52f,
            headV = 0.037f,
            footV = 0.987f,
            pngAspect = 0.635f,
            nativeSide = NativePropSide.RIGHT
        ),
        "her_car_hood_casual_lean" to PoseContactSpec(
            type = PoseInteractionType.CAR_BODY_LEAN,
            contactU = 0.50f,
            contactV = 0.50f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.297f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_bicycle_basket_stand" to PoseContactSpec(
            type = PoseInteractionType.BICYCLE_HANDLE_TOUCH,
            contactU = 0.86f,
            contactV = 0.45f,
            headV = 0.037f,
            footV = 0.961f,
            pngAspect = 0.426f,
            nativeSide = NativePropSide.RIGHT
        ),
        "her_cafe_chair_table_sit" to PoseContactSpec(
            type = PoseInteractionType.CAFE_CHAIR_TABLE_SIT,
            contactU = 0.64f,
            contactV = 0.60f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.571f,
            nativeSide = NativePropSide.RIGHT
        ),
        "him_stairs_elbow_knee" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.50f,
            contactV = 0.60f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.473f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_cafe_chin_rest" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.94f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.668f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "her_cafe_hold_cup" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.94f,
            headV = 0.039f,
            footV = 0.990f,
            pngAspect = 0.595f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "him_cafe_hold_cup" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.93f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.590f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "him_cafe_lean_forward" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.93f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.730f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "her_reading_book_cafe" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.93f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.717f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "him_bookstore_browse" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.93f,
            headV = 0.037f,
            footV = 0.961f,
            pngAspect = 0.730f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "him_car_hood_casual_lean" to PoseContactSpec(
            type = PoseInteractionType.CAR_BODY_LEAN,
            contactU = 0.50f,
            contactV = 0.50f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.315f,
            nativeSide = NativePropSide.CENTER
        ),
        "him_car_window_portrait" to PoseContactSpec(
            type = PoseInteractionType.CAR_WINDOW_LEAN,
            contactU = 0.82f,
            contactV = 0.50f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.709f,
            nativeSide = NativePropSide.RIGHT
        ),
        "him_cafe_chair_table_sit" to PoseContactSpec(
            type = PoseInteractionType.CAFE_CHAIR_TABLE_SIT,
            contactU = 0.78f,
            contactV = 0.56f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.542f,
            nativeSide = NativePropSide.RIGHT
        ),
        "him_sidewalk_stool_coffee" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.53f,
            contactV = 0.61f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.559f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_sidewalk_stool_coffee" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.74f,
            contactV = 0.60f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.621f,
            nativeSide = NativePropSide.RIGHT
        ),
        "her_tree_trunk_peek" to PoseContactSpec(
            type = PoseInteractionType.POLE_SHOULDER_LEAN,
            contactU = 0.07f,
            contactV = 0.48f,
            headV = 0.038f,
            footV = 0.999f,
            pngAspect = 0.572f,
            nativeSide = NativePropSide.LEFT
        ),
        "duo_car_side_lean" to PoseContactSpec(
            type = PoseInteractionType.CAR_BODY_LEAN,
            contactU = 0.50f,
            contactV = 0.50f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.532f,
            nativeSide = NativePropSide.CENTER
        ),
        "duo_cafe_table_chat" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.94f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 1.335f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "crew_stairs_sit_tier" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.50f,
            contactV = 0.62f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.848f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_scooter_side_stand_far" to PoseContactSpec(
            type = PoseInteractionType.VEHICLE_HIP_LEAN,
            contactU = 0.84f,
            contactV = 0.48f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.302f,
            nativeSide = NativePropSide.RIGHT
        ),
        "him_scooter_lean_casual" to PoseContactSpec(
            type = PoseInteractionType.VEHICLE_HIP_LEAN,
            contactU = 0.18f,
            contactV = 0.48f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.360f,
            nativeSide = NativePropSide.LEFT
        ),
        "duo_sidewalk_stool_chat" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.50f,
            contactV = 0.62f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 1.112f,
            nativeSide = NativePropSide.CENTER
        ),
        "her_cafe_garden_chair_chill" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.60f,
            contactV = 0.58f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.606f,
            nativeSide = NativePropSide.RIGHT
        ),
        "her_aodai_wooden_chair_tea" to PoseContactSpec(
            type = PoseInteractionType.SEAT_SIT,
            contactU = 0.73f,
            contactV = 0.58f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 0.430f,
            nativeSide = NativePropSide.RIGHT
        ),
        "her_holiday_cafe_warm_cup" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.92f,
            headV = 0.037f,
            footV = 0.963f,
            pngAspect = 0.693f,
            nativeSide = NativePropSide.BOTTOM
        ),
        "crew_holiday_party_toast" to PoseContactSpec(
            type = PoseInteractionType.TABLE_ELBOW_REST,
            contactU = 0.50f,
            contactV = 0.92f,
            headV = 0.037f,
            footV = 0.962f,
            pngAspect = 1.078f,
            nativeSide = NativePropSide.BOTTOM
        )
    )

    fun specForPose(poseId: String): PoseContactSpec? = SPECS[poseId]

    /**
     * Upgrades weak `"bench"` / `"chair"` misclassifications on 3/4-front sidewalk scooters
     * (e.g. EfficientDet labeling a Vespa's black leather saddle as `"bench 35%"`) when pixel
     * evidence confirms a cool/metallic painted body shell above a dark rubber front tire.
     */
    fun upgradeMislabeledScooterDetections(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        detectedObjects: List<DetectedSceneObject>
    ): List<DetectedSceneObject> {
        if (argbPixels == null ||
            width < 32 ||
            height < 32 ||
            argbPixels.size < width * height
        ) {
            return detectedObjects
        }
        val alreadyHasFullGroundVehicle = detectedObjects.any {
            it.category in VEHICLE_CATEGORIES && it.score >= 0.32f && it.bottom >= 0.78f
        }
        if (alreadyHasFullGroundVehicle) return detectedObjects

        val inv255 = 1f / 255f
        var globalLeafPixels = 0
        var globalSamples = 0
        for (idx in 0 until (width * height) step 9) {
            val px = argbPixels[idx]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            if (g > r + 0.020f && g > b + 0.055f) {
                globalLeafPixels++
            }
            globalSamples++
        }
        val isNaturalFoliageScene =
            globalSamples > 0 && (globalLeafPixels.toFloat() / globalSamples) >= 0.16f
        var upgradedAny = false
        val mapped = detectedObjects.map { obj ->
            // 0. Upgrade squat vivid red/blue Vietnamese plastic sidewalk stools mislabeled as
            // "suitcase" or low-score "chair" (`c09`) into confident 0.36m sidewalk chairs!
            val isSquatStoolBox =
                obj.category in setOf("suitcase", "chair") &&
                    obj.score >= 0.20f &&
                    obj.height in 0.10f..0.28f &&
                    obj.top >= 0.34f &&
                    obj.bottom in 0.50f..0.96f &&
                    (obj.width / obj.height.coerceAtLeast(0.03f)) in 0.62f..1.52f
            if (isSquatStoolBox) {
                val sx0 = (obj.left * width).toInt().coerceIn(1, width - 3)
                val sx1 = (obj.right * width).toInt().coerceIn(sx0 + 2, width - 2)
                val sy0 = (obj.top * height).toInt().coerceIn(1, height - 3)
                val sy1 = (obj.bottom * height).toInt().coerceIn(sy0 + 2, height - 2)
                var vividPlastic = 0
                var stoolTotal = 0
                for (y in sy0..sy1 step 2) {
                    for (x in sx0..sx1 step 2) {
                        val px = argbPixels[y * width + x]
                        val r = ((px ushr 16) and 0xFF) * inv255
                        val g = ((px ushr 8) and 0xFF) * inv255
                        val b = (px and 0xFF) * inv255
                        val isRedPlastic = r >= 0.44f && (r - max(g, b)) >= 0.18f
                        val isBluePlastic = b >= 0.42f && (b - max(r, g)) >= 0.14f
                        if (isRedPlastic || isBluePlastic) {
                            vividPlastic++
                        }
                        stoolTotal++
                    }
                }
                if (stoolTotal > 0 && vividPlastic.toFloat() / stoolTotal >= 0.16f) {
                    upgradedAny = true
                    return@map obj.copy(
                        category = "chair",
                        score = max(obj.score, 0.62f)
                    )
                }
            }

            val isPartialUpperMotorcycle =
                obj.category == "motorcycle" && obj.bottom < 0.78f
            val isWeakSeatCandidate =
                !isNaturalFoliageScene &&
                    obj.category in setOf("bench", "chair") &&
                    obj.score < 0.46f
            if ((!isPartialUpperMotorcycle && !isWeakSeatCandidate) ||
                obj.centerX !in 0.14f..0.86f
            ) {
                return@map obj
            }
            val scanLeft = ((obj.left - 0.14f).coerceAtLeast(0.05f) * width).toInt()
                .coerceIn(1, width - 3)
            val scanRight = ((obj.right + 0.12f).coerceAtMost(0.95f) * width).toInt()
                .coerceIn(scanLeft + 2, width - 2)
            val bodyY0 = (height * 0.34f).toInt().coerceIn(1, height - 4)
            val bodyY1 = (height * 0.68f).toInt().coerceIn(bodyY0 + 1, height - 3)
            val tireY0 = (height * 0.64f).toInt().coerceIn(1, height - 4)
            val tireY1 = (height * 0.91f).toInt().coerceIn(tireY0 + 1, height - 2)

            var coolPaintPixels = 0
            var coolSumX = 0f
            var bodyTotal = 0
            for (y in bodyY0..bodyY1 step 2) {
                for (x in scanLeft..scanRight step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    if (luma(r, g, b) in 0.22f..0.88f && (g > r + 0.018f || b > r + 0.018f)) {
                        coolPaintPixels++
                        coolSumX += x.toFloat() / width.toFloat()
                    }
                    bodyTotal++
                }
            }

            var darkTirePixels = 0
            var tireTotal = 0
            var maxTireY = tireY0
            for (y in tireY0..tireY1 step 2) {
                var rowDark = 0
                for (x in scanLeft..scanRight step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    val lum = luma(r, g, b)
                    val chr = max(r, max(g, b)) - min(r, min(g, b))
                    if (lum < 0.21f && chr < 0.12f) {
                        darkTirePixels++
                        rowDark++
                    }
                    tireTotal++
                }
                if (rowDark >= 2) {
                    maxTireY = y
                }
            }

            val coolPaintRatio = if (bodyTotal > 0) coolPaintPixels.toFloat() / bodyTotal else 0f
            val darkTireRatio = if (tireTotal > 0) darkTirePixels.toFloat() / tireTotal else 0f
            if (coolPaintRatio >= 0.10f && darkTireRatio >= 0.022f && coolPaintPixels > 0) {
                upgradedAny = true
                val centroidX = (coolSumX / coolPaintPixels).coerceIn(0.18f, 0.82f)
                val fullLeft = (centroidX - 0.21f).coerceIn(0.06f, 0.56f)
                val fullRight = (fullLeft + 0.42f).coerceIn(0.32f, 0.94f)
                val fullTop = 0.23f
                val fullBottom = (maxTireY.toFloat() / height.toFloat()).coerceIn(0.80f, 0.89f)
                obj.copy(
                    category = "motorcycle",
                    score = 0.64f,
                    left = fullLeft,
                    top = fullTop,
                    right = fullRight,
                    bottom = fullBottom
                )
            } else {
                obj
            }
        }
        if (upgradedAny) return mapped

        val hasBlockingForegroundProp = mapped.any {
            (it.category == "person" && it.score >= 0.42f) ||
                (it.category in SEAT_CATEGORIES && it.score >= 0.46f) ||
                (it.category in TABLE_CATEGORIES && it.score >= 0.30f) ||
                (it.category in TABLETOP_PROP_CATEGORIES && it.score >= 0.24f)
        }
        val unboxedPlasticStool = if (!mapped.any {
                (it.category in SEAT_CATEGORIES && it.score >= 0.25f) ||
                    (it.category in TABLE_CATEGORIES && it.score >= 0.28f)
            }
        ) {
            detectUnboxedPlasticSidewalkStool(argbPixels, width, height)
        } else {
            null
        }
        if (unboxedPlasticStool != null) {
            return mapped + unboxedPlasticStool
        }
        val hasLaptopOrBook = mapped.any {
            it.category in setOf("laptop", "book", "keyboard") && it.score >= 0.24f
        }
        val hasTableOrTeaVase = !hasLaptopOrBook && mapped.any {
            it.category in setOf("dining table", "vase", "cup", "bowl", "teapot") &&
                it.score >= 0.22f
        }
        val hasCafeTableOrWorkspaceProp = mapped.any {
            (it.category in TABLE_CATEGORIES && it.score >= 0.24f) ||
                (it.category in TABLETOP_PROP_CATEGORIES && it.score >= 0.24f)
        }
        val hasSideChairAlready = mapped.any {
            it.category in SEAT_CATEGORIES && it.score >= 0.32f && it.bottom >= 0.64f
        }
        if (hasTableOrTeaVase && !hasSideChairAlready) {
            val unboxedTeaChair = detectUnboxedWoodenTeaChair(argbPixels, width, height)
            if (unboxedTeaChair != null) {
                return mapped + unboxedTeaChair
            }
        }
        if (hasCafeTableOrWorkspaceProp && !hasSideChairAlready) {
            val unboxedCafeChair =
                detectUnboxedAdjacentCafeChair(argbPixels, width, height, mapped)
            if (unboxedCafeChair != null) {
                return mapped + unboxedCafeChair
            }
        }
        if (hasBlockingForegroundProp) return mapped

        val unboxedScooter = detectUnboxedSidewalkScooter(argbPixels, width, height)
        return if (unboxedScooter != null) mapped + unboxedScooter else mapped
    }

    private fun detectUnboxedPlasticSidewalkStool(
        argbPixels: IntArray,
        width: Int,
        height: Int
    ): DetectedSceneObject? {
        val inv255 = 1f / 255f
        val y0 = (height * 0.44f).toInt().coerceIn(2, height - 6)
        val y1 = (height * 0.90f).toInt().coerceIn(y0 + 4, height - 2)
        val x0 = (width * 0.12f).toInt().coerceIn(2, width - 6)
        val x1 = (width * 0.90f).toInt().coerceIn(x0 + 4, width - 2)

        var redHits = 0
        var redMinX = x1
        var redMaxX = x0
        var redMinY = y1
        var redMaxY = y0
        var blueHits = 0
        var blueMinX = x1
        var blueMaxX = x0
        var blueMinY = y1
        var blueMaxY = y0
        var sampled = 0

        for (y in y0..y1 step 2) {
            for (x in x0..x1 step 2) {
                val px = argbPixels[y * width + x]
                val r = ((px ushr 16) and 0xFF) * inv255
                val g = ((px ushr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                if (r >= 0.48f && (r - max(g, b)) >= 0.22f) {
                    redHits++
                    if (x < redMinX) redMinX = x
                    if (x > redMaxX) redMaxX = x
                    if (y < redMinY) redMinY = y
                    if (y > redMaxY) redMaxY = y
                } else if (b >= 0.44f && (b - max(r, g)) >= 0.16f) {
                    blueHits++
                    if (x < blueMinX) blueMinX = x
                    if (x > blueMaxX) blueMaxX = x
                    if (y < blueMinY) blueMinY = y
                    if (y > blueMaxY) blueMaxY = y
                }
                sampled++
            }
        }
        if (sampled == 0) return null

        fun buildStool(
            hits: Int,
            minX: Int,
            maxX: Int,
            minY: Int,
            maxY: Int
        ): DetectedSceneObject? {
            if (hits.toFloat() / sampled < 0.024f || maxX <= minX || maxY <= minY) return null
            val boxCols = ((maxX - minX) / 2 + 1).coerceAtLeast(1)
            val boxRows = ((maxY - minY) / 2 + 1).coerceAtLeast(1)
            val fillDensity = hits.toFloat() / (boxCols * boxRows).toFloat()
            if (fillDensity < 0.34f) return null
            val leftN = (minX.toFloat() / width.toFloat()).coerceIn(0.08f, 0.84f)
            val rightN = (maxX.toFloat() / width.toFloat()).coerceIn(leftN + 0.10f, 0.94f)
            val topN = (minY.toFloat() / height.toFloat()).coerceIn(0.48f, 0.80f)
            val botN = (maxY.toFloat() / height.toFloat()).coerceIn(topN + 0.10f, 0.92f)
            val wN = rightN - leftN
            val hN = botN - topN
            val ar = wN / hN.coerceAtLeast(0.03f)
            return if (topN >= 0.50f && botN >= 0.64f && hN in 0.10f..0.24f && ar in 0.65f..1.48f) {
                DetectedSceneObject(
                    category = "chair",
                    score = 0.66f,
                    left = leftN,
                    top = topN,
                    right = rightN,
                    bottom = botN
                )
            } else {
                null
            }
        }

        return buildStool(redHits, redMinX, redMaxX, redMinY, redMaxY)
            ?: buildStool(blueHits, blueMinX, blueMaxX, blueMinY, blueMaxY)
    }

    internal fun detectUnboxedWoodenTeaChair(
        argbPixels: IntArray,
        width: Int,
        height: Int
    ): DetectedSceneObject? {
        val inv255 = 1f / 255f
        val y0 = (height * 0.32f).toInt().coerceIn(2, height - 6)
        val y1 = (height * 0.82f).toInt().coerceIn(y0 + 6, height - 2)
        val seatBandY0 = (height * 0.50f).toInt().coerceIn(y0, y1 - 2)
        val seatBandY1 = (height * 0.75f).toInt().coerceIn(seatBandY0 + 2, y1)
        val x0 = (width * 0.34f).toInt().coerceIn(2, width - 6)
        val x1 = (width * 0.72f).toInt().coerceIn(x0 + 6, width - 2)

        val seatXs = ArrayList<Int>(256)
        val seatYs = ArrayList<Int>(256)
        var seatBandHits = 0
        var seatBandSampled = 0
        for (y in seatBandY0..y1 step 2) {
            val inCoreSeat = y <= seatBandY1
            for (x in x0..x1 step 2) {
                val px = argbPixels[y * width + x]
                val r = ((px ushr 16) and 0xFF) * inv255
                val g = ((px ushr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                val lum = luma(r, g, b)
                if (inCoreSeat) seatBandSampled++
                if (lum in 0.03f..0.24f && r >= b + 0.015f && r >= g * 0.96f) {
                    seatXs += x
                    seatYs += y
                    if (inCoreSeat) seatBandHits++
                }
            }
        }
        if (seatBandSampled == 0 ||
            (seatBandHits.toFloat() / seatBandSampled.toFloat()) < 0.12f ||
            seatXs.size < 36
        ) {
            return null
        }
        seatXs.sort()
        seatYs.sort()
        val leftPx = seatXs[(seatXs.size * 0.06f).toInt()]
        val rightPx = seatXs[(seatXs.size * 0.94f).toInt()]
        if (rightPx <= leftPx + 4) return null

        // Trace connected dark-wood backrest upward from seatBandY0 without jumping across a bright
        // wall gap onto separate upper window shutters!
        var connectedTopPx = seatYs[(seatYs.size * 0.06f).toInt()]
        var gapRows = 0
        val colSpan = ((rightPx - leftPx) / 2 + 1).coerceAtLeast(1)
        for (y in (seatBandY0 - 2) downTo y0 step 2) {
            var rowDarkWood = 0
            for (x in leftPx..rightPx step 2) {
                val px = argbPixels[y * width + x]
                val r = ((px ushr 16) and 0xFF) * inv255
                val g = ((px ushr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                val lum = luma(r, g, b)
                if (lum in 0.03f..0.25f && r >= b + 0.015f && r >= g * 0.96f) {
                    rowDarkWood++
                }
            }
            if (rowDarkWood.toFloat() / colSpan.toFloat() >= 0.14f) {
                connectedTopPx = y
                gapRows = 0
            } else {
                gapRows++
                if (gapRows >= 2) break
            }
        }

        val leftN = (leftPx.toFloat() / width.toFloat()).coerceIn(0.36f, 0.64f)
        val rightN = (rightPx.toFloat() / width.toFloat()).coerceIn(leftN + 0.16f, 0.76f)
        val topN = (connectedTopPx.toFloat() / height.toFloat()).coerceIn(0.32f, 0.50f)
        val botN = ((seatYs[(seatYs.size * 0.96f).toInt()].toFloat() / height.toFloat()) + 0.03f)
            .coerceIn(max(0.73f, topN + 0.24f), 0.82f)
        return DetectedSceneObject(
            category = "chair",
            score = 0.68f,
            left = leftN,
            top = topN,
            right = rightN,
            bottom = botN
        )
    }

    internal fun detectUnboxedAdjacentCafeChair(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        existingObjects: List<DetectedSceneObject>
    ): DetectedSceneObject? {
        val inv255 = 1f / 255f
        val tableOrProp = existingObjects
            .filter {
                (it.category in TABLE_CATEGORIES && it.score >= 0.24f) ||
                    (it.category in TABLETOP_PROP_CATEGORIES && it.score >= 0.24f)
            }
            .maxByOrNull { it.area * it.score + 0.05f * it.score }
            ?: return null

        val preferRightSide = tableOrProp.centerX <= 0.54f
        val sideRanges = if (preferRightSide) {
            listOf(0.58f to 0.95f, 0.04f to 0.42f)
        } else {
            listOf(0.04f to 0.42f, 0.58f to 0.95f)
        }

        fun lumaAt(x: Int, y: Int): Float {
            val px = argbPixels[y * width + x]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            return luma(r, g, b)
        }

        val backY0 = (height * 0.36f).toInt().coerceIn(2, height - 8)
        val backY1 = (height * 0.62f).toInt().coerceIn(backY0 + 4, height - 6)
        val legY0 = (height * 0.62f).toInt().coerceIn(4, height - 6)
        val legY1 = (height * 0.91f).toInt().coerceIn(legY0 + 4, height - 3)

        for ((xStartF, xEndF) in sideRanges) {
            val sx0 = (xStartF * width).toInt().coerceIn(2, width - 6)
            val sx1 = (xEndF * width).toInt().coerceIn(sx0 + 6, width - 3)

            var woodOrMetalBack = 0
            var backSamples = 0
            var backGradSum = 0f
            var backLumaSum = 0f
            val hitXs = ArrayList<Int>(192)
            var minBackY = backY1
            for (y in backY0..backY1 step 2) {
                for (x in sx0..sx1 step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    val lum = luma(r, g, b)
                    val gx = abs(lumaAt(x + 1, y) - lumaAt(x - 1, y))
                    val gy = abs(lumaAt(x, y + 1) - lumaAt(x, y - 1))
                    backLumaSum += lum
                    backGradSum += 0.5f * (gx + gy)
                    backSamples++
                    val isWarmWood = lum in 0.06f..0.42f && r > b + 0.035f && r >= g
                    val isDarkMetalFrame = lum in 0.04f..0.22f && (gx + gy) >= 0.09f
                    if ((isWarmWood || isDarkMetalFrame) && (gx + gy) >= 0.045f) {
                        woodOrMetalBack++
                        hitXs += x
                        if (y < minBackY) minBackY = y
                    }
                }
            }
            if (backSamples == 0) continue
            val backHitRatio = woodOrMetalBack.toFloat() / backSamples.toFloat()
            val meanBackLuma = backLumaSum / backSamples.toFloat()
            val meanBackGrad = backGradSum / backSamples.toFloat()
            if (backHitRatio < 0.038f || meanBackLuma > 0.56f || meanBackGrad < 0.024f) {
                continue
            }

            // Verify vertical chair legs reaching y in [0.72..0.92]
            var activeLegRows = 0
            var totalLegRows = 0
            var maxLegRow = legY0
            for (y in legY0..legY1 step 2) {
                var rowVertHits = 0
                for (x in sx0..sx1 step 2) {
                    val lum = lumaAt(x, y)
                    val gx = abs(lumaAt(x + 1, y) - lumaAt(x - 1, y))
                    val gy = abs(lumaAt(x, y + 1) - lumaAt(x, y - 1))
                    if (lum <= 0.46f && gx >= 0.045f && gx > gy * 1.12f) {
                        rowVertHits++
                        hitXs += x
                    }
                }
                totalLegRows++
                if (rowVertHits >= 1) {
                    activeLegRows++
                    maxLegRow = y
                }
            }
            val legBotNorm = maxLegRow.toFloat() / height.toFloat()
            if (totalLegRows == 0 ||
                activeLegRows.toFloat() / totalLegRows.toFloat() < 0.22f ||
                legBotNorm < 0.72f ||
                hitXs.size < 14
            ) {
                continue
            }
            hitXs.sort()
            val leftN = (hitXs[(hitXs.size * 0.06f).toInt()].toFloat() / width.toFloat())
                .coerceIn(xStartF, xEndF - 0.16f)
            val rightN = (hitXs[(hitXs.size * 0.94f).toInt()].toFloat() / width.toFloat())
                .coerceIn(leftN + 0.16f, xEndF)
            val topN = (minBackY.toFloat() / height.toFloat()).coerceIn(0.34f, 0.52f)
            val botN = legBotNorm.coerceIn(max(0.72f, topN + 0.28f), 0.92f)
            return DetectedSceneObject(
                category = "chair",
                score = 0.65f,
                left = leftN,
                top = topN,
                right = rightN,
                bottom = botN
            )
        }
        return null
    }

    private fun detectUnboxedSidewalkScooter(
        argbPixels: IntArray,
        width: Int,
        height: Int
    ): DetectedSceneObject? {
        val inv255 = 1f / 255f
        // Never hallucinate a daytime pastel sidewalk Vespa on a dark night street (`c05`)
        // or in a lush green forest / mountain / garden pergola (`v5_05`, `v5_07`)!
        var lumaSum = 0f
        var organicFoliageSamples = 0
        var lumaSamples = 0
        for (i in 0 until (width * height) step 7) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            lumaSum += luma(r, g, b)
            if (g > r + 0.020f && g > b + 0.055f) {
                organicFoliageSamples++
            }
            lumaSamples++
        }
        if (lumaSamples > 0 &&
            (
                (lumaSum / lumaSamples) < 0.34f ||
                    (organicFoliageSamples.toFloat() / lumaSamples) >= 0.16f
                )
        ) {
            return null
        }
        val sides = listOf(
            Triple(0.08f, 0.54f, true),
            Triple(0.46f, 0.92f, false)
        )
        for ((xStartF, xEndF, isLeftHalf) in sides) {
            val sx0 = (xStartF * width).toInt().coerceIn(2, width - 6)
            val sx1 = (xEndF * width).toInt().coerceIn(sx0 + 4, width - 3)
            val ox0 = ((if (isLeftHalf) 0.56f else 0.08f) * width).toInt().coerceIn(2, width - 6)
            val ox1 = ((if (isLeftHalf) 0.94f else 0.44f) * width).toInt().coerceIn(
                ox0 + 4,
                width - 3
            )

            // 1. Upper dark leather saddle / handlebar grip cluster (y = 0.18..0.38)
            var saddleDark = 0
            var saddleTotal = 0
            for (y in (height * 0.18f).toInt()..(height * 0.38f).toInt() step 2) {
                for (x in sx0..sx1 step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    val chr = max(r, max(g, b)) - min(r, min(g, b))
                    if (luma(r, g, b) < 0.185f && chr < 0.11f) saddleDark++
                    saddleTotal++
                }
            }
            if (saddleTotal == 0 || saddleDark.toFloat() / saddleTotal < 0.035f) continue

            // 2. Mid painted pastel/cool body shell (y = 0.34..0.70) vs warm open sidewalk opposite
            var coolBody = 0
            var bodyTotal = 0
            var paintMinX = sx1
            var paintMaxX = sx0
            for (y in (height * 0.34f).toInt()..(height * 0.70f).toInt() step 2) {
                for (x in sx0..sx1 step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    if (luma(r, g, b) in 0.25f..0.88f && g > r + 0.020f) {
                        coolBody++
                        if (x < paintMinX) paintMinX = x
                        if (x > paintMaxX) paintMaxX = x
                    }
                    bodyTotal++
                }
            }
            if (bodyTotal == 0 || coolBody.toFloat() / bodyTotal < 0.13f) continue

            var oppWarm = 0
            var oppCool = 0
            var oppTotal = 0
            for (y in (height * 0.46f).toInt()..(height * 0.88f).toInt() step 2) {
                for (x in ox0..ox1 step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    if (r > g + 0.035f && g >= b) oppWarm++
                    if (g > r + 0.020f) oppCool++
                    oppTotal++
                }
            }
            if (oppTotal == 0 ||
                oppWarm.toFloat() / oppTotal < 0.32f ||
                oppCool.toFloat() / oppTotal > 0.06f
            ) {
                continue
            }

            // 3. Lower dark rubber tire resting on pavement (y = 0.68..0.90) above clean foreground
            var tireDark = 0
            var tireTotal = 0
            var maxTireRow = (height * 0.82f).toInt()
            for (y in (height * 0.68f).toInt()..(height * 0.90f).toInt() step 2) {
                var rowHits = 0
                for (x in sx0..sx1 step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    val chr = max(r, max(g, b)) - min(r, min(g, b))
                    if (luma(r, g, b) < 0.21f && chr < 0.12f) {
                        tireDark++
                        rowHits++
                    }
                    tireTotal++
                }
                if (rowHits >= 2) maxTireRow = y
            }
            var fgDark = 0
            var fgTotal = 0
            for (y in (height * 0.92f).toInt()..(height * 0.98f).toInt() step 2) {
                for (x in sx0..sx1 step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    if (luma(r, g, b) < 0.19f) fgDark++
                    fgTotal++
                }
            }
            val tireRatio = if (tireTotal > 0) tireDark.toFloat() / tireTotal else 0f
            val fgDarkRatio = if (fgTotal > 0) fgDark.toFloat() / fgTotal else 1f
            if (tireRatio >= 0.022f && fgDarkRatio <= 0.04f && paintMaxX > paintMinX) {
                val leftNorm = ((paintMinX.toFloat() / width.toFloat()) - 0.03f)
                    .coerceIn(0.05f, 0.70f)
                val rightNorm = ((paintMaxX.toFloat() / width.toFloat()) + 0.03f)
                    .coerceIn(leftNorm + 0.24f, 0.95f)
                val bottomNorm = (maxTireRow.toFloat() / height.toFloat()).coerceIn(0.80f, 0.91f)
                return DetectedSceneObject(
                    category = "motorcycle",
                    score = 0.66f,
                    left = leftNorm,
                    top = 0.20f,
                    right = rightNorm,
                    bottom = bottomNorm
                )
            }
        }
        return null
    }

    private fun luma(r: Float, g: Float, b: Float): Float = 0.299f * r + 0.587f * g + 0.114f * b

    /**
     * Infers 3D seat/bench facing direction (`true` = person should face LEFT, `false` = face RIGHT)
     * by measuring the chair's 3D upper-backrest & open-floor asymmetry FIRST so a side tea-table
     * next to the backrest/armrest (`v6_03`) never flips the sitter backwards through the chair!
     */
    fun inferSeatFacesLeft(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        detectedObjects: List<DetectedSceneObject>
    ): Boolean? {
        val seat = detectedObjects
            .filter {
                it.category in SEAT_CATEGORIES &&
                    it.score >= 0.30f &&
                    it.width < 0.84f &&
                    it.area >= 0.018f
            }
            .maxByOrNull { it.area * it.score } ?: return null

        val tableObj = detectedObjects
            .filter { it.category in TABLE_CATEGORIES && it.score >= 0.25f && it.area >= 0.02f }
            .maxByOrNull { it.area * it.score }
        val tableRefX = tableObj?.centerX
            ?: detectedObjects
                .filter { it.category in TABLETOP_PROP_CATEGORIES && it.score >= 0.25f }
                .maxByOrNull { it.score }
                ?.centerX

        val hasValidPixels = argbPixels != null &&
            width >= 32 &&
            height >= 32 &&
            argbPixels.size >= width * height

        // 1. Measure 3D upper-backrest asymmetry FIRST when pixels are available!
        var backrestScoreLeft = 0f
        var backrestScoreRight = 0f
        var physicalChairFacesLeft: Boolean? = null
        if (hasValidPixels) {
            val bx0 = (seat.left * width).toInt().coerceIn(2, width - 6)
            val bx1 = (seat.right * width).toInt().coerceIn(bx0 + 4, width - 3)
            val by0 = ((seat.top - 0.03f * seat.height).coerceAtLeast(0.02f) * height)
                .toInt()
                .coerceIn(2, height - 6)
            val byMid = ((seat.top + 0.48f * seat.height) * height).toInt().coerceIn(
                by0 + 2,
                height - 3
            )
            val bxMid = (bx0 + bx1) / 2
            val inv255 = 1f / 255f

            fun lumaAt(x: Int, y: Int): Float {
                val px = argbPixels[y * width + x]
                val r = ((px ushr 16) and 0xFF) * inv255
                val g = ((px ushr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                return 0.299f * r + 0.587f * g + 0.114f * b
            }

            fun darkBackrestMassAt(x: Int, y: Int): Float {
                val px = argbPixels[y * width + x]
                val r = ((px ushr 16) and 0xFF) * inv255
                val g = ((px ushr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                val lum = 0.299f * r + 0.587f * g + 0.114f * b
                val isDarkWoodOrIron =
                    lum <= 0.36f && (r >= b || (max(r, max(g, b)) - min(r, min(g, b))) <= 0.14f)
                return if (isDarkWoodOrIron) (0.42f - lum).coerceAtLeast(0f) else 0f
            }

            var leftUpperEdge = 0f
            var leftDarkMass = 0f
            var leftCnt = 0
            for (y in by0 until byMid) {
                for (x in bx0 until bxMid) {
                    val gy = abs(lumaAt(x, y + 1) - lumaAt(x, y - 1))
                    val gx = abs(lumaAt(x + 1, y) - lumaAt(x - 1, y))
                    leftUpperEdge += 0.55f * gy + 0.45f * gx
                    leftDarkMass += darkBackrestMassAt(x, y)
                    leftCnt++
                }
            }
            var rightUpperEdge = 0f
            var rightDarkMass = 0f
            var rightCnt = 0
            for (y in by0 until byMid) {
                for (x in bxMid until bx1) {
                    val gy = abs(lumaAt(x, y + 1) - lumaAt(x, y - 1))
                    val gx = abs(lumaAt(x + 1, y) - lumaAt(x - 1, y))
                    rightUpperEdge += 0.55f * gy + 0.45f * gx
                    rightDarkMass += darkBackrestMassAt(x, y)
                    rightCnt++
                }
            }
            val avgLeftUpper = if (leftCnt > 0) {
                (leftUpperEdge + 0.55f * leftDarkMass) / leftCnt
            } else {
                0f
            }
            val avgRightUpper = if (rightCnt > 0) {
                (rightUpperEdge + 0.55f * rightDarkMass) / rightCnt
            } else {
                0f
            }

            // Compare lower open floor brightness outside left vs right of the seat
            val gy0 = (height * 0.68f).toInt().coerceIn(2, height - 4)
            val gy1 = (height * 0.94f).toInt().coerceIn(gy0 + 1, height - 2)
            var leftPathLuma = 0f
            var leftPathCnt = 0
            for (y in gy0..gy1 step 2) {
                for (x in 2 until max(4, bx0)) {
                    leftPathLuma += lumaAt(x, y)
                    leftPathCnt++
                }
            }
            var rightPathLuma = 0f
            var rightPathCnt = 0
            for (y in gy0..gy1 step 2) {
                for (x in min(width - 4, bx1) until (width - 2)) {
                    rightPathLuma += lumaAt(x, y)
                    rightPathCnt++
                }
            }
            val avgLeftGround = if (leftPathCnt > 0) leftPathLuma / leftPathCnt else 0.4f
            val avgRightGround = if (rightPathCnt > 0) rightPathLuma / rightPathCnt else 0.4f

            backrestScoreRight =
                avgRightUpper + 0.18f * (avgLeftGround - avgRightGround).coerceAtLeast(0f)
            backrestScoreLeft =
                avgLeftUpper + 0.18f * (avgRightGround - avgLeftGround).coerceAtLeast(0f)

            physicalChairFacesLeft = when {
                backrestScoreRight > backrestScoreLeft * 1.16f -> true
                backrestScoreLeft > backrestScoreRight * 1.16f -> false
                else -> null
            }
        }

        // 2. If physical backrest clearly sits on one side, NEVER let a side tea-table (`bàn trà
        // cạnh tay ghế`) on the backrest side flip the sitter backwards through the backrest!
        if (physicalChairFacesLeft != null) {
            if (tableRefX != null && abs(tableRefX - seat.centerX) >= 0.04f) {
                val tableFacesLeft = tableRefX < seat.centerX
                if (tableFacesLeft == physicalChairFacesLeft) {
                    return tableFacesLeft
                }
                val isSideTeaTableByArmrest = tableObj == null ||
                    (min(tableObj.right, seat.right) - max(tableObj.left, seat.left)) > -0.02f ||
                    tableObj.top >= seat.top + 0.06f ||
                    abs(tableObj.centerX - seat.centerX) < 0.28f
                if (isSideTeaTableByArmrest) {
                    return physicalChairFacesLeft
                }
            }
            return physicalChairFacesLeft
        }

        // 3. When backrest is symmetric or pixels are omitted, orient toward co-occurring table
        if (tableRefX != null && abs(tableRefX - seat.centerX) >= 0.04f) {
            return tableRefX < seat.centerX
        }

        if (!hasValidPixels) {
            return if (seat.centerX > 0.56f) {
                true
            } else if (seat.centerX < 0.44f) {
                false
            } else {
                null
            }
        }

        return when {
            backrestScoreRight > backrestScoreLeft * 1.12f -> true
            backrestScoreLeft > backrestScoreRight * 1.12f -> false
            seat.centerX > 0.54f -> true
            seat.centerX < 0.46f -> false
            else -> null
        }
    }

    /**
     * Docks [poseId] onto detected scene objects / vertical pole / neural contact surface when
     * applicable, returning exact `[anchor, isMirrored, contactTargetXy]`.
     */
    fun dockPoseToScene(
        poseId: String,
        baseAnchor: NormalizedAnchor,
        affordanceKind: AffordanceKind,
        detectedObjects: List<DetectedSceneObject>,
        verticalPropCx: Float?,
        verticalPropWidthFrac: Float = 0.045f,
        neuralBodyH: Float = baseAnchor.h,
        neuralContactXy: Pair<Float, Float>? = null,
        hasRealPersonInFrame: Boolean = false,
        hasForegroundDoorwayPortal: Boolean = false,
        hasFullLengthMirrorFrame: Boolean = false,
        mirrorLeftX: Float? = null,
        mirrorRightX: Float? = null,
        mirrorBottomY: Float? = null,
        seatFacesLeft: Boolean? = null,
        viewportAspect: Float = DEFAULT_VIEWPORT_ASPECT
    ): DockedPosePlacement {
        val hasHeroCar = affordanceKind == AffordanceKind.VEHICLE_SIDE &&
            detectedObjects.any { it.category == "car" && it.score >= 0.22f && it.area >= 0.04f }
        val isMalePose = poseId.startsWith("him_") || poseId == "duo_car_side_lean"
        val spec = SPECS[poseId]
        // Plane-mirror reflection: always contain the reflected silhouette inside the mirror glass,
        // even for poses that have a dedicated prop-contact spec (e.g. `her_street_bag_ootd`).
        val isMirrorScene = hasFullLengthMirrorFrame &&
            !hasRealPersonInFrame &&
            !hasHeroCar &&
            affordanceKind == AffordanceKind.FREE_STANDING
        if (spec == null || isMirrorScene) {
            if (hasHeroCar && !hasRealPersonInFrame) {
                val syntheticCarSpec = PoseContactSpec(
                    type = if (poseId in WAIST_CROPPED_FLUSH_POSE_IDS) {
                        PoseInteractionType.CAR_WINDOW_LEAN
                    } else {
                        PoseInteractionType.CAR_BODY_LEAN
                    },
                    contactU = 0.50f,
                    contactV = 0.50f,
                    headV = 0.037f,
                    footV = if (poseId in WAIST_CROPPED_FLUSH_POSE_IDS) 0.985f else 0.962f,
                    pngAspect = 0.34f,
                    nativeSide = NativePropSide.CENTER
                )
                return dockToCar(
                    spec = syntheticCarSpec,
                    baseAnchor = baseAnchor,
                    detectedObjects = detectedObjects,
                    neuralBodyH = neuralBodyH,
                    viewportAspect = viewportAspect,
                    isMalePose = isMalePose
                )
            }
            if (!hasRealPersonInFrame && hasFullLengthMirrorFrame) {
                val mLeft = (mirrorLeftX ?: 0.28f).coerceIn(0.04f, 0.46f)
                val mRight = (mirrorRightX ?: 0.72f).coerceIn(mLeft + 0.22f, 0.96f)
                val mSpan = (mRight - mLeft).coerceAtLeast(0.22f)
                val mCx = 0.5f * (mLeft + mRight)
                val isWaistMirrorSelfie = poseId in WAIST_CROPPED_FLUSH_POSE_IDS
                val estAspect = when {
                    poseId.startsWith("duo_") && isWaistMirrorSelfie -> 0.76f
                    poseId.startsWith("duo_") -> 0.50f
                    poseId.startsWith("crew_") -> 0.85f
                    isWaistMirrorSelfie -> 0.58f
                    else -> 0.38f
                }
                val spanAllowance = when {
                    isWaistMirrorSelfie -> 0.88f
                    poseId.startsWith("duo_") || poseId.startsWith("crew_") -> 1.55f
                    else -> 1.25f
                }
                val maxWidthSafeH =
                    (mSpan * spanAllowance * viewportAspect.coerceAtLeast(0.45f) / estAspect)
                        .coerceIn(0.28f, 0.84f)
                return if (isWaistMirrorSelfie) {
                    val flushH = min(max(baseAnchor.h, 0.50f), maxWidthSafeH).coerceIn(0.32f, 0.78f)
                    DockedPosePlacement(
                        anchor = NormalizedAnchor.fromGroundFoot(
                            cx = mCx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX),
                            footY = 0.985f,
                            bodyHeight = flushH,
                            headV = 0.038f,
                            footV = 0.985f
                        ),
                        isMirrored = null,
                        contactTargetXy = mCx to 0.985f
                    )
                } else {
                    // Full-body shot standing on the real floor right in front of `mép dưới gương`
                    val clampedH = min(baseAnchor.h, maxWidthSafeH).coerceIn(0.28f, 0.82f)
                    val mirrorEdgeFloorY = (mirrorBottomY ?: 0.84f).coerceIn(0.68f, 0.965f)
                    val rawFootY = baseAnchor.cy + 0.462f * baseAnchor.h
                    val preservedFootY = rawFootY.coerceIn(mirrorEdgeFloorY, 0.972f)
                    val groundedCy = (preservedFootY - 0.462f * clampedH)
                        .coerceIn(SAFE_MIN_CY, SAFE_MAX_CY)
                    DockedPosePlacement(
                        anchor = baseAnchor.copy(
                            cx = mCx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX),
                            cy = groundedCy,
                            h = clampedH
                        ),
                        isMirrored = null,
                        contactTargetXy = mCx to preservedFootY
                    )
                }
            }
            if (!hasRealPersonInFrame && poseId in WAIST_CROPPED_FLUSH_POSE_IDS) {
                val maxFlushH = if (
                    poseId in setOf(
                        "her_cafe_terrace_mountain_gaze",
                        "her_cafe_window_cup_daydream",
                        "her_bouquet_sun_shield_smile"
                    )
                ) {
                    0.60f
                } else {
                    0.78f
                }
                val flushH = baseAnchor.h.coerceIn(0.48f, maxFlushH)
                val tableObj = detectedObjects
                    .filter { it.category in TABLE_CATEGORIES && it.score >= 0.26f }
                    .maxByOrNull { it.area }
                val cleanCx = if (
                    poseId == "her_cafe_terrace_mountain_gaze" &&
                    tableObj != null &&
                    tableObj.centerX > 0.52f
                ) {
                    (tableObj.left - 0.04f).coerceIn(0.32f, 0.46f)
                } else {
                    baseAnchor.cx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
                }
                return DockedPosePlacement(
                    anchor = NormalizedAnchor.fromGroundFoot(
                        cx = cleanCx,
                        footY = 0.985f,
                        bodyHeight = flushH,
                        headV = 0.038f,
                        footV = 0.985f
                    ),
                    isMirrored = null,
                    contactTargetXy = null
                )
            }
            if (
                !hasRealPersonInFrame &&
                affordanceKind == AffordanceKind.TABLE_INTERACT &&
                poseId in setOf("duo_mountain_cafe_balcony_chill", "her_mountain_railing_back_look")
            ) {
                val tableObj = detectedObjects
                    .filter { it.category in TABLE_CATEGORIES && it.score >= 0.26f }
                    .maxByOrNull { it.area }
                val deckCx = when {
                    tableObj != null && tableObj.centerX >= 0.50f ->
                        (tableObj.left - 0.08f).coerceIn(0.30f, 0.44f)

                    tableObj != null ->
                        (tableObj.right + 0.08f).coerceIn(0.56f, 0.70f)

                    else -> baseAnchor.cx.coerceIn(0.32f, 0.68f)
                }
                val deckFootY = (tableObj?.bottom ?: 0.93f).coerceIn(0.88f, 0.95f)
                val standH = neuralBodyH.coerceIn(0.54f, 0.66f)
                return DockedPosePlacement(
                    anchor = NormalizedAnchor.fromGroundFoot(
                        cx = deckCx,
                        footY = deckFootY,
                        bodyHeight = standH
                    ),
                    isMirrored = null,
                    contactTargetXy = deckCx to deckFootY
                )
            }
            return DockedPosePlacement(
                anchor = baseAnchor,
                isMirrored = null,
                contactTargetXy = null
            )
        }

        // When a real person is already standing in frame, keep their measured scale/foot placement
        // and only lock directional prop mirroring if a pole/vehicle is adjacent.
        if (hasRealPersonInFrame) {
            val propCx = verticalPropCx
                ?: detectedObjects.firstOrNull { it.category in VEHICLE_CATEGORIES }?.centerX
            val mirror = resolveMirrorForPropSide(spec.nativeSide, propCx, baseAnchor.cx)
            return DockedPosePlacement(
                anchor = baseAnchor,
                isMirrored = mirror,
                contactTargetXy = neuralContactXy
            )
        }

        if (hasHeroCar &&
            spec.type !in setOf(
                PoseInteractionType.CAR_WINDOW_LEAN,
                PoseInteractionType.CAR_BODY_LEAN
            )
        ) {
            return dockToCar(
                spec = spec.copy(type = PoseInteractionType.CAR_BODY_LEAN),
                baseAnchor = baseAnchor,
                detectedObjects = detectedObjects,
                neuralBodyH = neuralBodyH,
                viewportAspect = viewportAspect,
                isMalePose = isMalePose
            )
        }

        return when (spec.type) {
            PoseInteractionType.VEHICLE_HIP_LEAN,
            PoseInteractionType.VEHICLE_SIT -> dockToVehicle(
                spec = spec,
                baseAnchor = baseAnchor,
                detectedObjects = detectedObjects,
                neuralBodyH = neuralBodyH,
                neuralContactXy = neuralContactXy,
                viewportAspect = viewportAspect
            )

            PoseInteractionType.CAR_WINDOW_LEAN,
            PoseInteractionType.CAR_BODY_LEAN -> dockToCar(
                spec = spec,
                baseAnchor = baseAnchor,
                detectedObjects = detectedObjects,
                neuralBodyH = neuralBodyH,
                viewportAspect = viewportAspect,
                isMalePose = isMalePose
            )

            PoseInteractionType.BICYCLE_HANDLE_TOUCH -> dockToBicycleOrFrontScooter(
                spec = spec,
                baseAnchor = baseAnchor,
                detectedObjects = detectedObjects,
                neuralBodyH = neuralBodyH,
                neuralContactXy = neuralContactXy,
                viewportAspect = viewportAspect
            )

            PoseInteractionType.POLE_LINE_ALIGN,
            PoseInteractionType.POLE_SHOULDER_LEAN -> dockToVerticalPoleOrFrame(
                spec = spec,
                baseAnchor = baseAnchor,
                detectedObjects = detectedObjects,
                propCx = verticalPropCx ?: neuralContactXy?.first,
                propWidthFrac = verticalPropWidthFrac,
                hasForegroundDoorwayPortal = hasForegroundDoorwayPortal,
                viewportAspect = viewportAspect
            )

            PoseInteractionType.SEAT_SIT,
            PoseInteractionType.CAFE_CHAIR_TABLE_SIT -> dockToSeat(
                spec = spec,
                baseAnchor = baseAnchor,
                detectedObjects = detectedObjects,
                neuralBodyH = neuralBodyH,
                seatFacesLeft = seatFacesLeft,
                viewportAspect = viewportAspect
            )

            PoseInteractionType.TABLE_ELBOW_REST -> dockToTable(
                spec = spec,
                baseAnchor = baseAnchor,
                detectedObjects = detectedObjects,
                affordanceKind = affordanceKind,
                viewportAspect = viewportAspect
            )

            PoseInteractionType.NONE -> DockedPosePlacement(
                anchor = baseAnchor,
                isMirrored = null,
                contactTargetXy = null
            )
        }
    }

    private fun dockToVehicle(
        spec: PoseContactSpec,
        baseAnchor: NormalizedAnchor,
        detectedObjects: List<DetectedSceneObject>,
        neuralBodyH: Float,
        neuralContactXy: Pair<Float, Float>?,
        viewportAspect: Float
    ): DockedPosePlacement {
        val vehicle = detectedObjects
            .filter {
                it.category in VEHICLE_CATEGORIES &&
                    it.score >= 0.28f &&
                    (
                        it.area >= 0.03f ||
                            (
                                it.category in setOf("motorcycle", "bicycle") &&
                                    it.score >= 0.30f &&
                                    it.area >= 0.014f
                                )
                        )
            }
            .maxByOrNull { it.area * it.score }

        if (vehicle == null) {
            val fallbackContact = neuralContactXy ?: (0.54f to 0.58f)
            val standLeft = fallbackContact.first >= 0.50f
            val isMirrored = if (standLeft) {
                spec.nativeSide == NativePropSide.LEFT
            } else {
                spec.nativeSide == NativePropSide.RIGHT
            }
            val pngH = (neuralBodyH / (spec.footV - spec.headV)).coerceIn(0.26f, 0.78f)
            val effU = if (isMirrored) 1f - spec.contactU else spec.contactU
            val drawWidthNorm = pngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))
            val cx = (fallbackContact.first - (effU - 0.50f) * drawWidthNorm)
                .coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            val cy = (fallbackContact.second - (spec.contactV - 0.50f) * pngH)
                .coerceIn(SAFE_MIN_CY, SAFE_MAX_CY)
            return DockedPosePlacement(
                anchor = NormalizedAnchor(cx = cx, cy = cy, h = pngH),
                isMirrored = isMirrored,
                contactTargetXy = fallbackContact
            )
        }

        val isCar = vehicle.category == "car"
        // Choose the wider open sidewalk side next to the parked vehicle!
        val freeLeftSpace = vehicle.left
        val freeRightSpace = 1f - vehicle.right
        val standOnLeftOfVehicle = freeLeftSpace >= freeRightSpace

        // Locate exact saddle / car-fender contact surface & kickstand ground plane
        // (correcting for close front-wheel perspective foreshortening when bottom >= 0.93f)
        val ySaddle: Float
        val xSaddle: Float
        val yStandGround: Float
        if (isCar) {
            ySaddle = (vehicle.top + 0.44f * vehicle.height).coerceIn(0.34f, 0.84f)
            xSaddle = if (standOnLeftOfVehicle) {
                (vehicle.left + 0.10f * vehicle.width).coerceIn(0.14f, 0.86f)
            } else {
                (vehicle.right - 0.10f * vehicle.width).coerceIn(0.14f, 0.86f)
            }
            yStandGround = if (vehicle.bottom >= 0.93f && vehicle.height >= 0.46f) {
                (vehicle.top + 0.86f * vehicle.height).coerceIn(0.72f, 0.95f)
            } else {
                vehicle.bottom.coerceIn(0.68f, 0.96f)
            }
        } else {
            // Scooter / Vespa / Bicycle: saddle plateau sits ~30% down from handlebar top;
            // dock hip onto the outer saddle edge so shoulder/head stay clear of handlebars!
            ySaddle = (vehicle.top + 0.32f * vehicle.height).coerceIn(0.32f, 0.84f)
            xSaddle = if (spec.type == PoseInteractionType.VEHICLE_SIT) {
                vehicle.centerX.coerceIn(0.18f, 0.82f)
            } else if (standOnLeftOfVehicle) {
                (vehicle.left + 0.12f * vehicle.width).coerceIn(0.16f, 0.84f)
            } else {
                (vehicle.right - 0.12f * vehicle.width).coerceIn(0.16f, 0.84f)
            }
            yStandGround = if (vehicle.bottom >= 0.93f && vehicle.height >= 0.45f) {
                (vehicle.top + 0.80f * vehicle.height).coerceIn(0.74f, 0.94f)
            } else {
                (vehicle.bottom - 0.03f * vehicle.height).coerceIn(0.66f, 0.96f)
            }
        }

        // Physical metric height: vertical span from ground shoes (footV) to hip contact (contactV)
        // must match the real height of the scooter saddle / car beltline above pavement!
        val contactToFootPngSpan = (spec.footV - spec.contactV).coerceAtLeast(0.30f)
        val saddleImpliedPngH = ((yStandGround - ySaddle) / contactToFootPngSpan)
            .coerceIn(0.24f, 0.82f)
        val neuralPngH = (neuralBodyH / (spec.footV - spec.headV)).coerceIn(0.22f, 0.86f)
        val pngH = (0.74f * saddleImpliedPngH + 0.26f * neuralPngH)
            .coerceIn(SAFE_MIN_H, SAFE_MAX_H)

        val isMirrored = when (spec.nativeSide) {
            NativePropSide.LEFT -> standOnLeftOfVehicle

            // standing left -> vehicle is on RIGHT -> mirror!
            NativePropSide.RIGHT -> !standOnLeftOfVehicle

            else -> !standOnLeftOfVehicle
        }
        val effContactU = if (isMirrored) 1f - spec.contactU else spec.contactU
        val drawWidthNorm = pngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))

        // Solve (anchorCx, anchorCy) so (effContactU, contactV) lands on (xSaddle, ySaddle)
        val dockedCx = (xSaddle - (effContactU - 0.50f) * drawWidthNorm)
            .coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val dockedCy = (ySaddle - (spec.contactV - 0.50f) * pngH)
            .coerceIn(SAFE_MIN_CY, SAFE_MAX_CY)

        return DockedPosePlacement(
            anchor = NormalizedAnchor(cx = dockedCx, cy = dockedCy, h = pngH),
            isMirrored = isMirrored,
            contactTargetXy = xSaddle to ySaddle
        )
    }

    private fun dockToCar(
        spec: PoseContactSpec,
        baseAnchor: NormalizedAnchor,
        detectedObjects: List<DetectedSceneObject>,
        neuralBodyH: Float,
        viewportAspect: Float,
        isMalePose: Boolean = false
    ): DockedPosePlacement {
        val car = detectedObjects
            .filter { it.category == "car" && it.score >= 0.18f && it.area >= 0.04f }
            .maxByOrNull { it.area * it.score }
            ?: detectedObjects
                .filter { it.category in VEHICLE_CATEGORIES && it.score >= 0.18f }
                .maxByOrNull { it.area * it.score }

        if (car == null) {
            if (spec.type == PoseInteractionType.CAR_WINDOW_LEAN) {
                val windowSillY = 0.52f
                val targetX = 0.62f
                val portraitPngH = 0.68f
                val drawWidthNorm =
                    portraitPngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))
                val dockedCx = (targetX - (spec.contactU - 0.50f) * drawWidthNorm)
                    .coerceIn(0.30f, 0.70f)
                val dockedCy = (windowSillY - (spec.contactV - 0.50f) * portraitPngH)
                    .coerceIn(0.34f, 0.74f)
                return DockedPosePlacement(
                    anchor = NormalizedAnchor(cx = dockedCx, cy = dockedCy, h = portraitPngH),
                    isMirrored = false,
                    contactTargetXy = targetX to windowSillY
                )
            }
            return DockedPosePlacement(
                anchor = baseAnchor,
                isMirrored = null,
                contactTargetXy = null
            )
        }

        if (spec.type == PoseInteractionType.CAR_WINDOW_LEAN) {
            // Pinterest Medium Car-Window Portrait: elbow rests on the lower window sill (~38% down
            // from car roof), showing waist-up portrait + car window/door lines simultaneously!
            val windowSillY = (car.top + 0.38f * car.height).coerceIn(0.36f, 0.72f)
            val targetX = (car.left + 0.56f * car.width).coerceIn(0.32f, 0.72f)
            val portraitPngH = (car.height * 1.08f).coerceIn(0.56f, 0.84f)
            val drawWidthNorm =
                portraitPngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))
            val dockedCx = (targetX - (spec.contactU - 0.50f) * drawWidthNorm)
                .coerceIn(0.30f, 0.70f)
            val dockedCy = (windowSillY - (spec.contactV - 0.50f) * portraitPngH)
                .coerceIn(0.34f, 0.74f)
            return DockedPosePlacement(
                anchor = NormalizedAnchor(cx = dockedCx, cy = dockedCy, h = portraitPngH),
                isMirrored = false,
                contactTargetXy = targetX to windowSillY
            )
        }

        // Pinterest Full-Body Casual Car Door/Fender Lean: stand casually upright in front of car
        // door/fender, shoes planted on pavement at car tire base, head slightly above ~1.44m roof!
        val humanM = if (isMalePose) 1.72f else 1.63f
        val footY = (car.bottom + 0.015f).coerceIn(0.50f, 0.96f)
        val carImpliedHumanH = (car.height * (humanM / 1.44f)).coerceIn(0.24f, 0.86f)
        val blendWeight = if (car.bottom < 0.72f) 0.88f else 0.76f
        val resolvedBodyH =
            (blendWeight * carImpliedHumanH + (1f - blendWeight) * neuralBodyH)
                .coerceIn(0.24f, 0.86f)
        val targetDoorX = (car.left + 0.46f * car.width).coerceIn(0.32f, 0.68f)
        val anchor = NormalizedAnchor.fromGroundFoot(
            cx = targetDoorX,
            footY = footY,
            bodyHeight = resolvedBodyH,
            headV = spec.headV,
            footV = spec.footV
        )
        return DockedPosePlacement(
            anchor = anchor,
            isMirrored = false,
            contactTargetXy = targetDoorX to (car.top + 0.48f * car.height)
        )
    }

    private fun dockToBicycleOrFrontScooter(
        spec: PoseContactSpec,
        baseAnchor: NormalizedAnchor,
        detectedObjects: List<DetectedSceneObject>,
        neuralBodyH: Float,
        neuralContactXy: Pair<Float, Float>?,
        viewportAspect: Float
    ): DockedPosePlacement {
        val vehicle = detectedObjects
            .filter {
                it.category in VEHICLE_CATEGORIES &&
                    it.score >= 0.24f &&
                    (
                        it.area >= 0.03f ||
                            (
                                it.category in setOf("motorcycle", "bicycle") &&
                                    it.score >= 0.30f &&
                                    it.area >= 0.014f
                                )
                        )
            }
            .maxByOrNull { it.area * it.score }
        if (vehicle == null) {
            val fallbackContact = neuralContactXy ?: (0.46f to 0.48f)
            val scooterOnLeft = fallbackContact.first <= 0.54f
            val standOnLeftOfVehicle = !scooterOnLeft
            val isMirrored = !standOnLeftOfVehicle
            val bodyH = max(neuralBodyH, 0.66f).coerceIn(0.56f, 0.80f)
            val pngH = (bodyH / (spec.footV - spec.headV)).coerceIn(SAFE_MIN_H, 0.88f)
            val xHandleContact = if (scooterOnLeft) {
                fallbackContact.first.coerceIn(0.42f, 0.54f)
            } else {
                fallbackContact.first.coerceIn(0.46f, 0.58f)
            }
            val effContactU = if (isMirrored) 1f - spec.contactU else spec.contactU
            val drawWidthNorm = pngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))
            val dockedCx = (xHandleContact - (effContactU - 0.50f) * drawWidthNorm)
                .coerceIn(0.24f, 0.76f)
            val grounded = NormalizedAnchor.fromGroundFoot(
                cx = dockedCx,
                footY = 0.87f,
                bodyHeight = bodyH,
                headV = spec.headV,
                footV = spec.footV
            )
            val yContact = (grounded.cy + (spec.contactV - 0.50f) * grounded.h)
                .coerceIn(0.20f, 0.86f)
            return DockedPosePlacement(
                anchor = grounded,
                isMirrored = isMirrored,
                contactTargetXy = xHandleContact to yContact
            )
        }

        val freeLeftSpace = vehicle.left
        val freeRightSpace = 1f - vehicle.right
        val standOnLeftOfVehicle = if (abs(freeLeftSpace - freeRightSpace) >= 0.06f) {
            freeLeftSpace > freeRightSpace
        } else {
            vehicle.centerX >= 0.50f
        }
        // Natively her_bicycle_basket_stand reaches her hand to the RIGHT (nativeSide = RIGHT,
        // meaning bicycle is on her RIGHT when she stands on the LEFT -> isMirrored = false!).
        // When she stands on the RIGHT of a left-parked scooter (b9!), mirror = true so she
        // reaches her hand LEFT toward the scooter while standing cleanly on the right sidewalk!
        val isMirrored = !standOnLeftOfVehicle

        val isBicycle = vehicle.category == "bicycle"
        val isCloseAngled = vehicle.bottom >= 0.86f && vehicle.height >= 0.46f
        val effVehH = if (isCloseAngled) {
            vehicle.height * (if (isBicycle) 0.84f else 0.68f)
        } else {
            vehicle.height
        }
        val realVehM = if (isBicycle) 1.02f else 1.12f
        val vehImpliedHumanH = (effVehH * (1.63f / realVehM)).coerceIn(0.24f, 0.88f)
        val bodyH = (0.72f * vehImpliedHumanH + 0.28f * neuralBodyH).coerceIn(0.24f, 0.86f)
        val pngH = (bodyH / (spec.footV - spec.headV)).coerceIn(SAFE_MIN_H, 0.90f)

        val yStandGround = if (isCloseAngled) {
            (vehicle.top + 0.86f * vehicle.height).coerceIn(0.76f, 0.95f)
        } else {
            (vehicle.bottom - 0.02f * vehicle.height).coerceIn(0.68f, 0.96f)
        }
        val xHandleContact = if (standOnLeftOfVehicle) {
            (vehicle.left + 0.14f * vehicle.width).coerceIn(0.18f, 0.88f)
        } else {
            (vehicle.right - 0.10f * vehicle.width).coerceIn(0.18f, 0.88f)
        }

        val effContactU = if (isMirrored) 1f - spec.contactU else spec.contactU
        val drawWidthNorm = pngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))
        val dockedCx = (xHandleContact - (effContactU - 0.50f) * drawWidthNorm)
            .coerceIn(0.18f, 0.84f)
        val grounded = NormalizedAnchor.fromGroundFoot(
            cx = dockedCx,
            footY = yStandGround,
            bodyHeight = bodyH,
            headV = spec.headV,
            footV = spec.footV
        )
        val yContact = (grounded.cy + (spec.contactV - 0.50f) * grounded.h).coerceIn(0.20f, 0.86f)
        return DockedPosePlacement(
            anchor = grounded,
            isMirrored = isMirrored,
            contactTargetXy = xHandleContact to yContact
        )
    }

    private fun dockToVerticalPoleOrFrame(
        spec: PoseContactSpec,
        baseAnchor: NormalizedAnchor,
        detectedObjects: List<DetectedSceneObject>,
        propCx: Float?,
        propWidthFrac: Float,
        hasForegroundDoorwayPortal: Boolean = false,
        viewportAspect: Float
    ): DockedPosePlacement {
        if (propCx == null) {
            return DockedPosePlacement(
                anchor = baseAnchor,
                isMirrored = null,
                contactTargetXy = null
            )
        }
        if (hasForegroundDoorwayPortal) {
            // Stand just inside the open doorway threshold, leaning lightly near the left doorjamb!
            val portalStandCx = (propCx + 0.14f).coerceIn(0.34f, 0.54f)
            return DockedPosePlacement(
                anchor = baseAnchor.copy(cx = portalStandCx),
                isMirrored = false,
                contactTargetXy = propCx to baseAnchor.cy
            )
        }
        // Choose clean open side of the pole/doorframe avoiding vehicle obstacles!
        val obstacles = detectedObjects.filter {
            it.category in OBSTACLE_CATEGORIES && it.score >= 0.26f && it.area >= 0.014f
        }
        val rightCandCx = (propCx + 0.12f).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val leftCandCx = (propCx - 0.12f).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val rightBlocked = SpatialAffordanceSolver.isOccludedByObstacles(rightCandCx, obstacles)
        val leftBlocked = SpatialAffordanceSolver.isOccludedByObstacles(leftCandCx, obstacles)
        val standOnRightOfPole = when {
            !rightBlocked && leftBlocked -> true
            !leftBlocked && rightBlocked -> false
            else -> propCx <= 0.52f
        }
        val isMirrored = when (spec.nativeSide) {
            NativePropSide.LEFT -> !standOnRightOfPole
            NativePropSide.RIGHT -> standOnRightOfPole
            else -> false
        }

        val isFlushWaistCrop = spec.footV >= 0.985f
        val pngH = if (isFlushWaistCrop) {
            max(baseAnchor.h, 0.64f).coerceIn(0.58f, 0.82f)
        } else {
            baseAnchor.h.coerceIn(SAFE_MIN_H, SAFE_MAX_H)
        }
        val effContactU = if (isMirrored) 1f - spec.contactU else spec.contactU
        val drawWidthNorm = pngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))

        // Dock the leaning outer shoulder onto the pole/trunk's outer edge so the real pole never
        // slices through the subject's face or torso!
        val edgeHalf = max(0.026f, propWidthFrac * 0.58f + 0.014f)
        val targetContactX = if (standOnRightOfPole) {
            (propCx + edgeHalf).coerceIn(0.08f, 0.92f)
        } else {
            (propCx - edgeHalf).coerceIn(0.08f, 0.92f)
        }

        val dockedCx = (targetContactX - (effContactU - 0.50f) * drawWidthNorm)
            .coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val resolvedAnchor = if (isFlushWaistCrop) {
            NormalizedAnchor.fromGroundFoot(
                cx = dockedCx,
                footY = 0.985f,
                bodyHeight = pngH * (spec.footV - spec.headV),
                headV = spec.headV,
                footV = spec.footV
            )
        } else {
            baseAnchor.copy(cx = dockedCx, h = pngH)
        }
        val contactY = (resolvedAnchor.cy + (spec.contactV - 0.50f) * resolvedAnchor.h)
            .coerceIn(0.15f, 0.90f)

        return DockedPosePlacement(
            anchor = resolvedAnchor,
            isMirrored = isMirrored,
            contactTargetXy = targetContactX to contactY
        )
    }

    private fun dockToSeat(
        spec: PoseContactSpec,
        baseAnchor: NormalizedAnchor,
        detectedObjects: List<DetectedSceneObject>,
        neuralBodyH: Float,
        seatFacesLeft: Boolean? = null,
        viewportAspect: Float
    ): DockedPosePlacement {
        val seat = detectedObjects
            .filter {
                it.category in SEAT_CATEGORIES &&
                    it.score >= 0.32f &&
                    it.width < 0.84f &&
                    it.area >= 0.018f
            }
            .maxByOrNull { it.area * it.score }
        if (seat == null) {
            // Short porch steps / stone ledge without EfficientDet chair box (e.g. b3 5-step porch):
            // plant shoes cleanly on the lower step and scale to calibrated step height!
            val stepFootY = (baseAnchor.cy + 0.46f * baseAnchor.h).coerceIn(0.80f, 0.94f)
            val seatedBodyH = (neuralBodyH * 0.92f).coerceIn(0.48f, 0.72f)
            val stepAnchor = NormalizedAnchor.fromGroundFoot(
                cx = baseAnchor.cx.coerceIn(0.36f, 0.64f),
                footY = stepFootY,
                bodyHeight = seatedBodyH,
                headV = spec.headV,
                footV = spec.footV
            )
            return DockedPosePlacement(
                anchor = stepAnchor,
                isMirrored = false,
                contactTargetXy = stepAnchor.cx to stepAnchor.cy
            )
        }

        val isLowSidewalkStool =
            seat.category == "chair" &&
                seat.height <= 0.23f &&
                seat.top >= 0.46f &&
                (seat.height / seat.width.coerceAtLeast(0.03f)) <= 1.28f
        val isCafeChairAtTable = spec.type == PoseInteractionType.CAFE_CHAIR_TABLE_SIT
        val coTable = detectedObjects
            .filter { it.category in TABLE_CATEGORIES && it.score >= 0.25f && it.area >= 0.02f }
            .maxByOrNull { it.area * it.score }
        val facesLeft = seatFacesLeft ?: (seat.centerX >= 0.52f)
        val seatSurfaceY = when {
            isLowSidewalkStool -> (seat.top + 0.18f * seat.height).coerceIn(0.38f, 0.86f)
            isCafeChairAtTable -> (seat.top + 0.47f * seat.height).coerceIn(0.42f, 0.84f)
            else -> (seat.top + 0.48f * seat.height).coerceIn(0.42f, 0.86f)
        }
        val seatGroundY = if (isCafeChairAtTable) {
            // Mid-plane floor between back and front chair legs under 3D cafe perspective (`c01`)
            (seat.bottom - 0.08f * seat.height).coerceIn(seatSurfaceY + 0.08f, 0.95f)
        } else {
            seat.bottom.coerceIn(seatSurfaceY + 0.08f, 0.96f)
        }
        val hipToFootSpan = (spec.footV - spec.contactV).coerceAtLeast(0.28f)
        val pngH = if (isCafeChairAtTable) {
            // Scale strictly to the 0.82m chair & 0.73m table (`seated human ~1.22m` ->
            // `pngH ~ 0.50..0.58`, hands near tabletop level, sneakers planted on wooden floor!)
            val effChairH = (seatGroundY - seat.top).coerceAtLeast(0.12f)
            val chairImpliedPngH =
                (effChairH * (1.05f / 0.82f) / (spec.footV - spec.headV)).coerceIn(0.30f, 0.60f)
            val legDropImpliedPngH =
                ((seatGroundY - seatSurfaceY) / hipToFootSpan).coerceIn(0.28f, 0.60f)
            val tableImpliedPngH = if (coTable != null) {
                val effTableH = (min(coTable.bottom, seat.bottom) - coTable.top)
                    .coerceIn(0.14f, 0.50f)
                (effTableH * (0.86f / 0.73f) / (spec.footV - spec.headV)).coerceIn(0.30f, 0.58f)
            } else {
                chairImpliedPngH
            }
            val seatImpliedPngH =
                0.55f * legDropImpliedPngH + 0.28f * chairImpliedPngH + 0.17f * tableImpliedPngH
            val neuralPngH =
                (neuralBodyH * 0.84f / (spec.footV - spec.headV)).coerceIn(0.28f, 0.60f)
            (0.84f * seatImpliedPngH + 0.16f * min(neuralPngH, seatImpliedPngH * 1.06f))
                .coerceIn(SAFE_MIN_H, 0.60f)
        } else {
            // Standard 0.82m armchair / park bench vs 0.36m Vietnamese low plastic sidewalk stool!
            val fullChairImpliedPngH = if (isLowSidewalkStool) {
                (seat.height * (1.14f / 0.36f) / (spec.footV - spec.headV)).coerceIn(0.38f, 0.80f)
            } else {
                (seat.height * (1.22f / 0.82f) / (spec.footV - spec.headV)).coerceIn(0.32f, 0.80f)
            }
            val legDropImpliedPngH = ((seatGroundY - seatSurfaceY) / hipToFootSpan).coerceIn(
                0.28f,
                0.78f
            )
            val seatImpliedPngH = if (isLowSidewalkStool) {
                0.75f * fullChairImpliedPngH + 0.25f * legDropImpliedPngH
            } else {
                0.55f * fullChairImpliedPngH + 0.45f * legDropImpliedPngH
            }
            val neuralPngH =
                (neuralBodyH * 0.86f / (spec.footV - spec.headV)).coerceIn(0.28f, 0.80f)
            (0.76f * seatImpliedPngH + 0.24f * neuralPngH).coerceIn(SAFE_MIN_H, 0.82f)
        }

        val isMirrored = when (spec.nativeSide) {
            // Native LEFT = backrest on LEFT, person faces RIGHT -> mirror when facing LEFT!
            NativePropSide.LEFT -> facesLeft

            // Native RIGHT = backrest on RIGHT, person faces LEFT -> mirror when facing RIGHT!
            NativePropSide.RIGHT -> !facesLeft

            else -> false
        }
        val effContactU = if (isMirrored) 1f - spec.contactU else spec.contactU
        val drawWidthNorm = pngH * (spec.pngAspect / viewportAspect.coerceAtLeast(0.40f))
        // Sit squarely in the seat cushion pocket against the backrest while legs open forward!
        val seatHorizFrac = when {
            isCafeChairAtTable -> if (facesLeft) 0.58f else 0.42f
            spec.contactU >= 0.70f -> if (facesLeft) 0.54f else 0.46f
            else -> if (facesLeft) 0.44f else 0.56f
        }
        val targetSeatX = (seat.left + seatHorizFrac * seat.width).coerceIn(0.22f, 0.78f)
        val dockedCx = (targetSeatX - (effContactU - 0.50f) * drawWidthNorm)
            .coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val dockedCy = (seatSurfaceY - (spec.contactV - 0.50f) * pngH)
            .coerceIn(SAFE_MIN_CY, SAFE_MAX_CY)

        return DockedPosePlacement(
            anchor = NormalizedAnchor(cx = dockedCx, cy = dockedCy, h = pngH),
            isMirrored = isMirrored,
            contactTargetXy = targetSeatX to seatSurfaceY
        )
    }

    private fun dockToTable(
        spec: PoseContactSpec,
        baseAnchor: NormalizedAnchor,
        detectedObjects: List<DetectedSceneObject>,
        affordanceKind: AffordanceKind,
        viewportAspect: Float = DEFAULT_VIEWPORT_ASPECT
    ): DockedPosePlacement {
        val table = detectedObjects
            .filter { it.category in TABLE_CATEGORIES && it.score >= 0.25f && it.area >= 0.02f }
            .maxByOrNull { it.area * it.score }
        val tableProp = detectedObjects
            .filter { it.category in TABLETOP_PROP_CATEGORIES && it.score >= 0.25f }
            .maxByOrNull { it.score }

        if (table == null && tableProp == null &&
            affordanceKind != AffordanceKind.TABLE_INTERACT &&
            affordanceKind != AffordanceKind.BOOK_WORKSPACE
        ) {
            return DockedPosePlacement(
                anchor = baseAnchor,
                isMirrored = null,
                contactTargetXy = null
            )
        }

        val adjacentChair = detectedObjects
            .filter { it.category in SEAT_CATEGORIES && it.score >= 0.30f && it.area >= 0.025f }
            .maxByOrNull { it.area * it.score }
        val targetX = when {
            adjacentChair != null && table != null ->
                (0.55f * adjacentChair.centerX + 0.45f * table.centerX).coerceIn(0.24f, 0.76f)

            table != null && tableProp?.category == "laptop" ->
                table.centerX.coerceIn(0.24f, 0.76f)

            else ->
                (tableProp?.centerX ?: table?.centerX ?: baseAnchor.cx).coerceIn(0.22f, 0.78f)
        }
        val effViewportAspect = viewportAspect.coerceAtLeast(0.40f)
        val tabletopY = when {
            tableProp != null -> tableProp.bottom.coerceIn(0.36f, 0.94f)

            table != null -> (table.top + 0.16f * table.height).coerceIn(0.36f, 0.94f)

            adjacentChair != null ->
                (adjacentChair.top + 0.32f * adjacentChair.height).coerceIn(0.38f, 0.74f)

            else -> (baseAnchor.cy + 0.44f * baseAnchor.h).coerceIn(0.60f, 0.94f)
        }
        // True waist-up human torso above tabletop is ~0.58m (NEVER 1.10m full standing body!)
        val propImpliedH = when {
            tableProp != null && tableProp.category in setOf("laptop", "book") -> {
                val realW = if (tableProp.category == "laptop") 0.32f else 0.22f
                (tableProp.width * effViewportAspect * (0.58f / realW)).coerceIn(0.28f, 0.60f)
            }

            tableProp != null &&
                tableProp.category in setOf("cup", "wine glass", "bowl", "bottle") -> {
                val realH = if (tableProp.category == "bottle") 0.22f else 0.12f
                (tableProp.height * (0.58f / realH)).coerceIn(0.28f, 0.60f)
            }

            else -> baseAnchor.h.coerceIn(0.28f, 0.62f)
        }
        val rawPngH = if (tableProp != null) {
            (0.70f * propImpliedH + 0.30f * baseAnchor.h.coerceIn(0.28f, 0.58f))
                .coerceIn(0.28f, 0.62f)
        } else {
            (0.55f * baseAnchor.h.coerceIn(0.28f, 0.64f) + 0.45f * propImpliedH)
                .coerceIn(0.28f, 0.64f)
        }
        val maxAspectLimitedH =
            (effViewportAspect * 0.91f / spec.pngAspect.coerceAtLeast(0.30f))
                .coerceIn(0.28f, 0.84f)
        val maxTableWidthSafeH = if (table != null) {
            val widthRatioCap = if (spec.pngAspect > 0.95f) 0.96f else 0.62f
            (table.width * widthRatioCap * effViewportAspect / spec.pngAspect.coerceAtLeast(0.30f))
                .coerceIn(SAFE_MIN_H, 0.84f)
        } else {
            0.84f
        }
        val pngH = min(min(rawPngH, maxAspectLimitedH), maxTableWidthSafeH)
        val dockedCy = (tabletopY - (spec.contactV - 0.50f) * pngH)
            .coerceIn(SAFE_MIN_CY, SAFE_MAX_CY)

        return DockedPosePlacement(
            anchor = NormalizedAnchor(cx = targetX, cy = dockedCy, h = pngH),
            isMirrored = null,
            contactTargetXy = targetX to tabletopY
        )
    }

    private fun resolveMirrorForPropSide(
        nativeSide: NativePropSide,
        propCx: Float?,
        subjectCx: Float
    ): Boolean? {
        if (propCx == null || abs(propCx - subjectCx) < 0.02f) return null
        return when (nativeSide) {
            NativePropSide.LEFT -> propCx > subjectCx
            NativePropSide.RIGHT -> propCx < subjectCx
            else -> null
        }
    }
}
