package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.data.pose.PoseCategory
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Fast pixel-level luminance dispersion and spatial gradient statistics measured on a `224x224`
 * `ARGB_8888` frame buffer.
 */
data class FrameTextureStats(
    val meanLuma: Float = 0.50f,
    val lumaStd: Float = 0.18f,
    val meanGradientEnergy: Float = 0.06f
)

/**
 * Complete 4-Tier Dead-Zone and Extreme-Angle triage decision returned by
 * [DeadZoneAndExtremeAngleSolver].
 */
data class DeadZoneTriageDecision(
    val mode: DeadZoneTriageMode = DeadZoneTriageMode.NORMAL,
    val shouldSuppressPoseOverlay: Boolean = false,
    val deadZoneBadgeVi: String? = null,
    val recommendedPoseId: String? = null,
    val rankedPoseIds: List<String> = emptyList(),
    val overrideAnchor: NormalizedAnchor? = null,
    val recommendedShotScale: DirectorShotScale? = null,
    val idealZoomRatio: Float? = null,
    val textureStats: FrameTextureStats = FrameTextureStats(),
    val isCloseGroundSurfaceFrame: Boolean = false
)

/**
 * Pure-JVM 4-Tier Dead-Zone & Extreme-Angle Triage Engine (`TigrisDirectorNet v22`).
 *
 * Prevents drawing fake floating human silhouettes on unshootable/blocked views, steep downward
 * ground shots, steep upward sky/canopy views, and cramped obstacle-choked corners:
 * - **Tier 1 (`UNSHOOTABLE_BLOCKED`)**: Pitch-black covered lens, pure white blown-out glare,
 *   `< 40cm` featureless defocus / blank close wall, or extreme sideways roll (`abs(roll) > 38°`).
 *   Hides [com.loctandev.tigriscam.ui.pose.PoseOutlineOverlay] completely and shows a coaching pill.
 * - **Tier 2 (`GROUND_OVERHEAD_CREATIVE`)**: Steep downward pitch (`pitch <= -24°`) pointing at
 *   tiles/pavement/grass/sand -> switches to creative sneaker/shadow or high-angle lookup poses.
 * - **Tier 3 (`SKY_LOW_ANGLE_CREATIVE`)**: Steep upward pitch (`pitch >= +20°`) pointing at sky,
 *   tree canopy, or lanterns -> forbids 100% of floating full-body poses and locks waist-up poses
 *   flush to the bottom edge of the viewfinder (`footY = 0.995f`).
 * - **Tier 4 (`CRAMPED_CORNER_RESCUE`)**: Heavy obstacle blockage (`obstacleCoverage >= 0.72f`) or
 *   tight clutter (`CLUTTER_RESCUE` at `< 1.8m`) -> blocks full-body poses and switches to `2.0x`
 *   close-up portrait framing.
 */
object DeadZoneAndExtremeAngleSolver {
    const val DARK_BLOCKED_MAX_LUMA = 0.036f
    const val WHITE_GLARE_MIN_LUMA = 0.965f
    const val WHITE_GLARE_MAX_LUMA_STD = 0.025f
    const val FLAT_BLUR_MAX_GRADIENT_ENERGY = 0.011f
    const val FLAT_BLUR_MAX_LUMA_STD = 0.048f
    const val EXTREME_ROLL_TILT_DEG = 38.0f

    const val GROUND_OVERHEAD_MAX_PITCH_DEG = -30.0f
    const val GROUND_STEEP_SHOE_MAX_PITCH_DEG = -34.0f
    const val SKY_LOW_ANGLE_MIN_PITCH_DEG = 20.0f

    const val CRAMPED_OBSTACLE_MIN_COVERAGE = 0.72f
    const val CRAMPED_CLUTTER_MAX_DISTANCE_M = 1.8f

    const val BADGE_DARK_BLOCKED_VI = "Cảnh quá tối · Hướng máy ra vùng sáng"
    const val BADGE_WHITE_GLARE_VI = "Ống kính bị lóa trắng · Đổi góc tránh nguồn sáng"
    const val BADGE_CLOSE_OR_COVERED_VI = "Ống kính quá sát hoặc bị che · Lùi ra để mở góc"
    const val BADGE_EXTREME_TILT_VI = "Máy đang nghiêng mạnh · Giữ máy cân bằng"
    const val BADGE_GROUND_CREATIVE_VI = "✦ Góc chúc đất sáng tạo · Chụp giày & bóng nắng / 0.5x"
    const val BADGE_SKY_CREATIVE_VI = "✦ Góc hất nền trời · Lấy bán thân sát mép dưới"
    const val BADGE_CRAMPED_RESCUE_VI = "Góc hẹp không đủ chỗ đứng · Đã chuyển Cận mặt 2x"

    val GROUND_CREATIVE_POSE_IDS: Set<String> = setOf(
        "her_ground_shoe_shadow_step",
        "duo_ground_sneakers_touch",
        "crew_ground_shoe_circle",
        "her_high_angle_look_up"
    )

    val NON_FULL_BODY_POSE_IDS: Set<String> = setOf(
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
        "her_pov_hand_reach",
        "her_high_angle_look_up",
        "her_cafe_hold_cup",
        "him_cafe_hold_cup",
        "her_reading_book_cafe",
        "him_bookstore_browse",
        "her_window_daydream",
        "him_arms_crossed_wall",
        "her_flower_smell_closeup",
        "her_rooftop_breeze_arms",
        "her_beach_hat_breeze",
        "her_mirror_phone_ootd",
        "him_mirror_casual_fit",
        "duo_back_to_back_cool",
        "her_car_window_portrait",
        "him_car_window_portrait",
        "her_tree_trunk_peek",
        "duo_cafe_table_chat",
        "duo_mirror_ootd_selfie",
        "her_cafe_terrace_mountain_gaze",
        "her_cafe_window_cup_daydream",
        "her_bouquet_sun_shield_smile",
        "her_holiday_cafe_warm_cup",
        "crew_holiday_party_toast",
        "her_sky_lookup_canopy_reach"
    )

    private val UPRIGHT_NON_GROUND_OBJECT_CATEGORIES: Set<String> = setOf(
        "car",
        "bus",
        "truck",
        "motorcycle",
        "bicycle",
        "dining table",
        "chair",
        "bench",
        "couch"
    )

    private val UPRIGHT_NON_GROUND_SCENES: Set<String> = setOf(
        "doorway_shopfront",
        "corridor_arch",
        "indoor_window",
        "mirror_elevator_indoor",
        "mountain_scenic_view",
        "rooftop_skyline",
        "cafe_table",
        "bookstore_workspace",
        "vehicle_motorbike_side",
        "waterfront_beach",
        "railing_balcony",
        "tree_pole_pillar",
        "festive_holiday_tet",
        "night_city"
    )

    fun isFullBodyPose(poseId: String): Boolean = poseId !in NON_FULL_BODY_POSE_IDS

    /**
     * Verifies from actual [argbPixels] and perception that a downward-tilted camera is genuinely
     * pointing at a close continuous ground plane (tiles, pavement, stone, grass, sand) rather
     * than an upright statue, fountain, building facade, or sky-containing plaza (`BUG 4`).
     */
    fun isTrueCloseGroundSurface(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        detectedObjects: List<DetectedSceneObject> = emptyList(),
        topSceneId: String = "",
        verticalProp: VerticalPropDetection? = null
    ): Boolean {
        if (argbPixels == null ||
            width < 16 ||
            height < 16 ||
            argbPixels.size < width * height
        ) {
            return false
        }

        // 3. Reject upright mid/far objects, standing structural props, and upright vista scenes
        if (topSceneId in UPRIGHT_NON_GROUND_SCENES) return false
        if (verticalProp != null &&
            (
                verticalProp.hasForegroundDoorwayPortal ||
                    verticalProp.hasFullLengthMirrorFrame
                )
        ) {
            return false
        }
        val hasUprightObject = detectedObjects.any { obj ->
            obj.score >= 0.28f &&
                (
                    obj.category in UPRIGHT_NON_GROUND_OBJECT_CATEGORIES ||
                        (obj.category == "potted plant" && obj.height >= 0.28f)
                    )
        }
        if (hasUprightObject) return false

        val pixelCount = width * height
        val luma = FloatArray(pixelCount)
        val rCh = FloatArray(pixelCount)
        val gCh = FloatArray(pixelCount)
        val bCh = FloatArray(pixelCount)
        val inv255 = 1f / 255f
        for (i in 0 until pixelCount) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            rCh[i] = r
            gCh[i] = g
            bCh[i] = b
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        // Measure top-half vs bottom-half ground-plane luminance & chromaticity statistics
        val topY0 = (height * 0.04f).toInt().coerceIn(1, height - 4)
        val topY1 = (height * 0.46f).toInt().coerceIn(topY0 + 2, height - 3)
        val botY0 = (height * 0.54f).toInt().coerceIn(2, height - 4)
        val botY1 = (height * 0.96f).toInt().coerceIn(botY0 + 2, height - 2)
        val x0 = (width * 0.04f).toInt().coerceIn(1, width - 3)
        val x1 = (width * 0.96f).toInt().coerceIn(x0 + 2, width - 2)

        var topLumaSum = 0f
        var topRSum = 0f
        var topGSum = 0f
        var topBSum = 0f
        var topCnt = 0
        for (y in topY0..topY1) {
            val row = y * width
            for (x in x0..x1) {
                val idx = row + x
                topLumaSum += luma[idx]
                topRSum += rCh[idx]
                topGSum += gCh[idx]
                topBSum += bCh[idx]
                topCnt++
            }
        }
        var botLumaSum = 0f
        var botRSum = 0f
        var botGSum = 0f
        var botBSum = 0f
        var botCnt = 0
        for (y in botY0..botY1) {
            val row = y * width
            for (x in x0..x1) {
                val idx = row + x
                botLumaSum += luma[idx]
                botRSum += rCh[idx]
                botGSum += gCh[idx]
                botBSum += bCh[idx]
                botCnt++
            }
        }
        if (topCnt == 0 || botCnt == 0) return false
        val topMeanLuma = topLumaSum / topCnt
        val botMeanLuma = botLumaSum / botCnt
        val topMeanR = topRSum / topCnt
        val topMeanG = topGSum / topCnt
        val topMeanB = topBSum / topCnt
        val botMeanR = botRSum / botCnt
        val botMeanG = botGSum / botCnt
        val botMeanB = botBSum / botCnt

        // 1. Upper 35% of frame (`y in 0..0.35*H`) must have < 0.05f sky / bright-horizon pixels
        val skyEndY = (height * 0.35f).toInt().coerceIn(2, height - 2)
        var skyPixels = 0
        var skyTotal = 0
        for (y in 0 until skyEndY) {
            val row = y * width
            for (x in 0 until width) {
                val idx = row + x
                val r = rCh[idx]
                val g = gCh[idx]
                val b = bCh[idx]
                val lum = luma[idx]
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                val sat = if (mx > 1e-4f) (mx - mn) / mx else 0f
                val isBlueSky = b >= 0.36f && b >= r * 1.14f && b >= g * 1.03f
                val isBrightHorizonSky =
                    lum >= 0.78f && sat <= 0.24f && lum >= botMeanLuma + 0.18f
                if (isBlueSky || isBrightHorizonSky) {
                    skyPixels++
                }
                skyTotal++
            }
        }
        if (skyTotal > 0 && skyPixels.toFloat() / skyTotal.toFloat() >= 0.05f) {
            return false
        }

        // 2a. Continuous ground-plane luminance, color, and contrast statistics between top & bottom
        val dR = topMeanR - botMeanR
        val dG = topMeanG - botMeanG
        val dB = topMeanB - botMeanB
        val rgbDist = sqrt(dR * dR + dG * dG + dB * dB)
        val warmthDiff = abs((topMeanR - topMeanB) - (botMeanR - botMeanB))
        if (abs(topMeanLuma - botMeanLuma) > 0.14f || rgbDist > 0.17f || warmthDiff > 0.10f) {
            return false
        }

        var topVar = 0f
        for (y in topY0..topY1) {
            val row = y * width
            for (x in x0..x1) {
                val d = luma[row + x] - topMeanLuma
                topVar += d * d
            }
        }
        var botVar = 0f
        for (y in botY0..botY1) {
            val row = y * width
            for (x in x0..x1) {
                val d = luma[row + x] - botMeanLuma
                botVar += d * d
            }
        }
        val topStd = sqrt((topVar / topCnt).coerceAtLeast(0f))
        val botStd = sqrt((botVar / botCnt).coerceAtLeast(0f))
        if (max(topStd, botStd) > min(topStd, botStd) * 2.25f + 0.055f) {
            return false
        }

        // 2b. Reject upright vertical building/column/statue edge dominance in upper 50%
        val upperHalfEnd = (height * 0.50f).toInt().coerceIn(4, height - 3)
        val upperRows = (upperHalfEnd - 2).coerceAtLeast(1)
        var upperVertExcessSum = 0f
        var upperHorizExcessSum = 0f
        var sustainedVertCols = 0
        val checkedCols = (x1 - x0 + 1).coerceAtLeast(1)
        for (x in x0..x1) {
            var vertRows = 0
            for (y in 2 until upperHalfEnd) {
                val idx = y * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gx >= 0.070f && gx > gy * 1.50f) {
                    vertRows++
                    upperVertExcessSum += (gx - gy)
                } else if (gy >= 0.070f && gy > gx * 1.50f) {
                    upperHorizExcessSum += (gy - gx)
                }
            }
            if (vertRows.toFloat() / upperRows.toFloat() >= 0.36f) {
                sustainedVertCols++
            }
        }
        val sustainedVertRatio = sustainedVertCols.toFloat() / checkedCols.toFloat()
        if (sustainedVertRatio >= 0.11f && upperHorizExcessSum < upperVertExcessSum * 0.72f) {
            return false
        }

        return true
    }

    /**
     * Measures normalized luminance mean, luminance standard deviation, and mean 2D spatial
     * gradient energy on a `224x224` `ARGB_8888` frame buffer.
     */
    fun computeTextureStats(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        fallbackMeanLuma: Float = 0.50f,
        fallbackLumaStd: Float = 0.18f,
        fallbackMeanGradientEnergy: Float = 0.06f
    ): FrameTextureStats {
        if (argbPixels == null ||
            width < 16 ||
            height < 16 ||
            argbPixels.size < width * height
        ) {
            return FrameTextureStats(
                meanLuma = fallbackMeanLuma,
                lumaStd = fallbackLumaStd,
                meanGradientEnergy = fallbackMeanGradientEnergy
            )
        }

        val pixelCount = width * height
        val luma = FloatArray(pixelCount)
        val inv255 = 1f / 255f
        var sum = 0f

        for (i in 0 until pixelCount) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            val y = 0.299f * r + 0.587f * g + 0.114f * b
            luma[i] = y
            sum += y
        }

        val meanLuma = sum / pixelCount.toFloat()
        var varSum = 0f
        for (i in 0 until pixelCount) {
            val diff = luma[i] - meanLuma
            varSum += diff * diff
        }
        val lumaStd = sqrt((varSum / pixelCount.toFloat()).coerceAtLeast(0f))

        var gradSum = 0f
        var gradSamples = 0
        val step = if (width >= 128) 2 else 1
        var y = 0
        while (y < height - 1) {
            val row = y * width
            val nextRow = (y + 1) * width
            var x = 0
            while (x < width - 1) {
                val cur = luma[row + x]
                val dx = luma[row + x + 1] - cur
                val dy = luma[nextRow + x] - cur
                gradSum += hypot(dx, dy)
                gradSamples++
                x += step
            }
            y += step
        }
        val meanGrad = if (gradSamples > 0) gradSum / gradSamples.toFloat() else 0f

        return FrameTextureStats(
            meanLuma = meanLuma,
            lumaStd = lumaStd,
            meanGradientEnergy = meanGrad
        )
    }

    /**
     * Evaluates the 4-Tier Dead-Zone and Extreme-Angle rules from pixel statistics, IMU angles,
     * detected scene objects, spatial affordance, and metric distance.
     */
    fun evaluate(
        textureStats: FrameTextureStats,
        pitchDeg: Float,
        rollDeg: Float,
        category: PoseCategory,
        detectedObjects: List<DetectedSceneObject>,
        affordanceKind: AffordanceKind,
        obstacleCoverage: Float,
        estimatedDistanceMeters: Float,
        fallbackTopPoseIds: List<String> = emptyList(),
        isCloseGroundSurfaceFrame: Boolean = false
    ): DeadZoneTriageDecision {
        // Tier 1: UNSHOOTABLE_BLOCKED — hide pose outline completely, show clear recovery pill
        val blockedBadge = when {
            textureStats.meanLuma < DARK_BLOCKED_MAX_LUMA ->
                BADGE_DARK_BLOCKED_VI

            textureStats.meanLuma > WHITE_GLARE_MIN_LUMA &&
                textureStats.lumaStd < WHITE_GLARE_MAX_LUMA_STD ->
                BADGE_WHITE_GLARE_VI

            textureStats.meanGradientEnergy < FLAT_BLUR_MAX_GRADIENT_ENERGY &&
                textureStats.lumaStd < FLAT_BLUR_MAX_LUMA_STD &&
                detectedObjects.isEmpty() ->
                BADGE_CLOSE_OR_COVERED_VI

            abs(rollDeg) > EXTREME_ROLL_TILT_DEG ->
                BADGE_EXTREME_TILT_VI

            else -> null
        }
        if (blockedBadge != null) {
            return DeadZoneTriageDecision(
                mode = DeadZoneTriageMode.UNSHOOTABLE_BLOCKED,
                shouldSuppressPoseOverlay = true,
                deadZoneBadgeVi = blockedBadge,
                recommendedPoseId = null,
                rankedPoseIds = emptyList(),
                overrideAnchor = null,
                recommendedShotScale = null,
                idealZoomRatio = null,
                textureStats = textureStats,
                isCloseGroundSurfaceFrame = isCloseGroundSurfaceFrame
            )
        }

        // Tier 2: GROUND_OVERHEAD_CREATIVE — steep downward camera (`pitch <= -30°`) pointing at a
        // verified continuous close ground surface (`isCloseGroundSurfaceFrame == true`, NEVER an
        // upright statue, fountain, plaza facade, or sky-containing view!)
        if (pitchDeg <= GROUND_OVERHEAD_MAX_PITCH_DEG && isCloseGroundSurfaceFrame) {
            val (primaryPose, anchor, scale, idealZoom) = when (category) {
                PoseCategory.DUO -> GroundPreset(
                    poseId = "duo_ground_sneakers_touch",
                    anchor = NormalizedAnchor(cx = 0.50f, cy = 0.56f, h = 0.62f),
                    shotScale = DirectorShotScale.FULL_BODY,
                    idealZoom = 0.65f
                )

                PoseCategory.CREW -> GroundPreset(
                    poseId = "crew_ground_shoe_circle",
                    anchor = NormalizedAnchor(cx = 0.50f, cy = 0.54f, h = 0.68f),
                    shotScale = DirectorShotScale.FULL_BODY,
                    idealZoom = 0.60f
                )

                PoseCategory.HER, PoseCategory.HIM -> if (
                    pitchDeg <= GROUND_STEEP_SHOE_MAX_PITCH_DEG
                ) {
                    GroundPreset(
                        poseId = "her_ground_shoe_shadow_step",
                        anchor = NormalizedAnchor(cx = 0.50f, cy = 0.56f, h = 0.62f),
                        shotScale = DirectorShotScale.FULL_BODY,
                        idealZoom = 0.65f
                    )
                } else {
                    GroundPreset(
                        poseId = "her_high_angle_look_up",
                        anchor = NormalizedAnchor(cx = 0.50f, cy = 0.55f, h = 0.62f),
                        shotScale = DirectorShotScale.HALF_BODY,
                        idealZoom = 1.15f
                    )
                }
            }
            val ranked = buildDistinctTop3(
                primary = primaryPose,
                candidates = listOf(
                    "her_ground_shoe_shadow_step",
                    "duo_ground_sneakers_touch",
                    "crew_ground_shoe_circle",
                    "her_high_angle_look_up"
                )
            )
            return DeadZoneTriageDecision(
                mode = DeadZoneTriageMode.GROUND_OVERHEAD_CREATIVE,
                shouldSuppressPoseOverlay = false,
                deadZoneBadgeVi = BADGE_GROUND_CREATIVE_VI,
                recommendedPoseId = primaryPose,
                rankedPoseIds = ranked,
                overrideAnchor = anchor,
                recommendedShotScale = scale,
                idealZoomRatio = idealZoom,
                textureStats = textureStats,
                isCloseGroundSurfaceFrame = true
            )
        }

        // Tier 3: SKY_LOW_ANGLE_CREATIVE — steep upward pitch toward sky/canopy/lanterns
        if (pitchDeg >= SKY_LOW_ANGLE_MIN_PITCH_DEG) {
            val bottomFlushAnchor = NormalizedAnchor.fromGroundFoot(
                cx = 0.50f,
                footY = 0.995f,
                bodyHeight = 0.58f,
                headV = 0.037f,
                footV = 0.985f
            )
            val (primaryPose, scale, idealZoom) = when (category) {
                PoseCategory.HER -> Triple(
                    "her_sky_lookup_canopy_reach",
                    DirectorShotScale.HALF_BODY,
                    1.20f
                )

                PoseCategory.HIM -> Triple(
                    "him_portrait_three_quarter",
                    DirectorShotScale.PORTRAIT_CLOSEUP,
                    1.40f
                )

                PoseCategory.DUO -> Triple(
                    "duo_halfbody_embrace",
                    DirectorShotScale.HALF_BODY,
                    1.20f
                )

                PoseCategory.CREW -> Triple(
                    "crew_holiday_party_toast",
                    DirectorShotScale.HALF_BODY,
                    1.15f
                )
            }
            val safeHalfBodyFallbacks =
                fallbackTopPoseIds.filter { it in NON_FULL_BODY_POSE_IDS } + listOf(
                    "her_sky_lookup_canopy_reach",
                    "her_bouquet_sun_shield_smile",
                    "her_rooftop_breeze_arms",
                    "him_portrait_three_quarter",
                    "duo_halfbody_embrace",
                    "crew_holiday_party_toast"
                )
            val ranked =
                buildDistinctTop3(primary = primaryPose, candidates = safeHalfBodyFallbacks)
            return DeadZoneTriageDecision(
                mode = DeadZoneTriageMode.SKY_LOW_ANGLE_CREATIVE,
                shouldSuppressPoseOverlay = false,
                deadZoneBadgeVi = BADGE_SKY_CREATIVE_VI,
                recommendedPoseId = primaryPose,
                rankedPoseIds = ranked,
                overrideAnchor = bottomFlushAnchor,
                recommendedShotScale = scale,
                idealZoomRatio = idealZoom,
                textureStats = textureStats,
                isCloseGroundSurfaceFrame = isCloseGroundSurfaceFrame
            )
        }

        // Tier 4: CRAMPED_CORNER_RESCUE — no full-body standing space -> rescue with 2.0x closeup
        val isCrampedCorner =
            obstacleCoverage >= CRAMPED_OBSTACLE_MIN_COVERAGE ||
                (
                    affordanceKind == AffordanceKind.CLUTTER_RESCUE &&
                        estimatedDistanceMeters < CRAMPED_CLUTTER_MAX_DISTANCE_M
                    )
        if (isCrampedCorner) {
            val closeupAnchor = NormalizedAnchor.fromGroundFoot(
                cx = 0.50f,
                footY = 0.988f,
                bodyHeight = 0.62f,
                headV = 0.037f,
                footV = 0.985f
            )
            val (primaryPose, scale) = when (category) {
                PoseCategory.HER ->
                    "her_portrait_side_glow" to DirectorShotScale.PORTRAIT_CLOSEUP

                PoseCategory.HIM ->
                    "him_portrait_three_quarter" to DirectorShotScale.PORTRAIT_CLOSEUP

                PoseCategory.DUO ->
                    "duo_portrait_cheek" to DirectorShotScale.PORTRAIT_CLOSEUP

                PoseCategory.CREW ->
                    "crew_table_toast" to DirectorShotScale.HALF_BODY
            }
            val ranked = buildDistinctTop3(
                primary = primaryPose,
                candidates = fallbackTopPoseIds.filter { it in NON_FULL_BODY_POSE_IDS } + listOf(
                    "her_portrait_side_glow",
                    "her_portrait_hand_hair",
                    "him_portrait_three_quarter",
                    "duo_portrait_cheek",
                    "crew_table_toast"
                )
            )
            return DeadZoneTriageDecision(
                mode = DeadZoneTriageMode.CRAMPED_CORNER_RESCUE,
                shouldSuppressPoseOverlay = false,
                deadZoneBadgeVi = BADGE_CRAMPED_RESCUE_VI,
                recommendedPoseId = primaryPose,
                rankedPoseIds = ranked,
                overrideAnchor = closeupAnchor,
                recommendedShotScale = scale,
                idealZoomRatio = 2.0f,
                textureStats = textureStats,
                isCloseGroundSurfaceFrame = isCloseGroundSurfaceFrame
            )
        }

        return DeadZoneTriageDecision(
            mode = DeadZoneTriageMode.NORMAL,
            shouldSuppressPoseOverlay = false,
            deadZoneBadgeVi = null,
            textureStats = textureStats,
            isCloseGroundSurfaceFrame = isCloseGroundSurfaceFrame
        )
    }

    /**
     * Convenience entry point computing pixel texture statistics and 4-Tier triage in one call.
     */
    fun analyzeAndSolve(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        pitchDeg: Float,
        rollDeg: Float,
        subjectGroupCode: Int,
        detectedObjects: List<DetectedSceneObject>,
        affordanceKind: AffordanceKind,
        obstacleCoverage: Float,
        estimatedDistanceMeters: Float,
        fallbackMeanLuma: Float = 0.50f,
        fallbackTopPoseIds: List<String> = emptyList(),
        topSceneId: String = "",
        verticalProp: VerticalPropDetection? = null
    ): DeadZoneTriageDecision {
        val stats = computeTextureStats(
            argbPixels = argbPixels,
            width = width,
            height = height,
            fallbackMeanLuma = fallbackMeanLuma
        )
        val isCloseGround = isTrueCloseGroundSurface(
            argbPixels = argbPixels,
            width = width,
            height = height,
            detectedObjects = detectedObjects,
            topSceneId = topSceneId,
            verticalProp = verticalProp
        )
        return evaluate(
            textureStats = stats,
            pitchDeg = pitchDeg,
            rollDeg = rollDeg,
            category = categoryFromSubjectGroupCode(subjectGroupCode),
            detectedObjects = detectedObjects,
            affordanceKind = affordanceKind,
            obstacleCoverage = obstacleCoverage,
            estimatedDistanceMeters = estimatedDistanceMeters,
            fallbackTopPoseIds = fallbackTopPoseIds,
            isCloseGroundSurfaceFrame = isCloseGround
        )
    }

    /**
     * Re-evaluates 4-Tier triage for [SceneCameraDirectorSolver] when sensor pitch/roll or
     * preferred category changes synchronously between analyzed frames.
     */
    fun resolveFromOutput(
        output: DirectorFrameOutput,
        currentPitchDeg: Float,
        currentRollDeg: Float,
        effectiveCategory: PoseCategory
    ): DeadZoneTriageDecision {
        val stats = FrameTextureStats(
            meanLuma = output.lightingReport.meanLuma,
            lumaStd = output.frameLumaStd,
            meanGradientEnergy = output.frameMeanGradientEnergy
        )
        return evaluate(
            textureStats = stats,
            pitchDeg = currentPitchDeg,
            rollDeg = currentRollDeg,
            category = effectiveCategory,
            detectedObjects = output.perception.detectedObjects,
            affordanceKind = output.affordanceKind,
            obstacleCoverage = output.obstacleCoverage,
            estimatedDistanceMeters = output.estimatedDistanceMeters,
            fallbackTopPoseIds = output.topPoseIds,
            isCloseGroundSurfaceFrame = output.isCloseGroundSurfaceFrame
        )
    }

    fun categoryFromSubjectGroupCode(subjectGroupCode: Int): PoseCategory =
        when (subjectGroupCode) {
            1 -> PoseCategory.HIM
            2 -> PoseCategory.DUO
            3 -> PoseCategory.CREW
            else -> PoseCategory.HER
        }

    private fun buildDistinctTop3(primary: String, candidates: List<String>): List<String> {
        val result = ArrayList<String>(3)
        result.add(primary)
        for (cand in candidates) {
            if (cand !in result) {
                result.add(cand)
                if (result.size == 3) break
            }
        }
        return result
    }

    private data class GroundPreset(
        val poseId: String,
        val anchor: NormalizedAnchor,
        val shotScale: DirectorShotScale,
        val idealZoom: Float
    )
}
