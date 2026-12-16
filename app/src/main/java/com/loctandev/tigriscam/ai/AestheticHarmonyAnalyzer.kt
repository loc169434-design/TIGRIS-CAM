package com.loctandev.tigriscam.ai

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Primary Pinterest aesthetic rule driving the current frame's "Thuận Mắt" evaluation.
 */
enum class AestheticHarmonyRule {
    SCENIC_THIRDS_VIEW,
    HEAD_CLUTTER_RESCUED,
    HEAD_CLUTTER_WARNING,
    FLORAL_CLEAN_POCKET,
    WINDOW_CAFE_BALANCE,
    BALANCED_COMPOSITION
}

/**
 * Real-time Pinterest "Thuận Mắt" composition diagnosis and Rule-of-Thirds / clutter-rescue
 * recommendation produced by [AestheticHarmonyAnalyzer].
 */
data class AestheticHarmonyReport(
    val harmonyScorePercent: Int = 85,
    val isPleasing: Boolean = true,
    val activeRule: AestheticHarmonyRule = AestheticHarmonyRule.BALANCED_COMPOSITION,
    val recommendedThirdCx: Float? = null,
    val preferGazeRight: Boolean? = null,
    val headHaloClutter: Float = 0f,
    val centerVistaOpenness: Float = 0f,
    val floralFramingRatio: Float = 0f,
    val mountainVistaStrength: Float = 0f,
    val recommendedHarmonyFilterId: String? = null,
    val coachingBadgeVi: String? = null
)

/**
 * Pure-JVM Pinterest "Thuận Mắt" (`Pleasing Composition`) Analyzer for `TigrisDirectorNet v18`.
 *
 * Evaluates *when a camera scene is visually pleasing vs unpleasing* across 5 measurable optical laws:
 * 1. **1/3 Subject & 2/3 Scenic View Breathing Room**: On mountain overlooks, terrace cafes, and
 *    balconies, placing a person dead-center (`cx ~ 0.50`) blocks the mountain peak or valley opening;
 *    shifting `cx` to a well-supported `1/3` (`~0.35` or `~0.65`) leaves `2/3` of the vista open.
 * 2. **Head-Halo Branch/Post Clutter Rescue**: Detects high-frequency dark branches, utility lines,
 *    or beams cutting through the subject's head halo (`[cx ± 0.085, headTopY..neckBotY]`) and
 *    shifts `cx` into an adjacent clean `1/3` backdrop pocket.
 * 3. **Botanical 3-Layer Framing**: Rewards floral/garden spots where petals and foliage frame the
 *    periphery while keeping the face backdrop luminous and unobstructed.
 * 4. **Gaze Lead Room**: Aligns asymmetric pose gaze direction into the wider `2/3` negative space.
 * 5. **Atmospheric Color Harmony**: Pairs misty pine mountains with `fuji_classic_jade` and sunlit
 *    floral/wooden-window cafes with `portra_velvet` or `tiger_gold_200`.
 */
object AestheticHarmonyAnalyzer {
    private const val LEFT_THIRD_CX = 0.35f
    private const val CENTER_CX = 0.50f
    private const val RIGHT_THIRD_CX = 0.65f
    private const val HEAD_HALO_HALF_WIDTH = 0.085f
    private const val MIN_SAFE_CX = 0.24f
    private const val MAX_SAFE_CX = 0.76f
    private const val CLUTTER_RESCUE_THRESHOLD = 0.17f
    private const val CLUTTER_IMPROVEMENT_DELTA = 0.045f
    private const val SCENIC_CENTER_OPENNESS_MIN = 0.34f

    private val SCENIC_VISTA_SCENES = setOf(
        "mountain_scenic_view",
        "railing_balcony",
        "rooftop_skyline",
        "waterfront_beach"
    )

    private val FLORAL_AND_CAFE_SCENES = setOf(
        "garden_flowers",
        "park_foliage",
        "cafe_table",
        "indoor_window",
        "festive_holiday_tet"
    )

    /**
     * Asymmetric v18/v15 poses whose native (unmirrored) silhouette faces/gazes toward the RIGHT
     * (`true`) or LEFT (`false`), allowing Law 4 (Gaze Lead Room) to face into the open `2/3` view
     * whenever the pose is not physically docked to a prop on one side.
     */
    private val NATIVE_GAZE_RIGHT_BY_POSE: Map<String, Boolean> = mapOf(
        "her_cafe_terrace_mountain_gaze" to true,
        "her_mountain_railing_back_look" to true,
        "her_cafe_garden_chair_chill" to false,
        "her_cafe_window_cup_daydream" to false,
        "her_floral_branch_gentle_touch" to true,
        "her_bouquet_sun_shield_smile" to false,
        "her_hillside_meadow_dress_breeze" to true,
        "duo_mountain_cafe_balcony_chill" to true,
        "her_railing_sea_breeze" to true,
        "her_window_daydream" to false,
        "her_xmas_tree_glow_stand" to false,
        "her_aodai_blossom_branch" to true,
        "her_aodai_graceful_walk" to true,
        "her_aodai_wooden_chair_tea" to false,
        "her_beach_wave_walk_back" to true,
        "duo_beach_sunset_stroll" to true,
        "her_sky_lookup_canopy_reach" to false
    )

    /**
     * Resolves whether [poseId] should be horizontally mirrored so the subject's gaze opens into
     * the wider `2/3` negative space (`cx <= 0.44` -> gaze right; `cx >= 0.56` -> gaze left).
     */
    fun shouldMirrorForGazeLeadRoom(poseId: String, preferGazeRight: Boolean?): Boolean? {
        val wantRight = preferGazeRight ?: return null
        val nativeRight = NATIVE_GAZE_RIGHT_BY_POSE[poseId] ?: return null
        return nativeRight != wantRight
    }

    /**
     * Analyzes a `224x224` ARGB frame and current anchor to compute the Pinterest "Thuận Mắt"
     * score, optional `1/3` anchor shift, gaze lead-room direction, and Vietnamese HUD badge.
     */
    fun analyzePixels(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        topSceneId: String,
        affordanceKind: AffordanceKind,
        baseAnchor: NormalizedAnchor,
        hasLockedPhysicalProp: Boolean = false,
        deadZoneMode: DeadZoneTriageMode = DeadZoneTriageMode.NORMAL
    ): AestheticHarmonyReport {
        if (deadZoneMode == DeadZoneTriageMode.UNSHOOTABLE_BLOCKED) {
            return AestheticHarmonyReport(
                harmonyScorePercent = 0,
                isPleasing = false,
                activeRule = AestheticHarmonyRule.BALANCED_COMPOSITION,
                coachingBadgeVi = null
            )
        }
        if (argbPixels == null ||
            width < 48 ||
            height < 48 ||
            argbPixels.size < width * height
        ) {
            return AestheticHarmonyReport()
        }

        val pixelCount = width * height
        val luma = FloatArray(pixelCount)
        val sat = FloatArray(pixelCount)
        val skyMist = BooleanArray(pixelCount)
        val petal = BooleanArray(pixelCount)
        val foliage = BooleanArray(pixelCount)
        var warmthSum = 0f
        val inv255 = 1f / 255f

        for (i in 0 until pixelCount) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            val maxC = max(r, max(g, b))
            val minC = min(r, min(g, b))
            val delta = maxC - minC
            val s = if (maxC > 1e-4f) delta / maxC else 0f
            val yLum = 0.299f * r + 0.587f * g + 0.114f * b
            luma[i] = yLum
            sat[i] = s
            warmthSum += (r - b)

            // Atmospheric sky / misty blue-cyan mountain ridge signature
            val isCoolBlueMist = b >= r * 0.96f && g >= r * 0.90f && maxC >= 0.34f && s <= 0.62f
            val isBrightSky = maxC >= 0.54f && s <= 0.40f
            skyMist[i] = isBrightSky || isCoolBlueMist

            // Floral petals: bougainvillea magenta/pink/red, warm blossoms, hydrangea violet/blue
            val isPinkRedPetal = r >= 0.36f && s >= 0.28f && (r - g) >= 0.10f
            val isHydrangeaViolet = b >= 0.38f && s >= 0.28f && b > g * 1.06f && r >= 0.20f
            petal[i] = isPinkRedPetal || isHydrangeaViolet

            // Botanical green foliage / pine hills
            foliage[i] = g >= 0.20f && s >= 0.18f && g >= r * 1.03f && g >= b * 1.02f
        }

        val meanWarmth = warmthSum / pixelCount.toFloat()

        // Compute Sobel gradient magnitude on interior pixels
        val grad = FloatArray(pixelCount)
        for (y in 1 until height - 1) {
            val rowOff = y * width
            for (x in 1 until width - 1) {
                val idx = rowOff + x
                val gx = 0.25f * (
                    -luma[idx - width - 1] + luma[idx - width + 1] -
                        2f * luma[idx - 1] + 2f * luma[idx + 1] -
                        luma[idx + width - 1] + luma[idx + width + 1]
                    )
                val gy = 0.25f * (
                    -luma[idx - width - 1] - 2f * luma[idx - width] - luma[idx - width + 1] +
                        luma[idx + width - 1] + 2f * luma[idx + width] + luma[idx + width + 1]
                    )
                grad[idx] = hypot(gx, gy)
            }
        }

        // Detect mountain vista strength (upper sky/mist + mid ridge + low vertical urban clutter)
        val mountainStrength = computeMountainVistaStrength(
            width = width,
            height = height,
            skyMist = skyMist,
            foliage = foliage,
            grad = grad,
            luma = luma
        )

        val bodyH = baseAnchor.h.coerceIn(0.12f, 0.90f)
        val footY = (baseAnchor.cy + 0.5f * bodyH).coerceIn(0.58f, 0.98f)
        val headTopY = (footY - bodyH).coerceIn(0.04f, 0.70f)
        val neckBotY = (headTopY + max(0.11f, 0.24f * bodyH)).coerceIn(headTopY + 0.08f, 0.84f)

        val centerVista = measureBandOpenness(
            width = width,
            height = height,
            x0Frac = 0.33f,
            x1Frac = 0.67f,
            y0Frac = 0.06f,
            y1Frac = 0.48f,
            skyMist = skyMist,
            grad = grad
        )
        val totalFloral = measureBotanicalRichness(
            width = width,
            height = height,
            x0Frac = 0.04f,
            x1Frac = 0.96f,
            y0Frac = 0.06f,
            y1Frac = 0.78f,
            petal = petal,
            foliage = foliage
        )

        val isScenicScene =
            topSceneId in SCENIC_VISTA_SCENES || mountainStrength >= 0.52f
        val isFloralOrCafe =
            topSceneId in FLORAL_AND_CAFE_SCENES ||
                affordanceKind == AffordanceKind.FLORAL_GARDEN ||
                totalFloral >= 0.14f

        val baseCx = baseAnchor.cx.coerceIn(MIN_SAFE_CX, MAX_SAFE_CX)

        data class CandidateEval(
            val tag: String,
            val cx: Float,
            val rawScore: Float,
            val clutter: Float,
            val oppositeOpenness: Float,
            val oppositeFloral: Float
        )

        fun evaluateCandidate(tag: String, candCx: Float): CandidateEval {
            val headClutter = measureHeadHaloClutter(
                width = width,
                height = height,
                cxFrac = candCx,
                headTopY = headTopY,
                neckBotY = neckBotY,
                luma = luma,
                grad = grad,
                foliage = foliage,
                petal = petal
            )
            // Also check mid-torso column for dark vertical posts/railing pillars blocking body
            val torsoTopY = (headTopY + 0.22f * bodyH).coerceIn(0.18f, 0.78f)
            val torsoBotY = (footY - 0.10f * bodyH).coerceIn(torsoTopY + 0.08f, 0.90f)
            val torsoPostClutter = measureHeadHaloClutter(
                width = width,
                height = height,
                cxFrac = candCx,
                headTopY = torsoTopY,
                neckBotY = torsoBotY,
                luma = luma,
                grad = grad,
                foliage = foliage,
                petal = petal
            )
            val clutter = (0.72f * headClutter + 0.28f * torsoPostClutter).coerceIn(0f, 1f)
            val footSkyRatio = measureRegionTrueRatio(
                width = width,
                height = height,
                x0Frac = (candCx - 0.09f).coerceAtLeast(0.02f),
                x1Frac = (candCx + 0.09f).coerceAtMost(0.98f),
                y0Frac = max(0.50f, footY - 0.08f),
                y1Frac = min(0.99f, footY + 0.04f),
                mask = skyMist
            )
            val footSupportBonus = 0.24f * (1f - footSkyRatio)

            val oppX0 = if (candCx < 0.50f) 0.42f else 0.02f
            val oppX1 = if (candCx < 0.50f) 0.98f else 0.58f
            val oppOpen = measureBandOpenness(
                width = width,
                height = height,
                x0Frac = oppX0,
                x1Frac = oppX1,
                y0Frac = 0.06f,
                y1Frac = 0.48f,
                skyMist = skyMist,
                grad = grad
            )
            val oppFloral = measureBotanicalRichness(
                width = width,
                height = height,
                x0Frac = oppX0,
                x1Frac = oppX1,
                y0Frac = 0.08f,
                y1Frac = 0.74f,
                petal = petal,
                foliage = foliage
            )

            val thirdsDist = min(abs(candCx - LEFT_THIRD_CX), abs(candCx - RIGHT_THIRD_CX))
            var scenicBonus = 0f
            if (isScenicScene && centerVista >= SCENIC_CENTER_OPENNESS_MIN) {
                scenicBonus += if (abs(candCx - CENTER_CX) < 0.09f) {
                    -0.32f * centerVista
                } else {
                    0.34f * oppOpen - 0.34f * thirdsDist
                }
            }

            var floralBonus = 0f
            if (isFloralOrCafe) {
                floralBonus += 0.26f * min(1f, oppFloral * 2.6f) - 0.18f * thirdsDist
            }

            val continuityBonus = -0.12f * abs(candCx - baseCx)
            var beachSandBonus = 0f
            if (topSceneId == "waterfront_beach") {
                val fx0 = ((candCx - 0.10f).coerceAtLeast(0.02f) * width).toInt()
                    .coerceIn(1, width - 3)
                val fx1 = ((candCx + 0.10f).coerceAtMost(0.98f) * width).toInt()
                    .coerceIn(fx0 + 2, width - 2)
                val fy0 = (max(0.46f, footY - 0.24f) * height).toInt().coerceIn(1, height - 3)
                val fy1 = (min(0.94f, footY + 0.04f) * height).toInt().coerceIn(fy0 + 2, height - 2)
                var sandWarmth = 0f
                var surfGrad = 0f
                var cnt = 0
                for (y in fy0..fy1 step 2) {
                    val row = y * width
                    for (x in fx0..fx1 step 2) {
                        val px = argbPixels[row + x]
                        val r = ((px ushr 16) and 0xFF) * inv255
                        val b = (px and 0xFF) * inv255
                        sandWarmth += (r - b)
                        surfGrad += grad[row + x]
                        cnt++
                    }
                }
                if (cnt > 0) {
                    beachSandBonus = 0.55f * (sandWarmth / cnt) - 0.70f * (surfGrad / cnt)
                }
            }
            val rawScore =
                0.74f - 0.52f * clutter + footSupportBonus + scenicBonus + floralBonus +
                    beachSandBonus + continuityBonus
            return CandidateEval(
                tag = tag,
                cx = candCx,
                rawScore = rawScore,
                clutter = clutter,
                oppositeOpenness = oppOpen,
                oppositeFloral = oppFloral
            )
        }

        val baseEval = evaluateCandidate("base", baseCx)
        val leftEval = evaluateCandidate("left_third", LEFT_THIRD_CX)
        val centerEval = evaluateCandidate("center", CENTER_CX)
        val rightEval = evaluateCandidate("right_third", RIGHT_THIRD_CX)

        val allCandidates = listOf(leftEval, rightEval, baseEval, centerEval)
        val bestEval = if (hasLockedPhysicalProp) {
            baseEval
        } else {
            allCandidates.maxByOrNull { it.rawScore } ?: baseEval
        }

        val canShiftAnchor = !hasLockedPhysicalProp &&
            deadZoneMode == DeadZoneTriageMode.NORMAL &&
            affordanceKind in setOf(AffordanceKind.FREE_STANDING, AffordanceKind.FLORAL_GARDEN)

        val rescuedFromClutter = canShiftAnchor &&
            max(baseEval.clutter, centerEval.clutter) >= CLUTTER_RESCUE_THRESHOLD &&
            bestEval.clutter <=
            max(baseEval.clutter, centerEval.clutter) - CLUTTER_IMPROVEMENT_DELTA &&
            abs(bestEval.cx - CENTER_CX) >= 0.10f

        val shiftedForScenicVista = canShiftAnchor &&
            isScenicScene &&
            centerVista >= SCENIC_CENTER_OPENNESS_MIN &&
            abs(bestEval.cx - CENTER_CX) >= 0.10f &&
            (abs(baseCx - CENTER_CX) < 0.09f || abs(bestEval.cx - baseCx) >= 0.05f)

        val recommendedCx = when {
            rescuedFromClutter || shiftedForScenicVista -> bestEval.cx
            canShiftAnchor && bestEval.rawScore >= baseEval.rawScore + 0.055f -> bestEval.cx
            else -> null
        }

        val finalCx = recommendedCx ?: baseCx
        val activeEval = if (recommendedCx != null) bestEval else baseEval
        val scorePct = (
            (0.60f + 0.48f * (activeEval.rawScore - 0.36f)).coerceIn(0.45f, 0.98f) *
                100f
            )
            .roundToInt()
        val isPleasing = scorePct >= 68 && activeEval.clutter < 0.64f

        val preferGazeRight = when {
            finalCx <= 0.44f -> true
            finalCx >= 0.56f -> false
            else -> null
        }

        val harmonyFilter = when {
            topSceneId == "mountain_scenic_view" || mountainStrength >= 0.55f ->
                if (meanWarmth > 0.05f) "tiger_gold_200" else "fuji_classic_jade"

            topSceneId == "garden_flowers" ->
                if (meanWarmth > 0.02f) "portra_velvet" else "fuji_classic_jade"

            topSceneId in setOf("cafe_table", "indoor_window") && meanWarmth > 0.03f ->
                "portra_velvet"

            else -> null
        }

        val (rule, badgeVi) = when {
            rescuedFromClutter ->
                AestheticHarmonyRule.HEAD_CLUTTER_RESCUED to
                    "Thuận mắt $scorePct% · Đã né rối đầu sang 1/3 thoáng"

            !isPleasing && activeEval.clutter >= 0.64f ->
                AestheticHarmonyRule.HEAD_CLUTTER_WARNING to
                    "Hậu cảnh rối vùng đầu · Xoay nhẹ tìm mảng thoáng"

            isScenicScene &&
                abs(finalCx - CENTER_CX) >= 0.09f &&
                centerVista >= SCENIC_CENTER_OPENNESS_MIN -> {
                val viewLabel = if (topSceneId == "cafe_table") "view quán" else "view núi"
                AestheticHarmonyRule.SCENIC_THIRDS_VIEW to
                    "Thuận mắt $scorePct% · Bố cục 1/3 mở 2/3 $viewLabel"
            }

            (topSceneId == "garden_flowers" || totalFloral >= 0.14f) &&
                activeEval.clutter < 0.42f ->
                AestheticHarmonyRule.FLORAL_CLEAN_POCKET to
                    "Thuận mắt $scorePct% · Hoa lá ôm khung thoáng mặt"

            topSceneId in setOf("cafe_table", "indoor_window") && scorePct >= 75 ->
                AestheticHarmonyRule.WINDOW_CAFE_BALANCE to
                    "Thuận mắt $scorePct% · Góc cafe thoáng có chiều sâu"

            else -> AestheticHarmonyRule.BALANCED_COMPOSITION to null
        }

        return AestheticHarmonyReport(
            harmonyScorePercent = scorePct,
            isPleasing = isPleasing,
            activeRule = rule,
            recommendedThirdCx = recommendedCx,
            preferGazeRight = preferGazeRight,
            headHaloClutter = activeEval.clutter,
            centerVistaOpenness = centerVista,
            floralFramingRatio = totalFloral,
            mountainVistaStrength = mountainStrength,
            recommendedHarmonyFilterId = harmonyFilter,
            coachingBadgeVi = if (deadZoneMode == DeadZoneTriageMode.NORMAL) badgeVi else null
        )
    }

    private fun computeMountainVistaStrength(
        width: Int,
        height: Int,
        skyMist: BooleanArray,
        foliage: BooleanArray,
        grad: FloatArray,
        luma: FloatArray
    ): Float {
        val topSky = measureRegionTrueRatio(width, height, 0.05f, 0.95f, 0.02f, 0.36f, skyMist)
        if (topSky < 0.22f) return 0f
        val bottomSky = measureRegionTrueRatio(width, height, 0.08f, 0.92f, 0.68f, 0.96f, skyMist)
        // Uniform gray/white walls have high skyMist at the bottom too; real vistas have ground
        if (bottomSky >= topSky - 0.16f) return 0f
        val midFoliage = measureRegionTrueRatio(width, height, 0.06f, 0.94f, 0.28f, 0.68f, foliage)
        if (midFoliage < 0.05f) return 0f
        val midRidgeMistOrPine =
            0.45f * measureRegionTrueRatio(width, height, 0.06f, 0.94f, 0.24f, 0.56f, skyMist) +
                0.75f * midFoliage
        // Reject urban buildings with dense sharp vertical edges across the mid-band
        val y0 = (height * 0.18f).toInt().coerceIn(1, height - 3)
        val y1 = (height * 0.54f).toInt().coerceIn(y0 + 2, height - 2)
        val x0 = (width * 0.12f).toInt().coerceIn(1, width - 3)
        val x1 = (width * 0.88f).toInt().coerceIn(x0 + 2, width - 2)
        var sharpVertCount = 0
        var total = 0
        for (y in y0..y1 step 2) {
            val row = y * width
            for (x in x0..x1 step 2) {
                val idx = row + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gx > 0.11f && gx > gy * 1.45f) {
                    sharpVertCount++
                }
                total++
            }
        }
        val sharpVertRatio = if (total > 0) sharpVertCount.toFloat() / total else 0f
        if (sharpVertRatio >= 0.12f) return 0f
        val smoothOpen = measureBandOpenness(
            width = width,
            height = height,
            x0Frac = 0.10f,
            x1Frac = 0.90f,
            y0Frac = 0.08f,
            y1Frac = 0.46f,
            skyMist = skyMist,
            grad = grad
        )
        return (
            0.40f * topSky + 0.35f * midRidgeMistOrPine + 0.25f * smoothOpen -
                1.2f * sharpVertRatio
            )
            .coerceIn(0f, 1f)
    }

    private fun measureHeadHaloClutter(
        width: Int,
        height: Int,
        cxFrac: Float,
        headTopY: Float,
        neckBotY: Float,
        luma: FloatArray,
        grad: FloatArray,
        foliage: BooleanArray,
        petal: BooleanArray
    ): Float {
        val x0 = ((cxFrac - HEAD_HALO_HALF_WIDTH) * width).toInt().coerceIn(1, width - 3)
        val x1 = ((cxFrac + HEAD_HALO_HALF_WIDTH) * width).toInt().coerceIn(x0 + 2, width - 2)
        val y0 = (headTopY * height).toInt().coerceIn(1, height - 3)
        val y1 = (neckBotY * height).toInt().coerceIn(y0 + 2, height - 2)

        var lumSum = 0f
        var gradSum = 0f
        var count = 0
        for (y in y0..y1) {
            val row = y * width
            for (x in x0..x1) {
                val idx = row + x
                lumSum += luma[idx]
                gradSum += grad[idx]
                count++
            }
        }
        if (count == 0) return 0f
        val meanLum = lumSum / count
        val meanGrad = gradSum / count

        var darkIntrusion = 0
        for (y in y0..y1) {
            val row = y * width
            for (x in x0..x1) {
                val idx = row + x
                val isSoftBotanical = (foliage[idx] || petal[idx]) && luma[idx] >= 0.13f
                if (!isSoftBotanical &&
                    luma[idx] < max(0.22f, meanLum - 0.15f) &&
                    grad[idx] > 0.11f
                ) {
                    darkIntrusion++
                }
            }
        }
        val darkRatio = darkIntrusion.toFloat() / count
        return (0.42f * min(1f, meanGrad * 2.1f) + 1.25f * min(1f, darkRatio * 3.2f))
            .coerceIn(0f, 1f)
    }

    private fun measureBandOpenness(
        width: Int,
        height: Int,
        x0Frac: Float,
        x1Frac: Float,
        y0Frac: Float,
        y1Frac: Float,
        skyMist: BooleanArray,
        grad: FloatArray
    ): Float {
        val x0 = (x0Frac * width).toInt().coerceIn(1, width - 3)
        val x1 = (x1Frac * width).toInt().coerceIn(x0 + 2, width - 2)
        val y0 = (y0Frac * height).toInt().coerceIn(1, height - 3)
        val y1 = (y1Frac * height).toInt().coerceIn(y0 + 2, height - 2)
        var skyCnt = 0
        var gradSum = 0f
        var total = 0
        for (y in y0..y1 step 2) {
            val row = y * width
            for (x in x0..x1 step 2) {
                val idx = row + x
                if (skyMist[idx]) skyCnt++
                gradSum += grad[idx]
                total++
            }
        }
        if (total == 0) return 0f
        val skyRatio = skyCnt.toFloat() / total
        val smoothRatio = (1f - (gradSum / total) * 1.95f).coerceIn(0f, 1f)
        return (0.56f * skyRatio + 0.44f * smoothRatio).coerceIn(0f, 1f)
    }

    private fun measureBotanicalRichness(
        width: Int,
        height: Int,
        x0Frac: Float,
        x1Frac: Float,
        y0Frac: Float,
        y1Frac: Float,
        petal: BooleanArray,
        foliage: BooleanArray
    ): Float {
        val petalRatio =
            measureRegionTrueRatio(width, height, x0Frac, x1Frac, y0Frac, y1Frac, petal)
        val foliageRatio =
            measureRegionTrueRatio(width, height, x0Frac, x1Frac, y0Frac, y1Frac, foliage)
        return (petalRatio + 0.35f * foliageRatio).coerceIn(0f, 1f)
    }

    private fun measureRegionTrueRatio(
        width: Int,
        height: Int,
        x0Frac: Float,
        x1Frac: Float,
        y0Frac: Float,
        y1Frac: Float,
        mask: BooleanArray
    ): Float {
        val x0 = (x0Frac * width).toInt().coerceIn(0, width - 2)
        val x1 = (x1Frac * width).toInt().coerceIn(x0 + 1, width - 1)
        val y0 = (y0Frac * height).toInt().coerceIn(0, height - 2)
        val y1 = (y1Frac * height).toInt().coerceIn(y0 + 1, height - 1)
        var hits = 0
        var total = 0
        for (y in y0..y1 step 2) {
            val row = y * width
            for (x in x0..x1 step 2) {
                if (mask[row + x]) hits++
                total++
            }
        }
        return if (total > 0) hits.toFloat() / total else 0f
    }
}
