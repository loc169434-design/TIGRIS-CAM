package com.loctandev.tigriscam.ai

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * High-level real-world lighting and exposure diagnosis for outdoor & TikTok check-in scenes.
 */
enum class LightingCondition {
    BALANCED,
    HARSH_SUN_GLARE,
    HARSH_BACKLIGHT,
    OVEREXPOSED_WASHOUT,
    GOLDEN_HOUR_GLOW,
    LOW_LIGHT_NEON
}

/**
 * Dominant key-light or sun direction across the upright camera frame.
 */
enum class LightDirection {
    NONE,
    FROM_LEFT,
    FROM_RIGHT,
    FROM_TOP_BACK
}

/**
 * Per-frame lighting, glare, backlight, and color-warmth telemetry produced by
 * [SceneLightingAnalyzer].
 */
data class SceneLightingReport(
    val condition: LightingCondition = LightingCondition.BALANCED,
    val lightDirection: LightDirection = LightDirection.NONE,
    val meanLuma: Float = 0.5f,
    val subjectLuma: Float = 0.5f,
    val backgroundLuma: Float = 0.5f,
    val highlightClipRatio: Float = 0f,
    val glareScore: Float = 0f,
    val warmthScore: Float = 0f,
    val recommendedEv: Float = 0f,
    val isSubjectUnderexposed: Boolean = false,
    val glareHotspotX: Float? = null,
    val coachingBadgeVi: String? = null
)

/**
 * Pure-JVM lighting, sun-glare, harsh-backlight, golden-hour, and key-light direction analyzer
 * operating in `< 0.35ms` on `224x224` `ARGB_8888` pixel buffers.
 */
object SceneLightingAnalyzer {
    private const val HIGHLIGHT_CLIP_LUMA = 0.89f
    private const val OVEREXPOSED_MEAN_LUMA = 0.78f
    private const val OVEREXPOSED_CLIP_RATIO = 0.34f
    private const val LOW_LIGHT_MEAN_LUMA = 0.24f
    private const val BACKLIGHT_BG_MIN_LUMA = 0.66f
    private const val BACKLIGHT_PERSON_MAX_LUMA = 0.37f
    private const val BACKLIGHT_EMPTY_CENTER_MAX_LUMA = 0.26f
    private const val BACKLIGHT_MIN_CONTRAST_GAP = 0.29f
    private const val GLARE_TOP_MIN_LUMA = 0.71f
    private const val GLARE_SECTOR_CLIP_MIN = 0.15f
    private const val GOLDEN_HOUR_MIN_WARMTH = 0.095f
    private const val SIDE_LIGHT_DELTA_MIN = 0.095f

    private val UPPER_BODY_LANDMARK_INDICES = intArrayOf(0, 2, 5, 11, 12)

    fun analyzeBitmap(
        bitmap: Bitmap,
        scratchPixels: IntArray = IntArray(bitmap.width * bitmap.height),
        poseLandmarks: List<List<PoseLandmarkPoint>> = emptyList()
    ): SceneLightingReport {
        val w = bitmap.width
        val h = bitmap.height
        if (w < 16 || h < 16) return SceneLightingReport()
        val buf = if (scratchPixels.size >= w * h) scratchPixels else IntArray(w * h)
        bitmap.getPixels(buf, 0, w, 0, 0, w, h)
        return analyzePixels(
            argbPixels = buf,
            width = w,
            height = h,
            poseLandmarks = poseLandmarks
        )
    }

    fun analyzePixels(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        poseLandmarks: List<List<PoseLandmarkPoint>> = emptyList()
    ): SceneLightingReport {
        if (width < 16 || height < 16 || argbPixels.size < width * height) {
            return SceneLightingReport()
        }

        val step = if (width >= 128) 2 else 1
        val inv255 = 1f / 255f

        var totalLuma = 0f
        var totalWarmth = 0f
        var totalSamples = 0
        var totalClipped = 0

        var topLumaSum = 0f
        var topSamples = 0
        var topClipped = 0

        var bottomLumaSum = 0f
        var bottomSamples = 0

        var leftLumaSum = 0f
        var leftSamples = 0
        var rightLumaSum = 0f
        var rightSamples = 0

        var centerFgSum = 0f
        var centerFgSamples = 0

        // 3 upper horizontal sectors (top-left, top-center, top-right) for sun-glare hotspot X
        val sectorClip = IntArray(3)
        val sectorCount = IntArray(3)
        val sectorLuma = FloatArray(3)

        val topLimitY = (height * 0.36f).toInt()
        val leftLimitX = (width * 0.34f).toInt()
        val rightStartX = (width * 0.66f).toInt()
        val centerMinX = (width * 0.32f).toInt()
        val centerMaxX = (width * 0.68f).toInt()
        val centerMinY = (height * 0.32f).toInt()
        val centerMaxY = (height * 0.78f).toInt()

        var y = 0
        while (y < height) {
            val rowOffset = y * width
            val isTop = y < topLimitY
            val isBottomHalf = y >= height / 2
            val inCenterY = y in centerMinY..centerMaxY
            var x = 0
            while (x < width) {
                val px = argbPixels[rowOffset + x]
                val r = ((px ushr 16) and 0xFF) * inv255
                val g = ((px ushr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                val clipped = luma >= HIGHLIGHT_CLIP_LUMA

                totalLuma += luma
                totalWarmth += (r - b)
                totalSamples++
                if (clipped) totalClipped++

                if (isTop) {
                    topLumaSum += luma
                    topSamples++
                    if (clipped) topClipped++
                    val sIdx = when {
                        x < leftLimitX -> 0
                        x >= rightStartX -> 2
                        else -> 1
                    }
                    sectorCount[sIdx]++
                    sectorLuma[sIdx] += luma
                    if (clipped) sectorClip[sIdx]++
                }
                if (isBottomHalf) {
                    bottomLumaSum += luma
                    bottomSamples++
                }
                if (x < leftLimitX) {
                    leftLumaSum += luma
                    leftSamples++
                } else if (x >= rightStartX) {
                    rightLumaSum += luma
                    rightSamples++
                }
                if (inCenterY && x in centerMinX..centerMaxX) {
                    centerFgSum += luma
                    centerFgSamples++
                }
                x += step
            }
            y += step
        }

        val meanLuma = if (totalSamples > 0) totalLuma / totalSamples else 0.5f
        val warmthScore = if (totalSamples > 0) totalWarmth / totalSamples else 0f
        val highlightClipRatio =
            if (totalSamples > 0) totalClipped.toFloat() / totalSamples else 0f
        val topMeanLuma = if (topSamples > 0) topLumaSum / topSamples else meanLuma
        val topClipRatio = if (topSamples > 0) topClipped.toFloat() / topSamples else 0f
        val bottomMeanLuma = if (bottomSamples > 0) bottomLumaSum / bottomSamples else meanLuma
        val leftMeanLuma = if (leftSamples > 0) leftLumaSum / leftSamples else meanLuma
        val rightMeanLuma = if (rightSamples > 0) rightLumaSum / rightSamples else meanLuma
        val centerFgLuma = if (centerFgSamples > 0) centerFgSum / centerFgSamples else meanLuma

        // Find strongest upper glare hotspot sector
        var bestSector = 1
        var maxSectorClipRatio = 0f
        var maxSectorLuma = 0f
        for (s in 0..2) {
            if (sectorCount[s] > 0) {
                val cRatio = sectorClip[s].toFloat() / sectorCount[s]
                val sMean = sectorLuma[s] / sectorCount[s]
                if (cRatio > maxSectorClipRatio ||
                    (cRatio == maxSectorClipRatio && sMean > maxSectorLuma)
                ) {
                    maxSectorClipRatio = cRatio
                    maxSectorLuma = sMean
                    bestSector = s
                }
            }
        }
        val hotspotCenters = floatArrayOf(0.18f, 0.50f, 0.82f)

        // Sample actual detected person face/upper-torso luma when present
        val personUpperLuma = samplePrimaryPersonUpperLuma(
            argbPixels = argbPixels,
            width = width,
            height = height,
            poseLandmarks = poseLandmarks
        )
        val hasPerson = personUpperLuma != null
        val subjectLuma = personUpperLuma ?: centerFgLuma
        val backgroundLuma = max(topMeanLuma, max(leftMeanLuma, rightMeanLuma))

        val lightDirection = when {
            leftMeanLuma - rightMeanLuma >= SIDE_LIGHT_DELTA_MIN -> LightDirection.FROM_LEFT
            rightMeanLuma - leftMeanLuma >= SIDE_LIGHT_DELTA_MIN -> LightDirection.FROM_RIGHT
            topMeanLuma - bottomMeanLuma >= 0.16f -> LightDirection.FROM_TOP_BACK
            else -> LightDirection.NONE
        }

        val glareScore = (
            maxSectorClipRatio * 0.65f +
                ((maxSectorLuma - 0.60f).coerceAtLeast(0f) / 0.40f) * 0.35f
            ).coerceIn(0f, 1f)

        // 1. Entire frame blown out / washed out midday overexposure
        if (meanLuma >= OVEREXPOSED_MEAN_LUMA ||
            (highlightClipRatio >= OVEREXPOSED_CLIP_RATIO && bottomMeanLuma >= 0.66f)
        ) {
            return SceneLightingReport(
                condition = LightingCondition.OVEREXPOSED_WASHOUT,
                lightDirection = lightDirection,
                meanLuma = meanLuma,
                subjectLuma = subjectLuma,
                backgroundLuma = backgroundLuma,
                highlightClipRatio = highlightClipRatio,
                glareScore = glareScore,
                warmthScore = warmthScore,
                recommendedEv = -1.0f,
                isSubjectUnderexposed = false,
                glareHotspotX = hotspotCenters[bestSector],
                coachingBadgeVi = "Dư sáng gắt · AI hạ -1.0 EV giữ chi tiết"
            )
        }

        // 2. Harsh backlight: bright background/sky while subject face/torso is dark
        val contrastGap = backgroundLuma - subjectLuma
        val isBacklitPerson = hasPerson &&
            backgroundLuma >= BACKLIGHT_BG_MIN_LUMA &&
            subjectLuma <= BACKLIGHT_PERSON_MAX_LUMA &&
            contrastGap >= BACKLIGHT_MIN_CONTRAST_GAP
        val isBacklitSilhouetteScene = !hasPerson &&
            backgroundLuma >= 0.74f &&
            centerFgLuma <= BACKLIGHT_EMPTY_CENTER_MAX_LUMA &&
            (backgroundLuma - centerFgLuma) >= 0.38f

        if (isBacklitPerson || isBacklitSilhouetteScene) {
            return SceneLightingReport(
                condition = LightingCondition.HARSH_BACKLIGHT,
                lightDirection = LightDirection.FROM_TOP_BACK,
                meanLuma = meanLuma,
                subjectLuma = subjectLuma,
                backgroundLuma = backgroundLuma,
                highlightClipRatio = highlightClipRatio,
                glareScore = glareScore,
                warmthScore = warmthScore,
                recommendedEv = 0.7f,
                isSubjectUnderexposed = true,
                glareHotspotX = hotspotCenters[bestSector],
                coachingBadgeVi = "Ngược sáng tối mặt · AI bù +0.7 EV & màu ấm"
            )
        }

        // 3. Harsh sun glare / lens flare hotspot in sky or upper corner
        val isHarshGlare =
            (topMeanLuma >= GLARE_TOP_MIN_LUMA && topClipRatio >= 0.22f) ||
                (maxSectorClipRatio >= GLARE_SECTOR_CLIP_MIN && maxSectorLuma >= 0.80f)
        if (isHarshGlare && bottomMeanLuma < 0.66f) {
            val sideHint = when (bestSector) {
                0 -> "lệch phải 35°"
                2 -> "lệch trái 35°"
                else -> "lệch nắng 35°"
            }
            return SceneLightingReport(
                condition = LightingCondition.HARSH_SUN_GLARE,
                lightDirection = lightDirection,
                meanLuma = meanLuma,
                subjectLuma = subjectLuma,
                backgroundLuma = backgroundLuma,
                highlightClipRatio = highlightClipRatio,
                glareScore = glareScore,
                warmthScore = warmthScore,
                recommendedEv = -0.7f,
                isSubjectUnderexposed = false,
                glareHotspotX = hotspotCenters[bestSector],
                coachingBadgeVi = "Chói nắng gắt · Xoay $sideHint · AI -0.7 EV"
            )
        }

        // 4. Night / low-light neon street
        if (meanLuma <= LOW_LIGHT_MEAN_LUMA) {
            return SceneLightingReport(
                condition = LightingCondition.LOW_LIGHT_NEON,
                lightDirection = lightDirection,
                meanLuma = meanLuma,
                subjectLuma = subjectLuma,
                backgroundLuma = backgroundLuma,
                highlightClipRatio = highlightClipRatio,
                glareScore = glareScore,
                warmthScore = warmthScore,
                recommendedEv = 0.3f,
                isSubjectUnderexposed = subjectLuma < 0.18f,
                glareHotspotX = null,
                coachingBadgeVi = "Phố đêm / Thiếu sáng · Giữ chắc máy · Film 800T"
            )
        }

        // 5. Golden-hour sunset / warm afternoon glow (TikTok aesthetic favorite)
        if (warmthScore >= GOLDEN_HOUR_MIN_WARMTH && meanLuma in 0.25f..0.76f) {
            val dirHint = when (lightDirection) {
                LightDirection.FROM_LEFT -> "Nắng vàng bên trái · Đón ven sáng chuẩn"
                LightDirection.FROM_RIGHT -> "Nắng vàng bên phải · Đón ven sáng chuẩn"
                else -> "Nắng vàng chiều đẹp · Tone Tiger Gold"
            }
            return SceneLightingReport(
                condition = LightingCondition.GOLDEN_HOUR_GLOW,
                lightDirection = lightDirection,
                meanLuma = meanLuma,
                subjectLuma = subjectLuma,
                backgroundLuma = backgroundLuma,
                highlightClipRatio = highlightClipRatio,
                glareScore = glareScore,
                warmthScore = warmthScore,
                recommendedEv = 0.0f,
                isSubjectUnderexposed = false,
                glareHotspotX = null,
                coachingBadgeVi = dirHint
            )
        }

        // 6. Balanced daylight / indoor window side-light
        val sideWindowTip = when (lightDirection) {
            LightDirection.FROM_LEFT -> "Sáng đẹp từ bên trái · Hướng mặt đón sáng"
            LightDirection.FROM_RIGHT -> "Sáng đẹp từ bên phải · Hướng mặt đón sáng"
            else -> null
        }
        return SceneLightingReport(
            condition = LightingCondition.BALANCED,
            lightDirection = lightDirection,
            meanLuma = meanLuma,
            subjectLuma = subjectLuma,
            backgroundLuma = backgroundLuma,
            highlightClipRatio = highlightClipRatio,
            glareScore = glareScore,
            warmthScore = warmthScore,
            recommendedEv = 0.0f,
            isSubjectUnderexposed = false,
            glareHotspotX = null,
            coachingBadgeVi = sideWindowTip
        )
    }

    /**
     * Adjusts pose horizontal mirroring so directional portraits face toward flattering side
     * window / golden-hour key light whenever no physical pole/vehicle locks the lean direction.
     */
    fun shouldMirrorPoseForKeyLight(poseId: String?, lightDirection: LightDirection): Boolean? {
        if (poseId == null) return null
        if (lightDirection != LightDirection.FROM_LEFT &&
            lightDirection != LightDirection.FROM_RIGHT
        ) {
            return null
        }
        val lightOnLeft = lightDirection == LightDirection.FROM_LEFT
        return when (poseId) {
            // Poses natively facing slightly LEFT (unmirrored faces left key light)
            "her_portrait_side_glow",
            "her_window_daydream",
            "her_cafe_chin_rest",
            "her_look_back" -> !lightOnLeft

            // Poses natively facing slightly RIGHT (mirror when key light is on left)
            "him_portrait_three_quarter",
            "her_beach_hat_breeze",
            "her_reading_book_cafe" -> lightOnLeft

            else -> null
        }
    }

    private fun samplePrimaryPersonUpperLuma(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        poseLandmarks: List<List<PoseLandmarkPoint>>
    ): Float? {
        val primary = poseLandmarks.firstOrNull { it.size >= 13 } ?: return null
        val inv255 = 1f / 255f
        var sum = 0f
        var count = 0
        val patchRadius = max(2, width / 28)

        for (idx in UPPER_BODY_LANDMARK_INDICES) {
            val pt = primary.getOrNull(idx) ?: continue
            if (pt.visibility < 0.35f) continue
            val cx = (pt.x * width).toInt().coerceIn(0, width - 1)
            val cy = (pt.y * height).toInt().coerceIn(0, height - 1)
            val x0 = max(0, cx - patchRadius)
            val x1 = min(width - 1, cx + patchRadius)
            val y0 = max(0, cy - patchRadius)
            val y1 = min(height - 1, cy + patchRadius)
            for (py in y0..y1 step 2) {
                val row = py * width
                for (px in x0..x1 step 2) {
                    val c = argbPixels[row + px]
                    val r = ((c ushr 16) and 0xFF) * inv255
                    val g = ((c ushr 8) and 0xFF) * inv255
                    val b = (c and 0xFF) * inv255
                    sum += 0.299f * r + 0.587f * g + 0.114f * b
                    count++
                }
            }
        }
        return if (count >= 4) sum / count else null
    }
}
