package com.loctandev.tigriscam.ai

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Result of scanning a `224x224` upright frame for vertical structural props (utility poles,
 * lamp posts, tree trunks, columns) and background visual clutter.
 */
data class VerticalPropDetection(
    val propCx: Float? = null,
    val propScore: Float = 0f,
    val clutterScore: Float = 0f,
    val candidateCx: Float? = propCx
) {
    val isDetected: Boolean
        get() = propCx != null && propScore >= DETECTION_THRESHOLD

    companion object {
        const val DETECTION_THRESHOLD = 0.36f
        const val CANDIDATE_THRESHOLD = 0.25f
    }
}

/**
 * Pure-JVM structural affordance analyzer detecting prominent vertical poles / tree trunks /
 * pillars (`tree_pole_pillar`) and isotropic background clutter on `ARGB_8888` pixel arrays.
 */
object VerticalPropAnalyzer {
    private const val MIN_X_FRACTION = 0.12f
    private const val MAX_X_FRACTION = 0.88f
    private const val MIN_Y_FRACTION = 0.10f
    private const val MAX_Y_FRACTION = 0.90f
    private const val PROP_OFFSET_CX = 0.13f
    private const val SAFE_MIN_ANCHOR_CX = 0.28f
    private const val SAFE_MAX_ANCHOR_CX = 0.72f

    /** Extracts pixels from [bitmap] into [scratchPixels] and delegates to pure-JVM [analyzePixels]. */
    fun analyzeBitmap(
        bitmap: Bitmap,
        scratchPixels: IntArray = IntArray(bitmap.width * bitmap.height)
    ): VerticalPropDetection {
        val w = bitmap.width
        val h = bitmap.height
        if (w < 16 || h < 16) return VerticalPropDetection()
        val buf = if (scratchPixels.size >= w * h) scratchPixels else IntArray(w * h)
        bitmap.getPixels(buf, 0, w, 0, 0, w, h)
        return analyzePixels(buf, w, h)
    }

    /**
     * Scans `ARGB_8888` [argbPixels] (`width x height`) for a continuous vertical trunk/pole
     * structure (high vertical gradient excess + high row-span continuity across `y in 10%..90%`)
     * and computes overall scene clutter when no dominant structure stands out.
     */
    fun analyzePixels(argbPixels: IntArray, width: Int, height: Int): VerticalPropDetection {
        if (width < 16 || height < 16 || argbPixels.size < width * height) {
            return VerticalPropDetection()
        }

        val luma = FloatArray(width * height)
        val inv255 = 1f / 255f
        for (i in 0 until width * height) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        val xStart = (width * MIN_X_FRACTION).toInt().coerceIn(2, width - 3)
        val xEnd = (width * MAX_X_FRACTION).toInt().coerceIn(xStart + 1, width - 2)
        val yStart = (height * MIN_Y_FRACTION).toInt().coerceIn(2, height - 3)
        val yEnd = (height * MAX_Y_FRACTION).toInt().coerceIn(yStart + 1, height - 2)
        val ySpan = (yEnd - yStart).coerceAtLeast(1)

        val colStrength = FloatArray(width)
        val colContinuity = FloatArray(width)
        var totalIsoGrad = 0f
        var gradCount = 0

        for (x in xStart..xEnd) {
            var vertExcessSum = 0f
            var activeRows = 0
            for (y in yStart until yEnd) {
                val idx = y * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                totalIsoGrad += 0.5f * (gx + gy)
                gradCount++

                val vertExcess = (gx - 0.65f * gy).coerceAtLeast(0f)
                vertExcessSum += vertExcess
                if (gx >= 0.075f && gx > gy * 1.35f) {
                    activeRows++
                }
            }
            colStrength[x] = vertExcessSum / ySpan
            colContinuity[x] = activeRows.toFloat() / ySpan
        }

        val clutterScore = if (gradCount > 0) {
            (totalIsoGrad / gradCount).coerceIn(0f, 1f)
        } else {
            0f
        }

        // Multi-scale pole/trunk band:
        // - thinBand (half=2, 5px) catches distant thin utility poles (3-5px wide at 4-7m)
        // - wideBand (~5% width, 11px) merges left+right edges of closer poles & tree trunks
        val thinHalf = 2
        val wideHalf = max(3, (width * 0.025f).toInt())
        val bandScores = FloatArray(width)
        val bandMaxCont = FloatArray(width)
        var meanBandScore = 0f
        var bandCount = 0
        for (x in (xStart + wideHalf)..(xEnd - wideHalf)) {
            var thinSum = 0f
            var thinCont = 0f
            for (dx in -thinHalf..thinHalf) {
                thinSum += colStrength[x + dx]
                if (colContinuity[x + dx] > thinCont) {
                    thinCont = colContinuity[x + dx]
                }
            }
            var wideSum = 0f
            var wideCont = 0f
            for (dx in -wideHalf..wideHalf) {
                wideSum += colStrength[x + dx]
                if (colContinuity[x + dx] > wideCont) {
                    wideCont = colContinuity[x + dx]
                }
            }
            val thinAvg = thinSum / (2 * thinHalf + 1)
            val wideAvg = wideSum / (2 * wideHalf + 1)
            val thinScore = thinAvg * 3.8f * (0.38f + 0.62f * thinCont)
            val wideScore = wideAvg * 4.3f * (0.38f + 0.62f * wideCont)
            val score = max(thinScore, wideScore)
            bandScores[x] = score
            bandMaxCont[x] = max(thinCont, wideCont)
            meanBandScore += score
            bandCount++
        }
        val bgMean = if (bandCount > 0) meanBandScore / bandCount else 0f

        var bestX = -1
        var bestPeak = 0f
        for (x in (xStart + wideHalf)..(xEnd - wideHalf)) {
            val prominence = bandScores[x] - bgMean * 0.85f
            if (prominence > bestPeak && bandMaxCont[x] >= 0.32f) {
                bestPeak = prominence
                bestX = x
            }
        }

        if (bestX < 0) {
            return VerticalPropDetection(propCx = null, propScore = 0f, clutterScore = clutterScore)
        }

        val normalizedScore = (bestPeak * 2.15f).coerceIn(0f, 1f)
        val rawCx = (bestX.toFloat() / width.toFloat()).coerceIn(MIN_X_FRACTION, MAX_X_FRACTION)
        val propCx = if (normalizedScore >= VerticalPropDetection.DETECTION_THRESHOLD) {
            rawCx
        } else {
            null
        }
        val candidateCx = if (normalizedScore >= VerticalPropDetection.CANDIDATE_THRESHOLD) {
            rawCx
        } else {
            null
        }
        return VerticalPropDetection(
            propCx = propCx,
            propScore = normalizedScore,
            clutterScore = clutterScore,
            candidateCx = candidateCx
        )
    }

    /**
     * Snaps [baseAnchor] horizontally right next to a detected vertical prop [propCx] so the
     * subject leans naturally against the tree trunk or street pole without leaving safe bounds.
     */
    fun snapAnchorNextToProp(baseAnchor: NormalizedAnchor, propCx: Float): NormalizedAnchor {
        val snappedCx = if (propCx <= 0.50f) {
            (propCx + PROP_OFFSET_CX).coerceIn(SAFE_MIN_ANCHOR_CX, SAFE_MAX_ANCHOR_CX)
        } else {
            (propCx - PROP_OFFSET_CX).coerceIn(SAFE_MIN_ANCHOR_CX, SAFE_MAX_ANCHOR_CX)
        }
        return baseAnchor.copy(cx = snappedCx)
    }

    /**
     * Determines whether a directional pole/tree pose silhouette should be horizontally mirrored
     * so the leaning shoulder faces [propCx].
     *
     * - `her_tree_pole_lean.png` natively has the pole on the LEFT (`propCx < anchorCx`).
     * - `him_tree_pole_lean.png` natively has the pole on the RIGHT (`propCx > anchorCx`).
     */
    fun shouldMirrorPoseForProp(poseId: String?, propCx: Float?, anchorCx: Float): Boolean {
        if (poseId == null || propCx == null) return false
        return when (poseId) {
            "her_tree_pole_lean",
            "her_doorway_peek_lean",
            "her_motorbike_hip_lean" -> propCx > anchorCx

            "him_tree_pole_lean",
            "him_wall_depth_lean",
            "him_doorway_frame_lean",
            "him_motorbike_sit_cool" ->
                propCx < anchorCx

            else -> false
        }
    }

    /**
     * Promotes vertical-prop poses (`her_tree_pole_lean` / `him_tree_pole_lean`) to the front of
     * [currentTopPoseIds] when standing at full-body / wide framing (`zoomRatio <= 1.35f`) and a
     * tree trunk or street pole is present.
     */
    fun boostVerticalPropPoses(
        currentTopPoseIds: List<String>,
        subjectGroupCode: Int,
        zoomRatio: Float
    ): List<String> {
        if (zoomRatio > 1.35f) return currentTopPoseIds
        val primaryPropPose = when (subjectGroupCode) {
            1 -> "him_tree_pole_lean"
            2 -> "duo_lean_shoulder"
            3 -> "crew_three_standing"
            else -> "her_tree_pole_lean"
        }
        val merged = buildList {
            add(primaryPropPose)
            for (id in currentTopPoseIds) {
                if (id != primaryPropPose) add(id)
            }
        }
        return merged.take(min(3, merged.size))
    }
}
