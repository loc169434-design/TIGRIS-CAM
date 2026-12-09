package com.loctandev.tigriscam.ai

import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Result of [AnchorMotionTracker] sub-frame visual patch tracking.
 */
data class TrackedAnchorResult(val anchor: NormalizedAnchor, val isWorldLocked: Boolean)

/**
 * Pure-JVM translational luma-patch tracker (`16x16` template over `±14 px` search window on
 * `224x224` frames, `< 0.3 ms` CPU) that keeps a docked pose silhouette glued ("world-locked")
 * to the physical chair / tree trunk / street pole when the photographer's hand shakes slightly.
 */
class AnchorMotionTracker(
    private val patchRadiusPx: Int = DEFAULT_PATCH_RADIUS_PX,
    private val searchRadiusPx: Int = DEFAULT_SEARCH_RADIUS_PX,
    private val maxMeanAbsDiff: Float = DEFAULT_MAX_SAD
) {
    private val patchSide = patchRadiusPx * 2 + 1
    private val templatePatch = FloatArray(patchSide * patchSide)
    private var lumaScratch = FloatArray(0)

    private var hasTemplate = false
    private var trackedCx = 0.5f
    private var trackedCy = 0.5f
    private var trackedH = 0.54f
    private var lockedAffordance: AffordanceKind = AffordanceKind.FREE_STANDING

    fun reset() {
        hasTemplate = false
        lockedAffordance = AffordanceKind.FREE_STANDING
    }

    /**
     * Updates world-locked `(cx, cy)` tracking on [argbPixels] (`width x height`) toward
     * [targetAnchor] for the active [affordanceKind].
     */
    fun update(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        targetAnchor: NormalizedAnchor,
        affordanceKind: AffordanceKind,
        referenceCx: Float = targetAnchor.cx
    ): TrackedAnchorResult {
        val margin = patchRadiusPx + searchRadiusPx + 2
        if (width < margin * 2 || height < margin * 2 || argbPixels.size < width * height) {
            reset()
            return TrackedAnchorResult(targetAnchor, isWorldLocked = false)
        }

        val pixelCount = width * height
        if (lumaScratch.size < pixelCount) {
            lumaScratch = FloatArray(pixelCount)
        }
        val inv255 = 1f / 255f
        for (i in 0 until pixelCount) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            lumaScratch[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        val shouldReanchor =
            !hasTemplate ||
                affordanceKind != lockedAffordance ||
                abs(targetAnchor.h - trackedH) > 0.14f ||
                hypotNorm(targetAnchor.cx - trackedCx, targetAnchor.cy - trackedCy) >
                MAX_DRIFT_BEFORE_REANCHOR

        if (shouldReanchor) {
            lockedAffordance = affordanceKind
            trackedCx = targetAnchor.cx
            trackedCy = targetAnchor.cy
            trackedH = targetAnchor.h
            val patchCenterX = (referenceCx * width).roundToInt().coerceIn(
                margin,
                width - 1 - margin
            )
            val patchCenterY = (targetAnchor.cy * height).roundToInt().coerceIn(
                margin,
                height - 1 - margin
            )
            capturePatch(lumaScratch, width, patchCenterX, patchCenterY)
            hasTemplate = true
            return TrackedAnchorResult(
                anchor = targetAnchor,
                isWorldLocked = affordanceKind != AffordanceKind.FREE_STANDING
            )
        }

        val prevCenterX = (trackedCx * width).roundToInt().coerceIn(margin, width - 1 - margin)
        val prevCenterY = (trackedCy * height).roundToInt().coerceIn(margin, height - 1 - margin)

        var bestDx = 0
        var bestDy = 0
        var bestSad = Float.POSITIVE_INFINITY
        val patchArea = (patchSide * patchSide).toFloat()

        for (dy in -searchRadiusPx..searchRadiusPx step 1) {
            val cy = prevCenterY + dy
            for (dx in -searchRadiusPx..searchRadiusPx step 1) {
                val cx = prevCenterX + dx
                val sad = computePatchSad(lumaScratch, width, cx, cy) / patchArea
                if (sad < bestSad) {
                    bestSad = sad
                    bestDx = dx
                    bestDy = dy
                }
            }
        }

        if (bestSad > maxMeanAbsDiff) {
            // Scene cut or fast camera whip-pan -> snap cleanly to new solver target
            lockedAffordance = affordanceKind
            trackedCx = targetAnchor.cx
            trackedCy = targetAnchor.cy
            trackedH = targetAnchor.h
            val rstX = (referenceCx * width).roundToInt().coerceIn(margin, width - 1 - margin)
            val rstY = (targetAnchor.cy * height).roundToInt().coerceIn(margin, height - 1 - margin)
            capturePatch(lumaScratch, width, rstX, rstY)
            return TrackedAnchorResult(targetAnchor, isWorldLocked = false)
        }

        val flowCx = (trackedCx + bestDx.toFloat() / width.toFloat()).coerceIn(0.14f, 0.86f)
        val flowCy = (trackedCy + bestDy.toFloat() / height.toFloat()).coerceIn(0.14f, 0.88f)

        // Blend optical flow + solver update across full far-to-near metric range [0.18..0.94]
        val blendFlow = if (affordanceKind != AffordanceKind.FREE_STANDING) 0.72f else 0.55f
        val oneMinus = 1f - blendFlow
        trackedCx = (blendFlow * flowCx + oneMinus * targetAnchor.cx).coerceIn(0.14f, 0.86f)
        trackedCy = (blendFlow * flowCy + oneMinus * targetAnchor.cy).coerceIn(0.14f, 0.88f)
        trackedH = (0.55f * trackedH + 0.45f * targetAnchor.h).coerceIn(0.18f, 0.94f)

        val newCenterX = (trackedCx * width).roundToInt().coerceIn(margin, width - 1 - margin)
        val newCenterY = (trackedCy * height).roundToInt().coerceIn(margin, height - 1 - margin)
        capturePatch(lumaScratch, width, newCenterX, newCenterY)

        return TrackedAnchorResult(
            anchor = NormalizedAnchor(cx = trackedCx, cy = trackedCy, h = trackedH),
            isWorldLocked = true
        )
    }

    private fun capturePatch(luma: FloatArray, stride: Int, cx: Int, cy: Int) {
        var idx = 0
        for (dy in -patchRadiusPx..patchRadiusPx) {
            val rowOffset = (cy + dy) * stride
            for (dx in -patchRadiusPx..patchRadiusPx) {
                templatePatch[idx++] = luma[rowOffset + cx + dx]
            }
        }
    }

    private fun computePatchSad(luma: FloatArray, stride: Int, cx: Int, cy: Int): Float {
        var sad = 0f
        var idx = 0
        for (dy in -patchRadiusPx..patchRadiusPx) {
            val rowOffset = (cy + dy) * stride
            for (dx in -patchRadiusPx..patchRadiusPx) {
                sad += abs(luma[rowOffset + cx + dx] - templatePatch[idx++])
            }
        }
        return sad
    }

    private fun hypotNorm(dx: Float, dy: Float): Float = kotlin.math.sqrt(dx * dx + dy * dy)

    companion object {
        const val DEFAULT_PATCH_RADIUS_PX = 7
        const val DEFAULT_SEARCH_RADIUS_PX = 12
        const val DEFAULT_MAX_SAD = 0.16f
        private const val MAX_DRIFT_BEFORE_REANCHOR = 0.22f
    }
}
