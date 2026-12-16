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
    val candidateCx: Float? = propCx,
    val propBaseY: Float = 0.90f,
    val propWidthFraction: Float = 0.045f,
    val groundLineY: Float = 0.91f,
    val hasFloralCluster: Boolean = false,
    val floralCx: Float? = null,
    val floralCy: Float? = null,
    val hasCrosswalkStripes: Boolean = false,
    val stairRiserCount: Int = 0,
    val hasForegroundDoorwayPortal: Boolean = false,
    val portalLeftJambX: Float? = null,
    val portalRightJambX: Float? = null,
    val hasFullLengthMirrorFrame: Boolean = false,
    val mirrorTopY: Float? = null,
    val mirrorBottomY: Float? = null,
    val reflectedPlantTopY: Float? = null,
    val reflectedPlantFootY: Float? = null,
    val hasForegroundTreeTrunk: Boolean = false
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
    private const val MIRROR_VIEW_ASPECT = 0.68f
    private const val MIRROR_HEIGHT_TO_WIDTH = 2.00f / 0.62f
    private const val MIN_X_FRACTION = 0.05f
    private const val MAX_X_FRACTION = 0.95f
    private const val MIN_Y_FRACTION = 0.08f
    private const val MAX_Y_FRACTION = 0.95f
    private const val PROP_OFFSET_CX = 0.10f
    private const val SAFE_MIN_ANCHOR_CX = 0.20f
    private const val SAFE_MAX_ANCHOR_CX = 0.80f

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
        val chroma = FloatArray(width * height)
        val inv255 = 1f / 255f
        var blossomCount = 0
        var blueBlossomCount = 0
        var foliageCount = 0
        var blossomXSum = 0f
        var blossomYSum = 0f
        val minBlueBlossomRow = (height * 0.26f).toInt()
        for (i in 0 until width * height) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
            val ch = max(r, max(g, b)) - min(r, min(g, b))
            chroma[i] = ch
            val rowIdx = i / width
            // Detect magenta/pink/coral blossoms + lower-garden hydrangea blue/lavender blossoms
            if (r >= 0.44f && r > g * 1.28f && (r - g) >= 0.14f && b >= g * 0.72f) {
                blossomCount++
                blossomXSum += (i % width).toFloat() / width.toFloat()
                blossomYSum += rowIdx.toFloat() / height.toFloat()
            } else if (
                rowIdx >= minBlueBlossomRow &&
                b >= 0.42f &&
                b > g * 1.05f &&
                (b - g) >= 0.035f &&
                ch >= 0.10f
            ) {
                blueBlossomCount++
                blossomXSum += (i % width).toFloat() / width.toFloat()
                blossomYSum += rowIdx.toFloat() / height.toFloat()
            } else if (g >= 0.24f && g > r * 1.08f && g > b * 1.15f) {
                foliageCount++
            }
        }
        val totalPx = (width * height).coerceAtLeast(1)
        val pinkRatio = blossomCount.toFloat() / totalPx
        val totalBlossomCount = blossomCount + blueBlossomCount
        val totalBlossomRatio = totalBlossomCount.toFloat() / totalPx
        val foliageRatio = foliageCount.toFloat() / totalPx
        val hasFloralCluster =
            (pinkRatio >= 0.038f && foliageRatio >= 0.035f) ||
                (totalBlossomRatio >= 0.022f && foliageRatio >= 0.16f)
        val floralCx = if (hasFloralCluster && totalBlossomCount > 0) {
            (blossomXSum / totalBlossomCount).coerceIn(MIN_X_FRACTION, MAX_X_FRACTION)
        } else {
            null
        }
        val floralCy = if (hasFloralCluster && totalBlossomCount > 0) {
            (blossomYSum / totalBlossomCount).coerceIn(0.10f, 0.95f)
        } else {
            null
        }
        val hasCrosswalkStripes = detectLowerZebraCrosswalk(luma, chroma, width, height)
        val stairRiserCount = if (foliageRatio >= 0.155f) {
            0
        } else {
            estimateStairRiserCount(luma, chroma, width, height)
        }
        val groundLineY = estimateLowerGroundLineY(luma, width, height)

        val xStart = (width * MIN_X_FRACTION).toInt().coerceIn(2, width - 3)
        val xEnd = (width * MAX_X_FRACTION).toInt().coerceIn(xStart + 1, width - 2)
        val yStart = (height * MIN_Y_FRACTION).toInt().coerceIn(2, height - 3)
        val yEnd = (height * MAX_Y_FRACTION).toInt().coerceIn(yStart + 1, height - 2)
        val ySpan = (yEnd - yStart).coerceAtLeast(1)

        val colStrength = FloatArray(width)
        val colContinuity = FloatArray(width)
        val colUpperContinuity = FloatArray(width)
        val colLowerContinuity = FloatArray(width)
        val colSidewalkContinuity = FloatArray(width)
        val upperEndY = (height * 0.46f).toInt().coerceIn(yStart + 1, yEnd)
        val upperSpan = (upperEndY - yStart).coerceAtLeast(1)
        val lowerStartY = (height * 0.50f).toInt().coerceIn(yStart, yEnd - 1)
        val lowerSpan = (yEnd - lowerStartY).coerceAtLeast(1)
        val sidewalkStartY = (height * 0.82f).toInt().coerceIn(lowerStartY, yEnd - 1)
        val sidewalkSpan = (yEnd - sidewalkStartY).coerceAtLeast(1)
        var totalIsoGrad = 0f
        var gradCount = 0

        for (x in xStart..xEnd) {
            var vertExcessSum = 0f
            var activeRows = 0
            var upperActiveRows = 0
            var lowerActiveRows = 0
            var sidewalkActiveRows = 0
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
                    if (y < upperEndY) {
                        upperActiveRows++
                    }
                    if (y >= lowerStartY) {
                        lowerActiveRows++
                    }
                    if (y >= sidewalkStartY) {
                        sidewalkActiveRows++
                    }
                }
            }
            colStrength[x] = vertExcessSum / ySpan
            colContinuity[x] = activeRows.toFloat() / ySpan
            colUpperContinuity[x] = upperActiveRows.toFloat() / upperSpan
            colLowerContinuity[x] = lowerActiveRows.toFloat() / lowerSpan
            colSidewalkContinuity[x] = sidewalkActiveRows.toFloat() / sidewalkSpan
        }

        val portalJambs = detectForegroundDoorwayPortal(
            argbPixels = argbPixels,
            luma = luma,
            colStrength = colStrength,
            colContinuity = colContinuity,
            colUpperContinuity = colUpperContinuity,
            colLowerContinuity = colLowerContinuity,
            width = width,
            height = height
        )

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
        val bandLowerCont = FloatArray(width)
        val bandSidewalkCont = FloatArray(width)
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
            var lowerCont = 0f
            var swCont = 0f
            for (dx in -wideHalf..wideHalf) {
                wideSum += colStrength[x + dx]
                if (colContinuity[x + dx] > wideCont) {
                    wideCont = colContinuity[x + dx]
                }
                if (colLowerContinuity[x + dx] > lowerCont) {
                    lowerCont = colLowerContinuity[x + dx]
                }
                if (colSidewalkContinuity[x + dx] > swCont) {
                    swCont = colSidewalkContinuity[x + dx]
                }
            }
            val thinAvg = thinSum / (2 * thinHalf + 1)
            val wideAvg = wideSum / (2 * wideHalf + 1)
            val effectiveCont = max(max(thinCont, wideCont), lowerCont * 0.92f)
            val thinScore = thinAvg * 3.8f * (0.38f + 0.62f * effectiveCont)
            val wideScore = wideAvg * 4.4f * (0.38f + 0.62f * effectiveCont)
            val score = max(thinScore, wideScore)
            bandScores[x] = score
            bandMaxCont[x] = effectiveCont
            bandLowerCont[x] = lowerCont
            bandSidewalkCont[x] = swCont
            meanBandScore += score
            bandCount++
        }
        val bgMean = if (bandCount > 0) meanBandScore / bandCount else 0f

        if (portalJambs != null) {
            val (leftJambNorm, rightJambNorm) = portalJambs
            return VerticalPropDetection(
                propCx = leftJambNorm,
                propScore = 0.78f,
                clutterScore = clutterScore,
                candidateCx = leftJambNorm,
                propBaseY = 0.95f,
                propWidthFraction = 0.055f,
                groundLineY = max(groundLineY, 0.93f),
                hasFloralCluster = hasFloralCluster,
                floralCx = floralCx,
                floralCy = floralCy,
                hasCrosswalkStripes = false,
                stairRiserCount = 0,
                hasForegroundDoorwayPortal = true,
                portalLeftJambX = leftJambNorm,
                portalRightJambX = rightJambNorm
            )
        }

        // Detect close-up wide foreground pillar / lamp-post / tree trunk (~1.5-2.5m away,
        // spanning 12%..28% of frame width) BEFORE mirror detection so a reflective glass cafe door
        // behind a foreground column never swallows the column into `isOutdoorNotMirror` (`propCx=null`).
        val closePillar = detectCloseWideForegroundColumn(
            luma = luma,
            colStrength = colStrength,
            colContinuity = colContinuity,
            colLowerContinuity = colLowerContinuity,
            width = width,
            height = height
        )
        if (closePillar != null) {
            val (pillarCx, pillarWidthFrac, pillarBaseY) = closePillar
            return VerticalPropDetection(
                propCx = pillarCx,
                propScore = 0.86f,
                clutterScore = clutterScore,
                candidateCx = pillarCx,
                propBaseY = pillarBaseY,
                propWidthFraction = pillarWidthFrac,
                groundLineY = max(groundLineY, pillarBaseY),
                hasFloralCluster = hasFloralCluster,
                floralCx = floralCx,
                floralCy = floralCy,
                hasCrosswalkStripes = false,
                stairRiserCount = 0,
                hasForegroundTreeTrunk = foliageRatio >= 0.14f
            )
        }

        val mirrorBounds = if (foliageRatio < 0.08f && !hasCrosswalkStripes) {
            detectFullLengthMirrorFrame(
                argbPixels = argbPixels,
                luma = luma,
                colStrength = colStrength,
                colContinuity = colContinuity,
                colUpperContinuity = colUpperContinuity,
                colLowerContinuity = colLowerContinuity,
                width = width,
                height = height
            )
        } else {
            null
        }
        if (mirrorBounds != null) {
            val reflectedPlant = scanReflectedMirrorPlantBounds(
                argbPixels = argbPixels,
                luma = luma,
                width = width,
                height = height,
                mirrorBounds = mirrorBounds
            )
            return VerticalPropDetection(
                propCx = null,
                propScore = 0f,
                clutterScore = clutterScore,
                candidateCx = null,
                groundLineY = max(groundLineY, 0.92f),
                hasFloralCluster = false,
                hasCrosswalkStripes = false,
                stairRiserCount = 0,
                portalLeftJambX = mirrorBounds.leftX,
                portalRightJambX = mirrorBounds.rightX,
                hasFullLengthMirrorFrame = true,
                mirrorTopY = mirrorBounds.topY,
                mirrorBottomY = mirrorBounds.bottomY,
                reflectedPlantTopY = reflectedPlant?.first,
                reflectedPlantFootY = reflectedPlant?.second
            )
        }

        var bestX = -1
        var bestPeak = 0f
        var bestRawProminence = 0f
        val minScanFrac = if (foliageRatio >= 0.11f) 0.12f else 0.18f
        val maxScanFrac = if (foliageRatio >= 0.11f) 0.88f else 0.82f
        val poleMinX = max(xStart + wideHalf, (width * minScanFrac).toInt())
        val poleMaxX = min(xEnd - wideHalf, (width * maxScanFrac).toInt())
        for (x in poleMinX..poleMaxX) {
            val rawProminence = bandScores[x] - bgMean * 0.78f
            // Foreground poles/trunks extend down onto the sidewalk (y = 0.82..0.95), whereas
            // 2nd-floor window shutters stop above the ground-floor awning!
            val groundWeight = 0.74f + 0.52f * bandSidewalkCont[x].coerceIn(0f, 1f)
            val weightedProminence = rawProminence * groundWeight
            if (weightedProminence > bestPeak &&
                rawProminence > 0f &&
                bandMaxCont[x] >= 0.31f &&
                bandLowerCont[x] >= 0.24f
            ) {
                bestPeak = weightedProminence
                bestRawProminence = rawProminence
                bestX = x
            }
        }

        val hasLeftParkTrunk =
            foliageRatio >= 0.11f &&
                isDarkTreeTrunkNextToWalkway(
                    luma = luma,
                    width = width,
                    height = height,
                    isLeftTrunk = true,
                    foliageRatio = foliageRatio
                )
        if (bestX < 0) {
            if (hasLeftParkTrunk) {
                return VerticalPropDetection(
                    propCx = 0.17f,
                    propScore = 0.52f,
                    clutterScore = clutterScore,
                    candidateCx = 0.17f,
                    propBaseY = 0.76f,
                    propWidthFraction = 0.075f,
                    groundLineY = groundLineY,
                    hasFloralCluster = hasFloralCluster,
                    floralCx = floralCx,
                    floralCy = floralCy,
                    hasCrosswalkStripes = false,
                    stairRiserCount = stairRiserCount,
                    hasForegroundTreeTrunk = true
                )
            }
            return VerticalPropDetection(
                propCx = null,
                propScore = 0f,
                clutterScore = clutterScore,
                groundLineY = groundLineY,
                hasFloralCluster = hasFloralCluster,
                floralCx = floralCx,
                floralCy = floralCy,
                hasCrosswalkStripes = hasCrosswalkStripes,
                stairRiserCount = stairRiserCount
            )
        }

        val (measuredBaseY, measuredWidthFrac, measuredCx) = measurePropBaseAndWidth(
            luma = luma,
            width = width,
            height = height,
            centerX = bestX,
            fallbackGroundY = groundLineY
        )

        val normalizedScore = (max(bestRawProminence, bestPeak) * 2.15f).coerceIn(0f, 1f)
        val rawCx = measuredCx.coerceIn(MIN_X_FRACTION, MAX_X_FRACTION)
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
        val useLeftParkTrunk = hasLeftParkTrunk && (propCx == null || normalizedScore < 0.46f)
        val effectivePropCx = if (useLeftParkTrunk) 0.17f else propCx
        val effectiveScore = if (useLeftParkTrunk) {
            max(normalizedScore, 0.52f)
        } else {
            normalizedScore
        }
        val effectiveWidth = if (useLeftParkTrunk) {
            0.075f
        } else {
            measuredWidthFrac
        }
        val effectiveBaseY = if (useLeftParkTrunk) {
            0.76f
        } else {
            measuredBaseY
        }
        val hasFreestandingPoleAboveRoadway =
            effectivePropCx != null &&
                effectiveScore >= VerticalPropDetection.DETECTION_THRESHOLD &&
                effectiveWidth <= 0.095f &&
                effectiveBaseY <= 0.88f &&
                isUniformRoadwayBelowBase(
                    luma = luma,
                    chroma = chroma,
                    width = width,
                    height = height,
                    baseYNorm = effectiveBaseY
                )
        val resolvedStairRiserCount = if (hasFreestandingPoleAboveRoadway) {
            0
        } else {
            stairRiserCount
        }
        return VerticalPropDetection(
            propCx = effectivePropCx,
            propScore = effectiveScore,
            clutterScore = clutterScore,
            candidateCx = if (useLeftParkTrunk) 0.17f else (candidateCx ?: effectivePropCx),
            propBaseY = effectiveBaseY,
            propWidthFraction = effectiveWidth,
            groundLineY = groundLineY,
            hasFloralCluster = hasFloralCluster,
            floralCx = floralCx,
            floralCy = floralCy,
            hasCrosswalkStripes = hasCrosswalkStripes && effectiveScore < 0.46f,
            stairRiserCount = resolvedStairRiserCount,
            hasForegroundTreeTrunk = useLeftParkTrunk || (hasLeftParkTrunk && rawCx <= 0.26f)
        )
    }

    private fun detectCloseWideForegroundColumn(
        luma: FloatArray,
        colStrength: FloatArray,
        colContinuity: FloatArray,
        colLowerContinuity: FloatArray,
        width: Int,
        height: Int
    ): Triple<Float, Float, Float>? {
        val minSpan = max(14, (width * 0.12f).toInt())
        val maxSpan = max(minSpan + 4, (width * 0.28f).toInt())
        val xMin = max(6, (width * 0.16f).toInt())
        val xMax = min(width - 7, (width * 0.84f).toInt())
        val y0 = (height * 0.58f).toInt().coerceIn(2, height - 6)
        val y1 = (height * 0.84f).toInt().coerceIn(y0 + 4, height - 3)
        val sampleRows = ((y1 - y0) / 2 + 1).coerceAtLeast(1)

        fun meanColLuma(c: Int): Float {
            val cc = c.coerceIn(1, width - 2)
            var sum = 0f
            for (y in y0..y1 step 2) {
                sum += luma[y * width + cc]
            }
            return sum / sampleRows
        }

        var bestPairScore = 0f
        var bestLeft = -1
        var bestRight = -1
        for (xL in xMin..(xMax - minSpan)) {
            if (colStrength[xL] < 0.085f ||
                colContinuity[xL] < 0.42f ||
                colLowerContinuity[xL] < 0.45f
            ) {
                continue
            }
            if (colStrength[xL] < colStrength[xL - 1] || colStrength[xL] < colStrength[xL + 1]) {
                continue
            }
            val rEnd = min(xMax, xL + maxSpan)
            for (xR in (xL + minSpan)..rEnd) {
                if (colStrength[xR] < 0.085f ||
                    colContinuity[xR] < 0.42f ||
                    colLowerContinuity[xR] < 0.45f
                ) {
                    continue
                }
                if (colStrength[xR] < colStrength[xR - 1] ||
                    colStrength[xR] < colStrength[xR + 1]
                ) {
                    continue
                }
                // Interior of a solid foreground column/trunk must not contain strong door-jamb edges
                var interiorPeaks = 0
                var interiorLumaSum = 0f
                var interiorCols = 0
                for (xi in (xL + 4)..(xR - 4) step 2) {
                    if (colStrength[xi] >= 0.095f && colContinuity[xi] >= 0.52f) {
                        interiorPeaks++
                    }
                    interiorLumaSum += meanColLuma(xi)
                    interiorCols++
                }
                if (interiorPeaks > 0 || interiorCols < 3) continue
                val interiorLuma = interiorLumaSum / interiorCols
                val outerLeftLuma = 0.5f * (meanColLuma(xL - 3) + meanColLuma(xL - 5))
                val outerRightLuma = 0.5f * (meanColLuma(xR + 3) + meanColLuma(xR + 5))
                // Foreground dark iron/wood/concrete column silhouetted against brighter backdrop on both sides
                if (interiorLuma > min(outerLeftLuma, outerRightLuma) - 0.10f) continue

                val pairScore =
                    (colStrength[xL] + colStrength[xR]) *
                        (colContinuity[xL] + colContinuity[xR])
                if (pairScore > bestPairScore) {
                    bestPairScore = pairScore
                    bestLeft = xL
                    bestRight = xR
                }
            }
        }
        if (bestLeft < 0 || bestRight < 0) return null
        val cxNorm = (0.5f * (bestLeft + bestRight) / width.toFloat()).coerceIn(0.20f, 0.80f)
        val widthNorm = ((bestRight - bestLeft).toFloat() / width.toFloat()).coerceIn(0.12f, 0.28f)
        return Triple(cxNorm, widthNorm, 0.94f)
    }

    private fun isDarkTreeTrunkNextToWalkway(
        luma: FloatArray,
        width: Int,
        height: Int,
        isLeftTrunk: Boolean,
        foliageRatio: Float = 0f
    ): Boolean {
        val y0 = (height * 0.20f).toInt().coerceIn(2, height - 6)
        val y1 = (height * 0.68f).toInt().coerceIn(y0 + 4, height - 3)
        val bx0 = ((if (isLeftTrunk) 0.02f else 0.80f) * width).toInt().coerceIn(1, width - 4)
        val bx1 = ((if (isLeftTrunk) 0.14f else 0.96f) * width).toInt().coerceIn(bx0 + 2, width - 2)
        var barkSum = 0f
        var barkCnt = 0
        for (y in y0..y1 step 2) {
            for (x in bx0..bx1 step 2) {
                barkSum += luma[y * width + x]
                barkCnt++
            }
        }
        val py0 = (height * 0.50f).toInt().coerceIn(2, height - 6)
        val py1 = (height * 0.85f).toInt().coerceIn(py0 + 4, height - 3)
        val px0 = ((if (isLeftTrunk) 0.26f else 0.46f) * width).toInt().coerceIn(1, width - 4)
        val px1 = ((if (isLeftTrunk) 0.54f else 0.74f) * width).toInt().coerceIn(px0 + 2, width - 2)
        var pathSum = 0f
        var pathCnt = 0
        for (y in py0..py1 step 2) {
            for (x in px0..px1 step 2) {
                pathSum += luma[y * width + x]
                pathCnt++
            }
        }
        if (barkCnt == 0 || pathCnt == 0) return false
        val barkLuma = barkSum / barkCnt
        val pathLuma = pathSum / pathCnt
        return (barkLuma <= 0.32f && (pathLuma - barkLuma) >= 0.18f) ||
            (foliageRatio >= 0.15f && barkLuma <= 0.45f && (pathLuma - barkLuma) >= 0.14f)
    }

    private fun estimateLowerGroundLineY(luma: FloatArray, width: Int, height: Int): Float {
        val y0 = (height * 0.76f).toInt().coerceIn(2, height - 4)
        val y1 = (height * 0.95f).toInt().coerceIn(y0 + 1, height - 2)
        val x0 = (width * 0.15f).toInt().coerceIn(2, width - 3)
        val x1 = (width * 0.85f).toInt().coerceIn(x0 + 1, width - 2)
        var bestRow = (height * 0.91f).toInt()
        var bestHorizScore = 0f
        for (y in y0..y1) {
            var hExcess = 0f
            for (x in x0..x1 step 2) {
                val idx = y * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gy > gx * 1.25f) {
                    hExcess += (gy - gx)
                }
            }
            if (hExcess > bestHorizScore) {
                bestHorizScore = hExcess
                bestRow = y
            }
        }
        return (bestRow.toFloat() / height.toFloat()).coerceIn(0.82f, 0.95f)
    }

    private fun detectForegroundDoorwayPortal(
        argbPixels: IntArray,
        luma: FloatArray,
        colStrength: FloatArray,
        colContinuity: FloatArray,
        colUpperContinuity: FloatArray,
        colLowerContinuity: FloatArray,
        width: Int,
        height: Int
    ): Pair<Float, Float>? {
        val leftX0 = (width * 0.12f).toInt().coerceIn(2, width - 6)
        val leftX1 = (width * 0.34f).toInt().coerceIn(leftX0 + 1, width - 5)
        val rightX0 = (width * 0.64f).toInt().coerceIn(leftX1 + 2, width - 4)
        val rightX1 = (width * 0.88f).toInt().coerceIn(rightX0 + 1, width - 3)

        var bestLeftX = -1
        var bestLeftScore = 0f
        for (x in leftX0..leftX1) {
            if (colContinuity[x] >= 0.42f &&
                colUpperContinuity[x] >= 0.36f &&
                colLowerContinuity[x] >= 0.38f &&
                colStrength[x] >= 0.048f
            ) {
                val score = colStrength[x] * colContinuity[x]
                if (score > bestLeftScore) {
                    bestLeftScore = score
                    bestLeftX = x
                }
            }
        }
        var bestRightX = -1
        var bestRightScore = 0f
        for (x in rightX0..rightX1) {
            if (colContinuity[x] >= 0.42f &&
                colUpperContinuity[x] >= 0.36f &&
                colLowerContinuity[x] >= 0.38f &&
                colStrength[x] >= 0.048f
            ) {
                val score = colStrength[x] * colContinuity[x]
                if (score > bestRightScore) {
                    bestRightScore = score
                    bestRightX = x
                }
            }
        }
        if (bestLeftX < 0 || bestRightX < 0) return null

        val portalSpanNorm = (bestRightX - bestLeftX).toFloat() / width.toFloat()
        if (portalSpanNorm !in 0.36f..0.76f) return null

        // Verify scene context: a close doorway portal frames a darker/warmer recessed interior
        // (ceiling/lights/tables) rather than bright open outdoor sky or an open staircase plaza!
        val midX0 = (bestLeftX + (width * 0.06f).toInt()).coerceIn(2, width - 4)
        val midX1 = (bestRightX - (width * 0.06f).toInt()).coerceIn(midX0 + 1, width - 3)
        val topY0 = (height * 0.04f).toInt().coerceIn(1, height - 4)
        val topY1 = (height * 0.24f).toInt().coerceIn(topY0 + 1, height - 3)
        var topLumaSum = 0f
        var skyBluePixels = 0
        var topSamples = 0
        val inv255 = 1f / 255f
        for (y in topY0..topY1 step 2) {
            for (x in midX0..midX1 step 2) {
                val idx = y * width + x
                topLumaSum += luma[idx]
                val px = argbPixels[idx]
                val r = ((px ushr 16) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                if (luma[idx] >= 0.62f && b >= r * 1.02f) {
                    skyBluePixels++
                }
                topSamples++
            }
        }
        if (topSamples == 0) return null
        val topMeanLuma = topLumaSum / topSamples
        val skyRatio = skyBluePixels.toFloat() / topSamples.toFloat()
        if (topMeanLuma >= 0.62f || skyRatio >= 0.22f) return null

        // Also compare exterior frame sides vs recessed interior center brightness in mid-frame
        val midY0 = (height * 0.28f).toInt().coerceIn(2, height - 4)
        val midY1 = (height * 0.74f).toInt().coerceIn(midY0 + 1, height - 3)
        var interiorLumaSum = 0f
        var interiorCount = 0
        for (y in midY0..midY1 step 3) {
            for (x in midX0..midX1 step 3) {
                interiorLumaSum += luma[y * width + x]
                interiorCount++
            }
        }
        var outerWallLumaSum = 0f
        var outerCount = 0
        val outerLeftEnd = (bestLeftX - 3).coerceAtLeast(2)
        val outerRightStart = (bestRightX + 3).coerceAtMost(width - 3)
        for (y in midY0..midY1 step 3) {
            for (x in 1..outerLeftEnd step 2) {
                outerWallLumaSum += luma[y * width + x]
                outerCount++
            }
            for (x in outerRightStart until (width - 1) step 2) {
                outerWallLumaSum += luma[y * width + x]
                outerCount++
            }
        }
        val interiorLuma = if (interiorCount > 0) interiorLumaSum / interiorCount else 0.5f
        val outerWallLuma = if (outerCount > 0) outerWallLumaSum / outerCount else interiorLuma
        // Recessed cafe/shop interior is distinctly darker than the sunlit exterior doorframe/wall
        // (whereas an indoor floor mirror reflects a bright room >= 0.80x outer wall luma!)
        if (interiorLuma > 0.42f || interiorLuma > outerWallLuma * 0.78f) return null

        return (bestLeftX.toFloat() / width.toFloat()) to (bestRightX.toFloat() / width.toFloat())
    }

    private data class MirrorFrameBounds(
        val leftX: Float,
        val topY: Float,
        val rightX: Float,
        val bottomY: Float
    )

    private fun scanReflectedMirrorPlantBounds(
        argbPixels: IntArray,
        luma: FloatArray,
        width: Int,
        height: Int,
        mirrorBounds: MirrorFrameBounds
    ): Pair<Float, Float>? {
        val px0 = ((mirrorBounds.leftX + 0.03f) * width).toInt().coerceIn(2, width - 4)
        val px1 = ((mirrorBounds.rightX - 0.03f) * width).toInt().coerceIn(px0 + 2, width - 3)
        val py0 = (max(mirrorBounds.topY, 0.04f) * height).toInt().coerceIn(2, height - 4)
        val py1 = (min(mirrorBounds.bottomY, 0.96f) * height).toInt().coerceIn(py0 + 2, height - 3)
        val inv255 = 1f / 255f
        val foliageYs = mutableListOf<Int>()
        val foliageXs = mutableListOf<Int>()
        for (y in py0..py1) {
            for (x in px0..px1) {
                val idx = y * width + x
                val px = argbPixels[idx]
                val r = ((px ushr 16) and 0xFF) * inv255
                val g = ((px ushr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                val lum = luma[idx]
                if (g >= r * 0.93f && g > b * 1.08f && lum in 0.03f..0.36f) {
                    foliageYs += y
                    foliageXs += x
                }
            }
        }
        if (foliageYs.size < 28) return null
        foliageYs.sort()
        foliageXs.sort()
        val yLow = foliageYs[(foliageYs.size * 0.05f).toInt()]
        val yHigh = foliageYs[(foliageYs.size * 0.95f).toInt()]
        val xLow = foliageXs[(foliageXs.size * 0.05f).toInt()]
        val xHigh = foliageXs[(foliageXs.size * 0.95f).toInt()]
        val canopyH = (yHigh - yLow).toFloat() / height.toFloat()
        val canopyW = (xHigh - xLow).toFloat() / width.toFloat()
        if (canopyH !in 0.022f..0.32f || canopyW !in 0.025f..0.32f) return null

        val bx0 = (xLow - 2).coerceIn(1, width - 3)
        val bx1 = (xHigh + 2).coerceIn(bx0 + 2, width - 2)
        val sy0 = (yHigh + 1).coerceIn(1, height - 3)
        val sy1 = (min(mirrorBounds.bottomY, 0.98f) * height).toInt().coerceIn(sy0 + 4, height - 2)
        var footNorm = (yHigh.toFloat() / height) + 0.85f * canopyH
        if (sy1 - sy0 >= 6) {
            val rowTex = FloatArray(sy1 - sy0 + 1)
            val rowMean = FloatArray(sy1 - sy0 + 1)
            for (y in sy0..sy1) {
                var s = 0f
                var m = luma[y * width + bx0]
                for (x in bx0 + 1..bx1) {
                    s += abs(luma[y * width + x] - luma[y * width + x - 1])
                    m += luma[y * width + x]
                }
                rowTex[y - sy0] = s / (bx1 - bx0).coerceAtLeast(1)
                rowMean[y - sy0] = m / (bx1 - bx0 + 1)
            }
            val floorStart = (rowTex.size * 0.75f).toInt()
            val floorRows = rowTex.copyOfRange(floorStart, rowTex.size).sorted()
            val floorTex = floorRows.getOrElse(floorRows.size / 2) { 0.01f }
            val floorMeans = rowMean.copyOfRange(floorStart, rowMean.size).sorted()
            val floorMean = floorMeans.getOrElse(floorMeans.size / 2) { 0.5f }
            val thr = floorTex * 2.0f + 0.012f
            var lastActive = -1
            var gap = 0
            for (i in rowTex.indices) {
                if (rowTex[i] > thr || abs(rowMean[i] - floorMean) > 0.10f) {
                    lastActive = i
                    gap = 0
                } else {
                    gap++
                    if (gap > 4 && lastActive >= 0) break
                    if (gap > 6) break
                }
            }
            if (lastActive >= 2) {
                footNorm = (sy0 + lastActive).toFloat() / height.toFloat()
            }
        }
        val topNorm = (yLow.toFloat() / height.toFloat()).coerceIn(0.04f, 0.85f)
        val safeFootNorm = footNorm.coerceIn(topNorm + 0.05f, 0.94f)
        return topNorm to safeFootNorm
    }

    /**
     * Per-column fraction of mid-frame rows (`0.30..0.74`) where the column is a thin DARK ridge
     * (darker than both neighbours at offset 2..7px). A bronze/black mirror bezel is a ridge, while
     * a wall corner or door edge is only a one-sided step edge.
     */
    internal fun computeDarkRidgeFractions(luma: FloatArray, width: Int, height: Int): FloatArray {
        val out = FloatArray(width)
        val y0 = (height * 0.30f).toInt().coerceIn(1, height - 2)
        val y1 = (height * 0.74f).toInt().coerceIn(y0 + 1, height - 1)
        val rows = (y1 - y0).coerceAtLeast(1)
        val offsets = intArrayOf(2, 3, 5, 7)
        for (x in 8 until width - 8) {
            var ridgeRows = 0
            for (y in y0 until y1) {
                val row = y * width
                val c = luma[row + x]
                var isRidge = false
                for (k in offsets) {
                    if (c + 0.05f < luma[row + x - k] && c + 0.05f < luma[row + x + k]) {
                        isRidge = true
                        break
                    }
                }
                if (isRidge) ridgeRows++
            }
            out[x] = ridgeRows.toFloat() / rows
        }
        return out
    }

    private fun findDarkBezelRidgePair(luma: FloatArray, width: Int, height: Int): Pair<Int, Int>? {
        val frac = computeDarkRidgeFractions(luma, width, height)
        // Collapse adjacent ridge columns into peaks (bezels are 2..10px wide)
        val peaks = mutableListOf<Pair<Int, Float>>()
        var x = 8
        while (x < width - 8) {
            if (frac[x] >= 0.62f) {
                var bestX = x
                var bestF = frac[x]
                var e = x
                while (e + 1 < width - 8 && frac[e + 1] >= 0.62f) {
                    e++
                    if (frac[e] > bestF) {
                        bestF = frac[e]
                        bestX = e
                    }
                }
                peaks += bestX to bestF
                x = e + 1
            } else {
                x++
            }
        }
        var best: Pair<Int, Int>? = null
        var bestScore = 0f
        for ((lx, lf) in peaks) {
            val ln = lx.toFloat() / width
            if (ln !in 0.03f..0.46f) continue
            for ((rx, rf) in peaks) {
                val rn = rx.toFloat() / width
                if (rn !in 0.54f..0.97f) continue
                val span = rn - ln
                if (span !in 0.22f..0.92f) continue
                if (abs((ln + rn) - 1.0f) > 0.30f) continue
                if (min(lf, rf) / max(lf, rf) < 0.70f) continue
                val score = lf + rf + 0.25f * span
                if (score > bestScore) {
                    bestScore = score
                    best = lx to rx
                }
            }
        }
        return best
    }

    private fun detectFullLengthMirrorFrame(
        argbPixels: IntArray,
        luma: FloatArray,
        colStrength: FloatArray,
        colContinuity: FloatArray,
        colUpperContinuity: FloatArray,
        colLowerContinuity: FloatArray,
        width: Int,
        height: Int
    ): MirrorFrameBounds? {
        val leftX0 = (width * 0.05f).toInt().coerceIn(2, width - 6)
        val leftX1 = (width * 0.42f).toInt().coerceIn(leftX0 + 1, width - 5)
        val rightX0 = (width * 0.58f).toInt().coerceIn(leftX1 + 2, width - 4)
        val rightX1 = (width * 0.95f).toInt().coerceIn(rightX0 + 1, width - 3)

        // Primary: thin dark bezel ridges (robust at 1.0x..1.85x zoom, never a wall corner step)
        val ridgePair = findDarkBezelRidgePair(luma, width, height)
        var bestLeftX = ridgePair?.first ?: -1
        var bestLeftScore = if (ridgePair != null) 1f else 0f
        for (x in leftX0..leftX1) {
            if (ridgePair != null) break
            if (colContinuity[x] >= 0.50f &&
                colUpperContinuity[x] >= 0.42f &&
                colLowerContinuity[x] >= 0.42f &&
                colStrength[x] >= 0.075f
            ) {
                val score = colStrength[x] * colContinuity[x]
                if (score > bestLeftScore) {
                    bestLeftScore = score
                    bestLeftX = x
                }
            }
        }
        var bestRightX = ridgePair?.second ?: -1
        var bestRightScore = if (ridgePair != null) 1f else 0f
        for (x in rightX0..rightX1) {
            if (ridgePair != null) break
            if (colContinuity[x] >= 0.50f &&
                colUpperContinuity[x] >= 0.42f &&
                colLowerContinuity[x] >= 0.42f &&
                colStrength[x] >= 0.075f
            ) {
                val score = colStrength[x] * colContinuity[x]
                if (score > bestRightScore) {
                    bestRightScore = score
                    bestRightX = x
                }
            }
        }
        if (bestLeftX < 0 || bestRightX < 0) return null

        val leftNorm = bestLeftX.toFloat() / width.toFloat()
        val rightNorm = bestRightX.toFloat() / width.toFloat()
        val spanNorm = rightNorm - leftNorm
        if (spanNorm !in 0.24f..0.90f) return null
        if (abs((leftNorm + rightNorm) - 1.0f) > 0.24f) return null

        val minBezel = min(bestLeftScore, bestRightScore)
        val maxBezel = max(bestLeftScore, bestRightScore).coerceAtLeast(1e-4f)
        if (ridgePair == null && minBezel / maxBezel < 0.52f) return null

        val midX0 = (bestLeftX + (width * 0.05f).toInt()).coerceIn(2, width - 4)
        val midX1 = (bestRightX - (width * 0.05f).toInt()).coerceIn(midX0 + 1, width - 3)
        val topY0 = (height * 0.04f).toInt().coerceIn(1, height - 4)
        val topY1 = (height * 0.24f).toInt().coerceIn(topY0 + 1, height - 3)
        var skyBluePixels = 0
        var topSamples = 0
        val inv255 = 1f / 255f
        for (y in topY0..topY1 step 2) {
            for (x in midX0..midX1 step 2) {
                val idx = y * width + x
                val px = argbPixels[idx]
                val r = ((px ushr 16) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                if (luma[idx] >= 0.62f && b >= r * 1.04f) {
                    skyBluePixels++
                }
                topSamples++
            }
        }
        if (topSamples == 0 || (skyBluePixels.toFloat() / topSamples) >= 0.12f) return null

        val midY0 = (height * 0.28f).toInt().coerceIn(2, height - 4)
        val midY1 = (height * 0.78f).toInt().coerceIn(midY0 + 1, height - 3)
        var interiorSum = 0f
        var interiorCnt = 0
        for (y in midY0..midY1 step 3) {
            for (x in midX0..midX1 step 3) {
                interiorSum += luma[y * width + x]
                interiorCnt++
            }
        }
        var outerSum = 0f
        var outerCnt = 0
        val outerLeftEnd = (bestLeftX - 4).coerceAtLeast(2)
        val outerRightStart = (bestRightX + 4).coerceAtMost(width - 3)
        for (y in midY0..midY1 step 3) {
            for (x in 1..outerLeftEnd step 2) {
                outerSum += luma[y * width + x]
                outerCnt++
            }
            for (x in outerRightStart until (width - 1) step 2) {
                outerSum += luma[y * width + x]
                outerCnt++
            }
        }
        val interiorLuma = if (interiorCnt > 0) interiorSum / interiorCnt else 0.5f
        val outerLuma = if (outerCnt > 0) outerSum / outerCnt else interiorLuma
        // Zoomed-in mirrors reflect a dimmer corridor than the lit wall beside them; thin dark
        // bezel ridges on both sides already prove a framed pane, so relax the brightness ratio.
        val minInteriorRatio = if (ridgePair != null) 0.66f else 0.84f
        val minInteriorLuma = if (ridgePair != null) 0.30f else 0.36f
        if (interiorLuma < minInteriorLuma ||
            interiorLuma < outerLuma * minInteriorRatio
        ) {
            return null
        }

        // Locate top and bottom horizontal mirror bezel lines between [bestLeftX .. bestRightX]
        val innerX0 = (bestLeftX + 4).coerceIn(2, width - 4)
        val innerX1 = (bestRightX - 4).coerceIn(innerX0 + 1, width - 3)
        val innerSpan = ((innerX1 - innerX0) / 2).coerceAtLeast(1)

        if (ridgePair != null) {
            // Horizontal dark-ridge bezels; when out of frame (zoomed in) report as clipped edge
            fun rowRidgeFrac(y: Int): Float {
                var hits = 0
                var total = 0
                for (x in innerX0..innerX1 step 2) {
                    val c = luma[y * width + x]
                    var isRidge = false
                    for (k in intArrayOf(2, 3, 5, 7)) {
                        if (y - k < 0 || y + k >= height) continue
                        if (c + 0.05f < luma[(y - k) * width + x] &&
                            c + 0.05f < luma[(y + k) * width + x]
                        ) {
                            isRidge = true
                            break
                        }
                    }
                    if (isRidge) hits++
                    total++
                }
                return if (total > 0) hits.toFloat() / total else 0f
            }
            var topRow = -1
            var topFrac = 0f
            for (y in 6..(height * 0.40f).toInt()) {
                val f = rowRidgeFrac(y)
                if (f > topFrac) {
                    topFrac = f
                    topRow = y
                }
            }
            var botRow = -1
            var botFrac = 0f
            for (y in (height * 0.60f).toInt()..(height - 7)) {
                val f = rowRidgeFrac(y)
                if (f > botFrac) {
                    botFrac = f
                    botRow = y
                }
            }
            val ridgeTop = if (topFrac >= 0.32f && topRow >= (height * 0.03f).toInt()) {
                topRow.toFloat() / height
            } else {
                null
            }
            val ridgeBot = if (botFrac >= 0.32f && botRow > 0) {
                botRow.toFloat() / height
            } else {
                null
            }
            // Cross-check horizontal bezels against the 2.00m x 0.62m width ruler so a reflected
            // corridor baseboard inside the glass is never mistaken for the mirror's bottom edge.
            val widthImpliedH = spanNorm * MIRROR_VIEW_ASPECT * MIRROR_HEIGHT_TO_WIDTH
            data class Extent(val top: Float, val bottom: Float, val detected: Int)
            val combos = buildList {
                if (ridgeTop != null && ridgeBot != null) add(Extent(ridgeTop, ridgeBot, 2))
                if (ridgeTop != null) add(Extent(ridgeTop, 1.0f, 1))
                if (ridgeBot != null) add(Extent(0.0f, ridgeBot, 1))
                add(Extent(0.0f, 1.0f, 0))
            }
            fun virtualExtent(e: Extent): Pair<Float, Float> = when {
                e.top > 0f && e.bottom < 1f -> e.top to e.bottom
                e.top > 0f -> e.top to (e.top + widthImpliedH)
                e.bottom < 1f -> (e.bottom - widthImpliedH) to e.bottom
                else -> (0.5f - 0.5f * widthImpliedH) to (0.5f + 0.5f * widthImpliedH)
            }
            val valid = combos.filter { e ->
                val (vt, vb) = virtualExtent(e)
                val h = vb - vt
                val heightOk = abs(h - widthImpliedH) <= 0.25f * widthImpliedH ||
                    (e.detected < 2)
                val clipOk = (e.top > 0f || vt <= 0.04f) && (e.bottom < 1f || vb >= 0.96f)
                val centerOk = abs(0.5f * (vt + vb) - 0.5f) <= 0.25f
                heightOk && clipOk && centerOk
            }
            val chosen = valid.maxWithOrNull(
                compareBy<Extent> { it.detected }.thenByDescending {
                    val (vt, vb) = virtualExtent(it)
                    abs(0.5f * (vt + vb) - 0.5f)
                }
            ) ?: Extent(ridgeTop ?: 0.0f, ridgeBot ?: 1.0f, 0)
            return MirrorFrameBounds(
                leftX = leftNorm,
                topY = chosen.top,
                rightX = rightNorm,
                bottomY = chosen.bottom
            )
        }

        var bestTopY = 1
        var bestTopGrad = 0f
        val topScanEnd = (height * 0.26f).toInt().coerceIn(3, height - 4)
        for (y in 2..topScanEnd) {
            var gSum = 0f
            for (x in innerX0..innerX1 step 2) {
                gSum += abs(luma[(y + 1) * width + x] - luma[(y - 1) * width + x])
            }
            val avg = gSum / innerSpan
            if (avg > bestTopGrad) {
                bestTopGrad = avg
                bestTopY = y
            }
        }
        var bestBotY = height - 3
        var bestBotGrad = 0f
        val botScanStart = (height * 0.68f).toInt().coerceIn(4, height - 5)
        for (y in botScanStart..(height - 3)) {
            var gSum = 0f
            for (x in innerX0..innerX1 step 2) {
                gSum += abs(luma[(y + 1) * width + x] - luma[(y - 1) * width + x])
            }
            val avg = gSum / innerSpan
            if (avg > bestBotGrad) {
                bestBotGrad = avg
                bestBotY = y
            }
        }
        val resolvedTopNorm = if (bestTopGrad >= 0.065f) {
            (bestTopY.toFloat() / height.toFloat()).coerceIn(0.01f, 0.26f)
        } else {
            0.01f
        }
        val resolvedBotNorm = if (bestBotGrad >= 0.075f) {
            (bestBotY.toFloat() / height.toFloat()).coerceIn(0.68f, 0.98f)
        } else {
            0.98f
        }
        if (resolvedBotNorm - resolvedTopNorm < 0.48f) return null

        return MirrorFrameBounds(
            leftX = leftNorm,
            topY = resolvedTopNorm,
            rightX = rightNorm,
            bottomY = resolvedBotNorm
        )
    }

    private fun measurePropBaseAndWidth(
        luma: FloatArray,
        width: Int,
        height: Int,
        centerX: Int,
        fallbackGroundY: Float
    ): Triple<Float, Float, Float> {
        val innerHalfScan = max(4, (width * 0.052f).toInt())
        val outerHalfScan = max(6, (width * 0.115f).toInt())
        val midY0 = (height * 0.54f).toInt().coerceIn(2, height - 4)
        val botY1 = (height * 0.96f).toInt().coerceIn(midY0 + 1, height - 2)
        val widthEndY = (height * 0.84f).toInt().coerceIn(midY0 + 1, botY1)

        fun scanEdgeRange(halfScan: Int): Pair<Int, Int> {
            val lLim = (centerX - halfScan).coerceAtLeast(2)
            val rLim = (centerX + halfScan).coerceAtMost(width - 3)
            val sampleRows = ((widthEndY - midY0) / 2 + 1).coerceAtLeast(1)
            val colAvgGx = FloatArray(width)
            for (x in (lLim - 1)..(rLim + 1)) {
                if (x !in 1 until (width - 1)) continue
                var sumGx = 0f
                for (y in midY0..widthEndY step 2) {
                    val idx = y * width + x
                    sumGx += abs(luma[idx + 1] - luma[idx - 1])
                }
                colAvgGx[x] = sumGx / sampleRows
            }

            // Walk outward from centerX so we lock onto the pole's OWN boundary rather than
            // jumping across air onto a background shop doorway frame 12px away!
            var lFirstPeak = -1
            var lBestX = (centerX - 2).coerceAtLeast(2)
            var lBestVal = 0f
            for (x in (centerX - 2) downTo lLim) {
                val g = colAvgGx[x]
                if (g > lBestVal) {
                    lBestVal = g
                    lBestX = x
                }
                if (lFirstPeak < 0 &&
                    g >= 0.045f &&
                    g >= colAvgGx[x + 1] &&
                    g >= colAvgGx[x - 1]
                ) {
                    lFirstPeak = x
                }
            }

            var rFirstPeak = -1
            var rBestX = (centerX + 2).coerceAtMost(width - 3)
            var rBestVal = 0f
            for (x in (centerX + 2)..rLim) {
                val g = colAvgGx[x]
                if (g > rBestVal) {
                    rBestVal = g
                    rBestX = x
                }
                if (rFirstPeak < 0 &&
                    g >= 0.045f &&
                    g >= colAvgGx[x - 1] &&
                    g >= colAvgGx[x + 1]
                ) {
                    rFirstPeak = x
                }
            }
            var resolvedLeft = if (lFirstPeak > 0) lFirstPeak else lBestX
            var resolvedRight = if (rFirstPeak > 0) rFirstPeak else rBestX
            // Symmetry guard: a cylindrical pole/trunk centered at centerX cannot be 4px wide on
            // one side and 18px wide (jumping onto a shop shutter edge!) on the other side.
            val dxL = (centerX - resolvedLeft).coerceAtLeast(2)
            val dxR = (resolvedRight - centerX).coerceAtLeast(2)
            if (dxL > dxR * 2) {
                resolvedLeft = (centerX - (dxR * 1.35f).toInt()).coerceAtLeast(2)
            } else if (dxR > dxL * 2) {
                resolvedRight = (centerX + (dxL * 1.35f).toInt()).coerceAtMost(width - 3)
            }
            return resolvedLeft to resolvedRight
        }

        val (innerLeftX, innerRightX) = scanEdgeRange(innerHalfScan)
        val innerRows = ((widthEndY - midY0) / 2 + 1).coerceAtLeast(1)
        var innerLeftStrength = 0f
        var innerRightStrength = 0f
        for (y in midY0..widthEndY step 2) {
            innerLeftStrength +=
                abs(luma[y * width + innerLeftX + 1] - luma[y * width + innerLeftX - 1])
            innerRightStrength +=
                abs(luma[y * width + innerRightX + 1] - luma[y * width + innerRightX - 1])
        }
        innerLeftStrength /= innerRows
        innerRightStrength /= innerRows

        // Only expand beyond ~10% frame width if BOTH inner edges are smooth OR if inner peaks
        // merely caught a faint central casting seam inside a wide uniform foreground column (~2m)
        val wideHalfScan = max(8, (width * 0.14f).toInt())
        val sampleRows = ((widthEndY - midY0) / 2 + 1).coerceAtLeast(1)
        fun colMeanLumaAt(col: Int): Float {
            val c = col.coerceIn(1, width - 2)
            var s = 0f
            for (y in midY0..widthEndY step 2) {
                s += luma[y * width + c]
            }
            return s / sampleRows
        }
        val leftCoreLuma = (colMeanLumaAt(centerX - 1) + colMeanLumaAt(centerX - 2)) * 0.5f
        val rightCoreLuma = (colMeanLumaAt(centerX + 1) + colMeanLumaAt(centerX + 2)) * 0.5f
        val shaftContinuesPastInnerSeam =
            abs(colMeanLumaAt(innerLeftX - 3) - leftCoreLuma) <= 0.095f &&
                abs(colMeanLumaAt(innerRightX + 3) - rightCoreLuma) <= 0.095f
        val (leftEdgePeakX, rightEdgePeakX) = if (
            innerLeftStrength < 0.042f && innerRightStrength < 0.042f
        ) {
            scanEdgeRange(outerHalfScan)
        } else if (shaftContinuesPastInnerSeam) {
            val lLimW = (centerX - wideHalfScan).coerceAtLeast(3)
            val rLimW = (centerX + wideHalfScan).coerceAtMost(width - 4)
            var bestOuterL = -1
            var bestOuterLVal = 0f
            for (x in (innerLeftX - 2) downTo lLimW) {
                var g = 0f
                for (y in midY0..widthEndY step 2) {
                    val idx = y * width + x
                    g += abs(luma[idx + 1] - luma[idx - 1])
                }
                g /= sampleRows
                if (g >= 0.060f &&
                    g > bestOuterLVal &&
                    abs(colMeanLumaAt(x - 3) - leftCoreLuma) >= 0.075f
                ) {
                    bestOuterLVal = g
                    bestOuterL = x
                }
            }
            var bestOuterR = -1
            var bestOuterRVal = 0f
            for (x in (innerRightX + 2)..rLimW) {
                var g = 0f
                for (y in midY0..widthEndY step 2) {
                    val idx = y * width + x
                    g += abs(luma[idx + 1] - luma[idx - 1])
                }
                g /= sampleRows
                if (g >= 0.060f &&
                    g > bestOuterRVal &&
                    (abs(colMeanLumaAt(x + 3) - rightCoreLuma) >= 0.055f || g >= 0.095f)
                ) {
                    bestOuterRVal = g
                    bestOuterR = x
                }
            }
            if (bestOuterL > 0 && bestOuterR > 0) {
                val candSpan = (bestOuterR - bestOuterL).coerceAtLeast(6)
                val symTol = max(6, (candSpan * 0.34f).toInt())
                val bothSharpOuterEdges = bestOuterLVal >= 0.12f && bestOuterRVal >= 0.12f
                if (abs((centerX - bestOuterL) - (bestOuterR - centerX)) <= symTol &&
                    (bothSharpOuterEdges || candSpan <= (width * 0.16f).toInt())
                ) {
                    bestOuterL to bestOuterR
                } else {
                    innerLeftX to innerRightX
                }
            } else {
                innerLeftX to innerRightX
            }
        } else {
            innerLeftX to innerRightX
        }
        val rawSpanPx = (rightEdgePeakX - leftEdgePeakX).coerceAtLeast(3)

        // When `bestX` (`centerX`) peaks on ONE edge of a `4..16px` pole (because `thinHalf = 2`
        // maximizes vertical gradient right along either boundary of a smooth concrete shaft),
        // `scanEdgeRange`'s symmetric `centerX ± 2` guard can clamp the opposite edge to `4px`.
        // Resolve true opposite-sign vertical boundary pairs `(lx, rx)` (`sgx(lx) * sgx(rx) < 0`)
        // enclosing/touching `centerX` and weighted by upper-shaft vertical continuity!
        val isThinOrMediumPoleCandidate = rawSpanPx <= (width * 0.115f).toInt()
        val maxPolePairSpan = max(8, (width * 0.078f).toInt())
        val pairLBound = (centerX - maxPolePairSpan).coerceAtLeast(2)
        val pairRBound = (centerX + maxPolePairSpan).coerceAtMost(width - 3)
        val upperVertGx = FloatArray(width)
        val lowerSidewalkVertGx = FloatArray(width)
        if (isThinOrMediumPoleCandidate) {
            val upY0 = (height * 0.14f).toInt().coerceIn(2, height - 8)
            val upY1 = (height * 0.39f).toInt().coerceIn(upY0 + 2, height - 6)
            val upRows = ((upY1 - upY0) / 2 + 1).coerceAtLeast(1)
            val swY0 = (height * 0.74f).toInt().coerceIn(4, height - 6)
            val swY1 = (height * 0.86f).toInt().coerceIn(swY0 + 2, height - 4)
            val swRows = ((swY1 - swY0) + 1).coerceAtLeast(1)
            for (x in pairLBound..pairRBound) {
                var sum = 0f
                for (y in upY0..upY1 step 2) {
                    val idx = y * width + x
                    val gx = abs(luma[idx + 1] - luma[idx - 1])
                    val gy = abs(luma[idx + width] - luma[idx - width])
                    if (gx > gy * 0.85f) sum += gx
                }
                upperVertGx[x] = sum / upRows

                var swSum = 0f
                for (y in swY0..swY1) {
                    val idx = y * width + x
                    val gx = abs(luma[idx + 1] - luma[idx - 1])
                    val gy = abs(luma[idx + width] - luma[idx - width])
                    if (gx > gy * 0.85f) swSum += gx
                }
                lowerSidewalkVertGx[x] = swSum / swRows
            }
        }

        fun findOppositeSignPolePairOnRow(
            y: Int,
            requireDarkShaft: Boolean = false
        ): Pair<Int, Int>? {
            val rowOff = y * width
            var bestLx = -1
            var bestRx = -1
            var bestScore = 0f
            for (lx in pairLBound..(centerX + 5).coerceAtMost(pairRBound - 3)) {
                val idxL = rowOff + lx
                val sgxL = luma[idxL + 1] - luma[idxL - 1]
                if (requireDarkShaft && sgxL >= 0f) continue
                val gxL = abs(sgxL)
                if (gxL < 0.040f) continue
                val gyL = abs(luma[idxL + width] - luma[idxL - width])
                if (gxL <= gyL * 0.85f) continue
                val rxMin = max(lx + 3, centerX - 5)
                val rxMax = min(pairRBound, lx + maxPolePairSpan)
                if (rxMin > rxMax) continue
                val contL = upperVertGx[lx] + 0.85f * lowerSidewalkVertGx[lx]
                val sL = gxL * (1.0f + 1.45f * contL)
                val flankL = luma[idxL - 1]
                for (rx in rxMin..rxMax) {
                    val idxR = rowOff + rx
                    val sgxR = luma[idxR + 1] - luma[idxR - 1]
                    if (sgxL * sgxR >= 0f) continue
                    val gxR = abs(sgxR)
                    if (gxR < 0.040f) continue
                    val gyR = abs(luma[idxR + width] - luma[idxR - width])
                    if (gxR <= gyR * 0.85f) continue
                    // Check 25%/50%/75% interior samples so a small white torn paper poster scrap
                    // pasted on one side of a dark concrete pole (`13_pole_far_8m`) never tricks
                    // the outer pole boundaries into collapsing onto the `3px` poster scrap!
                    val q1Luma = luma[rowOff + lx + ((rx - lx) / 3).coerceAtLeast(1)]
                    val midLuma = luma[rowOff + ((lx + rx) shr 1)]
                    val q3Luma = luma[rowOff + rx - ((rx - lx) / 3).coerceAtLeast(1)]
                    val flankR = luma[idxR + 1]
                    val interiorConsistent = if (sgxL < 0f) {
                        val darkSample = min(midLuma, min(q1Luma, q3Luma))
                        darkSample <= min(flankL, flankR) - 0.015f
                    } else {
                        midLuma >= max(flankL, flankR) + 0.025f
                    }
                    if (!interiorConsistent) continue
                    val contR = upperVertGx[rx] + 0.85f * lowerSidewalkVertGx[rx]
                    val sR = gxR * (1.0f + 1.45f * contR)
                    // Outdoor poles & tree trunks are predominantly dark silhouettes (`sgxL < 0`);
                    // penalize narrow `3..4px` bright-on-dark internal poster/highlight streaks!
                    val polarityWeight = if (sgxL < 0f) 1.30f else 0.68f
                    val score = min(sL, sR) * polarityWeight
                    if (score > bestScore) {
                        bestScore = score
                        bestLx = lx
                        bestRx = rx
                    }
                }
            }
            return if (bestLx > 0 && bestRx > bestLx) bestLx to bestRx else null
        }

        var refinedLeftEdgeX = leftEdgePeakX
        var refinedRightEdgeX = rightEdgePeakX
        var hasBilateralPoleLock = false
        if (isThinOrMediumPoleCandidate) {
            // Stage A: Lock onto true outer shaft boundaries across upper bare shaft (`0.14..0.39`,
            // above electrical boxes & arm-height pasted flyers!), sidewalk base (`0.75..0.86`),
            // and mid shaft (`0.55..0.74`), preferring dark-shaft outer boundaries first so white
            // poster scraps pasted at arm height (`0.55..0.75`) NEVER collapse the pole width!
            val upperProbeY0 = (height * 0.14f).toInt().coerceIn(2, height - 10)
            val upperProbeY1 = (height * 0.39f).toInt().coerceIn(upperProbeY0 + 2, height - 8)
            val swProbeY0 = (height * 0.75f).toInt().coerceIn(4, height - 8)
            val swProbeY1 = (height * 0.86f).toInt().coerceIn(swProbeY0 + 2, height - 5)
            val lowerProbeY0 = (height * 0.55f).toInt().coerceIn(2, height - 8)
            val lowerProbeY1 = (height * 0.74f).toInt().coerceIn(lowerProbeY0 + 2, height - 6)
            val probeLxs = ArrayList<Int>(64)
            val probeRxs = ArrayList<Int>(64)
            for (y in upperProbeY0..upperProbeY1) {
                val pair = findOppositeSignPolePairOnRow(y, requireDarkShaft = true) ?: continue
                probeLxs += pair.first
                probeRxs += pair.second
            }
            for (y in swProbeY0..swProbeY1) {
                val pair = findOppositeSignPolePairOnRow(y, requireDarkShaft = true) ?: continue
                probeLxs += pair.first
                probeRxs += pair.second
            }
            for (y in lowerProbeY0..lowerProbeY1) {
                val pair = findOppositeSignPolePairOnRow(y, requireDarkShaft = true) ?: continue
                probeLxs += pair.first
                probeRxs += pair.second
            }
            if (probeLxs.size < 5) {
                probeLxs.clear()
                probeRxs.clear()
                for (y in lowerProbeY0..swProbeY1) {
                    val pair = findOppositeSignPolePairOnRow(y, requireDarkShaft = false)
                        ?: continue
                    probeLxs += pair.first
                    probeRxs += pair.second
                }
                if (probeLxs.size < 5) {
                    for (y in upperProbeY0..upperProbeY1) {
                        val pair = findOppositeSignPolePairOnRow(y, requireDarkShaft = false)
                            ?: continue
                        probeLxs += pair.first
                        probeRxs += pair.second
                    }
                }
            }
            if (probeLxs.size >= 4) {
                probeLxs.sort()
                probeRxs.sort()
                refinedLeftEdgeX = probeLxs[probeLxs.size / 2]
                refinedRightEdgeX = probeRxs[probeRxs.size / 2]
                hasBilateralPoleLock = (refinedRightEdgeX - refinedLeftEdgeX) >= 3
            }
        }

        // 2. Trace trunk edges downward to find the exact sidewalk/pavement base row, stopping
        // cleanly at any sidewalk curb above a uniform horizontal asphalt street (`13_pole_far_8m`)
        var lastTrunkRow = midY0
        val edgeCheckLeft = refinedLeftEdgeX.coerceIn(3, width - 4)
        val edgeCheckRight = refinedRightEdgeX.coerceIn(3, width - 4)
        var anySustainedBelowMid = false
        fun hasVerticalEdgeNear(cx: Int, row: Int, minGx: Float = 0.048f, maxDx: Int = 1): Boolean {
            for (dx in -maxDx..maxDx) {
                val x = (cx + dx).coerceIn(2, width - 3)
                val idx = row * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gx >= minGx && gx >= gy * 0.90f) return true
            }
            return false
        }
        val curbCheckStartY = (height * 0.68f).toInt()
        val bilateralBaseStartY = (height * 0.71f).toInt()
        val shaftMidX = ((edgeCheckLeft + edgeCheckRight) / 2).coerceIn(4, width - 5)
        val curbHalfW = max(10, (width * 0.09f).toInt())
        val curbX0 = (shaftMidX - curbHalfW).coerceAtLeast(2)
        val curbX1 = (shaftMidX + curbHalfW).coerceAtMost(width - 3)
        val flankProbeLeftX = (edgeCheckLeft - 3).coerceAtLeast(2)
        val flankProbeRightX = (edgeCheckRight + 3).coerceAtMost(width - 3)

        fun isDistinctPoleShaftOnRow(row: Int): Boolean {
            if (row !in 2 until (height - 2)) return false
            val rowOff = row * width
            val coreLuma = (
                luma[rowOff + (shaftMidX - 1)] +
                    luma[rowOff + shaftMidX] +
                    luma[rowOff + (shaftMidX + 1)]
                ) / 3f
            val centerGy = abs(
                luma[(row + 1) * width + shaftMidX] - luma[(row - 1) * width + shaftMidX]
            )
            if (centerGy >= 0.095f) return false
            val flankL = luma[rowOff + flankProbeLeftX]
            val flankR = luma[rowOff + flankProbeRightX]
            val darkerThanBoth = (flankL - coreLuma) >= 0.052f && (flankR - coreLuma) >= 0.052f
            val brighterThanBoth = (coreLuma - flankL) >= 0.052f && (coreLuma - flankR) >= 0.052f
            return darkerThanBoth || brighterThanBoth
        }

        var uniformGroundGapRows = 0
        for (y in (midY0 + 1) until botY1) {
            var activeNeighbors = 0
            val requireBothEdges = hasBilateralPoleLock && y >= bilateralBaseStartY
            val edgeSearchDx = if (requireBothEdges) 2 else 1
            for (dy in -1..1) {
                val r = (y + dy).coerceIn(2, height - 3)
                val hasL = hasVerticalEdgeNear(
                    cx = edgeCheckLeft,
                    row = r,
                    minGx = if (requireBothEdges) 0.040f else 0.048f,
                    maxDx = edgeSearchDx
                )
                val hasR = hasVerticalEdgeNear(
                    cx = edgeCheckRight,
                    row = r,
                    minGx = if (requireBothEdges) 0.040f else 0.048f,
                    maxDx = edgeSearchDx
                )
                val rowActive = if (requireBothEdges) {
                    (hasL && hasR) && isDistinctPoleShaftOnRow(r)
                } else {
                    hasL || hasR
                }
                if (rowActive) {
                    activeNeighbors++
                }
            }
            // Detect horizontal sidewalk curb line separating pole base from smooth asphalt street.
            // CRITICAL: An occluded background shop-wall threshold BEHIND the pole (`y_preview=0.77`)
            // does NOT have horizontal gradient across the pole center `shaftMidX - 1..shaftMidX + 1`
            // AND still has dark concrete pole shaft rows continuing on the sidewalk below `y + 2..5`!
            var isHorizontalCurbRow = false
            if (anySustainedBelowMid && y >= curbCheckStartY && y + 6 < height - 2) {
                var horizSum = 0f
                var vertSum = 0f
                var cnt = 0
                for (x in curbX0..curbX1 step 2) {
                    val idx = y * width + x
                    horizSum += abs(luma[idx + width] - luma[idx - width])
                    vertSum += abs(luma[idx + 1] - luma[idx - 1])
                    cnt++
                }
                var centerHorizSum = 0f
                for (cx in (shaftMidX - 1)..(shaftMidX + 1)) {
                    val idx = y * width + cx
                    centerHorizSum += abs(luma[idx + width] - luma[idx - width])
                }
                val centerHorizAvg = centerHorizSum / 3f
                val avgHoriz = if (cnt > 0) horizSum / cnt else 0f
                val avgVert = if (cnt > 0) vertSum / cnt else 0f
                var shaftContinuesBelow = false
                for (ny in (y + 2)..min(botY1 - 1, y + 5)) {
                    if (isDistinctPoleShaftOnRow(ny) &&
                        hasVerticalEdgeNear(edgeCheckLeft, ny, 0.040f, maxDx = 2) &&
                        hasVerticalEdgeNear(edgeCheckRight, ny, 0.040f, maxDx = 2)
                    ) {
                        shaftContinuesBelow = true
                        break
                    }
                }
                if (avgHoriz >= 0.095f &&
                    avgHoriz > avgVert * 1.85f &&
                    centerHorizAvg >= 0.068f &&
                    !shaftContinuesBelow &&
                    activeNeighbors < 3
                ) {
                    isHorizontalCurbRow = true
                }
            }
            if (isHorizontalCurbRow) {
                lastTrunkRow = min(lastTrunkRow, (y - 3).coerceAtLeast(midY0))
                break
            }
            if (activeNeighbors >= 2) {
                lastTrunkRow = y
                anySustainedBelowMid = true
                uniformGroundGapRows = 0
            } else if (anySustainedBelowMid && y >= curbCheckStartY) {
                // Only stop for a gap once the pole shaft itself has dissolved into uniform ground
                // (not when one edge momentarily passes in front of an equally dark background wall
                // shadow before emerging onto the bright yellow sidewalk tiles!).
                val rowOff = y * width
                val coreL = luma[rowOff + shaftMidX]
                val flankL = luma[rowOff + flankProbeLeftX]
                val flankR = luma[rowOff + flankProbeRightX]
                val flankMean = 0.5f * (flankL + flankR)
                val dissolvedIntoGround = !hasBilateralPoleLock ||
                    (abs(flankL - flankR) <= 0.14f && abs(coreL - flankMean) <= 0.055f)
                if (dissolvedIntoGround) {
                    uniformGroundGapRows++
                    if (uniformGroundGapRows >= 3) break
                }
            }
        }

        // 3. Measure bare concrete pole shaft width using the lower-quartile (`30th percentile`)
        // opposite-sign boundary span across the clean lower-mid shaft (`cleanY0..cleanY1`, below
        // strapped electrical boxes `tủ điện`), immune to `centerX` landing on either pole edge!
        val effectiveSpanPx = if (isThinOrMediumPoleCandidate) {
            val cleanY0 = max(
                (height * 0.55f).toInt(),
                lastTrunkRow - (height * 0.21f).toInt()
            ).coerceIn(2, height - 6)
            val cleanY1 = (lastTrunkRow - 2).coerceIn(cleanY0 + 2, height - 4)
            val rowSpans = ArrayList<Int>(48)
            for (y in cleanY0..cleanY1) {
                val pair = findOppositeSignPolePairOnRow(y)
                val alignsWithLockedOuterEdges =
                    pair != null && (
                        !hasBilateralPoleLock || (
                            abs(pair.first - refinedLeftEdgeX) <= 3 &&
                                abs(pair.second - refinedRightEdgeX) <= 3
                            )
                        )
                if (pair != null && alignsWithLockedOuterEdges) {
                    rowSpans += (pair.second - pair.first + 1)
                } else if (hasBilateralPoleLock) {
                    val rowOff = y * width
                    var lxBest = -1
                    var lxBestG = 0f
                    for (x in max(2, refinedLeftEdgeX - 2)..min(width - 4, refinedLeftEdgeX + 2)) {
                        val idx = rowOff + x
                        val gx = abs(luma[idx + 1] - luma[idx - 1])
                        val gy = abs(luma[idx + width] - luma[idx - width])
                        if (gx >= 0.042f && gx > gy * 0.85f && gx > lxBestG) {
                            lxBestG = gx
                            lxBest = x
                        }
                    }
                    var rxBest = -1
                    var rxBestG = 0f
                    for (
                    x in max(3, refinedRightEdgeX - 2)..min(width - 3, refinedRightEdgeX + 2)
                    ) {
                        val idx = rowOff + x
                        val gx = abs(luma[idx + 1] - luma[idx - 1])
                        val gy = abs(luma[idx + width] - luma[idx - width])
                        if (gx >= 0.042f && gx > gy * 0.85f && gx > rxBestG) {
                            rxBestG = gx
                            rxBest = x
                        }
                    }
                    if (lxBest > 0 && rxBest >= lxBest + 3) {
                        rowSpans += (rxBest - lxBest + 1)
                    }
                }
            }
            if (rowSpans.size >= 5) {
                rowSpans.sort()
                val p30 = rowSpans[(rowSpans.size * 0.30f).toInt()]
                p30.coerceIn(3, max(rawSpanPx, (width * 0.075f).toInt()))
            } else if (hasBilateralPoleLock) {
                (refinedRightEdgeX - refinedLeftEdgeX + 1)
                    .coerceIn(3, max(rawSpanPx, (width * 0.075f).toInt()))
            } else {
                rawSpanPx
            }
        } else {
            rawSpanPx
        }
        val widthFrac = (effectiveSpanPx.toFloat() / width.toFloat()).coerceIn(0.020f, 0.28f)

        val tracedBaseY = (lastTrunkRow.toFloat() / height.toFloat()).coerceIn(0.70f, 0.96f)
        val resolvedBaseY = if (anySustainedBelowMid && tracedBaseY >= 0.71f) {
            tracedBaseY
        } else {
            max(tracedBaseY, fallbackGroundY).coerceIn(0.74f, 0.95f)
        }
        val resolvedCx = if (hasBilateralPoleLock) {
            ((refinedLeftEdgeX + refinedRightEdgeX) * 0.5f) / width.toFloat()
        } else {
            centerX.toFloat() / width.toFloat()
        }
        return Triple(resolvedBaseY, widthFrac, resolvedCx)
    }

    private fun isUniformRoadwayBelowBase(
        luma: FloatArray,
        chroma: FloatArray,
        width: Int,
        height: Int,
        baseYNorm: Float
    ): Boolean {
        val roadY0 = ((baseYNorm + 0.045f) * height).toInt().coerceIn(4, height - 6)
        val roadY1 = (height * 0.975f).toInt().coerceIn(roadY0 + 2, height - 2)
        if (roadY1 - roadY0 < 5) return false
        val x0 = (width * 0.14f).toInt().coerceIn(2, width - 6)
        val x1 = (width * 0.86f).toInt().coerceIn(x0 + 4, width - 3)
        var gxSum = 0f
        var gySum = 0f
        var chromaSum = 0f
        var samples = 0
        for (y in roadY0..roadY1 step 2) {
            for (x in x0..x1 step 3) {
                val idx = y * width + x
                gxSum += abs(luma[idx + 1] - luma[idx - 1])
                gySum += abs(luma[idx + width] - luma[idx - width])
                chromaSum += chroma[idx]
                samples++
            }
        }
        if (samples == 0) return false
        val meanGx = gxSum / samples
        val meanGy = gySum / samples
        val meanChroma = chromaSum / samples
        return meanGx <= 0.055f && meanGy <= 0.055f && meanChroma <= 0.10f
    }

    private fun detectLowerZebraCrosswalk(
        luma: FloatArray,
        chroma: FloatArray,
        width: Int,
        height: Int
    ): Boolean {
        val y0 = (height * 0.58f).toInt().coerceIn(2, height - 4)
        val y1 = (height * 0.94f).toInt().coerceIn(y0 + 1, height - 2)
        val probeCols = intArrayOf(
            (width * 0.24f).toInt(),
            (width * 0.38f).toInt(),
            (width * 0.62f).toInt(),
            (width * 0.76f).toInt()
        )
        var zebraCols = 0
        for (cx in probeCols) {
            if (cx !in 2 until (width - 2)) continue
            var transitions = 0
            var state = 0 // -1 dark gray asphalt, +1 neutral bright white paint
            var runLen = 0
            var confirmedState = 0
            for (y in y0..y1) {
                val i = y * width + cx
                val avgL = (luma[i - 1] + luma[i] + luma[i + 1]) / 3f
                val avgC = (chroma[i - 1] + chroma[i] + chroma[i + 1]) / 3f
                // Reject warm yellow tiles, sandstone steps, and brown wood (high chroma > 0.145)
                val rawState = when {
                    avgL >= 0.64f && avgC <= 0.145f -> 1
                    avgL <= 0.40f && avgC <= 0.155f -> -1
                    else -> 0
                }
                if (rawState != 0 && rawState == state) {
                    runLen++
                    if (runLen >= 3 && confirmedState != rawState) {
                        if (confirmedState != 0) transitions++
                        confirmedState = rawState
                    }
                } else if (rawState != 0) {
                    state = rawState
                    runLen = 1
                }
            }
            if (transitions >= 4) {
                zebraCols++
            }
        }
        if (zebraCols >= 2) return true

        // Horizontal zebra-stripe bar scan for perspective crosswalks (including wet night streets)
        val x0 = (width * 0.10f).toInt().coerceIn(2, width - 6)
        val x1 = (width * 0.90f).toInt().coerceIn(x0 + 4, width - 3)
        val probeRows = intArrayOf(
            (height * 0.64f).toInt(),
            (height * 0.72f).toInt(),
            (height * 0.80f).toInt(),
            (height * 0.88f).toInt()
        )
        var zebraRows = 0
        for (ry in probeRows) {
            if (ry !in 2 until (height - 2)) continue
            var rowSum = 0f
            var rowCnt = 0
            for (x in x0..x1 step 2) {
                rowSum += luma[ry * width + x]
                rowCnt++
            }
            val rowMean = if (rowCnt > 0) rowSum / rowCnt else 0.35f
            val brightThresh = max(0.36f, min(0.62f, rowMean * 1.32f))
            val darkThresh = min(0.34f, max(0.12f, rowMean * 0.80f))
            var transitions = 0
            var state = 0
            var runLen = 0
            var confirmedState = 0
            for (x in x0..x1) {
                val i = ry * width + x
                val avgL = (luma[i - width] + luma[i] + luma[i + width]) / 3f
                val avgC = (chroma[i - width] + chroma[i] + chroma[i + width]) / 3f
                val rawState = when {
                    avgL >= brightThresh && avgC <= 0.22f -> 1
                    avgL <= darkThresh && avgC <= 0.24f -> -1
                    else -> 0
                }
                if (rawState != 0 && rawState == state) {
                    runLen++
                    if (runLen >= 4 && confirmedState != rawState) {
                        if (confirmedState != 0) transitions++
                        confirmedState = rawState
                    }
                } else if (rawState != 0) {
                    state = rawState
                    runLen = 1
                }
            }
            if (transitions >= 4) {
                zebraRows++
            }
        }
        return zebraRows >= 2
    }

    private fun estimateStairRiserCount(
        luma: FloatArray,
        chroma: FloatArray,
        width: Int,
        height: Int
    ): Int {
        val x0 = (width * 0.35f).toInt().coerceIn(2, width - 4)
        val x1 = (width * 0.65f).toInt().coerceIn(x0 + 2, width - 3)
        val y0 = (height * 0.22f).toInt().coerceIn(2, height - 6)
        val y1 = (height * 0.95f).toInt().coerceIn(y0 + 4, height - 3)
        val colSpan = ((x1 - x0) / 2).coerceAtLeast(1)
        val rowScore = FloatArray(height)
        for (y in y0..y1) {
            var hEdge = 0f
            var activeCols = 0
            for (x in x0..x1 step 2) {
                val idx = y * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gy >= 0.060f && gy > gx * 1.45f) {
                    hEdge += (gy - gx)
                    activeCols++
                }
            }
            if (activeCols >= (colSpan * 0.50f).toInt()) {
                rowScore[y] = hEdge / colSpan
            }
        }
        // Enforce >= 4.0% minimum gap so single-step nosing+shadow double-edges and fine shutters merge
        val minStepGap = max(4, (height * 0.040f).toInt())
        val peaks = mutableListOf<Int>()
        for (y in (y0 + 1) until y1) {
            val s = rowScore[y]
            if (s >= 0.045f && s >= rowScore[y - 1] && s >= rowScore[y + 1]) {
                if (peaks.isEmpty() || (y - peaks.last()) >= minStepGap) {
                    peaks += y
                } else if (s > rowScore[peaks.last()]) {
                    peaks[peaks.lastIndex] = y
                }
            }
        }
        // Require >= 4 periodic horizontal risers reaching the walkable lower foreground (y >= 0.78)
        // with >= 2 foreground steps below y = 0.70 (rejects rolling metal shutters stopping at 0.71!)
        val lowerStart = (height * 0.38f).toInt()
        val lowerPeaks = peaks.filter { it >= lowerStart }
        val walkableFgStart = (height * 0.70f).toInt()
        if (lowerPeaks.size < 4 ||
            lowerPeaks.last() < (height * 0.78f).toInt() ||
            lowerPeaks.count { it >= walkableFgStart } < 2
        ) {
            return 0
        }

        val gaps = FloatArray(lowerPeaks.size - 1)
        var gapMean = 0f
        var maxGap = 0f
        for (i in gaps.indices) {
            val g = (lowerPeaks[i + 1] - lowerPeaks[i]).toFloat() / height.toFloat()
            gaps[i] = g
            gapMean += g
            if (g > maxGap) maxGap = g
        }
        gapMean /= gaps.size.coerceAtLeast(1)
        var gapVar = 0f
        for (g in gaps) {
            val d = g - gapMean
            gapVar += d * d
        }
        val gapCv =
            kotlin.math.sqrt(gapVar / gaps.size.coerceAtLeast(1)) / gapMean.coerceAtLeast(1e-4f)
        if (maxGap > 0.22f || gapCv > 0.38f) return 0

        // Perspective non-shrinkage: foreground (lower) step pitch must be >= 0.95x upper step pitch
        if (gaps.size >= 3) {
            val halfIdx = (gaps.size / 2).coerceAtLeast(1)
            val upperSorted = gaps.copyOfRange(0, halfIdx).sorted()
            val lowerSorted = gaps.copyOfRange(halfIdx, gaps.size).sorted()
            val upperMedian = upperSorted[upperSorted.size / 2]
            val lowerMedian = lowerSorted[lowerSorted.size / 2]
            if (lowerMedian < upperMedian * 0.95f) return 0
        }

        // Reject wall rolling-shutter ribs sitting above a flat asphalt street in [0.83..0.96]
        val hasStepInBottomBand = lowerPeaks.any { it >= (height * 0.83f).toInt() }
        if (!hasStepInBottomBand &&
            isUniformRoadwayBelowBase(luma, chroma, width, height, baseYNorm = 0.78f)
        ) {
            return 0
        }

        // Stone/concrete/tile steps have low chroma (< 0.25), excluding high-chroma wooden bench slats
        var chromaSum = 0f
        var cCnt = 0
        for (y in lowerPeaks.first()..lowerPeaks.last() step 2) {
            for (x in x0..x1 step 2) {
                chromaSum += chroma[y * width + x]
                cCnt++
            }
        }
        if (cCnt > 0 && (chromaSum / cCnt) > 0.25f) return 0

        return lowerPeaks.size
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
            "her_tree_trunk_peek",
            "her_doorway_peek_lean",
            "her_motorbike_hip_lean" -> propCx > anchorCx

            "her_car_window_portrait",
            "him_car_window_portrait",
            "her_bicycle_basket_stand",
            "her_cafe_chair_table_sit",
            "him_cafe_chair_table_sit",
            "her_sidewalk_stool_coffee",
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
