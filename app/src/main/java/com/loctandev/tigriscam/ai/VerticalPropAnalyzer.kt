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
    val portalRightJambX: Float? = null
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
        var foliageCount = 0
        var blossomXSum = 0f
        var blossomYSum = 0f
        for (i in 0 until width * height) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
            chroma[i] = max(r, max(g, b)) - min(r, min(g, b))
            // Detect magenta/pink/coral/rose blossoms + green foliage leaves
            if (r >= 0.44f && r > g * 1.28f && (r - g) >= 0.14f && b >= g * 0.72f) {
                blossomCount++
                blossomXSum += (i % width).toFloat() / width.toFloat()
                blossomYSum += (i / width).toFloat() / height.toFloat()
            } else if (g >= 0.24f && g > r * 1.08f && g > b * 1.15f) {
                foliageCount++
            }
        }
        val totalPx = (width * height).coerceAtLeast(1)
        val hasFloralCluster =
            (blossomCount.toFloat() / totalPx) >= 0.038f &&
                (foliageCount.toFloat() / totalPx) >= 0.035f
        val floralCx = if (hasFloralCluster && blossomCount > 0) {
            (blossomXSum / blossomCount).coerceIn(MIN_X_FRACTION, MAX_X_FRACTION)
        } else {
            null
        }
        val floralCy = if (hasFloralCluster && blossomCount > 0) {
            (blossomYSum / blossomCount).coerceIn(0.10f, 0.95f)
        } else {
            null
        }
        val hasCrosswalkStripes = detectLowerZebraCrosswalk(luma, chroma, width, height)
        val stairRiserCount = estimateStairRiserCount(luma, chroma, width, height)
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

        var bestX = -1
        var bestPeak = 0f
        var bestRawProminence = 0f
        val poleMinX = max(xStart + wideHalf, (width * 0.18f).toInt())
        val poleMaxX = min(xEnd - wideHalf, (width * 0.82f).toInt())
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

        if (bestX < 0) {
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

        val (measuredBaseY, measuredWidthFrac) = measurePropBaseAndWidth(
            luma = luma,
            width = width,
            height = height,
            centerX = bestX,
            fallbackGroundY = groundLineY
        )

        val normalizedScore = (max(bestRawProminence, bestPeak) * 2.15f).coerceIn(0f, 1f)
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
            candidateCx = candidateCx,
            propBaseY = measuredBaseY,
            propWidthFraction = measuredWidthFrac,
            groundLineY = groundLineY,
            hasFloralCluster = hasFloralCluster,
            floralCx = floralCx,
            floralCy = floralCy,
            hasCrosswalkStripes = hasCrosswalkStripes && normalizedScore < 0.46f,
            stairRiserCount = stairRiserCount
        )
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
        // Recessed cafe/shop interior is darker than the sunlit exterior doorframe/wall
        if (interiorLuma > 0.50f || interiorLuma > outerWallLuma * 0.96f) return null

        return (bestLeftX.toFloat() / width.toFloat()) to (bestRightX.toFloat() / width.toFloat())
    }

    private fun measurePropBaseAndWidth(
        luma: FloatArray,
        width: Int,
        height: Int,
        centerX: Int,
        fallbackGroundY: Float
    ): Pair<Float, Float> {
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

        // Only expand beyond ~10% frame width if BOTH inner edges are smooth (inside a wide close pillar)
        val (leftEdgePeakX, rightEdgePeakX) = if (
            innerLeftStrength >= 0.042f || innerRightStrength >= 0.042f
        ) {
            innerLeftX to innerRightX
        } else {
            scanEdgeRange(outerHalfScan)
        }
        val rawSpanPx = (rightEdgePeakX - leftEdgePeakX).coerceAtLeast(3)
        val widthFrac = (rawSpanPx.toFloat() / width.toFloat()).coerceIn(0.022f, 0.22f)

        // 2. Trace trunk edges downward to find the lowest sustained ground-contact row on pavement
        var lastTrunkRow = (height * 0.85f).toInt()
        val edgeCheckLeft = leftEdgePeakX.coerceIn(3, width - 4)
        val edgeCheckRight = rightEdgePeakX.coerceIn(3, width - 4)
        var anySustainedBelowMid = false
        fun hasVerticalEdgeNear(cx: Int, row: Int): Boolean {
            for (dx in -1..1) {
                val idx = row * width + (cx + dx)
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gx >= 0.048f && gx >= gy * 0.90f) return true
            }
            return false
        }
        var gapRows = 0
        for (y in (midY0 + 1) until botY1) {
            var activeNeighbors = 0
            for (dy in -1..1) {
                if (hasVerticalEdgeNear(edgeCheckLeft, y + dy) ||
                    hasVerticalEdgeNear(edgeCheckRight, y + dy)
                ) {
                    activeNeighbors++
                }
            }
            if (activeNeighbors >= 2) {
                lastTrunkRow = y
                anySustainedBelowMid = true
                gapRows = 0
            } else if (y >= (height * 0.78f).toInt()) {
                gapRows++
                if (gapRows >= 4) break
            }
        }
        val tracedBaseY = (lastTrunkRow.toFloat() / height.toFloat()).coerceIn(0.72f, 0.96f)
        val resolvedBaseY = if (anySustainedBelowMid && tracedBaseY >= 0.82f) {
            tracedBaseY
        } else {
            max(tracedBaseY, fallbackGroundY).coerceIn(0.76f, 0.95f)
        }
        return resolvedBaseY to widthFrac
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
        return zebraCols >= 2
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
        // Require >= 4 periodic horizontal risers reaching the walkable lower ground plane (y >= 0.68)
        val lowerStart = (height * 0.38f).toInt()
        val lowerPeaks = peaks.filter { it >= lowerStart }
        if (lowerPeaks.size < 4 || lowerPeaks.last() < (height * 0.68f).toInt()) return 0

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
            "her_doorway_peek_lean",
            "her_motorbike_hip_lean" -> propCx > anchorCx

            "her_car_window_portrait",
            "her_bicycle_basket_stand",
            "her_cafe_chair_table_sit",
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
