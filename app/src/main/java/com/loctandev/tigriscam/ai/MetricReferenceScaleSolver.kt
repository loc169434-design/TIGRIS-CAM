package com.loctandev.tigriscam.ai

import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tan

/**
 * 14 canonical physical reference objects ("Thước đo vật chuẩn ngoài đời thực") matching
 * `REF_ANCHOR_CLASSES` in `TigrisDirectorNet v11`, each tied to a real-world metric dimension in
 * meters so apparent human height and camera-to-subject distance `Z (m)` can be deduced directly
 * regardless of lens focal length or zoom ratio.
 */
enum class ReferenceAnchorKind(val index: Int, val canonicalMeters: Float, val labelVi: String) {
    CONCRETE_UTILITY_POLE(index = 0, canonicalMeters = 0.25f, labelVi = "Cột điện ~25cm"),
    STREET_LAMP_POST(index = 1, canonicalMeters = 0.16f, labelVi = "Trụ đèn ~16cm"),
    DOORWAY_ENTRANCE(index = 2, canonicalMeters = 2.10f, labelVi = "Cửa chính ~2.1m"),
    GROUND_WINDOW_SHUTTER(index = 3, canonicalMeters = 1.25f, labelVi = "Cửa sổ ~1.25m"),
    STAIR_RISER_FLIGHT(index = 4, canonicalMeters = 0.165f, labelVi = "Bậc thang ~16.5cm"),
    BALCONY_RAILING_LEDGE(index = 5, canonicalMeters = 1.05f, labelVi = "Lan can ~1.05m"),
    LOW_WALL_CURB_BENCH(index = 6, canonicalMeters = 0.45f, labelVi = "Bệ tường ~45cm"),
    SCOOTER_MOTORBIKE(index = 7, canonicalMeters = 1.12f, labelVi = "Xe máy ~1.12m"),
    BICYCLE_FRAME(index = 8, canonicalMeters = 1.00f, labelVi = "Xe đạp ~1.0m"),
    CAR_VEHICLE(index = 9, canonicalMeters = 1.48f, labelVi = "Ô tô ~1.48m"),
    STANDARD_CHAIR_BENCH(index = 10, canonicalMeters = 0.82f, labelVi = "Ghế tựa ~82cm"),
    LOW_SIDEWALK_STOOL(index = 11, canonicalMeters = 0.36f, labelVi = "Ghế thấp ~36cm"),
    CAFE_WORK_TABLE(index = 12, canonicalMeters = 0.73f, labelVi = "Bàn cafe ~73cm"),
    CROSSWALK_STRIPE_BAND(index = 13, canonicalMeters = 0.45f, labelVi = "Vạch phố ~45cm"),
    FULL_LENGTH_MIRROR(index = 14, canonicalMeters = 2.25f, labelVi = "Gương đứng ~2.25m"),
    POTTED_PLANT_PLANTER(index = 15, canonicalMeters = 1.05f, labelVi = "Chậu cây ~1.05m");

    companion object {
        fun fromIndex(index: Int): ReferenceAnchorKind? = entries.firstOrNull { it.index == index }
    }
}

/**
 * Single physical reference ruler observed in the current camera frame.
 */
data class MetricReferenceRuler(
    val kind: ReferenceAnchorKind,
    val confidence: Float,
    val cx: Float,
    val footY: Float,
    val observedSizeNorm: Float,
    val impliedHumanHeightAtRef: Float,
    val realMeters: Float = kind.canonicalMeters
)

/**
 * Mirror-scene geometric analysis combining:
 * 1. Reflected reference-object perspective projection (`cây / chậu bông / ghế trong gương` ->
 *    `mép dưới gương`) to deduce the true physical height of the mirror glass [mirrorHeightMeters],
 * 2. Pinterest 2-style subject framing:
 *    - Style 1 (Framed Full-Body Shot, `1.0x..1.55x`): subject stands on the real floor right in
 *      front of `mép dưới gương` (`[reflectedFootY] >= bottomY`) scaled by `H_human / H_mirror`,
 *    - Style 2 (Close Waist-Up Mirror Selfie, `>= 1.60x`): waist-up crop flush with bottom edge.
 */
data class MirrorReflectionAnalysis(
    val leftX: Float,
    val topY: Float,
    val rightX: Float,
    val bottomY: Float,
    val mirrorHeightMeters: Float,
    val mirrorDistanceMeters: Float,
    val subjectDistanceMeters: Float,
    val virtualSubjectDistanceMeters: Float,
    val reflectedHumanBodyH: Float,
    val reflectedFootY: Float,
    val isCloseHalfBodyMirror: Boolean,
    val reflectedPropNameVi: String? = null,
    val reflectedPropBehindUserMeters: Float? = null,
    val mirrorBadgeVi: String
)

/**
 * Calibrated metric scale, camera-to-subject physical distance in meters, and reference-informed
 * scene distribution produced by [MetricReferenceScaleSolver].
 */
data class MetricScaleCalibration(
    val calibratedBodyH: Float,
    val estimatedDistanceMeters: Float,
    val horizonY: Float,
    val primaryRuler: MetricReferenceRuler?,
    val detectedRulers: List<MetricReferenceRuler>,
    val refinedSceneProbabilities: List<Float>,
    val refinedTopSceneIndex: Int,
    val distanceBadgeVi: String
)

/**
 * Pure-JVM Canonical Reference-Object Metric Scale & Scene Engine:
 * 1. Extracts unclipped physical reference rulers from MediaPipe object boxes, structural
 *    architectural edges (pole base width, doorway lintel+jambs, window frames, stair riser pitch,
 *    balcony railings), and `TigrisDirectorNet v11`'s 20-D `metric_ref_out` head.
 * 2. Projects each reference object's implied human height to the subject's ground contact
 *    `targetFootY` via perspective ground-plane horizon scaling and takes the median consensus.
 * 3. Computes physical camera distance `Z (meters)` and re-scores `SCENE_CLASSES` using physical
 *    object co-occurrence evidence.
 */
object MetricReferenceScaleSolver {
    const val REF_CLASS_COUNT = 16
    const val LEGACY_REF_CLASS_COUNT = 14
    const val REF_GEOM_COUNT = 6
    const val METRIC_REF_OUT_DIM = REF_CLASS_COUNT + REF_GEOM_COUNT
    const val LEGACY_METRIC_REF_OUT_DIM = LEGACY_REF_CLASS_COUNT + REF_GEOM_COUNT

    private const val PORTRAIT_VIEWPORT_ASPECT = 0.68f
    private const val DEFAULT_VERTICAL_FOCAL_NORM = 1.04f
    private const val UNCLIPPED_MIN_EDGE = 0.025f
    private const val UNCLIPPED_MAX_EDGE = 0.975f
    private const val MIN_BODY_H = 0.12f
    private const val MAX_BODY_H = 0.93f

    private const val HER_HEIGHT_M = 1.63f
    private const val HIM_HEIGHT_M = 1.72f
    private const val DUO_HEIGHT_M = 1.69f
    private const val CREW_HEIGHT_M = 1.70f
    private const val STANDING_MIRROR_HEIGHT_M = 2.15f
    private const val STANDING_MIRROR_WIDTH_M = 0.65f
    private const val REFLECTED_INDOOR_PLANT_HEIGHT_M = 1.24f
    private const val SUBJECT_STEP_IN_FRONT_OF_MIRROR_M = 0.38f

    // Per-ruler sigmoid thresholds calibrated strictly on held-out `val.jsonl` (`TigrisDirectorNet v18`)
    private val VAL_CALIBRATED_RULER_THRESHOLDS =
        floatArrayOf(
            0.55f, // CONCRETE_UTILITY_POLE
            0.49f, // STREET_LAMP_POST
            0.58f, // DOORWAY_ENTRANCE
            0.58f, // GROUND_WINDOW_SHUTTER
            0.55f, // STAIR_RISER_FLIGHT
            0.46f, // BALCONY_RAILING_LEDGE
            0.55f, // LOW_WALL_CURB_BENCH
            0.58f, // SCOOTER_MOTORBIKE
            0.55f, // BICYCLE_FRAME
            0.58f, // CAR_VEHICLE
            0.40f, // STANDARD_CHAIR_BENCH
            0.52f, // LOW_SIDEWALK_STOOL
            0.55f, // CAFE_WORK_TABLE
            0.58f, // CROSSWALK_STRIPE_BAND
            0.52f, // FULL_LENGTH_MIRROR
            0.55f // POTTED_PLANT_PLANTER
        )

    private fun calibratedThresholdForRuler(index: Int): Float =
        VAL_CALIBRATED_RULER_THRESHOLDS.getOrElse(index) { 0.48f }

    /**
     * Deduces true physical mirror height `H_kính (m)` from objects reflected inside the glass
     * (`cây / chậu bông / ghế`) projected forward to `mép dưới gương`, then places the subject
     * standing on the real floor right in front of `mép gương` (Pinterest Framed Full-Body Shot)
     * or flush waist-up when zoomed in (`>= 1.60x`, Pinterest Mirror Selfie).
     */
    fun analyzeMirrorReflectionOptics(
        verticalProp: VerticalPropDetection,
        detectedObjects: List<DetectedSceneObject>,
        argbPixels: IntArray? = null,
        width: Int = 0,
        height: Int = 0,
        subjectGroupCode: Int = 0,
        zoomRatio: Float = 1.0f,
        pitchDeg: Float = 0f
    ): MirrorReflectionAnalysis {
        val leftX = (verticalProp.portalLeftJambX ?: 0.30f).coerceIn(0.03f, 0.46f)
        val rightX = (verticalProp.portalRightJambX ?: 0.70f).coerceIn(leftX + 0.22f, 0.97f)
        val rawTop = verticalProp.mirrorTopY ?: 0.08f
        val rawBottom = verticalProp.mirrorBottomY ?: 0.86f
        val topClipped = rawTop <= 0.02f
        val bottomClipped = rawBottom >= 0.975f
        val topY = rawTop.coerceIn(0.0f, 0.40f)
        val bottomY = rawBottom.coerceIn(topY + 0.40f, 1.0f)

        // 1. Reconstruct full unclipped normalized vertical span of the mirror frame
        val mirrorW = (rightX - leftX).coerceIn(0.22f, 0.94f)
        val measuredH = (bottomY - topY).coerceIn(0.40f, 1.0f)
        val widthImpliedMirrorH =
            mirrorW * PORTRAIT_VIEWPORT_ASPECT *
                (STANDING_MIRROR_HEIGHT_M / STANDING_MIRROR_WIDTH_M)
        val fullMirrorH = if (!topClipped && !bottomClipped) {
            0.70f * measuredH + 0.30f * widthImpliedMirrorH
        } else {
            max(measuredH, widthImpliedMirrorH)
        }.coerceIn(0.30f, 2.60f)
        val (virtualTop, virtualBottom) = when {
            !topClipped && !bottomClipped -> topY to bottomY
            topClipped && !bottomClipped -> (bottomY - fullMirrorH) to bottomY
            !topClipped && bottomClipped -> topY to (topY + fullMirrorH)
            else -> (0.5f - 0.5f * fullMirrorH) to (0.5f + 0.5f * fullMirrorH)
        }

        val imuHorizon = 0.45f + tan(Math.toRadians(pitchDeg.toDouble())).toFloat() * 0.52f
        val horizonY = (0.5f + (imuHorizon - 0.5f) * zoomRatio.coerceAtLeast(1.0f))
            .coerceIn(virtualTop + 0.10f * fullMirrorH, virtualBottom - 0.15f * fullMirrorH)

        // 2. Locate reflected reference object (`cây / chậu bông / ghế`) inside `[leftX..rightX]`
        var bestPropLabel: String? = null
        var bestPropTopY = 0f
        var bestPropFootY = 0f
        var bestPropRealM = REFLECTED_INDOOR_PLANT_HEIGHT_M

        val reflectedCandidates = detectedObjects.filter { obj ->
            obj.score >= 0.24f &&
                obj.centerX in (leftX + 0.02f)..(rightX - 0.02f) &&
                obj.bottom in (horizonY + 0.02f)..(virtualBottom - 0.01f) &&
                obj.height >= 0.05f &&
                obj.category in
                setOf("potted plant", "vase", "bench", "chair", "couch", "dining table")
        }
        val bestObj = reflectedCandidates.firstOrNull { it.category == "potted plant" }
            ?: reflectedCandidates.maxByOrNull { it.score }
        if (bestObj != null) {
            when (bestObj.category) {
                "potted plant" -> {
                    bestPropLabel = "Chậu cây"
                    bestPropRealM = REFLECTED_INDOOR_PLANT_HEIGHT_M
                }

                "vase" -> {
                    bestPropLabel = "Bình hoa"
                    bestPropRealM = 0.45f
                }

                "bench" -> {
                    bestPropLabel = "Ghế dài"
                    bestPropRealM = 0.48f
                }

                "dining table" -> {
                    bestPropLabel = "Bàn"
                    bestPropRealM = 0.73f
                }

                else -> {
                    bestPropLabel = "Ghế"
                    bestPropRealM = 0.82f
                }
            }
            bestPropTopY = bestObj.top
            bestPropFootY = bestObj.bottom
        } else if (verticalProp.reflectedPlantTopY != null &&
            verticalProp.reflectedPlantFootY != null
        ) {
            bestPropLabel = "Chậu cây"
            bestPropRealM = REFLECTED_INDOOR_PLANT_HEIGHT_M
            bestPropTopY = verticalProp.reflectedPlantTopY
            bestPropFootY = verticalProp.reflectedPlantFootY
        } else if (argbPixels != null &&
            width >= 32 &&
            height >= 32 &&
            argbPixels.size >= width * height
        ) {
            val px0 = ((leftX + 0.03f) * width).toInt().coerceIn(2, width - 4)
            val px1 = ((rightX - 0.03f) * width).toInt().coerceIn(px0 + 2, width - 3)
            val py0 = (max(virtualTop, 0f) * height).toInt().coerceIn(2, height - 4)
            val py1 = (min(virtualBottom, 1f) * height).toInt().coerceIn(py0 + 2, height - 3)
            val inv255 = 1f / 255f
            val foliageYs = mutableListOf<Int>()
            val foliageXs = mutableListOf<Int>()
            for (y in py0..py1) {
                for (x in px0..px1) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    val lum = 0.299f * r + 0.587f * g + 0.114f * b
                    if (g >= r * 0.93f && g > b * 1.08f && lum in 0.03f..0.36f) {
                        foliageYs += y
                        foliageXs += x
                    }
                }
            }
            if (foliageYs.size >= 28) {
                foliageYs.sort()
                foliageXs.sort()
                val yLow = foliageYs[(foliageYs.size * 0.05f).toInt()]
                val yHigh = foliageYs[(foliageYs.size * 0.95f).toInt()]
                val canopyH = (yHigh - yLow).toFloat() / height.toFloat()
                val canopyW = (
                    foliageXs[(foliageXs.size * 0.95f).toInt()] -
                        foliageXs[(foliageXs.size * 0.05f).toInt()]
                    ).toFloat() / width.toFloat()
                if (canopyH in 0.022f..0.32f && canopyW in 0.025f..0.32f) {
                    val bandX0 = foliageXs[(foliageXs.size * 0.05f).toInt()]
                    val bandX1 = foliageXs[(foliageXs.size * 0.95f).toInt()]
                    bestPropTopY = yLow.toFloat() / height.toFloat()
                    bestPropFootY = scanPotFloorContactY(
                        luma = argbPixels,
                        width = width,
                        height = height,
                        x0 = bandX0,
                        x1 = bandX1,
                        startY = yHigh,
                        endY = (min(virtualBottom, 0.99f) * height).toInt()
                    ) ?: (yHigh.toFloat() / height + 0.85f * canopyH)
                    bestPropLabel = "Chậu cây"
                    bestPropRealM = REFLECTED_INDOOR_PLANT_HEIGHT_M
                }
            }
        }

        // 3. Project the reflected object forward from `bestPropFootY` to `mép dưới gương`
        //    (`virtualBottom`) to deduce the true physical height of the mirror glass `H_kính (m)`!
        val propHeightNorm = (bestPropFootY - bestPropTopY).coerceAtLeast(0f)
        val deducedMirrorHeightM = if (bestPropLabel != null &&
            propHeightNorm >= 0.045f &&
            bestPropFootY > horizonY + 0.03f
        ) {
            val dyProp = (bestPropFootY - horizonY).coerceAtLeast(0.06f)
            val dyMirrorBase = (virtualBottom - horizonY).coerceAtLeast(dyProp)
            val scaleToMirrorPlane = (dyMirrorBase / dyProp).coerceIn(1.00f, 3.30f)
            val propHeightAtMirrorNorm = (propHeightNorm * scaleToMirrorPlane).coerceAtLeast(0.08f)
            val rawMirrorM = bestPropRealM * (fullMirrorH / propHeightAtMirrorNorm)
            (0.80f * rawMirrorM + 0.20f * STANDING_MIRROR_HEIGHT_M).coerceIn(1.80f, 2.75f)
        } else {
            STANDING_MIRROR_HEIGHT_M
        }

        val effFocal = DEFAULT_VERTICAL_FOCAL_NORM * zoomRatio.coerceAtLeast(0.55f)
        val mirrorDistM =
            ((effFocal * deducedMirrorHeightM) / fullMirrorH).coerceIn(1.10f, 6.50f)
        val virtualSubjectDistM = (2.0f * mirrorDistM).coerceIn(2.20f, 13.0f)

        // 4. Pinterest 2-Style Subject Placement:
        //    - Style 1 (`1.0x..1.55x`, `mép dưới gương` visible): Person stands ON THE REAL FLOOR
        //      right in front of `mép dưới gương` (`footY >= virtualBottom`, never floating deep
        //      inside the reflected corridor!) with height scaled by `H_human / H_kính`.
        //    - Style 2 (`>= 1.60x` or very close mirror): Waist-up mirror selfie flush at bottom.
        val humanM = humanHeightMetersForGroup(subjectGroupCode)
        val isCloseHalfBody =
            zoomRatio >= 1.60f ||
                mirrorDistM <= 1.48f ||
                (topClipped && bottomClipped) ||
                virtualBottom > 1.03f

        val subjectBodyH: Float
        val subjectFootY: Float
        val subjectDistM: Float
        if (isCloseHalfBody) {
            subjectDistM = (mirrorDistM - 0.35f).coerceAtLeast(0.90f)
            subjectFootY = 0.985f
            subjectBodyH = (0.52f + 0.10f * (zoomRatio - 1.50f).coerceAtLeast(0f))
                .coerceIn(0.54f, 0.72f)
        } else {
            val desiredStepFrontM = SUBJECT_STEP_IN_FRONT_OF_MIRROR_M
            val rawSubjDist = (mirrorDistM - desiredStepFrontM).coerceAtLeast(1.00f)
            val rawForwardScale = (mirrorDistM / rawSubjDist).coerceIn(1.03f, 1.18f)
            val dyMirrorBase = (virtualBottom - horizonY).coerceAtLeast(0.10f)
            val rawFrontFootY = horizonY + dyMirrorBase * rawForwardScale
            val minFrontFootY = min(0.958f, max(0.76f, virtualBottom + 0.015f))
            subjectFootY = rawFrontFootY.coerceIn(minFrontFootY, 0.968f)
            val effForwardScale = ((subjectFootY - horizonY) / dyMirrorBase).coerceIn(1.00f, 1.20f)
            subjectDistM = (mirrorDistM / effForwardScale).coerceIn(1.00f, 6.20f)
            val maxHeadroomBodyH = (subjectFootY - 0.23f).coerceIn(0.34f, 0.72f)
            subjectBodyH = min(
                fullMirrorH * (humanM / deducedMirrorHeightM) * effForwardScale,
                maxHeadroomBodyH
            ).coerceIn(0.32f, 0.72f)
        }

        var reflectedPropBehindM: Float? = null
        if (bestPropLabel != null && bestPropFootY > horizonY + 0.03f) {
            val dyMirrorBase = (virtualBottom - horizonY).coerceAtLeast(0.08f)
            val opticalPropM = mirrorDistM * dyMirrorBase / (bestPropFootY - horizonY)
            reflectedPropBehindM = (opticalPropM - mirrorDistM).coerceIn(0.4f, 9.0f)
        }

        val hGlassStr = String.format(Locale.US, "%.1fm", deducedMirrorHeightM)
        val subjDistStr = String.format(Locale.US, "%.1fm", subjectDistM)
        val stylePrefix = if (isCloseHalfBody) "Soi gương" else "Trước gương"
        val badge = "$stylePrefix · Kính ~$hGlassStr · Cách ~$subjDistStr"

        return MirrorReflectionAnalysis(
            leftX = leftX,
            topY = max(0f, virtualTop),
            rightX = rightX,
            bottomY = min(1f, virtualBottom),
            mirrorHeightMeters = deducedMirrorHeightM,
            mirrorDistanceMeters = mirrorDistM,
            subjectDistanceMeters = subjectDistM,
            virtualSubjectDistanceMeters = virtualSubjectDistM,
            reflectedHumanBodyH = subjectBodyH,
            reflectedFootY = subjectFootY,
            isCloseHalfBodyMirror = isCloseHalfBody,
            reflectedPropNameVi = bestPropLabel,
            reflectedPropBehindUserMeters = reflectedPropBehindM,
            mirrorBadgeVi = badge
        )
    }

    /**
     * Finds where a reflected potted plant's trunk + pot meets the uniform reflected floor by
     * walking down a column band below the foliage while rows stay textured (pot edges, shadow).
     */
    private fun scanPotFloorContactY(
        luma: IntArray,
        width: Int,
        height: Int,
        x0: Int,
        x1: Int,
        startY: Int,
        endY: Int
    ): Float? {
        val bx0 = (x0 - 2).coerceIn(1, width - 3)
        val bx1 = (x1 + 2).coerceIn(bx0 + 2, width - 2)
        val y0 = (startY + 1).coerceIn(1, height - 3)
        val y1 = endY.coerceIn(y0 + 4, height - 2)
        if (y1 - y0 < 6) return null
        val inv255 = 1f / 255f
        fun l(x: Int, y: Int): Float {
            val p = luma[y * width + x]
            return (
                0.299f * ((p ushr 16) and 0xFF) + 0.587f * ((p ushr 8) and 0xFF) +
                    0.114f * (p and 0xFF)
                ) * inv255
        }
        val rowTex = FloatArray(y1 - y0 + 1)
        val rowMean = FloatArray(y1 - y0 + 1)
        for (y in y0..y1) {
            var s = 0f
            var m = l(bx0, y)
            for (x in bx0 + 1..bx1) {
                s += abs(l(x, y) - l(x - 1, y))
                m += l(x, y)
            }
            rowTex[y - y0] = s / (bx1 - bx0).coerceAtLeast(1)
            rowMean[y - y0] = m / (bx1 - bx0 + 1)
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
            // Trunk/pot rows are either textured or clearly darker/brighter than the floor
            if (rowTex[i] > thr || abs(rowMean[i] - floorMean) > 0.10f) {
                lastActive = i
                gap = 0
            } else {
                gap++
                if (gap > 4 && lastActive >= 0) break
                if (gap > 6) break
            }
        }
        if (lastActive < 2) return null
        return (y0 + lastActive).toFloat() / height
    }

    fun humanHeightMetersForGroup(subjectGroupCode: Int): Float = when (subjectGroupCode) {
        1 -> HIM_HEIGHT_M
        2 -> DUO_HEIGHT_M
        3 -> CREW_HEIGHT_M
        else -> HER_HEIGHT_M
    }

    /**
     * Projects human height [refImpliedH] measured at [refFootY] onto [targetFootY] along the
     * ground plane relative to [horizonY].
     */
    fun projectHeightViaGroundHorizon(
        refImpliedH: Float,
        refFootY: Float,
        targetFootY: Float,
        horizonY: Float
    ): Float {
        val denom = (refFootY - horizonY).coerceAtLeast(0.07f)
        val numer = (targetFootY - horizonY).coerceAtLeast(0.07f)
        val ratio = (numer / denom).coerceIn(0.48f, 2.15f)
        return (refImpliedH * ratio).coerceIn(MIN_BODY_H, MAX_BODY_H)
    }

    /**
     * Estimates physical distance in meters from camera lens to subject given [bodyHeightNorm].
     */
    fun estimateCameraDistanceMeters(
        bodyHeightNorm: Float,
        subjectGroupCode: Int = 0,
        zoomRatio: Float = 1.0f
    ): Float {
        val humanM = humanHeightMetersForGroup(subjectGroupCode)
        val effFocal = DEFAULT_VERTICAL_FOCAL_NORM * zoomRatio.coerceAtLeast(0.55f)
        val zMeters = (effFocal * humanM) / bodyHeightNorm.coerceAtLeast(0.10f)
        return zMeters.coerceIn(1.0f, 16.0f)
    }

    /**
     * Calibrates metric human height, camera distance (m), and scene probabilities for the frame.
     */
    fun calibrate(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        detectedObjects: List<DetectedSceneObject>,
        verticalProp: VerticalPropDetection,
        perspectiveGeometry: PerspectiveGeometry,
        neuralBodyH: Float,
        targetFootY: Float,
        pitchDeg: Float,
        zoomRatio: Float,
        subjectGroupCode: Int,
        rawSceneProbabilities: List<Float>,
        metricRefOut20: FloatArray? = null,
        hasRealPersonInFrame: Boolean = false,
        neuralAffordanceKind: AffordanceKind? = null
    ): MetricScaleCalibration {
        val humanM = humanHeightMetersForGroup(subjectGroupCode)
        val safeNeuralH = neuralBodyH.coerceIn(MIN_BODY_H, MAX_BODY_H)
        val safeFootY = targetFootY.coerceIn(0.56f, 0.985f)

        val horizonY = resolveHorizonY(
            metricRefOut20 = metricRefOut20,
            perspectiveGeometry = perspectiveGeometry,
            pitchDeg = pitchDeg
        )

        val vehicleSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("vehicle_motorbike_side")
        val vehicleSceneProb = if (vehicleSceneIdx in rawSceneProbabilities.indices) {
            rawSceneProbabilities[vehicleSceneIdx]
        } else {
            0f
        }
        val neuralScooterProb = if (
            metricRefOut20 != null &&
            metricRefOut20.size > ReferenceAnchorKind.SCOOTER_MOTORBIKE.index
        ) {
            sigmoidScalar(metricRefOut20[ReferenceAnchorKind.SCOOTER_MOTORBIKE.index])
        } else {
            0f
        }
        val hasNeuralScooterContext =
            neuralAffordanceKind == AffordanceKind.VEHICLE_SIDE ||
                vehicleSceneProb >= 0.12f ||
                neuralScooterProb >= 0.28f

        val activeMirrorLeft =
            if (verticalProp.hasFullLengthMirrorFrame) verticalProp.portalLeftJambX else null
        val activeMirrorRight =
            if (verticalProp.hasFullLengthMirrorFrame) verticalProp.portalRightJambX else null
        val activeVerticalPropCx =
            verticalProp.propCx?.takeIf {
                verticalProp.propScore >= VerticalPropDetection.DETECTION_THRESHOLD
            }
        val objectRulers = extractObjectBoxRulers(
            detectedObjects = detectedObjects,
            humanHeightM = humanM,
            targetFootY = safeFootY,
            hasNeuralScooterContext = hasNeuralScooterContext,
            mirrorLeftX = activeMirrorLeft,
            mirrorRightX = activeMirrorRight,
            verticalPropCx = activeVerticalPropCx
        )
        val hasPixelFrame =
            argbPixels != null &&
                width >= 32 &&
                height >= 32 &&
                argbPixels.size >= width * height
        val archRulers = if (hasPixelFrame) {
            scanArchitecturalRulers(
                argbPixels = argbPixels!!,
                width = width,
                height = height,
                verticalProp = verticalProp,
                horizonY = horizonY,
                humanHeightM = humanM,
                hasRealPersonInFrame = hasRealPersonInFrame
            )
        } else {
            extractFallbackPropRulers(verticalProp, humanM)
        }
        val vetoFalseStairRiser = hasPixelFrame && verticalProp.stairRiserCount < 4
        val vetoFalseCrosswalk = hasPixelFrame && !verticalProp.hasCrosswalkStripes
        val neuralRulers = decodeNeuralMetricRulers(
            metricRefOut20 = metricRefOut20,
            vetoFalseStairRiser = vetoFalseStairRiser,
            vetoFalseCrosswalk = vetoFalseCrosswalk
        )

        val allRulers = buildList {
            addAll(objectRulers)
            addAll(archRulers)
            addAll(neuralRulers)
        }.sortedByDescending { it.confidence }

        val hasVehicleBox = detectedObjects.any {
            it.category in setOf("car", "motorcycle", "bicycle", "bus", "truck") &&
                it.score >= 0.28f
        }
        val mountainVistaStrength = if (
            !verticalProp.isDetected &&
            !verticalProp.hasFullLengthMirrorFrame &&
            !verticalProp.hasForegroundDoorwayPortal &&
            !verticalProp.hasCrosswalkStripes &&
            !hasVehicleBox
        ) {
            AestheticHarmonyAnalyzer.analyzePixels(
                argbPixels = argbPixels,
                width = width,
                height = height,
                topSceneId = "mountain_scenic_view",
                affordanceKind = AffordanceKind.FREE_STANDING,
                baseAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.60f, h = safeNeuralH)
            ).mountainVistaStrength
        } else {
            0f
        }
        val beachSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("waterfront_beach")
        val rawBeachProb = if (beachSceneIdx in rawSceneProbabilities.indices) {
            rawSceneProbabilities[beachSceneIdx]
        } else {
            0f
        }
        val preliminaryTopIdx = rawSceneProbabilities.indices.maxByOrNull {
            rawSceneProbabilities[it]
        } ?: 0
        val preliminaryTopScene =
            DirectorTaxonomy.SCENE_CLASSES.getOrElse(preliminaryTopIdx) { "" }
        val coastalScale = if (
            !hasRealPersonInFrame &&
            objectRulers.isEmpty() &&
            !verticalProp.isDetected &&
            !verticalProp.hasFullLengthMirrorFrame &&
            !verticalProp.hasForegroundDoorwayPortal &&
            !verticalProp.hasCrosswalkStripes &&
            verticalProp.stairRiserCount < 4 &&
            !hasVehicleBox
        ) {
            scanCoastalOrWideLandscapeScale(
                argbPixels = argbPixels,
                width = width,
                height = height,
                topSceneName = preliminaryTopScene,
                rawBeachProb = rawBeachProb,
                zoomRatio = zoomRatio
            )
        } else {
            null
        }
        val refinedScenes = refineSceneProbabilities(
            baseProbabilities = rawSceneProbabilities,
            rulers = allRulers,
            neuralMetricRef20 = metricRefOut20,
            hasForegroundDoorwayPortal = verticalProp.hasForegroundDoorwayPortal,
            hasFullLengthMirrorFrame = verticalProp.hasFullLengthMirrorFrame,
            hasCrosswalkStripes = verticalProp.hasCrosswalkStripes,
            hasFloralCluster = verticalProp.hasFloralCluster,
            mountainVistaStrength = mountainVistaStrength,
            coastalStrength = coastalScale?.confidence ?: 0f,
            hasVerticalPropDetected = verticalProp.isDetected,
            vetoFalseStairRiser = vetoFalseStairRiser,
            vetoFalseCrosswalk = vetoFalseCrosswalk
        )
        val topSceneIdx = refinedScenes.indices.maxByOrNull { refinedScenes[it] } ?: 0
        val topSceneName = DirectorTaxonomy.SCENE_CLASSES.getOrElse(topSceneIdx) { "" }

        // Dedicated Plane-Mirror Ray-Optics branch (`d_virtual = 2 * d_mirror`): never let distant
        // reflected corridor benches/plants hijack camera distance to 8-10m!
        if (!hasRealPersonInFrame &&
            (verticalProp.hasFullLengthMirrorFrame || topSceneName == "mirror_elevator_indoor") &&
            objectRulers.none {
                it.kind in setOf(
                    ReferenceAnchorKind.CAR_VEHICLE,
                    ReferenceAnchorKind.SCOOTER_MOTORBIKE,
                    ReferenceAnchorKind.BICYCLE_FRAME
                )
            }
        ) {
            val mirrorOptics = analyzeMirrorReflectionOptics(
                verticalProp = verticalProp,
                detectedObjects = detectedObjects,
                argbPixels = argbPixels,
                width = width,
                height = height,
                subjectGroupCode = subjectGroupCode,
                zoomRatio = zoomRatio,
                pitchDeg = pitchDeg
            )
            return MetricScaleCalibration(
                calibratedBodyH = mirrorOptics.reflectedHumanBodyH,
                estimatedDistanceMeters = mirrorOptics.subjectDistanceMeters,
                horizonY = horizonY,
                primaryRuler = allRulers.firstOrNull(),
                detectedRulers = allRulers,
                refinedSceneProbabilities = refinedScenes,
                refinedTopSceneIndex = topSceneIdx,
                distanceBadgeVi = mirrorOptics.mirrorBadgeVi
            )
        }

        if (hasRealPersonInFrame) {
            val distM = estimateCameraDistanceMeters(safeNeuralH, subjectGroupCode, zoomRatio)
            return MetricScaleCalibration(
                calibratedBodyH = safeNeuralH,
                estimatedDistanceMeters = distM,
                horizonY = horizonY,
                primaryRuler = allRulers.firstOrNull(),
                detectedRulers = allRulers,
                refinedSceneProbabilities = refinedScenes,
                refinedTopSceneIndex = topSceneIdx,
                distanceBadgeVi = formatDistanceBadgeVi(distM, safeNeuralH)
            )
        }

        // Physical rulers (object boxes + unclipped architectural frames/poles/stairs) take priority.
        // If foreground interactive objects (chairs, tables, scooters, bicycles, cars on the ground)
        // are present, ignore distant background wall windows & false stair slats on furniture!
        val foregroundObjRulers = objectRulers.filter {
            it.confidence >= 0.46f && it.footY >= 0.70f
        }
        val hasForegroundInteractiveObject = foregroundObjRulers.isNotEmpty()
        val topObjFootY = foregroundObjRulers.maxOfOrNull { it.footY } ?: safeFootY
        val filteredArchRulers = when {
            hasForegroundInteractiveObject -> archRulers.filter {
                it.kind != ReferenceAnchorKind.GROUND_WINDOW_SHUTTER &&
                    it.kind != ReferenceAnchorKind.STAIR_RISER_FLIGHT &&
                    !(
                        it.kind == ReferenceAnchorKind.DOORWAY_ENTRANCE &&
                            (topObjFootY - it.footY > 0.08f || it.observedSizeNorm < 0.52f)
                        )
            }

            hasNeuralScooterContext && objectRulers.isEmpty() -> archRulers.filter {
                // Prevent a far-background shop window/door down the street from overriding a close
                // foreground 3/4-front scooter that EfficientDet missed!
                it.kind != ReferenceAnchorKind.GROUND_WINDOW_SHUTTER &&
                    !(
                        it.kind == ReferenceAnchorKind.DOORWAY_ENTRANCE &&
                            it.observedSizeNorm < 0.62f
                        )
            }

            else -> archRulers
        }
        val strongPhysical = (objectRulers + filteredArchRulers)
            .filter { it.confidence >= 0.45f }
            .sortedByDescending { it.confidence }

        val standalonePoleRuler = if (!hasForegroundInteractiveObject) {
            strongPhysical.firstOrNull {
                it.kind in setOf(
                    ReferenceAnchorKind.CONCRETE_UTILITY_POLE,
                    ReferenceAnchorKind.STREET_LAMP_POST
                )
            }
        } else {
            null
        }
        val effectiveTargetFootY = when {
            hasForegroundInteractiveObject -> max(safeFootY, topObjFootY)
            standalonePoleRuler != null -> standalonePoleRuler.footY.coerceIn(0.68f, 0.96f)
            else -> safeFootY
        }
        val resolvedCoastalScale = coastalScale
            ?: if (
                topSceneName == "waterfront_beach" &&
                strongPhysical.isEmpty() &&
                !verticalProp.isDetected &&
                !hasVehicleBox
            ) {
                scanCoastalOrWideLandscapeScale(
                    argbPixels = argbPixels,
                    width = width,
                    height = height,
                    topSceneName = topSceneName,
                    rawBeachProb = refinedScenes.getOrElse(beachSceneIdx) { 0f },
                    zoomRatio = zoomRatio
                )
            } else {
                null
            }
        val effectiveHorizonY = resolvedCoastalScale?.horizonY ?: horizonY
        val calibratedH = if (strongPhysical.isNotEmpty()) {
            val consensusPhysicalH = resolveDepthLayerConsensusH(
                rulers = strongPhysical,
                targetCx = 0.50f,
                targetFootY = effectiveTargetFootY,
                horizonY = effectiveHorizonY
            )
            val topConf = strongPhysical.first().confidence.coerceIn(0.45f, 0.94f)
            val hasFacadePoleCap = strongPhysical.any {
                it.kind in setOf(
                    ReferenceAnchorKind.CONCRETE_UTILITY_POLE,
                    ReferenceAnchorKind.STREET_LAMP_POST
                ) && it.observedSizeNorm <= 0.105f
            } && strongPhysical.any {
                it.kind in setOf(
                    ReferenceAnchorKind.DOORWAY_ENTRANCE,
                    ReferenceAnchorKind.GROUND_WINDOW_SHUTTER
                ) && it.observedSizeNorm <= 0.48f
            }
            val distantPoleRuler = strongPhysical.firstOrNull {
                it.kind in setOf(
                    ReferenceAnchorKind.CONCRETE_UTILITY_POLE,
                    ReferenceAnchorKind.STREET_LAMP_POST
                ) && it.observedSizeNorm <= 0.058f
            }
            val hasDistantPoleRuler = distantPoleRuler != null
            val poleProjH = distantPoleRuler?.let {
                projectHeightViaGroundHorizon(
                    refImpliedH = it.impliedHumanHeightAtRef,
                    refFootY = it.footY,
                    targetFootY = effectiveTargetFootY,
                    horizonY = effectiveHorizonY
                )
            }
            val rulerWeight = if (hasFacadePoleCap || hasDistantPoleRuler) {
                0.88f
            } else {
                (0.42f + 0.45f * topConf).coerceIn(0.58f, 0.86f)
            }
            val blended = (rulerWeight * consensusPhysicalH + (1f - rulerWeight) * safeNeuralH)
            val depthClamped = enforceNearFarDepthOrdering(
                candidateBodyH = blended,
                targetFootY = effectiveTargetFootY,
                rulers = strongPhysical
            )
            if (poleProjH != null) {
                min(depthClamped, poleProjH * 1.06f).coerceIn(MIN_BODY_H, 0.40f)
            } else if (hasFacadePoleCap) {
                min(depthClamped, consensusPhysicalH * 1.06f)
                    .coerceIn(MIN_BODY_H, MAX_BODY_H)
            } else {
                depthClamped.coerceIn(MIN_BODY_H, MAX_BODY_H)
            }
        } else if (resolvedCoastalScale != null) {
            resolvedCoastalScale.bodyHeightNorm.coerceIn(0.23f, 0.30f)
        } else if (hasNeuralScooterContext && objectRulers.isEmpty()) {
            val neuralScooterRuler = neuralRulers.firstOrNull {
                it.kind in setOf(
                    ReferenceAnchorKind.SCOOTER_MOTORBIKE,
                    ReferenceAnchorKind.BICYCLE_FRAME,
                    ReferenceAnchorKind.CAR_VEHICLE
                )
            }
            val estH = if (neuralScooterRuler != null) {
                max(0.62f, neuralScooterRuler.impliedHumanHeightAtRef)
            } else {
                max(0.64f, safeNeuralH)
            }
            estH.coerceIn(0.56f, 0.82f)
        } else if (neuralRulers.isNotEmpty() && neuralRulers.first().confidence >= 0.52f) {
            val topNeural = neuralRulers.first()
            val projNeuralRefH = projectHeightViaGroundHorizon(
                refImpliedH = topNeural.impliedHumanHeightAtRef,
                refFootY = topNeural.footY,
                targetFootY = safeFootY,
                horizonY = horizonY
            )
            (0.42f * projNeuralRefH + 0.58f * safeNeuralH).coerceIn(MIN_BODY_H, MAX_BODY_H)
        } else {
            safeNeuralH
        }

        val distM = estimateCameraDistanceMeters(calibratedH, subjectGroupCode, zoomRatio)
        return MetricScaleCalibration(
            calibratedBodyH = calibratedH,
            estimatedDistanceMeters = distM,
            horizonY = effectiveHorizonY,
            primaryRuler = allRulers.firstOrNull(),
            detectedRulers = allRulers,
            refinedSceneProbabilities = refinedScenes,
            refinedTopSceneIndex = topSceneIdx,
            distanceBadgeVi = formatDistanceBadgeVi(distM, calibratedH)
        )
    }

    internal data class CoastalShorelineScale(
        val bodyHeightNorm: Float,
        val horizonY: Float,
        val confidence: Float
    )

    /**
     * Coastal Shoreline & Wide-Horizon Metric Ruler (`BUG 3b`):
     * When `waterfront_beach` (or wide coastal pixels with high sky/sunset horizon `y <= 0.36f` +
     * receding ocean surf wave bands + wet sand and no foreground furniture/vehicles) is viewed,
     * estimates true wide-shoreline human scale (`calibratedBodyH in 0.23f..0.30f`, `~7m–9m`).
     */
    internal fun scanCoastalOrWideLandscapeScale(
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        topSceneName: String,
        rawBeachProb: Float = 0f,
        zoomRatio: Float = 1.0f
    ): CoastalShorelineScale? {
        if (argbPixels == null ||
            width < 32 ||
            height < 32 ||
            argbPixels.size < width * height
        ) {
            return if (topSceneName == "waterfront_beach" && zoomRatio <= 1.28f) {
                CoastalShorelineScale(
                    bodyHeightNorm = (0.26f * zoomRatio.coerceIn(0.85f, 1.25f))
                        .coerceIn(0.23f, 0.30f),
                    horizonY = 0.30f,
                    confidence = 0.55f
                )
            } else {
                null
            }
        }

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

        val x0 = (width * 0.08f).toInt().coerceIn(2, width - 6)
        val x1 = (width * 0.92f).toInt().coerceIn(x0 + 4, width - 3)
        val colSamples = ((x1 - x0) / 2 + 1).coerceAtLeast(1)

        // Reject urban/indoor walls with sharp upright vertical edges across upper-mid frame
        val vertY0 = (height * 0.10f).toInt().coerceIn(2, height - 6)
        val vertY1 = (height * 0.54f).toInt().coerceIn(vertY0 + 2, height - 4)
        var sharpVert = 0
        var vertTotal = 0
        for (y in vertY0..vertY1 step 2) {
            val row = y * width
            for (x in x0..x1 step 2) {
                val idx = row + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gx >= 0.095f && gx > gy * 1.45f) sharpVert++
                vertTotal++
            }
        }
        if (vertTotal > 0 && sharpVert.toFloat() / vertTotal.toFloat() >= 0.055f) {
            return null
        }

        // 1. Locate sky-to-ocean horizontal horizon row in y = [0.08 .. 0.37]
        val hY0 = (height * 0.08f).toInt().coerceIn(2, height - 8)
        val hY1 = (height * 0.37f).toInt().coerceIn(hY0 + 2, height - 6)
        var bestHorizonRow = -1
        var bestHorizonScore = 0f
        for (y in hY0..hY1) {
            var gySum = 0f
            var horizDomCols = 0
            for (x in x0..x1 step 2) {
                val idx = y * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                gySum += gy
                if (gy >= 0.032f && gy > gx * 1.25f) horizDomCols++
            }
            val horizFrac = horizDomCols.toFloat() / colSamples.toFloat()
            val score = (gySum / colSamples.toFloat()) * (0.40f + 0.60f * horizFrac)
            if (horizFrac >= 0.22f && score > bestHorizonScore) {
                bestHorizonScore = score
                bestHorizonRow = y
            }
        }
        if (bestHorizonRow < 0) return null
        val yHorizonNorm = bestHorizonRow.toFloat() / height.toFloat()
        if (yHorizonNorm > 0.365f) return null

        // Verify bright sky / golden sunset above yHorizonNorm
        var skyLumaSum = 0f
        var skyCnt = 0
        for (y in 2 until bestHorizonRow step 2) {
            val row = y * width
            for (x in x0..x1 step 3) {
                skyLumaSum += luma[row + x]
                skyCnt++
            }
        }
        val meanSkyLuma = if (skyCnt > 0) skyLumaSum / skyCnt else 0f
        if (meanSkyLuma < 0.42f) return null

        // 2. Scan ocean surf wave bands below horizon and warm wet/dry sand in lower shore
        val surfY0 = (bestHorizonRow + max(3, (height * 0.025f).toInt())).coerceIn(3, height - 6)
        val surfY1 = (height * 0.72f).toInt().coerceIn(surfY0 + 4, height - 4)
        val surfRowScore = FloatArray(height)
        var waterOrFoamPixels = 0
        var surfSamples = 0
        for (y in surfY0..surfY1) {
            var waveGy = 0f
            val row = y * width
            for (x in x0..x1 step 2) {
                val idx = row + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gy > gx * 1.15f) waveGy += gy
                val r = rCh[idx]
                val g = gCh[idx]
                val b = bCh[idx]
                val isCoolOrTealWater = b >= r * 0.88f && g >= r * 0.88f
                val isGoldenSpecularSurf = luma[idx] >= 0.56f && gy >= 0.035f
                if (isCoolOrTealWater || isGoldenSpecularSurf) {
                    waterOrFoamPixels++
                }
                surfSamples++
            }
            surfRowScore[y] = waveGy / colSamples.toFloat()
        }
        val minWaveGap = max(3, (height * 0.025f).toInt())
        val wavePeaks = ArrayList<Int>(12)
        for (y in (surfY0 + 1) until surfY1) {
            val v = surfRowScore[y]
            if (v >= 0.014f && v >= surfRowScore[y - 1] && v >= surfRowScore[y + 1]) {
                if (wavePeaks.isEmpty() || (y - wavePeaks.last()) >= minWaveGap) {
                    wavePeaks += y
                } else if (v > surfRowScore[wavePeaks.last()]) {
                    wavePeaks[wavePeaks.lastIndex] = y
                }
            }
        }

        // Check warm smooth wet/dry sand in lower shore [0.56 .. 0.94]
        val sandY0 = (height * 0.56f).toInt().coerceIn(4, height - 6)
        val sandY1 = (height * 0.94f).toInt().coerceIn(sandY0 + 2, height - 2)
        var warmSandPixels = 0
        var sandSamples = 0
        for (y in sandY0..sandY1 step 2) {
            val row = y * width
            for (x in x0..x1 step 3) {
                val idx = row + x
                val r = rCh[idx]
                val g = gCh[idx]
                val b = bCh[idx]
                val lum = luma[idx]
                val isSand =
                    lum in 0.24f..0.78f && r >= g * 0.98f && g >= b * 0.95f && (r - b) >= 0.05f
                if (isSand) warmSandPixels++
                sandSamples++
            }
        }
        val waterRatio =
            if (surfSamples > 0) waterOrFoamPixels.toFloat() / surfSamples.toFloat() else 0f
        val sandRatio =
            if (sandSamples > 0) warmSandPixels.toFloat() / sandSamples.toFloat() else 0f
        val isBeachContext = topSceneName == "waterfront_beach" || rawBeachProb >= 0.14f
        val hasStrongCoastalPixels =
            wavePeaks.size >= 2 && waterRatio >= 0.12f && sandRatio >= 0.24f
        if (!isBeachContext && !hasStrongCoastalPixels) {
            return null
        }
        if (waterRatio < 0.06f && sandRatio < 0.16f && topSceneName != "waterfront_beach") {
            return null
        }

        val waveGaps = ArrayList<Float>(wavePeaks.size)
        for (i in 1 until wavePeaks.size) {
            val g = (wavePeaks[i] - wavePeaks[i - 1]).toFloat() / height.toFloat()
            if (g in 0.022f..0.12f) waveGaps += g
        }
        waveGaps.sort()
        val wavePitchNorm = if (waveGaps.isNotEmpty()) {
            waveGaps[waveGaps.size / 2]
        } else {
            0.042f
        }

        val rawCoastalH = (
            0.215f +
                0.18f * (yHorizonNorm - 0.12f).coerceIn(0f, 0.24f) +
                0.30f * wavePitchNorm.coerceIn(0.02f, 0.08f)
            ) * zoomRatio.coerceIn(0.75f, 1.28f)
        val calibratedCoastalH = rawCoastalH.coerceIn(0.23f, 0.30f)
        val conf = if (isBeachContext && hasStrongCoastalPixels) 0.82f else 0.68f
        return CoastalShorelineScale(
            bodyHeightNorm = calibratedCoastalH,
            horizonY = yHorizonNorm,
            confidence = conf
        )
    }

    /**
     * Multi-object Near / Mid / Far depth-layer scale resolver:
     * 1. Rejects elevated/hanging non-ground outliers that violate perspective ground monotonicity.
     * 2. Clusters physical rulers by ground-contact `footY` proximity to [targetFootY] (`±0.13f`)
     *    so multiple distant background objects never shrink a foreground subject (and vice-versa).
     */
    internal fun resolveDepthLayerConsensusH(
        rulers: List<MetricReferenceRuler>,
        targetCx: Float,
        targetFootY: Float,
        horizonY: Float
    ): Float {
        if (rulers.isEmpty()) return 0.54f
        val closestGroundRuler = rulers.maxByOrNull { it.footY } ?: rulers.first()
        // Reject elevated wall/hanging objects that claim to be taller than closer ground objects
        val groundConsistent = rulers.filter { r ->
            val isMuchHigherUp = r.footY < closestGroundRuler.footY - 0.15f
            val maxAllowedH = closestGroundRuler.impliedHumanHeightAtRef * 1.12f
            val violatesPerspective = isMuchHigherUp && r.impliedHumanHeightAtRef > maxAllowedH
            !violatesPerspective
        }.ifEmpty { rulers }

        val sameLayer = groundConsistent.filter { abs(it.footY - targetFootY) <= 0.13f }
        val activeLayer = sameLayer.ifEmpty {
            val nearest = groundConsistent.minByOrNull { abs(it.footY - targetFootY) }
                ?: groundConsistent.first()
            groundConsistent.filter { abs(it.footY - nearest.footY) <= 0.10f }
        }

        var sumW = 0f
        var sumH = 0f
        for (ruler in activeLayer) {
            val denom = (ruler.footY - horizonY).coerceAtLeast(0.09f)
            val numer = (targetFootY - horizonY).coerceAtLeast(0.09f)
            val tightRatio = (numer / denom).coerceIn(0.64f, 1.52f)
            val projH = (ruler.impliedHumanHeightAtRef * tightRatio)
                .coerceIn(MIN_BODY_H, MAX_BODY_H)
            val depthW = exp((-abs(ruler.footY - targetFootY) / 0.09f).toDouble()).toFloat()
            val horizW = exp((-abs(ruler.cx - targetCx) / 0.38f).toDouble()).toFloat()
            val w = (ruler.confidence * depthW * horizW).coerceAtLeast(0.02f)
            sumW += w
            sumH += w * projH
        }
        return if (sumW > 1e-5f) {
            (sumH / sumW).coerceIn(MIN_BODY_H, MAX_BODY_H)
        } else {
            groundConsistent.first().impliedHumanHeightAtRef
        }
    }

    /**
     * Enforces strict 3D near-to-far perspective ordering (`gần to - xa nhỏ`) across all ground
     * objects: a subject standing in front of background objects (`footY` lower on screen) must
     * appear taller than those background objects' human-height equivalent, and smaller than
     * closer foreground objects in front of them.
     */
    internal fun enforceNearFarDepthOrdering(
        candidateBodyH: Float,
        targetFootY: Float,
        rulers: List<MetricReferenceRuler>
    ): Float {
        var resolved = candidateBodyH
        val behindRulers = rulers.filter {
            it.confidence >= 0.54f &&
                it.footY < targetFootY - 0.10f &&
                it.kind != ReferenceAnchorKind.DOORWAY_ENTRANCE
        }
        if (behindRulers.isNotEmpty()) {
            val maxBehindH = behindRulers.maxOf { it.impliedHumanHeightAtRef }
            if (resolved < maxBehindH * 1.05f) {
                resolved = min(MAX_BODY_H, maxBehindH * 1.08f)
            }
        }
        val inFrontRulers = rulers.filter {
            it.confidence >= 0.54f &&
                it.footY > targetFootY + 0.10f
        }
        if (inFrontRulers.isNotEmpty()) {
            val minFrontH = inFrontRulers.minOf { it.impliedHumanHeightAtRef }
            if (resolved > minFrontH * 0.95f) {
                resolved = max(MIN_BODY_H, minFrontH * 0.92f)
            }
        }
        return resolved.coerceIn(MIN_BODY_H, MAX_BODY_H)
    }

    /**
     * Re-aligns [MetricScaleCalibration.estimatedDistanceMeters] and [distanceBadgeVi] to the final
     * object-docked [placedAnchor] so multi-object scenes and mirror reflections never display a
     * background object's distance while docking the silhouette onto a foreground prop.
     */
    fun recalibrateForPlacedAnchor(
        initialCalibration: MetricScaleCalibration,
        placedAnchor: NormalizedAnchor,
        primaryPropLabel: String?,
        verticalProp: VerticalPropDetection,
        detectedObjects: List<DetectedSceneObject>,
        argbPixels: IntArray?,
        width: Int,
        height: Int,
        subjectGroupCode: Int,
        zoomRatio: Float
    ): MetricScaleCalibration {
        if (primaryPropLabel == "mirror_frame" || verticalProp.hasFullLengthMirrorFrame) {
            val mirrorOptics = analyzeMirrorReflectionOptics(
                verticalProp = verticalProp,
                detectedObjects = detectedObjects,
                argbPixels = argbPixels,
                width = width,
                height = height,
                subjectGroupCode = subjectGroupCode,
                zoomRatio = zoomRatio
            )
            return initialCalibration.copy(
                calibratedBodyH = mirrorOptics.reflectedHumanBodyH,
                estimatedDistanceMeters = mirrorOptics.subjectDistanceMeters,
                distanceBadgeVi = mirrorOptics.mirrorBadgeVi
            )
        }
        // Prefer the physical seat/table ruler ONLY when the silhouette is seated or leaning over
        // a table (where seated pose height is shorter than a standing human body).
        val seatedOrTableLabels = setOf(
            "low_sidewalk_stool",
            "bistro_chair_table",
            "chair",
            "bench",
            "couch",
            "dining table",
            "cup",
            "wine glass",
            "bowl",
            "bottle",
            "laptop",
            "book"
        )
        val placedFootY = (placedAnchor.cy + 0.462f * placedAnchor.h).coerceIn(0.40f, 0.99f)
        val seatedRulerKinds = setOf(
            ReferenceAnchorKind.STANDARD_CHAIR_BENCH,
            ReferenceAnchorKind.LOW_SIDEWALK_STOOL,
            ReferenceAnchorKind.CAFE_WORK_TABLE
        )
        val dockedRuler = if (primaryPropLabel in seatedOrTableLabels) {
            initialCalibration.detectedRulers
                .filter {
                    it.kind in seatedRulerKinds &&
                        it.confidence >= 0.40f &&
                        it.observedSizeNorm >= 0.06f &&
                        abs(it.footY - placedFootY) <= 0.14f
                }
                .minByOrNull { abs(it.footY - placedFootY) + 0.4f * abs(it.cx - placedAnchor.cx) }
        } else {
            null
        }
        if (dockedRuler != null) {
            val effFocal = DEFAULT_VERTICAL_FOCAL_NORM * zoomRatio.coerceAtLeast(0.55f)
            val rulerDistM =
                ((effFocal * dockedRuler.realMeters) / dockedRuler.observedSizeNorm)
                    .coerceIn(1.0f, 14.0f)
            val placedBodyH = (placedAnchor.h * 0.925f).coerceIn(MIN_BODY_H, MAX_BODY_H)
            return initialCalibration.copy(
                estimatedDistanceMeters = rulerDistM,
                distanceBadgeVi = formatDistanceBadgeVi(rulerDistM, placedBodyH)
            )
        }
        val placedBodyH = (placedAnchor.h * 0.925f).coerceIn(MIN_BODY_H, MAX_BODY_H)
        val placedDistM = estimateCameraDistanceMeters(placedBodyH, subjectGroupCode, zoomRatio)
        return initialCalibration.copy(
            estimatedDistanceMeters = placedDistM,
            distanceBadgeVi = formatDistanceBadgeVi(placedDistM, placedBodyH)
        )
    }

    internal fun extractObjectBoxRulers(
        detectedObjects: List<DetectedSceneObject>,
        humanHeightM: Float,
        targetFootY: Float = 0.88f,
        hasNeuralScooterContext: Boolean = false,
        mirrorLeftX: Float? = null,
        mirrorRightX: Float? = null,
        verticalPropCx: Float? = null
    ): List<MetricReferenceRuler> {
        val rulers = mutableListOf<MetricReferenceRuler>()
        for (obj in detectedObjects) {
            // Virtual objects reflected inside a mirror pane lie at 2d + d_behind, not real depth!
            if (mirrorLeftX != null &&
                mirrorRightX != null &&
                obj.centerX in mirrorLeftX..mirrorRightX
            ) {
                continue
            }
            val topUnclipped = obj.top > UNCLIPPED_MIN_EDGE
            val botUnclipped = obj.bottom < UNCLIPPED_MAX_EDGE
            val horizUnclipped = obj.left > UNCLIPPED_MIN_EDGE && obj.right < UNCLIPPED_MAX_EDGE
            val bh = obj.height
            val bw = obj.width
            // Reject tiny background objects deep inside a shop window/doorway (>0.20 above target foot)
            val isDistantInteriorOutlier =
                obj.area < 0.032f && (targetFootY - obj.bottom) > 0.20f
            if (isDistantInteriorOutlier) continue

            // Disambiguate 3/4-front Vespa/scooter mislabeled as "chair"/"bench" by EfficientDet
            val isMislabeledThreeQuarterScooter =
                obj.category in setOf("chair", "bench") &&
                    hasNeuralScooterContext &&
                    bh >= 0.24f &&
                    obj.area >= 0.04f &&
                    (bh / bw.coerceAtLeast(0.05f)) >= 0.85f
            val effectiveCategory = if (isMislabeledThreeQuarterScooter) {
                "motorcycle"
            } else {
                obj.category
            }

            when (effectiveCategory) {
                "motorcycle" -> if (obj.score >= 0.30f && obj.area >= 0.020f && topUnclipped) {
                    val isCloseAngled = obj.bottom >= 0.92f && bh >= 0.44f
                    val effH = if (isCloseAngled) bh * 0.84f else bh
                    val footY = if (isCloseAngled) obj.top + 0.84f * bh else obj.bottom
                    rulers += MetricReferenceRuler(
                        kind = ReferenceAnchorKind.SCOOTER_MOTORBIKE,
                        confidence = min(0.94f, obj.score + 0.10f),
                        cx = obj.centerX,
                        footY = footY.coerceIn(0.58f, 0.96f),
                        observedSizeNorm = effH,
                        impliedHumanHeightAtRef = (effH * (humanHeightM / 1.12f))
                            .coerceIn(MIN_BODY_H, MAX_BODY_H)
                    )
                }

                "bicycle" -> if (obj.score >= 0.30f && topUnclipped) {
                    val isCloseBottom = obj.bottom >= 0.94f && bh >= 0.44f
                    val effH = if (isCloseBottom) bh * 0.88f else bh
                    val footY = if (isCloseBottom) obj.top + 0.88f * bh else obj.bottom
                    rulers += MetricReferenceRuler(
                        kind = ReferenceAnchorKind.BICYCLE_FRAME,
                        confidence = min(0.93f, obj.score + 0.08f),
                        cx = obj.centerX,
                        footY = footY.coerceIn(0.58f, 0.96f),
                        observedSizeNorm = effH,
                        impliedHumanHeightAtRef = (effH * (humanHeightM / 1.00f))
                            .coerceIn(MIN_BODY_H, MAX_BODY_H)
                    )
                }

                "car" -> if (obj.score >= 0.34f &&
                    obj.area >= 0.025f &&
                    topUnclipped
                ) {
                    val isCloseCar = obj.bottom >= 0.95f
                    val effH = if (isCloseCar) bh * 0.92f else bh
                    rulers += MetricReferenceRuler(
                        kind = ReferenceAnchorKind.CAR_VEHICLE,
                        confidence = min(0.90f, obj.score + 0.04f),
                        cx = obj.centerX,
                        footY = obj.bottom.coerceIn(0.56f, 0.96f),
                        observedSizeNorm = effH,
                        impliedHumanHeightAtRef = (effH * (humanHeightM / 1.44f))
                            .coerceIn(MIN_BODY_H, MAX_BODY_H)
                    )
                }

                "chair", "bench", "couch" -> if (obj.score >= 0.34f &&
                    (obj.bottom >= 0.56f || obj.score >= 0.46f) &&
                    bw < 0.84f &&
                    topUnclipped &&
                    (botUnclipped || (obj.bottom <= 0.995f && bh >= 0.34f))
                ) {
                    val isLowStool = obj.category == "chair" &&
                        bh <= 0.23f &&
                        obj.top >= 0.46f &&
                        obj.bottom >= 0.58f &&
                        (bh / bw.coerceAtLeast(0.03f)) <= 1.28f
                    val kind = if (isLowStool) {
                        ReferenceAnchorKind.LOW_SIDEWALK_STOOL
                    } else {
                        ReferenceAnchorKind.STANDARD_CHAIR_BENCH
                    }
                    val realM = kind.canonicalMeters
                    val effH = if (!botUnclipped) bh * 0.90f else bh
                    rulers += MetricReferenceRuler(
                        kind = kind,
                        confidence = min(0.92f, obj.score + 0.05f),
                        cx = obj.centerX,
                        footY = obj.bottom.coerceIn(0.58f, 0.96f),
                        observedSizeNorm = effH,
                        impliedHumanHeightAtRef = (effH * (humanHeightM / realM))
                            .coerceIn(MIN_BODY_H, MAX_BODY_H)
                    )
                }

                "dining table" -> if (obj.score >= 0.30f &&
                    bh >= 0.12f &&
                    topUnclipped &&
                    (botUnclipped || obj.bottom <= 0.995f)
                ) {
                    val effH = if (!botUnclipped) bh * 0.90f else bh
                    rulers += MetricReferenceRuler(
                        kind = ReferenceAnchorKind.CAFE_WORK_TABLE,
                        confidence = min(0.88f, obj.score + 0.04f),
                        cx = obj.centerX,
                        footY = obj.bottom.coerceIn(0.60f, 0.96f),
                        observedSizeNorm = effH,
                        impliedHumanHeightAtRef = (effH * (humanHeightM / 0.73f))
                            .coerceIn(0.20f, MAX_BODY_H)
                    )
                }

                "laptop", "book" -> if (obj.score >= 0.38f && horizUnclipped) {
                    val realWidthM = if (obj.category == "laptop") 0.32f else 0.22f
                    val impliedH = bw * PORTRAIT_VIEWPORT_ASPECT * (humanHeightM / realWidthM)
                    rulers += MetricReferenceRuler(
                        kind = ReferenceAnchorKind.CAFE_WORK_TABLE,
                        confidence = min(0.80f, obj.score * 0.88f),
                        cx = obj.centerX,
                        footY = (obj.bottom + 0.22f).coerceIn(0.68f, 0.97f),
                        observedSizeNorm = bw,
                        impliedHumanHeightAtRef = impliedH.coerceIn(0.26f, MAX_BODY_H)
                    )
                }

                "cup", "wine glass", "bottle" -> if (obj.score >= 0.36f &&
                    topUnclipped &&
                    botUnclipped
                ) {
                    val realH = if (obj.category == "bottle") 0.22f else 0.13f
                    rulers += MetricReferenceRuler(
                        kind = ReferenceAnchorKind.CAFE_WORK_TABLE,
                        confidence = min(0.76f, obj.score * 0.84f),
                        cx = obj.centerX,
                        footY = (obj.bottom + 0.24f).coerceIn(0.68f, 0.97f),
                        observedSizeNorm = bh,
                        impliedHumanHeightAtRef = (bh * (humanHeightM / realH))
                            .coerceIn(0.26f, MAX_BODY_H)
                    )
                }

                "potted plant" -> if (
                    (obj.score >= 0.32f || (obj.score >= 0.22f && bh >= 0.45f)) &&
                    obj.bottom >= 0.44f &&
                    topUnclipped &&
                    botUnclipped
                ) {
                    if (bh in 0.08f..0.34f && obj.top >= 0.22f) {
                        // Small ground/patio planter pot + foliage (~0.88m canonical height)
                        val planterM = 0.88f
                        rulers += MetricReferenceRuler(
                            kind = ReferenceAnchorKind.LOW_WALL_CURB_BENCH,
                            confidence = min(0.72f, obj.score * 0.86f),
                            cx = obj.centerX,
                            footY = obj.bottom.coerceIn(0.50f, 0.96f),
                            observedSizeNorm = bh,
                            impliedHumanHeightAtRef = (bh * (humanHeightM / planterM))
                                .coerceIn(MIN_BODY_H, MAX_BODY_H),
                            realMeters = planterM
                        )
                    } else if (bh in 0.35f..0.53f && obj.top > 0.24f) {
                        // Medium courtyard tree / potted Tet Mai-Dao blossom tree (~1.60m)
                        val courtyardTreeM = 1.60f
                        rulers += MetricReferenceRuler(
                            kind = ReferenceAnchorKind.POTTED_PLANT_PLANTER,
                            confidence = min(0.80f, obj.score * 0.90f),
                            cx = obj.centerX,
                            footY = obj.bottom.coerceIn(0.58f, 0.96f),
                            observedSizeNorm = bh,
                            impliedHumanHeightAtRef = (bh * (humanHeightM / courtyardTreeM))
                                .coerceIn(MIN_BODY_H, MAX_BODY_H),
                            realMeters = courtyardTreeM
                        )
                    } else if (bh in 0.45f..0.88f) {
                        // Decorated Christmas tree or large Tet peach/apricot/kumquat display tree (~2.25m)
                        val festiveTreeM = 2.25f
                        rulers += MetricReferenceRuler(
                            kind = ReferenceAnchorKind.POTTED_PLANT_PLANTER,
                            confidence = min(0.84f, obj.score * 0.92f),
                            cx = obj.centerX,
                            footY = obj.bottom.coerceIn(0.62f, 0.96f),
                            observedSizeNorm = bh,
                            impliedHumanHeightAtRef = (bh * (humanHeightM / festiveTreeM))
                                .coerceIn(MIN_BODY_H, MAX_BODY_H),
                            realMeters = festiveTreeM
                        )
                    }
                }

                "fire hydrant", "suitcase" -> if (obj.score >= 0.34f &&
                    obj.bottom >= 0.50f &&
                    topUnclipped &&
                    botUnclipped &&
                    !(
                        obj.category == "fire hydrant" &&
                            obj.score < 0.65f &&
                            verticalPropCx != null &&
                            abs(obj.centerX - verticalPropCx) <= 0.16f
                        )
                ) {
                    val propM = if (obj.category == "fire hydrant") 0.68f else 0.58f
                    rulers += MetricReferenceRuler(
                        kind = ReferenceAnchorKind.LOW_WALL_CURB_BENCH,
                        confidence = min(0.76f, obj.score * 0.88f),
                        cx = obj.centerX,
                        footY = obj.bottom.coerceIn(0.54f, 0.96f),
                        observedSizeNorm = bh,
                        impliedHumanHeightAtRef = (bh * (humanHeightM / propM))
                            .coerceIn(MIN_BODY_H, MAX_BODY_H),
                        realMeters = propM
                    )
                }
            }
        }
        return rulers
    }

    internal fun scanArchitecturalRulers(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        verticalProp: VerticalPropDetection,
        horizonY: Float,
        humanHeightM: Float,
        hasRealPersonInFrame: Boolean
    ): List<MetricReferenceRuler> {
        val rulers = mutableListOf<MetricReferenceRuler>()
        if (!hasRealPersonInFrame && verticalProp.hasForegroundDoorwayPortal) {
            val lJamb = verticalProp.portalLeftJambX ?: 0.24f
            val rJamb = verticalProp.portalRightJambX ?: 0.74f
            val portalCx = 0.5f * (lJamb + rJamb)
            // Full-height foreground cafe/shop doorway (~2.18m tall) spanning almost 100% of frame
            val impliedDoorHumanH = (0.95f * (humanHeightM / 2.18f)).coerceIn(0.60f, 0.76f)
            rulers += MetricReferenceRuler(
                kind = ReferenceAnchorKind.DOORWAY_ENTRANCE,
                confidence = 0.90f,
                cx = portalCx.coerceIn(0.25f, 0.75f),
                footY = 0.95f,
                observedSizeNorm = 0.95f,
                impliedHumanHeightAtRef = impliedDoorHumanH
            )
            return rulers
        }

        val luma = FloatArray(width * height)
        val chroma = FloatArray(width * height)
        val inv255 = 1f / 255f
        for (i in 0 until width * height) {
            val px = argbPixels[i]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
            chroma[i] = max(r, max(g, b)) - min(r, min(g, b))
        }

        // Scan background doorway/window frame FIRST so we can cross-check foreground pole scale
        // against multi-story building facades ("check cửa đồ thì cũng check bối cảnh nữa")!
        val frameRuler = if (!hasRealPersonInFrame) {
            scanDoorwayOrWindowFrame(
                luma = luma,
                width = width,
                height = height,
                groundY = verticalProp.groundLineY,
                humanHeightM = humanHeightM
            )
        } else {
            null
        }

        // 1. Concrete Utility Pole (~0.25m width) / Lamp Post (~0.16m) / Close Pillar (~0.30m)
        val propCx = verticalProp.propCx
        if (!hasRealPersonInFrame &&
            propCx != null &&
            verticalProp.propScore >= VerticalPropDetection.DETECTION_THRESHOLD &&
            verticalProp.propWidthFraction in 0.020f..0.34f
        ) {
            val cxPx = (propCx * width).toInt().coerceIn(3, width - 4)
            val halfSpan = max(2, (verticalProp.propWidthFraction * width * 0.5f).toInt())
            val y0 = (height * 0.52f).toInt().coerceIn(2, height - 6)
            val maxShaftY = (min(0.80f, verticalProp.propBaseY - 0.01f) * height).toInt()
            val y1 = maxShaftY.coerceIn(y0 + 2, height - 2)
            var chromaSum = 0f
            var cnt = 0
            val xMin = (cxPx - halfSpan).coerceAtLeast(1)
            val xMax = (cxPx + halfSpan).coerceAtMost(width - 2)
            for (y in y0..y1 step 2) {
                for (x in xMin..xMax) {
                    chromaSum += chroma[y * width + x]
                    cnt++
                }
            }
            val meanTrunkChroma = if (cnt > 0) chromaSum / cnt else 0.2f
            val leftProbeX = (cxPx - halfSpan - 4).coerceAtLeast(1)
            val rightProbeX = (cxPx + halfSpan + 4).coerceAtMost(width - 2)
            var leftBgSum = 0f
            var rightBgSum = 0f
            var bgRows = 0
            for (y in y0..y1 step 2) {
                leftBgSum += luma[y * width + leftProbeX]
                rightBgSum += luma[y * width + rightProbeX]
                bgRows++
            }
            val bilateralLumaDiff = if (bgRows > 0) {
                abs(leftBgSum - rightBgSum) / bgRows
            } else {
                0f
            }
            // When a freestanding street utility pole stands in front of a half-shuttered / half-open
            // ground-floor shop doorway (`13_pole_far_8m.jpg`), ground-floor `bilateralLumaDiff` can
            // exceed 0.35 even though the pole's upper shaft (`y = 0.16..0.40`, above the awning)
            // rises cleanly against the symmetric 2nd-floor facade / sky!
            val upY0 = (height * 0.16f).toInt().coerceIn(2, height - 8)
            val upY1 = (height * 0.40f).toInt().coerceIn(upY0 + 2, height - 6)
            var upPoleSum = 0f
            var upLeftSum = 0f
            var upRightSum = 0f
            var upRows = 0
            for (y in upY0..upY1 step 2) {
                upPoleSum += luma[y * width + cxPx]
                upLeftSum += luma[y * width + leftProbeX]
                upRightSum += luma[y * width + rightProbeX]
                upRows++
            }
            val hasUpperFreestandingShaft = if (upRows > 0) {
                val upPole = upPoleSum / upRows
                val upL = upLeftSum / upRows
                val upR = upRightSum / upRows
                val bothBrighter = (upL - upPole) >= 0.045f && (upR - upPole) >= 0.045f
                val bothDarker = (upPole - upL) >= 0.045f && (upPole - upR) >= 0.045f
                abs(upL - upR) <= 0.26f && (bothBrighter || bothDarker)
            } else {
                false
            }
            val isFreeStandingPole =
                (
                    bilateralLumaDiff <= 0.18f ||
                        (
                            propCx in 0.22f..0.78f &&
                                verticalProp.propWidthFraction in 0.018f..0.30f &&
                                meanTrunkChroma <= 0.27f &&
                                (bilateralLumaDiff <= 0.35f || hasUpperFreestandingShaft)
                            )
                    ) &&
                    verticalProp.propWidthFraction >= 0.018f
            if (meanTrunkChroma <= 0.27f && isFreeStandingPole) {
                val isCloseWidePillar = verticalProp.propWidthFraction > 0.105f
                val isThinLamp = verticalProp.propWidthFraction <= 0.036f
                val kind = if (isThinLamp) {
                    ReferenceAnchorKind.STREET_LAMP_POST
                } else {
                    ReferenceAnchorKind.CONCRETE_UTILITY_POLE
                }
                val effCanonicalWidthM = when {
                    isCloseWidePillar -> 0.30f
                    isThinLamp -> 0.16f
                    else -> 0.25f
                }
                val poleFootY = verticalProp.propBaseY.coerceIn(0.70f, 0.96f)
                var impliedH = verticalProp.propWidthFraction *
                    PORTRAIT_VIEWPORT_ASPECT *
                    (humanHeightM / effCanonicalWidthM)
                // Cross-check pole width against multi-story facade doorway/shutter & ground-floor
                // awning (`mái tôn tầng trệt`, `13_pole_far_8m`) behind it so cable boxes or
                // sub-pixel 224x224 pole quantization on an 8m street pole align accurately with
                // the ground-floor facade and NEVER stretch a person up to `Lầu 1`!
                val awningCeilingH = if (!isCloseWidePillar) {
                    scanGroundFloorAwningCeilingH(
                        luma = luma,
                        width = width,
                        height = height,
                        poleCxPx = cxPx,
                        poleHalfSpanPx = halfSpan,
                        poleFootY = poleFootY,
                        horizonY = horizonY,
                        humanHeightM = humanHeightM
                    )
                } else {
                    null
                }
                if (awningCeilingH != null) {
                    impliedH = if (verticalProp.propWidthFraction <= 0.026f) {
                        min(awningCeilingH, 0.22f * impliedH + 0.78f * awningCeilingH)
                    } else {
                        min(impliedH, awningCeilingH)
                    }
                }
                if (!isCloseWidePillar &&
                    frameRuler != null &&
                    frameRuler.observedSizeNorm <= 0.48f
                ) {
                    val facadeProjAtPole = projectHeightViaGroundHorizon(
                        refImpliedH = frameRuler.impliedHumanHeightAtRef,
                        refFootY = frameRuler.footY,
                        targetFootY = poleFootY,
                        horizonY = horizonY
                    )
                    impliedH = min(impliedH, facadeProjAtPole * 1.05f)
                }
                rulers += MetricReferenceRuler(
                    kind = kind,
                    confidence = max(0.56f, verticalProp.propScore).coerceIn(0.48f, 0.86f),
                    cx = propCx,
                    footY = poleFootY,
                    observedSizeNorm = verticalProp.propWidthFraction,
                    impliedHumanHeightAtRef = impliedH.coerceIn(MIN_BODY_H, 0.88f)
                )
            }
        }

        // 2. Stair Riser Flight (~0.165m per step -> ~10 steps = 1.65m human)
        // Skip flagstone garden path joints when blooming flower bushes flank the path (`c12`)!
        if (verticalProp.stairRiserCount >= 4 && !verticalProp.hasFloralCluster) {
            val riserMeasure = measureStairForegroundRiserPitch(
                luma = luma,
                width = width,
                height = height,
                stairRiserCount = verticalProp.stairRiserCount
            )
            if (riserMeasure != null) {
                val (riserDy, lowestStepY) = riserMeasure
                val impliedH = (riserDy * (humanHeightM / 0.165f)).coerceIn(0.20f, 0.86f)
                rulers += MetricReferenceRuler(
                    kind = ReferenceAnchorKind.STAIR_RISER_FLIGHT,
                    confidence = 0.84f,
                    cx = 0.50f,
                    footY = lowestStepY.coerceIn(0.68f, 0.95f),
                    observedSizeNorm = riserDy,
                    impliedHumanHeightAtRef = impliedH
                )
            }
        }

        // 3. Doorway Entrance (~2.10m) & Ground-Floor Window (~1.25m) jamb+lintel scanner
        if (frameRuler != null && !verticalProp.hasFullLengthMirrorFrame) {
            val poleRuler = rulers.firstOrNull {
                it.kind in setOf(
                    ReferenceAnchorKind.CONCRETE_UTILITY_POLE,
                    ReferenceAnchorKind.STREET_LAMP_POST
                ) && it.observedSizeNorm <= 0.085f
            }
            val clampedFrameRuler = if (
                poleRuler != null &&
                frameRuler.impliedHumanHeightAtRef > poleRuler.impliedHumanHeightAtRef * 1.15f
            ) {
                frameRuler.copy(
                    impliedHumanHeightAtRef = (poleRuler.impliedHumanHeightAtRef * 1.05f)
                        .coerceIn(MIN_BODY_H, MAX_BODY_H)
                )
            } else {
                frameRuler
            }
            rulers += clampedFrameRuler
        }

        // 4. Crosswalk Stripe Band
        if (verticalProp.hasCrosswalkStripes) {
            rulers += MetricReferenceRuler(
                kind = ReferenceAnchorKind.CROSSWALK_STRIPE_BAND,
                confidence = 0.68f,
                cx = 0.50f,
                footY = 0.82f,
                observedSizeNorm = 0.11f,
                impliedHumanHeightAtRef = (0.11f * (humanHeightM / 0.45f)).coerceIn(0.24f, 0.72f)
            )
        }

        return rulers
    }

    /**
     * Enforces the Ground-Floor Awning / Multi-Story Facade Ceiling (`BUG 5(4)`):
     * When a horizontal ground-floor awning / lintel (`mái tôn tầng trệt`, e.g. `y ~ 0.44..0.54`)
     * sits above ground-floor shop doors (`y_door_bot ~ 0.66..0.74`, real height `~2.30m`) on a
     * multi-story facade behind a sidewalk pole, a `1.63m` person standing at [poleFootY] MUST fit
     * below the ground-floor awning (`calibratedBodyH <= 0.73f * effectiveDoorSpan * perspectiveRatio`).
     */
    private fun scanGroundFloorAwningCeilingH(
        luma: FloatArray,
        width: Int,
        height: Int,
        poleCxPx: Int,
        poleHalfSpanPx: Int,
        poleFootY: Float,
        horizonY: Float,
        humanHeightM: Float
    ): Float? {
        val xMin = (width * 0.12f).toInt().coerceIn(2, width - 6)
        val xMax = (width * 0.88f).toInt().coerceIn(xMin + 8, width - 3)
        val poleSkipL = (poleCxPx - poleHalfSpanPx - 3).coerceAtLeast(xMin)
        val poleSkipR = (poleCxPx + poleHalfSpanPx + 3).coerceAtMost(xMax)

        // 1. Confirm multi-story upper facade structure in y = [0.14 .. 0.40] above the awning
        val upY0 = (height * 0.14f).toInt().coerceIn(2, height - 8)
        val upY1 = (height * 0.40f).toInt().coerceIn(upY0 + 4, height - 6)
        var upperArchEdges = 0
        var upperSamples = 0
        for (y in upY0..upY1 step 2) {
            val row = y * width
            for (x in xMin..xMax step 2) {
                if (x in poleSkipL..poleSkipR) continue
                val idx = row + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gx >= 0.065f || gy >= 0.065f) upperArchEdges++
                upperSamples++
            }
        }
        if (upperSamples == 0 || upperArchEdges.toFloat() / upperSamples.toFloat() < 0.08f) {
            return null
        }

        // 2. Locate horizontal ground-floor awning (`mái tôn`) spanning both sides of the pole
        val awnY0 = (height * 0.36f).toInt().coerceIn(4, height - 10)
        val awnY1 = (height * 0.56f).toInt().coerceIn(awnY0 + 4, height - 8)
        var bestAwningY = -1
        var bestAwningStrength = 0f
        for (y in awnY0..awnY1) {
            var leftGy = 0f
            var leftCnt = 0
            for (x in xMin until poleSkipL step 2) {
                val idx = y * width + x
                leftGy += abs(luma[idx + width] - luma[idx - width])
                leftCnt++
            }
            var rightGy = 0f
            var rightCnt = 0
            for (x in (poleSkipR + 1)..xMax step 2) {
                val idx = y * width + x
                rightGy += abs(luma[idx + width] - luma[idx - width])
                rightCnt++
            }
            val avgL = if (leftCnt >= 4) leftGy / leftCnt else 0f
            val avgR = if (rightCnt >= 4) rightGy / rightCnt else 0f
            val minSide = min(avgL, avgR)
            val combined = 0.5f * (avgL + avgR)
            if (minSide >= 0.055f && combined >= 0.080f && combined > bestAwningStrength) {
                bestAwningStrength = combined
                bestAwningY = y
            }
        }
        if (bestAwningY < 0) return null
        val yAwningNorm = bestAwningY.toFloat() / height.toFloat()

        // 3. Locate ground-floor shop door / shutter bottom threshold meeting the sidewalk
        val doorBotY0 = (bestAwningY + max(6, (height * 0.12f).toInt())).coerceIn(6, height - 6)
        val doorBotY1 = ((poleFootY + 0.005f).coerceAtMost(0.825f) * height)
            .toInt()
            .coerceIn(doorBotY0, height - 4)
        if (doorBotY1 <= doorBotY0 + 2) return null
        var bestDoorBotY = -1
        var bestDoorBotStrength = 0f
        for (y in doorBotY0..doorBotY1) {
            var gySum = 0f
            var cnt = 0
            for (x in xMin..xMax step 2) {
                if (x in poleSkipL..poleSkipR) continue
                val idx = y * width + x
                gySum += abs(luma[idx + width] - luma[idx - width])
                cnt++
            }
            val avgGy = if (cnt > 0) gySum / cnt else 0f
            if (avgGy >= 0.062f && avgGy > bestDoorBotStrength) {
                bestDoorBotStrength = avgGy
                bestDoorBotY = y
            }
        }
        val yDoorBotNorm = if (bestDoorBotY > 0) {
            bestDoorBotY.toFloat() / height.toFloat()
        } else {
            (poleFootY - 0.03f).coerceAtLeast(yAwningNorm + 0.14f)
        }
        // `yAwningNorm` measures the `mái tôn` awning (~2.38m above ground-floor threshold)
        val effectiveDoorSpan = (yDoorBotNorm - yAwningNorm).coerceIn(0.13f, 0.36f)
        val denom = (yDoorBotNorm - horizonY).coerceAtLeast(0.08f)
        val numer = (poleFootY - horizonY).coerceAtLeast(0.08f)
        val perspectiveRatio = (numer / denom).coerceIn(1.00f, 1.15f)
        val heightFactor = (humanHeightM / 2.38f).coerceIn(0.64f, 0.74f)
        return (heightFactor * effectiveDoorSpan * perspectiveRatio).coerceIn(MIN_BODY_H, 0.30f)
    }

    private fun extractFallbackPropRulers(
        verticalProp: VerticalPropDetection,
        humanHeightM: Float
    ): List<MetricReferenceRuler> {
        val propCx = verticalProp.propCx ?: return emptyList()
        if (verticalProp.propScore < 0.42f ||
            verticalProp.propWidthFraction !in 0.020f..0.34f
        ) {
            return emptyList()
        }
        val isCloseWidePillar = verticalProp.propWidthFraction > 0.105f
        val isThinLamp = verticalProp.propWidthFraction <= 0.036f
        val kind = if (isThinLamp) {
            ReferenceAnchorKind.STREET_LAMP_POST
        } else {
            ReferenceAnchorKind.CONCRETE_UTILITY_POLE
        }
        val effMeters = if (isCloseWidePillar) 0.30f else kind.canonicalMeters
        val impliedH = verticalProp.propWidthFraction *
            PORTRAIT_VIEWPORT_ASPECT *
            (humanHeightM / effMeters)
        return listOf(
            MetricReferenceRuler(
                kind = kind,
                confidence = verticalProp.propScore.coerceIn(0.45f, 0.82f),
                cx = propCx,
                footY = verticalProp.propBaseY.coerceIn(0.70f, 0.96f),
                observedSizeNorm = verticalProp.propWidthFraction,
                impliedHumanHeightAtRef = impliedH.coerceIn(MIN_BODY_H, 0.88f)
            )
        )
    }

    private fun measureStairForegroundRiserPitch(
        luma: FloatArray,
        width: Int,
        height: Int,
        stairRiserCount: Int = 8
    ): Pair<Float, Float>? {
        val x0 = (width * 0.28f).toInt().coerceIn(2, width - 4)
        val x1 = (width * 0.72f).toInt().coerceIn(x0 + 2, width - 3)
        val y0 = (height * 0.34f).toInt().coerceIn(2, height - 6)
        val y1 = (height * 0.95f).toInt().coerceIn(y0 + 4, height - 3)
        val colSamples = ((x1 - x0) / 2).coerceAtLeast(1)
        val rowEnergy = FloatArray(height)
        for (y in y0..y1) {
            var sum = 0f
            for (x in x0..x1 step 2) {
                val idx = y * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gy > gx * 1.30f) {
                    sum += (gy - 0.65f * gx).coerceAtLeast(0f)
                }
            }
            rowEnergy[y] = sum / colSamples
        }
        // Short close porch steps (4..8 steps) have wider double-edges (stone nosing + shadow)
        // so enforce >= 4.4% gap to measure step-to-step pitch rather than within-step thickness!
        val minGapFrac = if (stairRiserCount <= 8) 0.044f else 0.022f
        val minGap = max(4, (height * minGapFrac).toInt())
        val peaks = mutableListOf<Int>()
        for (y in (y0 + 1) until y1) {
            val v = rowEnergy[y]
            if (v >= 0.036f &&
                v >= rowEnergy[y - 1] &&
                v >= rowEnergy[y + 1]
            ) {
                if (peaks.isEmpty() || (y - peaks.last()) >= minGap) {
                    peaks += y
                } else if (v > rowEnergy[peaks.last()]) {
                    peaks[peaks.lastIndex] = y
                }
            }
        }
        if (peaks.size < 4) return null
        val gaps = mutableListOf<Float>()
        for (i in 1 until peaks.size) {
            val gapNorm = (peaks[i] - peaks[i - 1]).toFloat() / height.toFloat()
            if (gapNorm in 0.020f..0.145f) {
                gaps += gapNorm
            }
        }
        if (gaps.size < 3) return null
        val lowerGaps = gaps.takeLast(min(4, gaps.size)).sorted()
        // On close porch steps seen straight-on, visible step pitch includes foreshortened tread
        // (~0.68 riser fraction of step pitch when gapNorm >= 0.085f)
        val rawPitch = lowerGaps[lowerGaps.size / 2]
        val medianRiserDy = if (rawPitch >= 0.085f) rawPitch * 0.68f else rawPitch
        val lowestStepY = peaks.last().toFloat() / height.toFloat()
        return medianRiserDy to lowestStepY
    }

    private fun scanDoorwayOrWindowFrame(
        luma: FloatArray,
        width: Int,
        height: Int,
        groundY: Float,
        humanHeightM: Float
    ): MetricReferenceRuler? {
        val y0 = (height * 0.10f).toInt().coerceIn(2, height - 4)
        val y1 = (height * 0.92f).toInt().coerceIn(y0 + 4, height - 2)
        val ySpan = (y1 - y0).coerceAtLeast(1)
        val colStr = FloatArray(width)
        val colCont = FloatArray(width)
        for (x in (width * 0.10f).toInt()..(width * 0.90f).toInt()) {
            var str = 0f
            var act = 0
            for (y in y0 until y1 step 2) {
                val idx = y * width + x
                val gx = abs(luma[idx + 1] - luma[idx - 1])
                val gy = abs(luma[idx + width] - luma[idx - width])
                if (gx > gy * 1.35f) {
                    str += (gx - 0.65f * gy).coerceAtLeast(0f)
                    if (gx >= 0.075f) act++
                }
            }
            val samples = (ySpan / 2).coerceAtLeast(1)
            colStr[x] = str / samples
            colCont[x] = act.toFloat() / samples
        }
        val minJambSep = max(8, (width * 0.06f).toInt())
        val jambs = mutableListOf<Int>()
        for (x in (width * 0.10f).toInt()..(width * 0.90f).toInt()) {
            if (colCont[x] >= 0.35f && colStr[x] >= 0.044f) {
                if (jambs.isEmpty() || (x - jambs.last()) >= minJambSep) {
                    jambs += x
                } else if (colStr[x] > colStr[jambs.last()]) {
                    jambs[jambs.lastIndex] = x
                }
            }
        }
        var best: MetricReferenceRuler? = null
        val lintelY0 = (height * 0.06f).toInt().coerceIn(2, height - 6)
        val lintelY1 = (height * 0.56f).toInt().coerceIn(lintelY0 + 2, height - 4)
        val sillY0 = (height * 0.54f).toInt().coerceIn(4, height - 4)
        val sillY1 = (height * 0.94f).toInt().coerceIn(sillY0 + 2, height - 2)

        for (i in jambs.indices) {
            val endJ = min(jambs.size, i + 5)
            for (j in (i + 1) until endJ) {
                val jx1 = jambs[i]
                val jx2 = jambs[j]
                val fwNorm = (jx2 - jx1).toFloat() / width.toFloat()
                if (fwNorm !in 0.12f..0.52f) continue

                var bestLintelY = lintelY0
                var bestLintelVal = 0f
                val spanCols = ((jx2 - jx1) / 2).coerceAtLeast(1)
                val rowHoriz = FloatArray(height)
                for (y in lintelY0..sillY1) {
                    var hSum = 0f
                    for (x in jx1 until jx2 step 2) {
                        val idx = y * width + x
                        hSum += abs(luma[idx + width] - luma[idx - width])
                    }
                    val avg = hSum / spanCols
                    rowHoriz[y] = avg
                    if (y <= lintelY1 && avg > bestLintelVal) {
                        bestLintelVal = avg
                        bestLintelY = y
                    }
                }
                if (bestLintelVal < 0.068f) continue

                var bestSillY = sillY1
                var bestSillVal = 0f
                for (y in sillY0..sillY1) {
                    val avg = rowHoriz[y]
                    if (avg > bestSillVal) {
                        bestSillVal = avg
                        bestSillY = y
                    }
                }
                // Multi-story facade guard: if an intermediate 1st-floor awning / balcony slab
                // divides [bestLintelY..bestSillY], snap lintel down to that ground-floor awning
                // ONLY when the horizontal slab extends outside [jx1..jx2] across the wider facade
                // (never snap onto decorative glass mullion bars inside a single close-up doorway!).
                val midSplitStart = bestLintelY + max(6, (height * 0.14f).toInt())
                val midSplitEnd = bestSillY - max(6, (height * 0.14f).toInt())
                if (midSplitEnd > midSplitStart) {
                    val spanW = (jx2 - jx1).coerceAtLeast(8)
                    val leftOut0 = max(2, jx1 - spanW)
                    val leftOut1 = max(leftOut0, jx1 - 5)
                    val rightOut0 = min(width - 3, jx2 + 5)
                    val rightOut1 = min(width - 3, max(rightOut0, jx2 + spanW))
                    val isHighRooflineLintel = bestLintelY <= (height * 0.20f).toInt()
                    val minRelRatio = if (isHighRooflineLintel) 0.36f else 0.68f
                    var lowerLintelY = -1
                    var lowerLintelVal = 0f
                    for (y in midSplitStart..midSplitEnd) {
                        if (rowHoriz[y] >= bestLintelVal * minRelRatio && rowHoriz[y] >= 0.068f) {
                            var outerSum = 0f
                            var outerCnt = 0
                            for (x in leftOut0 until leftOut1 step 2) {
                                val idx = y * width + x
                                outerSum += abs(luma[idx + width] - luma[idx - width])
                                outerCnt++
                            }
                            for (x in rightOut0 until rightOut1 step 2) {
                                val idx = y * width + x
                                outerSum += abs(luma[idx + width] - luma[idx - width])
                                outerCnt++
                            }
                            val outerAvg = if (outerCnt >= 4) outerSum / outerCnt else 0f
                            val minOuter = if (isHighRooflineLintel) 0.055f else 0.048f
                            if (outerAvg >= minOuter && rowHoriz[y] >= lowerLintelVal) {
                                lowerLintelVal = rowHoriz[y]
                                lowerLintelY = y
                            }
                        }
                    }
                    if (lowerLintelY > 0) {
                        bestLintelY = lowerLintelY
                        bestLintelVal = lowerLintelVal
                    }
                }
                val topY = bestLintelY.toFloat() / height.toFloat()
                val botY = bestSillY.toFloat() / height.toFloat()
                val fhNorm = botY - topY
                if (fhNorm < 0.17f) continue
                val aspectHw = fhNorm / (fwNorm * PORTRAIT_VIEWPORT_ASPECT).coerceAtLeast(0.05f)
                val cx = 0.5f * (jx1 + jx2).toFloat() / width.toFloat()

                val candidate = if (botY >= groundY - 0.07f && aspectHw in 1.55f..3.30f) {
                    MetricReferenceRuler(
                        kind = ReferenceAnchorKind.DOORWAY_ENTRANCE,
                        confidence = (bestLintelVal * 6.5f).coerceIn(0.46f, 0.84f),
                        cx = cx,
                        footY = botY.coerceIn(0.66f, 0.96f),
                        observedSizeNorm = fhNorm,
                        impliedHumanHeightAtRef = (fhNorm * (humanHeightM / 2.10f))
                            .coerceIn(MIN_BODY_H, MAX_BODY_H)
                    )
                } else if (botY < groundY - 0.07f && aspectHw in 0.85f..2.35f && fhNorm <= 0.50f) {
                    val estGround = (botY + fhNorm * (0.90f / 1.25f)).coerceIn(0.64f, 0.95f)
                    MetricReferenceRuler(
                        kind = ReferenceAnchorKind.GROUND_WINDOW_SHUTTER,
                        confidence = (bestLintelVal * 6.0f).coerceIn(0.45f, 0.78f),
                        cx = cx,
                        footY = estGround,
                        observedSizeNorm = fhNorm,
                        impliedHumanHeightAtRef = (fhNorm * (humanHeightM / 1.25f))
                            .coerceIn(MIN_BODY_H, 0.88f)
                    )
                } else {
                    null
                }
                if (candidate != null && (best == null || candidate.confidence > best.confidence)) {
                    best = candidate
                }
            }
        }
        return best
    }

    internal fun decodeNeuralMetricRulers(
        metricRefOut20: FloatArray?,
        vetoFalseStairRiser: Boolean = false,
        vetoFalseCrosswalk: Boolean = false
    ): List<MetricReferenceRuler> {
        if (metricRefOut20 == null || metricRefOut20.size < LEGACY_METRIC_REF_OUT_DIM) {
            return emptyList()
        }
        val effClassCount = if (metricRefOut20.size >= METRIC_REF_OUT_DIM) {
            REF_CLASS_COUNT
        } else {
            LEGACY_REF_CLASS_COUNT
        }
        val refCx = metricRefOut20[effClassCount].coerceIn(0.05f, 0.95f)
        val refFootY = metricRefOut20[effClassCount + 1].coerceIn(0.48f, 0.98f)
        val refObsSize = metricRefOut20[effClassCount + 2].coerceIn(0.01f, 0.96f)
        val refImpliedH = (0.15f + 0.80f * metricRefOut20[effClassCount + 3])
            .coerceIn(MIN_BODY_H, MAX_BODY_H)

        val candidates = ArrayList<MetricReferenceRuler>(3)
        for (i in 0 until effClassCount) {
            val kind = ReferenceAnchorKind.fromIndex(i) ?: continue
            if (vetoFalseStairRiser && kind == ReferenceAnchorKind.STAIR_RISER_FLIGHT) continue
            if (vetoFalseCrosswalk && kind == ReferenceAnchorKind.CROSSWALK_STRIPE_BAND) continue
            val prob = sigmoidScalar(metricRefOut20[i])
            val thr = max(0.46f, calibratedThresholdForRuler(i))
            if (prob >= thr) {
                candidates +=
                    MetricReferenceRuler(
                        kind = kind,
                        confidence = prob,
                        cx = refCx,
                        footY = refFootY,
                        observedSizeNorm = refObsSize,
                        impliedHumanHeightAtRef = refImpliedH
                    )
            }
        }
        return candidates.sortedByDescending { it.confidence }.take(3)
    }

    internal fun resolveHorizonY(
        metricRefOut20: FloatArray?,
        perspectiveGeometry: PerspectiveGeometry,
        pitchDeg: Float
    ): Float {
        val imuHorizon = (0.47f + tan(Math.toRadians(pitchDeg.toDouble())).toFloat() * 0.52f)
            .coerceIn(-0.08f, 0.78f)
        val neuralHorizon = if (metricRefOut20 != null &&
            metricRefOut20.size >= LEGACY_METRIC_REF_OUT_DIM
        ) {
            val effClassCount = if (metricRefOut20.size >= METRIC_REF_OUT_DIM) {
                REF_CLASS_COUNT
            } else {
                LEGACY_REF_CLASS_COUNT
            }
            (-0.15f + 1.00f * metricRefOut20[effClassCount + 4]).coerceIn(-0.10f, 0.78f)
        } else {
            null
        }
        val vpHorizon = if (perspectiveGeometry.hasStrongPerspective) {
            perspectiveGeometry.vanishingPointY?.coerceIn(0.18f, 0.68f)
        } else {
            null
        }
        return when {
            neuralHorizon != null && vpHorizon != null ->
                (0.50f * neuralHorizon + 0.30f * vpHorizon + 0.20f * imuHorizon)

            neuralHorizon != null ->
                (0.68f * neuralHorizon + 0.32f * imuHorizon)

            vpHorizon != null ->
                (0.55f * vpHorizon + 0.45f * imuHorizon)

            else -> imuHorizon
        }.coerceIn(-0.08f, 0.76f)
    }

    /**
     * Re-scores the 20 [DirectorTaxonomy.SCENE_CLASSES] probabilities using physical reference
     * object co-occurrence evidence so multi-element Vietnamese street/cafe/stair/balcony scenes
     * lock onto the exact physical context.
     */
    internal fun refineSceneProbabilities(
        baseProbabilities: List<Float>,
        rulers: List<MetricReferenceRuler>,
        neuralMetricRef20: FloatArray?,
        hasForegroundDoorwayPortal: Boolean = false,
        hasFullLengthMirrorFrame: Boolean = false,
        hasCrosswalkStripes: Boolean = false,
        hasFloralCluster: Boolean = false,
        mountainVistaStrength: Float = 0f,
        coastalStrength: Float = 0f,
        hasVerticalPropDetected: Boolean = false,
        vetoFalseStairRiser: Boolean = false,
        vetoFalseCrosswalk: Boolean = false
    ): List<Float> {
        if (baseProbabilities.size != DirectorTaxonomy.SCENE_CLASSES.size) {
            return baseProbabilities
        }
        val boosted =
            FloatArray(baseProbabilities.size) { baseProbabilities[it].coerceAtLeast(1e-5f) }
        val kindStrength = FloatArray(REF_CLASS_COUNT)
        for (ruler in rulers) {
            val idx = ruler.kind.index
            if (vetoFalseStairRiser && idx == ReferenceAnchorKind.STAIR_RISER_FLIGHT.index) continue
            if (vetoFalseCrosswalk && idx == ReferenceAnchorKind.CROSSWALK_STRIPE_BAND.index) {
                continue
            }
            if (ruler.confidence > kindStrength[idx]) {
                kindStrength[idx] = ruler.confidence
            }
        }
        if (neuralMetricRef20 != null && neuralMetricRef20.size >= LEGACY_REF_CLASS_COUNT) {
            val effClasses = if (neuralMetricRef20.size >= METRIC_REF_OUT_DIM) {
                REF_CLASS_COUNT
            } else {
                LEGACY_REF_CLASS_COUNT
            }
            for (i in 0 until effClasses) {
                if (vetoFalseStairRiser && i == ReferenceAnchorKind.STAIR_RISER_FLIGHT.index) {
                    continue
                }
                if (vetoFalseCrosswalk && i == ReferenceAnchorKind.CROSSWALK_STRIPE_BAND.index) {
                    continue
                }
                val p = sigmoidScalar(neuralMetricRef20[i])
                if (p >= calibratedThresholdForRuler(i)) {
                    kindStrength[i] = max(kindStrength[i], p * 0.85f)
                }
            }
        }

        fun addEvidence(sceneId: String, delta: Float) {
            val sIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf(sceneId)
            if (sIdx >= 0 && delta > 0f) {
                boosted[sIdx] += delta
            }
        }

        if (hasForegroundDoorwayPortal) {
            addEvidence("doorway_shopfront", 0.52f)
        }
        if (hasFullLengthMirrorFrame) {
            addEvidence("mirror_elevator_indoor", 0.58f)
        }
        if (hasCrosswalkStripes) {
            addEvidence("crosswalk_intersection", 0.52f)
        }
        val festiveSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("festive_holiday_tet")
        val baseFestiveProb = if (festiveSceneIdx in baseProbabilities.indices) {
            baseProbabilities[festiveSceneIdx]
        } else {
            0f
        }
        if (hasFloralCluster) {
            if (baseFestiveProb >= 0.08f) {
                addEvidence("festive_holiday_tet", 0.48f)
            } else {
                addEvidence("garden_flowers", 0.42f)
            }
        }
        val mtnSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("mountain_scenic_view")
        val baseMtnProb = if (mtnSceneIdx in baseProbabilities.indices) {
            baseProbabilities[mtnSceneIdx]
        } else {
            0f
        }
        if (mountainVistaStrength >= 0.56f &&
            (baseMtnProb >= 0.08f || mountainVistaStrength >= 0.64f) &&
            !hasFullLengthMirrorFrame &&
            !hasForegroundDoorwayPortal &&
            !hasCrosswalkStripes &&
            coastalStrength < 0.65f
        ) {
            addEvidence("mountain_scenic_view", 0.40f * mountainVistaStrength)
        }
        if (coastalStrength >= 0.55f &&
            !hasFullLengthMirrorFrame &&
            !hasForegroundDoorwayPortal &&
            !hasCrosswalkStripes
        ) {
            addEvidence("waterfront_beach", 0.44f * coastalStrength)
        }
        val poleW = max(
            kindStrength[ReferenceAnchorKind.CONCRETE_UTILITY_POLE.index],
            kindStrength[ReferenceAnchorKind.STREET_LAMP_POST.index]
        )
        if (vetoFalseStairRiser && (hasVerticalPropDetected || poleW >= 0.45f)) {
            val stairSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("stairs_steps")
            if (stairSceneIdx >= 0) {
                boosted[stairSceneIdx] *= 0.15f
            }
        }
        if (vetoFalseCrosswalk && (hasVerticalPropDetected || poleW >= 0.45f)) {
            val cwSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("crosswalk_intersection")
            if (cwSceneIdx >= 0) {
                boosted[cwSceneIdx] *= 0.15f
            }
        }
        if (poleW >= 0.45f && !hasForegroundDoorwayPortal) {
            addEvidence("tree_pole_pillar", 0.32f * poleW)
            addEvidence("wall_facade", 0.10f * poleW)
            addEvidence("street_walkway", 0.08f * poleW)
        }
        val doorW = kindStrength[ReferenceAnchorKind.DOORWAY_ENTRANCE.index]
        if (doorW >= 0.45f) {
            val maxDoorSpan = rulers
                .filter { it.kind == ReferenceAnchorKind.DOORWAY_ENTRANCE }
                .maxOfOrNull { it.observedSizeNorm } ?: 0f
            val doorBoost = if (
                poleW >= 0.45f &&
                !hasForegroundDoorwayPortal &&
                maxDoorSpan < 0.48f
            ) {
                0.10f * doorW
            } else {
                0.26f * doorW
            }
            addEvidence("doorway_shopfront", doorBoost)
            addEvidence("wall_facade", 0.09f * doorW)
        }
        val winW = kindStrength[ReferenceAnchorKind.GROUND_WINDOW_SHUTTER.index]
        if (winW >= 0.45f) {
            addEvidence("wall_facade", 0.14f * winW)
            addEvidence("indoor_window", 0.12f * winW)
        }
        val stairW = kindStrength[ReferenceAnchorKind.STAIR_RISER_FLIGHT.index]
        if (stairW >= 0.45f) {
            addEvidence("stairs_steps", 0.34f * stairW)
        }
        val railW = kindStrength[ReferenceAnchorKind.BALCONY_RAILING_LEDGE.index]
        if (railW >= 0.45f) {
            addEvidence("railing_balcony", 0.22f * railW)
            addEvidence("rooftop_skyline", 0.10f * railW)
        }
        val scooterW = max(
            max(
                kindStrength[ReferenceAnchorKind.SCOOTER_MOTORBIKE.index],
                kindStrength[ReferenceAnchorKind.BICYCLE_FRAME.index]
            ),
            kindStrength[ReferenceAnchorKind.CAR_VEHICLE.index]
        )
        if (scooterW >= 0.45f) {
            addEvidence("vehicle_motorbike_side", 0.34f * scooterW)
        }
        val chairW = max(
            kindStrength[ReferenceAnchorKind.STANDARD_CHAIR_BENCH.index],
            kindStrength[ReferenceAnchorKind.LOW_SIDEWALK_STOOL.index]
        )
        val tableW = kindStrength[ReferenceAnchorKind.CAFE_WORK_TABLE.index]
        val vehicleSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("vehicle_motorbike_side")
        val hasStrongNeuralVehicleScene =
            vehicleSceneIdx >= 0 && baseProbabilities[vehicleSceneIdx] >= 0.18f
        if (tableW >= 0.42f) {
            addEvidence("cafe_table", 0.26f * tableW + 0.12f * chairW)
        } else if (chairW >= 0.45f && scooterW < 0.35f && !hasStrongNeuralVehicleScene) {
            addEvidence("ledge_bench", 0.20f * chairW)
        }
        val crosswalkW = kindStrength[ReferenceAnchorKind.CROSSWALK_STRIPE_BAND.index]
        if (crosswalkW >= 0.50f) {
            addEvidence("crosswalk_intersection", 0.26f * crosswalkW)
        }
        val mirrorW = kindStrength[ReferenceAnchorKind.FULL_LENGTH_MIRROR.index]
        if (mirrorW >= 0.50f) {
            addEvidence("mirror_elevator_indoor", 0.34f * mirrorW)
        }
        val plantW = kindStrength[ReferenceAnchorKind.POTTED_PLANT_PLANTER.index]
        if (plantW >= 0.50f) {
            if (baseFestiveProb >= 0.08f) {
                addEvidence("festive_holiday_tet", 0.24f * plantW)
            }
            addEvidence("garden_flowers", 0.18f * plantW)
            addEvidence("park_foliage", 0.12f * plantW)
        }

        var sum = 0f
        for (v in boosted) sum += v
        val inv = if (sum > 1e-6f) 1f / sum else 1f
        return List(boosted.size) { i -> boosted[i] * inv }
    }

    internal fun formatDistanceBadgeVi(distanceMeters: Float, bodyH: Float): String {
        val roundedDist = String.format(Locale.US, "%.1fm", distanceMeters)
        return when {
            distanceMeters >= 5.6f && bodyH < 0.34f ->
                "Cách ~$roundedDist · Tiến gần ~${
                    String.format(Locale.US, "%.1fm", (distanceMeters - 3.6f).coerceAtMost(3.5f))
                }"

            distanceMeters <= 1.55f && bodyH > 0.86f ->
                "Cách ~$roundedDist"

            else -> "~$roundedDist"
        }
    }

    private fun sigmoidScalar(x: Float): Float = when {
        x >= 16f -> 1f
        x <= -16f -> 0f
        else -> 1f / (1f + kotlin.math.exp(-x))
    }
}
