package com.loctandev.tigriscam.ai

import java.util.Locale
import kotlin.math.abs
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
    CROSSWALK_STRIPE_BAND(index = 13, canonicalMeters = 0.45f, labelVi = "Vạch phố ~45cm");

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
    val impliedHumanHeightAtRef: Float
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
    const val REF_CLASS_COUNT = 14
    const val REF_GEOM_COUNT = 6
    const val METRIC_REF_OUT_DIM = REF_CLASS_COUNT + REF_GEOM_COUNT

    private const val PORTRAIT_VIEWPORT_ASPECT = 0.68f
    private const val DEFAULT_VERTICAL_FOCAL_NORM = 1.04f
    private const val UNCLIPPED_MIN_EDGE = 0.025f
    private const val UNCLIPPED_MAX_EDGE = 0.975f
    private const val MIN_BODY_H = 0.18f
    private const val MAX_BODY_H = 0.93f

    private const val HER_HEIGHT_M = 1.63f
    private const val HIM_HEIGHT_M = 1.72f
    private const val DUO_HEIGHT_M = 1.69f
    private const val CREW_HEIGHT_M = 1.70f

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
        val zMeters = (effFocal * humanM) / bodyHeightNorm.coerceAtLeast(0.14f)
        return zMeters.coerceIn(1.0f, 14.0f)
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

        val objectRulers = extractObjectBoxRulers(
            detectedObjects = detectedObjects,
            humanHeightM = humanM,
            targetFootY = safeFootY,
            hasNeuralScooterContext = hasNeuralScooterContext
        )
        val archRulers = if (argbPixels != null &&
            width >= 32 &&
            height >= 32 &&
            argbPixels.size >= width * height
        ) {
            scanArchitecturalRulers(
                argbPixels = argbPixels,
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
        val neuralRulers = decodeNeuralMetricRulers(metricRefOut20)

        val allRulers = buildList {
            addAll(objectRulers)
            addAll(archRulers)
            addAll(neuralRulers)
        }.sortedByDescending { it.confidence }

        val refinedScenes = refineSceneProbabilities(
            baseProbabilities = rawSceneProbabilities,
            rulers = allRulers,
            neuralMetricRef20 = metricRefOut20,
            hasForegroundDoorwayPortal = verticalProp.hasForegroundDoorwayPortal
        )
        val topSceneIdx = refinedScenes.indices.maxByOrNull { refinedScenes[it] } ?: 0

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

        val effectiveTargetFootY = if (hasForegroundInteractiveObject) {
            max(safeFootY, topObjFootY)
        } else {
            safeFootY
        }
        val calibratedH = if (strongPhysical.isNotEmpty()) {
            val projected = strongPhysical.take(5).map { ruler ->
                projectHeightViaGroundHorizon(
                    refImpliedH = ruler.impliedHumanHeightAtRef,
                    refFootY = ruler.footY,
                    targetFootY = effectiveTargetFootY,
                    horizonY = horizonY
                )
            }.sorted()
            val medianPhysicalH = projected[projected.size / 2]
            val topConf = strongPhysical.first().confidence.coerceIn(0.45f, 0.94f)
            val hasFacadePoleCap = strongPhysical.any {
                it.kind in setOf(
                    ReferenceAnchorKind.CONCRETE_UTILITY_POLE,
                    ReferenceAnchorKind.STREET_LAMP_POST
                )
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
                ) && it.observedSizeNorm <= 0.055f
            }
            val hasDistantPoleRuler = distantPoleRuler != null
            val poleProjH = distantPoleRuler?.let {
                projectHeightViaGroundHorizon(
                    refImpliedH = it.impliedHumanHeightAtRef,
                    refFootY = it.footY,
                    targetFootY = effectiveTargetFootY,
                    horizonY = horizonY
                )
            }
            val rulerWeight = if (hasFacadePoleCap || hasDistantPoleRuler) {
                0.86f
            } else {
                (0.40f + 0.45f * topConf).coerceIn(0.56f, 0.84f)
            }
            val blended = (rulerWeight * medianPhysicalH + (1f - rulerWeight) * safeNeuralH)
            if (poleProjH != null) {
                min(blended, max(0.35f, poleProjH * 1.25f)).coerceIn(MIN_BODY_H, 0.40f)
            } else if (hasFacadePoleCap) {
                min(blended, max(0.34f, medianPhysicalH * 1.15f)).coerceIn(MIN_BODY_H, MAX_BODY_H)
            } else {
                blended.coerceIn(MIN_BODY_H, MAX_BODY_H)
            }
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
            horizonY = horizonY,
            primaryRuler = allRulers.firstOrNull(),
            detectedRulers = allRulers,
            refinedSceneProbabilities = refinedScenes,
            refinedTopSceneIndex = topSceneIdx,
            distanceBadgeVi = formatDistanceBadgeVi(distM, calibratedH)
        )
    }

    internal fun extractObjectBoxRulers(
        detectedObjects: List<DetectedSceneObject>,
        humanHeightM: Float,
        targetFootY: Float = 0.88f,
        hasNeuralScooterContext: Boolean = false
    ): List<MetricReferenceRuler> {
        val rulers = mutableListOf<MetricReferenceRuler>()
        for (obj in detectedObjects) {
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
                    (obj.bottom >= 0.68f || obj.score >= 0.46f) &&
                    bw < 0.84f &&
                    topUnclipped &&
                    (botUnclipped || (obj.bottom <= 0.995f && bh >= 0.34f))
                ) {
                    val isLowStool = obj.category == "chair" &&
                        bh <= 0.19f &&
                        obj.bottom >= 0.78f &&
                        (bh / bw.coerceAtLeast(0.03f)) <= 1.05f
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
            verticalProp.propWidthFraction in 0.020f..0.24f
        ) {
            val cxPx = (propCx * width).toInt().coerceIn(3, width - 4)
            val halfSpan = max(2, (verticalProp.propWidthFraction * width * 0.5f).toInt())
            val y0 = (height * 0.52f).toInt().coerceIn(2, height - 4)
            val y1 = (height * 0.80f).toInt().coerceIn(y0 + 1, height - 2)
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
            val isFreeStandingPole =
                (
                    bilateralLumaDiff <= 0.18f ||
                        (
                            propCx in 0.22f..0.78f &&
                                verticalProp.propWidthFraction in 0.022f..0.075f &&
                                meanTrunkChroma <= 0.27f &&
                                bilateralLumaDiff <= 0.35f
                            )
                    ) &&
                    verticalProp.propWidthFraction >= 0.022f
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
                // Cross-check pole width against multi-story facade doorway/shutter behind it so
                // cable boxes on the pole never stretch a person above the 1st-floor awning!
                if (frameRuler != null && frameRuler.observedSizeNorm <= 0.48f) {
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
        if (verticalProp.stairRiserCount >= 4) {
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
        if (frameRuler != null) {
            rulers += frameRuler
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

    private fun extractFallbackPropRulers(
        verticalProp: VerticalPropDetection,
        humanHeightM: Float
    ): List<MetricReferenceRuler> {
        val propCx = verticalProp.propCx ?: return emptyList()
        if (verticalProp.propScore < 0.42f ||
            verticalProp.propWidthFraction !in 0.020f..0.095f
        ) {
            return emptyList()
        }
        val isThinLamp = verticalProp.propWidthFraction <= 0.036f
        val kind = if (isThinLamp) {
            ReferenceAnchorKind.STREET_LAMP_POST
        } else {
            ReferenceAnchorKind.CONCRETE_UTILITY_POLE
        }
        val impliedH = verticalProp.propWidthFraction *
            PORTRAIT_VIEWPORT_ASPECT *
            (humanHeightM / kind.canonicalMeters)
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
                // so a 2-story building is never mistaken for a single 2.10m doorway!
                val midSplitStart = bestLintelY + max(6, (height * 0.14f).toInt())
                val midSplitEnd = bestSillY - max(6, (height * 0.14f).toInt())
                if (midSplitEnd > midSplitStart) {
                    var lowerLintelY = -1
                    var lowerLintelVal = 0f
                    for (y in midSplitStart..midSplitEnd) {
                        if (rowHoriz[y] >= bestLintelVal * 0.68f && rowHoriz[y] >= 0.064f) {
                            if (rowHoriz[y] >= lowerLintelVal) {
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

    internal fun decodeNeuralMetricRulers(metricRefOut20: FloatArray?): List<MetricReferenceRuler> {
        if (metricRefOut20 == null || metricRefOut20.size < METRIC_REF_OUT_DIM) {
            return emptyList()
        }
        var bestIdx = -1
        var bestProb = 0f
        for (i in 0 until REF_CLASS_COUNT) {
            val prob = sigmoidScalar(metricRefOut20[i])
            if (prob > bestProb) {
                bestProb = prob
                bestIdx = i
            }
        }
        val kind = ReferenceAnchorKind.fromIndex(bestIdx) ?: return emptyList()
        if (bestProb < 0.48f) return emptyList()

        val refCx = metricRefOut20[REF_CLASS_COUNT].coerceIn(0.05f, 0.95f)
        val refFootY = metricRefOut20[REF_CLASS_COUNT + 1].coerceIn(0.48f, 0.98f)
        val refObsSize = metricRefOut20[REF_CLASS_COUNT + 2].coerceIn(0.01f, 0.96f)
        val refImpliedH = (0.15f + 0.80f * metricRefOut20[REF_CLASS_COUNT + 3])
            .coerceIn(MIN_BODY_H, MAX_BODY_H)

        return listOf(
            MetricReferenceRuler(
                kind = kind,
                confidence = bestProb,
                cx = refCx,
                footY = refFootY,
                observedSizeNorm = refObsSize,
                impliedHumanHeightAtRef = refImpliedH
            )
        )
    }

    internal fun resolveHorizonY(
        metricRefOut20: FloatArray?,
        perspectiveGeometry: PerspectiveGeometry,
        pitchDeg: Float
    ): Float {
        val imuHorizon = (0.47f + tan(Math.toRadians(pitchDeg.toDouble())).toFloat() * 0.52f)
            .coerceIn(-0.08f, 0.78f)
        val neuralHorizon = if (metricRefOut20 != null &&
            metricRefOut20.size >= METRIC_REF_OUT_DIM
        ) {
            (-0.15f + 1.00f * metricRefOut20[REF_CLASS_COUNT + 4]).coerceIn(-0.10f, 0.78f)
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
        hasForegroundDoorwayPortal: Boolean = false
    ): List<Float> {
        if (baseProbabilities.size != DirectorTaxonomy.SCENE_CLASSES.size) {
            return baseProbabilities
        }
        val boosted =
            FloatArray(baseProbabilities.size) { baseProbabilities[it].coerceAtLeast(1e-5f) }
        val kindStrength = FloatArray(REF_CLASS_COUNT)
        for (ruler in rulers) {
            val idx = ruler.kind.index
            if (ruler.confidence > kindStrength[idx]) {
                kindStrength[idx] = ruler.confidence
            }
        }
        if (neuralMetricRef20 != null && neuralMetricRef20.size >= REF_CLASS_COUNT) {
            for (i in 0 until REF_CLASS_COUNT) {
                val p = sigmoidScalar(neuralMetricRef20[i])
                if (p >= 0.50f) {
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
        val poleW = max(
            kindStrength[ReferenceAnchorKind.CONCRETE_UTILITY_POLE.index],
            kindStrength[ReferenceAnchorKind.STREET_LAMP_POST.index]
        )
        if (poleW >= 0.45f && !hasForegroundDoorwayPortal) {
            addEvidence("tree_pole_pillar", 0.22f * poleW)
            addEvidence("street_walkway", 0.08f * poleW)
        }
        val doorW = kindStrength[ReferenceAnchorKind.DOORWAY_ENTRANCE.index]
        if (doorW >= 0.45f) {
            addEvidence("doorway_shopfront", 0.26f * doorW)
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
