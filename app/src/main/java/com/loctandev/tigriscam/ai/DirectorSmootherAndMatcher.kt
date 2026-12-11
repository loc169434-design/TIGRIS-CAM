package com.loctandev.tigriscam.ai

import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Smoothed multi-head predictions produced by [DirectorTemporalSmoother].
 */
data class SmoothedDirectorHeads(
    val sceneProbabilities: List<Float>,
    val topSceneIndex: Int,
    val shotScaleProbabilities: List<Float>,
    val topShotScaleIndex: Int,
    val poseScores: List<Float>,
    val topPoseIndices: List<Int>,
    val topPoseIds: List<String>,
    val topPoseScores: List<Float>,
    val filterProbabilities: List<Float>,
    val topFilterIndex: Int,
    val deltaPitchDeg: Float,
    val deltaRollDeg: Float,
    val deltaZoomLog2: Float,
    val anchor: NormalizedAnchor,
    val anchorHeatmap: FloatArray? = null,
    val affordanceProbabilities: List<Float>? = null,
    val topAffordanceIndex: Int? = null,
    val contactPointXy: Pair<Float, Float>? = null,
    val metricRefOut: FloatArray? = null
)

/**
 * Pure-JVM EMA temporal smoother (`alpha = 0.25f`) and `1200ms` Top-3 pose hysteresis filter.
 */
class DirectorTemporalSmoother(
    private val alpha: Float = DEFAULT_EMA_ALPHA,
    private val hysteresisMs: Long = DEFAULT_HYSTERESIS_MS
) {
    private var isInitialized = false
    private var isHeatmapInitialized = false
    private var isAffordanceInitialized = false
    private var isContactInitialized = false
    private var isMetricRefInitialized = false
    private val emaScene = FloatArray(DirectorTaxonomy.SCENE_CLASSES.size)
    private val emaShotScale = FloatArray(DirectorTaxonomy.SHOT_SCALE_CLASSES.size)
    private val emaPose = FloatArray(DirectorTaxonomy.POSE_CLASSES.size)
    private val emaFilter = FloatArray(DirectorTaxonomy.FILTER_CLASSES.size)
    private val emaCameraReg = FloatArray(CAMERA_REG_SIZE)
    private val emaHeatmap = FloatArray(HEATMAP_SIZE)
    private val emaAffordance = FloatArray(AFFORDANCE_SIZE)
    private val emaContactXy = FloatArray(CONTACT_XY_SIZE)
    private var emaMetricRef = FloatArray(METRIC_REF_SIZE)

    private var lockedTop3Indices: List<Int> = emptyList()
    private var pendingSwitchStartMs: Long? = null
    private var sceneCutBoostPending: Boolean = false

    /**
     * Signals that the camera panned to a new scene so the next [update] snaps immediately
     * (`alpha = 0.86f`) and bypasses Top-3 pose hysteresis lag.
     */
    fun notifySceneCut() {
        sceneCutBoostPending = true
        lockedTop3Indices = emptyList()
        pendingSwitchStartMs = null
    }

    init {
        require(alpha in 0f..1f && alpha > 0f) { "alpha must be in (0, 1], got $alpha" }
        require(hysteresisMs >= 0L) { "hysteresisMs must be >= 0, got $hysteresisMs" }
    }

    /** Updates EMA buffers and applies `1200ms` hysteresis on Top-3 pose IDs. */
    fun update(
        rawSceneLogits: FloatArray,
        rawShotScaleLogits: FloatArray,
        rawPoseLogits: FloatArray,
        rawFilterLogits: FloatArray,
        rawCameraReg: FloatArray,
        timestampMs: Long,
        rawAnchorHeatmap: FloatArray? = null,
        rawAffordanceLogits: FloatArray? = null,
        rawContactXy: FloatArray? = null,
        rawMetricRefOut: FloatArray? = null
    ): SmoothedDirectorHeads {
        require(rawSceneLogits.size in 20..emaScene.size) {
            "Expected 20..${emaScene.size} scene logits, got ${rawSceneLogits.size}"
        }
        val adaptedSceneLogits = if (rawSceneLogits.size == emaScene.size) {
            rawSceneLogits
        } else {
            FloatArray(emaScene.size) { idx ->
                if (idx < rawSceneLogits.size) rawSceneLogits[idx] else -6.0f
            }
        }
        require(rawShotScaleLogits.size == emaShotScale.size) {
            "Expected ${emaShotScale.size} shot-scale logits"
        }
        require(rawPoseLogits.size in 56..emaPose.size) {
            "Expected 56..${emaPose.size} pose logits, got ${rawPoseLogits.size}"
        }
        val adaptedPoseLogits = if (rawPoseLogits.size == emaPose.size) {
            rawPoseLogits
        } else {
            FloatArray(emaPose.size) { idx ->
                if (idx < rawPoseLogits.size) rawPoseLogits[idx] else -6.0f
            }
        }
        require(rawFilterLogits.size == emaFilter.size) {
            "Expected ${emaFilter.size} filter logits"
        }
        require(rawCameraReg.size == emaCameraReg.size) {
            "Expected ${emaCameraReg.size} camera reg"
        }

        val effectiveAlpha = if (sceneCutBoostPending) {
            SCENE_CUT_BOOST_ALPHA
        } else {
            alpha
        }
        sceneCutBoostPending = false

        applyEma(adaptedSceneLogits, emaScene, isInitialized, effectiveAlpha)
        applyEma(rawShotScaleLogits, emaShotScale, isInitialized, effectiveAlpha)
        applyEma(adaptedPoseLogits, emaPose, isInitialized, effectiveAlpha)
        applyEma(rawFilterLogits, emaFilter, isInitialized, effectiveAlpha)
        applyEma(rawCameraReg, emaCameraReg, isInitialized, effectiveAlpha)
        isInitialized = true

        val smoothedHeatmap =
            if (rawAnchorHeatmap != null && rawAnchorHeatmap.size == HEATMAP_SIZE) {
                applyEma(rawAnchorHeatmap, emaHeatmap, isHeatmapInitialized, effectiveAlpha)
                isHeatmapInitialized = true
                emaHeatmap.copyOf()
            } else {
                null
            }
        val affordanceProbs =
            if (rawAffordanceLogits != null && rawAffordanceLogits.size == AFFORDANCE_SIZE) {
                applyEma(
                    rawAffordanceLogits,
                    emaAffordance,
                    isAffordanceInitialized,
                    effectiveAlpha
                )
                isAffordanceInitialized = true
                softmax(emaAffordance)
            } else {
                null
            }
        val smoothedContact =
            if (rawContactXy != null && rawContactXy.size == CONTACT_XY_SIZE) {
                applyEma(rawContactXy, emaContactXy, isContactInitialized, effectiveAlpha)
                isContactInitialized = true
                emaContactXy[0].coerceIn(0.05f, 0.95f) to emaContactXy[1].coerceIn(0.08f, 0.98f)
            } else {
                null
            }
        val smoothedMetricRef =
            if (rawMetricRefOut != null &&
                rawMetricRefOut.size in
                MetricReferenceScaleSolver.LEGACY_METRIC_REF_OUT_DIM..METRIC_REF_SIZE
            ) {
                if (emaMetricRef.size != rawMetricRefOut.size) {
                    emaMetricRef = FloatArray(rawMetricRefOut.size)
                    isMetricRefInitialized = false
                }
                applyEma(rawMetricRefOut, emaMetricRef, isMetricRefInitialized, effectiveAlpha)
                isMetricRefInitialized = true
                emaMetricRef.copyOf()
            } else {
                null
            }

        val sceneProbs = softmax(emaScene)
        val shotScaleProbs = softmax(emaShotScale)
        val poseProbs = sigmoid(emaPose)
        val filterProbs = softmax(emaFilter)

        val candidateTop3 = topKIndices(poseProbs, TOP_POSE_COUNT)
        val resolvedTop3 = updatePoseHysteresis(candidateTop3, timestampMs)

        return SmoothedDirectorHeads(
            sceneProbabilities = sceneProbs,
            topSceneIndex = argMax(sceneProbs),
            shotScaleProbabilities = shotScaleProbs,
            topShotScaleIndex = argMax(shotScaleProbs),
            poseScores = poseProbs,
            topPoseIndices = resolvedTop3,
            topPoseIds = resolvedTop3.map { DirectorTaxonomy.POSE_CLASSES[it] },
            topPoseScores = resolvedTop3.map { poseProbs[it] },
            filterProbabilities = filterProbs,
            topFilterIndex = argMax(filterProbs),
            deltaPitchDeg = emaCameraReg[0],
            deltaRollDeg = emaCameraReg[1],
            deltaZoomLog2 = emaCameraReg[2],
            anchor =
                NormalizedAnchor(
                    cx = emaCameraReg[3].coerceIn(0f, 1f),
                    cy = emaCameraReg[4].coerceIn(0f, 1f),
                    h = emaCameraReg[5].coerceIn(0f, 1f)
                ),
            anchorHeatmap = smoothedHeatmap,
            affordanceProbabilities = affordanceProbs,
            topAffordanceIndex = affordanceProbs?.let { argMax(it) },
            contactPointXy = smoothedContact,
            metricRefOut = smoothedMetricRef
        )
    }

    /** Clears EMA history and pose hysteresis state. */
    fun reset() {
        isInitialized = false
        isHeatmapInitialized = false
        isAffordanceInitialized = false
        isContactInitialized = false
        isMetricRefInitialized = false
        emaScene.fill(0f)
        emaShotScale.fill(0f)
        emaPose.fill(0f)
        emaFilter.fill(0f)
        emaCameraReg.fill(0f)
        emaHeatmap.fill(0f)
        emaAffordance.fill(0f)
        emaContactXy.fill(0f)
        emaMetricRef.fill(0f)
        lockedTop3Indices = emptyList()
        pendingSwitchStartMs = null
        sceneCutBoostPending = false
    }

    private fun updatePoseHysteresis(candidateTop3: List<Int>, timestampMs: Long): List<Int> {
        if (lockedTop3Indices.isEmpty()) {
            lockedTop3Indices = candidateTop3
            pendingSwitchStartMs = null
            return lockedTop3Indices
        }
        if (candidateTop3 == lockedTop3Indices) {
            pendingSwitchStartMs = null
            return lockedTop3Indices
        }
        val startedAt = pendingSwitchStartMs
        if (startedAt == null) {
            pendingSwitchStartMs = timestampMs
            return lockedTop3Indices
        }
        if (timestampMs - startedAt >= hysteresisMs) {
            lockedTop3Indices = candidateTop3
            pendingSwitchStartMs = null
        }
        return lockedTop3Indices
    }

    private fun applyEma(
        source: FloatArray,
        target: FloatArray,
        initialized: Boolean,
        stepAlpha: Float = alpha
    ) {
        if (!initialized) {
            source.copyInto(target)
            return
        }
        val oneMinusAlpha = 1f - stepAlpha
        for (i in target.indices) {
            target[i] = stepAlpha * source[i] + oneMinusAlpha * target[i]
        }
    }

    companion object {
        const val DEFAULT_EMA_ALPHA = 0.25f
        const val SCENE_CUT_BOOST_ALPHA = 0.86f
        const val DEFAULT_HYSTERESIS_MS = 1200L
        const val TOP_POSE_COUNT = 3
        private const val CAMERA_REG_SIZE = 6
        private const val HEATMAP_SIZE = 49
        private const val AFFORDANCE_SIZE = 8
        private const val CONTACT_XY_SIZE = 2
        private const val METRIC_REF_SIZE = MetricReferenceScaleSolver.METRIC_REF_OUT_DIM

        fun softmax(logits: FloatArray): List<Float> {
            if (logits.isEmpty()) return emptyList()
            var maxLogit = Float.NEGATIVE_INFINITY
            for (value in logits) {
                if (value > maxLogit) maxLogit = value
            }
            val exps = FloatArray(logits.size)
            var sum = 0f
            for (i in logits.indices) {
                val e = exp((logits[i] - maxLogit).toDouble()).toFloat()
                exps[i] = e
                sum += e
            }
            val safeSum = max(sum, 1e-12f)
            return List(logits.size) { i -> exps[i] / safeSum }
        }

        fun sigmoid(logits: FloatArray): List<Float> = List(logits.size) { i ->
            val x = logits[i].coerceIn(-60f, 60f)
            1f / (1f + exp(-x.toDouble()).toFloat())
        }

        private fun argMax(values: List<Float>): Int {
            var bestIdx = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in values.indices) {
                if (values[i] > bestVal) {
                    bestVal = values[i]
                    bestIdx = i
                }
            }
            return bestIdx
        }

        private fun topKIndices(values: List<Float>, k: Int): List<Int> = values.indices
            .sortedByDescending { values[it] }
            .take(min(k, values.size))
    }
}

/**
 * Pure-JVM pose similarity scorer comparing MediaPipe 33-joint landmarks against
 * canonical 14-joint templates from `taxonomy_v1.json`.
 */
object PoseMatchScorer {
    private const val MIN_MEDIAPIPE_LANDMARKS = 29
    private const val MIN_MATCHED_JOINTS = 3
    private const val MIN_SCALE_EPSILON = 1e-4f
    private const val POSE_MATCH_SIGMA = 0.30f

    private const val MP_NOSE = 0
    private const val MP_LEFT_SHOULDER = 11
    private const val MP_RIGHT_SHOULDER = 12
    private const val MP_LEFT_ELBOW = 13
    private const val MP_RIGHT_ELBOW = 14
    private const val MP_LEFT_WRIST = 15
    private const val MP_RIGHT_WRIST = 16
    private const val MP_LEFT_HIP = 23
    private const val MP_RIGHT_HIP = 24
    private const val MP_LEFT_KNEE = 25
    private const val MP_RIGHT_KNEE = 26
    private const val MP_LEFT_ANKLE = 27
    private const val MP_RIGHT_ANKLE = 28

    /**
     * Computes scale- and translation-normalized pose similarity `[0f, 1f]` between
     * a single detected 33-point MediaPipe skeleton and a canonical template map.
     */
    fun computePoseMatchScore(
        landmarks: List<PoseLandmarkPoint>,
        template: Map<String, CanonicalJointPoint>,
        minVisibility: Float = 0.2f
    ): Float {
        if (landmarks.size < MIN_MEDIAPIPE_LANDMARKS || template.isEmpty()) {
            return 0f
        }

        val detectedJoints = extractCanonicalJoints(landmarks, minVisibility)
        val commonKeys = template.keys.filter { it in detectedJoints }
        val minRequired = min(MIN_MATCHED_JOINTS, template.size)
        if (commonKeys.size < minRequired || commonKeys.isEmpty()) {
            return 0f
        }

        val detPoints = commonKeys.map { detectedJoints.getValue(it) }
        val tplPoints = commonKeys.map { template.getValue(it) }

        val normDet = normalizePoints(detPoints)
        val normTpl = normalizePoints(tplPoints)

        var sqErrDirect = 0f
        for (i in commonKeys.indices) {
            val dx = normDet[i].x - normTpl[i].x
            val dy = normDet[i].y - normTpl[i].y
            sqErrDirect += dx * dx + dy * dy
        }
        val rmsDirect = sqrt(sqErrDirect / commonKeys.size)

        // Mirror-invariant evaluation so left/right mirrored pole/tree poses score identically
        val mirrorCommonKeys =
            template.keys.filter { key -> mirrorJointName(key) in detectedJoints }
        val rmsBest =
            if (mirrorCommonKeys.size >= minRequired) {
                val mirrorDetPoints =
                    mirrorCommonKeys.map { key ->
                        val pt = detectedJoints.getValue(mirrorJointName(key))
                        CanonicalJointPoint(x = 1f - pt.x, y = pt.y)
                    }
                val mirrorTplPoints = mirrorCommonKeys.map { template.getValue(it) }
                val normMirrorDet = normalizePoints(mirrorDetPoints)
                val normMirrorTpl = normalizePoints(mirrorTplPoints)
                var sqErrMirror = 0f
                for (i in mirrorCommonKeys.indices) {
                    val dx = normMirrorDet[i].x - normMirrorTpl[i].x
                    val dy = normMirrorDet[i].y - normMirrorTpl[i].y
                    sqErrMirror += dx * dx + dy * dy
                }
                min(rmsDirect, sqrt(sqErrMirror / mirrorCommonKeys.size))
            } else {
                rmsDirect
            }

        val sigmaSq2 = 2f * POSE_MATCH_SIGMA * POSE_MATCH_SIGMA
        return exp(-(rmsBest * rmsBest) / sigmaSq2).coerceIn(0f, 1f)
    }

    private fun mirrorJointName(jointName: String): String = when {
        jointName.startsWith("l_") -> "r_" + jointName.removePrefix("l_")
        jointName.startsWith("r_") -> "l_" + jointName.removePrefix("r_")
        else -> jointName
    }

    /**
     * Evaluates single- or multi-person (`DUO`/`CREW`) pose templates against all detected
     * MediaPipe skeletons, ordering persons left-to-right by shoulder/pose centroid X.
     */
    fun computeMultiPersonPoseMatchScore(
        detectedPoses: List<List<PoseLandmarkPoint>>,
        template: CanonicalPoseTemplate,
        minVisibility: Float = 0.2f
    ): Float {
        val templatePersons = template.skeletonPersons
        if (templatePersons.isEmpty() || detectedPoses.size < templatePersons.size) {
            return 0f
        }

        if (templatePersons.size == 1) {
            var bestScore = 0f
            for (pose in detectedPoses) {
                val score = computePoseMatchScore(pose, templatePersons[0], minVisibility)
                if (score > bestScore) bestScore = score
            }
            return bestScore
        }

        val sortedTemplates = templatePersons.sortedBy { person -> averageX(person.values) }
        val sortedDetected =
            detectedPoses
                .filter { it.size >= MIN_MEDIAPIPE_LANDMARKS }
                .sortedBy { pose ->
                    0.5f * (pose[MP_LEFT_SHOULDER].x + pose[MP_RIGHT_SHOULDER].x)
                }

        if (sortedDetected.size < sortedTemplates.size) {
            return 0f
        }

        var scoreSum = 0f
        for (i in sortedTemplates.indices) {
            scoreSum += computePoseMatchScore(sortedDetected[i], sortedTemplates[i], minVisibility)
        }
        return (scoreSum / sortedTemplates.size).coerceIn(0f, 1f)
    }

    private fun extractCanonicalJoints(
        landmarks: List<PoseLandmarkPoint>,
        minVisibility: Float
    ): Map<String, CanonicalJointPoint> {
        val result = HashMap<String, CanonicalJointPoint>(14)
        val lShoulder = landmarks[MP_LEFT_SHOULDER]
        val rShoulder = landmarks[MP_RIGHT_SHOULDER]
        // Align anatomical left/right to viewer left/right used in taxonomy_v1.json.
        val swapSides = lShoulder.x > rShoulder.x

        fun putIfVisible(name: String, index: Int) {
            val lm = landmarks[index]
            if (lm.visibility >= minVisibility) {
                result[name] = CanonicalJointPoint(lm.x, lm.y)
            }
        }

        putIfVisible("head", MP_NOSE)
        putIfVisible("l_shoulder", if (swapSides) MP_RIGHT_SHOULDER else MP_LEFT_SHOULDER)
        putIfVisible("r_shoulder", if (swapSides) MP_LEFT_SHOULDER else MP_RIGHT_SHOULDER)
        putIfVisible("l_elbow", if (swapSides) MP_RIGHT_ELBOW else MP_LEFT_ELBOW)
        putIfVisible("r_elbow", if (swapSides) MP_LEFT_ELBOW else MP_RIGHT_ELBOW)
        putIfVisible("l_wrist", if (swapSides) MP_RIGHT_WRIST else MP_LEFT_WRIST)
        putIfVisible("r_wrist", if (swapSides) MP_LEFT_WRIST else MP_RIGHT_WRIST)
        putIfVisible("l_hip", if (swapSides) MP_RIGHT_HIP else MP_LEFT_HIP)
        putIfVisible("r_hip", if (swapSides) MP_LEFT_HIP else MP_RIGHT_HIP)
        putIfVisible("l_knee", if (swapSides) MP_RIGHT_KNEE else MP_LEFT_KNEE)
        putIfVisible("r_knee", if (swapSides) MP_LEFT_KNEE else MP_RIGHT_KNEE)
        putIfVisible("l_ankle", if (swapSides) MP_RIGHT_ANKLE else MP_LEFT_ANKLE)
        putIfVisible("r_ankle", if (swapSides) MP_LEFT_ANKLE else MP_RIGHT_ANKLE)

        if (lShoulder.visibility >= minVisibility && rShoulder.visibility >= minVisibility) {
            val midShoulderX = 0.5f * (lShoulder.x + rShoulder.x)
            val midShoulderY = 0.5f * (lShoulder.y + rShoulder.y)
            val nose = landmarks[MP_NOSE]
            if (nose.visibility >= minVisibility) {
                result["neck"] =
                    CanonicalJointPoint(
                        x = 0.7f * midShoulderX + 0.3f * nose.x,
                        y = 0.7f * midShoulderY + 0.3f * nose.y
                    )
            } else {
                result["neck"] = CanonicalJointPoint(x = midShoulderX, y = midShoulderY)
            }
        }
        return result
    }

    private fun normalizePoints(points: List<CanonicalJointPoint>): List<CanonicalJointPoint> {
        var meanX = 0f
        var meanY = 0f
        for (p in points) {
            meanX += p.x
            meanY += p.y
        }
        meanX /= points.size
        meanY /= points.size

        var sqRadiusSum = 0f
        for (p in points) {
            val dx = p.x - meanX
            val dy = p.y - meanY
            sqRadiusSum += dx * dx + dy * dy
        }
        val rmsScale = max(sqrt(sqRadiusSum / points.size), MIN_SCALE_EPSILON)
        return points.map { p ->
            CanonicalJointPoint(
                x = (p.x - meanX) / rmsScale,
                y = (p.y - meanY) / rmsScale
            )
        }
    }

    private fun averageX(points: Collection<CanonicalJointPoint>): Float {
        if (points.isEmpty()) return 0.5f
        var sum = 0f
        for (p in points) sum += p.x
        return sum / points.size
    }
}

/**
 * Pure-JVM state machine for hands-free Smart Auto-Shutter.
 *
 * Triggers a `3..2..1..FIRE` countdown on either:
 * - `600ms` continuous hold of (`poseMatchScore >= 0.88f`, `motionDelta <= threshold`, `allEyesOpen`)
 * - `400ms` continuous hold of `Open_Palm` gesture
 * Followed by a `2500ms` post-fire cooldown.
 */
class AutoShutterStateMachine(
    private val poseHoldDurationMs: Long = DEFAULT_POSE_HOLD_MS,
    private val palmHoldDurationMs: Long = DEFAULT_PALM_HOLD_MS,
    private val countdownStepMs: Long = DEFAULT_COUNTDOWN_STEP_MS,
    private val cooldownDurationMs: Long = DEFAULT_COOLDOWN_MS,
    private val poseMatchThreshold: Float = DEFAULT_POSE_MATCH_THRESHOLD,
    private val motionDeltaThreshold: Float = DEFAULT_MOTION_DELTA_THRESHOLD
) {
    var mode: AutoShutterMode = AutoShutterMode.OFF
        set(value) {
            if (field != value) {
                field = value
                if (value == AutoShutterMode.OFF) {
                    reset()
                }
            }
        }

    private var currentStep: AutoShutterStep = AutoShutterStep.IDLE
    private var poseHoldStartMs: Long? = null
    private var palmHoldStartMs: Long? = null
    private var countdownStartMs: Long = 0L
    private var cooldownUntilMs: Long = 0L
    private var activeTriggerReason: AutoShutterTriggerReason? = null

    /** Resets all hold, countdown, and cooldown timers to [AutoShutterStep.IDLE]. */
    fun reset() {
        currentStep = AutoShutterStep.IDLE
        poseHoldStartMs = null
        palmHoldStartMs = null
        countdownStartMs = 0L
        cooldownUntilMs = 0L
        activeTriggerReason = null
    }

    /** Advances the state machine for the frame at [timestampMs]. */
    fun update(
        timestampMs: Long,
        poseMatchScore: Float,
        motionDelta: Float,
        allEyesOpen: Boolean,
        isOpenPalmDetected: Boolean
    ): AutoShutterStatus {
        if (mode == AutoShutterMode.OFF) {
            reset()
            return AutoShutterStatus(mode = AutoShutterMode.OFF, step = AutoShutterStep.IDLE)
        }

        if (currentStep == AutoShutterStep.FIRE) {
            currentStep = AutoShutterStep.COOLDOWN
        }

        if (currentStep == AutoShutterStep.COOLDOWN) {
            val remaining = cooldownUntilMs - timestampMs
            if (remaining > 0L) {
                return AutoShutterStatus(
                    mode = mode,
                    step = AutoShutterStep.COOLDOWN,
                    holdProgress = 0f,
                    countdownNumber = null,
                    triggerReason = activeTriggerReason,
                    remainingCooldownMs = remaining
                )
            }
            currentStep = AutoShutterStep.IDLE
            activeTriggerReason = null
        }

        if (currentStep == AutoShutterStep.COUNTDOWN_3 ||
            currentStep == AutoShutterStep.COUNTDOWN_2 ||
            currentStep == AutoShutterStep.COUNTDOWN_1
        ) {
            return advanceCountdown(timestampMs)
        }

        return evaluateHoldTriggers(
            timestampMs = timestampMs,
            poseMatchScore = poseMatchScore,
            motionDelta = motionDelta,
            allEyesOpen = allEyesOpen,
            isOpenPalmDetected = isOpenPalmDetected
        )
    }

    private fun evaluateHoldTriggers(
        timestampMs: Long,
        poseMatchScore: Float,
        motionDelta: Float,
        allEyesOpen: Boolean,
        isOpenPalmDetected: Boolean
    ): AutoShutterStatus {
        val poseAllowed = mode == AutoShutterMode.POSE_OR_PALM || mode == AutoShutterMode.POSE_ONLY
        val palmAllowed = mode == AutoShutterMode.POSE_OR_PALM || mode == AutoShutterMode.PALM_ONLY

        val poseConditionMet =
            poseAllowed &&
                poseMatchScore >= poseMatchThreshold &&
                motionDelta <= motionDeltaThreshold &&
                allEyesOpen
        val palmConditionMet = palmAllowed && isOpenPalmDetected

        poseHoldStartMs = if (poseConditionMet) (poseHoldStartMs ?: timestampMs) else null
        palmHoldStartMs = if (palmConditionMet) (palmHoldStartMs ?: timestampMs) else null

        val palmElapsed = palmHoldStartMs?.let { max(0L, timestampMs - it) } ?: 0L
        val poseElapsed = poseHoldStartMs?.let { max(0L, timestampMs - it) } ?: 0L

        if (palmHoldStartMs != null && palmElapsed >= palmHoldDurationMs) {
            return startCountdown(timestampMs, AutoShutterTriggerReason.OPEN_PALM)
        }
        if (poseHoldStartMs != null && poseElapsed >= poseHoldDurationMs) {
            return startCountdown(timestampMs, AutoShutterTriggerReason.POSE_MATCH)
        }

        val palmProgress =
            if (palmHoldStartMs != null) {
                (palmElapsed.toFloat() / max(1L, palmHoldDurationMs)).coerceIn(0f, 0.999f)
            } else {
                0f
            }
        val poseProgress =
            if (poseHoldStartMs != null) {
                (poseElapsed.toFloat() / max(1L, poseHoldDurationMs)).coerceIn(0f, 0.999f)
            } else {
                0f
            }

        return when {
            palmHoldStartMs != null && palmProgress >= poseProgress -> {
                currentStep = AutoShutterStep.HOLDING
                activeTriggerReason = AutoShutterTriggerReason.OPEN_PALM
                AutoShutterStatus(
                    mode = mode,
                    step = AutoShutterStep.HOLDING,
                    holdProgress = palmProgress,
                    triggerReason = AutoShutterTriggerReason.OPEN_PALM
                )
            }

            poseHoldStartMs != null -> {
                currentStep = AutoShutterStep.HOLDING
                activeTriggerReason = AutoShutterTriggerReason.POSE_MATCH
                AutoShutterStatus(
                    mode = mode,
                    step = AutoShutterStep.HOLDING,
                    holdProgress = poseProgress,
                    triggerReason = AutoShutterTriggerReason.POSE_MATCH
                )
            }

            else -> {
                currentStep = AutoShutterStep.IDLE
                activeTriggerReason = null
                AutoShutterStatus(mode = mode, step = AutoShutterStep.IDLE)
            }
        }
    }

    private fun startCountdown(
        timestampMs: Long,
        reason: AutoShutterTriggerReason
    ): AutoShutterStatus {
        poseHoldStartMs = null
        palmHoldStartMs = null
        countdownStartMs = timestampMs
        activeTriggerReason = reason
        currentStep = AutoShutterStep.COUNTDOWN_3
        return AutoShutterStatus(
            mode = mode,
            step = AutoShutterStep.COUNTDOWN_3,
            holdProgress = 1f,
            countdownNumber = 3,
            triggerReason = reason
        )
    }

    private fun advanceCountdown(timestampMs: Long): AutoShutterStatus {
        val elapsed = max(0L, timestampMs - countdownStartMs)
        return when {
            elapsed < countdownStepMs -> {
                currentStep = AutoShutterStep.COUNTDOWN_3
                AutoShutterStatus(
                    mode = mode,
                    step = AutoShutterStep.COUNTDOWN_3,
                    holdProgress = 1f,
                    countdownNumber = 3,
                    triggerReason = activeTriggerReason
                )
            }

            elapsed < countdownStepMs * 2L -> {
                currentStep = AutoShutterStep.COUNTDOWN_2
                AutoShutterStatus(
                    mode = mode,
                    step = AutoShutterStep.COUNTDOWN_2,
                    holdProgress = 1f,
                    countdownNumber = 2,
                    triggerReason = activeTriggerReason
                )
            }

            elapsed < countdownStepMs * 3L -> {
                currentStep = AutoShutterStep.COUNTDOWN_1
                AutoShutterStatus(
                    mode = mode,
                    step = AutoShutterStep.COUNTDOWN_1,
                    holdProgress = 1f,
                    countdownNumber = 1,
                    triggerReason = activeTriggerReason
                )
            }

            else -> {
                currentStep = AutoShutterStep.FIRE
                cooldownUntilMs = timestampMs + cooldownDurationMs
                AutoShutterStatus(
                    mode = mode,
                    step = AutoShutterStep.FIRE,
                    holdProgress = 1f,
                    countdownNumber = null,
                    triggerReason = activeTriggerReason
                )
            }
        }
    }

    companion object {
        const val DEFAULT_POSE_HOLD_MS = 600L
        const val DEFAULT_PALM_HOLD_MS = 400L
        const val DEFAULT_COUNTDOWN_STEP_MS = 1000L
        const val DEFAULT_COOLDOWN_MS = 2500L
        const val DEFAULT_POSE_MATCH_THRESHOLD = 0.88f
        const val DEFAULT_MOTION_DELTA_THRESHOLD = 0.025f
    }
}
