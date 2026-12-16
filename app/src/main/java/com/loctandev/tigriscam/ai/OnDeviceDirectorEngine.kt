package com.loctandev.tigriscam.ai

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.PowerManager
import android.util.Log
import java.io.Closeable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Coordinates MediaPipe perception, LiteRT `TigrisDirectorNet` inference, temporal EMA/hysteresis
 * smoothing, pose matching, and Smart Auto-Shutter on a dedicated background thread.
 *
 * Frame cadence is throttled to `95ms` (~10.5 FPS) normally or `250ms` (~4 FPS) when device
 * thermal status reaches [PowerManager.THERMAL_STATUS_MODERATE] or higher (API 29+).
 */
class OnDeviceDirectorEngine internal constructor(
    private val interpreterProvider: () -> TigrisDirectorInterpreter,
    private val visionAnalyzerProvider: () -> VisionPerceptionAnalyzer,
    private val poseTemplatesProvider: () -> Map<String, CanonicalPoseTemplate>,
    private val isThermallyThrottledProvider: () -> Boolean,
    private val modelSelectionProvider: () -> ActiveDirectorModelSelection = {
        ActiveDirectorModelSelection()
    },
    private val modelUpdateAction: () -> Unit = {},
    private val bitmapCopier: (Bitmap) -> Bitmap? = { bitmap ->
        runCatching { bitmap.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
    },
    private val executor: ExecutorService =
        Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "tigris-director-ai").apply { isDaemon = true }
        }
) : Closeable {
    private constructor(
        appContext: Context,
        sharedSelectionProvider: () -> ActiveDirectorModelSelection
    ) : this(
        interpreterProvider = createInterpreterProvider(appContext, sharedSelectionProvider),
        visionAnalyzerProvider = createVisionAnalyzerProvider(appContext),
        poseTemplatesProvider = createPoseTemplatesProvider(appContext),
        isThermallyThrottledProvider = createThermalProvider(appContext),
        modelSelectionProvider = sharedSelectionProvider,
        modelUpdateAction = createModelUpdateAction(appContext)
    )

    constructor(context: Context) : this(
        appContext = context.applicationContext,
        sharedSelectionProvider = createSharedSelectionProvider(context.applicationContext)
    )

    private val smoother = DirectorTemporalSmoother(
        alpha = LIVE_EMA_ALPHA,
        hysteresisMs = LIVE_HYSTERESIS_MS
    )
    private val autoShutterStateMachine = AutoShutterStateMachine()
    private val anchorTracker = AnchorMotionTracker()
    private val previousSceneSignature = FloatArray(SCENE_SIG_CELLS * 3)
    private val currentSceneSignature = FloatArray(SCENE_SIG_CELLS * 3)
    private var hasPreviousSceneSignature = false

    private val _output = MutableStateFlow<DirectorFrameOutput?>(null)
    val output: StateFlow<DirectorFrameOutput?> = _output.asStateFlow()

    private val lifecycleLock = Any()
    private val isClosed = AtomicBoolean(false)
    private val isProcessing = AtomicBoolean(false)

    @Volatile
    private var initAttempted = false

    private var interpreter: TigrisDirectorInterpreter? = null
    private var visionAnalyzer: VisionPerceptionAnalyzer? = null
    private var poseTemplates: Map<String, CanonicalPoseTemplate> = emptyMap()
    private var activeModelSelection: ActiveDirectorModelSelection = ActiveDirectorModelSelection()

    @Volatile
    private var lastSubmittedTimestampMs: Long = Long.MIN_VALUE

    @Volatile
    private var lastProcessedTimestampMs: Long = Long.MIN_VALUE

    @Volatile
    private var selectedPoseId: String? = null

    @Volatile
    private var preferredSubjectGroupCode: Int? = null

    private val propScratchPixels =
        IntArray(TigrisDirectorInterpreter.INPUT_WIDTH * TigrisDirectorInterpreter.INPUT_HEIGHT)

    init {
        runCatching {
            executor.execute {
                ensureInitializedOnWorker()
            }
        }
    }

    /** Sets the Smart Auto-Shutter operating mode. */
    fun setAutoShutterMode(mode: AutoShutterMode) {
        autoShutterStateMachine.mode = mode
    }

    /** Overrides the target pose ID used for [DirectorFrameOutput.poseMatchScore] evaluation. */
    fun setSelectedPoseId(poseId: String?) {
        if (selectedPoseId != poseId) {
            selectedPoseId = poseId
            anchorTracker.reset()
        }
    }

    /** Overrides the preferred subject group (`0 = HER, 1 = HIM, 2 = DUO, 3 = CREW`, or `null`). */
    fun setPreferredSubjectGroupCode(groupCode: Int?) {
        preferredSubjectGroupCode = groupCode?.coerceIn(0, 3)
    }

    /**
     * Submits a 224x224 frame and live sensor telemetry for asynchronous analysis.
     *
     * Drops frames arriving faster than the active throttle interval (`95ms` normal / `250ms`
     * thermally throttled) or while a previous frame is still running.
     */
    fun analyzeFrame(
        bitmap224: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        timestampMs: Long
    ) {
        if (isClosed.get()) return

        val throttled = isThermallyThrottledProvider()
        val minIntervalMs = if (throttled) THROTTLED_INTERVAL_MS else NORMAL_INTERVAL_MS
        val lastTimestamp = lastSubmittedTimestampMs
        if (lastTimestamp != Long.MIN_VALUE && timestampMs - lastTimestamp < minIntervalMs) {
            return
        }
        if (!isProcessing.compareAndSet(false, true)) {
            return
        }
        lastSubmittedTimestampMs = timestampMs

        try {
            executor.execute {
                try {
                    if (!isClosed.get()) {
                        processFrameOnWorker(
                            bitmap224 = bitmap224,
                            pitchDeg = pitchDeg,
                            rollDeg = rollDeg,
                            zoomRatio = zoomRatio,
                            timestampMs = timestampMs,
                            isThrottled = throttled
                        )
                    }
                } finally {
                    isProcessing.set(false)
                }
            }
        } catch (_: Throwable) {
            isProcessing.set(false)
        }
    }

    override fun close() {
        if (!isClosed.compareAndSet(false, true)) return
        executor.shutdown()
        synchronized(lifecycleLock) {
            runCatching { visionAnalyzer?.close() }
            runCatching { interpreter?.close() }
            visionAnalyzer = null
            interpreter = null
        }
    }

    private fun ensureInitializedOnWorker() {
        if (isClosed.get() || initAttempted) return
        initAttempted = true

        val loadedTemplates = runCatching { poseTemplatesProvider() }
            .onFailure { error ->
                runCatching { Log.w(TAG, "Failed to load pose templates", error) }
            }
            .getOrDefault(emptyMap())

        val loadedVision = if (!isClosed.get()) {
            runCatching { visionAnalyzerProvider() }
                .onFailure { error ->
                    runCatching {
                        Log.w(TAG, "Failed to initialize MediaPipe vision analyzer", error)
                    }
                }
                .getOrNull()
        } else {
            null
        }

        val loadedSelection = if (!isClosed.get()) {
            runCatching { modelSelectionProvider() }
                .getOrDefault(ActiveDirectorModelSelection())
        } else {
            ActiveDirectorModelSelection()
        }

        val loadedInterpreter = if (!isClosed.get()) {
            runCatching { interpreterProvider() }
                .onFailure { error ->
                    runCatching { Log.w(TAG, "Failed to initialize LiteRT interpreter", error) }
                }
                .getOrNull()
        } else {
            null
        }

        synchronized(lifecycleLock) {
            if (isClosed.get()) {
                runCatching { loadedVision?.close() }
                runCatching { loadedInterpreter?.close() }
                visionAnalyzer = null
                interpreter = null
                poseTemplates = emptyMap()
                activeModelSelection = ActiveDirectorModelSelection()
            } else {
                poseTemplates = loadedTemplates
                visionAnalyzer = loadedVision
                interpreter = loadedInterpreter
                activeModelSelection = loadedSelection
            }
        }

        if (!isClosed.get()) {
            runCatching { modelUpdateAction() }
        }
    }

    private fun processFrameOnWorker(
        bitmap224: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        timestampMs: Long,
        isThrottled: Boolean
    ) {
        ensureInitializedOnWorker()
        if (isClosed.get()) return
        val activeInterpreter = interpreter ?: return

        val totalStartNs = System.nanoTime()

        val propDetection =
            runCatching { VerticalPropAnalyzer.analyzeBitmap(bitmap224, propScratchPixels) }
                .getOrDefault(VerticalPropDetection())
        val isSceneCut = runCatching {
            detectSceneCutFromPixels(
                argbPixels = propScratchPixels,
                width = bitmap224.width,
                height = bitmap224.height
            )
        }.getOrDefault(false)
        if (isSceneCut) {
            smoother.notifySceneCut()
            anchorTracker.reset()
        }
        val perspectiveGeometry =
            runCatching {
                PerspectiveGeometryAnalyzer.analyzeArgb(
                    argbPixels = propScratchPixels,
                    width = bitmap224.width,
                    height = bitmap224.height
                )
            }.getOrDefault(PerspectiveGeometry())

        val needFaceAndHand = autoShutterStateMachine.mode != AutoShutterMode.OFF
        val rawPerception = visionAnalyzer?.let { analyzer ->
            val visionBitmap = bitmapCopier(bitmap224) ?: bitmap224
            try {
                runCatching {
                    analyzer.analyze(
                        bitmap = visionBitmap,
                        requireFaceAndGesture = needFaceAndHand,
                        forceObjectRefresh = isSceneCut
                    )
                }
                    .onFailure { error ->
                        runCatching { Log.w(TAG, "Vision perception failed", error) }
                    }
                    .getOrNull()
            } finally {
                if (visionBitmap !== bitmap224 &&
                    runCatching { !visionBitmap.isRecycled }.getOrDefault(false)
                ) {
                    runCatching { visionBitmap.recycle() }
                }
            }
        } ?: MediaPipePerception()
        val upgradedPerception = rawPerception.copy(
            detectedObjects = runCatching {
                ObjectContactDocker.upgradeMislabeledScooterDetections(
                    argbPixels = propScratchPixels,
                    width = bitmap224.width,
                    height = bitmap224.height,
                    detectedObjects = rawPerception.detectedObjects
                )
            }.getOrDefault(rawPerception.detectedObjects)
        )
        val perception = sanitizeHallucinatedPolePosePerception(
            perception = upgradedPerception,
            propDetection = propDetection
        )
        val subjectGroupCode =
            DirectorTaxonomy.inferSubjectGroupCode(
                personCount = perception.personCount,
                preferredGroupCode = preferredSubjectGroupCode
            )
        val lightingReport =
            runCatching {
                SceneLightingAnalyzer.analyzePixels(
                    argbPixels = propScratchPixels,
                    width = bitmap224.width,
                    height = bitmap224.height,
                    poseLandmarks = perception.poseLandmarks
                )
            }.getOrDefault(SceneLightingReport())
        val shotScaleHint = DirectorShotScale.hintFromZoomRatio(zoomRatio)

        val rawOutput =
            runCatching {
                activeInterpreter.infer(
                    bitmap224 = bitmap224,
                    pitchDeg = pitchDeg,
                    rollDeg = rollDeg,
                    zoomRatio = zoomRatio,
                    subjectGroupCode = subjectGroupCode,
                    shotScaleHint = shotScaleHint
                )
            }.onFailure { error ->
                runCatching { Log.w(TAG, "Director inference failed", error) }
            }.getOrNull() ?: return

        val smoothed =
            smoother.update(
                rawSceneLogits = rawOutput.sceneLogits,
                rawShotScaleLogits = rawOutput.shotScaleLogits,
                rawPoseLogits = rawOutput.poseLogits,
                rawFilterLogits = rawOutput.filterLogits,
                rawCameraReg = rawOutput.cameraReg,
                timestampMs = timestampMs,
                rawAnchorHeatmap = rawOutput.anchorHeatmap,
                rawAffordanceLogits = rawOutput.affordanceLogits,
                rawContactXy = rawOutput.contactXy,
                rawMetricRefOut = rawOutput.metricRefOut
            )

        val neuralAffordance = smoothed.topAffordanceIndex?.let { idx ->
            AffordanceKind.entries.getOrNull(idx)
        }
        val hasRealPersonInFrame =
            perception.poseLandmarks.any { it.size >= 29 } ||
                perception.detectedObjects.any { it.category == "person" && it.score >= 0.45f }
        val rawFootY = (smoothed.anchor.cy + 0.5f * smoothed.anchor.h).coerceIn(0.58f, 0.985f)
        val seatFacesLeft =
            ObjectContactDocker.inferSeatFacesLeft(
                argbPixels = propScratchPixels,
                width = bitmap224.width,
                height = bitmap224.height,
                detectedObjects = perception.detectedObjects
            )
        val mirrorSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("mirror_elevator_indoor")
        val rawMirrorSceneProb = smoothed.sceneProbabilities.getOrElse(mirrorSceneIdx) { 0f }
        val rawTopSceneId =
            DirectorTaxonomy.SCENE_CLASSES.getOrElse(smoothed.topSceneIndex) { "open_plaza" }
        val neuralMirrorRulerProb = smoothed.metricRefOut?.let { mref ->
            if (mref.size > ReferenceAnchorKind.FULL_LENGTH_MIRROR.index) {
                val logit = mref[ReferenceAnchorKind.FULL_LENGTH_MIRROR.index].coerceIn(-16f, 16f)
                1f / (1f + kotlin.math.exp(-logit))
            } else {
                0f
            }
        } ?: 0f
        val hasOutdoorVehicle = perception.detectedObjects.any {
            it.category in OUTDOOR_VEHICLE_CATEGORIES && it.score >= 0.22f
        }
        val hasIndoorMirrorEvidence =
            rawTopSceneId in INDOOR_MIRROR_COMPATIBLE_SCENES ||
                rawMirrorSceneProb >= 0.12f ||
                neuralMirrorRulerProb >= 0.34f
        val isOutdoorNotMirror =
            propDetection.hasFullLengthMirrorFrame &&
                (hasOutdoorVehicle || !hasIndoorMirrorEvidence)
        val stairsSceneIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("stairs_steps")
        val rawStairsSceneProb = smoothed.sceneProbabilities.getOrElse(stairsSceneIdx) { 0f }
        val suppressSteepDownFalseStairs =
            pitchDeg <= DeadZoneAndExtremeAngleSolver.GROUND_OVERHEAD_MAX_PITCH_DEG &&
                rawStairsSceneProb < 0.25f
        val effectiveProp = propDetection.let { baseProp ->
            val noFalseMirror = if (isOutdoorNotMirror) {
                baseProp.copy(
                    hasFullLengthMirrorFrame = false,
                    mirrorTopY = null,
                    mirrorBottomY = null
                )
            } else {
                baseProp
            }
            if (suppressSteepDownFalseStairs && noFalseMirror.stairRiserCount > 0) {
                noFalseMirror.copy(stairRiserCount = 0)
            } else {
                noFalseMirror
            }
        }
        val metricCalibration =
            MetricReferenceScaleSolver.calibrate(
                argbPixels = propScratchPixels,
                width = bitmap224.width,
                height = bitmap224.height,
                detectedObjects = perception.detectedObjects,
                verticalProp = effectiveProp,
                perspectiveGeometry = perspectiveGeometry,
                neuralBodyH = smoothed.anchor.h,
                targetFootY = rawFootY,
                pitchDeg = pitchDeg,
                zoomRatio = zoomRatio,
                subjectGroupCode = subjectGroupCode,
                rawSceneProbabilities = smoothed.sceneProbabilities,
                metricRefOut20 = smoothed.metricRefOut,
                hasRealPersonInFrame = hasRealPersonInFrame,
                neuralAffordanceKind = neuralAffordance
            )

        val topSceneIdx = metricCalibration.refinedTopSceneIndex
        val topSceneId = DirectorTaxonomy.SCENE_CLASSES[topSceneIdx]
        val refinedSceneProbs = metricCalibration.refinedSceneProbabilities
        val topSceneScore = refinedSceneProbs[topSceneIdx]
        val topShotScaleIdx = smoothed.topShotScaleIndex
        val topFilterIdx = smoothed.topFilterIndex
        val calibratedNeuralAnchor =
            NormalizedAnchor(
                cx = smoothed.anchor.cx,
                cy = (rawFootY - 0.5f * metricCalibration.calibratedBodyH).coerceIn(0.14f, 0.88f),
                h = metricCalibration.calibratedBodyH
            )

        val spatialSolution =
            SpatialAffordanceSolver.solve(
                detectedObjects = perception.detectedObjects,
                verticalProp = effectiveProp,
                neuralAnchor = calibratedNeuralAnchor,
                anchorHeatmap49 = smoothed.anchorHeatmap,
                neuralTopPoseIds = smoothed.topPoseIds,
                topSceneId = topSceneId,
                topSceneScore = topSceneScore,
                subjectGroupCode = subjectGroupCode,
                zoomRatio = zoomRatio,
                poseLandmarks = perception.poseLandmarks,
                neuralAffordanceKind = neuralAffordance,
                neuralContactXy = smoothed.contactPointXy,
                seatFacesLeft = seatFacesLeft,
                primaryReferenceKind = metricCalibration.primaryRuler?.kind,
                hasStrongRecedingAlley = perspectiveGeometry.hasStrongPerspective,
                argbPixels = propScratchPixels,
                frameWidth = bitmap224.width,
                frameHeight = bitmap224.height
            )
        val hasLockedPropForHarmony =
            hasRealPersonInFrame ||
                spatialSolution.effectivePropCx != null ||
                spatialSolution.primaryPropLabel == "sandy_shoreline" ||
                effectiveProp.hasFullLengthMirrorFrame ||
                effectiveProp.hasForegroundDoorwayPortal ||
                spatialSolution.affordanceKind !in setOf(
                    AffordanceKind.FREE_STANDING,
                    AffordanceKind.FLORAL_GARDEN
                )
        val initialDeadZoneTriage =
            DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
                argbPixels = propScratchPixels,
                width = bitmap224.width,
                height = bitmap224.height,
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                subjectGroupCode = subjectGroupCode,
                detectedObjects = perception.detectedObjects,
                affordanceKind = spatialSolution.affordanceKind,
                obstacleCoverage = spatialSolution.obstacleCoverage,
                estimatedDistanceMeters = metricCalibration.estimatedDistanceMeters,
                fallbackMeanLuma = lightingReport.meanLuma,
                fallbackTopPoseIds = spatialSolution.rankedPoseIds,
                topSceneId = topSceneId,
                verticalProp = effectiveProp
            )
        val aestheticHarmony =
            runCatching {
                AestheticHarmonyAnalyzer.analyzePixels(
                    argbPixels = propScratchPixels,
                    width = bitmap224.width,
                    height = bitmap224.height,
                    topSceneId = topSceneId,
                    affordanceKind = spatialSolution.affordanceKind,
                    baseAnchor = spatialSolution.anchor,
                    hasLockedPhysicalProp = hasLockedPropForHarmony,
                    deadZoneMode = initialDeadZoneTriage.mode
                )
            }.getOrDefault(AestheticHarmonyReport())
        val harmonyAdjustedAnchor = if (
            !hasLockedPropForHarmony &&
            initialDeadZoneTriage.mode == DeadZoneTriageMode.NORMAL &&
            aestheticHarmony.recommendedThirdCx != null
        ) {
            spatialSolution.anchor.copy(
                cx = aestheticHarmony.recommendedThirdCx.coerceIn(0.22f, 0.78f)
            )
        } else {
            spatialSolution.anchor
        }
        val tracked =
            anchorTracker.update(
                argbPixels = propScratchPixels,
                width = bitmap224.width,
                height = bitmap224.height,
                targetAnchor = harmonyAdjustedAnchor,
                affordanceKind = spatialSolution.affordanceKind,
                referenceCx = spatialSolution.effectivePropCx ?: harmonyAdjustedAnchor.cx
            )
        val finalMetricCalibration = if (!hasRealPersonInFrame) {
            MetricReferenceScaleSolver.recalibrateForPlacedAnchor(
                initialCalibration = metricCalibration,
                placedAnchor = tracked.anchor,
                primaryPropLabel = spatialSolution.primaryPropLabel,
                verticalProp = effectiveProp,
                detectedObjects = perception.detectedObjects,
                argbPixels = propScratchPixels,
                width = bitmap224.width,
                height = bitmap224.height,
                subjectGroupCode = subjectGroupCode,
                zoomRatio = zoomRatio
            )
        } else {
            metricCalibration
        }
        val deadZoneTriage =
            DeadZoneAndExtremeAngleSolver.evaluate(
                textureStats = initialDeadZoneTriage.textureStats,
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                category = DeadZoneAndExtremeAngleSolver.categoryFromSubjectGroupCode(
                    subjectGroupCode
                ),
                detectedObjects = perception.detectedObjects,
                affordanceKind = spatialSolution.affordanceKind,
                obstacleCoverage = spatialSolution.obstacleCoverage,
                estimatedDistanceMeters = finalMetricCalibration.estimatedDistanceMeters,
                fallbackTopPoseIds = spatialSolution.rankedPoseIds,
                isCloseGroundSurfaceFrame = initialDeadZoneTriage.isCloseGroundSurfaceFrame
            )
        val resolvedTopPoseIds =
            if (deadZoneTriage.rankedPoseIds.isNotEmpty()) {
                deadZoneTriage.rankedPoseIds
            } else {
                spatialSolution.rankedPoseIds
            }
        val resolvedAnchor = deadZoneTriage.overrideAnchor ?: tracked.anchor
        val resolvedShotScale =
            deadZoneTriage.recommendedShotScale ?: DirectorShotScale.fromIndex(topShotScaleIdx)

        val activePoseId = selectedPoseId ?: resolvedTopPoseIds.firstOrNull()
        val activeTemplate = activePoseId?.let { poseTemplates[it] }
        val poseMatchScore =
            if (!deadZoneTriage.shouldSuppressPoseOverlay && activeTemplate != null) {
                PoseMatchScorer.computeMultiPersonPoseMatchScore(
                    detectedPoses = perception.poseLandmarks,
                    template = activeTemplate
                )
            } else {
                0f
            }

        val autoShutterStatus =
            autoShutterStateMachine.update(
                timestampMs = timestampMs,
                poseMatchScore = poseMatchScore,
                motionDelta = perception.motionDelta,
                allEyesOpen = perception.allEyesOpen,
                isOpenPalmDetected = !deadZoneTriage.shouldSuppressPoseOverlay &&
                    perception.isOpenPalmDetected
            )

        val aiFps = computeAiFps(lastProcessedTimestampMs, timestampMs)
        lastProcessedTimestampMs = timestampMs

        val totalLatencyMs = (System.nanoTime() - totalStartNs) / 1_000_000f

        _output.value =
            DirectorFrameOutput(
                timestampMs = timestampMs,
                topSceneId = topSceneId,
                topSceneScore = topSceneScore,
                sceneScores = refinedSceneProbs,
                shotScale = resolvedShotScale,
                shotScaleScore = smoothed.shotScaleProbabilities[topShotScaleIdx],
                topPoseIds = resolvedTopPoseIds,
                topPoseScores = smoothed.topPoseScores,
                recommendedFilterId = DirectorTaxonomy.FILTER_CLASSES[topFilterIdx],
                recommendedFilterScore = smoothed.filterProbabilities[topFilterIdx],
                deltaPitchDeg = smoothed.deltaPitchDeg,
                deltaRollDeg = smoothed.deltaRollDeg,
                deltaZoomLog2 = smoothed.deltaZoomLog2,
                anchor = resolvedAnchor,
                poseMatchScore = poseMatchScore,
                perception = perception,
                autoShutterStatus = autoShutterStatus,
                inferenceLatencyMs = totalLatencyMs,
                aiFps = aiFps,
                isThrottled = isThrottled,
                modelVersion = activeModelSelection.version,
                modelSource = activeModelSelection.source,
                verticalPropCx = spatialSolution.effectivePropCx ?: propDetection.propCx,
                verticalPropScore = propDetection.propScore,
                clutterScore = propDetection.clutterScore,
                affordanceKind = spatialSolution.affordanceKind,
                obstacleCoverage = spatialSolution.obstacleCoverage,
                primaryPropLabel = spatialSolution.primaryPropLabel,
                isWorldLocked = tracked.isWorldLocked,
                perspectiveGeometry = perspectiveGeometry,
                isSceneCut = isSceneCut,
                lightingReport = lightingReport,
                neuralAffordanceKind = neuralAffordance,
                contactPointXy = smoothed.contactPointXy,
                verticalPropWidthFrac = propDetection.propWidthFraction,
                neuralBodyH = finalMetricCalibration.calibratedBodyH,
                estimatedDistanceMeters = finalMetricCalibration.estimatedDistanceMeters,
                primaryReferenceKind = finalMetricCalibration.primaryRuler?.kind,
                distanceBadgeVi = finalMetricCalibration.distanceBadgeVi,
                hasForegroundDoorwayPortal = effectiveProp.hasForegroundDoorwayPortal,
                hasFullLengthMirrorFrame = effectiveProp.hasFullLengthMirrorFrame,
                mirrorLeftX = effectiveProp.portalLeftJambX,
                mirrorRightX = effectiveProp.portalRightJambX,
                mirrorBottomY = effectiveProp.mirrorBottomY,
                seatFacesLeft = seatFacesLeft,
                aestheticHarmony = aestheticHarmony,
                deadZoneTriageMode = deadZoneTriage.mode,
                deadZoneBadgeVi = deadZoneTriage.deadZoneBadgeVi,
                shouldSuppressPoseOverlay = deadZoneTriage.shouldSuppressPoseOverlay,
                frameLumaStd = deadZoneTriage.textureStats.lumaStd,
                frameMeanGradientEnergy = deadZoneTriage.textureStats.meanGradientEnergy,
                isCloseGroundSurfaceFrame = deadZoneTriage.isCloseGroundSurfaceFrame
            )
    }

    private fun detectSceneCutFromPixels(argbPixels: IntArray, width: Int, height: Int): Boolean {
        if (width < 8 || height < 8 || argbPixels.size < width * height) return false
        var outIdx = 0
        for (gy in 0 until SCENE_SIG_GRID) {
            val sy = ((gy + 0.5f) * height / SCENE_SIG_GRID).toInt().coerceIn(0, height - 1)
            val rowOff = sy * width
            for (gx in 0 until SCENE_SIG_GRID) {
                val sx = ((gx + 0.5f) * width / SCENE_SIG_GRID).toInt().coerceIn(0, width - 1)
                val px = argbPixels[rowOff + sx]
                currentSceneSignature[outIdx++] = ((px ushr 16) and 0xFF) / 255f
                currentSceneSignature[outIdx++] = ((px ushr 8) and 0xFF) / 255f
                currentSceneSignature[outIdx++] = (px and 0xFF) / 255f
            }
        }
        if (!hasPreviousSceneSignature) {
            currentSceneSignature.copyInto(previousSceneSignature)
            hasPreviousSceneSignature = true
            return false
        }
        var madSum = 0f
        for (i in currentSceneSignature.indices) {
            madSum += kotlin.math.abs(currentSceneSignature[i] - previousSceneSignature[i])
        }
        val meanDiff = madSum / currentSceneSignature.size.toFloat()
        currentSceneSignature.copyInto(previousSceneSignature)
        return meanDiff >= SCENE_CUT_DIFF_THRESHOLD
    }

    companion object {
        const val NORMAL_INTERVAL_MS = 55L
        const val THROTTLED_INTERVAL_MS = 180L
        private const val LIVE_EMA_ALPHA = 0.48f
        private const val LIVE_HYSTERESIS_MS = 220L
        private const val SCENE_SIG_GRID = 8
        private const val SCENE_SIG_CELLS = SCENE_SIG_GRID * SCENE_SIG_GRID
        private const val SCENE_CUT_DIFF_THRESHOLD = 0.082f
        private const val TAG = "OnDeviceDirectorEngine"
        private const val TAXONOMY_ASSET_PATH = "ml/taxonomy_v1.json"

        private fun createSharedSelectionProvider(
            appContext: Context
        ): () -> ActiveDirectorModelSelection {
            val lock = Any()
            var cachedSelection: ActiveDirectorModelSelection? = null
            return {
                cachedSelection ?: synchronized(lock) {
                    cachedSelection ?: runCatching {
                        RemoteModelUpdater(appContext).resolveActiveModelSelection()
                    }.getOrDefault(ActiveDirectorModelSelection()).also { cachedSelection = it }
                }
            }
        }

        private fun createInterpreterProvider(
            appContext: Context,
            selectionProvider: () -> ActiveDirectorModelSelection
        ): () -> TigrisDirectorInterpreter = {
            val overrideFile = runCatching { selectionProvider().overrideFile }.getOrNull()
            TigrisDirectorInterpreter(
                context = appContext,
                overrideModelFile = overrideFile
            )
        }

        private fun createModelUpdateAction(appContext: Context): () -> Unit = {
            Thread(
                {
                    runCatching { RemoteModelUpdater(appContext).syncLatestModel() }
                },
                "tigris-director-ota"
            ).apply {
                isDaemon = true
                start()
            }
        }

        private fun createVisionAnalyzerProvider(
            appContext: Context
        ): () -> VisionPerceptionAnalyzer = {
            MediaPipeVisionAnalyzer(appContext)
        }

        private fun createPoseTemplatesProvider(
            appContext: Context
        ): () -> Map<String, CanonicalPoseTemplate> = {
            loadBundledTaxonomy(appContext)
        }

        private val OUTDOOR_VEHICLE_CATEGORIES = setOf(
            "motorcycle",
            "bicycle",
            "car",
            "bus",
            "truck"
        )
        private val INDOOR_MIRROR_COMPATIBLE_SCENES = setOf(
            "mirror_elevator_indoor"
        )
        private val NON_MIRROR_OUTDOOR_SCENES = setOf(
            "corridor_arch",
            "doorway_shopfront",
            "vehicle_motorbike_side",
            "cafe_table",
            "tree_pole_pillar",
            "wall_facade",
            "park_foliage",
            "garden_flowers",
            "street_walkway",
            "open_plaza",
            "stairs_steps",
            "waterfront_beach",
            "crosswalk_intersection",
            "rooftop_skyline"
        )

        internal fun sanitizeHallucinatedPolePosePerception(
            perception: MediaPipePerception,
            propDetection: VerticalPropDetection
        ): MediaPipePerception {
            if (perception.poseLandmarks.isEmpty()) return perception
            val hasDetectedPersonBox = perception.detectedObjects.any {
                it.category == "person" && it.score >= 0.32f
            }
            if (hasDetectedPersonBox || perception.detectedFaceCount > 0) {
                return perception
            }
            val propCx = propDetection.propCx
            val isThinOrMediumPole =
                propDetection.isDetected &&
                    propDetection.propWidthFraction <= 0.10f &&
                    propCx != null
            val coreIndices = intArrayOf(0, 11, 12, 23, 24)
            val keptSkeletons = perception.poseLandmarks.filter { lms ->
                if (lms.size < 25) return@filter false
                val meanConf = coreIndices
                    .map { idx -> kotlin.math.min(lms[idx].visibility, lms[idx].presence) }
                    .average()
                    .toFloat()
                val torsoCx = (lms[11].x + lms[12].x + lms[23].x + lms[24].x) * 0.25f
                val alignedOnPole =
                    isThinOrMediumPole &&
                        kotlin.math.abs(torsoCx - propCx!!) <= 0.10f
                !(alignedOnPole || meanConf < 0.82f)
            }
            return if (keptSkeletons.size == perception.poseLandmarks.size) {
                perception
            } else {
                perception.copy(
                    personCount = keptSkeletons.size,
                    poseLandmarks = keptSkeletons
                )
            }
        }

        private fun computeAiFps(previousTimestampMs: Long, currentTimestampMs: Long): Float {
            if (previousTimestampMs == Long.MIN_VALUE) return 0f
            val dtMs = currentTimestampMs - previousTimestampMs
            return if (dtMs > 0L) 1000f / dtMs else 0f
        }

        private fun loadBundledTaxonomy(context: Context): Map<String, CanonicalPoseTemplate> =
            runCatching {
                context.assets.open(
                    TAXONOMY_ASSET_PATH
                ).bufferedReader(Charsets.UTF_8).use { reader ->
                    DirectorTaxonomy.parseTaxonomyPoses(reader.readText())
                }
            }.getOrDefault(emptyMap())

        private fun createThermalProvider(context: Context): () -> Boolean {
            val powerManager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
            return {
                if (powerManager != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    powerManager.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE
                } else {
                    false
                }
            }
        }
    }
}
