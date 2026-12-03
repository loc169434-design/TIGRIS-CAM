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

    private val smoother = DirectorTemporalSmoother()
    private val autoShutterStateMachine = AutoShutterStateMachine()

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
        selectedPoseId = poseId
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

        val perception = visionAnalyzer?.let { analyzer ->
            val visionBitmap = bitmapCopier(bitmap224) ?: bitmap224
            try {
                runCatching { analyzer.analyze(visionBitmap) }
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
        val subjectGroupCode = DirectorTaxonomy.inferSubjectGroupCode(perception.personCount)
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
                timestampMs = timestampMs
            )

        val activePoseId = selectedPoseId ?: smoothed.topPoseIds.firstOrNull()
        val activeTemplate = activePoseId?.let { poseTemplates[it] }
        val poseMatchScore =
            if (activeTemplate != null) {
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
                isOpenPalmDetected = perception.isOpenPalmDetected
            )

        val aiFps = computeAiFps(lastProcessedTimestampMs, timestampMs)
        lastProcessedTimestampMs = timestampMs

        val totalLatencyMs = (System.nanoTime() - totalStartNs) / 1_000_000f
        val topSceneIdx = smoothed.topSceneIndex
        val topShotScaleIdx = smoothed.topShotScaleIndex
        val topFilterIdx = smoothed.topFilterIndex

        _output.value =
            DirectorFrameOutput(
                timestampMs = timestampMs,
                topSceneId = DirectorTaxonomy.SCENE_CLASSES[topSceneIdx],
                topSceneScore = smoothed.sceneProbabilities[topSceneIdx],
                sceneScores = smoothed.sceneProbabilities,
                shotScale = DirectorShotScale.fromIndex(topShotScaleIdx),
                shotScaleScore = smoothed.shotScaleProbabilities[topShotScaleIdx],
                topPoseIds = smoothed.topPoseIds,
                topPoseScores = smoothed.topPoseScores,
                recommendedFilterId = DirectorTaxonomy.FILTER_CLASSES[topFilterIdx],
                recommendedFilterScore = smoothed.filterProbabilities[topFilterIdx],
                deltaPitchDeg = smoothed.deltaPitchDeg,
                deltaRollDeg = smoothed.deltaRollDeg,
                deltaZoomLog2 = smoothed.deltaZoomLog2,
                anchor = smoothed.anchor,
                poseMatchScore = poseMatchScore,
                perception = perception,
                autoShutterStatus = autoShutterStatus,
                inferenceLatencyMs = totalLatencyMs,
                aiFps = aiFps,
                isThrottled = isThrottled,
                modelVersion = activeModelSelection.version,
                modelSource = activeModelSelection.source
            )
    }

    companion object {
        const val NORMAL_INTERVAL_MS = 95L
        const val THROTTLED_INTERVAL_MS = 250L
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
