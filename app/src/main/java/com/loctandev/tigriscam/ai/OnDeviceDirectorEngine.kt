package com.loctandev.tigriscam.ai

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.PowerManager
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
class OnDeviceDirectorEngine private constructor(
    private val interpreter: TigrisDirectorInterpreter,
    private val visionAnalyzer: VisionPerceptionAnalyzer,
    private val poseTemplates: Map<String, CanonicalPoseTemplate>,
    private val isThermallyThrottledProvider: () -> Boolean,
    private val executor: ExecutorService =
        Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "tigris-director-ai").apply { isDaemon = true }
        }
) : Closeable {
    constructor(context: Context) : this(
        interpreter = TigrisDirectorInterpreter(context.applicationContext),
        visionAnalyzer = MediaPipeVisionAnalyzer(context.applicationContext),
        poseTemplates = loadBundledTaxonomy(context.applicationContext),
        isThermallyThrottledProvider = createThermalProvider(context.applicationContext)
    )

    private val smoother = DirectorTemporalSmoother()
    private val autoShutterStateMachine = AutoShutterStateMachine()

    private val _output = MutableStateFlow<DirectorFrameOutput?>(null)
    val output: StateFlow<DirectorFrameOutput?> = _output.asStateFlow()

    private val isClosed = AtomicBoolean(false)
    private val isProcessing = AtomicBoolean(false)

    @Volatile
    private var lastSubmittedTimestampMs: Long = Long.MIN_VALUE

    @Volatile
    private var lastProcessedTimestampMs: Long = Long.MIN_VALUE

    @Volatile
    private var selectedPoseId: String? = null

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
        runCatching { visionAnalyzer.close() }
        runCatching { interpreter.close() }
    }

    private fun processFrameOnWorker(
        bitmap224: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        timestampMs: Long,
        isThrottled: Boolean
    ) {
        val totalStartNs = System.nanoTime()

        val perception = visionAnalyzer.analyze(bitmap224)
        val subjectGroupCode = DirectorTaxonomy.inferSubjectGroupCode(perception.personCount)
        val shotScaleHint = DirectorShotScale.hintFromZoomRatio(zoomRatio)

        val rawOutput =
            interpreter.infer(
                bitmap224 = bitmap224,
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                zoomRatio = zoomRatio,
                subjectGroupCode = subjectGroupCode,
                shotScaleHint = shotScaleHint
            )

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
                isThrottled = isThrottled
            )
    }

    companion object {
        const val NORMAL_INTERVAL_MS = 95L
        const val THROTTLED_INTERVAL_MS = 250L
        private const val TAXONOMY_ASSET_PATH = "ml/taxonomy_v1.json"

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
