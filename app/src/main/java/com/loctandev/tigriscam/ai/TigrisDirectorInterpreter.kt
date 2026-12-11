package com.loctandev.tigriscam.ai

import android.content.Context
import android.content.res.AssetFileDescriptor
import android.graphics.Bitmap
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sin
import org.tensorflow.lite.Interpreter

/**
 * Raw unsmoothed multi-head outputs from `tigris_director_fp16.tflite`.
 */
data class TigrisDirectorRawOutput(
    val sceneLogits: FloatArray,
    val shotScaleLogits: FloatArray,
    val poseLogits: FloatArray,
    val filterLogits: FloatArray,
    val cameraReg: FloatArray,
    val inferenceLatencyMs: Float,
    val anchorHeatmap: FloatArray? = null,
    val affordanceLogits: FloatArray? = null,
    val contactXy: FloatArray? = null,
    val metricRefOut: FloatArray? = null
)

/**
 * LiteRT (`org.tensorflow.lite.Interpreter`) wrapper for `ml/tigris_director_fp16.tflite`.
 *
 * Pre-allocates reusable direct [ByteBuffer]s and output arrays so zero per-frame buffer
 * allocations occur during inference.
 */
class TigrisDirectorInterpreter(
    context: Context,
    modelAssetPath: String = DEFAULT_MODEL_ASSET_PATH,
    overrideModelFile: File? = null,
    numThreads: Int = DEFAULT_NUM_THREADS,
    useXnnpack: Boolean = true
) : Closeable {
    private val appContext: Context = context.applicationContext
    private val lock = Any()

    private val modelBuffer: MappedByteBuffer
    private val interpreter: Interpreter

    private val imageInputIndex: Int
    private val telemetryInputIndex: Int
    private val inputObjects: Array<Any>

    private val imageInputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(IMAGE_BUFFER_BYTES).order(ByteOrder.nativeOrder())
    private val telemetryInputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(TELEMETRY_BUFFER_BYTES).order(ByteOrder.nativeOrder())
    private val argbPixelsScratch = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
    private val telemetryScratch = FloatArray(TELEMETRY_DIM)

    private val sceneOutputScratch = FloatArray(SCENE_CLASS_COUNT)
    private val rawSceneOutputBuffer: Array<FloatArray>
    private val modelSceneClassCount: Int
    private val shotScaleOutputBuffer = Array(1) { FloatArray(SHOT_SCALE_CLASS_COUNT) }
    private val rawPoseOutputBuffer: Array<FloatArray>
    private val poseOutputScratch = FloatArray(POSE_CLASS_COUNT)
    private val modelPoseClassCount: Int
    private val filterOutputBuffer = Array(1) { FloatArray(FILTER_CLASS_COUNT) }
    private val cameraRegOutputBuffer = Array(1) { FloatArray(CAMERA_REG_DIM) }
    private val anchorHeatmapOutputBuffer = Array(1) { FloatArray(ANCHOR_HEATMAP_DIM) }
    private val affordanceOutputBuffer = Array(1) { FloatArray(AFFORDANCE_CLASS_COUNT) }
    private val contactXyOutputBuffer = Array(1) { FloatArray(CONTACT_XY_DIM) }
    private val rawMetricRefOutputBuffer: Array<FloatArray>
    private val modelMetricRefDim: Int
    private val hasHeatmapOutput: Boolean
    private val hasAffordanceAndContactOutputs: Boolean
    private val hasMetricRefOutput: Boolean
    private val outputMap: Map<Int, Any>

    @Volatile
    private var isClosed = false

    init {
        val options =
            Interpreter.Options().apply {
                setNumThreads(numThreads)
                setUseXNNPACK(useXnnpack)
            }
        val overridePair =
            overrideModelFile
                ?.takeIf { RemoteModelUpdater.hasValidTfliteHeader(it) }
                ?.let { candidate ->
                    runCatching {
                        val mapped = loadMappedOverrideFile(candidate)
                        mapped to Interpreter(mapped, options)
                    }.getOrNull()
                }
        if (overridePair != null) {
            modelBuffer = overridePair.first
            interpreter = overridePair.second
        } else {
            modelBuffer = loadMappedModelFile(appContext, modelAssetPath)
            interpreter = Interpreter(modelBuffer, options)
        }

        val resolvedImageIndex = resolveInputIndex(expectedDimCount = 4, fallbackIndex = 0)
        val resolvedTelemetryIndex = resolveInputIndex(expectedDimCount = 2, fallbackIndex = 1)
        imageInputIndex = resolvedImageIndex
        telemetryInputIndex = resolvedTelemetryIndex

        inputObjects =
            Array(2) { index ->
                if (index == imageInputIndex) imageInputBuffer else telemetryInputBuffer
            }

        modelSceneClassCount = interpreter.getOutputTensor(0).numElements().coerceAtLeast(1)
        rawSceneOutputBuffer = Array(1) { FloatArray(modelSceneClassCount) }
        modelPoseClassCount = interpreter.getOutputTensor(2).numElements().coerceAtLeast(1)
        rawPoseOutputBuffer = Array(1) { FloatArray(modelPoseClassCount) }

        hasHeatmapOutput =
            interpreter.outputTensorCount >= 6 &&
            interpreter.getOutputTensor(5).numElements() == ANCHOR_HEATMAP_DIM
        hasAffordanceAndContactOutputs =
            hasHeatmapOutput &&
            interpreter.outputTensorCount >= 8 &&
            interpreter.getOutputTensor(6).numElements() == AFFORDANCE_CLASS_COUNT &&
            interpreter.getOutputTensor(7).numElements() == CONTACT_XY_DIM
        hasMetricRefOutput =
            hasAffordanceAndContactOutputs &&
            interpreter.outputTensorCount >= 9 &&
            interpreter.getOutputTensor(8).numElements() in
            MetricReferenceScaleSolver.LEGACY_METRIC_REF_OUT_DIM..METRIC_REF_OUT_DIM
        modelMetricRefDim = if (hasMetricRefOutput) {
            interpreter.getOutputTensor(8).numElements()
        } else {
            METRIC_REF_OUT_DIM
        }
        rawMetricRefOutputBuffer = Array(1) { FloatArray(modelMetricRefDim) }
        outputMap =
            when {
                hasMetricRefOutput ->
                    mapOf(
                        0 to rawSceneOutputBuffer,
                        1 to shotScaleOutputBuffer,
                        2 to rawPoseOutputBuffer,
                        3 to filterOutputBuffer,
                        4 to cameraRegOutputBuffer,
                        5 to anchorHeatmapOutputBuffer,
                        6 to affordanceOutputBuffer,
                        7 to contactXyOutputBuffer,
                        8 to rawMetricRefOutputBuffer
                    )

                hasAffordanceAndContactOutputs ->
                    mapOf(
                        0 to rawSceneOutputBuffer,
                        1 to shotScaleOutputBuffer,
                        2 to rawPoseOutputBuffer,
                        3 to filterOutputBuffer,
                        4 to cameraRegOutputBuffer,
                        5 to anchorHeatmapOutputBuffer,
                        6 to affordanceOutputBuffer,
                        7 to contactXyOutputBuffer
                    )

                hasHeatmapOutput ->
                    mapOf(
                        0 to rawSceneOutputBuffer,
                        1 to shotScaleOutputBuffer,
                        2 to rawPoseOutputBuffer,
                        3 to filterOutputBuffer,
                        4 to cameraRegOutputBuffer,
                        5 to anchorHeatmapOutputBuffer
                    )

                else ->
                    mapOf(
                        0 to rawSceneOutputBuffer,
                        1 to shotScaleOutputBuffer,
                        2 to rawPoseOutputBuffer,
                        3 to filterOutputBuffer,
                        4 to cameraRegOutputBuffer
                    )
            }
    }

    /**
     * Runs a synchronous multi-input/multi-output inference pass for a 224x224 frame and
     * current sensor/lens telemetry.
     */
    fun infer(
        bitmap224: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        subjectGroupCode: Int,
        shotScaleHint: Float
    ): TigrisDirectorRawOutput {
        synchronized(lock) {
            check(!isClosed) { "TigrisDirectorInterpreter has already been closed" }

            packBitmapToNchwFloatBuffer(
                bitmap = bitmap224,
                outBuffer = imageInputBuffer,
                scratchPixels = argbPixelsScratch
            )
            buildTelemetryArray(
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                zoomRatio = zoomRatio,
                subjectGroupCode = subjectGroupCode,
                shotScaleHint = shotScaleHint,
                outArray = telemetryScratch
            )
            writeFloatArrayToDirectBuffer(telemetryScratch, telemetryInputBuffer)

            val startNs = System.nanoTime()
            interpreter.runForMultipleInputsOutputs(inputObjects, outputMap)
            val latencyMs = (System.nanoTime() - startNs) / 1_000_000f

            val resolvedSceneLogits = if (modelSceneClassCount == SCENE_CLASS_COUNT) {
                rawSceneOutputBuffer[0]
            } else {
                sceneOutputScratch.fill(-6.0f)
                val copyLen = minOf(modelSceneClassCount, SCENE_CLASS_COUNT)
                rawSceneOutputBuffer[0].copyInto(sceneOutputScratch, endIndex = copyLen)
                sceneOutputScratch
            }
            val resolvedPoseLogits = if (modelPoseClassCount == POSE_CLASS_COUNT) {
                rawPoseOutputBuffer[0]
            } else {
                poseOutputScratch.fill(-6.0f)
                val copyLen = minOf(modelPoseClassCount, POSE_CLASS_COUNT)
                rawPoseOutputBuffer[0].copyInto(poseOutputScratch, endIndex = copyLen)
                poseOutputScratch
            }

            return TigrisDirectorRawOutput(
                sceneLogits = resolvedSceneLogits,
                shotScaleLogits = shotScaleOutputBuffer[0],
                poseLogits = resolvedPoseLogits,
                filterLogits = filterOutputBuffer[0],
                cameraReg = cameraRegOutputBuffer[0],
                inferenceLatencyMs = latencyMs,
                anchorHeatmap = if (hasHeatmapOutput) anchorHeatmapOutputBuffer[0] else null,
                affordanceLogits = if (hasAffordanceAndContactOutputs) {
                    affordanceOutputBuffer[0]
                } else {
                    null
                },
                contactXy = if (hasAffordanceAndContactOutputs) {
                    contactXyOutputBuffer[0]
                } else {
                    null
                },
                metricRefOut = if (hasMetricRefOutput) {
                    rawMetricRefOutputBuffer[0]
                } else {
                    null
                }
            )
        }
    }

    override fun close() {
        synchronized(lock) {
            if (!isClosed) {
                isClosed = true
                interpreter.close()
            }
        }
    }

    private fun resolveInputIndex(expectedDimCount: Int, fallbackIndex: Int): Int {
        val count = interpreter.inputTensorCount
        for (i in 0 until count) {
            if (interpreter.getInputTensor(i).shape().size == expectedDimCount) {
                return i
            }
        }
        return fallbackIndex
    }

    companion object {
        const val DEFAULT_MODEL_ASSET_PATH = "ml/tigris_director_fp16.tflite"
        const val DEFAULT_NUM_THREADS = 2
        const val INPUT_WIDTH = 224
        const val INPUT_HEIGHT = 224
        const val INPUT_CHANNELS = 3
        const val TELEMETRY_DIM = 7
        val SCENE_CLASS_COUNT: Int = DirectorTaxonomy.SCENE_CLASSES.size
        const val SHOT_SCALE_CLASS_COUNT = 3
        val POSE_CLASS_COUNT: Int = DirectorTaxonomy.POSE_CLASSES.size
        const val FILTER_CLASS_COUNT = 6
        const val CAMERA_REG_DIM = 6
        const val ANCHOR_HEATMAP_DIM = 49
        const val AFFORDANCE_CLASS_COUNT = 8
        const val CONTACT_XY_DIM = 2
        const val METRIC_REF_OUT_DIM = MetricReferenceScaleSolver.METRIC_REF_OUT_DIM

        const val IMAGE_FLOAT_COUNT = INPUT_CHANNELS * INPUT_HEIGHT * INPUT_WIDTH
        const val IMAGE_BUFFER_BYTES = IMAGE_FLOAT_COUNT * Float.SIZE_BYTES
        const val TELEMETRY_BUFFER_BYTES = TELEMETRY_DIM * Float.SIZE_BYTES

        private val LN_2 = ln(2.0).toFloat()

        /**
         * Packs a `224x224` [Bitmap] into an NCHW float32 [ByteBuffer] (`[1, 3, 224, 224]`)
         * in `[0.0f, 1.0f]` RGB plane order (plane R, then plane G, then plane B).
         */
        fun packBitmapToNchwFloatBuffer(
            bitmap: Bitmap,
            outBuffer: ByteBuffer,
            scratchPixels: IntArray = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
        ) {
            val sourceBitmap =
                if (bitmap.width == INPUT_WIDTH && bitmap.height == INPUT_HEIGHT) {
                    bitmap
                } else {
                    Bitmap.createScaledBitmap(bitmap, INPUT_WIDTH, INPUT_HEIGHT, true)
                }
            try {
                require(scratchPixels.size >= INPUT_WIDTH * INPUT_HEIGHT) {
                    "scratchPixels must have at least ${INPUT_WIDTH * INPUT_HEIGHT} elements"
                }
                sourceBitmap.getPixels(
                    scratchPixels,
                    0,
                    INPUT_WIDTH,
                    0,
                    0,
                    INPUT_WIDTH,
                    INPUT_HEIGHT
                )
                packBitmapToNchwFloatBuffer(
                    argbPixels = scratchPixels,
                    width = INPUT_WIDTH,
                    height = INPUT_HEIGHT,
                    outBuffer = outBuffer
                )
            } finally {
                if (sourceBitmap !== bitmap) {
                    sourceBitmap.recycle()
                }
            }
        }

        /**
         * Pure-JVM overload packing `ARGB_8888` integer pixels into an NCHW float32 [ByteBuffer]
         * (`[1, 3, height, width]`, R plane -> G plane -> B plane in `[0.0f, 1.0f]`).
         */
        fun packBitmapToNchwFloatBuffer(
            argbPixels: IntArray,
            width: Int,
            height: Int,
            outBuffer: ByteBuffer
        ) {
            val pixelCount = width * height
            require(argbPixels.size >= pixelCount) {
                "Expected at least $pixelCount pixels, got ${argbPixels.size}"
            }
            val requiredBytes = INPUT_CHANNELS * pixelCount * Float.SIZE_BYTES
            require(outBuffer.capacity() >= requiredBytes) {
                "outBuffer capacity ${outBuffer.capacity()} < required $requiredBytes bytes"
            }

            outBuffer.clear()
            val floatView = outBuffer.asFloatBuffer()
            val inv255 = 1.0f / 255.0f
            val gOffset = pixelCount
            val bOffset = pixelCount * 2

            for (i in 0 until pixelCount) {
                val argb = argbPixels[i]
                val r = ((argb ushr 16) and 0xFF) * inv255
                val g = ((argb ushr 8) and 0xFF) * inv255
                val b = (argb and 0xFF) * inv255
                floatView.put(i, r)
                floatView.put(gOffset + i, g)
                floatView.put(bOffset + i, b)
            }
            outBuffer.position(0)
            outBuffer.limit(requiredBytes)
        }

        /**
         * Builds the `[1, 7]` telemetry vector matching `TigrisDirectorNet`:
         * `[sin(pitchRad), cos(pitchRad), sin(rollRad), cos(rollRad), log2(zoomRatio),`
         * `subjectGroupCode / 3.0f, shotScaleHint]`.
         */
        fun buildTelemetryArray(
            pitchDeg: Float,
            rollDeg: Float,
            zoomRatio: Float,
            subjectGroupCode: Int,
            shotScaleHint: Float,
            outArray: FloatArray = FloatArray(TELEMETRY_DIM)
        ): FloatArray {
            require(outArray.size >= TELEMETRY_DIM) {
                "Telemetry array must have at least $TELEMETRY_DIM elements"
            }
            val pitchRad = Math.toRadians(pitchDeg.toDouble())
            val rollRad = Math.toRadians(rollDeg.toDouble())
            val clampedZoom = max(1e-4f, zoomRatio)

            outArray[0] = sin(pitchRad).toFloat()
            outArray[1] = cos(pitchRad).toFloat()
            outArray[2] = sin(rollRad).toFloat()
            outArray[3] = cos(rollRad).toFloat()
            outArray[4] = ln(clampedZoom) / LN_2
            outArray[5] = subjectGroupCode.coerceIn(0, 3) / 3.0f
            outArray[6] = shotScaleHint.coerceIn(0.0f, 1.0f)
            return outArray
        }

        /** Writes [values] into a reusable direct [ByteBuffer] without allocations. */
        fun writeFloatArrayToDirectBuffer(values: FloatArray, outBuffer: ByteBuffer) {
            val requiredBytes = values.size * Float.SIZE_BYTES
            require(outBuffer.capacity() >= requiredBytes) {
                "outBuffer capacity ${outBuffer.capacity()} < required $requiredBytes bytes"
            }
            outBuffer.clear()
            outBuffer.asFloatBuffer().put(values)
            outBuffer.position(0)
            outBuffer.limit(requiredBytes)
        }

        internal fun loadMappedOverrideFile(overrideFile: File): MappedByteBuffer {
            require(RemoteModelUpdater.hasValidTfliteHeader(overrideFile)) {
                "Invalid override TFLite file: ${overrideFile.absolutePath}"
            }
            return FileInputStream(overrideFile).use { inputStream ->
                inputStream.channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    0L,
                    overrideFile.length()
                )
            }
        }

        private fun loadMappedModelFile(context: Context, assetPath: String): MappedByteBuffer {
            val afd: AssetFileDescriptor = context.assets.openFd(assetPath)
            return afd.use { descriptor ->
                FileInputStream(descriptor.fileDescriptor).use { inputStream ->
                    inputStream.channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        descriptor.startOffset,
                        descriptor.length
                    )
                }
            }
        }
    }
}
