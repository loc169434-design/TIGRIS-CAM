package com.loctandev.tigriscam.ai

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.Category
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import com.google.mediapipe.tasks.vision.gesturerecognizer.GestureRecognizer
import com.google.mediapipe.tasks.vision.gesturerecognizer.GestureRecognizerResult
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetectorResult
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import java.io.Closeable
import kotlin.math.hypot

/**
 * Abstraction over MediaPipe vision tasks for testability.
 */
interface VisionPerceptionAnalyzer : Closeable {
    fun analyze(bitmap: Bitmap): MediaPipePerception

    fun analyze(
        bitmap: Bitmap,
        requireFaceAndGesture: Boolean,
        forceObjectRefresh: Boolean = false
    ): MediaPipePerception = analyze(bitmap)
}

/**
 * Runs MediaPipe PoseLandmarker (`numPoses = 3`), FaceLandmarker (`numFaces = 4`,
 * `outputFaceBlendshapes = true`), and GestureRecognizer (`"Open_Palm"`) in [RunningMode.IMAGE].
 *
 * Gracefully degrades if any individual task fails to initialize or execute on a device.
 */
class MediaPipeVisionAnalyzer(
    context: Context,
    poseModelAssetPath: String = DEFAULT_POSE_MODEL_PATH,
    faceModelAssetPath: String = DEFAULT_FACE_MODEL_PATH,
    gestureModelAssetPath: String = DEFAULT_GESTURE_MODEL_PATH,
    objectModelAssetPath: String = DEFAULT_OBJECT_MODEL_PATH
) : VisionPerceptionAnalyzer {
    private val appContext: Context = context.applicationContext
    private val lock = Any()

    private val poseLandmarker: PoseLandmarker? =
        createSafely {
            val baseOptions = BaseOptions.builder().setModelAssetPath(poseModelAssetPath).build()
            val options =
                PoseLandmarker.PoseLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.IMAGE)
                    .setNumPoses(MAX_POSES)
                    .build()
            PoseLandmarker.createFromOptions(appContext, options)
        }

    private val faceLandmarker: FaceLandmarker? =
        createSafely {
            val baseOptions = BaseOptions.builder().setModelAssetPath(faceModelAssetPath).build()
            val options =
                FaceLandmarker.FaceLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.IMAGE)
                    .setNumFaces(MAX_FACES)
                    .setOutputFaceBlendshapes(true)
                    .build()
            FaceLandmarker.createFromOptions(appContext, options)
        }

    private val gestureRecognizer: GestureRecognizer? =
        createSafely {
            val baseOptions = BaseOptions.builder().setModelAssetPath(gestureModelAssetPath).build()
            val options =
                GestureRecognizer.GestureRecognizerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.IMAGE)
                    .setNumHands(MAX_HANDS)
                    .build()
            GestureRecognizer.createFromOptions(appContext, options)
        }

    private val objectDetector: ObjectDetector? =
        createSafely {
            val baseOptions = BaseOptions.builder().setModelAssetPath(objectModelAssetPath).build()
            val options =
                ObjectDetector.ObjectDetectorOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.IMAGE)
                    .setMaxResults(MAX_OBJECTS)
                    .setScoreThreshold(OBJECT_SCORE_THRESHOLD)
                    .build()
            ObjectDetector.createFromOptions(appContext, options)
        }

    private var previousPrimaryPose: List<PoseLandmarkPoint>? = null
    private var cachedPoses: List<List<PoseLandmarkPoint>> = emptyList()
    private var cachedObjects: List<DetectedSceneObject> = emptyList()
    private var frameCounter: Int = 0
    private var lastPersonCount: Int = 0

    @Volatile
    private var isClosed = false

    override fun analyze(bitmap: Bitmap): MediaPipePerception = analyze(
        bitmap = bitmap,
        requireFaceAndGesture = true,
        forceObjectRefresh = false
    )

    override fun analyze(
        bitmap: Bitmap,
        requireFaceAndGesture: Boolean,
        forceObjectRefresh: Boolean
    ): MediaPipePerception {
        synchronized(lock) {
            if (isClosed) return MediaPipePerception()
            if (poseLandmarker == null &&
                faceLandmarker == null &&
                gestureRecognizer == null &&
                objectDetector == null
            ) {
                return MediaPipePerception()
            }

            val currentTick = frameCounter++
            val mpImage = BitmapImageBuilder(bitmap).build()
            try {
                // When scouting an empty scene without AutoShutter, stride PoseLandmarker by 2 so
                // scene/object inference runs at 2x-3x higher FPS; switch to every frame immediately
                // once a person enters view.
                val shouldRunPose =
                    requireFaceAndGesture ||
                        lastPersonCount > 0 ||
                        forceObjectRefresh ||
                        (currentTick % EMPTY_SCENE_POSE_STRIDE == 0)
                val mappedPoses = if (shouldRunPose) {
                    val poseResult: PoseLandmarkerResult? =
                        poseLandmarker?.let { runSafely { it.detect(mpImage) } }
                    val detected = poseResult?.landmarks()?.map { personLandmarks ->
                        personLandmarks.map { landmark ->
                            PoseLandmarkPoint(
                                x = landmark.x(),
                                y = landmark.y(),
                                z = landmark.z(),
                                visibility = landmark.visibility().orElse(1f),
                                presence = landmark.presence().orElse(1f)
                            )
                        }
                    } ?: emptyList()
                    cachedPoses = detected
                    lastPersonCount = detected.size
                    detected
                } else {
                    cachedPoses
                }

                val primaryPose = mappedPoses.firstOrNull()
                val motionDelta = computeMotionDelta(previousPrimaryPose, primaryPose)
                previousPrimaryPose = primaryPose

                // Only run heavy 52-blendshape FaceLandmarker & 2-hand GestureRecognizer when
                // Smart Auto-Shutter actually needs blink / Open_Palm triggers!
                val shouldRunFaceAndHand =
                    requireFaceAndGesture && (mappedPoses.isNotEmpty() || currentTick % 4 == 0)
                val faceResult: FaceLandmarkerResult? = if (shouldRunFaceAndHand) {
                    faceLandmarker?.let { runSafely { it.detect(mpImage) } }
                } else {
                    null
                }
                val gestureResult: GestureRecognizerResult? = if (shouldRunFaceAndHand) {
                    gestureRecognizer?.let { runSafely { it.recognize(mpImage) } }
                } else {
                    null
                }

                val detectedFaceCount = faceResult?.faceLandmarks()?.size ?: 0
                val blendshapes = faceResult?.faceBlendshapes()?.orElse(emptyList()) ?: emptyList()
                val allEyesOpen = if (shouldRunFaceAndHand) {
                    evaluateAllEyesOpen(blendshapes)
                } else {
                    true
                }

                val gestureCategories = gestureResult?.gestures() ?: emptyList()
                val openPalmScore = if (shouldRunFaceAndHand) {
                    extractMaxOpenPalmScore(gestureCategories)
                } else {
                    0f
                }

                val shouldRunObjects =
                    forceObjectRefresh || (currentTick % OBJECT_DETECTION_STRIDE == 0)
                if (shouldRunObjects && objectDetector != null) {
                    val objResult: ObjectDetectorResult? =
                        runSafely { objectDetector.detect(mpImage) }
                    cachedObjects = mapObjectDetections(
                        result = objResult,
                        frameWidth = bitmap.width,
                        frameHeight = bitmap.height
                    )
                }

                return MediaPipePerception(
                    personCount = mappedPoses.size,
                    poseLandmarks = mappedPoses,
                    detectedFaceCount = detectedFaceCount,
                    allEyesOpen = allEyesOpen,
                    isOpenPalmDetected = openPalmScore >= OPEN_PALM_SCORE_THRESHOLD,
                    openPalmScore = openPalmScore,
                    motionDelta = motionDelta,
                    detectedObjects = cachedObjects
                )
            } finally {
                mpImage.close()
            }
        }
    }

    override fun close() {
        synchronized(lock) {
            if (isClosed) return
            isClosed = true
            previousPrimaryPose = null
            cachedObjects = emptyList()
            runSafely { poseLandmarker?.close() }
            runSafely { faceLandmarker?.close() }
            runSafely { gestureRecognizer?.close() }
            runSafely { objectDetector?.close() }
        }
    }

    private inline fun <T> createSafely(block: () -> T): T? = try {
        block()
    } catch (_: Throwable) {
        null
    }

    private inline fun <T> runSafely(block: () -> T): T? = try {
        block()
    } catch (_: Throwable) {
        null
    }

    companion object {
        const val DEFAULT_POSE_MODEL_PATH = "ml/pose_landmarker_lite.task"
        const val DEFAULT_FACE_MODEL_PATH = "ml/face_landmarker.task"
        const val DEFAULT_GESTURE_MODEL_PATH = "ml/gesture_recognizer.task"
        const val DEFAULT_OBJECT_MODEL_PATH = "ml/efficientdet_lite0.tflite"

        const val MAX_POSES = 3
        const val MAX_FACES = 4
        const val MAX_HANDS = 2
        const val MAX_OBJECTS = 12
        const val OBJECT_DETECTION_STRIDE = 2
        const val EMPTY_SCENE_POSE_STRIDE = 2
        const val OBJECT_SCORE_THRESHOLD = 0.25f

        const val EYE_BLINK_MAX_OPEN_SCORE = 0.35f
        const val OPEN_PALM_SCORE_THRESHOLD = 0.60f
        const val OPEN_PALM_GESTURE_NAME = "Open_Palm"

        private const val EYE_BLINK_LEFT_NAME = "eyeBlinkLeft"
        private const val EYE_BLINK_RIGHT_NAME = "eyeBlinkRight"

        /**
         * Returns `true` iff every detected face with blendshapes has both
         * `eyeBlinkLeft < 0.35f` and `eyeBlinkRight < 0.35f`.
         */
        fun evaluateAllEyesOpen(faceBlendshapes: List<List<Category>>): Boolean {
            for (faceCategories in faceBlendshapes) {
                var leftBlink = 0f
                var rightBlink = 0f
                for (category in faceCategories) {
                    when (category.categoryName()) {
                        EYE_BLINK_LEFT_NAME -> leftBlink = category.score()
                        EYE_BLINK_RIGHT_NAME -> rightBlink = category.score()
                    }
                }
                if (leftBlink >= EYE_BLINK_MAX_OPEN_SCORE ||
                    rightBlink >= EYE_BLINK_MAX_OPEN_SCORE
                ) {
                    return false
                }
            }
            return true
        }

        /**
         * Extracts the highest confidence score for the `"Open_Palm"` gesture across detected hands.
         */
        fun extractMaxOpenPalmScore(gesturesPerHand: List<List<Category>>): Float {
            var maxScore = 0f
            for (handCategories in gesturesPerHand) {
                for (category in handCategories) {
                    if (category.categoryName() == OPEN_PALM_GESTURE_NAME &&
                        category.score() > maxScore
                    ) {
                        maxScore = category.score()
                    }
                }
            }
            return maxScore
        }

        private fun mapObjectDetections(
            result: ObjectDetectorResult?,
            frameWidth: Int,
            frameHeight: Int
        ): List<DetectedSceneObject> {
            if (result == null || frameWidth <= 0 || frameHeight <= 0) return emptyList()
            val invW = 1f / frameWidth.toFloat()
            val invH = 1f / frameHeight.toFloat()
            return result.detections().mapNotNull { det ->
                val topCat = det.categories().maxByOrNull { it.score() } ?: return@mapNotNull null
                val name = topCat.categoryName()?.trim()?.lowercase().orEmpty()
                if (name.isEmpty()) return@mapNotNull null
                val box = det.boundingBox()
                val left = (box.left * invW).coerceIn(0f, 1f)
                val top = (box.top * invH).coerceIn(0f, 1f)
                val right = (box.right * invW).coerceIn(left, 1f)
                val bottom = (box.bottom * invH).coerceIn(top, 1f)
                if (right - left < 0.02f || bottom - top < 0.02f) return@mapNotNull null
                DetectedSceneObject(
                    category = name,
                    score = topCat.score(),
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom
                )
            }
        }

        /**
         * Computes mean 2D joint displacement between consecutive primary pose detections.
         */
        fun computeMotionDelta(
            previous: List<PoseLandmarkPoint>?,
            current: List<PoseLandmarkPoint>?
        ): Float {
            if (previous == null || current == null) return 0f
            val count = minOf(previous.size, current.size)
            if (count == 0) return 0f

            var sumDisplacement = 0f
            var validJoints = 0
            for (i in 0 until count) {
                val prev = previous[i]
                val curr = current[i]
                if (prev.visibility >= 0.3f && curr.visibility >= 0.3f) {
                    sumDisplacement += hypot(curr.x - prev.x, curr.y - prev.y)
                    validJoints++
                }
            }
            return if (validJoints > 0) sumDisplacement / validJoints else 0f
        }
    }
}
