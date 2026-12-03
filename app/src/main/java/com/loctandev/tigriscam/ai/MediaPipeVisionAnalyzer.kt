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
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import java.io.Closeable
import kotlin.math.hypot

/**
 * Abstraction over MediaPipe vision tasks for testability.
 */
interface VisionPerceptionAnalyzer : Closeable {
    fun analyze(bitmap: Bitmap): MediaPipePerception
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
    gestureModelAssetPath: String = DEFAULT_GESTURE_MODEL_PATH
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

    private var previousPrimaryPose: List<PoseLandmarkPoint>? = null

    @Volatile
    private var isClosed = false

    override fun analyze(bitmap: Bitmap): MediaPipePerception {
        synchronized(lock) {
            if (isClosed) return MediaPipePerception()
            if (poseLandmarker == null && faceLandmarker == null && gestureRecognizer == null) {
                return MediaPipePerception()
            }

            val mpImage = BitmapImageBuilder(bitmap).build()
            try {
                val poseResult: PoseLandmarkerResult? =
                    poseLandmarker?.let { runSafely { it.detect(mpImage) } }
                val faceResult: FaceLandmarkerResult? =
                    faceLandmarker?.let { runSafely { it.detect(mpImage) } }
                val gestureResult: GestureRecognizerResult? =
                    gestureRecognizer?.let { runSafely { it.recognize(mpImage) } }

                val mappedPoses =
                    poseResult?.landmarks()?.map { personLandmarks ->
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

                val primaryPose = mappedPoses.firstOrNull()
                val motionDelta = computeMotionDelta(previousPrimaryPose, primaryPose)
                previousPrimaryPose = primaryPose

                val detectedFaceCount = faceResult?.faceLandmarks()?.size ?: 0
                val blendshapes = faceResult?.faceBlendshapes()?.orElse(emptyList()) ?: emptyList()
                val allEyesOpen = evaluateAllEyesOpen(blendshapes)

                val gestureCategories = gestureResult?.gestures() ?: emptyList()
                val openPalmScore = extractMaxOpenPalmScore(gestureCategories)

                return MediaPipePerception(
                    personCount = mappedPoses.size,
                    poseLandmarks = mappedPoses,
                    detectedFaceCount = detectedFaceCount,
                    allEyesOpen = allEyesOpen,
                    isOpenPalmDetected = openPalmScore >= OPEN_PALM_SCORE_THRESHOLD,
                    openPalmScore = openPalmScore,
                    motionDelta = motionDelta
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
            runSafely { poseLandmarker?.close() }
            runSafely { faceLandmarker?.close() }
            runSafely { gestureRecognizer?.close() }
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

        const val MAX_POSES = 3
        const val MAX_FACES = 4
        const val MAX_HANDS = 2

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
