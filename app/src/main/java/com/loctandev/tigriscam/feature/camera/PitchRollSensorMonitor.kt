package com.loctandev.tigriscam.feature.camera

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.hypot

private const val ROTATION_VECTOR_SMOOTHING_ALPHA = 0.36f
private const val RADIANS_TO_DEGREES = 180.0 / Math.PI
private const val MATRIX_SIZE = 9
private const val ZENITH_XY_EPSILON = 0.14f

/**
 * Extracts gimbal-lock-free upright portrait camera elevation (`pitchDegrees`) and horizon tilt
 * (`rollDegrees`) from a 3x3 world-to-device rotation matrix (`R[6..8]` = World Up unit vector
 * `(Ux, Uy, Uz)` in device coordinates):
 * - `pitchDegrees`: `0°` when holding phone upright pointing level at horizon, `+` when tilting
 *   back camera upward toward sky/trees, `-` when tilting downward toward tables/ground (`±90°`
 *   when resting flat on a desk).
 * - `rollDegrees`: `0°` when top of phone points vertically toward zenith, `+` when tilted
 *   clockwise (right edge lower).
 */
internal fun computeUprightCameraPitchRoll(rotationMatrix: FloatArray): Pair<Float, Float> {
    if (rotationMatrix.size < MATRIX_SIZE) return 0f to 0f
    val ux = rotationMatrix[6]
    val uy = rotationMatrix[7]
    val uz = rotationMatrix[8]

    val pitchRad = asin((-uz).coerceIn(-1.0f, 1.0f).toDouble())
    val pitchDegrees = (pitchRad * RADIANS_TO_DEGREES).toFloat()

    val xyNorm = hypot(ux.toDouble(), uy.toDouble()).toFloat()
    val rollDegrees = if (xyNorm < ZENITH_XY_EPSILON) {
        0f
    } else {
        (atan2(-ux.toDouble(), uy.toDouble()) * RADIANS_TO_DEGREES).toFloat()
    }
    return pitchDegrees to rollDegrees
}

/**
 * Pure smoothing helper combining a new pitch/roll reading with prior filtered values.
 */
internal fun smoothPitchRollDegrees(
    rawPitchDegrees: Float,
    rawRollDegrees: Float,
    previousPitchDegrees: Float,
    previousRollDegrees: Float,
    hasPreviousReading: Boolean,
    alpha: Float = ROTATION_VECTOR_SMOOTHING_ALPHA
): Pair<Float, Float> {
    if (!hasPreviousReading) {
        return rawPitchDegrees to rawRollDegrees
    }
    val clampedAlpha = alpha.coerceIn(0.01f, 1.0f)
    val smoothedPitch =
        previousPitchDegrees + clampedAlpha * (rawPitchDegrees - previousPitchDegrees)
    val smoothedRoll = previousRollDegrees + clampedAlpha * (rawRollDegrees - previousRollDegrees)
    return smoothedPitch to smoothedRoll
}

/**
 * Observes `Sensor.TYPE_ROTATION_VECTOR` while the lifecycle is resumed and emits smoothed
 * pitch & roll degrees for the left-side spatial HUD. Falls back gracefully if unavailable.
 */
@Composable
fun ObservePitchRollAngles(
    enabled: Boolean,
    onAnglesChanged: (pitchDegrees: Float, rollDegrees: Float, isAvailable: Boolean) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val currentCallback by rememberUpdatedState(onAnglesChanged)

    DisposableEffect(context, lifecycleOwner, enabled) {
        if (!enabled) {
            onDispose {}
        } else {
            val sensorManager =
                context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
            val rotationSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)

            if (sensorManager == null || rotationSensor == null) {
                currentCallback(0f, 0f, false)
                onDispose {}
            } else {
                val rotationMatrix = FloatArray(MATRIX_SIZE)
                var hasPreviousReading = false
                var lastPitch = 0f
                var lastRoll = 0f
                var isRegistered = false

                val listener = object : SensorEventListener {
                    override fun onSensorChanged(event: SensorEvent) {
                        if (event.sensor.type != Sensor.TYPE_ROTATION_VECTOR) return
                        SensorManager.getRotationMatrixFromVector(rotationMatrix, event.values)
                        val (rawPitch, rawRoll) = computeUprightCameraPitchRoll(rotationMatrix)
                        val (smoothedPitch, smoothedRoll) = smoothPitchRollDegrees(
                            rawPitchDegrees = rawPitch,
                            rawRollDegrees = rawRoll,
                            previousPitchDegrees = lastPitch,
                            previousRollDegrees = lastRoll,
                            hasPreviousReading = hasPreviousReading
                        )
                        hasPreviousReading = true
                        lastPitch = smoothedPitch
                        lastRoll = smoothedRoll
                        currentCallback(smoothedPitch, smoothedRoll, true)
                    }

                    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
                }

                fun registerListener() {
                    if (!isRegistered) {
                        isRegistered = sensorManager.registerListener(
                            listener,
                            rotationSensor,
                            SensorManager.SENSOR_DELAY_GAME
                        )
                        if (!isRegistered) {
                            currentCallback(0f, 0f, false)
                        }
                    }
                }

                fun unregisterListener() {
                    if (isRegistered) {
                        sensorManager.unregisterListener(listener)
                        isRegistered = false
                    }
                }

                val lifecycleObserver = LifecycleEventObserver { _, event ->
                    when (event) {
                        Lifecycle.Event.ON_RESUME -> registerListener()
                        Lifecycle.Event.ON_PAUSE -> unregisterListener()
                        else -> Unit
                    }
                }

                lifecycleOwner.lifecycle.addObserver(lifecycleObserver)
                if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                    registerListener()
                }

                onDispose {
                    lifecycleOwner.lifecycle.removeObserver(lifecycleObserver)
                    unregisterListener()
                }
            }
        }
    }
}
