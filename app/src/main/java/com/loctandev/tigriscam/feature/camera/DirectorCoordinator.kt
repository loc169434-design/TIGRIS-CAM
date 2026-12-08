package com.loctandev.tigriscam.feature.camera

import android.graphics.Bitmap
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import java.io.Closeable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * ViewModel-facing port over the on-device AI director engine so [CameraViewModel] remains
 * pure-JVM unit-testable without LiteRT or MediaPipe JNI dependencies.
 */
interface DirectorCoordinator : Closeable {
    val output: StateFlow<DirectorFrameOutput?>

    fun setAutoShutterMode(mode: AutoShutterMode)

    fun setSelectedPoseId(poseId: String?)

    fun setPreferredSubjectGroupCode(groupCode: Int?) = Unit

    fun analyzeFrame(
        bitmap224: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        timestampMs: Long
    )
}

/**
 * Safe no-op [DirectorCoordinator] fallback for callers or tests that do not supply an engine.
 */
internal class NoOpDirectorCoordinator : DirectorCoordinator {
    private val _output = MutableStateFlow<DirectorFrameOutput?>(null)
    override val output: StateFlow<DirectorFrameOutput?> = _output.asStateFlow()

    override fun setAutoShutterMode(mode: AutoShutterMode) = Unit

    override fun setSelectedPoseId(poseId: String?) = Unit

    override fun analyzeFrame(
        bitmap224: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        timestampMs: Long
    ) = Unit

    override fun close() = Unit
}
