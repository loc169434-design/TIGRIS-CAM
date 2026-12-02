package com.loctandev.tigriscam.feature.camera

import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraLensFacing
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.data.filter.FilterPack
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig

const val DEFAULT_FILTER_PACK_ID = "original"
const val DEFAULT_ZOOM_RATIO = 1.0f
const val DEFAULT_EV_VALUE = 0.0f
const val LEVEL_LOCK_THRESHOLD_DEGREES = 2.0f

/**
 * Foldable posture states supported by TIGRIS CAM.
 */
enum class CameraFoldPosture {
    FLAT,
    HALF_OPENED_TABLETOP
}

/**
 * Immutable MVI UI state for the main camera viewfinder and mechanical control deck.
 */
data class CameraUiState(
    val packs: List<FilterPack> = emptyList(),
    val selectedPackId: String = DEFAULT_FILTER_PACK_ID,
    val activePackDisplayName: String = "",
    val themeConfig: AtelierThemeConfig = AtelierThemeConfig(),
    val lensFacing: CameraLensFacing = CameraLensFacing.BACK,
    val flashMode: CameraFlashMode = CameraFlashMode.OFF,
    val zoomPreset: CameraZoomPreset = CameraZoomPreset.WIDE,
    val zoomRatio: Float = DEFAULT_ZOOM_RATIO,
    val minZoomRatio: Float = DEFAULT_ZOOM_RATIO,
    val maxZoomRatio: Float = DEFAULT_ZOOM_RATIO,
    val evValue: Float = DEFAULT_EV_VALUE,
    val isExposureSupported: Boolean = false,
    val isCameraReady: Boolean = false,
    val isCapturing: Boolean = false,
    val pitchDegrees: Float = 0.0f,
    val rollDegrees: Float = 0.0f,
    val isSensorAvailable: Boolean = false,
    val foldPosture: CameraFoldPosture = CameraFoldPosture.FLAT,
    val isThemeStudioOpen: Boolean = false,
    val lastSavedPhotoName: String? = null,
    val lastSavedPhotoUri: String? = null,
    val errorMessage: String? = null
)

/**
 * User and system intents processed by [CameraViewModel].
 */
sealed interface CameraIntent {
    data object CapturePhoto : CameraIntent

    data object SwitchLens : CameraIntent

    data object CycleFlash : CameraIntent

    data class SelectZoomPreset(val preset: CameraZoomPreset) : CameraIntent

    data class SetEv(val ev: Float) : CameraIntent

    data class SelectFilter(val packId: String) : CameraIntent

    data object OpenThemeStudio : CameraIntent

    data object CloseThemeStudio : CameraIntent

    data class UpdateSensorAngles(
        val pitchDegrees: Float,
        val rollDegrees: Float,
        val isAvailable: Boolean = true
    ) : CameraIntent

    data class UpdateFoldPosture(val posture: CameraFoldPosture) : CameraIntent

    data object DismissError : CameraIntent
}
