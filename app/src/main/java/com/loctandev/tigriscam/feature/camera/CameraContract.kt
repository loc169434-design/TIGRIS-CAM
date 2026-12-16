package com.loctandev.tigriscam.feature.camera

import android.graphics.Bitmap
import androidx.annotation.DrawableRes
import androidx.compose.ui.graphics.ImageBitmap
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.ai.AutoShutterStatus
import com.loctandev.tigriscam.ai.DeadZoneTriageMode
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ai.NormalizedAnchor
import com.loctandev.tigriscam.ai.SubjectPlacementFeedback
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraLensFacing
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.capture.PolaroidFrameStyle
import com.loctandev.tigriscam.data.filter.FilterPack
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.data.pose.PoseTemplate
import com.loctandev.tigriscam.ui.component.SceneSpotterHint
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig

const val DEFAULT_FILTER_PACK_ID = "original"
const val DEFAULT_ZOOM_RATIO = 1.0f
const val DEFAULT_EV_VALUE = 0.0f
const val LEVEL_LOCK_THRESHOLD_DEGREES = 2.0f
const val POSE_MATCH_THRESHOLD = 0.88f

/**
 * Bottom strip selector modes on the visual-first camera screen.
 */
enum class CameraBottomMode {
    POSE,
    FILTER
}

/**
 * Foldable posture states supported by TIGRIS CAM.
 */
enum class CameraFoldPosture {
    FLAT,
    HALF_OPENED_TABLETOP
}

/**
 * Transient pill toast shown on the camera screen and auto-cleared after 3 seconds.
 */
data class CameraToast(
    val message: String,
    @param:DrawableRes val iconRes: Int? = null,
    val isProblem: Boolean = false
)

/**
 * Immutable MVI UI state for the TIGRIS CAM visual-first camera viewfinder.
 */
data class CameraUiState(
    val bottomMode: CameraBottomMode = CameraBottomMode.POSE,
    val poseTemplates: List<PoseTemplate> = emptyList(),
    val orderedPoseTemplates: List<PoseTemplate> = emptyList(),
    val aiRecommendedPoseIds: Set<String> = emptySet(),
    val selectedPoseCategory: PoseCategory? = null,
    val selectedPoseId: String? = null,
    val selectedPoseOutline: ImageBitmap? = null,
    val poseThumbnails: Map<String, ImageBitmap> = emptyMap(),
    val poseAnchor: NormalizedAnchor = NormalizedAnchor(),
    val isPoseMatched: Boolean = false,
    val isPoseMirrored: Boolean = false,
    val posePerspectiveTiltXDeg: Float = 0.0f,
    val posePerspectiveRollZDeg: Float = 0.0f,
    val sceneSpotterHint: SceneSpotterHint? = null,
    val isAiAutoDirectorEnabled: Boolean = false,
    val isPoseManuallyLocked: Boolean = false,
    val isCameraAngleMatched: Boolean = false,
    val cameraAngleBadgeVi: String? = null,
    val deadZoneTriageMode: DeadZoneTriageMode = DeadZoneTriageMode.NORMAL,
    val deadZoneBadgeVi: String? = null,
    val shouldSuppressPoseOverlay: Boolean = false,
    val aiTargetZoomRatio: Float? = null,
    val subjectCoach: SubjectPlacementFeedback = SubjectPlacementFeedback(),
    val packs: List<FilterPack> = emptyList(),
    val selectedPackId: String = DEFAULT_FILTER_PACK_ID,
    val aiRecommendedFilterId: String? = null,
    val activePackDisplayName: String = "",
    val filterThumbnails: Map<String, ImageBitmap> = emptyMap(),
    val themeConfig: AtelierThemeConfig = AtelierThemeConfig(),
    val isGridVisible: Boolean = true,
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
    val isLevel: Boolean = false,
    val isSensorAvailable: Boolean = false,
    val aiDeltaPitchDeg: Float = 0.0f,
    val autoShutterMode: AutoShutterMode = AutoShutterMode.OFF,
    val autoShutterStatus: AutoShutterStatus = AutoShutterStatus(),
    val foldPosture: CameraFoldPosture = CameraFoldPosture.FLAT,
    val isThemeStudioOpen: Boolean = false,
    val isAiDebugOpen: Boolean = false,
    val isAiSceneAnalyzing: Boolean = false,
    val polaroidFrameStyle: PolaroidFrameStyle = PolaroidFrameStyle.NONE,
    val isPolaroidDateStampEnabled: Boolean = true,
    val isQuickReviewOpen: Boolean = false,
    val isPartnerAngleLocked: Boolean = false,
    val partnerLockedPitchDeg: Float = 0.0f,
    val partnerLockedRollDeg: Float = 0.0f,
    val directorOutput: DirectorFrameOutput? = null,
    val lastSavedPhotoName: String? = null,
    val lastSavedPhotoUri: String? = null,
    val toast: CameraToast? = null
)

/**
 * User and system intents processed by [CameraViewModel].
 */
sealed interface CameraIntent {
    data object CapturePhoto : CameraIntent

    data object SwitchLens : CameraIntent

    data object CycleFlash : CameraIntent

    data object ToggleGrid : CameraIntent

    data object ToggleAutoShutter : CameraIntent

    data class SelectZoomPreset(val preset: CameraZoomPreset) : CameraIntent

    data class SetEv(val ev: Float) : CameraIntent

    data class SelectBottomMode(val mode: CameraBottomMode) : CameraIntent

    data class SelectPose(val poseId: String?) : CameraIntent

    data class SelectPoseCategory(val category: PoseCategory?) : CameraIntent

    data object ApplySceneSpotterHint : CameraIntent

    data object ToggleAiAutoDirector : CameraIntent

    data class SetAiAutoDirector(val enabled: Boolean) : CameraIntent

    data object RequestAiSceneDirector : CameraIntent

    data class SelectFilter(val packId: String) : CameraIntent

    data object OpenThemeStudio : CameraIntent

    data object CloseThemeStudio : CameraIntent

    data object OpenAiDebug : CameraIntent

    data object CloseAiDebug : CameraIntent

    data object CyclePolaroidStyle : CameraIntent

    data class SelectPolaroidStyle(val style: PolaroidFrameStyle) : CameraIntent

    data object TogglePolaroidDateStamp : CameraIntent

    data object OpenQuickReview : CameraIntent

    data object CloseQuickReview : CameraIntent

    data class NotifyPolaroidExportSaved(val savedUri: String, val displayName: String) :
        CameraIntent

    data object TogglePartnerAngleLock : CameraIntent

    data class AnalyzeCameraFrame(val bitmap224: Bitmap, val timestampMs: Long) : CameraIntent

    data class UpdateSensorAngles(
        val pitchDegrees: Float,
        val rollDegrees: Float,
        val isAvailable: Boolean = true
    ) : CameraIntent

    data class UpdateFoldPosture(val posture: CameraFoldPosture) : CameraIntent

    data class DebugResetZoomAndFilter(
        val initialZoomRatio: Float = 1.0f,
        val lockZoom: Boolean = false
    ) : CameraIntent

    data object DismissToast : CameraIntent
}
