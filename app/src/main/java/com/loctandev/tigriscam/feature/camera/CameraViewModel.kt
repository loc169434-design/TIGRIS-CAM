package com.loctandev.tigriscam.feature.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.annotation.DrawableRes
import androidx.camera.core.CameraControl
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.createSavedStateHandle
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ai.AffordanceKind
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.ai.AutoShutterStatus
import com.loctandev.tigriscam.ai.DeadZoneAndExtremeAngleSolver
import com.loctandev.tigriscam.ai.DeadZoneTriageMode
import com.loctandev.tigriscam.ai.DeepSceneDirector
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ai.LightingCondition
import com.loctandev.tigriscam.ai.NormalizedAnchor
import com.loctandev.tigriscam.ai.RemoteDirectorAnalyzer
import com.loctandev.tigriscam.ai.SceneAutoDirectorPlan
import com.loctandev.tigriscam.ai.SceneCameraDirectorSolver
import com.loctandev.tigriscam.ai.SubjectCoachAction
import com.loctandev.tigriscam.ai.VerticalPropAnalyzer
import com.loctandev.tigriscam.camera.CameraControlState
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraLensFacing
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.capture.PolaroidFrameStyle
import com.loctandev.tigriscam.data.filter.FilterPack
import com.loctandev.tigriscam.data.filter.FilterParams
import com.loctandev.tigriscam.data.filter.FilterRepository
import com.loctandev.tigriscam.data.filter.FilterThumbnailRenderer
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.data.pose.PoseTemplate
import com.loctandev.tigriscam.data.pose.PoseTemplateRepository
import com.loctandev.tigriscam.di.TigrisContainer
import com.loctandev.tigriscam.gl.LutRenderParams
import com.loctandev.tigriscam.ui.component.resolveSceneSpotterHint
import com.loctandev.tigriscam.ui.component.snapEvToDetent
import com.loctandev.tigriscam.ui.theme.AtelierThemeRepository
import com.loctandev.tigriscam.ui.theme.GridOverlayStyle
import kotlin.math.abs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * MVI ViewModel coordinating CameraX + GL 3D-LUT controller state, pose templates, pre-rendered
 * CPU filter thumbnails, Atelier theme config, [SavedStateHandle] restoration, and capture toasts.
 */
class CameraViewModel(
    private val savedStateHandle: SavedStateHandle,
    private val filterRepository: FilterRepository,
    private val poseTemplateRepository: PoseTemplateRepository,
    private val themeRepository: AtelierThemeRepository,
    val cameraController: TigrisCameraController,
    private val directorCoordinator: DirectorCoordinator = NoOpDirectorCoordinator(),
    private val deepSceneDirector: DeepSceneDirector = RemoteDirectorAnalyzer(baseUrl = ""),
    private val filterThumbnailRenderer: FilterThumbnailRenderer = FilterThumbnailRenderer(),
    private val sampleBitmapLoader: suspend () -> Bitmap? = { null },
    private val bitmapToImageBitmap: (Bitmap) -> ImageBitmap = { it.asImageBitmap() },
    private val computeDispatcher: CoroutineDispatcher = Dispatchers.Default,
    defaultAiAutoDirectorEnabled: Boolean = false
) : ViewModel() {

    private val initialBottomMode: CameraBottomMode = parseEnumOrDefault(
        savedStateHandle.get<String>(KEY_BOTTOM_MODE),
        CameraBottomMode.POSE
    )
    private val initialPoseCategory: PoseCategory? =
        savedStateHandle.get<String>(KEY_SELECTED_POSE_CATEGORY)?.let { raw ->
            PoseCategory.entries.firstOrNull { it.name == raw }
        }
    private val initialPoseId: String? = savedStateHandle.get<String>(KEY_SELECTED_POSE_ID)
    private val initialPackId: String =
        savedStateHandle.get<String>(KEY_SELECTED_PACK_ID) ?: DEFAULT_FILTER_PACK_ID
    private val initialLensFacing: CameraLensFacing = parseEnumOrDefault(
        savedStateHandle.get<String>(KEY_LENS_FACING),
        CameraLensFacing.BACK
    )
    private val initialFlashMode: CameraFlashMode = parseEnumOrDefault(
        savedStateHandle.get<String>(KEY_FLASH_MODE),
        CameraFlashMode.OFF
    )
    private val initialEvValue: Float = snapEvToDetent(
        savedStateHandle.get<Float>(KEY_EV_VALUE) ?: DEFAULT_EV_VALUE
    )
    private val initialZoomPreset: CameraZoomPreset = parseEnumOrDefault(
        savedStateHandle.get<String>(KEY_ZOOM_PRESET),
        CameraZoomPreset.WIDE
    )
    private val initialAutoShutterMode: AutoShutterMode = parseEnumOrDefault(
        savedStateHandle.get<String>(KEY_AUTO_SHUTTER_MODE),
        AutoShutterMode.OFF
    )
    private val initialThemeStudioOpen: Boolean =
        savedStateHandle.get<Boolean>(KEY_IS_THEME_STUDIO_OPEN) ?: false
    private val initialAiAutoDirectorEnabled: Boolean =
        savedStateHandle.get<Boolean>(KEY_AI_AUTO_DIRECTOR) ?: defaultAiAutoDirectorEnabled
    private val initialPolaroidStyle: PolaroidFrameStyle = parseEnumOrDefault(
        savedStateHandle.get<String>(KEY_POLAROID_STYLE),
        PolaroidFrameStyle.NONE
    )
    private val initialPolaroidDateStamp: Boolean =
        savedStateHandle.get<Boolean>(KEY_POLAROID_DATE_STAMP) ?: true

    private val _uiState = MutableStateFlow(
        CameraUiState(
            bottomMode = initialBottomMode,
            selectedPoseCategory = initialPoseCategory,
            selectedPoseId = initialPoseId,
            selectedPackId = initialPackId,
            lensFacing = initialLensFacing,
            flashMode = initialFlashMode,
            evValue = initialEvValue,
            zoomPreset = initialZoomPreset,
            zoomRatio = initialZoomPreset.ratio,
            autoShutterMode = initialAutoShutterMode,
            autoShutterStatus = AutoShutterStatus(mode = initialAutoShutterMode),
            isThemeStudioOpen = initialThemeStudioOpen,
            isAiAutoDirectorEnabled = initialAiAutoDirectorEnabled,
            polaroidFrameStyle = initialPolaroidStyle,
            isPolaroidDateStampEnabled = initialPolaroidDateStamp
        )
    )
    val uiState: StateFlow<CameraUiState> = _uiState.asStateFlow()

    private var lutLoadJob: Job? = null
    private var poseLoadJob: Job? = null
    private var posePreloadJob: Job? = null
    private var thumbnailPreloadJob: Job? = null
    private var toastDismissJob: Job? = null
    private var aiSceneDirectorJob: Job? = null
    private var latestFrameSnapshot: Bitmap? = null
    private var lastAppliedPackId: String? = null
    private var lastAppliedParams: FilterParams? = null
    private var wasCameraReady: Boolean = false
    private var wasAutoShutterTriggerFired: Boolean = false
    private var lastObservedControllerError: String? = null
    private var cachedSampleBitmap: Bitmap? = null
    private var hasAttemptedSampleLoad: Boolean = false
    private var isPoseManuallyLocked: Boolean =
        initialPoseId != null && !initialAiAutoDirectorEnabled
    private var isZoomManuallyLocked: Boolean = false
    private var isFilterManuallyLocked: Boolean = false
    private var isEvManuallyLocked: Boolean = false
    private var pendingAutoPoseId: String? = null
    private var pendingAutoPoseFrames: Int = 0
    private var lastAutoPoseSwitchMs: Long = Long.MIN_VALUE
    private var lastAutoAffordanceKind: AffordanceKind? = null
    private var lastAutoZoomMs: Long = Long.MIN_VALUE
    private var lastAutoFilterMs: Long = Long.MIN_VALUE
    private var lastAutoEvMs: Long = Long.MIN_VALUE

    init {
        cameraController.setLensFacing(initialLensFacing)
        cameraController.setFlashMode(initialFlashMode)
        directorCoordinator.setAutoShutterMode(initialAutoShutterMode)
        directorCoordinator.setSelectedPoseId(initialPoseId)
        directorCoordinator.setPreferredSubjectGroupCode(initialPoseCategory.toSubjectGroupCode())
        observeFilterPacks()
        observePoseTemplates()
        observeThemeConfig()
        observeCameraControlState()
        observeDirectorOutput()
    }

    /**
     * Dispatches a [CameraIntent] from the UI or device posture/sensor listeners.
     */
    fun handleIntent(intent: CameraIntent) {
        when (intent) {
            CameraIntent.CapturePhoto -> capturePhoto()

            CameraIntent.SwitchLens -> switchLens()

            CameraIntent.CycleFlash -> cycleFlash()

            CameraIntent.ToggleGrid -> toggleGrid()

            CameraIntent.ToggleAutoShutter -> toggleAutoShutter()

            is CameraIntent.SelectZoomPreset -> selectZoomPreset(intent.preset)

            is CameraIntent.SetEv -> setEv(intent.ev)

            is CameraIntent.SelectBottomMode -> selectBottomMode(intent.mode)

            is CameraIntent.SelectPose -> selectPose(intent.poseId)

            is CameraIntent.SelectPoseCategory -> selectPoseCategory(intent.category)

            CameraIntent.ApplySceneSpotterHint -> applySceneSpotterHint()

            CameraIntent.ToggleAiAutoDirector -> toggleAiAutoDirector()

            is CameraIntent.SetAiAutoDirector -> setAiAutoDirector(intent.enabled)

            CameraIntent.RequestAiSceneDirector -> requestAiSceneDirector()

            is CameraIntent.SelectFilter -> selectFilter(intent.packId)

            CameraIntent.OpenThemeStudio -> setThemeStudioOpen(isOpen = true)

            CameraIntent.CloseThemeStudio -> setThemeStudioOpen(isOpen = false)

            CameraIntent.OpenAiDebug -> setAiDebugOpen(isOpen = true)

            CameraIntent.CloseAiDebug -> setAiDebugOpen(isOpen = false)

            CameraIntent.CyclePolaroidStyle -> cyclePolaroidStyle()

            is CameraIntent.SelectPolaroidStyle -> setPolaroidStyle(intent.style)

            CameraIntent.TogglePolaroidDateStamp -> togglePolaroidDateStamp()

            CameraIntent.OpenQuickReview -> setQuickReviewOpen(isOpen = true)

            CameraIntent.CloseQuickReview -> setQuickReviewOpen(isOpen = false)

            is CameraIntent.NotifyPolaroidExportSaved -> {
                _uiState.update { state ->
                    state.copy(
                        lastSavedPhotoUri = intent.savedUri,
                        lastSavedPhotoName = intent.displayName
                    )
                }
                showToast(
                    message = TOAST_POLAROID_SAVED,
                    iconRes = R.drawable.ic_check,
                    isProblem = false
                )
            }

            CameraIntent.TogglePartnerAngleLock -> togglePartnerAngleLock()

            is CameraIntent.AnalyzeCameraFrame -> analyzeCameraFrame(
                bitmap224 = intent.bitmap224,
                timestampMs = intent.timestampMs
            )

            is CameraIntent.UpdateSensorAngles -> {
                val level = intent.isAvailable &&
                    abs(intent.rollDegrees) <= LEVEL_LOCK_THRESHOLD_DEGREES
                var nextAutoPoseId: String? = null
                _uiState.update { state ->
                    val liveOutput = state.directorOutput
                    val plan = liveOutput?.let { out ->
                        computeDirectorPlan(
                            output = out,
                            state = state.copy(
                                pitchDegrees = intent.pitchDegrees,
                                rollDegrees = intent.rollDegrees,
                                isSensorAvailable = intent.isAvailable
                            )
                        )
                    }
                    if (plan != null &&
                        state.isAiAutoDirectorEnabled &&
                        !state.isPartnerAngleLocked &&
                        !plan.shouldSuppressPoseOverlay &&
                        plan.deadZoneTriageMode != DeadZoneTriageMode.NORMAL &&
                        plan.recommendedPoseId.isNotBlank() &&
                        plan.recommendedPoseId != state.selectedPoseId
                    ) {
                        val templates = state.poseTemplates
                        if (templates.isEmpty() ||
                            templates.any { it.id == plan.recommendedPoseId }
                        ) {
                            nextAutoPoseId = plan.recommendedPoseId
                        }
                    }
                    state.copy(
                        pitchDegrees = intent.pitchDegrees,
                        rollDegrees = intent.rollDegrees,
                        isLevel = level,
                        isSensorAvailable = intent.isAvailable,
                        poseAnchor = if (
                            (state.selectedPoseId != null || nextAutoPoseId != null) &&
                            plan != null
                        ) {
                            plan.groundedAnchor
                        } else {
                            state.poseAnchor
                        },
                        posePerspectiveTiltXDeg = if (state.selectedPoseId != null &&
                            plan != null
                        ) {
                            plan.perspectiveTiltXDeg
                        } else {
                            0f
                        },
                        posePerspectiveRollZDeg = if (state.selectedPoseId != null &&
                            plan != null
                        ) {
                            plan.perspectiveRollZDeg
                        } else {
                            0f
                        },
                        isCameraAngleMatched = plan?.isCameraAngleMatched ?: false,
                        cameraAngleBadgeVi = plan?.cameraAngleBadgeVi,
                        deadZoneTriageMode = plan?.deadZoneTriageMode ?: DeadZoneTriageMode.NORMAL,
                        deadZoneBadgeVi = plan?.deadZoneBadgeVi,
                        shouldSuppressPoseOverlay = plan?.shouldSuppressPoseOverlay ?: false,
                        aiDeltaPitchDeg = if (
                            intent.isAvailable &&
                            state.isAiAutoDirectorEnabled &&
                            plan != null
                        ) {
                            plan.effectiveDeltaPitchDeg
                        } else {
                            state.aiDeltaPitchDeg
                        }
                    )
                }
                nextAutoPoseId?.let { targetPose ->
                    selectPose(targetPose, isManual = false)
                }
            }

            is CameraIntent.UpdateFoldPosture -> {
                _uiState.update { state ->
                    state.copy(foldPosture = intent.posture)
                }
            }

            is CameraIntent.DebugResetZoomAndFilter -> {
                val safeZoom = intent.initialZoomRatio.coerceIn(0.6f, 2.4f)
                val preset = SceneCameraDirectorSolver.mapZoomToNearestPreset(
                    zoomRatio = safeZoom,
                    minZoomRatio = _uiState.value.minZoomRatio
                )
                poseLoadJob?.cancel()
                unlockAllManualOverrides()
                isZoomManuallyLocked = intent.lockZoom
                lastAutoAffordanceKind = null
                savedStateHandle[KEY_SELECTED_POSE_ID] = null
                directorCoordinator.setSelectedPoseId(null)
                _uiState.update {
                    it.copy(
                        directorOutput = null,
                        selectedPoseId = null,
                        selectedPoseOutline = null,
                        deadZoneTriageMode = DeadZoneTriageMode.NORMAL,
                        deadZoneBadgeVi = null,
                        shouldSuppressPoseOverlay = false
                    )
                }
                applyAiZoomRatio(targetRatio = safeZoom, nearestPreset = preset)
                if (_uiState.value.packs.any { it.id == "portra_velvet" }) {
                    selectFilter("portra_velvet", isManual = false)
                }
                setEv(0f, isManual = false)
            }

            CameraIntent.DismissToast -> dismissToast()
        }
    }

    override fun onCleared() {
        lutLoadJob?.cancel()
        poseLoadJob?.cancel()
        posePreloadJob?.cancel()
        thumbnailPreloadJob?.cancel()
        toastDismissJob?.cancel()
        aiSceneDirectorJob?.cancel()
        latestFrameSnapshot = null
        runCatching { directorCoordinator.close() }
        cameraController.release()
        super.onCleared()
    }

    private fun observeFilterPacks() {
        viewModelScope.launch {
            filterRepository.packs.collect { packs ->
                val resolvedPack = resolveActivePack(
                    packs = packs,
                    preferredId = _uiState.value.selectedPackId
                )
                val resolvedId = resolvedPack?.id ?: _uiState.value.selectedPackId
                savedStateHandle[KEY_SELECTED_PACK_ID] = resolvedId

                _uiState.update { state ->
                    state.copy(
                        packs = packs,
                        selectedPackId = resolvedId,
                        activePackDisplayName = resolvedPack?.displayName.orEmpty()
                    )
                }

                if (resolvedPack != null &&
                    (
                        resolvedPack.id != lastAppliedPackId ||
                            resolvedPack.defaultParams != lastAppliedParams
                        )
                ) {
                    applyFilterPack(resolvedPack)
                }

                if (packs.isNotEmpty()) {
                    preloadFilterThumbnails(packs)
                }
            }
        }
    }

    private fun observePoseTemplates() {
        viewModelScope.launch {
            poseTemplateRepository.templates.collect { templates ->
                val currentPoseId = _uiState.value.selectedPoseId
                val validPoseId = if (
                    currentPoseId != null &&
                    templates.isNotEmpty() &&
                    templates.none { it.id == currentPoseId }
                ) {
                    savedStateHandle[KEY_SELECTED_POSE_ID] = null
                    directorCoordinator.setSelectedPoseId(null)
                    null
                } else {
                    currentPoseId
                }

                _uiState.update { state ->
                    val topPoseIds = state.directorOutput?.topPoseIds.orEmpty()
                    state.copy(
                        poseTemplates = templates,
                        orderedPoseTemplates = orderPoseTemplates(templates, topPoseIds),
                        selectedPoseId = validPoseId,
                        selectedPoseOutline = if (validPoseId == null) {
                            null
                        } else {
                            state.poseThumbnails[validPoseId] ?: state.selectedPoseOutline
                        },
                        poseAnchor = resolvePoseAnchor(validPoseId, state.directorOutput),
                        isPoseMatched = resolveIsPoseMatched(validPoseId, state.directorOutput),
                        isPoseMirrored = resolveIsPoseMirrored(validPoseId, state.directorOutput)
                    )
                }

                if (templates.isNotEmpty()) {
                    preloadPoseOutlines(templates, priorityPoseId = validPoseId)
                }
            }
        }
    }

    private fun observeThemeConfig() {
        viewModelScope.launch {
            themeRepository.themeConfig.collect { config ->
                _uiState.update { state ->
                    state.copy(
                        themeConfig = config,
                        isGridVisible = config.gridOverlayStyle != GridOverlayStyle.NONE
                    )
                }
            }
        }
    }

    private fun observeCameraControlState() {
        viewModelScope.launch {
            cameraController.controlState.collect { controlState ->
                val becameReady = !wasCameraReady && controlState.isCameraReady
                wasCameraReady = controlState.isCameraReady

                val newError = controlState.lastError
                if (newError == null) {
                    lastObservedControllerError = null
                } else if (newError != lastObservedControllerError) {
                    lastObservedControllerError = newError
                    if (!isBenignCameraErrorMessage(newError)) {
                        showToast(message = ERROR_OPEN_CAMERA, isProblem = true)
                    }
                }

                _uiState.update { state ->
                    state.applyControlState(controlState)
                }

                if (becameReady) {
                    syncRestoredHardwareControls()
                }
            }
        }
    }

    private fun observeDirectorOutput() {
        viewModelScope.launch {
            directorCoordinator.output.collect { output ->
                if (output == null) {
                    wasAutoShutterTriggerFired = false
                    _uiState.update { state ->
                        state.copy(
                            directorOutput = null,
                            orderedPoseTemplates = state.poseTemplates,
                            aiRecommendedPoseIds = emptySet(),
                            aiRecommendedFilterId = null,
                            poseAnchor = NormalizedAnchor(),
                            isPoseMatched = false,
                            isPoseMirrored = false,
                            posePerspectiveTiltXDeg = 0f,
                            posePerspectiveRollZDeg = 0f,
                            isCameraAngleMatched = false,
                            cameraAngleBadgeVi = null,
                            deadZoneTriageMode = DeadZoneTriageMode.NORMAL,
                            deadZoneBadgeVi = null,
                            shouldSuppressPoseOverlay = false,
                            aiTargetZoomRatio = null,
                            sceneSpotterHint = null,
                            aiDeltaPitchDeg = 0.0f,
                            autoShutterStatus = AutoShutterStatus(mode = state.autoShutterMode)
                        )
                    }
                    return@collect
                }

                val isFired = output.autoShutterStatus.isTriggerFired
                val shouldAutoCapture =
                    isFired && !wasAutoShutterTriggerFired && !_uiState.value.isCapturing
                wasAutoShutterTriggerFired = isFired

                val snapshot = _uiState.value
                val plan = computeDirectorPlan(output = output, state = snapshot)
                maybeApplyContinuousAutoConfig(
                    output = output,
                    plan = plan,
                    snapshot = snapshot
                )

                _uiState.update { state ->
                    val effectiveAutoShutterStatus = if (
                        state.autoShutterMode != AutoShutterMode.OFF &&
                        output.autoShutterStatus.mode == AutoShutterMode.OFF
                    ) {
                        output.autoShutterStatus.copy(mode = state.autoShutterMode)
                    } else {
                        output.autoShutterStatus
                    }
                    val activePoseId = state.selectedPoseId
                    val resolvedAnchor = if (activePoseId == null) {
                        NormalizedAnchor()
                    } else if (state.isSensorAvailable) {
                        plan.groundedAnchor
                    } else {
                        output.anchor
                    }
                    state.copy(
                        directorOutput = output,
                        orderedPoseTemplates = orderPoseTemplates(
                            templates = state.poseTemplates,
                            topPoseIds = output.topPoseIds
                        ),
                        aiRecommendedPoseIds = output.topPoseIds.toSet(),
                        aiRecommendedFilterId = output.recommendedFilterId,
                        poseAnchor = resolvedAnchor,
                        isPoseMatched = resolveIsPoseMatched(activePoseId, output),
                        isPoseMirrored = if (activePoseId != null) {
                            plan.isPoseMirrored
                        } else {
                            false
                        },
                        posePerspectiveTiltXDeg = if (activePoseId != null) {
                            plan.perspectiveTiltXDeg
                        } else {
                            0f
                        },
                        posePerspectiveRollZDeg = if (activePoseId != null) {
                            plan.perspectiveRollZDeg
                        } else {
                            0f
                        },
                        isCameraAngleMatched = plan.isCameraAngleMatched,
                        cameraAngleBadgeVi = plan.cameraAngleBadgeVi,
                        deadZoneTriageMode = plan.deadZoneTriageMode,
                        deadZoneBadgeVi = plan.deadZoneBadgeVi,
                        shouldSuppressPoseOverlay = plan.shouldSuppressPoseOverlay,
                        aiTargetZoomRatio = plan.targetZoomRatio,
                        subjectCoach = plan.subjectCoach,
                        sceneSpotterHint = resolveSceneSpotterHint(
                            output = output,
                            selectedPoseId = activePoseId,
                            preferredCategory = state.selectedPoseCategory,
                            currentZoomRatio = state.zoomRatio
                        ),
                        aiDeltaPitchDeg = if (
                            state.isSensorAvailable &&
                            state.isAiAutoDirectorEnabled
                        ) {
                            plan.effectiveDeltaPitchDeg
                        } else {
                            output.deltaPitchDeg
                        },
                        autoShutterStatus = effectiveAutoShutterStatus
                    )
                }

                ensurePriorityPosesLoaded(output.topPoseIds)

                if (shouldAutoCapture) {
                    capturePhoto()
                }
            }
        }
    }

    private fun CameraUiState.applyControlState(controlState: CameraControlState): CameraUiState {
        val keepVirtualEmulatorZoom =
            controlState.maxZoomRatio <= 1.05f &&
                (isZoomManuallyLocked || aiTargetZoomRatio != null) &&
                zoomRatio > 1.01f
        return copy(
            lensFacing = controlState.lensFacing,
            flashMode = controlState.flashMode,
            zoomRatio = if (keepVirtualEmulatorZoom) zoomRatio else controlState.zoomRatio,
            minZoomRatio = controlState.minZoomRatio,
            maxZoomRatio = controlState.maxZoomRatio,
            isExposureSupported = controlState.isExposureSupported,
            isCameraReady = controlState.isCameraReady,
            isCapturing = controlState.isCapturing
        )
    }

    private fun syncRestoredHardwareControls() {
        val currentState = _uiState.value
        if (currentState.zoomPreset != CameraZoomPreset.WIDE) {
            cameraController.selectZoomPreset(currentState.zoomPreset)
        }
        if (abs(currentState.evValue) >= EV_SYNC_EPSILON) {
            cameraController.setExposureCompensationEv(currentState.evValue)
        }
    }

    private fun capturePhoto() {
        val snapshot = _uiState.value
        if (snapshot.isCapturing) return
        viewModelScope.launch {
            val result = cameraController.capturePhoto(
                polaroidStyle = snapshot.polaroidFrameStyle,
                includeDateStamp = snapshot.isPolaroidDateStampEnabled
            )
            result.onSuccess { saved ->
                _uiState.update { state ->
                    state.copy(
                        lastSavedPhotoName = saved.displayName,
                        lastSavedPhotoUri = saved.uri.toString()
                    )
                }
                val toastMessage = if (snapshot.polaroidFrameStyle != PolaroidFrameStyle.NONE) {
                    TOAST_POLAROID_SAVED
                } else {
                    TOAST_PHOTO_SAVED
                }
                showToast(
                    message = toastMessage,
                    iconRes = R.drawable.ic_check,
                    isProblem = false
                )
            }.onFailure { error ->
                if (!isBenignCameraError(error)) {
                    showToast(message = ERROR_SAVE_PHOTO, isProblem = true)
                }
            }
        }
    }

    private fun switchLens() {
        val nextFacing = if (_uiState.value.lensFacing == CameraLensFacing.BACK) {
            CameraLensFacing.FRONT
        } else {
            CameraLensFacing.BACK
        }
        savedStateHandle[KEY_LENS_FACING] = nextFacing.name
        _uiState.update { it.copy(lensFacing = nextFacing) }
        cameraController.setLensFacing(nextFacing)
    }

    private fun cycleFlash() {
        val nextFlash = when (_uiState.value.flashMode) {
            CameraFlashMode.OFF -> CameraFlashMode.AUTO
            CameraFlashMode.AUTO -> CameraFlashMode.ON
            CameraFlashMode.ON -> CameraFlashMode.OFF
        }
        savedStateHandle[KEY_FLASH_MODE] = nextFlash.name
        _uiState.update { it.copy(flashMode = nextFlash) }
        cameraController.setFlashMode(nextFlash)
    }

    private fun toggleGrid() {
        val nextStyle = if (_uiState.value.themeConfig.gridOverlayStyle == GridOverlayStyle.NONE) {
            GridOverlayStyle.RULE_OF_THIRDS
        } else {
            GridOverlayStyle.NONE
        }
        viewModelScope.launch {
            themeRepository.updateGridOverlayStyle(nextStyle)
        }
    }

    private fun toggleAutoShutter() {
        val nextMode = if (_uiState.value.autoShutterMode == AutoShutterMode.OFF) {
            AutoShutterMode.POSE_OR_PALM
        } else {
            AutoShutterMode.OFF
        }
        savedStateHandle[KEY_AUTO_SHUTTER_MODE] = nextMode.name
        directorCoordinator.setAutoShutterMode(nextMode)
        if (nextMode == AutoShutterMode.OFF) {
            wasAutoShutterTriggerFired = false
        }
        _uiState.update { state ->
            val updatedStatus = if (nextMode == AutoShutterMode.OFF) {
                AutoShutterStatus(mode = AutoShutterMode.OFF)
            } else {
                state.autoShutterStatus.copy(mode = nextMode)
            }
            state.copy(
                autoShutterMode = nextMode,
                autoShutterStatus = updatedStatus
            )
        }
    }

    private fun selectZoomPreset(preset: CameraZoomPreset, isManual: Boolean = true) {
        if (isManual) {
            isZoomManuallyLocked = true
        }
        savedStateHandle[KEY_ZOOM_PRESET] = preset.name
        _uiState.update {
            it.copy(zoomPreset = preset, isPoseManuallyLocked = isPoseManuallyLocked)
        }
        cameraController.selectZoomPreset(preset)
    }

    private fun applyAiZoomRatio(targetRatio: Float, nearestPreset: CameraZoomPreset) {
        savedStateHandle[KEY_ZOOM_PRESET] = nearestPreset.name
        _uiState.update { state ->
            state.copy(
                zoomPreset = nearestPreset,
                zoomRatio = targetRatio,
                aiTargetZoomRatio = targetRatio
            )
        }
        cameraController.setZoomRatio(targetRatio)
    }

    private fun setEv(ev: Float, isManual: Boolean = true) {
        if (isManual) {
            isEvManuallyLocked = true
        }
        val snapped = snapEvToDetent(ev)
        savedStateHandle[KEY_EV_VALUE] = snapped
        _uiState.update { it.copy(evValue = snapped) }
        cameraController.setExposureCompensationEv(snapped)
    }

    private fun selectBottomMode(mode: CameraBottomMode) {
        savedStateHandle[KEY_BOTTOM_MODE] = mode.name
        _uiState.update { it.copy(bottomMode = mode) }
        if (mode == CameraBottomMode.FILTER) {
            viewModelScope.launch {
                try {
                    filterRepository.refreshRemoteFilters()
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (_: Throwable) {
                    // Silently ignore offline/no-backend refresh failures.
                }
            }
        }
    }

    private fun selectPose(poseId: String?, isManual: Boolean = true) {
        if (isManual) {
            isPoseManuallyLocked = true
        }
        if (poseId == null) {
            poseLoadJob?.cancel()
            savedStateHandle[KEY_SELECTED_POSE_ID] = null
            directorCoordinator.setSelectedPoseId(null)
            _uiState.update { state ->
                state.copy(
                    selectedPoseId = null,
                    selectedPoseOutline = null,
                    isPoseManuallyLocked = isPoseManuallyLocked,
                    poseAnchor = NormalizedAnchor(),
                    isPoseMatched = false,
                    isPoseMirrored = false,
                    posePerspectiveTiltXDeg = 0f,
                    posePerspectiveRollZDeg = 0f,
                    sceneSpotterHint = resolveSceneSpotterHint(
                        output = state.directorOutput,
                        selectedPoseId = null,
                        preferredCategory = state.selectedPoseCategory,
                        currentZoomRatio = state.zoomRatio
                    )
                )
            }
            return
        }

        val templates = _uiState.value.poseTemplates
        if (templates.isNotEmpty() && templates.none { it.id == poseId }) return

        poseLoadJob?.cancel()
        savedStateHandle[KEY_SELECTED_POSE_ID] = poseId
        directorCoordinator.setSelectedPoseId(poseId)
        val cachedOutline = _uiState.value.poseThumbnails[poseId]
        _uiState.update { state ->
            val out = state.directorOutput
            val resolvedAnchor = if (out != null && state.isSensorAvailable) {
                computeDirectorPlan(out, state.copy(selectedPoseId = poseId)).groundedAnchor
            } else {
                resolvePoseAnchor(poseId, out)
            }
            state.copy(
                selectedPoseId = poseId,
                selectedPoseOutline = cachedOutline,
                isPoseManuallyLocked = isPoseManuallyLocked,
                poseAnchor = resolvedAnchor,
                isPoseMatched = resolveIsPoseMatched(poseId, out),
                isPoseMirrored = resolveIsPoseMirrored(poseId, out),
                sceneSpotterHint = null
            )
        }

        if (cachedOutline == null) {
            poseLoadJob = viewModelScope.launch {
                val outline = runCatching { poseTemplateRepository.loadOutline(poseId) }.getOrNull()
                if (outline != null) {
                    _uiState.update { state ->
                        val updatedThumbnails = state.poseThumbnails + (poseId to outline)
                        if (state.selectedPoseId == poseId) {
                            state.copy(
                                poseThumbnails = updatedThumbnails,
                                selectedPoseOutline = outline
                            )
                        } else {
                            state.copy(poseThumbnails = updatedThumbnails)
                        }
                    }
                }
            }
        }
    }

    private fun selectFilter(packId: String, isManual: Boolean = true) {
        val targetPack = _uiState.value.packs.firstOrNull { it.id == packId } ?: return
        if (isManual) {
            isFilterManuallyLocked = true
        }
        savedStateHandle[KEY_SELECTED_PACK_ID] = targetPack.id
        _uiState.update { state ->
            state.copy(
                selectedPackId = targetPack.id,
                activePackDisplayName = targetPack.displayName
            )
        }
        applyFilterPack(targetPack)
    }

    private fun selectPoseCategory(category: PoseCategory?) {
        savedStateHandle[KEY_SELECTED_POSE_CATEGORY] = category?.name
        directorCoordinator.setPreferredSubjectGroupCode(category.toSubjectGroupCode())
        if (_uiState.value.isAiAutoDirectorEnabled) {
            isPoseManuallyLocked = false
            pendingAutoPoseId = null
            pendingAutoPoseFrames = 0
        }
        _uiState.update { state ->
            state.copy(
                selectedPoseCategory = category,
                isPoseManuallyLocked = isPoseManuallyLocked,
                sceneSpotterHint = resolveSceneSpotterHint(
                    output = state.directorOutput,
                    selectedPoseId = state.selectedPoseId,
                    preferredCategory = category,
                    currentZoomRatio = state.zoomRatio
                )
            )
        }
        val latestOut = _uiState.value.directorOutput
        if (_uiState.value.isAiAutoDirectorEnabled && latestOut != null) {
            val updatedState = _uiState.value
            val plan = computeDirectorPlan(output = latestOut, state = updatedState)
            if (!plan.shouldSuppressPoseOverlay && plan.recommendedPoseId.isNotBlank()) {
                selectPose(plan.recommendedPoseId, isManual = false)
            }
        }
    }

    private fun applySceneSpotterHint() {
        val hint = _uiState.value.sceneSpotterHint ?: return
        hint.recommendedZoomPreset?.let { preset ->
            selectZoomPreset(preset, isManual = false)
        }
        hint.recommendedPoseId?.let { poseId ->
            selectPose(poseId, isManual = false)
        }
    }

    private fun toggleAiAutoDirector() {
        setAiAutoDirector(
            nextEnabled = !_uiState.value.isAiAutoDirectorEnabled,
            showFeedbackToast = true
        )
    }

    private fun setAiAutoDirector(nextEnabled: Boolean, showFeedbackToast: Boolean = false) {
        savedStateHandle[KEY_AI_AUTO_DIRECTOR] = nextEnabled
        if (nextEnabled) {
            unlockAllManualOverrides()
        }
        _uiState.update { state ->
            state.copy(
                isAiAutoDirectorEnabled = nextEnabled,
                isPoseManuallyLocked = isPoseManuallyLocked
            )
        }
        if (nextEnabled) {
            val currentState = _uiState.value
            val liveOutput = currentState.directorOutput
            if (liveOutput != null) {
                val plan = computeDirectorPlan(output = liveOutput, state = currentState)
                applyPlanImmediately(plan = plan, outputTimestampMs = liveOutput.timestampMs)
            }
            if (showFeedbackToast) {
                showToast(
                    message = TOAST_AI_AUTO_ON,
                    iconRes = R.drawable.ic_pose,
                    isProblem = false
                )
            }
        } else if (showFeedbackToast) {
            showToast(
                message = TOAST_AI_AUTO_OFF,
                iconRes = R.drawable.ic_pose,
                isProblem = false
            )
        }
    }

    private fun requestAiSceneDirector() {
        if (_uiState.value.isAiSceneAnalyzing) return
        unlockAllManualOverrides()
        savedStateHandle[KEY_AI_AUTO_DIRECTOR] = true
        val snapshot = _uiState.value
        val frameBitmap = latestFrameSnapshot
        _uiState.update {
            it.copy(
                isAiSceneAnalyzing = true,
                isAiAutoDirectorEnabled = true,
                isPoseManuallyLocked = false
            )
        }

        aiSceneDirectorJob?.cancel()
        aiSceneDirectorJob = viewModelScope.launch {
            try {
                val prescription = deepSceneDirector.analyzeScene(
                    frameBitmap = frameBitmap,
                    latestOutput = snapshot.directorOutput,
                    pitchDeg = snapshot.pitchDegrees,
                    rollDeg = snapshot.rollDegrees,
                    zoomRatio = snapshot.zoomRatio,
                    preferredCategory = snapshot.selectedPoseCategory
                )
                if (prescription != null) {
                    val targetZoom = prescription.targetZoomRatio
                    if (targetZoom != null && snapshot.lensFacing == CameraLensFacing.BACK) {
                        val preset = prescription.zoomPreset
                            ?: SceneCameraDirectorSolver.mapZoomToNearestPreset(
                                zoomRatio = targetZoom,
                                minZoomRatio = snapshot.minZoomRatio
                            )
                        applyAiZoomRatio(targetRatio = targetZoom, nearestPreset = preset)
                    } else {
                        prescription.zoomPreset?.let { selectZoomPreset(it, isManual = false) }
                    }
                    prescription.filterId?.let { filterId ->
                        if (_uiState.value.packs.any { it.id == filterId }) {
                            selectFilter(filterId, isManual = false)
                        }
                    }
                    selectPose(prescription.poseId, isManual = false)
                    _uiState.update { state ->
                        state.copy(
                            poseAnchor = prescription.anchor,
                            sceneSpotterHint = null
                        )
                    }
                    showToast(
                        message = prescription.vietnameseTip,
                        iconRes = R.drawable.ic_pose,
                        isProblem = false
                    )
                } else {
                    showToast(
                        message = "Hướng máy vào cảnh khoảng 1 giây rồi thử lại",
                        iconRes = R.drawable.ic_pose,
                        isProblem = false
                    )
                }
            } finally {
                _uiState.update { it.copy(isAiSceneAnalyzing = false) }
            }
        }
    }

    private fun unlockAllManualOverrides() {
        isPoseManuallyLocked = false
        isZoomManuallyLocked = false
        isFilterManuallyLocked = false
        isEvManuallyLocked = false
        pendingAutoPoseId = null
        pendingAutoPoseFrames = 0
        lastAutoPoseSwitchMs = Long.MIN_VALUE
        lastAutoZoomMs = Long.MIN_VALUE
        lastAutoFilterMs = Long.MIN_VALUE
        lastAutoEvMs = Long.MIN_VALUE
    }

    private fun computeDirectorPlan(
        output: DirectorFrameOutput,
        state: CameraUiState
    ): SceneAutoDirectorPlan = SceneCameraDirectorSolver.solve(
        output = output,
        currentPitchDeg = state.pitchDegrees,
        currentRollDeg = state.rollDegrees,
        isSensorAvailable = state.isSensorAvailable,
        currentZoomRatio = state.zoomRatio,
        minZoomRatio = state.minZoomRatio,
        maxZoomRatio = state.maxZoomRatio,
        preferredCategory = state.selectedPoseCategory,
        activeManualPoseId = if (isPoseManuallyLocked) state.selectedPoseId else null
    )

    private fun applyPlanImmediately(plan: SceneAutoDirectorPlan, outputTimestampMs: Long) {
        if (plan.shouldSuppressPoseOverlay) return
        if (plan.recommendedPoseId.isNotBlank()) {
            selectPose(plan.recommendedPoseId, isManual = false)
            lastAutoPoseSwitchMs = outputTimestampMs
        }
        if (_uiState.value.lensFacing == CameraLensFacing.BACK) {
            applyAiZoomRatio(
                targetRatio = plan.targetZoomRatio,
                nearestPreset = plan.nearestZoomPreset
            )
            lastAutoZoomMs = outputTimestampMs
        }
        plan.recommendedFilterId?.let { filterId ->
            if (_uiState.value.packs.any { it.id == filterId }) {
                selectFilter(filterId, isManual = false)
                lastAutoFilterMs = outputTimestampMs
            }
        }
        if (!isEvManuallyLocked && abs(plan.recommendedEv - _uiState.value.evValue) >= 0.25f) {
            setEv(plan.recommendedEv, isManual = false)
            lastAutoEvMs = outputTimestampMs
        }
    }

    private fun maybeApplyContinuousAutoConfig(
        output: DirectorFrameOutput,
        plan: SceneAutoDirectorPlan,
        snapshot: CameraUiState
    ) {
        if (!snapshot.isAiAutoDirectorEnabled || snapshot.isPartnerAngleLocked) return
        if (plan.shouldSuppressPoseOverlay) return

        // 1. Auto-fill pose silhouette (instant on empty, scene-cut, dead-zone triage, or new prop!)
        val mustRescueForbiddenFullBody =
            isPoseManuallyLocked &&
                snapshot.selectedPoseId != null &&
                plan.deadZoneTriageMode in setOf(
                    DeadZoneTriageMode.SKY_LOW_ANGLE_CREATIVE,
                    DeadZoneTriageMode.CRAMPED_CORNER_RESCUE
                ) &&
                DeadZoneAndExtremeAngleSolver.isFullBodyPose(snapshot.selectedPoseId)
        if (!isPoseManuallyLocked || mustRescueForbiddenFullBody) {
            val targetPose = plan.recommendedPoseId
            val templates = snapshot.poseTemplates
            val isPoseAvailable =
                targetPose.isNotBlank() &&
                    (templates.isEmpty() || templates.any { it.id == targetPose })
            if (isPoseAvailable && targetPose != snapshot.selectedPoseId) {
                val isNewPhysicalProp =
                    output.affordanceKind != AffordanceKind.FREE_STANDING &&
                        output.affordanceKind != lastAutoAffordanceKind
                val isDeadZoneTransition =
                    plan.deadZoneTriageMode != DeadZoneTriageMode.NORMAL ||
                        snapshot.deadZoneTriageMode != plan.deadZoneTriageMode
                val shouldSnapImmediately =
                    snapshot.selectedPoseId == null ||
                        output.isSceneCut ||
                        isNewPhysicalProp ||
                        isDeadZoneTransition ||
                        mustRescueForbiddenFullBody

                if (shouldSnapImmediately) {
                    selectPose(targetPose, isManual = false)
                    lastAutoPoseSwitchMs = output.timestampMs
                    lastAutoAffordanceKind = output.affordanceKind
                    pendingAutoPoseId = null
                    pendingAutoPoseFrames = 0
                } else {
                    if (pendingAutoPoseId == targetPose) {
                        pendingAutoPoseFrames += 1
                    } else {
                        pendingAutoPoseId = targetPose
                        pendingAutoPoseFrames = 1
                    }
                    val elapsedSinceSwitch = if (lastAutoPoseSwitchMs == Long.MIN_VALUE) {
                        Long.MAX_VALUE
                    } else {
                        output.timestampMs - lastAutoPoseSwitchMs
                    }
                    if (pendingAutoPoseFrames >= AUTO_POSE_CONFIRM_FRAMES &&
                        elapsedSinceSwitch >= AUTO_POSE_SWITCH_COOLDOWN_MS
                    ) {
                        selectPose(targetPose, isManual = false)
                        lastAutoPoseSwitchMs = output.timestampMs
                        lastAutoAffordanceKind = output.affordanceKind
                        pendingAutoPoseId = null
                        pendingAutoPoseFrames = 0
                    }
                }
            } else {
                pendingAutoPoseId = null
                pendingAutoPoseFrames = 0
            }
        }

        // 2. Auto-configure camera zoom ratio relative to scene distance & clutter
        if (!isZoomManuallyLocked && snapshot.lensFacing == CameraLensFacing.BACK) {
            val zoomDelta = abs(plan.targetZoomRatio - snapshot.zoomRatio)
            val requiredZoomCooldown = if (output.isSceneCut) {
                AUTO_ZOOM_SCENE_CUT_COOLDOWN_MS
            } else {
                AUTO_ZOOM_COOLDOWN_MS
            }
            val elapsedZoomMs = if (lastAutoZoomMs == Long.MIN_VALUE) {
                Long.MAX_VALUE
            } else {
                output.timestampMs - lastAutoZoomMs
            }
            if (zoomDelta >= SceneCameraDirectorSolver.AUTO_ZOOM_DEADBAND_RATIO &&
                elapsedZoomMs >= requiredZoomCooldown
            ) {
                applyAiZoomRatio(
                    targetRatio = plan.targetZoomRatio,
                    nearestPreset = plan.nearestZoomPreset
                )
                lastAutoZoomMs = output.timestampMs
            }
        }

        // 3. Auto-configure scene & lighting-matched film filter
        val suggestedFilter = plan.recommendedFilterId
        val hasLightingFilterOverride =
            output.lightingReport.condition != LightingCondition.BALANCED
        if (!isFilterManuallyLocked &&
            suggestedFilter != null &&
            suggestedFilter != snapshot.selectedPackId &&
            (hasLightingFilterOverride || output.recommendedFilterScore >= AUTO_FILTER_MIN_SCORE) &&
            snapshot.packs.any { it.id == suggestedFilter }
        ) {
            val requiredFilterCooldown = if (output.isSceneCut) 0L else AUTO_FILTER_COOLDOWN_MS
            val elapsedFilterMs = if (lastAutoFilterMs == Long.MIN_VALUE) {
                Long.MAX_VALUE
            } else {
                output.timestampMs - lastAutoFilterMs
            }
            if (elapsedFilterMs >= requiredFilterCooldown) {
                selectFilter(suggestedFilter, isManual = false)
                lastAutoFilterMs = output.timestampMs
            }
        }

        // 4. Auto-configure EV compensation to rescue harsh sun glare (-0.7 EV) or backlight (+0.7 EV)
        if (!isEvManuallyLocked) {
            val evDelta = abs(plan.recommendedEv - snapshot.evValue)
            val requiredEvCooldown = if (output.isSceneCut) 0L else AUTO_EV_COOLDOWN_MS
            val elapsedEvMs = if (lastAutoEvMs == Long.MIN_VALUE) {
                Long.MAX_VALUE
            } else {
                output.timestampMs - lastAutoEvMs
            }
            if (evDelta >= 0.25f && elapsedEvMs >= requiredEvCooldown) {
                setEv(plan.recommendedEv, isManual = false)
                lastAutoEvMs = output.timestampMs
            }
        }
    }

    private fun setThemeStudioOpen(isOpen: Boolean) {
        savedStateHandle[KEY_IS_THEME_STUDIO_OPEN] = isOpen
        _uiState.update { it.copy(isThemeStudioOpen = isOpen) }
    }

    private fun setAiDebugOpen(isOpen: Boolean) {
        _uiState.update { it.copy(isAiDebugOpen = isOpen) }
    }

    private fun cyclePolaroidStyle() {
        val next = _uiState.value.polaroidFrameStyle.nextStyle()
        setPolaroidStyle(next)
    }

    private fun setPolaroidStyle(style: PolaroidFrameStyle) {
        savedStateHandle[KEY_POLAROID_STYLE] = style.name
        _uiState.update { it.copy(polaroidFrameStyle = style) }
    }

    private fun togglePolaroidDateStamp() {
        val next = !_uiState.value.isPolaroidDateStampEnabled
        savedStateHandle[KEY_POLAROID_DATE_STAMP] = next
        _uiState.update { it.copy(isPolaroidDateStampEnabled = next) }
    }

    private fun setQuickReviewOpen(isOpen: Boolean) {
        _uiState.update { it.copy(isQuickReviewOpen = isOpen) }
    }

    private fun togglePartnerAngleLock() {
        val current = _uiState.value
        val nextLocked = !current.isPartnerAngleLocked
        _uiState.update {
            it.copy(
                isPartnerAngleLocked = nextLocked,
                partnerLockedPitchDeg = if (nextLocked) current.pitchDegrees else 0f,
                partnerLockedRollDeg = if (nextLocked) current.rollDegrees else 0f
            )
        }
        showToast(
            message = if (nextLocked) TOAST_PARTNER_LOCK_ON else TOAST_PARTNER_LOCK_OFF,
            isProblem = false
        )
    }

    private fun analyzeCameraFrame(bitmap224: Bitmap, timestampMs: Long) {
        latestFrameSnapshot = bitmap224
        val currentState = _uiState.value
        directorCoordinator.analyzeFrame(
            bitmap224 = bitmap224,
            pitchDeg = currentState.pitchDegrees,
            rollDeg = currentState.rollDegrees,
            zoomRatio = currentState.zoomRatio,
            timestampMs = timestampMs
        )
    }

    private fun applyFilterPack(pack: FilterPack) {
        lutLoadJob?.cancel()
        lutLoadJob = viewModelScope.launch {
            try {
                val bitmap = filterRepository.loadHaldLut(pack.id)
                val renderParams = pack.defaultParams.toLutRenderParams()
                lastAppliedPackId = pack.id
                lastAppliedParams = pack.defaultParams
                cameraController.setLut(
                    packId = pack.id,
                    haldBitmap = bitmap,
                    params = renderParams
                )
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Throwable) {
                if (!isBenignCameraError(error)) {
                    showToast(message = ERROR_OPEN_CAMERA, isProblem = true)
                }
            }
        }
    }

    private fun preloadFilterThumbnails(packs: List<FilterPack>) {
        thumbnailPreloadJob?.cancel()
        thumbnailPreloadJob = viewModelScope.launch {
            if (!hasAttemptedSampleLoad) {
                hasAttemptedSampleLoad = true
                cachedSampleBitmap = runCatching { sampleBitmapLoader() }.getOrNull()
            }
            val sample = cachedSampleBitmap ?: return@launch
            val existing = _uiState.value.filterThumbnails
            val missingPacks = packs.filter { it.id !in existing }
            if (missingPacks.isEmpty()) return@launch

            for (pack in missingPacks) {
                val thumbnail = runCatching {
                    val haldBitmap = filterRepository.loadHaldLut(pack.id)
                    withContext(computeDispatcher) {
                        val rendered = filterThumbnailRenderer.render(sample, haldBitmap)
                        bitmapToImageBitmap(rendered)
                    }
                }.getOrNull()
                if (thumbnail != null) {
                    _uiState.update { state ->
                        state.copy(
                            filterThumbnails = state.filterThumbnails + (pack.id to thumbnail)
                        )
                    }
                }
            }
        }
    }

    private fun ensurePriorityPosesLoaded(poseIds: List<String>) {
        val missing = poseIds.filter { it !in _uiState.value.poseThumbnails }
        if (missing.isEmpty()) return
        viewModelScope.launch {
            for (poseId in missing) {
                val outline =
                    runCatching { poseTemplateRepository.loadOutline(poseId) }.getOrNull()
                        ?: continue
                _uiState.update { state ->
                    val updatedThumbnails = state.poseThumbnails + (poseId to outline)
                    if (state.selectedPoseId == poseId) {
                        state.copy(
                            poseThumbnails = updatedThumbnails,
                            selectedPoseOutline = outline
                        )
                    } else {
                        state.copy(poseThumbnails = updatedThumbnails)
                    }
                }
            }
        }
    }

    private fun preloadPoseOutlines(templates: List<PoseTemplate>, priorityPoseId: String?) {
        posePreloadJob?.cancel()
        posePreloadJob = viewModelScope.launch {
            val orderedIds = buildList {
                if (priorityPoseId != null && templates.any { it.id == priorityPoseId }) {
                    add(priorityPoseId)
                }
                for (template in templates) {
                    if (template.id != priorityPoseId) {
                        add(template.id)
                    }
                }
            }
            val existing = _uiState.value.poseThumbnails
            for (poseId in orderedIds) {
                if (poseId in existing && _uiState.value.selectedPoseId != poseId) continue
                val outline = existing[poseId]
                    ?: runCatching { poseTemplateRepository.loadOutline(poseId) }.getOrNull()
                    ?: continue
                _uiState.update { state ->
                    val updatedThumbnails = state.poseThumbnails + (poseId to outline)
                    if (state.selectedPoseId == poseId) {
                        state.copy(
                            poseThumbnails = updatedThumbnails,
                            selectedPoseOutline = outline
                        )
                    } else {
                        state.copy(poseThumbnails = updatedThumbnails)
                    }
                }
            }
        }
    }

    private fun showToast(
        message: String,
        @DrawableRes iconRes: Int? = null,
        isProblem: Boolean = false
    ) {
        toastDismissJob?.cancel()
        _uiState.update { state ->
            state.copy(
                toast = CameraToast(
                    message = message,
                    iconRes = iconRes,
                    isProblem = isProblem
                )
            )
        }
        toastDismissJob = viewModelScope.launch {
            delay(TOAST_AUTO_CLEAR_MS)
            _uiState.update { state ->
                state.copy(toast = null)
            }
        }
    }

    private fun dismissToast() {
        toastDismissJob?.cancel()
        _uiState.update { it.copy(toast = null) }
    }

    private fun resolveActivePack(packs: List<FilterPack>, preferredId: String): FilterPack? {
        if (packs.isEmpty()) return null
        return packs.firstOrNull { it.id == preferredId }
            ?: packs.firstOrNull { it.id == DEFAULT_FILTER_PACK_ID }
            ?: packs.first()
    }

    private fun orderPoseTemplates(
        templates: List<PoseTemplate>,
        topPoseIds: List<String>
    ): List<PoseTemplate> {
        if (templates.isEmpty() || topPoseIds.isEmpty()) return templates
        val templatesById = templates.associateBy { it.id }
        val prioritized = topPoseIds.distinct().mapNotNull { templatesById[it] }
        if (prioritized.isEmpty()) return templates
        val prioritizedIds = prioritized.mapTo(HashSet()) { it.id }
        val remaining = templates.filter { it.id !in prioritizedIds }
        return prioritized + remaining
    }

    private fun resolvePoseAnchor(
        selectedPoseId: String?,
        output: DirectorFrameOutput?
    ): NormalizedAnchor = if (selectedPoseId != null && output != null) {
        output.anchor
    } else {
        NormalizedAnchor()
    }

    private fun resolveIsPoseMatched(
        selectedPoseId: String?,
        output: DirectorFrameOutput?
    ): Boolean = selectedPoseId != null &&
        output != null &&
        output.poseMatchScore >= POSE_MATCH_THRESHOLD

    private fun resolveIsPoseMirrored(
        selectedPoseId: String?,
        output: DirectorFrameOutput?
    ): Boolean {
        if (selectedPoseId == null || output == null) return false
        return VerticalPropAnalyzer.shouldMirrorPoseForProp(
            poseId = selectedPoseId,
            propCx = output.verticalPropCx,
            anchorCx = output.anchor.cx
        )
    }

    private fun PoseCategory?.toSubjectGroupCode(): Int? = when (this) {
        PoseCategory.HER -> 0
        PoseCategory.HIM -> 1
        PoseCategory.DUO -> 2
        PoseCategory.CREW -> 3
        null -> null
    }

    private fun FilterParams.toLutRenderParams(): LutRenderParams = LutRenderParams(
        lutIntensity = lutIntensity,
        skinProtect = skinProtect,
        halation = halation,
        grain = grain,
        vignette = vignette
    )

    companion object {
        const val KEY_BOTTOM_MODE = "camera_bottom_mode"
        const val KEY_SELECTED_POSE_CATEGORY = "camera_selected_pose_category"
        const val KEY_SELECTED_POSE_ID = "camera_selected_pose_id"
        const val KEY_SELECTED_PACK_ID = "camera_selected_pack_id"
        const val KEY_LENS_FACING = "camera_lens_facing"
        const val KEY_FLASH_MODE = "camera_flash_mode"
        const val KEY_EV_VALUE = "camera_ev_value"
        const val KEY_ZOOM_PRESET = "camera_zoom_preset"
        const val KEY_AUTO_SHUTTER_MODE = "camera_auto_shutter_mode"
        const val KEY_IS_THEME_STUDIO_OPEN = "camera_is_theme_studio_open"
        const val KEY_AI_AUTO_DIRECTOR = "camera_ai_auto_director"
        const val KEY_POLAROID_STYLE = "camera_polaroid_style"
        const val KEY_POLAROID_DATE_STAMP = "camera_polaroid_date_stamp"

        const val TOAST_PHOTO_SAVED = "Đã lưu ảnh"
        const val TOAST_POLAROID_SAVED = "Đã lưu ảnh gốc & khung Polaroid"
        const val TOAST_PARTNER_LOCK_ON = "Đã khóa góc & dáng để giao máy chụp hộ"
        const val TOAST_PARTNER_LOCK_OFF = "Đã mở khóa góc giao máy"
        const val TOAST_AI_AUTO_ON = "Đã bật AI tự điền dáng & góc máy theo cảnh"
        const val TOAST_AI_AUTO_OFF = "Đã tắt AI tự căn (chỉnh tay)"
        const val ERROR_OPEN_CAMERA = "Không mở được camera – thử lại"
        const val ERROR_SAVE_PHOTO = "Chưa lưu được ảnh – thử lại"
        const val TOAST_AUTO_CLEAR_MS = 3_000L

        private const val AUTO_POSE_CONFIRM_FRAMES = 2
        private const val AUTO_POSE_SWITCH_COOLDOWN_MS = 320L
        private const val AUTO_ZOOM_SCENE_CUT_COOLDOWN_MS = 220L
        private const val AUTO_ZOOM_COOLDOWN_MS = 620L
        private const val AUTO_FILTER_COOLDOWN_MS = 1_400L
        private const val AUTO_EV_COOLDOWN_MS = 650L
        private const val AUTO_FILTER_MIN_SCORE = 0.38f

        private const val FILTER_SAMPLE_ASSET_PATH = "samples/filter_sample.jpg"
        private const val EV_SYNC_EPSILON = 0.05f
        private const val CAMERA_CLOSED_SUBSTRING = "Camera is closed"
        private const val OPERATION_CANCELED_SUBSTRING = "OperationCanceledException"

        /**
         * Creates a [ViewModelProvider.Factory] wired to [TigrisContainer] with [SavedStateHandle].
         */
        fun provideFactory(container: TigrisContainer): ViewModelProvider.Factory =
            viewModelFactory {
                initializer {
                    val savedStateHandle = createSavedStateHandle()
                    val appContext = container.applicationContext
                    CameraViewModel(
                        savedStateHandle = savedStateHandle,
                        filterRepository = container.filterRepository,
                        poseTemplateRepository = container.poseTemplateRepository,
                        themeRepository = container.atelierThemeRepository,
                        cameraController = container.createCameraController(),
                        directorCoordinator = container.createDirectorCoordinator(),
                        deepSceneDirector = container.deepSceneDirector,
                        filterThumbnailRenderer = container.filterThumbnailRenderer,
                        sampleBitmapLoader = {
                            withContext(Dispatchers.IO) {
                                runCatching {
                                    appContext.assets.open(FILTER_SAMPLE_ASSET_PATH)
                                        .use(BitmapFactory::decodeStream)
                                }.getOrNull()
                            }
                        },
                        defaultAiAutoDirectorEnabled = true
                    )
                }
            }

        internal fun isBenignCameraError(error: Throwable?): Boolean {
            var current: Throwable? = error
            val visited = HashSet<Throwable>()
            while (current != null && visited.add(current)) {
                if (current is CameraControl.OperationCanceledException ||
                    current is CancellationException ||
                    isBenignCameraErrorMessage(current.message)
                ) {
                    return true
                }
                current = current.cause
            }
            return false
        }

        internal fun isBenignCameraErrorMessage(message: String?): Boolean {
            if (message.isNullOrBlank()) return false
            return message.contains(CAMERA_CLOSED_SUBSTRING, ignoreCase = true) ||
                message.contains(OPERATION_CANCELED_SUBSTRING, ignoreCase = true)
        }

        private inline fun <reified T : Enum<T>> parseEnumOrDefault(
            rawValue: String?,
            defaultValue: T
        ): T {
            if (rawValue.isNullOrBlank()) return defaultValue
            return enumValues<T>().firstOrNull { it.name == rawValue } ?: defaultValue
        }
    }
}
