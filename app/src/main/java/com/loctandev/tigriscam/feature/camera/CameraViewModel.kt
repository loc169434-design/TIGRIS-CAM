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
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.ai.AutoShutterStatus
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ai.NormalizedAnchor
import com.loctandev.tigriscam.camera.CameraControlState
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraLensFacing
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.data.filter.FilterPack
import com.loctandev.tigriscam.data.filter.FilterParams
import com.loctandev.tigriscam.data.filter.FilterRepository
import com.loctandev.tigriscam.data.filter.FilterThumbnailRenderer
import com.loctandev.tigriscam.data.pose.PoseTemplate
import com.loctandev.tigriscam.data.pose.PoseTemplateRepository
import com.loctandev.tigriscam.di.TigrisContainer
import com.loctandev.tigriscam.gl.LutRenderParams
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
    private val filterThumbnailRenderer: FilterThumbnailRenderer = FilterThumbnailRenderer(),
    private val sampleBitmapLoader: suspend () -> Bitmap? = { null },
    private val bitmapToImageBitmap: (Bitmap) -> ImageBitmap = { it.asImageBitmap() },
    private val computeDispatcher: CoroutineDispatcher = Dispatchers.Default
) : ViewModel() {

    private val initialBottomMode: CameraBottomMode = parseEnumOrDefault(
        savedStateHandle.get<String>(KEY_BOTTOM_MODE),
        CameraBottomMode.POSE
    )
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

    private val _uiState = MutableStateFlow(
        CameraUiState(
            bottomMode = initialBottomMode,
            selectedPoseId = initialPoseId,
            selectedPackId = initialPackId,
            lensFacing = initialLensFacing,
            flashMode = initialFlashMode,
            evValue = initialEvValue,
            zoomPreset = initialZoomPreset,
            zoomRatio = initialZoomPreset.ratio,
            autoShutterMode = initialAutoShutterMode,
            autoShutterStatus = AutoShutterStatus(mode = initialAutoShutterMode),
            isThemeStudioOpen = initialThemeStudioOpen
        )
    )
    val uiState: StateFlow<CameraUiState> = _uiState.asStateFlow()

    private var lutLoadJob: Job? = null
    private var poseLoadJob: Job? = null
    private var posePreloadJob: Job? = null
    private var thumbnailPreloadJob: Job? = null
    private var toastDismissJob: Job? = null
    private var lastAppliedPackId: String? = null
    private var lastAppliedParams: FilterParams? = null
    private var wasCameraReady: Boolean = false
    private var wasAutoShutterTriggerFired: Boolean = false
    private var lastObservedControllerError: String? = null
    private var cachedSampleBitmap: Bitmap? = null
    private var hasAttemptedSampleLoad: Boolean = false

    init {
        cameraController.setLensFacing(initialLensFacing)
        cameraController.setFlashMode(initialFlashMode)
        directorCoordinator.setAutoShutterMode(initialAutoShutterMode)
        directorCoordinator.setSelectedPoseId(initialPoseId)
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

            is CameraIntent.SelectFilter -> selectFilter(intent.packId)

            CameraIntent.OpenThemeStudio -> setThemeStudioOpen(isOpen = true)

            CameraIntent.CloseThemeStudio -> setThemeStudioOpen(isOpen = false)

            CameraIntent.OpenAiDebug -> setAiDebugOpen(isOpen = true)

            CameraIntent.CloseAiDebug -> setAiDebugOpen(isOpen = false)

            is CameraIntent.AnalyzeCameraFrame -> analyzeCameraFrame(
                bitmap224 = intent.bitmap224,
                timestampMs = intent.timestampMs
            )

            is CameraIntent.UpdateSensorAngles -> {
                val level = intent.isAvailable &&
                    abs(intent.rollDegrees) <= LEVEL_LOCK_THRESHOLD_DEGREES
                _uiState.update { state ->
                    state.copy(
                        pitchDegrees = intent.pitchDegrees,
                        rollDegrees = intent.rollDegrees,
                        isLevel = level,
                        isSensorAvailable = intent.isAvailable
                    )
                }
            }

            is CameraIntent.UpdateFoldPosture -> {
                _uiState.update { state ->
                    state.copy(foldPosture = intent.posture)
                }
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
                        isPoseMatched = resolveIsPoseMatched(validPoseId, state.directorOutput)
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

                _uiState.update { state ->
                    val effectiveAutoShutterStatus = if (
                        state.autoShutterMode != AutoShutterMode.OFF &&
                        output.autoShutterStatus.mode == AutoShutterMode.OFF
                    ) {
                        output.autoShutterStatus.copy(mode = state.autoShutterMode)
                    } else {
                        output.autoShutterStatus
                    }
                    state.copy(
                        directorOutput = output,
                        orderedPoseTemplates = orderPoseTemplates(
                            templates = state.poseTemplates,
                            topPoseIds = output.topPoseIds
                        ),
                        aiRecommendedPoseIds = output.topPoseIds.toSet(),
                        aiRecommendedFilterId = output.recommendedFilterId,
                        poseAnchor = resolvePoseAnchor(state.selectedPoseId, output),
                        isPoseMatched = resolveIsPoseMatched(state.selectedPoseId, output),
                        aiDeltaPitchDeg = output.deltaPitchDeg,
                        autoShutterStatus = effectiveAutoShutterStatus
                    )
                }

                if (shouldAutoCapture) {
                    capturePhoto()
                }
            }
        }
    }

    private fun CameraUiState.applyControlState(controlState: CameraControlState): CameraUiState =
        copy(
            lensFacing = controlState.lensFacing,
            flashMode = controlState.flashMode,
            zoomRatio = controlState.zoomRatio,
            minZoomRatio = controlState.minZoomRatio,
            maxZoomRatio = controlState.maxZoomRatio,
            isExposureSupported = controlState.isExposureSupported,
            isCameraReady = controlState.isCameraReady,
            isCapturing = controlState.isCapturing
        )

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
        if (_uiState.value.isCapturing) return
        viewModelScope.launch {
            val result = cameraController.capturePhoto()
            result.onSuccess { saved ->
                _uiState.update { state ->
                    state.copy(
                        lastSavedPhotoName = saved.displayName,
                        lastSavedPhotoUri = saved.uri.toString()
                    )
                }
                showToast(
                    message = TOAST_PHOTO_SAVED,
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

    private fun selectZoomPreset(preset: CameraZoomPreset) {
        savedStateHandle[KEY_ZOOM_PRESET] = preset.name
        _uiState.update { it.copy(zoomPreset = preset) }
        cameraController.selectZoomPreset(preset)
    }

    private fun setEv(ev: Float) {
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

    private fun selectPose(poseId: String?) {
        if (poseId == null) {
            poseLoadJob?.cancel()
            savedStateHandle[KEY_SELECTED_POSE_ID] = null
            directorCoordinator.setSelectedPoseId(null)
            _uiState.update { state ->
                state.copy(
                    selectedPoseId = null,
                    selectedPoseOutline = null,
                    poseAnchor = NormalizedAnchor(),
                    isPoseMatched = false
                )
            }
            return
        }

        val templates = _uiState.value.poseTemplates
        if (templates.isNotEmpty() && templates.none { it.id == poseId }) return

        savedStateHandle[KEY_SELECTED_POSE_ID] = poseId
        directorCoordinator.setSelectedPoseId(poseId)
        val cachedOutline = _uiState.value.poseThumbnails[poseId]
        _uiState.update { state ->
            state.copy(
                selectedPoseId = poseId,
                selectedPoseOutline = cachedOutline,
                poseAnchor = resolvePoseAnchor(poseId, state.directorOutput),
                isPoseMatched = resolveIsPoseMatched(poseId, state.directorOutput)
            )
        }

        if (cachedOutline == null) {
            poseLoadJob?.cancel()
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

    private fun selectFilter(packId: String) {
        val targetPack = _uiState.value.packs.firstOrNull { it.id == packId } ?: return
        savedStateHandle[KEY_SELECTED_PACK_ID] = targetPack.id
        _uiState.update { state ->
            state.copy(
                selectedPackId = targetPack.id,
                activePackDisplayName = targetPack.displayName
            )
        }
        applyFilterPack(targetPack)
    }

    private fun setThemeStudioOpen(isOpen: Boolean) {
        savedStateHandle[KEY_IS_THEME_STUDIO_OPEN] = isOpen
        _uiState.update { it.copy(isThemeStudioOpen = isOpen) }
    }

    private fun setAiDebugOpen(isOpen: Boolean) {
        _uiState.update { it.copy(isAiDebugOpen = isOpen) }
    }

    private fun analyzeCameraFrame(bitmap224: Bitmap, timestampMs: Long) {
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

    private fun FilterParams.toLutRenderParams(): LutRenderParams = LutRenderParams(
        lutIntensity = lutIntensity,
        skinProtect = skinProtect,
        halation = halation,
        grain = grain,
        vignette = vignette
    )

    companion object {
        const val KEY_BOTTOM_MODE = "camera_bottom_mode"
        const val KEY_SELECTED_POSE_ID = "camera_selected_pose_id"
        const val KEY_SELECTED_PACK_ID = "camera_selected_pack_id"
        const val KEY_LENS_FACING = "camera_lens_facing"
        const val KEY_FLASH_MODE = "camera_flash_mode"
        const val KEY_EV_VALUE = "camera_ev_value"
        const val KEY_ZOOM_PRESET = "camera_zoom_preset"
        const val KEY_AUTO_SHUTTER_MODE = "camera_auto_shutter_mode"
        const val KEY_IS_THEME_STUDIO_OPEN = "camera_is_theme_studio_open"

        const val TOAST_PHOTO_SAVED = "Đã lưu ảnh"
        const val ERROR_OPEN_CAMERA = "Không mở được camera – thử lại"
        const val ERROR_SAVE_PHOTO = "Chưa lưu được ảnh – thử lại"
        const val TOAST_AUTO_CLEAR_MS = 3_000L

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
                        filterThumbnailRenderer = container.filterThumbnailRenderer,
                        sampleBitmapLoader = {
                            withContext(Dispatchers.IO) {
                                runCatching {
                                    appContext.assets.open(FILTER_SAMPLE_ASSET_PATH)
                                        .use(BitmapFactory::decodeStream)
                                }.getOrNull()
                            }
                        }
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
