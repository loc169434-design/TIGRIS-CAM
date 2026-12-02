package com.loctandev.tigriscam.feature.camera

import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.createSavedStateHandle
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.loctandev.tigriscam.camera.CameraControlState
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraLensFacing
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.data.filter.FilterPack
import com.loctandev.tigriscam.data.filter.FilterParams
import com.loctandev.tigriscam.data.filter.FilterRepository
import com.loctandev.tigriscam.di.TigrisContainer
import com.loctandev.tigriscam.gl.LutRenderParams
import com.loctandev.tigriscam.ui.component.snapEvToDetent
import com.loctandev.tigriscam.ui.theme.AtelierThemeRepository
import kotlin.math.abs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/**
 * MVI ViewModel coordinating CameraX + GL 3D-LUT controller state, bundled/OTA filter packs,
 * Atelier theme config, rotation/fold state survival via [SavedStateHandle], and photo capture.
 */
class CameraViewModel(
    private val savedStateHandle: SavedStateHandle,
    private val filterRepository: FilterRepository,
    private val themeRepository: AtelierThemeRepository,
    val cameraController: TigrisCameraController
) : ViewModel() {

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
    private val initialThemeStudioOpen: Boolean =
        savedStateHandle.get<Boolean>(KEY_IS_THEME_STUDIO_OPEN) ?: false

    private val _uiState = MutableStateFlow(
        CameraUiState(
            selectedPackId = initialPackId,
            lensFacing = initialLensFacing,
            flashMode = initialFlashMode,
            evValue = initialEvValue,
            zoomPreset = initialZoomPreset,
            zoomRatio = initialZoomPreset.ratio,
            isThemeStudioOpen = initialThemeStudioOpen
        )
    )
    val uiState: StateFlow<CameraUiState> = _uiState.asStateFlow()

    private var lutLoadJob: Job? = null
    private var lastAppliedPackId: String? = null
    private var lastAppliedParams: FilterParams? = null
    private var wasCameraReady: Boolean = false

    init {
        cameraController.setLensFacing(initialLensFacing)
        cameraController.setFlashMode(initialFlashMode)
        observeFilterPacks()
        observeThemeConfig()
        observeCameraControlState()
    }

    /**
     * Dispatches a [CameraIntent] from the UI or device posture/sensor listeners.
     */
    fun handleIntent(intent: CameraIntent) {
        when (intent) {
            CameraIntent.CapturePhoto -> capturePhoto()

            CameraIntent.SwitchLens -> switchLens()

            CameraIntent.CycleFlash -> cycleFlash()

            is CameraIntent.SelectZoomPreset -> selectZoomPreset(intent.preset)

            is CameraIntent.SetEv -> setEv(intent.ev)

            is CameraIntent.SelectFilter -> selectFilter(intent.packId)

            CameraIntent.OpenThemeStudio -> setThemeStudioOpen(isOpen = true)

            CameraIntent.CloseThemeStudio -> setThemeStudioOpen(isOpen = false)

            is CameraIntent.UpdateSensorAngles -> {
                _uiState.update { state ->
                    state.copy(
                        pitchDegrees = intent.pitchDegrees,
                        rollDegrees = intent.rollDegrees,
                        isSensorAvailable = intent.isAvailable
                    )
                }
            }

            is CameraIntent.UpdateFoldPosture -> {
                _uiState.update { state ->
                    state.copy(foldPosture = intent.posture)
                }
            }

            CameraIntent.DismissError -> {
                _uiState.update { state ->
                    state.copy(errorMessage = null)
                }
            }
        }
    }

    override fun onCleared() {
        lutLoadJob?.cancel()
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
            }
        }
    }

    private fun observeThemeConfig() {
        viewModelScope.launch {
            themeRepository.themeConfig.collect { config ->
                _uiState.update { state ->
                    state.copy(themeConfig = config)
                }
            }
        }
    }

    private fun observeCameraControlState() {
        viewModelScope.launch {
            cameraController.controlState.collect { controlState ->
                val becameReady = !wasCameraReady && controlState.isCameraReady
                wasCameraReady = controlState.isCameraReady

                _uiState.update { state ->
                    state.applyControlState(controlState)
                }

                if (becameReady) {
                    syncRestoredHardwareControls()
                }
            }
        }
    }

    private fun CameraUiState.applyControlState(controlState: CameraControlState): CameraUiState {
        val updatedError = controlState.lastError ?: errorMessage
        return copy(
            lensFacing = controlState.lensFacing,
            flashMode = controlState.flashMode,
            zoomRatio = controlState.zoomRatio,
            minZoomRatio = controlState.minZoomRatio,
            maxZoomRatio = controlState.maxZoomRatio,
            isExposureSupported = controlState.isExposureSupported,
            isCameraReady = controlState.isCameraReady,
            isCapturing = controlState.isCapturing,
            errorMessage = updatedError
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
        if (_uiState.value.isCapturing) return
        viewModelScope.launch {
            val result = cameraController.capturePhoto()
            result.onSuccess { saved ->
                _uiState.update { state ->
                    state.copy(
                        lastSavedPhotoName = saved.displayName,
                        lastSavedPhotoUri = saved.uri.toString(),
                        errorMessage = null
                    )
                }
            }.onFailure { error ->
                _uiState.update { state ->
                    state.copy(
                        errorMessage = error.message ?: DEFAULT_CAPTURE_ERROR_MESSAGE
                    )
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
                _uiState.update { state ->
                    state.copy(
                        errorMessage = error.message ?: DEFAULT_LUT_LOAD_ERROR_MESSAGE
                    )
                }
            }
        }
    }

    private fun resolveActivePack(packs: List<FilterPack>, preferredId: String): FilterPack? {
        if (packs.isEmpty()) return null
        return packs.firstOrNull { it.id == preferredId }
            ?: packs.firstOrNull { it.id == DEFAULT_FILTER_PACK_ID }
            ?: packs.first()
    }

    private fun FilterParams.toLutRenderParams(): LutRenderParams = LutRenderParams(
        lutIntensity = lutIntensity,
        skinProtect = skinProtect,
        halation = halation,
        grain = grain,
        vignette = vignette
    )

    companion object {
        const val KEY_SELECTED_PACK_ID = "camera_selected_pack_id"
        const val KEY_LENS_FACING = "camera_lens_facing"
        const val KEY_FLASH_MODE = "camera_flash_mode"
        const val KEY_EV_VALUE = "camera_ev_value"
        const val KEY_ZOOM_PRESET = "camera_zoom_preset"
        const val KEY_IS_THEME_STUDIO_OPEN = "camera_is_theme_studio_open"

        private const val EV_SYNC_EPSILON = 0.05f
        private const val DEFAULT_CAPTURE_ERROR_MESSAGE = "Photo capture failed"
        private const val DEFAULT_LUT_LOAD_ERROR_MESSAGE = "Failed to load film filter LUT"

        /**
         * Creates a [ViewModelProvider.Factory] wired to [TigrisContainer] with [SavedStateHandle].
         */
        fun provideFactory(container: TigrisContainer): ViewModelProvider.Factory =
            viewModelFactory {
                initializer {
                    val savedStateHandle = createSavedStateHandle()
                    CameraViewModel(
                        savedStateHandle = savedStateHandle,
                        filterRepository = container.filterRepository,
                        themeRepository = container.atelierThemeRepository,
                        cameraController = container.createCameraController()
                    )
                }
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
