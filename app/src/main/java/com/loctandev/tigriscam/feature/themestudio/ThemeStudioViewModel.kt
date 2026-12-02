package com.loctandev.tigriscam.feature.themestudio

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.loctandev.tigriscam.ui.component.snapEvToDetent
import com.loctandev.tigriscam.ui.theme.AtelierAccent
import com.loctandev.tigriscam.ui.theme.AtelierThemeRepository
import com.loctandev.tigriscam.ui.theme.MAX_CUSTOM_HUE
import com.loctandev.tigriscam.ui.theme.MIN_CUSTOM_HUE
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/**
 * MVI ViewModel managing Custom Atelier Theme Studio state and DataStore persistence.
 */
class ThemeStudioViewModel(private val repository: AtelierThemeRepository) : ViewModel() {

    private val _uiState = MutableStateFlow(ThemeStudioUiState())
    val uiState: StateFlow<ThemeStudioUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            repository.themeConfig.collect { persistedConfig ->
                _uiState.update { current ->
                    current.copy(
                        isLoading = false,
                        config = persistedConfig
                    )
                }
            }
        }
    }

    /**
     * Processes a [ThemeStudioIntent] and persists theme configuration changes when needed.
     */
    fun handleIntent(intent: ThemeStudioIntent) {
        when (intent) {
            is ThemeStudioIntent.SelectAccent -> {
                _uiState.update { state ->
                    state.copy(config = state.config.copy(accent = intent.accent))
                }
                viewModelScope.launch {
                    repository.updateAccent(intent.accent)
                }
            }

            is ThemeStudioIntent.ChangeCustomHue -> {
                val clampedHue = intent.hue.coerceIn(MIN_CUSTOM_HUE, MAX_CUSTOM_HUE)
                val updatedConfig = _uiState.value.config.copy(
                    accent = AtelierAccent.CUSTOM_HUE,
                    customHue = clampedHue
                )
                _uiState.update { state ->
                    state.copy(config = updatedConfig)
                }
                viewModelScope.launch {
                    repository.updateConfig(updatedConfig)
                }
            }

            is ThemeStudioIntent.SelectGridOverlay -> {
                _uiState.update { state ->
                    state.copy(config = state.config.copy(gridOverlayStyle = intent.style))
                }
                viewModelScope.launch {
                    repository.updateGridOverlayStyle(intent.style)
                }
            }

            is ThemeStudioIntent.SelectSurfaceStyle -> {
                _uiState.update { state ->
                    state.copy(config = state.config.copy(surfaceStyle = intent.style))
                }
                viewModelScope.launch {
                    repository.updateSurfaceStyle(intent.style)
                }
            }

            is ThemeStudioIntent.ToggleHaptics -> {
                _uiState.update { state ->
                    state.copy(config = state.config.copy(hapticsEnabled = intent.enabled))
                }
                viewModelScope.launch {
                    repository.updateHapticsEnabled(intent.enabled)
                }
            }

            is ThemeStudioIntent.ChangePreviewEv -> {
                _uiState.update { state ->
                    state.copy(previewEv = snapEvToDetent(intent.ev))
                }
            }

            is ThemeStudioIntent.SelectPreviewFilter -> {
                _uiState.update { state ->
                    state.copy(previewFilterName = intent.filterName)
                }
            }

            ThemeStudioIntent.ToggleTargetLockPreview -> {
                _uiState.update { state ->
                    state.copy(isTargetLocked = !state.isTargetLocked)
                }
            }

            ThemeStudioIntent.ResetToDefault -> {
                viewModelScope.launch {
                    repository.resetToDefault()
                }
                _uiState.update { state ->
                    state.copy(previewEv = 0f, isTargetLocked = true)
                }
            }
        }
    }

    companion object {
        /**
         * Creates a [ViewModelProvider.Factory] backed by [repository].
         */
        fun provideFactory(repository: AtelierThemeRepository): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    require(modelClass.isAssignableFrom(ThemeStudioViewModel::class.java)) {
                        "Unknown ViewModel class: ${modelClass.name}"
                    }
                    return ThemeStudioViewModel(repository) as T
                }
            }
    }
}
