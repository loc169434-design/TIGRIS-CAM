package com.loctandev.tigriscam.feature.themestudio

import com.loctandev.tigriscam.ui.theme.AtelierAccent
import com.loctandev.tigriscam.ui.theme.AtelierSurfaceStyle
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig
import com.loctandev.tigriscam.ui.theme.GridOverlayStyle

const val DEFAULT_PREVIEW_FILTER = "TIGER GOLD 200"

/**
 * Immutable MVI UI state for the Custom Atelier Theme Studio screen.
 */
data class ThemeStudioUiState(
    val isLoading: Boolean = true,
    val config: AtelierThemeConfig = AtelierThemeConfig(),
    val previewEv: Float = 0f,
    val previewFilterName: String = DEFAULT_PREVIEW_FILTER,
    val isTargetLocked: Boolean = true
)

/**
 * User intents dispatched from [ThemeStudioScreen] to [ThemeStudioViewModel].
 */
sealed interface ThemeStudioIntent {
    data class SelectAccent(val accent: AtelierAccent) : ThemeStudioIntent
    data class ChangeCustomHue(val hue: Float) : ThemeStudioIntent
    data class SelectGridOverlay(val style: GridOverlayStyle) : ThemeStudioIntent
    data class SelectSurfaceStyle(val style: AtelierSurfaceStyle) : ThemeStudioIntent
    data class ToggleHaptics(val enabled: Boolean) : ThemeStudioIntent
    data class ChangePreviewEv(val ev: Float) : ThemeStudioIntent
    data class SelectPreviewFilter(val filterName: String) : ThemeStudioIntent
    data object ToggleTargetLockPreview : ThemeStudioIntent
    data object ResetToDefault : ThemeStudioIntent
}
