package com.loctandev.tigriscam.ui.theme

import kotlinx.coroutines.flow.Flow

/**
 * Persists and exposes the user's Custom Atelier Theme configuration.
 */
interface AtelierThemeRepository {
    val themeConfig: Flow<AtelierThemeConfig>

    suspend fun updateAccent(accent: AtelierAccent)

    suspend fun updateCustomHue(hue: Float)

    suspend fun updateGridOverlayStyle(style: GridOverlayStyle)

    suspend fun updateSurfaceStyle(style: AtelierSurfaceStyle)

    suspend fun updateHapticsEnabled(enabled: Boolean)

    suspend fun updateConfig(config: AtelierThemeConfig)

    suspend fun resetToDefault()
}
