package com.loctandev.tigriscam.ui.theme

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.MutablePreferences
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import java.io.IOException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map

private const val ATELIER_THEME_DATASTORE_NAME = "atelier_theme_preferences"

private val Context.atelierThemeDataStore: DataStore<Preferences> by preferencesDataStore(
    name = ATELIER_THEME_DATASTORE_NAME
)

/**
 * Jetpack DataStore Preferences implementation of [AtelierThemeRepository].
 */
class DefaultAtelierThemeRepository internal constructor(
    private val dataStore: DataStore<Preferences>
) : AtelierThemeRepository {

    constructor(context: Context) : this(context.applicationContext.atelierThemeDataStore)

    override val themeConfig: Flow<AtelierThemeConfig> = dataStore.data
        .catch { exception ->
            if (exception is IOException) {
                emit(emptyPreferences())
            } else {
                throw exception
            }
        }
        .map(::mapPreferencesToConfig)

    override suspend fun updateAccent(accent: AtelierAccent) {
        dataStore.edit { prefs ->
            prefs[KEY_ACCENT] = accent.name
        }
    }

    override suspend fun updateCustomHue(hue: Float) {
        dataStore.edit { prefs ->
            prefs[KEY_CUSTOM_HUE] = hue.coerceIn(MIN_CUSTOM_HUE, MAX_CUSTOM_HUE)
        }
    }

    override suspend fun updateGridOverlayStyle(style: GridOverlayStyle) {
        dataStore.edit { prefs ->
            prefs[KEY_GRID_OVERLAY_STYLE] = style.name
        }
    }

    override suspend fun updateSurfaceStyle(style: AtelierSurfaceStyle) {
        dataStore.edit { prefs ->
            prefs[KEY_SURFACE_STYLE] = style.name
        }
    }

    override suspend fun updateHapticsEnabled(enabled: Boolean) {
        dataStore.edit { prefs ->
            prefs[KEY_HAPTICS_ENABLED] = enabled
        }
    }

    override suspend fun updateConfig(config: AtelierThemeConfig) {
        dataStore.edit { prefs ->
            writeConfigToPreferences(prefs, config)
        }
    }

    override suspend fun resetToDefault() {
        updateConfig(AtelierThemeConfig())
    }

    companion object {
        val KEY_ACCENT = stringPreferencesKey("atelier_accent")
        val KEY_CUSTOM_HUE = floatPreferencesKey("atelier_custom_hue")
        val KEY_GRID_OVERLAY_STYLE = stringPreferencesKey("atelier_grid_overlay_style")
        val KEY_SURFACE_STYLE = stringPreferencesKey("atelier_surface_style")
        val KEY_HAPTICS_ENABLED = booleanPreferencesKey("atelier_haptics_enabled")

        /**
         * Maps raw DataStore [Preferences] to a safe [AtelierThemeConfig], falling back to defaults
         * when keys are absent or contain unrecognized enum values.
         */
        fun mapPreferencesToConfig(prefs: Preferences): AtelierThemeConfig {
            val defaultConfig = AtelierThemeConfig()
            val accent = parseEnumOrDefault(prefs[KEY_ACCENT], defaultConfig.accent)
            val customHue = (prefs[KEY_CUSTOM_HUE] ?: defaultConfig.customHue)
                .coerceIn(MIN_CUSTOM_HUE, MAX_CUSTOM_HUE)
            val gridStyle = parseEnumOrDefault(
                prefs[KEY_GRID_OVERLAY_STYLE],
                defaultConfig.gridOverlayStyle
            )
            val surfaceStyle = parseEnumOrDefault(
                prefs[KEY_SURFACE_STYLE],
                defaultConfig.surfaceStyle
            )
            val hapticsEnabled = prefs[KEY_HAPTICS_ENABLED] ?: defaultConfig.hapticsEnabled
            return AtelierThemeConfig(
                accent = accent,
                customHue = customHue,
                gridOverlayStyle = gridStyle,
                surfaceStyle = surfaceStyle,
                hapticsEnabled = hapticsEnabled
            )
        }

        /**
         * Serializes [config] into [prefs] with normalized hue clamping.
         */
        fun writeConfigToPreferences(prefs: MutablePreferences, config: AtelierThemeConfig) {
            prefs[KEY_ACCENT] = config.accent.name
            prefs[KEY_CUSTOM_HUE] = config.customHue.coerceIn(MIN_CUSTOM_HUE, MAX_CUSTOM_HUE)
            prefs[KEY_GRID_OVERLAY_STYLE] = config.gridOverlayStyle.name
            prefs[KEY_SURFACE_STYLE] = config.surfaceStyle.name
            prefs[KEY_HAPTICS_ENABLED] = config.hapticsEnabled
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
