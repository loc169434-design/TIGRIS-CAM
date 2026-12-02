package com.loctandev.tigriscam.ui.theme

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.mutablePreferencesOf
import java.io.File
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class DefaultAtelierThemeRepositoryTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun mapPreferencesToConfig_emptyPreferences_returnsDefaultBlackTigerConfig() {
        val config = DefaultAtelierThemeRepository.mapPreferencesToConfig(emptyPreferences())

        assertEquals(AtelierAccent.BLACK_TIGER_GOLD, config.accent)
        assertEquals(DEFAULT_CUSTOM_HUE, config.customHue, 0.001f)
        assertEquals(GridOverlayStyle.RULE_OF_THIRDS, config.gridOverlayStyle)
        assertEquals(AtelierSurfaceStyle.OBSIDIAN_INK, config.surfaceStyle)
        assertTrue(config.hapticsEnabled)
    }

    @Test
    fun mapPreferencesToConfig_invalidEnumValues_fallsBackToDefaults() {
        val prefs = mutablePreferencesOf(
            DefaultAtelierThemeRepository.KEY_ACCENT to "NEON_PURPLE_SLOP",
            DefaultAtelierThemeRepository.KEY_GRID_OVERLAY_STYLE to "INVALID_GRID",
            DefaultAtelierThemeRepository.KEY_SURFACE_STYLE to "FROSTED_GLASS"
        )

        val config = DefaultAtelierThemeRepository.mapPreferencesToConfig(prefs)

        assertEquals(AtelierAccent.BLACK_TIGER_GOLD, config.accent)
        assertEquals(GridOverlayStyle.RULE_OF_THIRDS, config.gridOverlayStyle)
        assertEquals(AtelierSurfaceStyle.OBSIDIAN_INK, config.surfaceStyle)
    }

    @Test
    fun mapPreferencesToConfig_outOfRangeHue_clampsBetweenZeroAnd360() {
        val negativePrefs = mutablePreferencesOf(
            DefaultAtelierThemeRepository.KEY_CUSTOM_HUE to -25f
        )
        val excessivePrefs = mutablePreferencesOf(
            DefaultAtelierThemeRepository.KEY_CUSTOM_HUE to 720f
        )

        val negativeConfig = DefaultAtelierThemeRepository.mapPreferencesToConfig(negativePrefs)
        val excessiveConfig = DefaultAtelierThemeRepository.mapPreferencesToConfig(excessivePrefs)

        assertEquals(MIN_CUSTOM_HUE, negativeConfig.customHue, 0.001f)
        assertEquals(MAX_CUSTOM_HUE, excessiveConfig.customHue, 0.001f)
    }

    @Test
    fun writeConfigToPreferences_validConfig_roundTripsAllFields() {
        val expected = AtelierThemeConfig(
            accent = AtelierAccent.JADE_EMERALD,
            customHue = 152f,
            gridOverlayStyle = GridOverlayStyle.GOLDEN_RATIO,
            surfaceStyle = AtelierSurfaceStyle.TITANIUM_SLATE,
            hapticsEnabled = false
        )
        val prefs = mutablePreferencesOf()

        DefaultAtelierThemeRepository.writeConfigToPreferences(prefs, expected)
        val mapped = DefaultAtelierThemeRepository.mapPreferencesToConfig(prefs)

        assertEquals(expected, mapped)
    }

    @Test
    fun updateAccent_persistedInDataStore_emitsUpdatedConfig() = runTest {
        val dataStore = PreferenceDataStoreFactory.create(
            scope = backgroundScope,
            produceFile = { File(tempFolder.root, "accent_test.preferences_pb") }
        )
        val repository = DefaultAtelierThemeRepository(dataStore)

        repository.updateAccent(AtelierAccent.CINNABAR_RED)
        val config = repository.themeConfig.first()

        assertEquals(AtelierAccent.CINNABAR_RED, config.accent)
    }

    @Test
    fun updateCustomHue_outOfRangeValue_clampsAndPersists() = runTest {
        val dataStore = PreferenceDataStoreFactory.create(
            scope = backgroundScope,
            produceFile = { File(tempFolder.root, "hue_test.preferences_pb") }
        )
        val repository = DefaultAtelierThemeRepository(dataStore)

        repository.updateCustomHue(480f)
        val config = repository.themeConfig.first()

        assertEquals(MAX_CUSTOM_HUE, config.customHue, 0.001f)
    }

    @Test
    fun updateGridOverlayStyle_persistedInDataStore_emitsUpdatedStyle() = runTest {
        val dataStore = PreferenceDataStoreFactory.create(
            scope = backgroundScope,
            produceFile = { File(tempFolder.root, "grid_test.preferences_pb") }
        )
        val repository = DefaultAtelierThemeRepository(dataStore)

        repository.updateGridOverlayStyle(GridOverlayStyle.CROSSHAIR)
        val config = repository.themeConfig.first()

        assertEquals(GridOverlayStyle.CROSSHAIR, config.gridOverlayStyle)
    }

    @Test
    fun resetToDefault_afterCustomization_restoresBlackTigerDefaults() = runTest {
        val dataStore = PreferenceDataStoreFactory.create(
            scope = backgroundScope,
            produceFile = { File(tempFolder.root, "reset_test.preferences_pb") }
        )
        val repository = DefaultAtelierThemeRepository(dataStore)

        repository.updateConfig(
            AtelierThemeConfig(
                accent = AtelierAccent.CUSTOM_HUE,
                customHue = 210f,
                gridOverlayStyle = GridOverlayStyle.NONE,
                surfaceStyle = AtelierSurfaceStyle.CARBON_MATTE,
                hapticsEnabled = false
            )
        )
        assertFalse(repository.themeConfig.first().hapticsEnabled)

        repository.resetToDefault()
        val resetConfig = repository.themeConfig.first()

        assertEquals(AtelierThemeConfig(), resetConfig)
    }
}
