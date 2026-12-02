package com.loctandev.tigriscam.ui.themestudio

import com.loctandev.tigriscam.feature.themestudio.ThemeStudioIntent
import com.loctandev.tigriscam.feature.themestudio.ThemeStudioViewModel
import com.loctandev.tigriscam.ui.theme.AtelierAccent
import com.loctandev.tigriscam.ui.theme.AtelierSurfaceStyle
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig
import com.loctandev.tigriscam.ui.theme.AtelierThemeRepository
import com.loctandev.tigriscam.ui.theme.GridOverlayStyle
import com.loctandev.tigriscam.ui.theme.MAX_CUSTOM_HUE
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Before
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class ThemeStudioViewModelTest {

    private val testDispatcher = UnconfinedTestDispatcher()
    private lateinit var repository: FakeAtelierThemeRepository
    private lateinit var viewModel: ThemeStudioViewModel

    @Before
    fun setUp() {
        Dispatchers.setMain(testDispatcher)
        repository = FakeAtelierThemeRepository()
        viewModel = ThemeStudioViewModel(repository)
    }

    @After
    fun tearDown() {
        Dispatchers.resetMain()
    }

    @Test
    fun selectAccent_customHue_updatesStateAndPersists() {
        viewModel.handleIntent(ThemeStudioIntent.SelectAccent(AtelierAccent.CUSTOM_HUE))

        assertEquals(AtelierAccent.CUSTOM_HUE, viewModel.uiState.value.config.accent)
        assertEquals(AtelierAccent.CUSTOM_HUE, repository.state.value.accent)
    }

    @Test
    fun changeCustomHue_outOfRange_clampsAndSelectsCustomHue() {
        viewModel.handleIntent(ThemeStudioIntent.ChangeCustomHue(480f))

        assertEquals(AtelierAccent.CUSTOM_HUE, viewModel.uiState.value.config.accent)
        assertEquals(MAX_CUSTOM_HUE, viewModel.uiState.value.config.customHue, 0.001f)
        assertEquals(MAX_CUSTOM_HUE, repository.state.value.customHue, 0.001f)
    }

    @Test
    fun selectGridOverlay_none_updatesStateAndPersists() {
        viewModel.handleIntent(ThemeStudioIntent.SelectGridOverlay(GridOverlayStyle.NONE))

        assertEquals(GridOverlayStyle.NONE, viewModel.uiState.value.config.gridOverlayStyle)
        assertEquals(GridOverlayStyle.NONE, repository.state.value.gridOverlayStyle)
    }

    @Test
    fun toggleHaptics_disabled_updatesStateAndPersists() {
        viewModel.handleIntent(ThemeStudioIntent.ToggleHaptics(false))

        assertFalse(viewModel.uiState.value.config.hapticsEnabled)
        assertFalse(repository.state.value.hapticsEnabled)
    }

    @Test
    fun resetToDefault_afterCustomizations_restoresDefaultConfig() {
        viewModel.handleIntent(ThemeStudioIntent.SelectAccent(AtelierAccent.JADE_EMERALD))
        viewModel.handleIntent(ThemeStudioIntent.SelectGridOverlay(GridOverlayStyle.CROSSHAIR))
        viewModel.handleIntent(ThemeStudioIntent.ToggleHaptics(false))

        viewModel.handleIntent(ThemeStudioIntent.ResetToDefault)

        assertEquals(AtelierThemeConfig(), viewModel.uiState.value.config)
        assertEquals(AtelierThemeConfig(), repository.state.value)
    }

    private class FakeAtelierThemeRepository : AtelierThemeRepository {
        val state = MutableStateFlow(AtelierThemeConfig())
        override val themeConfig: Flow<AtelierThemeConfig> = state

        override suspend fun updateAccent(accent: AtelierAccent) {
            state.update { it.copy(accent = accent) }
        }

        override suspend fun updateCustomHue(hue: Float) {
            state.update { it.copy(customHue = hue) }
        }

        override suspend fun updateGridOverlayStyle(style: GridOverlayStyle) {
            state.update { it.copy(gridOverlayStyle = style) }
        }

        override suspend fun updateSurfaceStyle(style: AtelierSurfaceStyle) {
            state.update { it.copy(surfaceStyle = style) }
        }

        override suspend fun updateHapticsEnabled(enabled: Boolean) {
            state.update { it.copy(hapticsEnabled = enabled) }
        }

        override suspend fun updateConfig(config: AtelierThemeConfig) {
            state.value = config
        }

        override suspend fun resetToDefault() {
            state.value = AtelierThemeConfig()
        }
    }
}
