package com.loctandev.tigriscam

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.PredictiveBackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.graphicsLayer
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.loctandev.tigriscam.debug.DebugEmulatorSceneHarness
import com.loctandev.tigriscam.feature.camera.CameraIntent
import com.loctandev.tigriscam.feature.camera.CameraScreen
import com.loctandev.tigriscam.feature.camera.CameraViewModel
import com.loctandev.tigriscam.feature.themestudio.ThemeStudioScreen
import com.loctandev.tigriscam.feature.themestudio.ThemeStudioViewModel
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig
import com.loctandev.tigriscam.ui.theme.TIGRISCAMTheme
import kotlinx.coroutines.CancellationException

class MainActivity : ComponentActivity() {
    private val container by lazy {
        (application as TigrisApplication).container
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT)
        )
        setContent {
            val themeConfig by container.atelierThemeRepository.themeConfig
                .collectAsStateWithLifecycle(initialValue = AtelierThemeConfig())

            val cameraViewModel: CameraViewModel = viewModel(
                factory = CameraViewModel.provideFactory(container)
            )
            if (BuildConfig.DEBUG) {
                DisposableEffect(cameraViewModel) {
                    val receiver = DebugEmulatorSceneHarness.registerDebugReceiver(
                        context = this@MainActivity,
                        onDispatchIntent = cameraViewModel::handleIntent
                    )
                    onDispose {
                        if (receiver != null) {
                            runCatching { unregisterReceiver(receiver) }
                        }
                        DebugEmulatorSceneHarness.clear()
                    }
                }
            }
            val cameraUiState by cameraViewModel.uiState.collectAsStateWithLifecycle()
            var backProgress by remember { mutableFloatStateOf(0f) }

            TIGRISCAMTheme(themeConfig = themeConfig) {
                BackHandler(
                    enabled =
                        cameraUiState.isQuickReviewOpen && !cameraUiState.isThemeStudioOpen
                ) {
                    cameraViewModel.handleIntent(CameraIntent.CloseQuickReview)
                }

                BackHandler(
                    enabled =
                        cameraUiState.isAiDebugOpen &&
                            !cameraUiState.isQuickReviewOpen &&
                            !cameraUiState.isThemeStudioOpen
                ) {
                    cameraViewModel.handleIntent(CameraIntent.CloseAiDebug)
                }

                PredictiveBackHandler(enabled = cameraUiState.isThemeStudioOpen) { progress ->
                    try {
                        progress.collect { backEvent ->
                            backProgress = backEvent.progress
                        }
                        backProgress = 0f
                        cameraViewModel.handleIntent(CameraIntent.CloseThemeStudio)
                    } catch (_: CancellationException) {
                        backProgress = 0f
                    }
                }

                if (cameraUiState.isThemeStudioOpen) {
                    val themeStudioViewModel: ThemeStudioViewModel = viewModel(
                        factory = ThemeStudioViewModel.provideFactory(
                            container.atelierThemeRepository
                        )
                    )
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .graphicsLayer {
                                val scale = 1f - backProgress * PREDICTIVE_BACK_SCALE_DELTA
                                scaleX = scale
                                scaleY = scale
                                alpha = 1f - backProgress * PREDICTIVE_BACK_ALPHA_DELTA
                            }
                    ) {
                        ThemeStudioScreen(
                            viewModel = themeStudioViewModel,
                            onNavigateBack = {
                                backProgress = 0f
                                cameraViewModel.handleIntent(CameraIntent.CloseThemeStudio)
                            },
                            modifier = Modifier.fillMaxSize()
                        )
                    }
                } else {
                    CameraScreen(
                        uiState = cameraUiState,
                        cameraController = cameraViewModel.cameraController,
                        onIntent = cameraViewModel::handleIntent,
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }
        }
    }

    companion object {
        private const val PREDICTIVE_BACK_SCALE_DELTA = 0.06f
        private const val PREDICTIVE_BACK_ALPHA_DELTA = 0.20f
    }
}
