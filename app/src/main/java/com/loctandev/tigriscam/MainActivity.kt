package com.loctandev.tigriscam

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.loctandev.tigriscam.feature.camera.CameraIntent
import com.loctandev.tigriscam.feature.camera.CameraScreen
import com.loctandev.tigriscam.feature.camera.CameraViewModel
import com.loctandev.tigriscam.feature.themestudio.ThemeStudioScreen
import com.loctandev.tigriscam.feature.themestudio.ThemeStudioViewModel
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig
import com.loctandev.tigriscam.ui.theme.TIGRISCAMTheme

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
            val cameraUiState by cameraViewModel.uiState.collectAsStateWithLifecycle()

            TIGRISCAMTheme(themeConfig = themeConfig) {
                BackHandler(enabled = cameraUiState.isThemeStudioOpen) {
                    cameraViewModel.handleIntent(CameraIntent.CloseThemeStudio)
                }

                if (cameraUiState.isThemeStudioOpen) {
                    val themeStudioViewModel: ThemeStudioViewModel = viewModel(
                        factory = ThemeStudioViewModel.provideFactory(
                            container.atelierThemeRepository
                        )
                    )
                    ThemeStudioScreen(
                        viewModel = themeStudioViewModel,
                        onNavigateBack = {
                            cameraViewModel.handleIntent(CameraIntent.CloseThemeStudio)
                        },
                        modifier = Modifier.fillMaxSize()
                    )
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
}
