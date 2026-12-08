package com.loctandev.tigriscam.di

import android.content.Context
import android.graphics.Bitmap
import com.loctandev.tigriscam.BuildConfig
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.ai.DeepSceneDirector
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ai.OnDeviceDirectorEngine
import com.loctandev.tigriscam.ai.RemoteDirectorAnalyzer
import com.loctandev.tigriscam.camera.DefaultTigrisCameraController
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.data.filter.DefaultFilterRepository
import com.loctandev.tigriscam.data.filter.FilterRepository
import com.loctandev.tigriscam.data.filter.FilterThumbnailRenderer
import com.loctandev.tigriscam.data.pose.DefaultPoseTemplateRepository
import com.loctandev.tigriscam.data.pose.PoseTemplateRepository
import com.loctandev.tigriscam.feature.camera.DirectorCoordinator
import com.loctandev.tigriscam.ui.theme.AtelierThemeRepository
import com.loctandev.tigriscam.ui.theme.DefaultAtelierThemeRepository
import kotlinx.coroutines.flow.StateFlow

/**
 * Dependency container for TIGRIS CAM.
 */
interface TigrisContainer {
    val applicationContext: Context
    val filterVaultBaseUrl: String
    val atelierThemeRepository: AtelierThemeRepository
    val filterRepository: FilterRepository
    val poseTemplateRepository: PoseTemplateRepository
    val filterThumbnailRenderer: FilterThumbnailRenderer
    val deepSceneDirector: DeepSceneDirector

    fun createCameraController(): TigrisCameraController

    fun createDirectorCoordinator(): DirectorCoordinator
}

/**
 * [DirectorCoordinator] backed by [OnDeviceDirectorEngine] for production runtime execution.
 */
class DefaultDirectorCoordinator(private val engine: OnDeviceDirectorEngine) : DirectorCoordinator {
    override val output: StateFlow<DirectorFrameOutput?> = engine.output

    override fun setAutoShutterMode(mode: AutoShutterMode) {
        engine.setAutoShutterMode(mode)
    }

    override fun setSelectedPoseId(poseId: String?) {
        engine.setSelectedPoseId(poseId)
    }

    override fun setPreferredSubjectGroupCode(groupCode: Int?) {
        engine.setPreferredSubjectGroupCode(groupCode)
    }

    override fun analyzeFrame(
        bitmap224: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        timestampMs: Long
    ) {
        engine.analyzeFrame(
            bitmap224 = bitmap224,
            pitchDeg = pitchDeg,
            rollDeg = rollDeg,
            zoomRatio = zoomRatio,
            timestampMs = timestampMs
        )
    }

    override fun close() {
        engine.close()
    }
}

/**
 * Default container implementation backed by the application [Context].
 */
class DefaultTigrisContainer(context: Context) : TigrisContainer {
    override val applicationContext: Context = context.applicationContext
    override val filterVaultBaseUrl: String = BuildConfig.FILTER_VAULT_BASE_URL

    override val atelierThemeRepository: AtelierThemeRepository by lazy {
        DefaultAtelierThemeRepository(applicationContext)
    }

    override val filterRepository: FilterRepository by lazy {
        DefaultFilterRepository(
            context = applicationContext,
            baseUrl = filterVaultBaseUrl
        )
    }

    override val poseTemplateRepository: PoseTemplateRepository by lazy {
        DefaultPoseTemplateRepository(applicationContext)
    }

    override val filterThumbnailRenderer: FilterThumbnailRenderer by lazy {
        FilterThumbnailRenderer()
    }

    override val deepSceneDirector: DeepSceneDirector by lazy {
        RemoteDirectorAnalyzer(baseUrl = filterVaultBaseUrl)
    }

    override fun createCameraController(): TigrisCameraController =
        DefaultTigrisCameraController(applicationContext)

    override fun createDirectorCoordinator(): DirectorCoordinator =
        DefaultDirectorCoordinator(OnDeviceDirectorEngine(applicationContext))
}
