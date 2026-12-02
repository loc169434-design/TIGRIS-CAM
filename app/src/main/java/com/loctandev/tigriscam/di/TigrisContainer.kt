package com.loctandev.tigriscam.di

import android.content.Context
import com.loctandev.tigriscam.BuildConfig
import com.loctandev.tigriscam.camera.DefaultTigrisCameraController
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.data.filter.DefaultFilterRepository
import com.loctandev.tigriscam.data.filter.FilterRepository
import com.loctandev.tigriscam.data.filter.FilterThumbnailRenderer
import com.loctandev.tigriscam.data.pose.DefaultPoseTemplateRepository
import com.loctandev.tigriscam.data.pose.PoseTemplateRepository
import com.loctandev.tigriscam.ui.theme.AtelierThemeRepository
import com.loctandev.tigriscam.ui.theme.DefaultAtelierThemeRepository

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

    fun createCameraController(): TigrisCameraController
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

    override fun createCameraController(): TigrisCameraController =
        DefaultTigrisCameraController(applicationContext)
}
