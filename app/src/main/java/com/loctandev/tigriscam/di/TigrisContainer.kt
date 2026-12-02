package com.loctandev.tigriscam.di

import android.content.Context
import com.loctandev.tigriscam.BuildConfig

/**
 * Dependency container for TIGRIS CAM.
 *
 * Stage 2 and Stage 3 repositories, controllers, and engines will be exposed here.
 */
interface TigrisContainer {
    val applicationContext: Context
    val filterVaultBaseUrl: String
}

/**
 * Default container implementation backed by the application [Context].
 */
class DefaultTigrisContainer(context: Context) : TigrisContainer {
    override val applicationContext: Context = context.applicationContext
    override val filterVaultBaseUrl: String = BuildConfig.FILTER_VAULT_BASE_URL
}
