package com.loctandev.tigriscam

import android.app.Application
import com.loctandev.tigriscam.di.DefaultTigrisContainer
import com.loctandev.tigriscam.di.TigrisContainer

/**
 * Application entry point holding the manual DI [container].
 */
class TigrisApplication : Application() {
    val container: TigrisContainer by lazy { DefaultTigrisContainer(this) }
}
