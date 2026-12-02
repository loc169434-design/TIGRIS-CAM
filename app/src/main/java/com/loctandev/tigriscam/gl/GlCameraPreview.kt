package com.loctandev.tigriscam.gl

import android.opengl.GLSurfaceView
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.loctandev.tigriscam.camera.TigrisCameraController

/**
 * Jetpack Compose viewfinder hosting an OpenGL ES 3.0 [GLSurfaceView] bound to
 * [TigrisCameraController] with optional tap-to-focus gesture handling.
 */
@Composable
fun GlCameraPreview(
    controller: TigrisCameraController,
    modifier: Modifier = Modifier,
    enableTapToFocus: Boolean = true,
    onTapFocusPoint: ((Offset) -> Unit)? = null
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val currentOnTapFocusPoint by rememberUpdatedState(onTapFocusPoint)

    val glSurfaceView = remember(context, controller) {
        GLSurfaceView(context).apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(8, 8, 8, 8, 0, 0)
            preserveEGLContextOnPause = false
            setRenderer(controller.renderer)
            renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
        }
    }

    DisposableEffect(controller, glSurfaceView, lifecycleOwner) {
        controller.renderer.attachGlSurfaceView(glSurfaceView)
        controller.bindToLifecycle(lifecycleOwner, glSurfaceView.display)

        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glSurfaceView.onResume()
                Lifecycle.Event.ON_PAUSE -> glSurfaceView.onPause()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)

        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            glSurfaceView.onResume()
        }

        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            controller.renderer.release(glSurfaceView)
            glSurfaceView.onPause()
            controller.unbind()
        }
    }

    val gestureModifier = if (enableTapToFocus) {
        modifier.pointerInput(controller, glSurfaceView) {
            detectTapGestures { offset ->
                currentOnTapFocusPoint?.invoke(offset)
                controller.tapToFocus(
                    x = offset.x,
                    y = offset.y,
                    viewWidth = size.width,
                    viewHeight = size.height,
                    display = glSurfaceView.display
                )
            }
        }
    } else {
        modifier
    }

    AndroidView(
        factory = { glSurfaceView },
        modifier = gestureModifier,
        update = { view ->
            controller.updateDisplay(view.display)
        }
    )
}
