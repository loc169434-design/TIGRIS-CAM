package com.loctandev.tigriscam.ui.pose

import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp

private const val CROSSFADE_DURATION_MS = 200
private const val SHADOW_ALPHA = 0.45f
private val POSE_BOTTOM_MARGIN = 12.dp
private val SHADOW_OFFSET = 1.dp

/**
 * Renders a white-on-transparent pose guide outline over the viewfinder with a soft dark shadow
 * for bright-scene contrast, crossfading on changes and drawing nothing when [outline] is null.
 */
@Composable
fun PoseOutlineOverlay(
    outline: ImageBitmap?,
    modifier: Modifier = Modifier,
    color: Color = Color.White,
    heightFraction: Float = 0.85f
) {
    val clampedFraction = heightFraction.coerceIn(0.05f, 1f)

    Crossfade(
        targetState = outline,
        modifier = modifier,
        animationSpec = tween(durationMillis = CROSSFADE_DURATION_MS),
        label = "pose_outline_crossfade"
    ) { targetOutline ->
        if (targetOutline != null) {
            Box(
                modifier = Modifier.fillMaxSize(),
                contentAlignment = Alignment.BottomCenter
            ) {
                val imageModifier =
                    Modifier
                        .padding(bottom = POSE_BOTTOM_MARGIN)
                        .fillMaxWidth()
                        .fillMaxHeight(clampedFraction)

                Image(
                    bitmap = targetOutline,
                    contentDescription = null,
                    modifier = imageModifier.offset(x = SHADOW_OFFSET, y = SHADOW_OFFSET),
                    alignment = Alignment.BottomCenter,
                    contentScale = ContentScale.Fit,
                    colorFilter = ColorFilter.tint(Color.Black.copy(alpha = SHADOW_ALPHA))
                )

                Image(
                    bitmap = targetOutline,
                    contentDescription = null,
                    modifier = imageModifier,
                    alignment = Alignment.BottomCenter,
                    contentScale = ContentScale.Fit,
                    colorFilter = ColorFilter.tint(color)
                )
            }
        }
    }
}
