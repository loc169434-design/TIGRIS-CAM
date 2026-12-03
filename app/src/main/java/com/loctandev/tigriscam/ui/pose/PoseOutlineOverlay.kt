package com.loctandev.tigriscam.ui.pose

import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import kotlin.math.roundToInt

private const val CROSSFADE_DURATION_MS = 200
private const val ANCHOR_ANIMATION_DURATION_MS = 180
private const val MIN_HEIGHT_FRACTION = 0.20f
private const val MAX_HEIGHT_FRACTION = 0.95f
private const val SHADOW_ALPHA = 0.45f
private val SHADOW_OFFSET = 1.dp

/**
 * Renders a pose guide outline over the viewfinder with a soft dark shadow for bright-scene
 * contrast, animating anchor position/scale smoothly and tinting gold when [isMatched] is true.
 */
@Composable
fun PoseOutlineOverlay(
    outline: ImageBitmap?,
    modifier: Modifier = Modifier,
    color: Color = Color.White,
    heightFraction: Float = 0.85f,
    anchorCx: Float = 0.5f,
    anchorCy: Float = 0.54f,
    isMatched: Boolean = false
) {
    val animatedHeightFraction by animateFloatAsState(
        targetValue = heightFraction.coerceIn(MIN_HEIGHT_FRACTION, MAX_HEIGHT_FRACTION),
        animationSpec = tween(durationMillis = ANCHOR_ANIMATION_DURATION_MS),
        label = "pose_outline_height_fraction"
    )
    val animatedAnchorCx by animateFloatAsState(
        targetValue = anchorCx.coerceIn(0f, 1f),
        animationSpec = tween(durationMillis = ANCHOR_ANIMATION_DURATION_MS),
        label = "pose_outline_anchor_cx"
    )
    val animatedAnchorCy by animateFloatAsState(
        targetValue = anchorCy.coerceIn(0f, 1f),
        animationSpec = tween(durationMillis = ANCHOR_ANIMATION_DURATION_MS),
        label = "pose_outline_anchor_cy"
    )
    val outlineTint = if (isMatched) AtelierTheme.palette.accentPrimary else color

    Crossfade(
        targetState = outline,
        modifier = modifier,
        animationSpec = tween(durationMillis = CROSSFADE_DURATION_MS),
        label = "pose_outline_crossfade"
    ) { targetOutline ->
        if (targetOutline != null) {
            BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
                val viewportWidthPx = constraints.maxWidth.toFloat()
                val viewportHeightPx = constraints.maxHeight.toFloat()
                val bitmapWidth = targetOutline.width
                val bitmapHeight = targetOutline.height
                if (viewportWidthPx > 0f && viewportHeightPx > 0f && bitmapWidth > 0 &&
                    bitmapHeight > 0
                ) {
                    val targetHeightPx = viewportHeightPx * animatedHeightFraction
                    val scale =
                        minOf(
                            targetHeightPx / bitmapHeight.toFloat(),
                            viewportWidthPx / bitmapWidth.toFloat()
                        )
                    val drawWidthPx = (bitmapWidth * scale).coerceAtMost(viewportWidthPx)
                    val drawHeightPx = (bitmapHeight * scale).coerceAtMost(viewportHeightPx)

                    val maxLeftPx = (viewportWidthPx - drawWidthPx).coerceAtLeast(0f)
                    val maxTopPx = (viewportHeightPx - drawHeightPx).coerceAtLeast(0f)
                    val leftPx = (animatedAnchorCx * viewportWidthPx - drawWidthPx / 2f)
                        .coerceIn(0f, maxLeftPx)
                    val topPx = (animatedAnchorCy * viewportHeightPx - drawHeightPx / 2f)
                        .coerceIn(0f, maxTopPx)

                    val density = LocalDensity.current
                    val drawWidthDp = with(density) { drawWidthPx.toDp() }
                    val drawHeightDp = with(density) { drawHeightPx.toDp() }
                    val shadowOffsetPx = with(density) { SHADOW_OFFSET.roundToPx() }
                    val baseOffset = IntOffset(leftPx.roundToInt(), topPx.roundToInt())

                    Image(
                        bitmap = targetOutline,
                        contentDescription = null,
                        modifier =
                            Modifier
                                .offset {
                                    IntOffset(
                                        x = baseOffset.x + shadowOffsetPx,
                                        y = baseOffset.y + shadowOffsetPx
                                    )
                                }
                                .size(width = drawWidthDp, height = drawHeightDp),
                        contentScale = ContentScale.Fit,
                        colorFilter = ColorFilter.tint(Color.Black.copy(alpha = SHADOW_ALPHA))
                    )

                    Image(
                        bitmap = targetOutline,
                        contentDescription = null,
                        modifier =
                            Modifier
                                .offset { baseOffset }
                                .size(width = drawWidthDp, height = drawHeightDp),
                        contentScale = ContentScale.Fit,
                        colorFilter = ColorFilter.tint(outlineTint)
                    )
                }
            }
        }
    }
}
