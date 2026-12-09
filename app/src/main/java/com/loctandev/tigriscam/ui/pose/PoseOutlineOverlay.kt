package com.loctandev.tigriscam.ui.pose

import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import kotlin.math.roundToInt

private const val CROSSFADE_DURATION_MS = 110
private const val ANCHOR_ANIMATION_DURATION_MS = 95
internal const val POSE_MIN_HEIGHT_FRACTION = 0.18f
internal const val POSE_MAX_HEIGHT_FRACTION = 0.94f
internal const val POSE_MIN_ANCHOR_CY = 0.14f
internal const val POSE_MAX_ANCHOR_CY = 0.88f
internal const val POSE_MIN_ANCHOR_CX = 0.14f
internal const val POSE_MAX_ANCHOR_CX = 0.86f
private const val UNMATCHED_OUTLINE_ALPHA = 0.72f
private const val MATCHED_OUTLINE_ALPHA = 0.95f
private const val SHADOW_ALPHA = 0.25f
private const val UNMATCHED_BRACKET_ALPHA = 0.28f
private const val MATCHED_BRACKET_ALPHA = 0.90f

private val SAFE_TOP_INSET = 72.dp
private val SAFE_BOTTOM_INSET = 8.dp
private val SAFE_SIDE_INSET = 16.dp
private val SHADOW_OFFSET = 1.dp
private val BRACKET_ARM_LENGTH = 14.dp
private val BRACKET_CORNER_RADIUS = 8.dp
private val BRACKET_STROKE_WIDTH = 1.25.dp
private val BRACKET_PADDING = 8.dp

/**
 * Pixel-resolved viewfinder bounds for the clamped pose silhouette.
 */
internal data class PoseOverlayBounds(
    val leftPx: Float,
    val topPx: Float,
    val widthPx: Float,
    val heightPx: Float
)

/**
 * Computes safe, spacious viewfinder bounds for a pose silhouette, clamping [heightFraction]
 * into `0.36f..0.64f` and [anchorCy] into `0.42f..0.58f` while respecting top (`76.dp`),
 * bottom (`56.dp`), and horizontal (`24.dp`) control insets so the silhouette never collides
 * with the top bar, pitch pill, or zoom lens dial.
 */
internal fun computePoseOverlayBounds(
    viewportWidthPx: Float,
    viewportHeightPx: Float,
    bitmapWidth: Int,
    bitmapHeight: Int,
    heightFraction: Float,
    anchorCx: Float,
    anchorCy: Float,
    topInsetPx: Float,
    bottomInsetPx: Float,
    sideInsetPx: Float
): PoseOverlayBounds? {
    if (viewportWidthPx <= 0f || viewportHeightPx <= 0f || bitmapWidth <= 0 || bitmapHeight <= 0) {
        return null
    }

    val effectiveTopInset = topInsetPx.coerceIn(0f, viewportHeightPx * 0.24f)
    val effectiveBottomInset = bottomInsetPx.coerceIn(0f, viewportHeightPx * 0.20f)
    val effectiveSideInset = sideInsetPx.coerceIn(0f, viewportWidthPx * 0.14f)

    val safeWidthPx = (viewportWidthPx - effectiveSideInset * 2f).coerceAtLeast(1f)
    val safeHeightPx =
        (viewportHeightPx - effectiveTopInset - effectiveBottomInset).coerceAtLeast(1f)

    val clampedHeightFraction =
        heightFraction.coerceIn(POSE_MIN_HEIGHT_FRACTION, POSE_MAX_HEIGHT_FRACTION)
    val clampedCx = anchorCx.coerceIn(POSE_MIN_ANCHOR_CX, POSE_MAX_ANCHOR_CX)
    val clampedCy = anchorCy.coerceIn(POSE_MIN_ANCHOR_CY, POSE_MAX_ANCHOR_CY)

    val targetHeightPx = (viewportHeightPx * clampedHeightFraction).coerceAtMost(safeHeightPx)
    val scale = minOf(
        targetHeightPx / bitmapHeight.toFloat(),
        safeWidthPx / bitmapWidth.toFloat()
    )
    val drawWidthPx = (bitmapWidth * scale).coerceIn(1f, safeWidthPx)
    val drawHeightPx = (bitmapHeight * scale).coerceIn(1f, safeHeightPx)

    val minLeftPx = effectiveSideInset
    val maxLeftPx = (viewportWidthPx - effectiveSideInset - drawWidthPx).coerceAtLeast(minLeftPx)
    val minTopPx = effectiveTopInset
    val maxTopPx =
        (viewportHeightPx - effectiveBottomInset - drawHeightPx).coerceAtLeast(minTopPx)

    val leftPx = (clampedCx * viewportWidthPx - drawWidthPx / 2f).coerceIn(minLeftPx, maxLeftPx)
    val topPx = (clampedCy * viewportHeightPx - drawHeightPx / 2f).coerceIn(minTopPx, maxTopPx)

    return PoseOverlayBounds(
        leftPx = leftPx,
        topPx = topPx,
        widthPx = drawWidthPx,
        heightPx = drawHeightPx
    )
}

/**
 * Renders a spacious optical pose guide silhouette (`72%` translucent white with subtle `25%`
 * dark contrast shadow, turning `95%` warm `#F5C451` gold when [isMatched]) framed by 4 delicate
 * `14.dp` Leica / Xingtu optical corner brackets.
 */
@Composable
fun PoseOutlineOverlay(
    outline: ImageBitmap?,
    modifier: Modifier = Modifier,
    color: Color = Color.White.copy(alpha = UNMATCHED_OUTLINE_ALPHA),
    heightFraction: Float = 0.62f,
    anchorCx: Float = 0.5f,
    anchorCy: Float = 0.56f,
    isMatched: Boolean = false,
    mirrorHorizontally: Boolean = false,
    perspectiveTiltXDeg: Float = 0f,
    perspectiveRollZDeg: Float = 0f,
    subjectCenterX: Float? = null,
    subjectCenterY: Float? = null
) {
    val palette = AtelierTheme.palette
    val clampedTargetHeight =
        heightFraction.coerceIn(POSE_MIN_HEIGHT_FRACTION, POSE_MAX_HEIGHT_FRACTION)
    val clampedTargetCx = anchorCx.coerceIn(POSE_MIN_ANCHOR_CX, POSE_MAX_ANCHOR_CX)
    val clampedTargetCy = anchorCy.coerceIn(POSE_MIN_ANCHOR_CY, POSE_MAX_ANCHOR_CY)
    val clampedTiltX = perspectiveTiltXDeg.coerceIn(-10f, 10f)
    val clampedRollZ = perspectiveRollZDeg.coerceIn(-10f, 10f)

    val animatedHeightFraction by animateFloatAsState(
        targetValue = clampedTargetHeight,
        animationSpec = tween(durationMillis = ANCHOR_ANIMATION_DURATION_MS),
        label = "pose_outline_height_fraction"
    )
    val animatedAnchorCx by animateFloatAsState(
        targetValue = clampedTargetCx,
        animationSpec = tween(durationMillis = ANCHOR_ANIMATION_DURATION_MS),
        label = "pose_outline_anchor_cx"
    )
    val animatedAnchorCy by animateFloatAsState(
        targetValue = clampedTargetCy,
        animationSpec = tween(durationMillis = ANCHOR_ANIMATION_DURATION_MS),
        label = "pose_outline_anchor_cy"
    )
    val animatedTiltX by animateFloatAsState(
        targetValue = clampedTiltX,
        animationSpec = tween(durationMillis = 120),
        label = "pose_outline_tilt_x"
    )
    val animatedRollZ by animateFloatAsState(
        targetValue = clampedRollZ,
        animationSpec = tween(durationMillis = 120),
        label = "pose_outline_roll_z"
    )

    val outlineTint = if (isMatched) {
        palette.accentPrimary.copy(alpha = MATCHED_OUTLINE_ALPHA)
    } else {
        color
    }
    val bracketColor = if (isMatched) {
        palette.accentPrimary.copy(alpha = MATCHED_BRACKET_ALPHA)
    } else {
        Color.White.copy(alpha = UNMATCHED_BRACKET_ALPHA)
    }

    Crossfade(
        targetState = outline,
        modifier = modifier,
        animationSpec = tween(durationMillis = CROSSFADE_DURATION_MS),
        label = "pose_outline_crossfade"
    ) { targetOutline ->
        if (targetOutline != null) {
            BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
                val density = LocalDensity.current
                val viewportWidthPx = constraints.maxWidth.toFloat()
                val viewportHeightPx = constraints.maxHeight.toFloat()
                val rawTopInsetPx = with(density) { SAFE_TOP_INSET.toPx() }
                val closeSubjectBlend = ((animatedHeightFraction - 0.72f) / 0.16f).coerceIn(0f, 1f)
                val topInsetPx = rawTopInsetPx * (1f - 0.78f * closeSubjectBlend)
                val bottomInsetPx = with(density) { SAFE_BOTTOM_INSET.toPx() }
                val sideInsetPx = with(density) { SAFE_SIDE_INSET.toPx() }

                val bounds = computePoseOverlayBounds(
                    viewportWidthPx = viewportWidthPx,
                    viewportHeightPx = viewportHeightPx,
                    bitmapWidth = targetOutline.width,
                    bitmapHeight = targetOutline.height,
                    heightFraction = animatedHeightFraction,
                    anchorCx = animatedAnchorCx,
                    anchorCy = animatedAnchorCy,
                    topInsetPx = topInsetPx,
                    bottomInsetPx = bottomInsetPx,
                    sideInsetPx = sideInsetPx
                )

                if (bounds != null) {
                    val drawWidthDp = with(density) { bounds.widthPx.toDp() }
                    val drawHeightDp = with(density) { bounds.heightPx.toDp() }
                    val shadowOffsetPx = with(density) { SHADOW_OFFSET.roundToPx() }
                    val baseOffset = IntOffset(
                        x = bounds.leftPx.roundToInt(),
                        y = bounds.topPx.roundToInt()
                    )

                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val padPx = BRACKET_PADDING.toPx()
                        val frameLeft = (bounds.leftPx - padPx).coerceAtLeast(8.dp.toPx())
                        val frameTop = (bounds.topPx - padPx).coerceAtLeast(8.dp.toPx())
                        val frameRight = (bounds.leftPx + bounds.widthPx + padPx)
                            .coerceAtMost(size.width - 8.dp.toPx())
                        val frameBottom = (bounds.topPx + bounds.heightPx + padPx)
                            .coerceAtMost(size.height - 8.dp.toPx())

                        val pivot = Offset(
                            x = (frameLeft + frameRight) * 0.5f,
                            y = (frameTop + frameBottom) * 0.5f
                        )
                        rotate(degrees = animatedRollZ, pivot = pivot) {
                            drawOpticalCornerBrackets(
                                left = frameLeft,
                                top = frameTop,
                                right = frameRight,
                                bottom = frameBottom,
                                color = bracketColor,
                                armLengthPx = BRACKET_ARM_LENGTH.toPx(),
                                cornerRadiusPx = BRACKET_CORNER_RADIUS.toPx(),
                                strokeWidthPx = BRACKET_STROKE_WIDTH.toPx()
                            )
                        }

                        // Live person-to-outline horizontal alignment vector when off-center
                        if (subjectCenterX != null &&
                            kotlin.math.abs(subjectCenterX - animatedAnchorCx) > 0.105f
                        ) {
                            val srcX = (subjectCenterX * size.width)
                                .coerceIn(18.dp.toPx(), size.width - 18.dp.toPx())
                            val srcY = ((subjectCenterY ?: animatedAnchorCy) * size.height)
                                .coerceIn(frameTop + 20.dp.toPx(), frameBottom - 20.dp.toPx())
                            val dstX = pivot.x
                            val dstY = srcY.coerceIn(
                                pivot.y - bounds.heightPx * 0.18f,
                                pivot.y + bounds.heightPx * 0.18f
                            )
                            val guideColor = palette.accentPrimary.copy(alpha = 0.88f)
                            drawCircle(
                                color = guideColor.copy(alpha = 0.28f),
                                radius = 11.dp.toPx(),
                                center = Offset(srcX, srcY)
                            )
                            drawCircle(
                                color = guideColor,
                                radius = 4.5.dp.toPx(),
                                center = Offset(srcX, srcY)
                            )
                            drawLine(
                                color = guideColor,
                                start = Offset(srcX, srcY),
                                end = Offset(dstX, dstY),
                                strokeWidth = 2.dp.toPx(),
                                cap = StrokeCap.Round,
                                pathEffect = PathEffect.dashPathEffect(
                                    floatArrayOf(12f, 9f),
                                    0f
                                )
                            )
                            val dirSign = if (dstX < srcX) 1f else -1f
                            val headSize = 8.dp.toPx()
                            val arrowPath = Path().apply {
                                moveTo(dstX, dstY)
                                lineTo(dstX + dirSign * headSize, dstY - headSize * 0.7f)
                                moveTo(dstX, dstY)
                                lineTo(dstX + dirSign * headSize, dstY + headSize * 0.7f)
                            }
                            drawPath(
                                path = arrowPath,
                                color = guideColor,
                                style = Stroke(
                                    width = 2.2.dp.toPx(),
                                    cap = StrokeCap.Round,
                                    join = StrokeJoin.Round
                                )
                            )
                        }
                    }

                    val mirrorScaleX = if (mirrorHorizontally) -1f else 1f
                    Image(
                        bitmap = targetOutline,
                        contentDescription = null,
                        modifier = Modifier
                            .offset {
                                IntOffset(
                                    x = baseOffset.x + shadowOffsetPx,
                                    y = baseOffset.y + shadowOffsetPx
                                )
                            }
                            .size(width = drawWidthDp, height = drawHeightDp)
                            .graphicsLayer {
                                scaleX = mirrorScaleX
                                rotationX = animatedTiltX
                                rotationZ = animatedRollZ
                                cameraDistance = 14f * this.density
                            },
                        contentScale = ContentScale.Fit,
                        colorFilter = ColorFilter.tint(Color.Black.copy(alpha = SHADOW_ALPHA))
                    )

                    Image(
                        bitmap = targetOutline,
                        contentDescription = null,
                        modifier = Modifier
                            .offset { baseOffset }
                            .size(width = drawWidthDp, height = drawHeightDp)
                            .graphicsLayer {
                                scaleX = mirrorScaleX
                                rotationX = animatedTiltX
                                rotationZ = animatedRollZ
                                cameraDistance = 14f * this.density
                            },
                        contentScale = ContentScale.Fit,
                        colorFilter = ColorFilter.tint(outlineTint)
                    )
                }
            }
        }
    }
}

private fun DrawScope.drawOpticalCornerBrackets(
    left: Float,
    top: Float,
    right: Float,
    bottom: Float,
    color: Color,
    armLengthPx: Float,
    cornerRadiusPx: Float,
    strokeWidthPx: Float
) {
    val width = right - left
    val height = bottom - top
    if (width <= 0f || height <= 0f) return

    val arm = armLengthPx.coerceAtMost(minOf(width, height) * 0.28f)
    val radius = cornerRadiusPx.coerceAtMost(arm * 0.55f)
    val diameter = radius * 2f
    val stroke = Stroke(width = strokeWidthPx, cap = StrokeCap.Round, join = StrokeJoin.Round)

    val path = Path().apply {
        // Top-left corner bracket
        moveTo(left, top + arm)
        lineTo(left, top + radius)
        arcTo(
            rect = Rect(left, top, left + diameter, top + diameter),
            startAngleDegrees = 180f,
            sweepAngleDegrees = 90f,
            forceMoveTo = false
        )
        lineTo(left + arm, top)

        // Top-right corner bracket
        moveTo(right - arm, top)
        lineTo(right - radius, top)
        arcTo(
            rect = Rect(right - diameter, top, right, top + diameter),
            startAngleDegrees = 270f,
            sweepAngleDegrees = 90f,
            forceMoveTo = false
        )
        lineTo(right, top + arm)

        // Bottom-right corner bracket
        moveTo(right, bottom - arm)
        lineTo(right, bottom - radius)
        arcTo(
            rect = Rect(right - diameter, bottom - diameter, right, bottom),
            startAngleDegrees = 0f,
            sweepAngleDegrees = 90f,
            forceMoveTo = false
        )
        lineTo(right - arm, bottom)

        // Bottom-left corner bracket
        moveTo(left + arm, bottom)
        lineTo(left + radius, bottom)
        arcTo(
            rect = Rect(left, bottom - diameter, left + diameter, bottom),
            startAngleDegrees = 90f,
            sweepAngleDegrees = 90f,
            forceMoveTo = false
        )
        lineTo(left, bottom - arm)
    }

    drawPath(path = path, color = color, style = stroke)
}
