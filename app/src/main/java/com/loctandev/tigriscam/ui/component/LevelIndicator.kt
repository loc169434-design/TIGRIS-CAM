package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme

private const val LEVEL_WIDTH_FRACTION = 0.40f
private const val LEVEL_DEFAULT_ALPHA = 0.50f
private const val LEVEL_TICK_ALPHA = 0.42f

/**
 * Pure visual horizon level line centered in the viewfinder.
 *
 * Rotates opposite [rollDegrees] and turns gold with slightly heavier weight when [isLevel].
 * Displays no numbers.
 */
@Composable
fun LevelIndicator(rollDegrees: Float, isLevel: Boolean, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val lineColor = if (isLevel) {
        palette.accentPrimary
    } else {
        Color.White.copy(
            alpha = LEVEL_DEFAULT_ALPHA
        )
    }
    val tickColor = if (isLevel) {
        palette.accentPrimary
    } else {
        Color.White.copy(
            alpha = LEVEL_TICK_ALPHA
        )
    }

    Canvas(modifier = modifier) {
        val center = Offset(x = size.width / 2f, y = size.height / 2f)
        val halfSpan = (size.width * LEVEL_WIDTH_FRACTION) / 2f
        val gapHalf = 10.dp.toPx().coerceAtMost(halfSpan * 0.4f)
        val tickHalfHeight = 3.5.dp.toPx()
        val lineStroke = if (isLevel) 2.25.dp.toPx() else 1.25.dp.toPx()
        val tickStroke = if (isLevel) 1.75.dp.toPx() else 1.dp.toPx()

        // Stationary center gap reference ticks so horizon alignment is obvious at a glance
        drawLine(
            color = tickColor,
            start = Offset(center.x - gapHalf, center.y - tickHalfHeight),
            end = Offset(center.x - gapHalf, center.y + tickHalfHeight),
            strokeWidth = tickStroke,
            cap = StrokeCap.Round
        )
        drawLine(
            color = tickColor,
            start = Offset(center.x + gapHalf, center.y - tickHalfHeight),
            end = Offset(center.x + gapHalf, center.y + tickHalfHeight),
            strokeWidth = tickStroke,
            cap = StrokeCap.Round
        )

        // Rotating horizon wings
        rotate(degrees = -rollDegrees, pivot = center) {
            drawLine(
                color = lineColor,
                start = Offset(center.x - halfSpan, center.y),
                end = Offset(center.x - gapHalf, center.y),
                strokeWidth = lineStroke,
                cap = StrokeCap.Round
            )
            drawLine(
                color = lineColor,
                start = Offset(center.x + gapHalf, center.y),
                end = Offset(center.x + halfSpan, center.y),
                strokeWidth = lineStroke,
                cap = StrokeCap.Round
            )
        }
    }
}
