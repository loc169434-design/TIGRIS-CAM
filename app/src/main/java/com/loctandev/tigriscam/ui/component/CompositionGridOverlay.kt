package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.GridOverlayStyle

private const val GOLDEN_RATIO_MINOR = 0.381966f
private const val GOLDEN_RATIO_MAJOR = 0.618034f
private const val ONE_THIRD = 1f / 3f
private const val TWO_THIRDS = 2f / 3f
private const val DEFAULT_GRID_ALPHA = 0.18f

/**
 * Ultra-delicate optical viewfinder grid overlay (`0.5.dp`, `18%` white by default) supporting
 * [GridOverlayStyle] modes.
 */
@Composable
fun CompositionGridOverlay(
    style: GridOverlayStyle,
    modifier: Modifier = Modifier,
    lineColor: Color = Color.White.copy(alpha = DEFAULT_GRID_ALPHA),
    accentColor: Color = AtelierTheme.palette.accentPrimary.copy(alpha = 0.72f),
    strokeWidthDp: Dp = 0.5.dp
) {
    if (style == GridOverlayStyle.NONE) return

    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val hairline = strokeWidthDp.toPx()

        when (style) {
            GridOverlayStyle.NONE -> Unit

            GridOverlayStyle.RULE_OF_THIRDS -> {
                drawRatioGrid(
                    first = ONE_THIRD,
                    second = TWO_THIRDS,
                    width = w,
                    height = h,
                    strokeWidth = hairline,
                    lineColor = lineColor
                )
            }

            GridOverlayStyle.GOLDEN_RATIO -> {
                drawRatioGrid(
                    first = GOLDEN_RATIO_MINOR,
                    second = GOLDEN_RATIO_MAJOR,
                    width = w,
                    height = h,
                    strokeWidth = hairline,
                    lineColor = lineColor
                )
            }

            GridOverlayStyle.CROSSHAIR -> {
                val centerX = w / 2f
                val centerY = h / 2f
                val arm = 16.dp.toPx()
                val gap = 5.dp.toPx()
                val tick = 1.dp.toPx()

                // Ultra-delicate full-span axis hairlines
                drawLine(lineColor, Offset(centerX, 0f), Offset(centerX, h), hairline)
                drawLine(lineColor, Offset(0f, centerY), Offset(w, centerY), hairline)

                // Precision central reticle in warm accent amber
                drawLine(
                    accentColor,
                    Offset(centerX - arm, centerY),
                    Offset(centerX - gap, centerY),
                    tick
                )
                drawLine(
                    accentColor,
                    Offset(centerX + gap, centerY),
                    Offset(centerX + arm, centerY),
                    tick
                )
                drawLine(
                    accentColor,
                    Offset(centerX, centerY - arm),
                    Offset(centerX, centerY - gap),
                    tick
                )
                drawLine(
                    accentColor,
                    Offset(centerX, centerY + gap),
                    Offset(centerX, centerY + arm),
                    tick
                )
            }
        }
    }
}

private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawRatioGrid(
    first: Float,
    second: Float,
    width: Float,
    height: Float,
    strokeWidth: Float,
    lineColor: Color
) {
    val x1 = width * first
    val x2 = width * second
    val y1 = height * first
    val y2 = height * second

    drawLine(lineColor, Offset(x1, 0f), Offset(x1, height), strokeWidth)
    drawLine(lineColor, Offset(x2, 0f), Offset(x2, height), strokeWidth)
    drawLine(lineColor, Offset(0f, y1), Offset(width, y1), strokeWidth)
    drawLine(lineColor, Offset(0f, y2), Offset(width, y2), strokeWidth)
}
