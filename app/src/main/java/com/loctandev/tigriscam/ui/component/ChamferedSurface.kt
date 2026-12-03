package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.ChamferedShape
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH

/**
 * Smooth flagship studio surface (`RoundedCornerShape(14.dp)` by default) with a whisper-thin
 * `0.75.dp` hairline border. Retains the [ChamferedSurface] identifier for API compatibility.
 */
@Composable
fun ChamferedSurface(
    modifier: Modifier = Modifier,
    color: Color = AtelierTheme.palette.metallicSurface,
    contentColor: Color = AtelierTheme.palette.ivoryInk,
    borderColor: Color = AtelierTheme.palette.hairlineBorder,
    borderWidth: Dp = HAIRLINE_BORDER_WIDTH,
    shape: Shape = ChamferedShape,
    contentPadding: PaddingValues = PaddingValues(0.dp),
    content: @Composable BoxScope.() -> Unit
) {
    Surface(
        modifier = modifier,
        shape = shape,
        color = color,
        contentColor = contentColor,
        border = BorderStroke(width = borderWidth, color = borderColor),
        shadowElevation = 0.dp,
        tonalElevation = 0.dp
    ) {
        Box(
            modifier = Modifier.padding(contentPadding),
            content = content
        )
    }
}

/**
 * Interactive clickable variant of [ChamferedSurface] for studio cards, toggles, and rows.
 */
@Composable
fun ChamferedSurface(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    color: Color = AtelierTheme.palette.metallicSurface,
    contentColor: Color = AtelierTheme.palette.ivoryInk,
    borderColor: Color = AtelierTheme.palette.hairlineBorder,
    borderWidth: Dp = HAIRLINE_BORDER_WIDTH,
    shape: Shape = ChamferedShape,
    contentPadding: PaddingValues = PaddingValues(0.dp),
    content: @Composable BoxScope.() -> Unit
) {
    Surface(
        onClick = onClick,
        modifier = modifier,
        enabled = enabled,
        shape = shape,
        color = color,
        contentColor = contentColor,
        border = BorderStroke(width = borderWidth, color = borderColor),
        shadowElevation = 0.dp,
        tonalElevation = 0.dp
    ) {
        Box(
            modifier = Modifier.padding(contentPadding),
            content = content
        )
    }
}

/**
 * Subtle `0.75.dp` hairline divider matching the flagship camera border token.
 */
@Composable
fun ChamferedDivider(
    modifier: Modifier = Modifier,
    color: Color = AtelierTheme.palette.hairlineBorder
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(HAIRLINE_BORDER_WIDTH)
            .background(color)
    )
}
