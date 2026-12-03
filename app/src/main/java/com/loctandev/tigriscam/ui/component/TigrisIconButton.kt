package com.loctandev.tigriscam.ui.component

import androidx.annotation.DrawableRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.relativeLuminance

private val ICON_BUTTON_TOUCH_SIZE = 48.dp
private val DEFAULT_PILL_SIZE = 38.dp
private val DEFAULT_ICON_GLYPH_SIZE = 20.dp
private val ACTIVE_DARK_ICON_COLOR = Color(0xFF0A0B0E)
private const val INACTIVE_PILL_ALPHA = 0.42f
private const val INACTIVE_RIM_ALPHA = 0.12f
private const val DISABLED_ALPHA = 0.38f
private const val DARK_ICON_LUMINANCE_THRESHOLD = 0.32

/**
 * Floating iOS Camera / Leica LUX circular icon pill (`38.dp` `CircleShape` inside a `48.dp`
 * touch target):
 * - Inactive: smoked `Color.Black.copy(alpha = 0.42f)` pill with crisp `20.dp` `#F5F5F7` glyph.
 * - Active ([selected]): warm `#F5C451` (`accentPrimary`) solid pill with `#0A0B0E` dark glyph.
 */
@Composable
fun TigrisIconButton(
    @DrawableRes iconRes: Int,
    contentDescription: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    selected: Boolean = false,
    enabled: Boolean = true,
    pillSize: Dp = DEFAULT_PILL_SIZE,
    iconSize: Dp = DEFAULT_ICON_GLYPH_SIZE,
    inactiveContainerColor: Color = Color.Black.copy(alpha = INACTIVE_PILL_ALPHA)
) {
    val palette = AtelierTheme.palette
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val rawContainerColor = if (selected) palette.accentPrimary else inactiveContainerColor
    val containerColor = if (enabled) {
        rawContainerColor
    } else {
        rawContainerColor.copy(alpha = DISABLED_ALPHA)
    }

    val rawIconColor = if (selected) {
        if (relativeLuminance(palette.accentPrimary) >= DARK_ICON_LUMINANCE_THRESHOLD) {
            ACTIVE_DARK_ICON_COLOR
        } else {
            palette.ivoryInk
        }
    } else {
        palette.ivoryInk
    }
    val iconTint = if (enabled) rawIconColor else rawIconColor.copy(alpha = DISABLED_ALPHA)
    val rimColor = if (selected) {
        Color.Transparent
    } else {
        Color.White.copy(alpha = if (enabled) INACTIVE_RIM_ALPHA else INACTIVE_RIM_ALPHA * 0.5f)
    }

    Box(
        modifier = modifier
            .defaultMinSize(minWidth = ICON_BUTTON_TOUCH_SIZE, minHeight = ICON_BUTTON_TOUCH_SIZE)
            .clip(CircleShape)
            .clickable(
                enabled = enabled,
                role = Role.Button,
                onClick = {
                    if (hapticsEnabled) {
                        hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    }
                    onClick()
                }
            ),
        contentAlignment = Alignment.Center
    ) {
        Box(
            modifier = Modifier
                .size(pillSize)
                .clip(CircleShape)
                .background(containerColor)
                .border(width = 0.5.dp, color = rimColor, shape = CircleShape),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                painter = painterResource(id = iconRes),
                contentDescription = contentDescription,
                tint = iconTint,
                modifier = Modifier.size(iconSize)
            )
        }
    }
}
