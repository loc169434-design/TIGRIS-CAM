package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH

enum class ChamferedButtonStyle {
    PRIMARY,
    SECONDARY,
    DANGER
}

private val BUTTON_MIN_HEIGHT = 48.dp
private val BUTTON_HORIZONTAL_PADDING = 20.dp
private val BUTTON_VERTICAL_PADDING = 12.dp
private val BUTTON_SHAPE = RoundedCornerShape(14.dp)
private const val DISABLED_ALPHA = 0.42f

/**
 * Smooth flagship rounded button (`RoundedCornerShape(14.dp)`) with crisp typography
 * and tactile haptic feedback. Retains [ChamferedButton] identifier for compatibility.
 */
@Composable
fun ChamferedButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    style: ChamferedButtonStyle = ChamferedButtonStyle.PRIMARY,
    contentPadding: PaddingValues = PaddingValues(
        horizontal = BUTTON_HORIZONTAL_PADDING,
        vertical = BUTTON_VERTICAL_PADDING
    ),
    leadingContent: (@Composable RowScope.() -> Unit)? = null
) {
    val palette = AtelierTheme.palette
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val (containerColor, contentColor, borderColor) = when (style) {
        ChamferedButtonStyle.PRIMARY -> Triple(
            palette.accentPrimary,
            palette.onAccent,
            palette.accentPrimary
        )

        ChamferedButtonStyle.SECONDARY -> Triple(
            palette.metallicSurface,
            palette.ivoryInk,
            palette.hairlineBorder
        )

        ChamferedButtonStyle.DANGER -> Triple(
            palette.deepSlate,
            palette.cinnabarAlert,
            palette.cinnabarAlert.copy(alpha = 0.65f)
        )
    }

    val resolvedContainer = if (enabled) {
        containerColor
    } else {
        containerColor.copy(alpha = DISABLED_ALPHA)
    }
    val resolvedContent = if (enabled) contentColor else contentColor.copy(alpha = DISABLED_ALPHA)
    val resolvedBorder = if (enabled) {
        borderColor
    } else {
        palette.hairlineBorder.copy(alpha = DISABLED_ALPHA)
    }

    Surface(
        onClick = {
            if (hapticsEnabled) {
                hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            }
            onClick()
        },
        modifier = modifier.defaultMinSize(minHeight = BUTTON_MIN_HEIGHT),
        enabled = enabled,
        shape = BUTTON_SHAPE,
        color = resolvedContainer,
        contentColor = resolvedContent,
        border = BorderStroke(width = HAIRLINE_BORDER_WIDTH, color = resolvedBorder),
        shadowElevation = 0.dp,
        tonalElevation = 0.dp
    ) {
        Row(
            modifier = Modifier.padding(contentPadding),
            horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (leadingContent != null) {
                leadingContent()
            }
            Text(
                text = text,
                style = AtelierTheme.textStyles.vietnameseDirection.copy(
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = Color.Unspecified,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}
