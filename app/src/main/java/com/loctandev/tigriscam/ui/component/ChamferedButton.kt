package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.ChamferedShape
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH

enum class ChamferedButtonStyle {
    PRIMARY,
    SECONDARY,
    DANGER
}

private val BUTTON_MIN_HEIGHT = 48.dp
private val BUTTON_HORIZONTAL_PADDING = 16.dp
private val BUTTON_VERTICAL_PADDING = 10.dp
private const val DISABLED_ALPHA = 0.42f

/**
 * Mechanical chamfered button (`CutCornerShape(5.dp)`) with uppercase Space Grotesk typography
 * and optional tactile haptic click feedback.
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
            palette.accentSecondary
        )

        ChamferedButtonStyle.SECONDARY -> Triple(
            palette.metallicSurface,
            palette.ivoryInk,
            palette.hairlineBorder
        )

        ChamferedButtonStyle.DANGER -> Triple(
            palette.deepSlate,
            palette.cinnabarAlert,
            palette.cinnabarAlert
        )
    }

    val resolvedContainer = if (enabled) {
        containerColor
    } else {
        containerColor.copy(
            alpha = DISABLED_ALPHA
        )
    }
    val resolvedContent = if (enabled) contentColor else contentColor.copy(alpha = DISABLED_ALPHA)
    val resolvedBorder = if (enabled) {
        borderColor
    } else {
        palette.hairlineBorder.copy(
            alpha = DISABLED_ALPHA
        )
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
        shape = ChamferedShape,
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
                text = text.uppercase(),
                style = AtelierTheme.textStyles.filterTitle,
                color = Color.Unspecified,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}
