package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH

private val CHIP_MIN_HEIGHT = 36.dp
private val INDICATOR_DOT_SIZE = 6.dp

/**
 * Smooth capsule filter & category selector chip (`CircleShape`) with subtle `0.75.dp` hairline.
 * Retains [ChamferedFilterChip] identifier for API compatibility.
 */
@Composable
fun ChamferedFilterChip(
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    codeBadge: String? = null,
    enabled: Boolean = true
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val containerColor = if (selected) palette.elevatedSurface else palette.metallicSurface
    val borderColor = if (selected) palette.accentPrimary else palette.hairlineBorder
    val labelColor = if (selected) palette.accentPrimary else palette.warmAsh

    Surface(
        onClick = {
            if (hapticsEnabled) {
                hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            }
            onClick()
        },
        modifier = modifier
            .defaultMinSize(minHeight = CHIP_MIN_HEIGHT)
            .semantics { this.selected = selected },
        enabled = enabled,
        shape = CircleShape,
        color = containerColor,
        border = BorderStroke(width = HAIRLINE_BORDER_WIDTH, color = borderColor),
        shadowElevation = 0.dp,
        tonalElevation = 0.dp
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (selected) {
                Box(
                    modifier = Modifier
                        .size(INDICATOR_DOT_SIZE)
                        .background(color = palette.accentPrimary, shape = CircleShape)
                )
            }
            if (!codeBadge.isNullOrBlank()) {
                Text(
                    text = codeBadge.uppercase(),
                    style = textStyles.hudTelemetrySmall,
                    color = if (selected) palette.accentSecondary else palette.mutedSteel,
                    maxLines = 1
                )
            }
            Text(
                text = label,
                style = textStyles.filterTitle,
                color = labelColor,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}
