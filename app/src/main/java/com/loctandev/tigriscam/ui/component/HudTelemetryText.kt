package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme

enum class HudTelemetrySize {
    SMALL,
    MEDIUM,
    LARGE
}

/**
 * Tabular monospaced HUD telemetry readout (`JetBrains Mono` with `tnum` feature) so live
 * angles, EV offsets, and match scores never jitter horizontally during updates.
 */
@Composable
fun HudTelemetryText(
    value: String,
    modifier: Modifier = Modifier,
    label: String? = null,
    size: HudTelemetrySize = HudTelemetrySize.MEDIUM,
    isAlert: Boolean = false,
    isHighlighted: Boolean = false,
    valueColor: Color? = null
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    val resolvedValueStyle: TextStyle = when (size) {
        HudTelemetrySize.SMALL -> textStyles.hudTelemetrySmall
        HudTelemetrySize.MEDIUM -> textStyles.hudTelemetry
        HudTelemetrySize.LARGE -> textStyles.hudTelemetryLarge
    }

    val resolvedValueColor = valueColor ?: when {
        isAlert -> palette.cinnabarAlert
        isHighlighted -> palette.accentPrimary
        else -> palette.ivoryInk
    }

    Row(
        modifier = modifier,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (!label.isNullOrBlank()) {
            Text(
                text = label.uppercase(),
                style = textStyles.sectionLabel,
                color = palette.accentMuted,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
        Text(
            text = value,
            style = resolvedValueStyle,
            color = resolvedValueColor,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}
