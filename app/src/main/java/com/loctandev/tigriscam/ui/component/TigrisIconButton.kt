package com.loctandev.tigriscam.ui.component

import androidx.annotation.DrawableRes
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.ChamferedShape

private val ICON_BUTTON_TOUCH_SIZE = 48.dp
private val ICON_GLYPH_SIZE = 24.dp
private const val DISABLED_ICON_ALPHA = 0.38f

/**
 * Minimal borderless icon actuator with a 48.dp touch target, tinted white by default
 * and brushed gold when [selected].
 */
@Composable
fun TigrisIconButton(
    @DrawableRes iconRes: Int,
    contentDescription: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    selected: Boolean = false,
    enabled: Boolean = true
) {
    val palette = AtelierTheme.palette
    val baseColor = if (selected) palette.accentPrimary else Color.White
    val iconTint = if (enabled) baseColor else baseColor.copy(alpha = DISABLED_ICON_ALPHA)

    Box(
        modifier = modifier
            .defaultMinSize(minWidth = ICON_BUTTON_TOUCH_SIZE, minHeight = ICON_BUTTON_TOUCH_SIZE)
            .clip(ChamferedShape)
            .clickable(
                enabled = enabled,
                role = Role.Button,
                onClick = onClick
            ),
        contentAlignment = Alignment.Center
    ) {
        Icon(
            painter = painterResource(id = iconRes),
            contentDescription = contentDescription,
            tint = iconTint,
            modifier = Modifier.size(ICON_GLYPH_SIZE)
        )
    }
}
