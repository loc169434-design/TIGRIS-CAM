package com.loctandev.tigriscam.ui.component

import androidx.annotation.DrawableRes
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.ui.theme.AtelierTheme

private const val TOAST_SURFACE_ALPHA = 0.92f
private val TOAST_ICON_SIZE = 16.dp

/**
 * Centered dark chamfered pill toast with smooth fade in/out.
 * Uses cinnabar accent only when [isProblem] is true.
 */
@Composable
fun FriendlyToast(
    message: String?,
    @DrawableRes iconRes: Int? = null,
    isProblem: Boolean = false,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    var lastMessage by remember { mutableStateOf("") }
    var lastIconRes by remember { mutableStateOf<Int?>(null) }
    var lastIsProblem by remember { mutableStateOf(false) }

    val isVisible = !message.isNullOrBlank()
    if (isVisible) {
        lastMessage = message
        lastIconRes = iconRes
        lastIsProblem = isProblem
    }

    Box(
        modifier = modifier,
        contentAlignment = Alignment.Center
    ) {
        AnimatedVisibility(
            visible = isVisible,
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val borderColor = if (lastIsProblem) palette.cinnabarAlert else palette.hairlineBorder
            val iconTint = if (lastIsProblem) palette.cinnabarAlert else palette.accentPrimary

            ChamferedSurface(
                color = palette.deepSlate.copy(alpha = TOAST_SURFACE_ALPHA),
                borderColor = borderColor,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    lastIconRes?.let { resId ->
                        Icon(
                            painter = painterResource(id = resId),
                            contentDescription = null,
                            tint = iconTint,
                            modifier = Modifier.size(TOAST_ICON_SIZE)
                        )
                    }
                    Text(
                        text = lastMessage,
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 13.sp,
                            lineHeight = 17.sp
                        ),
                        color = palette.ivoryInk,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}
