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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.ui.theme.AtelierTheme

private val TOAST_CAPSULE_SHAPE = RoundedCornerShape(50)
private val TOAST_GLASS_SURFACE = Color(0xD9121317)
private val TOAST_ICON_SIZE = 15.dp

/**
 * Floating iOS Camera / Leica LUX capsule toast (`RoundedCornerShape(50)`) with smooth fade in/out.
 * Uses coral-red alert tint only when [isProblem] is true.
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
            val borderColor = if (lastIsProblem) {
                palette.cinnabarAlert.copy(alpha = 0.65f)
            } else {
                Color.White.copy(alpha = 0.14f)
            }
            val iconTint = if (lastIsProblem) palette.cinnabarAlert else palette.accentPrimary

            ChamferedSurface(
                shape = TOAST_CAPSULE_SHAPE,
                color = TOAST_GLASS_SURFACE,
                borderColor = borderColor,
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp)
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
                            lineHeight = 17.sp,
                            fontWeight = FontWeight.Medium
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
