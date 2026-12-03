package com.loctandev.tigriscam.ui.component

import androidx.annotation.DrawableRes
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.ChamferedShape

private val TILE_IMAGE_SIZE = 64.dp
private val TILE_COLUMN_WIDTH = 68.dp
private val TILE_SELECTED_BORDER_WIDTH = 2.dp
private val TILE_UNSELECTED_BORDER_WIDTH = 1.dp
private val TILE_PLACEHOLDER_ICON_SIZE = 26.dp
private val TILE_AI_RECOMMENDED_DOT_SIZE = 6.dp
private val TILE_AI_RECOMMENDED_DOT_PADDING = 5.dp

/**
 * Visual-first 64.dp square chamfered thumbnail tile for filter previews and pose silhouettes.
 */
@Composable
fun ThumbnailTile(
    image: ImageBitmap?,
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    @DrawableRes placeholderIconRes: Int? = null,
    imageTint: Color? = null,
    darkBackdrop: Boolean = false,
    isAiRecommended: Boolean = false
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val boxBackground = if (darkBackdrop) palette.obsidian else palette.metallicSurface
    val borderColor = if (selected) {
        palette.accentPrimary
    } else {
        palette.hairlineBorder.copy(alpha = 0.55f)
    }
    val borderWidth = if (selected) TILE_SELECTED_BORDER_WIDTH else TILE_UNSELECTED_BORDER_WIDTH
    val labelColor = if (selected) palette.accentPrimary else palette.warmAsh

    Column(
        modifier = modifier
            .width(TILE_COLUMN_WIDTH)
            .clickable(role = Role.Button) {
                if (hapticsEnabled) {
                    hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                onClick()
            },
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box(
            modifier = Modifier
                .size(TILE_IMAGE_SIZE)
                .clip(ChamferedShape)
                .background(boxBackground)
                .border(borderWidth, borderColor, ChamferedShape),
            contentAlignment = Alignment.Center
        ) {
            when {
                image != null -> {
                    Image(
                        bitmap = image,
                        contentDescription = label,
                        contentScale = if (darkBackdrop) ContentScale.Fit else ContentScale.Crop,
                        colorFilter = imageTint?.let { ColorFilter.tint(it) },
                        modifier = if (darkBackdrop) {
                            Modifier
                                .fillMaxSize()
                                .padding(4.dp)
                        } else {
                            Modifier.fillMaxSize()
                        }
                    )
                }

                placeholderIconRes != null -> {
                    Icon(
                        painter = painterResource(id = placeholderIconRes),
                        contentDescription = label,
                        tint =
                            imageTint ?: if (selected) palette.accentPrimary else palette.ivoryInk,
                        modifier = Modifier.size(TILE_PLACEHOLDER_ICON_SIZE)
                    )
                }
            }

            if (isAiRecommended) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(
                            top = TILE_AI_RECOMMENDED_DOT_PADDING,
                            end = TILE_AI_RECOMMENDED_DOT_PADDING
                        )
                        .size(TILE_AI_RECOMMENDED_DOT_SIZE)
                        .background(color = palette.accentPrimary, shape = CircleShape)
                )
            }
        }

        Spacer(modifier = Modifier.height(5.dp))

        Text(
            text = label,
            style = textStyles.vietnameseDirection.copy(fontSize = 11.sp, lineHeight = 14.sp),
            color = labelColor,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            textAlign = TextAlign.Center
        )
    }
}
