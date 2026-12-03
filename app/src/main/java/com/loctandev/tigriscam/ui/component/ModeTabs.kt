package com.loctandev.tigriscam.ui.component

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import java.util.Locale

private val TRACK_SHAPE = RoundedCornerShape(50)
private val TRACK_BACKGROUND = Color(0xFF14161C)
private val ACTIVE_PILL_BACKGROUND = Color(0xFF262932)
private val CHEVRON_SIZE = 9.dp

/**
 * Modern capsule pill switcher (`DÁNG` · `MÀU`).
 *
 * Tapping an inactive tab invokes [onSelect]; tapping the already-selected tab invokes
 * [onReselect] (when provided) so the studio card strip can collapse or expand in one tap.
 */
@Composable
fun ModeTabs(
    labels: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
    isExpanded: Boolean = true,
    showExpandChevron: Boolean = false,
    onReselect: ((Int) -> Unit)? = null
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val chevronRotation by animateFloatAsState(
        targetValue = if (isExpanded) 0f else 180f,
        animationSpec = tween(durationMillis = 180),
        label = "mode_tab_chevron_rotation"
    )

    Row(
        modifier = modifier
            .clip(TRACK_SHAPE)
            .background(TRACK_BACKGROUND)
            .border(width = 0.75.dp, color = palette.hairlineBorder, shape = TRACK_SHAPE)
            .padding(3.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        labels.forEachIndexed { index, label ->
            val isSelected = index == selectedIndex
            val pillBg = if (isSelected) ACTIVE_PILL_BACKGROUND else Color.Transparent
            val pillBorder = if (isSelected) {
                palette.accentPrimary.copy(alpha = 0.42f)
            } else {
                Color.Transparent
            }
            val textColor = if (isSelected) palette.accentPrimary else palette.warmAsh

            Row(
                modifier = Modifier
                    .defaultMinSize(minHeight = 30.dp)
                    .clip(TRACK_SHAPE)
                    .background(pillBg)
                    .border(width = 0.75.dp, color = pillBorder, shape = TRACK_SHAPE)
                    .clickable(role = Role.Tab) {
                        if (hapticsEnabled) {
                            hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                        if (isSelected) {
                            onReselect?.invoke(index)
                        } else {
                            onSelect(index)
                        }
                    }
                    .padding(horizontal = 16.dp, vertical = 5.dp),
                horizontalArrangement = Arrangement.spacedBy(5.dp, Alignment.CenterHorizontally),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = label.uppercase(Locale.getDefault()),
                    style = textStyles.sectionLabel.copy(
                        fontSize = 11.sp,
                        fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium
                    ),
                    color = textColor,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )

                if (isSelected && showExpandChevron) {
                    Canvas(
                        modifier = Modifier
                            .size(CHEVRON_SIZE)
                            .graphicsLayer { rotationZ = chevronRotation }
                    ) {
                        val w = size.width
                        val h = size.height
                        val chevronPath = Path().apply {
                            moveTo(w * 0.18f, h * 0.34f)
                            lineTo(w * 0.50f, h * 0.68f)
                            lineTo(w * 0.82f, h * 0.34f)
                        }
                        drawPath(
                            path = chevronPath,
                            color = palette.accentPrimary,
                            style = Stroke(
                                width = 1.35.dp.toPx(),
                                cap = StrokeCap.Round,
                                join = StrokeJoin.Round
                            )
                        )
                    }
                }
            }
        }
    }
}
