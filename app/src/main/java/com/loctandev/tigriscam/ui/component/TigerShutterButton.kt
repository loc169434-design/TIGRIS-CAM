package com.loctandev.tigriscam.ui.component

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ui.theme.AtelierTheme

private const val DISC_PRESSED_SCALE = 0.91f
private const val DISC_CAPTURING_SCALE = 0.88f
private const val DISC_REST_SCALE = 1f
private val OUTER_RING_STROKE = 2.5.dp
private val RING_INNER_GAP = 4.dp

/**
 * Leica LUX / iOS Pro dual-ring camera shutter (`74.dp` default):
 * - Crisp `2.5.dp` `#F5F5F7` outer ring (switching to `#F5C451` gold when [isLockedOnTarget] or
 *   [isAutoShutterArmed], and `#FF453A` coral-red on active [countdownSeconds]).
 * - Clean `4.dp` dark optical gap.
 * - Smooth `60.dp` `#F5F5F7` inner disc with `0.91f` spring press scale and tactile haptics.
 */
@Composable
fun TigerShutterButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    isCapturing: Boolean = false,
    isLockedOnTarget: Boolean = false,
    isAutoShutterArmed: Boolean = false,
    countdownSeconds: Int? = null,
    size: Dp = 74.dp,
    contentDescription: String = stringResource(id = R.string.accessibility_shutter_button)
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    var isPressed by remember { mutableStateOf(false) }
    val discScale by animateFloatAsState(
        targetValue = when {
            isCapturing -> DISC_CAPTURING_SCALE
            isPressed && enabled -> DISC_PRESSED_SCALE
            else -> DISC_REST_SCALE
        },
        animationSpec = spring(stiffness = 720f),
        label = "shutter_disc_press_scale"
    )

    val ringColor = when {
        !enabled -> palette.hairlineBorder
        countdownSeconds != null -> palette.cinnabarAlert
        isLockedOnTarget || isAutoShutterArmed -> palette.accentPrimary
        else -> palette.ivoryInk
    }

    val coreColor = when {
        !enabled -> palette.metallicSurface
        countdownSeconds != null -> palette.cinnabarAlert
        else -> palette.ivoryInk
    }

    Box(
        modifier = modifier
            .size(size)
            .semantics {
                this.contentDescription = contentDescription
                this.role = Role.Button
            }
            .pointerInput(enabled, hapticsEnabled, onClick) {
                if (!enabled) return@pointerInput
                detectTapGestures(
                    onPress = {
                        isPressed = true
                        if (hapticsEnabled) {
                            hapticFeedback.performHapticFeedback(HapticFeedbackType.LongPress)
                        }
                        val released = tryAwaitRelease()
                        isPressed = false
                        if (released) {
                            onClick()
                        }
                    }
                )
            },
        contentAlignment = Alignment.Center
    ) {
        Canvas(modifier = Modifier.size(size)) {
            val outerRadius = this.size.minDimension / 2f
            val center = Offset(x = this.size.width / 2f, y = this.size.height / 2f)
            val strokePx = OUTER_RING_STROKE.toPx()
            val gapPx = RING_INNER_GAP.toPx()
            val ringCenterRadius = outerRadius - strokePx / 2f
            val ringInnerEdge = outerRadius - strokePx
            val baseDiscRadius = (ringInnerEdge - gapPx).coerceAtLeast(outerRadius * 0.65f)

            // Crisp 2.5.dp outer ring
            drawCircle(
                color = ringColor,
                radius = ringCenterRadius,
                center = center,
                style = Stroke(width = strokePx)
            )

            // Smooth inner shutter disc with spring press scale
            drawCircle(
                color = coreColor,
                radius = baseDiscRadius * discScale,
                center = center
            )
        }

        if (countdownSeconds != null) {
            Text(
                text = countdownSeconds.toString(),
                style = textStyles.hudTelemetryLarge,
                color = palette.ivoryInk
            )
        }
    }
}
