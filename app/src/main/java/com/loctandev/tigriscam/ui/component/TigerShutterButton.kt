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
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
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
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

private const val CAPTURE_TICK_COUNT = 24
private const val CAPTURE_STRIPE_MAJOR_INTERVAL = 3
private const val SHUTTER_PRESSED_SCALE = 0.92f
private const val SHUTTER_REST_SCALE = 1f
private const val OUTER_RING_STROKE_DP = 2f
private const val CAPTURE_TICK_ALPHA = 0.45f
private const val CORE_DISC_RATIO = 0.78f

/**
 * Minimal Leica-inspired camera shutter actuator: solid ivory disc inside one thin gold ring,
 * revealing faint tiger-stripe ticks only while [isCapturing]. Includes press scale and haptics.
 */
@Composable
fun TigerShutterButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    isCapturing: Boolean = false,
    @Suppress("UNUSED_PARAMETER") isLockedOnTarget: Boolean = false,
    countdownSeconds: Int? = null,
    size: Dp = 76.dp,
    contentDescription: String = stringResource(id = R.string.accessibility_shutter_button)
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    var isPressed by remember { mutableStateOf(false) }
    val scale by animateFloatAsState(
        targetValue = if (isPressed && enabled) SHUTTER_PRESSED_SCALE else SHUTTER_REST_SCALE,
        animationSpec = spring(stiffness = 700f),
        label = "shutter_press_scale"
    )

    val ringColor = when {
        !enabled -> palette.hairlineBorder
        countdownSeconds != null -> palette.cinnabarAlert
        else -> palette.accentPrimary
    }

    val coreColor = when {
        !enabled -> palette.metallicSurface
        countdownSeconds != null -> palette.cinnabarAlert
        else -> palette.ivoryInk
    }

    val tickColor = palette.accentPrimary.copy(alpha = CAPTURE_TICK_ALPHA)

    Box(
        modifier = modifier
            .size(size)
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
            }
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
            val radius = this.size.minDimension / 2f
            val center = Offset(x = this.size.width / 2f, y = this.size.height / 2f)
            val ringRadius = radius - 1.dp.toPx()
            val discRadius = radius * CORE_DISC_RATIO

            // One thin gold ring
            drawCircle(
                color = ringColor,
                radius = ringRadius,
                center = center,
                style = Stroke(width = OUTER_RING_STROKE_DP.dp.toPx())
            )

            // Faint stripe ticks only while capturing
            if (isCapturing) {
                val tickOuterRadius = ringRadius - 2.dp.toPx()
                for (index in 0 until CAPTURE_TICK_COUNT) {
                    val isMajor = index % CAPTURE_STRIPE_MAJOR_INTERVAL == 0
                    val angleRad = (index * (360.0 / CAPTURE_TICK_COUNT)) * (PI / 180.0)
                    val tickLength = if (isMajor) 4.5.dp.toPx() else 2.5.dp.toPx()
                    val tickInnerRadius = (tickOuterRadius - tickLength).coerceAtLeast(discRadius)

                    drawLine(
                        color = tickColor,
                        start = Offset(
                            x = center.x + (tickInnerRadius * cos(angleRad)).toFloat(),
                            y = center.y + (tickInnerRadius * sin(angleRad)).toFloat()
                        ),
                        end = Offset(
                            x = center.x + (tickOuterRadius * cos(angleRad)).toFloat(),
                            y = center.y + (tickOuterRadius * sin(angleRad)).toFloat()
                        ),
                        strokeWidth = if (isMajor) 1.5.dp.toPx() else 1.dp.toPx(),
                        cap = StrokeCap.Round
                    )
                }
            }

            // Solid ivory shutter disc
            drawCircle(
                color = coreColor,
                radius = discRadius,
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
