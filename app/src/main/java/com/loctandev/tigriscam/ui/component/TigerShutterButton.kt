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

private const val TIGER_TICK_COUNT = 36
private const val TIGER_STRIPE_MAJOR_INTERVAL = 3
private const val SHUTTER_PRESSED_SCALE = 0.92f
private const val SHUTTER_REST_SCALE = 1f
private const val OUTER_RING_STROKE_DP = 2f
private const val INNER_RING_STROKE_DP = 2f
private const val COUNTDOWN_STROKE_DP = 3f

/**
 * Mechanical concentric camera shutter ring inspired by Leica/Hasselblad brass actuators,
 * engraved with alternating tiger-stripe tick marks and tactile haptic feedback on press.
 */
@Composable
fun TigerShutterButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    isCapturing: Boolean = false,
    isLockedOnTarget: Boolean = false,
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

    val outerRingColor = when {
        !enabled -> palette.hairlineBorder
        countdownSeconds != null -> palette.cinnabarAlert
        isLockedOnTarget -> palette.accentPrimary
        else -> palette.hairlineBorder
    }

    val coreColor = when {
        !enabled -> palette.metallicSurface
        countdownSeconds != null -> palette.cinnabarAlert
        isCapturing -> palette.accentSecondary
        isLockedOnTarget -> palette.accentPrimary
        else -> palette.ivoryInk
    }

    val tickPrimaryColor = if (isLockedOnTarget) palette.accentPrimary else palette.accentMuted
    val tickSecondaryColor = palette.hairlineBorder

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

            // Recessed obsidian bezel housing
            drawCircle(
                color = palette.deepSlate,
                radius = radius - 1.dp.toPx(),
                center = center
            )

            // Outer hairline metallic bezel
            drawCircle(
                color = outerRingColor,
                radius = radius - 1.dp.toPx(),
                center = center,
                style = Stroke(width = OUTER_RING_STROKE_DP.dp.toPx())
            )

            // Engraved tiger-stripe radial knurl ticks around concentric shutter ring
            val tickOuterRadius = radius - 4.dp.toPx()
            for (index in 0 until TIGER_TICK_COUNT) {
                val isMajorStripe = index % TIGER_STRIPE_MAJOR_INTERVAL == 0
                val angleRad = (index * (360.0 / TIGER_TICK_COUNT)) * (PI / 180.0)
                val stripeAngleOffset = if (isMajorStripe) 0.04 else 0.0
                val tickLength = if (isMajorStripe) 7.dp.toPx() else 4.dp.toPx()
                val tickInnerRadius = tickOuterRadius - tickLength

                val start = Offset(
                    x = center.x + (tickInnerRadius * cos(angleRad)).toFloat(),
                    y = center.y + (tickInnerRadius * sin(angleRad)).toFloat()
                )
                val end = Offset(
                    x = center.x + (tickOuterRadius * cos(angleRad + stripeAngleOffset)).toFloat(),
                    y = center.y + (tickOuterRadius * sin(angleRad + stripeAngleOffset)).toFloat()
                )

                drawLine(
                    color = if (isMajorStripe) tickPrimaryColor else tickSecondaryColor,
                    start = start,
                    end = end,
                    strokeWidth = if (isMajorStripe) 1.5.dp.toPx() else 1.dp.toPx(),
                    cap = StrokeCap.Butt
                )
            }

            // Inner metallic collar ring
            val innerCollarRadius = radius * 0.72f
            drawCircle(
                color = palette.obsidian,
                radius = innerCollarRadius,
                center = center
            )
            drawCircle(
                color = if (countdownSeconds !=
                    null
                ) {
                    palette.cinnabarAlert
                } else {
                    palette.accentPrimary
                },
                radius = innerCollarRadius,
                center = center,
                style = Stroke(
                    width = if (countdownSeconds != null) {
                        COUNTDOWN_STROKE_DP.dp.toPx()
                    } else {
                        INNER_RING_STROKE_DP.dp.toPx()
                    }
                )
            )

            // Central mechanical shutter plunger disc
            drawCircle(
                color = coreColor,
                radius = radius * 0.56f,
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
