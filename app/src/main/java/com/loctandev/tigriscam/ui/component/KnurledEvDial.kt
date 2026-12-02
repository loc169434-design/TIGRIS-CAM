package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

enum class KnurledDialOrientation {
    HORIZONTAL,
    VERTICAL
}

const val MIN_EV_VALUE = -2.0f
const val MAX_EV_VALUE = 2.0f
const val EV_STEP = 0.1f
private const val EV_STEP_COUNT = 40
private const val MAJOR_TICK_STEP_INTERVAL = 10
private const val PIXELS_PER_DETENT = 18f

/**
 * Formats an exposure compensation value in stops (`-2.0f..+2.0f`) for tabular HUD display.
 */
fun formatEvReadout(ev: Float): String {
    val snapped = snapEvToDetent(ev)
    val prefix = if (snapped > 0f) "+" else ""
    return String.format(Locale.US, "%s%.1f EV", prefix, snapped)
}

/**
 * Clamps and quantizes [ev] to the nearest [EV_STEP] detent within `-2.0f..+2.0f`.
 */
fun snapEvToDetent(ev: Float): Float {
    val clamped = ev.coerceIn(MIN_EV_VALUE, MAX_EV_VALUE)
    val steps = (clamped / EV_STEP).roundToInt()
    val rounded = steps * EV_STEP
    return if (abs(rounded) < 0.05f) 0f else rounded
}

/**
 * Mechanical exposure compensation wheel (`-2.0f..+2.0f` EV) with engraved knurled ticks,
 * center indicator needle, detent snapping, and tactile haptic clicks on every tick crossed.
 *
 * Double-tap resets exposure compensation to `0.0 EV`.
 */
@Composable
fun KnurledEvDial(
    evValue: Float,
    onEvChange: (Float) -> Unit,
    modifier: Modifier = Modifier,
    orientation: KnurledDialOrientation = KnurledDialOrientation.HORIZONTAL,
    enabled: Boolean = true,
    contentDescription: String = stringResource(id = R.string.accessibility_ev_dial)
) {
    val palette = AtelierTheme.palette
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val currentEv by rememberUpdatedState(snapEvToDetent(evValue))
    val currentOnEvChange by rememberUpdatedState(onEvChange)
    var accumulatedDragPx by remember { mutableFloatStateOf(0f) }

    val formattedEv = formatEvReadout(currentEv)

    val wheelModifier = Modifier
        .semantics {
            this.contentDescription = contentDescription
            this.stateDescription = formattedEv
        }
        .pointerInput(enabled, orientation, hapticsEnabled) {
            if (!enabled) return@pointerInput
            detectTapGestures(
                onDoubleTap = {
                    if (currentEv != 0f) {
                        if (hapticsEnabled) {
                            hapticFeedback.performHapticFeedback(HapticFeedbackType.LongPress)
                        }
                        currentOnEvChange(0f)
                    }
                }
            )
        }
        .pointerInput(enabled, orientation, hapticsEnabled) {
            if (!enabled) return@pointerInput
            detectDragGestures(
                onDragStart = { accumulatedDragPx = 0f },
                onDragEnd = { accumulatedDragPx = 0f },
                onDragCancel = { accumulatedDragPx = 0f },
                onDrag = { change, dragAmount ->
                    change.consume()
                    val deltaPx = when (orientation) {
                        KnurledDialOrientation.HORIZONTAL -> -dragAmount.x
                        KnurledDialOrientation.VERTICAL -> -dragAmount.y
                    }
                    accumulatedDragPx += deltaPx
                    val detentShift = (accumulatedDragPx / PIXELS_PER_DETENT).toInt()
                    if (detentShift != 0) {
                        accumulatedDragPx -= detentShift * PIXELS_PER_DETENT
                        val nextEv = snapEvToDetent(currentEv + detentShift * EV_STEP)
                        if (nextEv != currentEv) {
                            if (hapticsEnabled) {
                                hapticFeedback.performHapticFeedback(
                                    HapticFeedbackType.TextHandleMove
                                )
                            }
                            currentOnEvChange(nextEv)
                        }
                    }
                }
            )
        }

    ChamferedSurface(
        modifier = modifier,
        color = palette.deepSlate,
        borderColor = if (currentEv != 0f) palette.accentMuted else palette.hairlineBorder,
        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
    ) {
        when (orientation) {
            KnurledDialOrientation.HORIZONTAL -> {
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        HudTelemetryText(
                            label = "EV",
                            value = formattedEv,
                            size = HudTelemetrySize.MEDIUM,
                            isHighlighted = currentEv != 0f
                        )
                        HudTelemetryText(
                            value = "-2  ·  0  ·  +2",
                            size = HudTelemetrySize.SMALL,
                            valueColor = palette.mutedSteel
                        )
                    }
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(28.dp)
                            .then(wheelModifier)
                    ) {
                        KnurledDialTrackCanvas(
                            evValue = currentEv,
                            orientation = KnurledDialOrientation.HORIZONTAL,
                            modifier = Modifier.fillMaxSize()
                        )
                    }
                }
            }

            KnurledDialOrientation.VERTICAL -> {
                Column(
                    modifier = Modifier
                        .width(64.dp)
                        .padding(vertical = 2.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    HudTelemetryText(
                        value = formattedEv,
                        size = HudTelemetrySize.SMALL,
                        isHighlighted = currentEv != 0f
                    )
                    Box(
                        modifier = Modifier
                            .width(40.dp)
                            .fillMaxHeight()
                            .then(wheelModifier)
                    ) {
                        KnurledDialTrackCanvas(
                            evValue = currentEv,
                            orientation = KnurledDialOrientation.VERTICAL,
                            modifier = Modifier.fillMaxSize()
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun KnurledDialTrackCanvas(
    evValue: Float,
    orientation: KnurledDialOrientation,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val normalizedOffset = (evValue / MAX_EV_VALUE).coerceIn(-1f, 1f)

    Canvas(modifier = modifier) {
        val width = size.width
        val height = size.height
        val centerX = width / 2f
        val centerY = height / 2f

        val tickSpacing = when (orientation) {
            KnurledDialOrientation.HORIZONTAL -> width / (EV_STEP_COUNT * 0.55f)
            KnurledDialOrientation.VERTICAL -> height / (EV_STEP_COUNT * 0.55f)
        }
        val travelOffsetPx = -(evValue / EV_STEP) * tickSpacing

        for (stepIndex in -(EV_STEP_COUNT / 2)..(EV_STEP_COUNT / 2)) {
            val isMajor = stepIndex % MAJOR_TICK_STEP_INTERVAL == 0
            val isZero = stepIndex == 0
            val isMedium = stepIndex % 5 == 0
            val tickColor = when {
                isZero -> palette.accentPrimary
                isMajor -> palette.ivoryInk
                isMedium -> palette.accentMuted
                else -> palette.hairlineBorder
            }
            val strokeWidth = if (isMajor || isZero) 1.6.dp.toPx() else 1.dp.toPx()

            when (orientation) {
                KnurledDialOrientation.HORIZONTAL -> {
                    val x = centerX + stepIndex * tickSpacing + travelOffsetPx
                    if (x in 0f..width) {
                        val tickHeight = when {
                            isZero || isMajor -> height * 0.68f
                            isMedium -> height * 0.48f
                            else -> height * 0.30f
                        }
                        val top = centerY - tickHeight / 2f
                        drawLine(
                            color = tickColor,
                            start = Offset(x, top),
                            end = Offset(x, top + tickHeight),
                            strokeWidth = strokeWidth
                        )
                    }
                }

                KnurledDialOrientation.VERTICAL -> {
                    val y = centerY - stepIndex * tickSpacing - travelOffsetPx
                    if (y in 0f..height) {
                        val tickWidth = when {
                            isZero || isMajor -> width * 0.68f
                            isMedium -> width * 0.48f
                            else -> width * 0.30f
                        }
                        val left = centerX - tickWidth / 2f
                        drawLine(
                            color = tickColor,
                            start = Offset(left, y),
                            end = Offset(left + tickWidth, y),
                            strokeWidth = strokeWidth
                        )
                    }
                }
            }
        }

        // Fixed center Cinnabar/Gold indicator needle
        val needleColor = if (abs(normalizedOffset) > 0.01f) {
            palette.cinnabarAlert
        } else {
            palette.accentPrimary
        }
        when (orientation) {
            KnurledDialOrientation.HORIZONTAL -> {
                drawLine(
                    color = needleColor,
                    start = Offset(centerX, 0f),
                    end = Offset(centerX, height),
                    strokeWidth = 2.dp.toPx()
                )
            }

            KnurledDialOrientation.VERTICAL -> {
                drawLine(
                    color = needleColor,
                    start = Offset(0f, centerY),
                    end = Offset(width, centerY),
                    strokeWidth = 2.dp.toPx()
                )
            }
        }
    }
}
