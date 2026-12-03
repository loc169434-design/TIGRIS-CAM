package com.loctandev.tigriscam.ui.component

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import kotlin.math.roundToInt

private val FOCUS_RETICLE_SIZE = 68.dp
private val FOCUS_RETICLE_SHAPE = RoundedCornerShape(10.dp)
private val FOCUS_RETICLE_BORDER_WIDTH = 1.25.dp
private val SLIDER_TOUCH_WIDTH = 36.dp
private val SLIDER_HEIGHT = 104.dp
private val SLIDER_GAP = 8.dp
private val SLIDER_EDGE_MARGIN = 12.dp
private val SUN_ICON_SIZE = 18.dp
private const val FOCUS_EV_RANGE = MAX_EV_VALUE - MIN_EV_VALUE

/**
 * Computes an updated exposure compensation value (`-2f..+2f`) from a vertical drag delta.
 * Dragging up (`dragDeltaY < 0`) increases brightness toward `+2f`.
 */
internal fun calculateEvFromVerticalDrag(
    currentEv: Float,
    dragDeltaY: Float,
    trackHeightPx: Float
): Float {
    if (trackHeightPx <= 0f) return currentEv.coerceIn(MIN_EV_VALUE, MAX_EV_VALUE)
    val deltaEv = (-dragDeltaY / trackHeightPx) * FOCUS_EV_RANGE
    return (currentEv + deltaEv).coerceIn(MIN_EV_VALUE, MAX_EV_VALUE)
}

/**
 * Maps an exposure compensation value (`-2f..+2f`) to a normalized vertical slider fraction
 * (`0f` = top / `+2f`, `1f` = bottom / `-2f`).
 */
internal fun evToSliderTopFraction(ev: Float): Float {
    val clamped = ev.coerceIn(MIN_EV_VALUE, MAX_EV_VALUE)
    return 1f - ((clamped - MIN_EV_VALUE) / FOCUS_EV_RANGE)
}

/**
 * Tap-to-focus optical rounded reticle (`68.dp`) paired with an iOS-inspired vertical sun
 * brightness slider (`-2f..+2f`). Dragging upward brightens the exposure. Displays no numbers.
 */
@Composable
fun FocusExposureMarker(
    position: Offset,
    ev: Float,
    onEvChange: (Float) -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current
    val density = LocalDensity.current

    val currentEv by rememberUpdatedState(ev.coerceIn(MIN_EV_VALUE, MAX_EV_VALUE))
    val currentOnEvChange by rememberUpdatedState(onEvChange)

    BoxWithConstraints(modifier = modifier.fillMaxSize()) {
        val maxWidthPx = constraints.maxWidth.toFloat()
        val maxHeightPx = constraints.maxHeight.toFloat()
        val boxSizePx = with(density) { FOCUS_RETICLE_SIZE.toPx() }
        val sliderWidthPx = with(density) { SLIDER_TOUCH_WIDTH.toPx() }
        val sliderHeightPx = with(density) { SLIDER_HEIGHT.toPx() }
        val sliderGapPx = with(density) { SLIDER_GAP.toPx() }
        val marginPx = with(density) { SLIDER_EDGE_MARGIN.toPx() }
        val sunSizePx = with(density) { SUN_ICON_SIZE.toPx() }

        val squareLeft = (position.x - boxSizePx / 2f)
            .coerceIn(marginPx, (maxWidthPx - boxSizePx - marginPx).coerceAtLeast(marginPx))
        val squareTop = (position.y - boxSizePx / 2f)
            .coerceIn(marginPx, (maxHeightPx - boxSizePx - marginPx).coerceAtLeast(marginPx))

        val placeSliderOnRight =
            squareLeft + boxSizePx + sliderGapPx + sliderWidthPx <= maxWidthPx - marginPx
        val sliderLeft = if (placeSliderOnRight) {
            squareLeft + boxSizePx + sliderGapPx
        } else {
            (squareLeft - sliderGapPx - sliderWidthPx).coerceAtLeast(0f)
        }
        val sliderTop = (squareTop + (boxSizePx - sliderHeightPx) / 2f)
            .coerceIn(marginPx, (maxHeightPx - sliderHeightPx - marginPx).coerceAtLeast(marginPx))

        // Optical rounded focus reticle
        Box(
            modifier = Modifier
                .offset { IntOffset(squareLeft.roundToInt(), squareTop.roundToInt()) }
                .size(FOCUS_RETICLE_SIZE)
                .border(FOCUS_RETICLE_BORDER_WIDTH, palette.accentPrimary, FOCUS_RETICLE_SHAPE)
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val stroke = 1.25.dp.toPx()
                val tick = 5.dp.toPx()
                val cx = size.width / 2f
                val cy = size.height / 2f
                drawLine(palette.accentPrimary, Offset(cx, 0f), Offset(cx, tick), stroke)
                drawLine(
                    palette.accentPrimary,
                    Offset(cx, size.height - tick),
                    Offset(cx, size.height),
                    stroke
                )
                drawLine(palette.accentPrimary, Offset(0f, cy), Offset(tick, cy), stroke)
                drawLine(
                    palette.accentPrimary,
                    Offset(size.width - tick, cy),
                    Offset(size.width, cy),
                    stroke
                )
            }
        }

        // Vertical sun slider (-2f..+2f, drag up = brighter)
        val usableTrackPx = (sliderHeightPx - sunSizePx).coerceAtLeast(1f)
        val sunTopFraction = evToSliderTopFraction(currentEv)
        val sunOffsetYPx = (sunTopFraction * usableTrackPx).roundToInt()

        Box(
            modifier = Modifier
                .offset { IntOffset(sliderLeft.roundToInt(), sliderTop.roundToInt()) }
                .width(SLIDER_TOUCH_WIDTH)
                .height(SLIDER_HEIGHT)
                .pointerInput(hapticsEnabled) {
                    detectTapGestures { tapOffset ->
                        val tapFraction =
                            ((tapOffset.y - sunSizePx / 2f) / usableTrackPx).coerceIn(0f, 1f)
                        val tappedEv =
                            (MAX_EV_VALUE - tapFraction * FOCUS_EV_RANGE).coerceIn(
                                MIN_EV_VALUE,
                                MAX_EV_VALUE
                            )
                        if (hapticsEnabled) {
                            hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                        currentOnEvChange(tappedEv)
                    }
                }
                .pointerInput(hapticsEnabled) {
                    detectVerticalDragGestures { change, dragAmount ->
                        change.consume()
                        val prevBucket = (currentEv * 4f).roundToInt()
                        val nextEv = calculateEvFromVerticalDrag(
                            currentEv = currentEv,
                            dragDeltaY = dragAmount,
                            trackHeightPx = usableTrackPx
                        )
                        val nextBucket = (nextEv * 4f).roundToInt()
                        if (hapticsEnabled && nextBucket != prevBucket) {
                            hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                        currentOnEvChange(nextEv)
                    }
                }
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val centerX = size.width / 2f
                val trackTop = sunSizePx / 2f
                val trackBottom = size.height - sunSizePx / 2f
                val trackCenter = (trackTop + trackBottom) / 2f
                val sunCenterY = trackTop + sunTopFraction * (trackBottom - trackTop)

                drawLine(
                    color = Color.White.copy(alpha = 0.28f),
                    start = Offset(centerX, trackTop),
                    end = Offset(centerX, trackBottom),
                    strokeWidth = 1.dp.toPx(),
                    cap = StrokeCap.Round
                )
                drawLine(
                    color = palette.accentPrimary,
                    start = Offset(centerX, trackCenter),
                    end = Offset(centerX, sunCenterY),
                    strokeWidth = 1.75.dp.toPx(),
                    cap = StrokeCap.Round
                )
            }

            Icon(
                painter = painterResource(id = R.drawable.ic_sun),
                contentDescription = stringResource(id = R.string.accessibility_ev_dial),
                tint = palette.accentPrimary,
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .offset { IntOffset(0, sunOffsetYPx) }
                    .size(SUN_ICON_SIZE)
            )
        }
    }
}
