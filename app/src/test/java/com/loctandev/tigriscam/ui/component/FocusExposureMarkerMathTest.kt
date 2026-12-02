package com.loctandev.tigriscam.ui.component

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusExposureMarkerMathTest {

    @Test
    fun calculateEvFromVerticalDrag_dragUp_increasesBrightnessTowardMax() {
        val result = calculateEvFromVerticalDrag(
            currentEv = 0f,
            dragDeltaY = -25f,
            trackHeightPx = 100f
        )

        assertEquals(1.0f, result, 0.001f)
        assertTrue(result > 0f)
    }

    @Test
    fun calculateEvFromVerticalDrag_dragDown_decreasesBrightnessTowardMin() {
        val result = calculateEvFromVerticalDrag(
            currentEv = 0.5f,
            dragDeltaY = 50f,
            trackHeightPx = 100f
        )

        assertEquals(-1.5f, result, 0.001f)
        assertTrue(result < 0.5f)
    }

    @Test
    fun calculateEvFromVerticalDrag_excessiveDrag_clampsWithinBounds() {
        val maxClamped = calculateEvFromVerticalDrag(
            currentEv = 1.5f,
            dragDeltaY = -500f,
            trackHeightPx = 100f
        )
        val minClamped = calculateEvFromVerticalDrag(
            currentEv = -1.5f,
            dragDeltaY = 500f,
            trackHeightPx = 100f
        )

        assertEquals(MAX_EV_VALUE, maxClamped, 0.001f)
        assertEquals(MIN_EV_VALUE, minClamped, 0.001f)
    }

    @Test
    fun calculateEvFromVerticalDrag_zeroTrackHeight_returnsClampedCurrentEv() {
        val result = calculateEvFromVerticalDrag(
            currentEv = 3.5f,
            dragDeltaY = -40f,
            trackHeightPx = 0f
        )

        assertEquals(MAX_EV_VALUE, result, 0.001f)
    }

    @Test
    fun evToSliderTopFraction_minZeroMax_mapsBottomCenterTop() {
        assertEquals(1f, evToSliderTopFraction(MIN_EV_VALUE), 0.001f)
        assertEquals(0.5f, evToSliderTopFraction(0f), 0.001f)
        assertEquals(0f, evToSliderTopFraction(MAX_EV_VALUE), 0.001f)
    }
}
