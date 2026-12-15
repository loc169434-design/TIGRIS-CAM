package com.loctandev.tigriscam.capture

import java.util.Calendar
import java.util.TimeZone
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PolaroidFrameRendererTest {

    @Test
    fun computeLayout_classicCream_addsSymmetricBordersAndSignatureBottomChin() {
        val spec = PolaroidGeometry.computeLayout(
            photoWidth = 1080,
            photoHeight = 1440,
            style = PolaroidFrameStyle.CLASSIC_CREAM
        )

        assertEquals(1080, spec.photoWidth)
        assertEquals(1440, spec.photoHeight)
        assertTrue(spec.photoLeft >= 60)
        assertEquals(spec.photoLeft, spec.canvasWidth - spec.photoRight)
        val bottomChin = spec.canvasHeight - spec.photoBottom
        assertTrue(
            "Bottom chin ($bottomChin) must exceed top pad (${spec.photoTop})",
            bottomChin > spec.photoTop * 2
        )
        assertTrue(spec.captionBaselineYPx > spec.photoBottom)
        assertTrue(spec.captionBaselineYPx < spec.canvasHeight)
    }

    @Test
    fun computeLayout_noneStyle_preservesExactOriginalDimensions() {
        val spec = PolaroidGeometry.computeLayout(
            photoWidth = 1200,
            photoHeight = 1600,
            style = PolaroidFrameStyle.NONE
        )

        assertEquals(1200, spec.canvasWidth)
        assertEquals(1600, spec.canvasHeight)
        assertEquals(0, spec.photoLeft)
        assertEquals(0, spec.photoTop)
    }

    @Test
    fun nextStyle_cyclesThroughAllFiveFrameModesAndWrapsBackToNone() {
        var current = PolaroidFrameStyle.NONE
        val visited = mutableListOf<PolaroidFrameStyle>()
        repeat(PolaroidFrameStyle.entries.size) {
            current = current.nextStyle()
            visited.add(current)
        }
        assertEquals(PolaroidFrameStyle.NONE, current)
        assertEquals(PolaroidFrameStyle.entries.size, visited.distinct().size)
    }

    @Test
    fun formatRetroDateStamp_formatsTwoDigitYearMonthDayWithLeadingApostrophe() {
        val cal = Calendar.getInstance(TimeZone.getDefault()).apply {
            set(2026, Calendar.DECEMBER, 24, 20, 30, 0)
        }
        val stamp = PolaroidGeometry.formatRetroDateStamp(cal.timeInMillis)
        assertEquals("'26 12 24", stamp)
    }
}
