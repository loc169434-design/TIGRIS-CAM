package com.loctandev.tigriscam.ui.theme

import androidx.compose.ui.graphics.Color
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AtelierThemeDerivationTest {

    @Test
    fun deriveAccentColors_blackTigerGold_returnsBrushedGoldPalette() {
        val result = deriveAccentColors(
            accent = AtelierAccent.BLACK_TIGER_GOLD,
            customHue = 180f
        )

        assertEquals(Color(0xFFD4AF37), result.primary)
        assertEquals(Color(0xFFE5A93C), result.secondary)
        assertEquals(Color(0xFF9E8C6C), result.muted)
        assertEquals(TigrisColors.OBSIDIAN, result.onAccent)
    }

    @Test
    fun deriveAccentColors_whiteTigerTitan_returnsTitaniumSilverPalette() {
        val result = deriveAccentColors(
            accent = AtelierAccent.WHITE_TIGER_TITAN,
            customHue = 0f
        )

        assertEquals(TigrisColors.WHITE_TIGER_SILVER, result.primary)
        assertEquals(TigrisColors.WHITE_TIGER_STEEL, result.secondary)
        assertEquals(TigrisColors.WHITE_TIGER_MUTED, result.muted)
        assertEquals(TigrisColors.OBSIDIAN, result.onAccent)
    }

    @Test
    fun deriveAccentColors_cinnabarRed_returnsCinnabarWithIvoryInk() {
        val result = deriveAccentColors(
            accent = AtelierAccent.CINNABAR_RED,
            customHue = 0f
        )

        assertEquals(Color(0xFFD94E34), result.primary)
        assertEquals(TigrisColors.CINNABAR_EMBER, result.secondary)
        assertEquals(TigrisColors.IVORY_INK, result.onAccent)
    }

    @Test
    fun deriveAccentColors_jadeEmerald_returnsJadePalette() {
        val result = deriveAccentColors(
            accent = AtelierAccent.JADE_EMERALD,
            customHue = 0f
        )

        assertEquals(TigrisColors.JADE_EMERALD, result.primary)
        assertEquals(TigrisColors.JADE_HIGHLIGHT, result.secondary)
        assertEquals(TigrisColors.JADE_MUTED, result.muted)
    }

    @Test
    fun deriveAccentColors_customHueOutOfBounds_clampsWithinZeroTo360() {
        val belowZero = deriveAccentColors(AtelierAccent.CUSTOM_HUE, customHue = -45f)
        val atZero = deriveAccentColors(AtelierAccent.CUSTOM_HUE, customHue = 0f)
        val aboveMax = deriveAccentColors(AtelierAccent.CUSTOM_HUE, customHue = 520f)
        val atMax = deriveAccentColors(AtelierAccent.CUSTOM_HUE, customHue = 360f)

        assertEquals(atZero.primary, belowZero.primary)
        assertEquals(atMax.primary, aboveMax.primary)
    }

    @Test
    fun deriveAccentColors_customHueDistinctAngles_producesDistinctPrimaryColors() {
        val amber = deriveAccentColors(AtelierAccent.CUSTOM_HUE, customHue = 40f)
        val jade = deriveAccentColors(AtelierAccent.CUSTOM_HUE, customHue = 155f)
        val crimson = deriveAccentColors(AtelierAccent.CUSTOM_HUE, customHue = 5f)

        assertNotEquals(amber.primary, jade.primary)
        assertNotEquals(jade.primary, crimson.primary)
        assertNotEquals(amber.primary, amber.secondary)
    }

    @Test
    fun resolveAtelierPalette_obsidianInkDefault_matchesHacHoKimThuyHexTokens() {
        val palette = resolveAtelierPalette(AtelierThemeConfig())

        assertEquals(Color(0xFF08090C), palette.obsidian)
        assertEquals(Color(0xFF11141B), palette.deepSlate)
        assertEquals(Color(0xFF191C24), palette.metallicSurface)
        assertEquals(Color(0xFF2A2E39), palette.hairlineBorder)
        assertEquals(Color(0xFFD4AF37), palette.accentPrimary)
        assertEquals(Color(0xFFE5A93C), palette.accentSecondary)
        assertEquals(Color(0xFF9E8C6C), palette.accentMuted)
        assertEquals(Color(0xFFD94E34), palette.cinnabarAlert)
    }

    @Test
    fun resolveAtelierPalette_differentSurfaceStyles_updatesSurfaceTokensOnly() {
        val obsidianPalette = resolveAtelierPalette(
            AtelierThemeConfig(surfaceStyle = AtelierSurfaceStyle.OBSIDIAN_INK)
        )
        val titaniumPalette = resolveAtelierPalette(
            AtelierThemeConfig(surfaceStyle = AtelierSurfaceStyle.TITANIUM_SLATE)
        )

        assertNotEquals(obsidianPalette.deepSlate, titaniumPalette.deepSlate)
        assertEquals(obsidianPalette.accentPrimary, titaniumPalette.accentPrimary)
    }

    @Test
    fun hslToColor_primaryHueAngles_mapsRedGreenBlueCorrectly() {
        val red = hslToColor(hue = 0f, saturation = 1f, lightness = 0.5f)
        val green = hslToColor(hue = 120f, saturation = 1f, lightness = 0.5f)
        val blue = hslToColor(hue = 240f, saturation = 1f, lightness = 0.5f)

        assertTrue(red.red > 0.99f && red.green < 0.01f && red.blue < 0.01f)
        assertTrue(green.green > 0.99f && green.red < 0.01f && green.blue < 0.01f)
        assertTrue(blue.blue > 0.99f && blue.red < 0.01f && blue.green < 0.01f)
    }
}
