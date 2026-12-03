package com.loctandev.tigriscam.ui.theme

import androidx.compose.ui.graphics.Color
import kotlin.math.abs
import kotlin.math.pow

/**
 * Core optical flagship camera color tokens inspired by iPhone 16 Pro Camera, Leica LUX,
 * Dazz Cam, and Xingtu.
 */
object TigrisColors {
    // Primary OLED & smoked dark glass surfaces
    val OBSIDIAN = Color(0xFF050507)
    val DEEP_SLATE = Color(0xFF121317)
    val METALLIC_SURFACE = Color(0xFF1C1E24)
    val ELEVATED_SLATE = Color(0xFF262932)
    val HAIRLINE_BORDER = Color(0x22FFFFFF)

    // Surface finish variants
    val TITANIUM_OBSIDIAN = Color(0xFF07080C)
    val TITANIUM_DEEP_SLATE = Color(0xFF141720)
    val TITANIUM_METALLIC = Color(0xFF1E222E)
    val TITANIUM_ELEVATED = Color(0xFF282E3C)
    val TITANIUM_BORDER = Color(0x26FFFFFF)

    val CARBON_OBSIDIAN = Color(0xFF08080A)
    val CARBON_DEEP_SLATE = Color(0xFF15161A)
    val CARBON_METALLIC = Color(0xFF1F2127)
    val CARBON_ELEVATED = Color(0xFF2A2C34)
    val CARBON_BORDER = Color(0x24FFFFFF)

    // Default Leica Champagne / iOS Camera Pro Amber accents
    val BRUSHED_GOLD = Color(0xFFF5C451)
    val BURNED_AMBER = Color(0xFFFFD670)
    val MUTED_SAND = Color(0xFFA6905E)

    // Preset Metal Accents
    val WHITE_TIGER_SILVER = Color(0xFFE5E5EA)
    val WHITE_TIGER_STEEL = Color(0xFFAEAEB2)
    val WHITE_TIGER_MUTED = Color(0xFF7C7C82)

    val CINNABAR_RED = Color(0xFFFF453A)
    val CINNABAR_EMBER = Color(0xFFFF6961)
    val CINNABAR_MUTED = Color(0xFFA84C46)

    val JADE_EMERALD = Color(0xFF34C78A)
    val JADE_HIGHLIGHT = Color(0xFF5CE0A8)
    val JADE_MUTED = Color(0xFF639480)

    // Optical Ink & Neutral Readouts
    val IVORY_INK = Color(0xFFF5F5F7)
    val WARM_ASH = Color(0xFF98989F)
    val MUTED_STEEL = Color(0xFF686B75)
}

/**
 * Resolved accent palette derived from an [AtelierAccent] preset or custom hue angle.
 */
data class AtelierAccentColors(
    val primary: Color,
    val secondary: Color,
    val muted: Color,
    val onAccent: Color
)

private const val FULL_HUE_DEGREES = 360f
private const val HUE_SECTOR_DEGREES = 60f
private const val CUSTOM_PRIMARY_SATURATION = 0.68f
private const val CUSTOM_PRIMARY_LIGHTNESS = 0.58f
private const val CUSTOM_SECONDARY_SATURATION = 0.76f
private const val CUSTOM_SECONDARY_LIGHTNESS = 0.66f
private const val CUSTOM_MUTED_SATURATION = 0.30f
private const val CUSTOM_MUTED_LIGHTNESS = 0.48f
private const val HUE_SECONDARY_SHIFT = 8f
private const val ON_ACCENT_LUMINANCE_THRESHOLD = 0.32

/**
 * Derives primary, secondary, muted, and contrast ink colors for [accent].
 *
 * Uses pure Kotlin HSL math so accent derivation can be verified deterministically on JVM tests.
 */
fun deriveAccentColors(accent: AtelierAccent, customHue: Float): AtelierAccentColors =
    when (accent) {
        AtelierAccent.BLACK_TIGER_GOLD -> AtelierAccentColors(
            primary = TigrisColors.BRUSHED_GOLD,
            secondary = TigrisColors.BURNED_AMBER,
            muted = TigrisColors.MUTED_SAND,
            onAccent = TigrisColors.OBSIDIAN
        )

        AtelierAccent.WHITE_TIGER_TITAN -> AtelierAccentColors(
            primary = TigrisColors.WHITE_TIGER_SILVER,
            secondary = TigrisColors.WHITE_TIGER_STEEL,
            muted = TigrisColors.WHITE_TIGER_MUTED,
            onAccent = TigrisColors.OBSIDIAN
        )

        AtelierAccent.CINNABAR_RED -> AtelierAccentColors(
            primary = TigrisColors.CINNABAR_RED,
            secondary = TigrisColors.CINNABAR_EMBER,
            muted = TigrisColors.CINNABAR_MUTED,
            onAccent = TigrisColors.IVORY_INK
        )

        AtelierAccent.JADE_EMERALD -> AtelierAccentColors(
            primary = TigrisColors.JADE_EMERALD,
            secondary = TigrisColors.JADE_HIGHLIGHT,
            muted = TigrisColors.JADE_MUTED,
            onAccent = TigrisColors.OBSIDIAN
        )

        AtelierAccent.CUSTOM_HUE -> {
            val clampedHue = customHue.coerceIn(0f, FULL_HUE_DEGREES)
            val secondaryHue = (clampedHue + HUE_SECONDARY_SHIFT) % FULL_HUE_DEGREES
            val primary = hslToColor(
                hue = clampedHue,
                saturation = CUSTOM_PRIMARY_SATURATION,
                lightness = CUSTOM_PRIMARY_LIGHTNESS
            )
            val secondary = hslToColor(
                hue = secondaryHue,
                saturation = CUSTOM_SECONDARY_SATURATION,
                lightness = CUSTOM_SECONDARY_LIGHTNESS
            )
            val muted = hslToColor(
                hue = clampedHue,
                saturation = CUSTOM_MUTED_SATURATION,
                lightness = CUSTOM_MUTED_LIGHTNESS
            )
            val onAccent = if (relativeLuminance(primary) >= ON_ACCENT_LUMINANCE_THRESHOLD) {
                TigrisColors.OBSIDIAN
            } else {
                TigrisColors.IVORY_INK
            }
            AtelierAccentColors(
                primary = primary,
                secondary = secondary,
                muted = muted,
                onAccent = onAccent
            )
        }
    }

/**
 * Converts HSL coordinates ([hue] in `0f..360f`, [saturation] and [lightness] in `0f..1f`)
 * to a Compose [Color] without Android framework dependencies.
 */
fun hslToColor(hue: Float, saturation: Float, lightness: Float): Color {
    val h = ((hue % FULL_HUE_DEGREES) + FULL_HUE_DEGREES) % FULL_HUE_DEGREES
    val s = saturation.coerceIn(0f, 1f)
    val l = lightness.coerceIn(0f, 1f)

    val chroma = (1f - abs(2f * l - 1f)) * s
    val sector = h / HUE_SECTOR_DEGREES
    val x = chroma * (1f - abs(sector % 2f - 1f))
    val m = l - chroma / 2f

    val (rPrime, gPrime, bPrime) = when {
        sector < 1f -> Triple(chroma, x, 0f)
        sector < 2f -> Triple(x, chroma, 0f)
        sector < 3f -> Triple(0f, chroma, x)
        sector < 4f -> Triple(0f, x, chroma)
        sector < 5f -> Triple(x, 0f, chroma)
        else -> Triple(chroma, 0f, x)
    }

    return Color(
        red = (rPrime + m).coerceIn(0f, 1f),
        green = (gPrime + m).coerceIn(0f, 1f),
        blue = (bPrime + m).coerceIn(0f, 1f),
        alpha = 1f
    )
}

/**
 * Computes WCAG 2.1 relative luminance (`0.0..1.0`) for contrast selection.
 */
fun relativeLuminance(color: Color): Double {
    fun linearize(channel: Float): Double {
        val c = channel.toDouble()
        return if (c <= 0.03928) {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).pow(2.4)
        }
    }

    return 0.2126 * linearize(color.red) +
        0.7152 * linearize(color.green) +
        0.0722 * linearize(color.blue)
}
