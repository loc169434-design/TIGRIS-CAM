package com.loctandev.tigriscam.ui.theme

import androidx.compose.foundation.shape.CutCornerShape
import androidx.compose.material3.Shapes
import androidx.compose.runtime.Composable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

const val DEFAULT_CUSTOM_HUE = 46f
const val MIN_CUSTOM_HUE = 0f
const val MAX_CUSTOM_HUE = 360f
val CHAMFER_CORNER_SIZE = 5.dp
val HAIRLINE_BORDER_WIDTH = 1.dp

/**
 * Available metallic accent presets for the "Hắc Hổ Kim Thủy" design system.
 */
enum class AtelierAccent {
    BLACK_TIGER_GOLD,
    WHITE_TIGER_TITAN,
    CINNABAR_RED,
    JADE_EMERALD,
    CUSTOM_HUE
}

/**
 * Viewfinder composition overlay grid styles configurable in Atelier Theme Studio.
 */
enum class GridOverlayStyle {
    NONE,
    RULE_OF_THIRDS,
    GOLDEN_RATIO,
    CROSSHAIR
}

/**
 * Dark mechanical surface finishes for background and control panels.
 */
enum class AtelierSurfaceStyle {
    OBSIDIAN_INK,
    TITANIUM_SLATE,
    CARBON_MATTE
}

/**
 * Persistent user customization state for the Custom Atelier Theme Engine.
 */
data class AtelierThemeConfig(
    val accent: AtelierAccent = AtelierAccent.BLACK_TIGER_GOLD,
    val customHue: Float = DEFAULT_CUSTOM_HUE,
    val gridOverlayStyle: GridOverlayStyle = GridOverlayStyle.RULE_OF_THIRDS,
    val surfaceStyle: AtelierSurfaceStyle = AtelierSurfaceStyle.OBSIDIAN_INK,
    val hapticsEnabled: Boolean = true
)

/**
 * Complete resolved semantic palette for the active [AtelierThemeConfig].
 */
data class AtelierPalette(
    val obsidian: Color,
    val deepSlate: Color,
    val metallicSurface: Color,
    val elevatedSurface: Color,
    val hairlineBorder: Color,
    val accentPrimary: Color,
    val accentSecondary: Color,
    val accentMuted: Color,
    val onAccent: Color,
    val cinnabarAlert: Color,
    val ivoryInk: Color,
    val warmAsh: Color,
    val mutedSteel: Color
)

/**
 * Resolves an [AtelierPalette] deterministically from [config].
 */
fun resolveAtelierPalette(config: AtelierThemeConfig): AtelierPalette {
    val accentColors = deriveAccentColors(
        accent = config.accent,
        customHue = config.customHue
    )
    return when (config.surfaceStyle) {
        AtelierSurfaceStyle.OBSIDIAN_INK -> AtelierPalette(
            obsidian = TigrisColors.OBSIDIAN,
            deepSlate = TigrisColors.DEEP_SLATE,
            metallicSurface = TigrisColors.METALLIC_SURFACE,
            elevatedSurface = TigrisColors.ELEVATED_SLATE,
            hairlineBorder = TigrisColors.HAIRLINE_BORDER,
            accentPrimary = accentColors.primary,
            accentSecondary = accentColors.secondary,
            accentMuted = accentColors.muted,
            onAccent = accentColors.onAccent,
            cinnabarAlert = TigrisColors.CINNABAR_RED,
            ivoryInk = TigrisColors.IVORY_INK,
            warmAsh = TigrisColors.WARM_ASH,
            mutedSteel = TigrisColors.MUTED_STEEL
        )

        AtelierSurfaceStyle.TITANIUM_SLATE -> AtelierPalette(
            obsidian = TigrisColors.TITANIUM_OBSIDIAN,
            deepSlate = TigrisColors.TITANIUM_DEEP_SLATE,
            metallicSurface = TigrisColors.TITANIUM_METALLIC,
            elevatedSurface = TigrisColors.TITANIUM_ELEVATED,
            hairlineBorder = TigrisColors.TITANIUM_BORDER,
            accentPrimary = accentColors.primary,
            accentSecondary = accentColors.secondary,
            accentMuted = accentColors.muted,
            onAccent = accentColors.onAccent,
            cinnabarAlert = TigrisColors.CINNABAR_RED,
            ivoryInk = TigrisColors.IVORY_INK,
            warmAsh = TigrisColors.WARM_ASH,
            mutedSteel = TigrisColors.MUTED_STEEL
        )

        AtelierSurfaceStyle.CARBON_MATTE -> AtelierPalette(
            obsidian = TigrisColors.CARBON_OBSIDIAN,
            deepSlate = TigrisColors.CARBON_DEEP_SLATE,
            metallicSurface = TigrisColors.CARBON_METALLIC,
            elevatedSurface = TigrisColors.CARBON_ELEVATED,
            hairlineBorder = TigrisColors.CARBON_BORDER,
            accentPrimary = accentColors.primary,
            accentSecondary = accentColors.secondary,
            accentMuted = accentColors.muted,
            onAccent = accentColors.onAccent,
            cinnabarAlert = TigrisColors.CINNABAR_RED,
            ivoryInk = TigrisColors.IVORY_INK,
            warmAsh = TigrisColors.WARM_ASH,
            mutedSteel = TigrisColors.MUTED_STEEL
        )
    }
}

val ChamferedShape = CutCornerShape(CHAMFER_CORNER_SIZE)

val TigrisShapes = Shapes(
    extraSmall = CutCornerShape(3.dp),
    small = ChamferedShape,
    medium = ChamferedShape,
    large = ChamferedShape,
    extraLarge = CutCornerShape(8.dp)
)

val LocalAtelierPalette = staticCompositionLocalOf {
    resolveAtelierPalette(AtelierThemeConfig())
}

val LocalAtelierThemeConfig = staticCompositionLocalOf {
    AtelierThemeConfig()
}

val LocalTigrisTextStyles = staticCompositionLocalOf {
    DefaultTigrisTextStyles
}

/**
 * Convenience accessor for active Hắc Hổ Kim Thủy tokens inside Composables.
 */
object AtelierTheme {
    val palette: AtelierPalette
        @Composable
        @ReadOnlyComposable
        get() = LocalAtelierPalette.current

    val config: AtelierThemeConfig
        @Composable
        @ReadOnlyComposable
        get() = LocalAtelierThemeConfig.current

    val textStyles: TigrisTextStyles
        @Composable
        @ReadOnlyComposable
        get() = LocalTigrisTextStyles.current
}
