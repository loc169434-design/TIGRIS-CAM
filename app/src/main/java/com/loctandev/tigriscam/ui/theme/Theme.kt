package com.loctandev.tigriscam.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider

/**
 * Root Compose theme for TIGRIS CAM using the "Hắc Hổ Kim Thủy" mechanical aesthetic.
 *
 * Keeps [themeConfig] defaulted so existing callers such as `MainActivity` compile untouched.
 */
@Composable
fun TIGRISCAMTheme(
    themeConfig: AtelierThemeConfig = AtelierThemeConfig(),
    content: @Composable () -> Unit
) {
    val palette = resolveAtelierPalette(themeConfig)
    val colorScheme = darkColorScheme(
        primary = palette.accentPrimary,
        onPrimary = palette.onAccent,
        primaryContainer = palette.metallicSurface,
        onPrimaryContainer = palette.accentSecondary,
        secondary = palette.accentSecondary,
        onSecondary = palette.onAccent,
        secondaryContainer = palette.deepSlate,
        onSecondaryContainer = palette.ivoryInk,
        tertiary = palette.accentMuted,
        onTertiary = palette.obsidian,
        background = palette.obsidian,
        onBackground = palette.ivoryInk,
        surface = palette.deepSlate,
        onSurface = palette.ivoryInk,
        surfaceVariant = palette.metallicSurface,
        onSurfaceVariant = palette.warmAsh,
        outline = palette.hairlineBorder,
        outlineVariant = palette.mutedSteel,
        error = palette.cinnabarAlert,
        onError = palette.ivoryInk
    )

    CompositionLocalProvider(
        LocalAtelierPalette provides palette,
        LocalAtelierThemeConfig provides themeConfig,
        LocalTigrisTextStyles provides DefaultTigrisTextStyles
    ) {
        MaterialTheme(
            colorScheme = colorScheme,
            typography = Typography,
            shapes = TigrisShapes,
            content = content
        )
    }
}
