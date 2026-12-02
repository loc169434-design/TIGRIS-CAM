package com.loctandev.tigriscam.feature.themestudio

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ui.component.ChamferedButton
import com.loctandev.tigriscam.ui.component.ChamferedButtonStyle
import com.loctandev.tigriscam.ui.component.ChamferedDivider
import com.loctandev.tigriscam.ui.component.ChamferedFilterChip
import com.loctandev.tigriscam.ui.component.ChamferedSurface
import com.loctandev.tigriscam.ui.component.CompositionGridOverlay
import com.loctandev.tigriscam.ui.component.HudTelemetrySize
import com.loctandev.tigriscam.ui.component.HudTelemetryText
import com.loctandev.tigriscam.ui.component.KnurledEvDial
import com.loctandev.tigriscam.ui.component.TigerShutterButton
import com.loctandev.tigriscam.ui.theme.AtelierAccent
import com.loctandev.tigriscam.ui.theme.AtelierSurfaceStyle
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig
import com.loctandev.tigriscam.ui.theme.ChamferedShape
import com.loctandev.tigriscam.ui.theme.GridOverlayStyle
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH
import com.loctandev.tigriscam.ui.theme.MAX_CUSTOM_HUE
import com.loctandev.tigriscam.ui.theme.MIN_CUSTOM_HUE
import com.loctandev.tigriscam.ui.theme.TIGRISCAMTheme
import com.loctandev.tigriscam.ui.theme.deriveAccentColors
import com.loctandev.tigriscam.ui.theme.hslToColor
import java.util.Locale
import kotlin.math.roundToInt

private const val HUE_SPECTRUM_SEGMENTS = 72
private val PREVIEW_FILTERS = listOf(
    "TIGER GOLD 200" to "TG2",
    "OBSIDIAN NOIR" to "OBN",
    "JADE CLASSIC" to "JAD"
)

/**
 * Stateful Custom Atelier Theme Studio screen bound to [ThemeStudioViewModel].
 */
@Composable
fun ThemeStudioScreen(
    viewModel: ThemeStudioViewModel,
    modifier: Modifier = Modifier,
    onNavigateBack: (() -> Unit)? = null
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()

    TIGRISCAMTheme(themeConfig = uiState.config) {
        ThemeStudioContent(
            uiState = uiState,
            onIntent = viewModel::handleIntent,
            onNavigateBack = onNavigateBack,
            modifier = modifier
        )
    }
}

/**
 * Stateless Custom Atelier Theme Studio content displaying a live mechanical viewfinder preview
 * and controls for metal accents, custom hue, surface finishes, grid overlays, and haptics.
 */
@Composable
fun ThemeStudioContent(
    uiState: ThemeStudioUiState,
    onIntent: (ThemeStudioIntent) -> Unit,
    modifier: Modifier = Modifier,
    onNavigateBack: (() -> Unit)? = null
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val scrollState = rememberScrollState()

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(palette.obsidian)
            .systemBarsPadding()
    ) {
        ThemeStudioTopBar(
            onNavigateBack = onNavigateBack,
            onReset = { onIntent(ThemeStudioIntent.ResetToDefault) }
        )
        ChamferedDivider()

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(scrollState)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp)
        ) {
            LiveViewfinderPreviewCard(
                uiState = uiState,
                onIntent = onIntent
            )

            SectionHeader(
                title = stringResource(id = R.string.theme_studio_section_accent),
                trailingReadout = uiState.config.accent.name
            )
            AccentPresetGrid(
                selectedAccent = uiState.config.accent,
                customHue = uiState.config.customHue,
                onSelectAccent = { onIntent(ThemeStudioIntent.SelectAccent(it)) }
            )

            CustomHueControlCard(
                hue = uiState.config.customHue,
                isCustomActive = uiState.config.accent == AtelierAccent.CUSTOM_HUE,
                accentColor = palette.accentPrimary,
                onHueChange = { onIntent(ThemeStudioIntent.ChangeCustomHue(it)) }
            )

            SectionHeader(
                title = stringResource(id = R.string.theme_studio_section_surface)
            )
            SurfaceFinishSelector(
                selectedSurface = uiState.config.surfaceStyle,
                onSelectSurface = { onIntent(ThemeStudioIntent.SelectSurfaceStyle(it)) }
            )

            SectionHeader(
                title = stringResource(id = R.string.theme_studio_section_grid)
            )
            GridOverlaySelector(
                selectedStyle = uiState.config.gridOverlayStyle,
                onSelectStyle = { onIntent(ThemeStudioIntent.SelectGridOverlay(it)) }
            )

            HapticsToggleCard(
                enabled = uiState.config.hapticsEnabled,
                onToggle = { onIntent(ThemeStudioIntent.ToggleHaptics(it)) }
            )

            Spacer(modifier = Modifier.height(8.dp))
        }
    }
}

@Composable
private fun ThemeStudioTopBar(onNavigateBack: (() -> Unit)?, onReset: () -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(palette.deepSlate)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(
            modifier = Modifier.weight(1f),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (onNavigateBack != null) {
                ChamferedSurface(
                    onClick = onNavigateBack,
                    color = palette.metallicSurface,
                    borderColor = palette.hairlineBorder,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
                ) {
                    Text(
                        text = "<",
                        style = textStyles.hudTelemetryLarge,
                        color = palette.ivoryInk
                    )
                }
            }
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = stringResource(id = R.string.theme_studio_title),
                    style = textStyles.modeHeader,
                    color = palette.accentPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = stringResource(id = R.string.theme_studio_subtitle),
                    style = textStyles.hudTelemetrySmall,
                    color = palette.accentMuted,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        ChamferedButton(
            text = stringResource(id = R.string.theme_studio_reset),
            onClick = onReset,
            style = ChamferedButtonStyle.SECONDARY,
            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp)
        )
    }
}

@Composable
private fun LiveViewfinderPreviewCard(
    uiState: ThemeStudioUiState,
    onIntent: (ThemeStudioIntent) -> Unit
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    ChamferedSurface(
        color = palette.deepSlate,
        borderColor = palette.hairlineBorder,
        contentPadding = PaddingValues(12.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = stringResource(id = R.string.theme_studio_preview_label),
                    style = textStyles.sectionLabel,
                    color = palette.accentMuted
                )
                HudTelemetryText(
                    label = "LUT",
                    value = uiState.previewFilterName,
                    size = HudTelemetrySize.SMALL,
                    isHighlighted = true
                )
            }

            // Optical viewfinder viewport with composition grid & mechanical HUD telemetry
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(190.dp)
                    .clip(ChamferedShape)
                    .background(palette.obsidian)
                    .border(HAIRLINE_BORDER_WIDTH, palette.hairlineBorder, ChamferedShape)
            ) {
                CompositionGridOverlay(
                    style = uiState.config.gridOverlayStyle,
                    modifier = Modifier.fillMaxSize()
                )

                // Left-side HUD column preview
                Column(
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    ChamferedSurface(
                        color = palette.metallicSurface,
                        borderColor = palette.accentMuted,
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                    ) {
                        HudTelemetryText(
                            label = "35MM",
                            value = "PITCH -02°",
                            size = HudTelemetrySize.SMALL
                        )
                    }
                    ChamferedSurface(
                        color = palette.metallicSurface,
                        borderColor = if (uiState.isTargetLocked) {
                            palette.accentPrimary
                        } else {
                            palette.cinnabarAlert
                        },
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                    ) {
                        HudTelemetryText(
                            label = "MATCH",
                            value = if (uiState.isTargetLocked) "94%" else "71%",
                            size = HudTelemetrySize.SMALL,
                            isHighlighted = uiState.isTargetLocked,
                            isAlert = !uiState.isTargetLocked
                        )
                    }
                }

                // Top-right EV & focus lock badge
                ChamferedSurface(
                    onClick = { onIntent(ThemeStudioIntent.ToggleTargetLockPreview) },
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(12.dp),
                    color = palette.metallicSurface,
                    borderColor = palette.hairlineBorder,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                ) {
                    HudTelemetryText(
                        value = if (uiState.isTargetLocked) "AF-LOCK" else "TRACKING",
                        size = HudTelemetrySize.SMALL,
                        isHighlighted = uiState.isTargetLocked
                    )
                }

                // Bottom Vietnamese AI Director cue & shutter actuator
                Row(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .padding(12.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.Bottom
                ) {
                    ChamferedSurface(
                        modifier = Modifier.weight(1f),
                        color = palette.deepSlate,
                        borderColor = palette.hairlineBorder,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
                    ) {
                        Text(
                            text = stringResource(id = R.string.theme_studio_preview_cue),
                            style = textStyles.vietnameseDirection,
                            color = palette.ivoryInk,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    Spacer(modifier = Modifier.width(12.dp))
                    TigerShutterButton(
                        onClick = { onIntent(ThemeStudioIntent.ToggleTargetLockPreview) },
                        isLockedOnTarget = uiState.isTargetLocked,
                        size = 58.dp
                    )
                }
            }

            // Filter chip strip preview
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                PREVIEW_FILTERS.forEach { (filterName, badge) ->
                    ChamferedFilterChip(
                        label = filterName,
                        codeBadge = badge,
                        selected = uiState.previewFilterName == filterName,
                        onClick = { onIntent(ThemeStudioIntent.SelectPreviewFilter(filterName)) }
                    )
                }
            }

            // Knurled EV compensation wheel preview
            KnurledEvDial(
                evValue = uiState.previewEv,
                onEvChange = { onIntent(ThemeStudioIntent.ChangePreviewEv(it)) }
            )
        }
    }
}

@Composable
private fun AccentPresetGrid(
    selectedAccent: AtelierAccent,
    customHue: Float,
    onSelectAccent: (AtelierAccent) -> Unit
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        AtelierAccent.entries.chunked(2).forEach { rowItems ->
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                rowItems.forEach { preset ->
                    val isSelected = preset == selectedAccent
                    val swatch = deriveAccentColors(preset, customHue)
                    ChamferedSurface(
                        onClick = { onSelectAccent(preset) },
                        modifier = Modifier.weight(1f),
                        color = if (isSelected) {
                            palette.elevatedSurface
                        } else {
                            palette.metallicSurface
                        },
                        borderColor = if (isSelected) {
                            palette.accentPrimary
                        } else {
                            palette.hairlineBorder
                        },
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(18.dp)
                                    .clip(ChamferedShape)
                                    .background(swatch.primary)
                                    .border(
                                        HAIRLINE_BORDER_WIDTH,
                                        palette.obsidian,
                                        ChamferedShape
                                    )
                            )
                            Text(
                                text = stringResource(id = preset.labelRes()),
                                style = textStyles.filterTitle,
                                color = if (isSelected) palette.accentPrimary else palette.ivoryInk,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
                if (rowItems.size == 1) {
                    Spacer(modifier = Modifier.weight(1f))
                }
            }
        }
    }
}

@Composable
private fun CustomHueControlCard(
    hue: Float,
    isCustomActive: Boolean,
    accentColor: Color,
    onHueChange: (Float) -> Unit
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hexString = colorToHexString(deriveAccentColors(AtelierAccent.CUSTOM_HUE, hue).primary)

    ChamferedSurface(
        color = palette.metallicSurface,
        borderColor = if (isCustomActive) palette.accentPrimary else palette.hairlineBorder,
        contentPadding = PaddingValues(12.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = stringResource(id = R.string.theme_studio_section_custom_hue),
                    style = textStyles.sectionLabel,
                    color = palette.accentMuted
                )
                HudTelemetryText(
                    value = String.format(Locale.US, "%03d°  %s", hue.roundToInt(), hexString),
                    size = HudTelemetrySize.SMALL,
                    isHighlighted = isCustomActive
                )
            }

            HueCalibrationRail(
                hue = hue,
                indicatorColor = if (isCustomActive) accentColor else palette.ivoryInk,
                onHueChange = onHueChange
            )
        }
    }
}

@Composable
private fun HueCalibrationRail(hue: Float, indicatorColor: Color, onHueChange: (Float) -> Unit) {
    val palette = AtelierTheme.palette

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(28.dp)
            .clip(ChamferedShape)
            .border(HAIRLINE_BORDER_WIDTH, palette.hairlineBorder, ChamferedShape)
            .pointerInput(Unit) {
                detectTapGestures { offset ->
                    val nextHue = (offset.x / size.width.coerceAtLeast(1)) * MAX_CUSTOM_HUE
                    onHueChange(nextHue.coerceIn(MIN_CUSTOM_HUE, MAX_CUSTOM_HUE))
                }
            }
            .pointerInput(Unit) {
                detectHorizontalDragGestures { change, _ ->
                    change.consume()
                    val nextHue = (change.position.x / size.width.coerceAtLeast(1)) * MAX_CUSTOM_HUE
                    onHueChange(nextHue.coerceIn(MIN_CUSTOM_HUE, MAX_CUSTOM_HUE))
                }
            }
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val segmentWidth = size.width / HUE_SPECTRUM_SEGMENTS
            for (index in 0 until HUE_SPECTRUM_SEGMENTS) {
                val segHue = (index.toFloat() / HUE_SPECTRUM_SEGMENTS) * MAX_CUSTOM_HUE
                drawRect(
                    color = hslToColor(hue = segHue, saturation = 0.62f, lightness = 0.54f),
                    topLeft = Offset(x = index * segmentWidth, y = 0f),
                    size = Size(width = segmentWidth + 1f, height = size.height)
                )
            }

            val markerX =
                ((hue.coerceIn(MIN_CUSTOM_HUE, MAX_CUSTOM_HUE)) / MAX_CUSTOM_HUE) * size.width
            drawLine(
                color = palette.obsidian,
                start = Offset(x = markerX, y = 0f),
                end = Offset(x = markerX, y = size.height),
                strokeWidth = 5.dp.toPx()
            )
            drawLine(
                color = indicatorColor,
                start = Offset(x = markerX, y = 0f),
                end = Offset(x = markerX, y = size.height),
                strokeWidth = 2.dp.toPx()
            )
        }
    }
}

@Composable
private fun SurfaceFinishSelector(
    selectedSurface: AtelierSurfaceStyle,
    onSelectSurface: (AtelierSurfaceStyle) -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        AtelierSurfaceStyle.entries.forEach { surface ->
            ChamferedFilterChip(
                label = stringResource(id = surface.labelRes()),
                selected = surface == selectedSurface,
                onClick = { onSelectSurface(surface) }
            )
        }
    }
}

@Composable
private fun GridOverlaySelector(
    selectedStyle: GridOverlayStyle,
    onSelectStyle: (GridOverlayStyle) -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        GridOverlayStyle.entries.forEach { style ->
            ChamferedFilterChip(
                label = stringResource(id = style.labelRes()),
                selected = style == selectedStyle,
                onClick = { onSelectStyle(style) }
            )
        }
    }
}

@Composable
private fun HapticsToggleCard(enabled: Boolean, onToggle: (Boolean) -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    ChamferedSurface(
        onClick = { onToggle(!enabled) },
        color = palette.metallicSurface,
        borderColor = if (enabled) palette.accentMuted else palette.hairlineBorder,
        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Text(
                    text = stringResource(id = R.string.theme_studio_section_haptics),
                    style = textStyles.sectionLabel,
                    color = palette.accentPrimary
                )
                Text(
                    text = stringResource(id = R.string.theme_studio_haptics_desc),
                    style = textStyles.vietnameseDirection,
                    color = palette.warmAsh
                )
            }
            Spacer(modifier = Modifier.width(12.dp))
            ChamferedSurface(
                color = if (enabled) palette.accentPrimary else palette.deepSlate,
                borderColor = if (enabled) palette.accentSecondary else palette.hairlineBorder,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp)
            ) {
                Text(
                    text = stringResource(
                        id = if (enabled) {
                            R.string.theme_studio_haptics_on
                        } else {
                            R.string.theme_studio_haptics_off
                        }
                    ),
                    style = textStyles.hudTelemetrySmall,
                    color = if (enabled) palette.onAccent else palette.mutedSteel
                )
            }
        }
    }
}

@Composable
private fun SectionHeader(title: String, trailingReadout: String? = null) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = title,
            style = textStyles.sectionLabel,
            color = palette.accentMuted
        )
        if (!trailingReadout.isNullOrBlank()) {
            HudTelemetryText(
                value = trailingReadout,
                size = HudTelemetrySize.SMALL,
                valueColor = palette.warmAsh
            )
        }
    }
}

private fun AtelierAccent.labelRes(): Int = when (this) {
    AtelierAccent.BLACK_TIGER_GOLD -> R.string.accent_black_tiger_gold
    AtelierAccent.WHITE_TIGER_TITAN -> R.string.accent_white_tiger_titan
    AtelierAccent.CINNABAR_RED -> R.string.accent_cinnabar_red
    AtelierAccent.JADE_EMERALD -> R.string.accent_jade_emerald
    AtelierAccent.CUSTOM_HUE -> R.string.accent_custom_hue
}

private fun AtelierSurfaceStyle.labelRes(): Int = when (this) {
    AtelierSurfaceStyle.OBSIDIAN_INK -> R.string.surface_obsidian_ink
    AtelierSurfaceStyle.TITANIUM_SLATE -> R.string.surface_titanium_slate
    AtelierSurfaceStyle.CARBON_MATTE -> R.string.surface_carbon_matte
}

private fun GridOverlayStyle.labelRes(): Int = when (this) {
    GridOverlayStyle.NONE -> R.string.grid_none
    GridOverlayStyle.RULE_OF_THIRDS -> R.string.grid_rule_of_thirds
    GridOverlayStyle.GOLDEN_RATIO -> R.string.grid_golden_ratio
    GridOverlayStyle.CROSSHAIR -> R.string.grid_crosshair
}

private fun colorToHexString(color: Color): String {
    val r = (color.red * 255f).roundToInt().coerceIn(0, 255)
    val g = (color.green * 255f).roundToInt().coerceIn(0, 255)
    val b = (color.blue * 255f).roundToInt().coerceIn(0, 255)
    return String.format(Locale.US, "#%02X%02X%02X", r, g, b)
}

@Preview(showBackground = true, backgroundColor = 0xFF08090C)
@Composable
private fun ThemeStudioPreview() {
    val config = AtelierThemeConfig()
    TIGRISCAMTheme(themeConfig = config) {
        ThemeStudioContent(
            uiState = ThemeStudioUiState(isLoading = false, config = config),
            onIntent = {}
        )
    }
}
