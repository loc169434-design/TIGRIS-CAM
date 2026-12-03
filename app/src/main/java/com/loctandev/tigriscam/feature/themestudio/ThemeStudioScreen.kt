package com.loctandev.tigriscam.feature.themestudio

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ui.component.ChamferedDivider
import com.loctandev.tigriscam.ui.component.ChamferedSurface
import com.loctandev.tigriscam.ui.component.CompositionGridOverlay
import com.loctandev.tigriscam.ui.component.TigrisIconButton
import com.loctandev.tigriscam.ui.theme.AtelierAccent
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig
import com.loctandev.tigriscam.ui.theme.GridOverlayStyle
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH
import com.loctandev.tigriscam.ui.theme.MAX_CUSTOM_HUE
import com.loctandev.tigriscam.ui.theme.MIN_CUSTOM_HUE
import com.loctandev.tigriscam.ui.theme.TIGRISCAMTheme
import com.loctandev.tigriscam.ui.theme.deriveAccentColors
import com.loctandev.tigriscam.ui.theme.hslToColor

private const val HUE_SPECTRUM_SEGMENTS = 72
private val STUDIO_CARD_SHAPE = RoundedCornerShape(18.dp)
private val GRID_TILE_SHAPE = RoundedCornerShape(12.dp)
private val HUE_BAR_SHAPE = RoundedCornerShape(50)
private val SWATCH_SIZE = 44.dp
private val GRID_TILE_SIZE = 62.dp

/**
 * Stateful Style customization screen bound to [ThemeStudioViewModel].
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
 * Flagship Style Studio content arranged into `RoundedCornerShape(18.dp)` grouped studio cards
 * for circular accent swatches, optical composition grid previews, and tactile haptics.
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
        ThemeStudioTopBar(onNavigateBack = onNavigateBack)
        ChamferedDivider()

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(scrollState)
                .padding(horizontal = 18.dp, vertical = 18.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            ChamferedSurface(
                modifier = Modifier.fillMaxWidth(),
                shape = STUDIO_CARD_SHAPE,
                color = palette.deepSlate,
                borderColor = palette.hairlineBorder,
                contentPadding = PaddingValues(16.dp)
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    Text(
                        text = stringResource(id = R.string.theme_studio_section_accent),
                        style = textStyles.vietnameseDirection.copy(
                            fontWeight = FontWeight.SemiBold
                        ),
                        color = palette.ivoryInk
                    )

                    AccentSwatchRow(
                        selectedAccent = uiState.config.accent,
                        customHue = uiState.config.customHue,
                        onSelectAccent = { onIntent(ThemeStudioIntent.SelectAccent(it)) }
                    )

                    AnimatedVisibility(
                        visible = uiState.config.accent == AtelierAccent.CUSTOM_HUE,
                        enter = fadeIn() + expandVertically(),
                        exit = fadeOut() + shrinkVertically()
                    ) {
                        HueSliderBar(
                            hue = uiState.config.customHue,
                            indicatorColor = palette.accentPrimary,
                            onHueChange = { onIntent(ThemeStudioIntent.ChangeCustomHue(it)) }
                        )
                    }
                }
            }

            ChamferedSurface(
                modifier = Modifier.fillMaxWidth(),
                shape = STUDIO_CARD_SHAPE,
                color = palette.deepSlate,
                borderColor = palette.hairlineBorder,
                contentPadding = PaddingValues(16.dp)
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    Text(
                        text = stringResource(id = R.string.theme_studio_section_grid),
                        style = textStyles.vietnameseDirection.copy(
                            fontWeight = FontWeight.SemiBold
                        ),
                        color = palette.ivoryInk
                    )

                    GridVisualTileRow(
                        selectedStyle = uiState.config.gridOverlayStyle,
                        onSelectStyle = { onIntent(ThemeStudioIntent.SelectGridOverlay(it)) }
                    )
                }
            }

            HapticsToggleRow(
                enabled = uiState.config.hapticsEnabled,
                onToggle = { onIntent(ThemeStudioIntent.ToggleHaptics(it)) }
            )

            Spacer(modifier = Modifier.height(8.dp))
        }
    }
}

@Composable
private fun ThemeStudioTopBar(onNavigateBack: (() -> Unit)?) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(palette.obsidian)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (onNavigateBack != null) {
            TigrisIconButton(
                iconRes = R.drawable.ic_back,
                contentDescription = stringResource(id = R.string.theme_studio_back_desc),
                onClick = onNavigateBack,
                inactiveContainerColor = palette.metallicSurface
            )
        } else {
            Spacer(modifier = Modifier.width(12.dp))
        }

        Text(
            text = stringResource(id = R.string.theme_studio_title),
            style = textStyles.modeHeader,
            color = palette.ivoryInk,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 6.dp)
        )
    }
}

@Composable
private fun AccentSwatchRow(
    selectedAccent: AtelierAccent,
    customHue: Float,
    onSelectAccent: (AtelierAccent) -> Unit
) {
    val palette = AtelierTheme.palette
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val spectrumBrush = Brush.linearGradient(
        colors = listOf(
            Color(0xFFFF453A),
            Color(0xFFF5C451),
            Color(0xFF34C78A),
            Color(0xFF4A90E2),
            Color(0xFFC466D6)
        )
    )

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        AtelierAccent.entries.forEach { preset ->
            val isSelected = preset == selectedAccent
            val swatchDesc = stringResource(id = preset.descriptionRes())
            val borderColor = if (isSelected) palette.ivoryInk else palette.hairlineBorder
            val borderWidth = if (isSelected) 2.dp else HAIRLINE_BORDER_WIDTH

            val swatchModifier = Modifier
                .size(SWATCH_SIZE)
                .clip(CircleShape)
                .let { base ->
                    if (preset == AtelierAccent.CUSTOM_HUE) {
                        base.background(spectrumBrush)
                    } else {
                        val swatchColor = deriveAccentColors(preset, customHue).primary
                        base.background(swatchColor)
                    }
                }
                .border(borderWidth, borderColor, CircleShape)
                .semantics {
                    contentDescription = swatchDesc
                }
                .clickable(role = Role.RadioButton) {
                    if (hapticsEnabled) {
                        hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    }
                    onSelectAccent(preset)
                }

            Box(
                modifier = swatchModifier,
                contentAlignment = Alignment.Center
            ) {
                if (isSelected) {
                    Box(
                        modifier = Modifier
                            .size(12.dp)
                            .clip(CircleShape)
                            .background(palette.obsidian.copy(alpha = 0.78f))
                            .border(1.25.dp, palette.ivoryInk, CircleShape)
                    )
                }
            }
        }
    }
}

@Composable
private fun HueSliderBar(hue: Float, indicatorColor: Color, onHueChange: (Float) -> Unit) {
    val palette = AtelierTheme.palette

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(26.dp)
            .clip(HUE_BAR_SHAPE)
            .border(HAIRLINE_BORDER_WIDTH, palette.hairlineBorder, HUE_BAR_SHAPE)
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
                    color = hslToColor(hue = segHue, saturation = 0.68f, lightness = 0.56f),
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
private fun GridVisualTileRow(
    selectedStyle: GridOverlayStyle,
    onSelectStyle: (GridOverlayStyle) -> Unit
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        GridOverlayStyle.entries.forEach { style ->
            val isSelected = style == selectedStyle
            val label = stringResource(id = style.labelRes())
            val borderColor = if (isSelected) palette.accentPrimary else palette.hairlineBorder
            val borderWidth = if (isSelected) 1.75.dp else HAIRLINE_BORDER_WIDTH

            Column(
                modifier = Modifier
                    .weight(1f)
                    .clickable(role = Role.RadioButton) {
                        if (hapticsEnabled) {
                            hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                        onSelectStyle(style)
                    },
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Box(
                    modifier = Modifier
                        .size(GRID_TILE_SIZE)
                        .clip(GRID_TILE_SHAPE)
                        .background(palette.metallicSurface)
                        .border(borderWidth, borderColor, GRID_TILE_SHAPE),
                    contentAlignment = Alignment.Center
                ) {
                    if (style == GridOverlayStyle.NONE) {
                        Icon(
                            painter = painterResource(id = R.drawable.ic_none),
                            contentDescription = label,
                            tint = if (isSelected) palette.accentPrimary else palette.warmAsh,
                            modifier = Modifier.size(22.dp)
                        )
                    } else {
                        CompositionGridOverlay(
                            style = style,
                            lineColor = if (isSelected) {
                                palette.accentPrimary.copy(alpha = 0.80f)
                            } else {
                                palette.ivoryInk.copy(alpha = 0.45f)
                            },
                            accentColor = palette.accentPrimary,
                            strokeWidthDp = 0.75.dp,
                            modifier = Modifier
                                .fillMaxSize()
                                .padding(6.dp)
                        )
                    }
                }

                Spacer(modifier = Modifier.height(6.dp))

                Text(
                    text = label,
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 11.sp,
                        lineHeight = 14.sp,
                        fontWeight = if (isSelected) FontWeight.Medium else FontWeight.Normal
                    ),
                    color = if (isSelected) palette.accentPrimary else palette.warmAsh,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    textAlign = TextAlign.Center
                )
            }
        }
    }
}

@Composable
private fun HapticsToggleRow(enabled: Boolean, onToggle: (Boolean) -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticFeedback = LocalHapticFeedback.current

    val handleToggle: (Boolean) -> Unit = { next ->
        if (next) {
            hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        }
        onToggle(next)
    }

    ChamferedSurface(
        onClick = { handleToggle(!enabled) },
        shape = STUDIO_CARD_SHAPE,
        color = palette.deepSlate,
        borderColor = palette.hairlineBorder,
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                Text(
                    text = stringResource(id = R.string.theme_studio_section_haptics),
                    style = textStyles.vietnameseDirection.copy(fontWeight = FontWeight.SemiBold),
                    color = palette.ivoryInk
                )
                Text(
                    text = stringResource(id = R.string.theme_studio_haptics_desc),
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 12.sp,
                        lineHeight = 16.sp,
                        fontWeight = FontWeight.Normal
                    ),
                    color = palette.warmAsh
                )
            }

            Spacer(modifier = Modifier.width(12.dp))

            Switch(
                checked = enabled,
                onCheckedChange = handleToggle,
                colors = SwitchDefaults.colors(
                    checkedThumbColor = palette.obsidian,
                    checkedTrackColor = palette.accentPrimary,
                    checkedBorderColor = palette.accentPrimary,
                    uncheckedThumbColor = palette.warmAsh,
                    uncheckedTrackColor = palette.metallicSurface,
                    uncheckedBorderColor = palette.hairlineBorder
                )
            )
        }
    }
}

private fun AtelierAccent.descriptionRes(): Int = when (this) {
    AtelierAccent.BLACK_TIGER_GOLD -> R.string.accent_black_tiger_gold
    AtelierAccent.WHITE_TIGER_TITAN -> R.string.accent_white_tiger_titan
    AtelierAccent.CINNABAR_RED -> R.string.accent_cinnabar_red
    AtelierAccent.JADE_EMERALD -> R.string.accent_jade_emerald
    AtelierAccent.CUSTOM_HUE -> R.string.accent_custom_hue
}

private fun GridOverlayStyle.labelRes(): Int = when (this) {
    GridOverlayStyle.NONE -> R.string.grid_none
    GridOverlayStyle.RULE_OF_THIRDS -> R.string.grid_rule_of_thirds
    GridOverlayStyle.GOLDEN_RATIO -> R.string.grid_golden_ratio
    GridOverlayStyle.CROSSHAIR -> R.string.grid_crosshair
}

@Preview(showBackground = true, backgroundColor = 0xFF050507)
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
