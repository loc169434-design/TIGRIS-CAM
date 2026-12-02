package com.loctandev.tigriscam.feature.camera

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.window.layout.FoldingFeature
import androidx.window.layout.WindowInfoTracker
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraLensFacing
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.gl.GlCameraPreview
import com.loctandev.tigriscam.ui.component.ChamferedButton
import com.loctandev.tigriscam.ui.component.ChamferedButtonStyle
import com.loctandev.tigriscam.ui.component.ChamferedDivider
import com.loctandev.tigriscam.ui.component.ChamferedFilterChip
import com.loctandev.tigriscam.ui.component.ChamferedSurface
import com.loctandev.tigriscam.ui.component.CompositionGridOverlay
import com.loctandev.tigriscam.ui.component.HudTelemetrySize
import com.loctandev.tigriscam.ui.component.HudTelemetryText
import com.loctandev.tigriscam.ui.component.KnurledDialOrientation
import com.loctandev.tigriscam.ui.component.KnurledEvDial
import com.loctandev.tigriscam.ui.component.TigerShutterButton
import com.loctandev.tigriscam.ui.component.formatEvReadout
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import java.util.Locale
import kotlin.math.abs

private val FILTER_CODE_BADGES = mapOf(
    "original" to "ORI",
    "tiger_gold_200" to "TG2",
    "obsidian_noir" to "OBN",
    "portra_velvet" to "PTV",
    "cinestill_800t" to "800",
    "fuji_classic_jade" to "FCJ"
)

private val TOP_CONTROL_MIN_HEIGHT = 36.dp
private const val VIEWFINDER_OVERLAY_ALPHA = 0.82f
private const val CODE_BADGE_LENGTH = 3

/**
 * Stateful camera viewfinder screen handling runtime `CAMERA` permission, foldable tabletop
 * posture detection, 3-axis pitch/roll sensor telemetry, and mechanical Hắc Hổ Kim Thủy controls.
 */
@Composable
fun CameraScreen(
    uiState: CameraUiState,
    cameraController: TigrisCameraController,
    onIntent: (CameraIntent) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val activity = context.findActivity()
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasCameraPermission by rememberSaveable {
        mutableStateOf(context.hasCameraPermission())
    }
    var hasRequestedPermission by rememberSaveable { mutableStateOf(false) }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasRequestedPermission = true
        hasCameraPermission = granted || context.hasCameraPermission()
    }

    DisposableEffect(lifecycleOwner, context) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasCameraPermission = context.hasCameraPermission()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }

    LaunchedEffect(hasCameraPermission, hasRequestedPermission) {
        if (!hasCameraPermission && !hasRequestedPermission) {
            hasRequestedPermission = true
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    LaunchedEffect(activity) {
        val hostActivity = activity ?: return@LaunchedEffect
        WindowInfoTracker.getOrCreate(hostActivity)
            .windowLayoutInfo(hostActivity)
            .collect { layoutInfo ->
                val foldingFeature = layoutInfo.displayFeatures
                    .filterIsInstance<FoldingFeature>()
                    .firstOrNull()
                val posture = if (
                    foldingFeature != null &&
                    foldingFeature.state == FoldingFeature.State.HALF_OPENED &&
                    foldingFeature.orientation == FoldingFeature.Orientation.HORIZONTAL
                ) {
                    CameraFoldPosture.HALF_OPENED_TABLETOP
                } else {
                    CameraFoldPosture.FLAT
                }
                onIntent(CameraIntent.UpdateFoldPosture(posture))
            }
    }

    ObservePitchRollAngles(
        enabled = hasCameraPermission,
        onAnglesChanged = { pitch, roll, isAvailable ->
            onIntent(
                CameraIntent.UpdateSensorAngles(
                    pitchDegrees = pitch,
                    rollDegrees = roll,
                    isAvailable = isAvailable
                )
            )
        }
    )

    if (!hasCameraPermission) {
        val shouldShowRationale = activity?.let {
            ActivityCompat.shouldShowRequestPermissionRationale(it, Manifest.permission.CAMERA)
        } ?: false
        val permanentlyDenied = hasRequestedPermission && !shouldShowRationale

        CameraPermissionGate(
            isPermanentlyDenied = permanentlyDenied,
            onRequestPermission = {
                hasRequestedPermission = true
                permissionLauncher.launch(Manifest.permission.CAMERA)
            },
            onOpenSettings = {
                val intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                    data = Uri.fromParts("package", context.packageName, null)
                }
                context.startActivity(intent)
            },
            modifier = modifier
        )
        return
    }

    CameraWorkspace(
        uiState = uiState,
        cameraController = cameraController,
        onIntent = onIntent,
        modifier = modifier
    )
}

@Composable
private fun CameraWorkspace(
    uiState: CameraUiState,
    cameraController: TigrisCameraController,
    onIntent: (CameraIntent) -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val isLevelLocked = uiState.isSensorAvailable &&
        abs(uiState.pitchDegrees) <= LEVEL_LOCK_THRESHOLD_DEGREES &&
        abs(uiState.rollDegrees) <= LEVEL_LOCK_THRESHOLD_DEGREES

    when (uiState.foldPosture) {
        CameraFoldPosture.HALF_OPENED_TABLETOP -> {
            Column(
                modifier = modifier
                    .fillMaxSize()
                    .background(palette.obsidian)
                    .systemBarsPadding()
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                ) {
                    GlCameraPreview(
                        controller = cameraController,
                        modifier = Modifier.fillMaxSize()
                    )
                    CompositionGridOverlay(
                        style = uiState.themeConfig.gridOverlayStyle,
                        modifier = Modifier.fillMaxSize()
                    )
                    ChamferedSurface(
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(12.dp),
                        color = palette.obsidian.copy(alpha = VIEWFINDER_OVERLAY_ALPHA),
                        borderColor = palette.accentPrimary,
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                    ) {
                        HudTelemetryText(
                            value = stringResource(id = R.string.camera_tabletop_mode_badge),
                            size = HudTelemetrySize.SMALL,
                            isHighlighted = true
                        )
                    }
                    LeftTelemetryHud(
                        uiState = uiState,
                        isLevelLocked = isLevelLocked,
                        modifier = Modifier
                            .align(Alignment.CenterStart)
                            .padding(start = 12.dp)
                    )
                }

                ChamferedDivider()

                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                        .background(palette.deepSlate)
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalArrangement = Arrangement.SpaceBetween
                ) {
                    CameraTopMechanicalBar(
                        flashMode = uiState.flashMode,
                        lensFacing = uiState.lensFacing,
                        zoomPreset = uiState.zoomPreset,
                        onIntent = onIntent
                    )
                    CameraStatusBanner(
                        uiState = uiState,
                        onDismissError = { onIntent(CameraIntent.DismissError) }
                    )
                    CameraBottomControlDeck(
                        uiState = uiState,
                        isLevelLocked = isLevelLocked,
                        onIntent = onIntent
                    )
                }
            }
        }

        CameraFoldPosture.FLAT -> {
            Box(
                modifier = modifier
                    .fillMaxSize()
                    .background(palette.obsidian)
            ) {
                GlCameraPreview(
                    controller = cameraController,
                    modifier = Modifier.fillMaxSize()
                )
                CompositionGridOverlay(
                    style = uiState.themeConfig.gridOverlayStyle,
                    modifier = Modifier.fillMaxSize()
                )

                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .systemBarsPadding()
                        .padding(horizontal = 12.dp, vertical = 10.dp)
                ) {
                    CameraTopMechanicalBar(
                        flashMode = uiState.flashMode,
                        lensFacing = uiState.lensFacing,
                        zoomPreset = uiState.zoomPreset,
                        onIntent = onIntent,
                        modifier = Modifier.align(Alignment.TopCenter)
                    )

                    LeftTelemetryHud(
                        uiState = uiState,
                        isLevelLocked = isLevelLocked,
                        modifier = Modifier.align(Alignment.CenterStart)
                    )

                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .align(Alignment.BottomCenter),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        CameraStatusBanner(
                            uiState = uiState,
                            onDismissError = { onIntent(CameraIntent.DismissError) }
                        )
                        CameraBottomControlDeck(
                            uiState = uiState,
                            isLevelLocked = isLevelLocked,
                            onIntent = onIntent
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun CameraTopMechanicalBar(
    flashMode: CameraFlashMode,
    lensFacing: CameraLensFacing,
    zoomPreset: CameraZoomPreset,
    onIntent: (CameraIntent) -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val flashDescription = stringResource(id = R.string.accessibility_flash_toggle)
    val lensDescription = stringResource(id = R.string.accessibility_lens_flip)
    val atelierDescription = stringResource(id = R.string.accessibility_open_atelier)

    val flashLabel = when (flashMode) {
        CameraFlashMode.OFF -> stringResource(id = R.string.camera_flash_off)
        CameraFlashMode.AUTO -> stringResource(id = R.string.camera_flash_auto)
        CameraFlashMode.ON -> stringResource(id = R.string.camera_flash_on)
    }

    val lensLabel = when (lensFacing) {
        CameraLensFacing.BACK -> stringResource(id = R.string.camera_lens_back)
        CameraLensFacing.FRONT -> stringResource(id = R.string.camera_lens_front)
    }

    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        TopMechanicalControlPill(
            text = flashLabel,
            isSelected = flashMode != CameraFlashMode.OFF,
            contentDescription = flashDescription,
            onClick = { onIntent(CameraIntent.CycleFlash) }
        )

        ChamferedSurface(
            color = palette.obsidian.copy(alpha = VIEWFINDER_OVERLAY_ALPHA),
            borderColor = palette.hairlineBorder,
            contentPadding = PaddingValues(horizontal = 4.dp, vertical = 2.dp)
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                ZoomPresetButton(
                    label = stringResource(id = R.string.camera_zoom_ultra_wide),
                    selected = zoomPreset == CameraZoomPreset.ULTRA_WIDE,
                    onClick = {
                        onIntent(CameraIntent.SelectZoomPreset(CameraZoomPreset.ULTRA_WIDE))
                    }
                )
                ZoomPresetButton(
                    label = stringResource(id = R.string.camera_zoom_wide),
                    selected = zoomPreset == CameraZoomPreset.WIDE,
                    onClick = {
                        onIntent(CameraIntent.SelectZoomPreset(CameraZoomPreset.WIDE))
                    }
                )
                ZoomPresetButton(
                    label = stringResource(id = R.string.camera_zoom_telephoto),
                    selected = zoomPreset == CameraZoomPreset.TELEPHOTO,
                    onClick = {
                        onIntent(CameraIntent.SelectZoomPreset(CameraZoomPreset.TELEPHOTO))
                    }
                )
            }
        }

        Row(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            TopMechanicalControlPill(
                text = lensLabel,
                isSelected = lensFacing == CameraLensFacing.FRONT,
                contentDescription = lensDescription,
                onClick = { onIntent(CameraIntent.SwitchLens) }
            )
            ChamferedSurface(
                onClick = { onIntent(CameraIntent.OpenThemeStudio) },
                modifier = Modifier
                    .defaultMinSize(minHeight = TOP_CONTROL_MIN_HEIGHT)
                    .semantics { contentDescription = atelierDescription },
                color = palette.metallicSurface.copy(alpha = VIEWFINDER_OVERLAY_ALPHA),
                borderColor = palette.accentPrimary,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
            ) {
                Text(
                    text = stringResource(id = R.string.camera_atelier_button),
                    style = textStyles.hudTelemetrySmall,
                    color = palette.accentPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
private fun TopMechanicalControlPill(
    text: String,
    isSelected: Boolean,
    contentDescription: String,
    onClick: () -> Unit
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    ChamferedSurface(
        onClick = onClick,
        modifier = Modifier
            .defaultMinSize(minHeight = TOP_CONTROL_MIN_HEIGHT)
            .semantics { this.contentDescription = contentDescription },
        color = palette.obsidian.copy(alpha = VIEWFINDER_OVERLAY_ALPHA),
        borderColor = if (isSelected) palette.accentPrimary else palette.hairlineBorder,
        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp)
    ) {
        Text(
            text = text,
            style = textStyles.hudTelemetrySmall,
            color = if (isSelected) palette.accentPrimary else palette.ivoryInk,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
private fun ZoomPresetButton(label: String, selected: Boolean, onClick: () -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    ChamferedSurface(
        onClick = onClick,
        modifier = Modifier.defaultMinSize(minHeight = 30.dp),
        color = if (selected) palette.accentPrimary else palette.deepSlate,
        borderColor = if (selected) palette.accentPrimary else palette.hairlineBorder,
        contentPadding = PaddingValues(horizontal = 7.dp, vertical = 5.dp)
    ) {
        Text(
            text = label,
            style = textStyles.hudTelemetrySmall,
            color = if (selected) palette.onAccent else palette.ivoryInk,
            maxLines = 1
        )
    }
}

@Composable
private fun LeftTelemetryHud(
    uiState: CameraUiState,
    isLevelLocked: Boolean,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val unavailableLabel = stringResource(id = R.string.camera_hud_imu_unavailable)

    val pitchReadout = if (uiState.isSensorAvailable) {
        formatSignedDegrees(uiState.pitchDegrees)
    } else {
        unavailableLabel
    }
    val rollReadout = if (uiState.isSensorAvailable) {
        formatSignedDegrees(uiState.rollDegrees)
    } else {
        unavailableLabel
    }
    val zoomReadout = String.format(Locale.US, "%.1fX", uiState.zoomRatio)
    val filterCode = resolveFilterCodeBadge(uiState.selectedPackId)

    ChamferedSurface(
        modifier = modifier,
        color = palette.obsidian.copy(alpha = VIEWFINDER_OVERLAY_ALPHA),
        borderColor = if (isLevelLocked) palette.accentPrimary else palette.hairlineBorder,
        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
    ) {
        Column(
            verticalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            HudTelemetryText(
                label = stringResource(id = R.string.camera_hud_pitch),
                value = pitchReadout,
                size = HudTelemetrySize.SMALL,
                isHighlighted = uiState.isSensorAvailable &&
                    abs(uiState.pitchDegrees) <= LEVEL_LOCK_THRESHOLD_DEGREES
            )
            HudTelemetryText(
                label = stringResource(id = R.string.camera_hud_roll),
                value = rollReadout,
                size = HudTelemetrySize.SMALL,
                isHighlighted = uiState.isSensorAvailable &&
                    abs(uiState.rollDegrees) <= LEVEL_LOCK_THRESHOLD_DEGREES
            )
            HudTelemetryText(
                label = stringResource(id = R.string.camera_hud_lut),
                value = filterCode,
                size = HudTelemetrySize.SMALL,
                isHighlighted = true
            )
            HudTelemetryText(
                label = stringResource(id = R.string.camera_hud_ev),
                value = formatEvReadout(uiState.evValue),
                size = HudTelemetrySize.SMALL,
                isHighlighted = uiState.evValue != 0f
            )
            HudTelemetryText(
                label = stringResource(id = R.string.camera_hud_zoom),
                value = zoomReadout,
                size = HudTelemetrySize.SMALL
            )
        }
    }
}

@Composable
private fun CameraStatusBanner(uiState: CameraUiState, onDismissError: () -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    when {
        uiState.errorMessage != null -> {
            ChamferedSurface(
                modifier = Modifier.fillMaxWidth(),
                color = palette.deepSlate.copy(alpha = 0.94f),
                borderColor = palette.cinnabarAlert,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = uiState.errorMessage,
                        style = textStyles.vietnameseDirection,
                        color = palette.cinnabarAlert,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = stringResource(id = R.string.camera_dismiss),
                        style = textStyles.hudTelemetrySmall,
                        color = palette.ivoryInk,
                        modifier = Modifier
                            .clickable(onClick = onDismissError)
                            .padding(4.dp)
                    )
                }
            }
        }

        uiState.isCapturing -> {
            ChamferedSurface(
                color = palette.obsidian.copy(alpha = VIEWFINDER_OVERLAY_ALPHA),
                borderColor = palette.accentSecondary,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 5.dp)
            ) {
                HudTelemetryText(
                    value = stringResource(id = R.string.camera_capturing),
                    size = HudTelemetrySize.SMALL,
                    isHighlighted = true
                )
            }
        }

        uiState.lastSavedPhotoName != null -> {
            ChamferedSurface(
                color = palette.obsidian.copy(alpha = VIEWFINDER_OVERLAY_ALPHA),
                borderColor = palette.accentPrimary,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 5.dp)
            ) {
                HudTelemetryText(
                    label = stringResource(id = R.string.camera_saved_prefix),
                    value = uiState.lastSavedPhotoName,
                    size = HudTelemetrySize.SMALL,
                    isHighlighted = true
                )
            }
        }
    }
}

@Composable
private fun CameraBottomControlDeck(
    uiState: CameraUiState,
    isLevelLocked: Boolean,
    onIntent: (CameraIntent) -> Unit
) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        if (uiState.packs.isNotEmpty()) {
            LazyRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                contentPadding = PaddingValues(horizontal = 2.dp)
            ) {
                items(items = uiState.packs, key = { it.id }) { pack ->
                    ChamferedFilterChip(
                        label = pack.displayName,
                        selected = pack.id == uiState.selectedPackId,
                        codeBadge = resolveFilterCodeBadge(pack.id),
                        onClick = { onIntent(CameraIntent.SelectFilter(pack.id)) }
                    )
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            KnurledEvDial(
                evValue = uiState.evValue,
                onEvChange = { onIntent(CameraIntent.SetEv(it)) },
                orientation = KnurledDialOrientation.HORIZONTAL,
                enabled = uiState.isCameraReady,
                modifier = Modifier.weight(1f)
            )

            TigerShutterButton(
                onClick = { onIntent(CameraIntent.CapturePhoto) },
                enabled = uiState.isCameraReady && !uiState.isCapturing,
                isCapturing = uiState.isCapturing,
                isLockedOnTarget = isLevelLocked
            )
        }
    }
}

@Composable
private fun CameraPermissionGate(
    isPermanentlyDenied: Boolean,
    onRequestPermission: () -> Unit,
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(palette.obsidian)
            .systemBarsPadding()
            .padding(24.dp),
        contentAlignment = Alignment.Center
    ) {
        ChamferedSurface(
            modifier = Modifier.fillMaxWidth(),
            color = palette.deepSlate,
            borderColor = palette.accentPrimary,
            contentPadding = PaddingValues(20.dp)
        ) {
            Column(
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                Text(
                    text = stringResource(id = R.string.camera_permission_title),
                    style = textStyles.filterTitle,
                    color = palette.accentPrimary
                )
                Text(
                    text = if (isPermanentlyDenied) {
                        stringResource(id = R.string.camera_permission_denied_permanently)
                    } else {
                        stringResource(id = R.string.camera_permission_rationale)
                    },
                    style = textStyles.vietnameseDirection,
                    color = palette.ivoryInk
                )
                Spacer(modifier = Modifier.height(4.dp))
                if (isPermanentlyDenied) {
                    ChamferedButton(
                        text = stringResource(id = R.string.camera_permission_settings_action),
                        onClick = onOpenSettings,
                        style = ChamferedButtonStyle.PRIMARY,
                        modifier = Modifier.fillMaxWidth()
                    )
                } else {
                    ChamferedButton(
                        text = stringResource(id = R.string.camera_permission_grant_action),
                        onClick = onRequestPermission,
                        style = ChamferedButtonStyle.PRIMARY,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            }
        }
    }
}

internal fun resolveFilterCodeBadge(packId: String): String {
    FILTER_CODE_BADGES[packId]?.let { return it }
    val alphanumeric = packId.filter { it.isLetterOrDigit() }.uppercase(Locale.US)
    return if (alphanumeric.isEmpty()) {
        "LUT"
    } else {
        alphanumeric.take(CODE_BADGE_LENGTH)
    }
}

private fun formatSignedDegrees(degrees: Float): String {
    val rounded = degrees.toInt()
    val prefix = if (rounded >= 0) "+" else "-"
    return String.format(Locale.US, "%s%02d°", prefix, abs(rounded))
}

private fun Context.hasCameraPermission(): Boolean =
    ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
        PackageManager.PERMISSION_GRANTED

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
