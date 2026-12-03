package com.loctandev.tigriscam.feature.camera

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.util.Size
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.window.layout.FoldingFeature
import androidx.window.layout.WindowInfoTracker
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.gl.GlCameraPreview
import com.loctandev.tigriscam.ui.component.AiTelemetryDebugSheet
import com.loctandev.tigriscam.ui.component.ChamferedButton
import com.loctandev.tigriscam.ui.component.ChamferedButtonStyle
import com.loctandev.tigriscam.ui.component.ChamferedDivider
import com.loctandev.tigriscam.ui.component.ChamferedSurface
import com.loctandev.tigriscam.ui.component.CompositionGridOverlay
import com.loctandev.tigriscam.ui.component.FocusExposureMarker
import com.loctandev.tigriscam.ui.component.FriendlyToast
import com.loctandev.tigriscam.ui.component.LevelIndicator
import com.loctandev.tigriscam.ui.component.ModeTabs
import com.loctandev.tigriscam.ui.component.PitchGuidancePill
import com.loctandev.tigriscam.ui.component.ThumbnailTile
import com.loctandev.tigriscam.ui.component.TigerShutterButton
import com.loctandev.tigriscam.ui.component.TigrisIconButton
import com.loctandev.tigriscam.ui.pose.PoseOutlineOverlay
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.ChamferedShape
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

private const val ULTRA_WIDE_THRESHOLD = 0.55f
private const val BOTTOM_PANEL_ALPHA = 0.90f
private const val TOP_GRADIENT_ALPHA = 0.72f
private const val ZOOM_PILL_ALPHA = 0.72f
private const val CAPTURE_FLASH_ALPHA = 0.72f
private const val CAPTURE_FLASH_DURATION_MS = 120L
private const val FOCUS_MARKER_TIMEOUT_MS = 3_000L
private const val THUMBNAIL_DECODE_SIZE_PX = 144

private val SHUTTER_BUTTON_SIZE = 72.dp
private val GALLERY_THUMBNAIL_SIZE = 48.dp

/**
 * Visual-first camera viewfinder screen handling runtime `CAMERA` permission, foldable tabletop
 * posture, tap-to-focus + EV sun slider, horizon level indicator, pose guides, and 3D-LUT filters.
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
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    var focusPoint by remember { mutableStateOf<Offset?>(null) }
    var focusInteractionCounter by remember { mutableIntStateOf(0) }
    var captureFlashCounter by remember { mutableIntStateOf(0) }
    var showCaptureFlash by remember { mutableStateOf(false) }
    var wasLevel by remember { mutableStateOf(false) }
    var wasPoseMatched by remember { mutableStateOf(false) }
    var wasAutoShutterFired by remember { mutableStateOf(false) }

    val latestOnIntent by rememberUpdatedState(onIntent)
    DisposableEffect(cameraController) {
        cameraController.setFrameAnalyzer { bitmap224, timestampMs ->
            latestOnIntent(
                CameraIntent.AnalyzeCameraFrame(
                    bitmap224 = bitmap224,
                    timestampMs = timestampMs
                )
            )
        }
        onDispose {
            cameraController.setFrameAnalyzer(null)
        }
    }

    LaunchedEffect(focusPoint, focusInteractionCounter) {
        if (focusPoint != null) {
            delay(FOCUS_MARKER_TIMEOUT_MS)
            focusPoint = null
        }
    }

    LaunchedEffect(captureFlashCounter) {
        if (captureFlashCounter > 0) {
            showCaptureFlash = true
            delay(CAPTURE_FLASH_DURATION_MS)
            showCaptureFlash = false
        }
    }

    LaunchedEffect(uiState.isLevel, uiState.isSensorAvailable, hapticsEnabled) {
        val currentlyLevel = uiState.isSensorAvailable && uiState.isLevel
        if (currentlyLevel && !wasLevel && hapticsEnabled) {
            hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        }
        wasLevel = currentlyLevel
    }

    LaunchedEffect(uiState.isPoseMatched, hapticsEnabled) {
        if (uiState.isPoseMatched && !wasPoseMatched && hapticsEnabled) {
            hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        }
        wasPoseMatched = uiState.isPoseMatched
    }

    LaunchedEffect(uiState.autoShutterStatus.isTriggerFired) {
        val isFired = uiState.autoShutterStatus.isTriggerFired
        if (isFired && !wasAutoShutterFired) {
            captureFlashCounter += 1
        }
        wasAutoShutterFired = isFired
    }

    val onShutterClick = {
        captureFlashCounter += 1
        onIntent(CameraIntent.CapturePhoto)
    }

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
                        modifier = Modifier.fillMaxSize(),
                        onTapFocusPoint = { point ->
                            focusPoint = point
                            focusInteractionCounter += 1
                        }
                    )
                    ViewfinderOverlayLayer(
                        uiState = uiState,
                        focusPoint = focusPoint,
                        showCaptureFlash = showCaptureFlash,
                        applyTopInsetPadding = false,
                        onEvChange = { newEv ->
                            focusInteractionCounter += 1
                            onIntent(CameraIntent.SetEv(newEv))
                        },
                        onIntent = onIntent
                    )
                }

                ChamferedDivider()

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                        .background(palette.obsidian),
                    contentAlignment = Alignment.Center
                ) {
                    CameraBottomPanel(
                        uiState = uiState,
                        tileSpacing = 16.dp,
                        isTabletop = true,
                        onIntent = onIntent,
                        onShutterClick = onShutterClick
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
                    modifier = Modifier.fillMaxSize(),
                    onTapFocusPoint = { point ->
                        focusPoint = point
                        focusInteractionCounter += 1
                    }
                )

                Column(modifier = Modifier.fillMaxSize()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f)
                    ) {
                        ViewfinderOverlayLayer(
                            uiState = uiState,
                            focusPoint = focusPoint,
                            showCaptureFlash = showCaptureFlash,
                            applyTopInsetPadding = true,
                            onEvChange = { newEv ->
                                focusInteractionCounter += 1
                                onIntent(CameraIntent.SetEv(newEv))
                            },
                            onIntent = onIntent
                        )
                    }

                    CameraBottomPanel(
                        uiState = uiState,
                        tileSpacing = 10.dp,
                        isTabletop = false,
                        onIntent = onIntent,
                        onShutterClick = onShutterClick
                    )
                }
            }
        }
    }
}

@Composable
private fun BoxScope.ViewfinderOverlayLayer(
    uiState: CameraUiState,
    focusPoint: Offset?,
    showCaptureFlash: Boolean,
    applyTopInsetPadding: Boolean,
    onEvChange: (Float) -> Unit,
    onIntent: (CameraIntent) -> Unit
) {
    CompositionGridOverlay(
        style = uiState.themeConfig.gridOverlayStyle,
        modifier = Modifier.fillMaxSize()
    )

    PoseOutlineOverlay(
        outline = uiState.selectedPoseOutline,
        heightFraction = uiState.poseAnchor.h,
        anchorCx = uiState.poseAnchor.cx,
        anchorCy = uiState.poseAnchor.cy,
        isMatched = uiState.isPoseMatched,
        modifier = Modifier.fillMaxSize()
    )

    if (uiState.isSensorAvailable) {
        LevelIndicator(
            rollDegrees = uiState.rollDegrees,
            isLevel = uiState.isLevel,
            modifier = Modifier.fillMaxSize()
        )
    }

    if (focusPoint != null) {
        FocusExposureMarker(
            position = focusPoint,
            ev = uiState.evValue,
            onEvChange = onEvChange,
            modifier = Modifier.fillMaxSize()
        )
    }

    if (showCaptureFlash) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.White.copy(alpha = CAPTURE_FLASH_ALPHA))
        )
    }

    CameraTopBar(
        flashMode = uiState.flashMode,
        isGridVisible = uiState.isGridVisible,
        isAutoShutterEnabled = uiState.autoShutterMode != AutoShutterMode.OFF,
        applyTopInsetPadding = applyTopInsetPadding,
        onCycleFlash = { onIntent(CameraIntent.CycleFlash) },
        onToggleGrid = { onIntent(CameraIntent.ToggleGrid) },
        onToggleAutoShutter = { onIntent(CameraIntent.ToggleAutoShutter) },
        onOpenStyle = { onIntent(CameraIntent.OpenThemeStudio) },
        onOpenAiDebug = { onIntent(CameraIntent.OpenAiDebug) },
        modifier = Modifier.align(Alignment.TopCenter)
    )

    if (uiState.directorOutput != null && uiState.toast == null) {
        PitchGuidancePill(
            deltaPitchDeg = uiState.aiDeltaPitchDeg,
            modifier = Modifier
                .align(Alignment.TopCenter)
                .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
                .padding(top = 68.dp, start = 24.dp, end = 24.dp)
        )
    }

    FriendlyToast(
        message = uiState.toast?.message,
        iconRes = uiState.toast?.iconRes,
        isProblem = uiState.toast?.isProblem == true,
        modifier = Modifier
            .align(Alignment.TopCenter)
            .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
            .padding(top = 68.dp, start = 24.dp, end = 24.dp)
    )

    ZoomPresetRow(
        selectedPreset = uiState.zoomPreset,
        minZoomRatio = uiState.minZoomRatio,
        onSelectPreset = { onIntent(CameraIntent.SelectZoomPreset(it)) },
        modifier = Modifier
            .align(Alignment.BottomCenter)
            .padding(bottom = 12.dp)
    )

    if (uiState.isAiDebugOpen) {
        AiTelemetryDebugSheet(
            output = uiState.directorOutput,
            autoShutterStatus = uiState.autoShutterStatus,
            onDismiss = { onIntent(CameraIntent.CloseAiDebug) },
            modifier = Modifier
                .align(Alignment.TopEnd)
                .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
                .padding(top = 68.dp, start = 16.dp, end = 16.dp, bottom = 16.dp)
        )
    }
}

@Composable
private fun CameraTopBar(
    flashMode: CameraFlashMode,
    isGridVisible: Boolean,
    isAutoShutterEnabled: Boolean,
    applyTopInsetPadding: Boolean,
    onCycleFlash: () -> Unit,
    onToggleGrid: () -> Unit,
    onToggleAutoShutter: () -> Unit,
    onOpenStyle: () -> Unit,
    onOpenAiDebug: () -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val flashIconRes = when (flashMode) {
        CameraFlashMode.OFF -> R.drawable.ic_flash_off
        CameraFlashMode.AUTO -> R.drawable.ic_flash_auto
        CameraFlashMode.ON -> R.drawable.ic_flash_on
    }
    val flashDescriptionRes = when (flashMode) {
        CameraFlashMode.OFF -> R.string.accessibility_flash_off
        CameraFlashMode.AUTO -> R.string.accessibility_flash_auto
        CameraFlashMode.ON -> R.string.accessibility_flash_on
    }
    val autoShutterDescriptionRes = if (isAutoShutterEnabled) {
        R.string.accessibility_auto_shutter_on
    } else {
        R.string.accessibility_auto_shutter_off
    }

    val topGradient = Brush.verticalGradient(
        colors = listOf(
            palette.obsidian.copy(alpha = TOP_GRADIENT_ALPHA),
            Color.Transparent
        )
    )

    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(topGradient)
            .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
            .padding(horizontal = 12.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        TigrisIconButton(
            iconRes = flashIconRes,
            contentDescription = stringResource(id = flashDescriptionRes),
            onClick = onCycleFlash,
            selected = flashMode != CameraFlashMode.OFF
        )

        TigrisIconButton(
            iconRes = R.drawable.ic_grid,
            contentDescription = stringResource(id = R.string.accessibility_grid_toggle),
            onClick = onToggleGrid,
            selected = isGridVisible
        )

        TigrisIconButton(
            iconRes = R.drawable.ic_auto_shutter,
            contentDescription = stringResource(id = autoShutterDescriptionRes),
            onClick = onToggleAutoShutter,
            selected = isAutoShutterEnabled
        )

        StyleTopBarButton(
            onClick = onOpenStyle,
            onLongPress = onOpenAiDebug
        )
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun StyleTopBarButton(onClick: () -> Unit, onLongPress: () -> Unit) {
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current
    val clickLabel = stringResource(id = R.string.accessibility_open_style)
    val longClickLabel = stringResource(id = R.string.accessibility_open_ai_debug)

    Box(
        modifier = Modifier
            .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
            .clip(ChamferedShape)
            .combinedClickable(
                role = Role.Button,
                onClickLabel = clickLabel,
                onLongClickLabel = longClickLabel,
                onLongClick = {
                    if (hapticsEnabled) {
                        hapticFeedback.performHapticFeedback(HapticFeedbackType.LongPress)
                    }
                    onLongPress()
                },
                onClick = onClick
            ),
        contentAlignment = Alignment.Center
    ) {
        Icon(
            painter = painterResource(id = R.drawable.ic_style),
            contentDescription = clickLabel,
            tint = Color.White,
            modifier = Modifier.size(24.dp)
        )
    }
}

@Composable
private fun ZoomPresetRow(
    selectedPreset: CameraZoomPreset,
    minZoomRatio: Float,
    onSelectPreset: (CameraZoomPreset) -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val showUltraWide = minZoomRatio <= ULTRA_WIDE_THRESHOLD

    ChamferedSurface(
        modifier = modifier,
        color = palette.obsidian.copy(alpha = ZOOM_PILL_ALPHA),
        borderColor = palette.hairlineBorder.copy(alpha = 0.75f),
        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 4.dp)
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (showUltraWide) {
                ZoomPresetPillItem(
                    label = stringResource(id = R.string.camera_zoom_ultra_wide),
                    selected = selectedPreset == CameraZoomPreset.ULTRA_WIDE,
                    onClick = { onSelectPreset(CameraZoomPreset.ULTRA_WIDE) }
                )
            }
            ZoomPresetPillItem(
                label = stringResource(id = R.string.camera_zoom_wide),
                selected = selectedPreset == CameraZoomPreset.WIDE,
                onClick = { onSelectPreset(CameraZoomPreset.WIDE) }
            )
            ZoomPresetPillItem(
                label = stringResource(id = R.string.camera_zoom_telephoto),
                selected = selectedPreset == CameraZoomPreset.TELEPHOTO,
                onClick = { onSelectPreset(CameraZoomPreset.TELEPHOTO) }
            )
        }
    }
}

@Composable
private fun ZoomPresetPillItem(label: String, selected: Boolean, onClick: () -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    Box(
        modifier = Modifier
            .defaultMinSize(minWidth = 36.dp, minHeight = 30.dp)
            .clip(ChamferedShape)
            .background(
                if (selected) palette.accentPrimary.copy(alpha = 0.16f) else Color.Transparent
            )
            .clickable(role = Role.Button) {
                if (hapticsEnabled) {
                    hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                onClick()
            }
            .padding(horizontal = 8.dp, vertical = 4.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = label,
            style = textStyles.vietnameseDirection.copy(
                fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium
            ),
            color = if (selected) palette.accentPrimary else palette.ivoryInk.copy(alpha = 0.85f),
            maxLines = 1
        )
    }
}

@Composable
private fun CameraBottomPanel(
    uiState: CameraUiState,
    tileSpacing: Dp,
    isTabletop: Boolean,
    onIntent: (CameraIntent) -> Unit,
    onShutterClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val context = LocalContext.current
    val interactionSource = remember { MutableInteractionSource() }

    val modeLabels = listOf(
        stringResource(id = R.string.camera_mode_pose),
        stringResource(id = R.string.camera_mode_filter)
    )
    val selectedTabIndex = if (uiState.bottomMode == CameraBottomMode.POSE) 0 else 1

    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(palette.obsidian.copy(alpha = BOTTOM_PANEL_ALPHA))
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                onClick = {}
            )
            .let { base -> if (isTabletop) base else base.navigationBarsPadding() }
            .padding(top = 10.dp, bottom = if (isTabletop) 16.dp else 14.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        ModeTabs(
            labels = modeLabels,
            selectedIndex = selectedTabIndex,
            onSelect = { index ->
                val mode = if (index == 0) CameraBottomMode.POSE else CameraBottomMode.FILTER
                onIntent(CameraIntent.SelectBottomMode(mode))
            }
        )

        Spacer(modifier = Modifier.height(10.dp))

        when (uiState.bottomMode) {
            CameraBottomMode.POSE -> {
                val displayedPoses = uiState.orderedPoseTemplates.ifEmpty { uiState.poseTemplates }
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    contentPadding = PaddingValues(horizontal = 16.dp),
                    horizontalArrangement = Arrangement.spacedBy(tileSpacing)
                ) {
                    item(key = "pose_none") {
                        ThumbnailTile(
                            image = null,
                            label = stringResource(id = R.string.camera_pose_none),
                            selected = uiState.selectedPoseId == null,
                            onClick = { onIntent(CameraIntent.SelectPose(null)) },
                            placeholderIconRes = R.drawable.ic_none,
                            darkBackdrop = true
                        )
                    }
                    items(items = displayedPoses, key = { it.id }) { template ->
                        ThumbnailTile(
                            image = uiState.poseThumbnails[template.id],
                            label = template.displayName,
                            selected = template.id == uiState.selectedPoseId,
                            onClick = { onIntent(CameraIntent.SelectPose(template.id)) },
                            placeholderIconRes = R.drawable.ic_pose,
                            imageTint = Color.White,
                            darkBackdrop = true,
                            isAiRecommended = template.id in uiState.aiRecommendedPoseIds
                        )
                    }
                }
            }

            CameraBottomMode.FILTER -> {
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    contentPadding = PaddingValues(horizontal = 16.dp),
                    horizontalArrangement = Arrangement.spacedBy(tileSpacing)
                ) {
                    items(items = uiState.packs, key = { it.id }) { pack ->
                        ThumbnailTile(
                            image = uiState.filterThumbnails[pack.id],
                            label = pack.displayName,
                            selected = pack.id == uiState.selectedPackId,
                            onClick = { onIntent(CameraIntent.SelectFilter(pack.id)) },
                            placeholderIconRes = R.drawable.ic_filter,
                            isAiRecommended = pack.id == uiState.aiRecommendedFilterId
                        )
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(if (isTabletop) 18.dp else 14.dp))

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 24.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            LastPhotoThumbnailButton(
                photoUri = uiState.lastSavedPhotoUri,
                onClick = {
                    uiState.lastSavedPhotoUri?.let { uriString ->
                        openPhotoInViewer(context, uriString)
                    }
                }
            )

            TigerShutterButton(
                onClick = onShutterClick,
                enabled = uiState.isCameraReady && !uiState.isCapturing,
                isCapturing = uiState.isCapturing,
                isLockedOnTarget = uiState.isPoseMatched,
                countdownSeconds = uiState.autoShutterStatus.countdownNumber,
                size = SHUTTER_BUTTON_SIZE
            )

            TigrisIconButton(
                iconRes = R.drawable.ic_flip_camera,
                contentDescription = stringResource(id = R.string.accessibility_lens_flip),
                onClick = { onIntent(CameraIntent.SwitchLens) }
            )
        }
    }
}

@Composable
private fun LastPhotoThumbnailButton(photoUri: String?, onClick: () -> Unit) {
    val palette = AtelierTheme.palette
    val context = LocalContext.current

    val thumbnail by produceState<ImageBitmap?>(initialValue = null, photoUri, context) {
        value = if (photoUri == null) null else loadThumbnailBitmap(context, photoUri)
    }

    val borderColor = if (photoUri != null) palette.accentMuted else palette.hairlineBorder
    val contentDescription = stringResource(id = R.string.accessibility_last_photo)

    Box(
        modifier = Modifier
            .size(GALLERY_THUMBNAIL_SIZE)
            .clip(ChamferedShape)
            .background(palette.metallicSurface)
            .border(HAIRLINE_BORDER_WIDTH, borderColor, ChamferedShape)
            .clickable(
                enabled = photoUri != null,
                role = Role.Button,
                onClickLabel = contentDescription,
                onClick = onClick
            ),
        contentAlignment = Alignment.Center
    ) {
        val loadedBitmap = thumbnail
        if (loadedBitmap != null) {
            Image(
                bitmap = loadedBitmap,
                contentDescription = contentDescription,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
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
            contentPadding = PaddingValues(24.dp)
        ) {
            Column(
                modifier = Modifier.fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(18.dp)
            ) {
                ChamferedSurface(
                    color = palette.metallicSurface,
                    borderColor = palette.accentMuted,
                    contentPadding = PaddingValues(16.dp)
                ) {
                    CameraApertureGlyph(
                        tint = palette.accentPrimary,
                        modifier = Modifier.size(40.dp)
                    )
                }

                Text(
                    text = stringResource(id = R.string.camera_permission_rationale),
                    style = textStyles.vietnameseDirection,
                    color = palette.ivoryInk,
                    textAlign = TextAlign.Center
                )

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

@Composable
private fun CameraApertureGlyph(tint: Color, modifier: Modifier = Modifier) {
    val description = stringResource(id = R.string.accessibility_camera_permission_icon)
    Canvas(
        modifier = modifier.semantics {
            contentDescription = description
        }
    ) {
        val stroke = 2.dp.toPx()
        val radius = size.minDimension / 2f - stroke
        val center = Offset(size.width / 2f, size.height / 2f)
        drawCircle(
            color = tint,
            radius = radius,
            center = center,
            style = Stroke(width = stroke)
        )
        drawCircle(
            color = tint,
            radius = radius * 0.44f,
            center = center,
            style = Stroke(width = stroke)
        )
        drawCircle(
            color = tint,
            radius = radius * 0.14f,
            center = center
        )
    }
}

private suspend fun loadThumbnailBitmap(context: Context, uriString: String): ImageBitmap? =
    withContext(Dispatchers.IO) {
        runCatching {
            val uri = Uri.parse(uriString)
            val bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                context.contentResolver.loadThumbnail(
                    uri,
                    Size(THUMBNAIL_DECODE_SIZE_PX, THUMBNAIL_DECODE_SIZE_PX),
                    null
                )
            } else {
                decodeSampledBitmap(context, uri)
            }
            bitmap?.asImageBitmap()
        }.getOrNull()
    }

private fun decodeSampledBitmap(context: Context, uri: Uri): android.graphics.Bitmap? {
    val boundsOptions = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    context.contentResolver.openInputStream(uri)?.use { stream ->
        BitmapFactory.decodeStream(stream, null, boundsOptions)
    }
    var sampleSize = 1
    while (boundsOptions.outWidth / sampleSize > THUMBNAIL_DECODE_SIZE_PX * 2 ||
        boundsOptions.outHeight / sampleSize > THUMBNAIL_DECODE_SIZE_PX * 2
    ) {
        sampleSize *= 2
    }
    val decodeOptions = BitmapFactory.Options().apply { inSampleSize = sampleSize }
    return context.contentResolver.openInputStream(uri)?.use { stream ->
        BitmapFactory.decodeStream(stream, null, decodeOptions)
    }
}

private fun openPhotoInViewer(context: Context, uriString: String) {
    val intent = Intent(Intent.ACTION_VIEW).apply {
        setDataAndType(Uri.parse(uriString), "image/*")
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    runCatching {
        context.startActivity(intent)
    }
}

private fun Context.hasCameraPermission(): Boolean =
    ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
        PackageManager.PERMISSION_GRANTED

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
