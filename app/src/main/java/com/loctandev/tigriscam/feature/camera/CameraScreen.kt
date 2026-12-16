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
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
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
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size as ComposeSize
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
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
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.window.layout.FoldingFeature
import androidx.window.layout.WindowInfoTracker
import com.loctandev.tigriscam.BuildConfig
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.data.pose.PoseTemplate
import com.loctandev.tigriscam.debug.DebugEmulatorSceneHarness
import com.loctandev.tigriscam.debug.DebugInjectedScenePreview
import com.loctandev.tigriscam.gl.GlCameraPreview
import com.loctandev.tigriscam.ui.component.AestheticHarmonyPill
import com.loctandev.tigriscam.ui.component.AiFindSpotButton
import com.loctandev.tigriscam.ui.component.AiTelemetryDebugSheet
import com.loctandev.tigriscam.ui.component.ChamferedButton
import com.loctandev.tigriscam.ui.component.ChamferedButtonStyle
import com.loctandev.tigriscam.ui.component.ChamferedDivider
import com.loctandev.tigriscam.ui.component.ChamferedSurface
import com.loctandev.tigriscam.ui.component.CompositionGridOverlay
import com.loctandev.tigriscam.ui.component.DeadZoneCoachingPill
import com.loctandev.tigriscam.ui.component.FocusExposureMarker
import com.loctandev.tigriscam.ui.component.FriendlyToast
import com.loctandev.tigriscam.ui.component.LevelIndicator
import com.loctandev.tigriscam.ui.component.LightingCoachPill
import com.loctandev.tigriscam.ui.component.ModeTabs
import com.loctandev.tigriscam.ui.component.PartnerLockGuidanceBanner
import com.loctandev.tigriscam.ui.component.PitchGuidancePill
import com.loctandev.tigriscam.ui.component.PolaroidAndPartnerLockPills
import com.loctandev.tigriscam.ui.component.QuickPolaroidReviewSheet
import com.loctandev.tigriscam.ui.component.SceneCameraAngleSight
import com.loctandev.tigriscam.ui.component.SceneSpotterPill
import com.loctandev.tigriscam.ui.component.SubjectPlacementCoachPill
import com.loctandev.tigriscam.ui.component.ThumbnailTile
import com.loctandev.tigriscam.ui.component.TigerShutterButton
import com.loctandev.tigriscam.ui.component.TigrisIconButton
import com.loctandev.tigriscam.ui.component.shouldShowPitchGuidance
import com.loctandev.tigriscam.ui.pose.PoseOutlineOverlay
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import com.loctandev.tigriscam.ui.theme.HAIRLINE_BORDER_WIDTH
import java.util.Locale
import kotlin.math.abs
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

private const val ULTRA_WIDE_THRESHOLD = 0.55f
private const val TOP_GRADIENT_ALPHA = 0.48f
private const val ZOOM_CAPSULE_ALPHA = 0.46f
private const val CAPTURE_FLASH_ALPHA = 0.72f
private const val CAPTURE_FLASH_DURATION_MS = 120L
private const val FOCUS_MARKER_TIMEOUT_MS = 3_000L
private const val THUMBNAIL_DECODE_SIZE_PX = 144

private val STUDIO_DOCK_COLOR = Color(0xF007080B)
private val STUDIO_DOCK_SHAPE = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp)
private val ACTIVE_ZOOM_LENS_BG = Color(0xFF2C2E36)
private val FROSTED_FLIP_BG = Color(0x1FFFFFFF)
private val GALLERY_SHAPE = RoundedCornerShape(12.dp)
private val PERMISSION_CARD_SHAPE = RoundedCornerShape(24.dp)

private val SHUTTER_BUTTON_SIZE = 74.dp
private val SIDE_CONTROL_SIZE = 48.dp
private val TOP_PILL_SIZE = 38.dp
private val TOP_ICON_SIZE = 20.dp
private val ZOOM_BUTTON_SIZE = 30.dp

/**
 * Filters [poses] by optional [category] (`null` = `Tất cả`) while preserving AI top-3 ordering.
 */
internal fun filterPosesByCategory(
    poses: List<PoseTemplate>,
    category: PoseCategory?
): List<PoseTemplate> = if (category == null) {
    poses
} else {
    poses.filter { it.category == category }
}

/**
 * Flagship camera viewfinder screen handling runtime `CAMERA` permission, foldable tabletop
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

    val debugInjectedScene by DebugEmulatorSceneHarness.activeScene.collectAsStateWithLifecycle()

    ObservePitchRollAngles(
        enabled = hasCameraPermission && (!BuildConfig.DEBUG || debugInjectedScene == null),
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
    val context = LocalContext.current
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    var focusPoint by remember { mutableStateOf<Offset?>(null) }
    var focusInteractionCounter by remember { mutableIntStateOf(0) }
    var captureFlashCounter by remember { mutableIntStateOf(0) }
    var showCaptureFlash by remember { mutableStateOf(false) }
    var wasLevel by remember { mutableStateOf(false) }
    var wasPoseMatched by remember { mutableStateOf(false) }
    var wasAutoShutterFired by remember { mutableStateOf(false) }

    val debugInjectedScene by DebugEmulatorSceneHarness.activeScene.collectAsStateWithLifecycle()
    val latestOnIntent by rememberUpdatedState(onIntent)
    DisposableEffect(cameraController, debugInjectedScene) {
        if (BuildConfig.DEBUG && debugInjectedScene != null) {
            cameraController.setFrameAnalyzer(null)
        } else {
            cameraController.setFrameAnalyzer { bitmap224, timestampMs ->
                latestOnIntent(
                    CameraIntent.AnalyzeCameraFrame(
                        bitmap224 = bitmap224,
                        timestampMs = timestampMs
                    )
                )
            }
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
                        .background(STUDIO_DOCK_COLOR),
                    contentAlignment = Alignment.Center
                ) {
                    CameraBottomPanel(
                        uiState = uiState,
                        tileSpacing = 12.dp,
                        isTabletop = true,
                        onIntent = onIntent,
                        onShutterClick = onShutterClick
                    )
                }
            }
        }

        CameraFoldPosture.FLAT -> {
            Box(modifier = modifier.fillMaxSize()) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(palette.obsidian)
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f)
                    ) {
                        val activeDebugScene = debugInjectedScene
                        if (BuildConfig.DEBUG && activeDebugScene != null) {
                            val effectiveVisualZoom =
                                if (uiState.maxZoomRatio <= 1.05f &&
                                    uiState.aiTargetZoomRatio != null
                                ) {
                                    uiState.aiTargetZoomRatio
                                } else {
                                    uiState.zoomRatio
                                }
                            DebugInjectedScenePreview(
                                scene = activeDebugScene,
                                zoomRatio = effectiveVisualZoom,
                                evValue = uiState.evValue,
                                selectedPackId = uiState.selectedPackId,
                                onIntent = onIntent,
                                modifier = Modifier.fillMaxSize()
                            )
                        } else {
                            GlCameraPreview(
                                controller = cameraController,
                                modifier = Modifier.fillMaxSize(),
                                onTapFocusPoint = { point ->
                                    focusPoint = point
                                    focusInteractionCounter += 1
                                }
                            )
                        }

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
                        tileSpacing = 8.dp,
                        isTabletop = false,
                        hasFallbackReviewImage = BuildConfig.DEBUG && debugInjectedScene != null,
                        onIntent = onIntent,
                        onShutterClick = onShutterClick
                    )
                }

                if (uiState.isQuickReviewOpen) {
                    QuickPolaroidReviewSheet(
                        photoUri = uiState.lastSavedPhotoUri,
                        fallbackBitmap = if (BuildConfig.DEBUG) {
                            debugInjectedScene?.fullBitmap
                        } else {
                            null
                        },
                        selectedStyle = uiState.polaroidFrameStyle,
                        showDateStamp = uiState.isPolaroidDateStampEnabled,
                        onSelectStyle = { onIntent(CameraIntent.SelectPolaroidStyle(it)) },
                        onToggleDateStamp = { onIntent(CameraIntent.TogglePolaroidDateStamp) },
                        onPolaroidSaved = { uri, name ->
                            onIntent(CameraIntent.NotifyPolaroidExportSaved(uri, name))
                        },
                        onOpenSystemGallery = {
                            uiState.lastSavedPhotoUri?.let { uriString ->
                                openPhotoInViewer(context, uriString)
                            }
                        },
                        onDismiss = { onIntent(CameraIntent.CloseQuickReview) }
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

    if (!uiState.shouldSuppressPoseOverlay) {
        PoseOutlineOverlay(
            outline = uiState.selectedPoseOutline,
            heightFraction = uiState.poseAnchor.h,
            anchorCx = uiState.poseAnchor.cx,
            anchorCy = uiState.poseAnchor.cy,
            isMatched = uiState.isPoseMatched ||
                uiState.subjectCoach.action ==
                com.loctandev.tigriscam.ai.SubjectCoachAction.POSE_MATCHED,
            mirrorHorizontally = uiState.isPoseMirrored,
            perspectiveTiltXDeg = uiState.posePerspectiveTiltXDeg,
            perspectiveRollZDeg = uiState.posePerspectiveRollZDeg,
            subjectCenterX = uiState.subjectCoach.subjectCenterX,
            subjectCenterY = uiState.subjectCoach.subjectCenterY,
            modifier = Modifier.fillMaxSize()
        )
    }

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

    if (uiState.shouldSuppressPoseOverlay && uiState.toast == null) {
        DeadZoneCoachingPill(
            badgeVi = uiState.deadZoneBadgeVi ?: uiState.cameraAngleBadgeVi,
            modifier = Modifier
                .align(Alignment.Center)
                .padding(horizontal = 24.dp)
        )
    } else if (uiState.isAiAutoDirectorEnabled &&
        uiState.directorOutput != null &&
        uiState.toast == null
    ) {
        SceneCameraAngleSight(
            badgeLabel = uiState.cameraAngleBadgeVi,
            deltaPitchDeg = uiState.aiDeltaPitchDeg,
            rollDegrees = uiState.rollDegrees,
            pitchDegrees = uiState.pitchDegrees,
            isSensorAvailable = uiState.isSensorAvailable,
            isAngleMatched = uiState.isCameraAngleMatched,
            applyTopInsetPadding = applyTopInsetPadding,
            perspectiveGeometry = uiState.directorOutput?.perspectiveGeometry,
            modifier = Modifier.fillMaxSize()
        )
    } else {
        val showPitchPill = shouldShowPitchGuidance(
            hasDirectorOutput = uiState.directorOutput != null,
            hasToast = uiState.toast != null,
            isSensorAvailable = uiState.isSensorAvailable,
            pitchDegrees = uiState.pitchDegrees,
            aiDeltaPitchDeg = uiState.aiDeltaPitchDeg
        )
        if (showPitchPill) {
            PitchGuidancePill(
                deltaPitchDeg = uiState.aiDeltaPitchDeg,
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
                    .padding(top = 64.dp, start = 24.dp, end = 24.dp)
            )
        }
    }

    if (!uiState.shouldSuppressPoseOverlay &&
        uiState.toast == null &&
        uiState.directorOutput?.lightingReport?.coachingBadgeVi != null
    ) {
        LightingCoachPill(
            lighting = uiState.directorOutput.lightingReport,
            modifier = Modifier
                .align(Alignment.TopCenter)
                .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
                .padding(top = 100.dp, start = 20.dp, end = 20.dp)
        )
    }

    FriendlyToast(
        message = uiState.toast?.message,
        iconRes = uiState.toast?.iconRes,
        isProblem = uiState.toast?.isProblem == true,
        modifier = Modifier
            .align(Alignment.TopCenter)
            .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
            .padding(top = 64.dp, start = 24.dp, end = 24.dp)
    )

    if (!uiState.shouldSuppressPoseOverlay &&
        uiState.toast == null &&
        uiState.isPartnerAngleLocked
    ) {
        val deltaPitchLock = uiState.pitchDegrees - uiState.partnerLockedPitchDeg
        val deltaRollLock = uiState.rollDegrees - uiState.partnerLockedRollDeg
        val isLockAligned =
            abs(deltaPitchLock) <= 3.5f && abs(deltaRollLock) <= 2.5f
        PartnerLockGuidanceBanner(
            isAngleAligned = isLockAligned,
            deltaPitchFromLockDeg = deltaPitchLock,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 104.dp, start = 16.dp, end = 16.dp)
        )
    } else if (!uiState.shouldSuppressPoseOverlay &&
        uiState.toast == null &&
        uiState.subjectCoach.hasPerson
    ) {
        SubjectPlacementCoachPill(
            feedback = uiState.subjectCoach,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 104.dp, start = 18.dp, end = 18.dp)
        )
    } else if (!uiState.shouldSuppressPoseOverlay &&
        uiState.toast == null &&
        uiState.sceneSpotterHint != null
    ) {
        SceneSpotterPill(
            hint = uiState.sceneSpotterHint,
            onClick = { onIntent(CameraIntent.ApplySceneSpotterHint) },
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 104.dp, start = 20.dp, end = 20.dp)
        )
    } else if (
        !uiState.shouldSuppressPoseOverlay &&
        uiState.toast == null &&
        uiState.directorOutput?.aestheticHarmony?.coachingBadgeVi != null
    ) {
        AestheticHarmonyPill(
            harmony = uiState.directorOutput.aestheticHarmony,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 104.dp, start = 18.dp, end = 18.dp)
        )
    }

    val displayedZoomRatio =
        if (uiState.maxZoomRatio <= 1.05f && uiState.aiTargetZoomRatio != null) {
            uiState.aiTargetZoomRatio
        } else {
            uiState.zoomRatio
        }

    PolaroidAndPartnerLockPills(
        polaroidStyle = uiState.polaroidFrameStyle,
        showPartnerLockButton = uiState.selectedPoseId != null || uiState.isPartnerAngleLocked,
        isPartnerLocked = uiState.isPartnerAngleLocked,
        onCyclePolaroid = { onIntent(CameraIntent.CyclePolaroidStyle) },
        onTogglePartnerLock = { onIntent(CameraIntent.TogglePartnerAngleLock) },
        modifier = Modifier
            .align(Alignment.BottomStart)
            .padding(bottom = 12.dp, start = 12.dp)
    )

    ZoomPresetRow(
        selectedPreset = uiState.zoomPreset,
        activeZoomRatio = displayedZoomRatio,
        minZoomRatio = uiState.minZoomRatio,
        onSelectPreset = { onIntent(CameraIntent.SelectZoomPreset(it)) },
        modifier = Modifier
            .align(Alignment.BottomCenter)
            .padding(bottom = 12.dp)
    )

    AiFindSpotButton(
        isAnalyzing = uiState.isAiSceneAnalyzing,
        isAutoEnabled = uiState.isAiAutoDirectorEnabled,
        onClick = { onIntent(CameraIntent.RequestAiSceneDirector) },
        onToggleAuto = { onIntent(CameraIntent.ToggleAiAutoDirector) },
        modifier = Modifier
            .align(Alignment.BottomEnd)
            .padding(bottom = 12.dp, end = 12.dp)
    )

    if (uiState.isAiDebugOpen) {
        AiTelemetryDebugSheet(
            output = uiState.directorOutput,
            autoShutterStatus = uiState.autoShutterStatus,
            onDismiss = { onIntent(CameraIntent.CloseAiDebug) },
            modifier = Modifier
                .align(Alignment.TopEnd)
                .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
                .padding(top = 64.dp, start = 16.dp, end = 16.dp, bottom = 16.dp)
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
            Color.Black.copy(alpha = TOP_GRADIENT_ALPHA),
            Color.Transparent
        )
    )

    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(topGradient)
            .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
            .padding(horizontal = 16.dp, vertical = 8.dp),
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
    val palette = AtelierTheme.palette
    val context = LocalContext.current
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current
    val clickLabel = stringResource(id = R.string.accessibility_open_style)
    val longClickLabel = stringResource(id = R.string.accessibility_open_ai_debug)

    Box(
        modifier = Modifier
            .defaultMinSize(minWidth = SIDE_CONTROL_SIZE, minHeight = SIDE_CONTROL_SIZE)
            .clip(CircleShape)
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
                onClick = {
                    if (hapticsEnabled) {
                        hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    }
                    onClick()
                }
            ),
        contentAlignment = Alignment.Center
    ) {
        Box(
            modifier = Modifier
                .size(TOP_PILL_SIZE)
                .clip(CircleShape)
                .background(Color.Black.copy(alpha = 0.42f))
                .border(0.5.dp, Color.White.copy(alpha = 0.12f), CircleShape),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                painter = painterResource(id = R.drawable.ic_style),
                contentDescription = clickLabel,
                tint = palette.ivoryInk,
                modifier = Modifier.size(TOP_ICON_SIZE)
            )
        }
    }
}

@Composable
private fun ZoomPresetRow(
    selectedPreset: CameraZoomPreset,
    activeZoomRatio: Float,
    minZoomRatio: Float,
    onSelectPreset: (CameraZoomPreset) -> Unit,
    modifier: Modifier = Modifier
) {
    val showUltraWide = minZoomRatio <= ULTRA_WIDE_THRESHOLD

    @Composable
    fun formatLensLabel(preset: CameraZoomPreset, defaultRes: Int): String {
        if (selectedPreset != preset) return stringResource(id = defaultRes)
        return if (abs(activeZoomRatio - preset.ratio) >= 0.12f) {
            String.format(Locale.US, "%.1fx", activeZoomRatio)
        } else {
            stringResource(id = defaultRes)
        }
    }

    Row(
        modifier = modifier
            .clip(RoundedCornerShape(50))
            .background(Color.Black.copy(alpha = ZOOM_CAPSULE_ALPHA))
            .border(0.5.dp, Color.White.copy(alpha = 0.12f), RoundedCornerShape(50))
            .padding(horizontal = 4.dp, vertical = 4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (showUltraWide) {
            ZoomPresetPillItem(
                label = formatLensLabel(
                    CameraZoomPreset.ULTRA_WIDE,
                    R.string.camera_zoom_ultra_wide
                ),
                selected = selectedPreset == CameraZoomPreset.ULTRA_WIDE,
                onClick = { onSelectPreset(CameraZoomPreset.ULTRA_WIDE) }
            )
        }
        ZoomPresetPillItem(
            label = formatLensLabel(CameraZoomPreset.WIDE, R.string.camera_zoom_wide),
            selected = selectedPreset == CameraZoomPreset.WIDE,
            onClick = { onSelectPreset(CameraZoomPreset.WIDE) }
        )
        ZoomPresetPillItem(
            label = formatLensLabel(CameraZoomPreset.TELEPHOTO, R.string.camera_zoom_telephoto),
            selected = selectedPreset == CameraZoomPreset.TELEPHOTO,
            onClick = { onSelectPreset(CameraZoomPreset.TELEPHOTO) }
        )
    }
}

@Composable
private fun ZoomPresetPillItem(label: String, selected: Boolean, onClick: () -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current
    val pillWidth = if (selected && label.length >= 4) 36.dp else ZOOM_BUTTON_SIZE

    Box(
        modifier = Modifier
            .defaultMinSize(minWidth = pillWidth, minHeight = ZOOM_BUTTON_SIZE)
            .clip(CircleShape)
            .background(if (selected) ACTIVE_ZOOM_LENS_BG else Color.Transparent)
            .border(
                width = 0.5.dp,
                color = if (selected) Color.White.copy(alpha = 0.14f) else Color.Transparent,
                shape = CircleShape
            )
            .clickable(role = Role.Button) {
                if (hapticsEnabled) {
                    hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                onClick()
            }
            .padding(horizontal = 3.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = label,
            style = textStyles.vietnameseDirection.copy(
                fontSize = if (selected) 12.sp else 11.sp,
                lineHeight = 14.sp,
                letterSpacing = 0.sp,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium
            ),
            color = if (selected) palette.accentPrimary else palette.ivoryInk.copy(alpha = 0.82f),
            maxLines = 1
        )
    }
}

@Composable
private fun CameraBottomPanel(
    uiState: CameraUiState,
    tileSpacing: Dp,
    isTabletop: Boolean,
    hasFallbackReviewImage: Boolean = false,
    onIntent: (CameraIntent) -> Unit,
    onShutterClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val interactionSource = remember { MutableInteractionSource() }

    var isStripExpanded by rememberSaveable { mutableStateOf(true) }
    val selectedPoseCategory = uiState.selectedPoseCategory

    val modeLabels = listOf(
        stringResource(id = R.string.camera_mode_pose),
        stringResource(id = R.string.camera_mode_filter)
    )
    val selectedTabIndex = if (uiState.bottomMode == CameraBottomMode.POSE) 0 else 1

    val dockModifier = if (isTabletop) {
        modifier
            .fillMaxWidth()
            .background(STUDIO_DOCK_COLOR)
    } else {
        modifier
            .fillMaxWidth()
            .clip(STUDIO_DOCK_SHAPE)
            .background(STUDIO_DOCK_COLOR)
            .border(
                width = HAIRLINE_BORDER_WIDTH,
                color = Color.White.copy(alpha = 0.10f),
                shape = STUDIO_DOCK_SHAPE
            )
    }

    Column(
        modifier = dockModifier
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                onClick = {}
            )
            .let { base -> if (isTabletop) base else base.navigationBarsPadding() }
            .padding(top = 12.dp, bottom = if (isTabletop) 16.dp else 16.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        ModeTabs(
            labels = modeLabels,
            selectedIndex = selectedTabIndex,
            isExpanded = isStripExpanded,
            showExpandChevron = true,
            onSelect = { index ->
                val mode = if (index == 0) CameraBottomMode.POSE else CameraBottomMode.FILTER
                isStripExpanded = true
                onIntent(CameraIntent.SelectBottomMode(mode))
            },
            onReselect = {
                isStripExpanded = !isStripExpanded
            }
        )

        AnimatedVisibility(
            visible = isStripExpanded && !uiState.isPartnerAngleLocked,
            enter = fadeIn() + expandVertically(),
            exit = fadeOut() + shrinkVertically()
        ) {
            Column(
                modifier = Modifier.fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Spacer(modifier = Modifier.height(10.dp))

                when (uiState.bottomMode) {
                    CameraBottomMode.POSE -> {
                        PoseCategoryChipRow(
                            selectedCategory = selectedPoseCategory,
                            onSelectCategory = { nextCategory ->
                                onIntent(CameraIntent.SelectPoseCategory(nextCategory))
                            }
                        )

                        Spacer(modifier = Modifier.height(10.dp))

                        val basePoses =
                            uiState.orderedPoseTemplates.ifEmpty { uiState.poseTemplates }
                        val displayedPoses = filterPosesByCategory(
                            poses = basePoses,
                            category = selectedPoseCategory
                        )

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
                                val isPoseSelected = template.id == uiState.selectedPoseId
                                ThumbnailTile(
                                    image = uiState.poseThumbnails[template.id],
                                    label = template.displayName,
                                    selected = isPoseSelected,
                                    onClick = { onIntent(CameraIntent.SelectPose(template.id)) },
                                    placeholderIconRes = R.drawable.ic_pose,
                                    imageTint = if (isPoseSelected) {
                                        palette.accentPrimary
                                    } else {
                                        Color.White.copy(alpha = 0.88f)
                                    },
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
            }
        }

        Spacer(modifier = Modifier.height(if (isTabletop) 18.dp else 16.dp))

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 28.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            LastPhotoThumbnailButton(
                photoUri = uiState.lastSavedPhotoUri,
                hasFallbackImage = hasFallbackReviewImage,
                onClick = {
                    onIntent(CameraIntent.OpenQuickReview)
                }
            )

            TigerShutterButton(
                onClick = onShutterClick,
                enabled = uiState.isCameraReady && !uiState.isCapturing,
                isCapturing = uiState.isCapturing,
                isLockedOnTarget = uiState.isPoseMatched,
                isAutoShutterArmed = uiState.autoShutterMode != AutoShutterMode.OFF,
                countdownSeconds = uiState.autoShutterStatus.countdownNumber,
                size = SHUTTER_BUTTON_SIZE
            )

            LensFlipButton(
                onClick = { onIntent(CameraIntent.SwitchLens) }
            )
        }
    }
}

@Composable
private fun PoseCategoryChipRow(
    selectedCategory: PoseCategory?,
    onSelectCategory: (PoseCategory?) -> Unit
) {
    val categories: List<Pair<PoseCategory?, Int>> = listOf(
        null to R.string.pose_category_all,
        PoseCategory.HER to R.string.pose_category_her,
        PoseCategory.HIM to R.string.pose_category_him,
        PoseCategory.DUO to R.string.pose_category_duo,
        PoseCategory.CREW to R.string.pose_category_crew
    )

    LazyRow(
        modifier = Modifier.fillMaxWidth(),
        contentPadding = PaddingValues(horizontal = 16.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
        verticalAlignment = Alignment.CenterVertically
    ) {
        items(
            items = categories,
            key = { (category, _) -> category?.name ?: "ALL" }
        ) { (category, labelRes) ->
            PoseCategoryChip(
                label = stringResource(id = labelRes),
                selected = selectedCategory == category,
                onClick = { onSelectCategory(category) }
            )
        }
    }
}

@Composable
private fun PoseCategoryChip(label: String, selected: Boolean, onClick: () -> Unit) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val containerColor = if (selected) {
        palette.accentPrimary.copy(alpha = 0.16f)
    } else {
        Color(0xFF15171E)
    }
    val borderColor = if (selected) {
        palette.accentPrimary.copy(alpha = 0.72f)
    } else {
        Color.White.copy(alpha = 0.10f)
    }
    val textColor = if (selected) palette.accentPrimary else palette.warmAsh

    Surface(
        onClick = {
            if (hapticsEnabled) {
                hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            }
            onClick()
        },
        modifier = Modifier.semantics { this.selected = selected },
        shape = CircleShape,
        color = containerColor,
        border = BorderStroke(width = 0.75.dp, color = borderColor),
        shadowElevation = 0.dp,
        tonalElevation = 0.dp
    ) {
        Text(
            text = label,
            style = textStyles.vietnameseDirection.copy(
                fontSize = 11.sp,
                lineHeight = 14.sp,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium
            ),
            color = textColor,
            maxLines = 1,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
        )
    }
}

@Composable
private fun LensFlipButton(onClick: () -> Unit) {
    val palette = AtelierTheme.palette
    val context = LocalContext.current
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current
    val description = stringResource(id = R.string.accessibility_lens_flip)

    Box(
        modifier = Modifier
            .size(SIDE_CONTROL_SIZE)
            .clip(CircleShape)
            .background(FROSTED_FLIP_BG)
            .border(0.75.dp, Color.White.copy(alpha = 0.12f), CircleShape)
            .clickable(role = Role.Button) {
                if (hapticsEnabled) {
                    hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                onClick()
            },
        contentAlignment = Alignment.Center
    ) {
        Icon(
            painter = painterResource(id = R.drawable.ic_flip_camera),
            contentDescription = description,
            tint = palette.ivoryInk,
            modifier = Modifier.size(21.dp)
        )
    }
}

@Composable
private fun LastPhotoThumbnailButton(
    photoUri: String?,
    hasFallbackImage: Boolean = false,
    onClick: () -> Unit
) {
    val palette = AtelierTheme.palette
    val context = LocalContext.current

    val thumbnail by produceState<ImageBitmap?>(initialValue = null, photoUri, context) {
        value = if (photoUri == null) null else loadThumbnailBitmap(context, photoUri)
    }

    val isEnabled = photoUri != null || hasFallbackImage
    val borderColor = if (isEnabled) {
        Color.White.copy(alpha = 0.24f)
    } else {
        Color.White.copy(alpha = 0.14f)
    }
    val contentDescription = stringResource(id = R.string.accessibility_last_photo)

    Box(
        modifier = Modifier
            .size(SIDE_CONTROL_SIZE)
            .clip(GALLERY_SHAPE)
            .background(Color(0xFF171920))
            .border(HAIRLINE_BORDER_WIDTH, borderColor, GALLERY_SHAPE)
            .clickable(
                enabled = isEnabled,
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
        } else {
            StackedPhotoPlaceholderGlyph(
                tint = palette.ivoryInk.copy(alpha = 0.45f),
                modifier = Modifier.size(20.dp)
            )
        }
    }
}

@Composable
private fun StackedPhotoPlaceholderGlyph(tint: Color, modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val stroke = 1.35.dp.toPx()
        val w = size.width
        val h = size.height
        val corner = 3.dp.toPx()

        drawRoundRect(
            color = tint,
            topLeft = Offset(w * 0.10f, h * 0.16f),
            size = ComposeSize(w * 0.80f, h * 0.68f),
            cornerRadius = CornerRadius(corner, corner),
            style = Stroke(width = stroke)
        )
        drawCircle(
            color = tint,
            radius = w * 0.08f,
            center = Offset(w * 0.34f, h * 0.38f)
        )
        val mountainPath = Path().apply {
            moveTo(w * 0.18f, h * 0.72f)
            lineTo(w * 0.44f, h * 0.50f)
            lineTo(w * 0.62f, h * 0.64f)
            lineTo(w * 0.74f, h * 0.54f)
            lineTo(w * 0.84f, h * 0.72f)
        }
        drawPath(
            path = mountainPath,
            color = tint,
            style = Stroke(width = stroke, cap = StrokeCap.Round, join = StrokeJoin.Round)
        )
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
            shape = PERMISSION_CARD_SHAPE,
            color = palette.deepSlate,
            borderColor = palette.hairlineBorder,
            contentPadding = PaddingValues(28.dp)
        ) {
            Column(
                modifier = Modifier.fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(20.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(68.dp)
                        .clip(CircleShape)
                        .background(palette.metallicSurface)
                        .border(0.75.dp, palette.accentPrimary.copy(alpha = 0.45f), CircleShape),
                    contentAlignment = Alignment.Center
                ) {
                    CameraApertureGlyph(
                        tint = palette.accentPrimary,
                        modifier = Modifier.size(34.dp)
                    )
                }

                Text(
                    text = stringResource(id = R.string.camera_permission_rationale),
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 15.sp,
                        lineHeight = 22.sp
                    ),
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
        val stroke = 1.75.dp.toPx()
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
