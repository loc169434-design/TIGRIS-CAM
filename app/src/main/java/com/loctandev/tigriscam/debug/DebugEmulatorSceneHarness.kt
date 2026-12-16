package com.loctandev.tigriscam.debug

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.os.SystemClock
import android.util.Log
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.core.content.ContextCompat
import com.loctandev.tigriscam.BuildConfig
import com.loctandev.tigriscam.ai.TigrisDirectorInterpreter
import com.loctandev.tigriscam.capture.PolaroidFrameStyle
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.feature.camera.CameraIntent
import java.io.File
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

/**
 * Snapshot of a high-resolution test photograph injected into the debug emulator viewfinder.
 */
data class DebugInjectedScene(
    val imagePath: String,
    val fullBitmap: Bitmap,
    val imageBitmap: ImageBitmap,
    val simPitchDeg: Float = 2.5f,
    val simRollDeg: Float = 0.0f,
    val sequenceId: Long = SystemClock.elapsedRealtime()
)

/**
 * Debug-only (`BuildConfig.DEBUG`) scene & person injection harness allowing automated Android
 * Emulator visual verification of live `OnDeviceDirectorEngine` (`TigrisDirectorNet v9` +
 * MediaPipe `PoseLandmarker` & `ObjectDetector` + `SceneLightingAnalyzer` + `PoseOutlineOverlay`).
 */
object DebugEmulatorSceneHarness {
    const val ACTION_DEBUG_INJECT_SCENE = "com.loctandev.tigriscam.DEBUG_INJECT_SCENE"
    private const val EXTRA_CLEAR = "clear"
    private const val EXTRA_IMAGE_PATH = "image_path"
    private const val EXTRA_SIM_PITCH = "sim_pitch"
    private const val EXTRA_SIM_ROLL = "sim_roll"
    private const val EXTRA_CATEGORY = "category"
    private const val EXTRA_AUTO_DIRECTOR = "auto_director"
    private const val EXTRA_OPEN_DEBUG = "open_debug"
    private const val EXTRA_OPEN_REVIEW = "open_review"
    private const val EXTRA_POLAROID_STYLE = "polaroid_style"
    private const val EXTRA_PARTNER_LOCK = "partner_lock"
    private const val EXTRA_FILTER_ID = "filter_id"
    private const val EXTRA_ZOOM_RATIO = "zoom_ratio"
    private const val TAG = "DebugSceneHarness"

    private val _activeScene = MutableStateFlow<DebugInjectedScene?>(null)
    val activeScene: StateFlow<DebugInjectedScene?> = _activeScene.asStateFlow()

    fun clear() {
        _activeScene.value = null
    }

    fun registerDebugReceiver(
        context: Context,
        onDispatchIntent: (CameraIntent) -> Unit
    ): BroadcastReceiver? {
        if (!BuildConfig.DEBUG) return null

        val receiver = object : BroadcastReceiver() {
            override fun onReceive(ctx: Context, intent: Intent) {
                if (intent.action != ACTION_DEBUG_INJECT_SCENE) return

                if (intent.getBooleanExtra(EXTRA_CLEAR, false)) {
                    clear()
                    return
                }

                if (intent.hasExtra(EXTRA_OPEN_DEBUG)) {
                    val open = intent.getBooleanExtra(EXTRA_OPEN_DEBUG, false)
                    onDispatchIntent(
                        if (open) CameraIntent.OpenAiDebug else CameraIntent.CloseAiDebug
                    )
                }

                if (intent.hasExtra(EXTRA_OPEN_REVIEW)) {
                    val open = intent.getBooleanExtra(EXTRA_OPEN_REVIEW, false)
                    onDispatchIntent(
                        if (open) CameraIntent.OpenQuickReview else CameraIntent.CloseQuickReview
                    )
                }

                if (intent.hasExtra(EXTRA_POLAROID_STYLE)) {
                    val rawStyle = intent.getStringExtra(EXTRA_POLAROID_STYLE)?.trim()?.uppercase()
                    val style = PolaroidFrameStyle.entries.firstOrNull { it.name == rawStyle }
                    if (style != null) {
                        onDispatchIntent(CameraIntent.SelectPolaroidStyle(style))
                    }
                }

                if (intent.hasExtra(EXTRA_PARTNER_LOCK)) {
                    onDispatchIntent(CameraIntent.TogglePartnerAngleLock)
                }

                if (intent.hasExtra(EXTRA_FILTER_ID)) {
                    val filterId = intent.getStringExtra(EXTRA_FILTER_ID)?.trim()
                    if (!filterId.isNullOrEmpty()) {
                        onDispatchIntent(CameraIntent.SelectFilter(filterId))
                    }
                }

                if (intent.hasExtra(EXTRA_CATEGORY)) {
                    val rawCat = intent.getStringExtra(EXTRA_CATEGORY)?.trim()?.uppercase()
                    val category = when (rawCat) {
                        "HER" -> PoseCategory.HER
                        "HIM" -> PoseCategory.HIM
                        "DUO" -> PoseCategory.DUO
                        "CREW" -> PoseCategory.CREW
                        else -> null
                    }
                    onDispatchIntent(CameraIntent.SelectPoseCategory(category))
                }

                val rawPath = intent.getStringExtra(EXTRA_IMAGE_PATH)?.trim()
                if (!rawPath.isNullOrEmpty()) {
                    val pitch = intent.getFloatExtra(EXTRA_SIM_PITCH, 2.5f)
                    val roll = intent.getFloatExtra(EXTRA_SIM_ROLL, 0.0f)
                    val hasExplicitZoom = intent.hasExtra(EXTRA_ZOOM_RATIO)
                    val initZoom = intent.getFloatExtra(EXTRA_ZOOM_RATIO, 1.0f)
                    val resolvedFile = resolveAccessibleFile(ctx, rawPath)
                    if (resolvedFile == null || !resolvedFile.canRead()) {
                        Log.w(TAG, "Cannot read injected scene file: $rawPath")
                        return
                    }
                    val opts = BitmapFactory.Options().apply {
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                    }
                    val decoded = BitmapFactory.decodeFile(resolvedFile.absolutePath, opts)
                    if (decoded == null) {
                        Log.w(TAG, "Failed to decode bitmap: ${resolvedFile.absolutePath}")
                        return
                    }
                    onDispatchIntent(
                        CameraIntent.DebugResetZoomAndFilter(
                            initialZoomRatio = initZoom,
                            lockZoom = hasExplicitZoom
                        )
                    )
                    val wantAuto = intent.getBooleanExtra(EXTRA_AUTO_DIRECTOR, true)
                    onDispatchIntent(CameraIntent.SetAiAutoDirector(wantAuto))
                    if (hasExplicitZoom) {
                        onDispatchIntent(
                            CameraIntent.DebugResetZoomAndFilter(
                                initialZoomRatio = initZoom,
                                lockZoom = true
                            )
                        )
                    }
                    _activeScene.value = DebugInjectedScene(
                        imagePath = resolvedFile.absolutePath,
                        fullBitmap = decoded,
                        imageBitmap = decoded.asImageBitmap(),
                        simPitchDeg = pitch,
                        simRollDeg = roll
                    )
                    onDispatchIntent(
                        CameraIntent.UpdateSensorAngles(
                            pitchDegrees = pitch,
                            rollDegrees = roll,
                            isAvailable = true
                        )
                    )
                } else if (intent.hasExtra(EXTRA_SIM_PITCH) || intent.hasExtra(EXTRA_SIM_ROLL)) {
                    val existing = _activeScene.value
                    val nextPitch = intent.getFloatExtra(
                        EXTRA_SIM_PITCH,
                        existing?.simPitchDeg ?: 2.5f
                    )
                    val nextRoll = intent.getFloatExtra(
                        EXTRA_SIM_ROLL,
                        existing?.simRollDeg ?: 0.0f
                    )
                    if (existing != null) {
                        _activeScene.value = existing.copy(
                            simPitchDeg = nextPitch,
                            simRollDeg = nextRoll,
                            sequenceId = SystemClock.elapsedRealtime()
                        )
                    }
                    onDispatchIntent(
                        CameraIntent.UpdateSensorAngles(
                            pitchDegrees = nextPitch,
                            rollDegrees = nextRoll,
                            isAvailable = true
                        )
                    )
                }
            }
        }

        ContextCompat.registerReceiver(
            context,
            receiver,
            IntentFilter(ACTION_DEBUG_INJECT_SCENE),
            ContextCompat.RECEIVER_EXPORTED
        )
        return receiver
    }

    private fun resolveAccessibleFile(context: Context, rawPath: String): File? {
        val direct = File(rawPath)
        if (direct.isFile && direct.canRead()) return direct
        val name = direct.name
        val candidates = buildList {
            add(File(File(context.cacheDir, "eval"), name))
            add(File(context.cacheDir, rawPath))
            add(File(File(context.filesDir, "eval"), name))
            context.getExternalFilesDir(null)?.let { ext ->
                add(File(File(ext, "eval"), name))
                add(File(ext, rawPath))
            }
        }
        return candidates.firstOrNull { it.isFile && it.canRead() }
    }

    /**
     * Crops a zoomed `224x224` upright frame from [source] matching [ ContentScale.Crop ] inside
     * [viewportAspect] (`width / height`, e.g. `1080 / 1543 = 0.70f`) AND [zoomRatio] (`1.0x..2.4x`)
     * so `OnDeviceDirectorEngine` `[0..1]` coordinates align `1:1` with `PoseOutlineOverlay`.
     */
    internal fun cropZoomedBitmap224(
        source: Bitmap,
        zoomRatio: Float,
        viewportAspect: Float? = null
    ): Bitmap {
        val targetW = TigrisDirectorInterpreter.INPUT_WIDTH
        val targetH = TigrisDirectorInterpreter.INPUT_HEIGHT
        val sw = source.width.coerceAtLeast(1)
        val sh = source.height.coerceAtLeast(1)
        val srcAspect = sw.toFloat() / sh.toFloat()
        val vpAspect = viewportAspect?.takeIf { it in 0.30f..2.50f }
        val baseW: Float
        val baseH: Float
        if (vpAspect != null) {
            if (srcAspect < vpAspect) {
                // Source is taller than viewfinder (e.g. 9:16 inside 0.70f): ContentScale.Crop
                // fills width and center-crops top & bottom!
                baseW = sw.toFloat()
                baseH = sw.toFloat() / vpAspect
            } else {
                // Source is wider than viewfinder (e.g. 3:4 or 4:3 inside 0.70f): ContentScale.Crop
                // fills height and center-crops left & right!
                baseW = sh.toFloat() * vpAspect
                baseH = sh.toFloat()
            }
        } else {
            baseW = sw.toFloat()
            baseH = sh.toFloat()
        }

        val effZoom = zoomRatio.coerceIn(1.0f, 2.4f)
        val cropW = (baseW / effZoom).roundToInt().coerceIn(16, sw)
        val cropH = (baseH / effZoom).roundToInt().coerceIn(16, sh)
        val left = ((sw - cropW) / 2).coerceAtLeast(0)
        val top = ((sh - cropH) / 2).coerceAtLeast(0)

        val out = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val srcRect = Rect(left, top, left + cropW, top + cropH)
        val dstRect = Rect(0, 0, targetW, targetH)
        canvas.drawBitmap(source, srcRect, dstRect, Paint(Paint.FILTER_BITMAP_FLAG))
        return out
    }

    /**
     * Builds a live viewfinder [ColorMatrix] previewing EV exposure compensation + selected film
     * LUT stock grading on the injected scene photograph.
     */
    internal fun buildSimulatedExposureAndLutMatrix(evValue: Float, packId: String): ColorMatrix {
        val evGain = 2.0f.pow((evValue * 0.34f).coerceIn(-0.65f, 0.65f))
        val (rScale, gScale, bScale, sat) = when (packId) {
            "tiger_gold_200" -> floatArrayOf(1.07f, 1.02f, 0.91f, 1.08f)
            "portra_velvet" -> floatArrayOf(1.03f, 1.01f, 0.98f, 0.96f)
            "fuji_classic_jade" -> floatArrayOf(0.96f, 1.04f, 1.02f, 1.05f)
            "cinestill_800t" -> floatArrayOf(0.93f, 1.01f, 1.10f, 1.10f)
            "obsidian_noir" -> floatArrayOf(1.02f, 1.02f, 1.02f, 0.0f)
            "instax_cream" -> floatArrayOf(1.04f, 1.03f, 0.96f, 0.92f)
            "noel_velvet_500t" -> floatArrayOf(1.08f, 1.00f, 0.95f, 1.10f)
            "tet_blossom_400h" -> floatArrayOf(1.04f, 1.02f, 1.01f, 1.04f)
            "seoul_latte" -> floatArrayOf(1.03f, 1.01f, 0.95f, 0.88f)
            "nostalgic_amber" -> floatArrayOf(1.08f, 1.01f, 0.89f, 1.05f)
            "okinawa_sea" -> floatArrayOf(0.97f, 1.03f, 1.07f, 1.08f)
            else -> floatArrayOf(1.0f, 1.0f, 1.0f, 1.0f)
        }
        val colorTone = ColorMatrix(
            floatArrayOf(
                rScale * evGain, 0f, 0f, 0f, 0f,
                0f, gScale * evGain, 0f, 0f, 0f,
                0f, 0f, bScale * evGain, 0f, 0f,
                0f, 0f, 0f, 1f, 0f
            )
        )
        if (sat != 1.0f) {
            val satMatrix = ColorMatrix().apply { setToSaturation(sat) }
            colorTone.timesAssign(satMatrix)
        }
        return colorTone
    }
}

/**
 * Renders the injected high-resolution test photograph inside the camera viewfinder (strictly in
 * `BuildConfig.DEBUG`) and streams `224x224` zoomed frames through the real on-device AI engine.
 */
@Composable
fun DebugInjectedScenePreview(
    scene: DebugInjectedScene,
    zoomRatio: Float,
    evValue: Float,
    selectedPackId: String,
    onIntent: (CameraIntent) -> Unit,
    modifier: Modifier = Modifier
) {
    var previewAspect by remember { mutableFloatStateOf(0.70f) }
    val latestZoom by rememberUpdatedState(zoomRatio)
    val latestPreviewAspect by rememberUpdatedState(previewAspect)
    val latestOnIntent by rememberUpdatedState(onIntent)

    LaunchedEffect(scene.sequenceId) {
        while (isActive) {
            latestOnIntent(
                CameraIntent.UpdateSensorAngles(
                    pitchDegrees = scene.simPitchDeg,
                    rollDegrees = scene.simRollDeg,
                    isAvailable = true
                )
            )
            val cropped224 = withContext(Dispatchers.Default) {
                DebugEmulatorSceneHarness.cropZoomedBitmap224(
                    source = scene.fullBitmap,
                    zoomRatio = latestZoom,
                    viewportAspect = latestPreviewAspect
                )
            }
            latestOnIntent(
                CameraIntent.AnalyzeCameraFrame(
                    bitmap224 = cropped224,
                    timestampMs = SystemClock.elapsedRealtime()
                )
            )
            delay(85L)
        }
    }

    val visualZoom = zoomRatio.coerceIn(1.0f, 2.4f)
    val colorMatrix = DebugEmulatorSceneHarness.buildSimulatedExposureAndLutMatrix(
        evValue = evValue,
        packId = selectedPackId
    )

    Image(
        bitmap = scene.imageBitmap,
        contentDescription = null,
        contentScale = ContentScale.Crop,
        colorFilter = ColorFilter.colorMatrix(colorMatrix),
        modifier = modifier
            .fillMaxSize()
            .onSizeChanged { size ->
                if (size.width > 0 && size.height > 0) {
                    previewAspect = size.width.toFloat() / size.height.toFloat()
                }
            }
            .graphicsLayer {
                scaleX = visualZoom
                scaleY = visualZoom
            }
    )
}
