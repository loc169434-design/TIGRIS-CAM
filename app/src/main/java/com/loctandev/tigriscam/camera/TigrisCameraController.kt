package com.loctandev.tigriscam.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.os.Handler
import android.os.Looper
import android.view.Display
import android.view.Surface
import androidx.camera.core.Camera
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraSelector
import androidx.camera.core.DisplayOrientedMeteringPointFactory
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.SurfaceOrientedMeteringPointFactory
import androidx.camera.core.SurfaceRequest
import androidx.camera.core.ZoomState
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LiveData
import androidx.lifecycle.Observer
import com.google.common.util.concurrent.ListenableFuture
import com.loctandev.tigriscam.capture.FullResPhotoProcessor
import com.loctandev.tigriscam.capture.MediaStorePhotoSaver
import com.loctandev.tigriscam.capture.SavedPhotoResult
import com.loctandev.tigriscam.gl.CameraGlRenderer
import com.loctandev.tigriscam.gl.HaldCubeLoader
import com.loctandev.tigriscam.gl.LutRenderParams
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext

enum class CameraLensFacing {
    BACK,
    FRONT
}

enum class CameraFlashMode {
    OFF,
    ON,
    AUTO
}

enum class CameraZoomPreset(val ratio: Float) {
    ULTRA_WIDE(0.5f),
    WIDE(1.0f),
    TELEPHOTO(2.0f)
}

/**
 * Immutable UI-facing state of the CameraX + GL 3D-LUT controller.
 */
data class CameraControlState(
    val lensFacing: CameraLensFacing = CameraLensFacing.BACK,
    val flashMode: CameraFlashMode = CameraFlashMode.OFF,
    val zoomRatio: Float = 1.0f,
    val minZoomRatio: Float = 1.0f,
    val maxZoomRatio: Float = 1.0f,
    val exposureIndex: Int = 0,
    val exposureRange: IntRange = 0..0,
    val exposureStepEv: Float = 0.0f,
    val isExposureSupported: Boolean = false,
    val isCameraReady: Boolean = false,
    val isCapturing: Boolean = false,
    val activePackId: String? = null,
    val activeLutParams: LutRenderParams = LutRenderParams.IDENTITY,
    val lastError: String? = null
)

/**
 * Pure-JVM clamping and EV math helpers used by [DefaultTigrisCameraController].
 */
object CameraControlMath {
    fun clampZoomRatio(targetRatio: Float, minZoom: Float, maxZoom: Float): Float {
        val safeMin = minZoom.coerceAtLeast(0.1f)
        val safeMax = maxZoom.coerceAtLeast(safeMin)
        return targetRatio.coerceIn(safeMin, safeMax)
    }

    fun clampExposureIndex(targetIndex: Int, minIndex: Int, maxIndex: Int): Int {
        val safeMax = maxOf(minIndex, maxIndex)
        return targetIndex.coerceIn(minIndex, safeMax)
    }

    fun evToExposureIndex(ev: Float, stepEv: Float, minIndex: Int, maxIndex: Int): Int {
        if (stepEv <= 0.0f) return clampExposureIndex(0, minIndex, maxIndex)
        val rawIndex = (ev / stepEv).roundToInt()
        return clampExposureIndex(rawIndex, minIndex, maxIndex)
    }
}

/**
 * Contract for managing CameraX preview + full-resolution offscreen 3D-LUT capture.
 */
interface TigrisCameraController {
    val controlState: StateFlow<CameraControlState>
    val renderer: CameraGlRenderer

    fun bindToLifecycle(lifecycleOwner: LifecycleOwner, display: Display? = null)

    fun updateDisplay(display: Display?)

    fun unbind()

    fun release()

    fun switchLens()

    fun setLensFacing(facing: CameraLensFacing)

    fun setFlashMode(mode: CameraFlashMode)

    fun selectZoomPreset(preset: CameraZoomPreset)

    fun setZoomRatio(ratio: Float)

    fun setExposureCompensationIndex(index: Int)

    fun setExposureCompensationEv(ev: Float)

    fun tapToFocus(x: Float, y: Float, viewWidth: Int, viewHeight: Int, display: Display? = null)

    fun setLut(packId: String, haldBitmap: Bitmap, params: LutRenderParams)

    fun updateLutParams(params: LutRenderParams)

    fun clearLut()

    suspend fun capturePhoto(): Result<SavedPhotoResult>
}

/**
 * Default [TigrisCameraController] backed by CameraX `Preview` + `ImageCapture`,
 * [CameraGlRenderer], [FullResPhotoProcessor], and [MediaStorePhotoSaver].
 */
class DefaultTigrisCameraController(
    context: Context,
    private val photoProcessor: FullResPhotoProcessor = FullResPhotoProcessor(),
    private val photoSaver: MediaStorePhotoSaver = MediaStorePhotoSaver(context.applicationContext)
) : TigrisCameraController {

    private val appContext: Context = context.applicationContext
    private val mainExecutor = ContextCompat.getMainExecutor(appContext)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val captureExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "TigrisCaptureWorker").apply { isDaemon = true }
    }
    private val captureDispatcher: ExecutorCoroutineDispatcher =
        captureExecutor.asCoroutineDispatcher()

    private val lutLock = Any()
    private val isCapturingFlag = AtomicBoolean(false)
    private val isReleasedFlag = AtomicBoolean(false)

    private val _controlState = MutableStateFlow(CameraControlState())
    override val controlState: StateFlow<CameraControlState> = _controlState.asStateFlow()

    private var activePackId: String? = null
    private var activeCubeBytes: ByteArray? = null
    private var activeLutParams: LutRenderParams = LutRenderParams.IDENTITY

    private var cameraProvider: ProcessCameraProvider? = null
    private var boundLifecycleOwner: LifecycleOwner? = null
    private var currentDisplay: Display? = null
    private var activeSurfaceTexture: SurfaceTexture? = null
    private var activeSurfaceRequest: SurfaceRequest? = null
    private var previewUseCase: Preview? = null
    private var imageCaptureUseCase: ImageCapture? = null
    private var boundCamera: Camera? = null
    private var observedZoomLiveData: LiveData<ZoomState>? = null

    private val zoomObserver = Observer<ZoomState> { zoomState ->
        _controlState.update { state ->
            state.copy(
                zoomRatio = zoomState.zoomRatio,
                minZoomRatio = zoomState.minZoomRatio,
                maxZoomRatio = zoomState.maxZoomRatio
            )
        }
    }

    override val renderer: CameraGlRenderer = CameraGlRenderer(
        onSurfaceTextureReady = { surfaceTexture ->
            mainHandler.post {
                if (!isReleasedFlag.get()) {
                    activeSurfaceTexture = surfaceTexture
                    bindUseCasesIfReady()
                }
            }
        },
        onSurfaceTextureReleased = {
            mainHandler.post {
                activeSurfaceTexture = null
                activeSurfaceRequest = null
            }
        }
    )

    override fun bindToLifecycle(lifecycleOwner: LifecycleOwner, display: Display?) {
        if (isReleasedFlag.get()) return
        mainHandler.post {
            if (isReleasedFlag.get()) return@post
            boundLifecycleOwner = lifecycleOwner
            if (display != null) {
                currentDisplay = display
            }
            if (cameraProvider != null) {
                bindUseCasesIfReady()
            } else {
                val future = ProcessCameraProvider.getInstance(appContext)
                future.addListener(
                    {
                        try {
                            cameraProvider = future.get()
                            if (!isReleasedFlag.get() && boundLifecycleOwner != null) {
                                bindUseCasesIfReady()
                            }
                        } catch (error: Throwable) {
                            _controlState.update { state ->
                                if (error.isBenignCameraError()) {
                                    state.copy(isCameraReady = false)
                                } else {
                                    state.copy(
                                        isCameraReady = false,
                                        lastError =
                                            error.message ?: "CameraProvider initialization failed"
                                    )
                                }
                            }
                        }
                    },
                    mainExecutor
                )
            }
        }
    }

    override fun updateDisplay(display: Display?) {
        if (display == null) return
        currentDisplay = display
        val rotation = display.rotation
        previewUseCase?.targetRotation = rotation
        imageCaptureUseCase?.targetRotation = rotation
    }

    override fun unbind() {
        mainHandler.post {
            clearZoomObserver()
            boundLifecycleOwner = null
            boundCamera = null
            previewUseCase = null
            imageCaptureUseCase = null
            activeSurfaceRequest = null
            cameraProvider?.unbindAll()
            _controlState.update { it.copy(isCameraReady = false) }
        }
    }

    override fun release() {
        if (!isReleasedFlag.compareAndSet(false, true)) return
        unbind()
        renderer.release()
        captureDispatcher.close()
    }

    override fun switchLens() {
        val nextFacing = if (_controlState.value.lensFacing == CameraLensFacing.BACK) {
            CameraLensFacing.FRONT
        } else {
            CameraLensFacing.BACK
        }
        setLensFacing(nextFacing)
    }

    override fun setLensFacing(facing: CameraLensFacing) {
        if (_controlState.value.lensFacing == facing) return
        _controlState.update { it.copy(lensFacing = facing) }
        mainHandler.post {
            if (!isReleasedFlag.get()) {
                bindUseCasesIfReady()
            }
        }
    }

    override fun setFlashMode(mode: CameraFlashMode) {
        _controlState.update { it.copy(flashMode = mode) }
        imageCaptureUseCase?.flashMode = mode.toCameraXFlashMode()
    }

    override fun selectZoomPreset(preset: CameraZoomPreset) {
        setZoomRatio(preset.ratio)
    }

    override fun setZoomRatio(ratio: Float) {
        val camera = boundCamera ?: return
        val state = _controlState.value
        val clamped = CameraControlMath.clampZoomRatio(
            targetRatio = ratio,
            minZoom = state.minZoomRatio,
            maxZoom = state.maxZoomRatio
        )
        camera.cameraControl.setZoomRatio(clamped)
            .observeNonCancellationFailures("Failed to update zoom")
    }

    override fun setExposureCompensationIndex(index: Int) {
        val camera = boundCamera ?: return
        val exposureState = camera.cameraInfo.exposureState
        if (!exposureState.isExposureCompensationSupported) return
        val range = exposureState.exposureCompensationRange
        val clamped = CameraControlMath.clampExposureIndex(index, range.lower, range.upper)
        camera.cameraControl.setExposureCompensationIndex(clamped)
            .observeNonCancellationFailures("Failed to update exposure")
        _controlState.update { it.copy(exposureIndex = clamped) }
    }

    override fun setExposureCompensationEv(ev: Float) {
        val camera = boundCamera ?: return
        val exposureState = camera.cameraInfo.exposureState
        if (!exposureState.isExposureCompensationSupported) return
        val range = exposureState.exposureCompensationRange
        val step = exposureState.exposureCompensationStep.toFloat()
        val index = CameraControlMath.evToExposureIndex(ev, step, range.lower, range.upper)
        setExposureCompensationIndex(index)
    }

    override fun tapToFocus(
        x: Float,
        y: Float,
        viewWidth: Int,
        viewHeight: Int,
        display: Display?
    ) {
        val camera = boundCamera ?: return
        if (viewWidth <= 0 || viewHeight <= 0) return

        val effectiveDisplay = display ?: currentDisplay
        val factory = if (effectiveDisplay != null) {
            DisplayOrientedMeteringPointFactory(
                effectiveDisplay,
                camera.cameraInfo,
                viewWidth.toFloat(),
                viewHeight.toFloat()
            )
        } else {
            SurfaceOrientedMeteringPointFactory(viewWidth.toFloat(), viewHeight.toFloat())
        }
        val meteringPoint = factory.createPoint(x, y)
        val action = FocusMeteringAction.Builder(
            meteringPoint,
            FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
        )
            .setAutoCancelDuration(FOCUS_AUTO_CANCEL_SECONDS, TimeUnit.SECONDS)
            .build()
        camera.cameraControl.startFocusAndMetering(action)
            .observeNonCancellationFailures("Failed to focus")
    }

    override fun setLut(packId: String, haldBitmap: Bitmap, params: LutRenderParams) {
        val cubeBytes = synchronized(lutLock) {
            if (packId == activePackId && activeCubeBytes != null) {
                activeCubeBytes
            } else {
                null
            }
        } ?: HaldCubeLoader.extractRgbaBytes(haldBitmap)

        synchronized(lutLock) {
            activePackId = packId
            activeCubeBytes = cubeBytes
            activeLutParams = params
        }
        renderer.setLutCubeBytes(packId = packId, cubeBytes = cubeBytes, params = params)
        _controlState.update {
            it.copy(
                activePackId = packId,
                activeLutParams = params
            )
        }
    }

    override fun updateLutParams(params: LutRenderParams) {
        synchronized(lutLock) {
            activeLutParams = params
        }
        renderer.updateLutParams(params)
        _controlState.update { it.copy(activeLutParams = params) }
    }

    override fun clearLut() {
        synchronized(lutLock) {
            activePackId = null
            activeCubeBytes = null
            activeLutParams = LutRenderParams.IDENTITY
        }
        renderer.clearLut()
        _controlState.update {
            it.copy(
                activePackId = null,
                activeLutParams = LutRenderParams.IDENTITY
            )
        }
    }

    override suspend fun capturePhoto(): Result<SavedPhotoResult> {
        val capture = imageCaptureUseCase
            ?: return Result.failure(IllegalStateException("Camera ImageCapture is not bound"))
        if (!isCapturingFlag.compareAndSet(false, true)) {
            return Result.failure(IllegalStateException("Capture already in progress"))
        }

        _controlState.update { it.copy(isCapturing = true, lastError = null) }
        return try {
            val rawJpegBytes = captureRawJpegBytes(capture)
            val (cubeBytesSnapshot, paramsSnapshot) = synchronized(lutLock) {
                activeCubeBytes to activeLutParams
            }
            val saved = withContext(captureDispatcher) {
                val processed = photoProcessor.processJpegWithCubeBytes(
                    jpegBytes = rawJpegBytes,
                    lutCubeBytes = cubeBytesSnapshot,
                    params = paramsSnapshot
                )
                photoSaver.save(processed)
            }
            Result.success(saved)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            if (!error.isBenignCameraError()) {
                _controlState.update {
                    it.copy(lastError = error.message ?: "Photo capture failed")
                }
            }
            Result.failure(error)
        } finally {
            isCapturingFlag.set(false)
            _controlState.update { it.copy(isCapturing = false) }
        }
    }

    private suspend fun captureRawJpegBytes(imageCapture: ImageCapture): ByteArray =
        suspendCancellableCoroutine { continuation ->
            imageCapture.takePicture(
                captureExecutor,
                object : ImageCapture.OnImageCapturedCallback() {
                    override fun onCaptureSuccess(image: ImageProxy) {
                        try {
                            check(image.format == ImageFormat.JPEG) {
                                "Unsupported ImageCapture format: ${image.format}"
                            }
                            val buffer = image.planes[0].buffer
                            buffer.rewind()
                            val bytes = ByteArray(buffer.remaining())
                            buffer.get(bytes)
                            if (continuation.isActive) {
                                continuation.resume(bytes)
                            }
                        } catch (error: Throwable) {
                            if (continuation.isActive) {
                                continuation.resumeWith(Result.failure(error))
                            }
                        } finally {
                            image.close()
                        }
                    }

                    override fun onError(exception: ImageCaptureException) {
                        if (continuation.isActive) {
                            continuation.resumeWith(Result.failure(exception))
                        }
                    }
                }
            )
        }

    private fun bindUseCasesIfReady() {
        val provider = cameraProvider ?: return
        val lifecycleOwner = boundLifecycleOwner ?: return
        val surfaceTexture = activeSurfaceTexture ?: return

        clearZoomObserver()
        provider.unbindAll()

        val rotation = currentDisplay?.rotation ?: Surface.ROTATION_0
        val preview = Preview.Builder()
            .setTargetRotation(rotation)
            .build()
        preview.setSurfaceProvider(mainExecutor) { request ->
            val currentTexture = activeSurfaceTexture
            if (currentTexture == null || isReleasedFlag.get()) {
                request.willNotProvideSurface()
                return@setSurfaceProvider
            }
            activeSurfaceRequest = request
            val resolution = request.resolution
            renderer.setPreviewBufferSize(resolution.width, resolution.height)
            currentTexture.setDefaultBufferSize(resolution.width, resolution.height)
            val surface = Surface(currentTexture)
            request.provideSurface(surface, mainExecutor) {
                surface.release()
                if (activeSurfaceRequest === request) {
                    activeSurfaceRequest = null
                }
            }
        }

        val imageCapture = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
            .setFlashMode(_controlState.value.flashMode.toCameraXFlashMode())
            .setTargetRotation(rotation)
            .build()

        val selector = resolveAvailableCameraSelector(provider, _controlState.value.lensFacing)

        try {
            val camera = provider.bindToLifecycle(
                lifecycleOwner,
                selector,
                preview,
                imageCapture
            )
            previewUseCase = preview
            imageCaptureUseCase = imageCapture
            boundCamera = camera

            val zoomLiveData = camera.cameraInfo.zoomState
            observedZoomLiveData = zoomLiveData
            zoomLiveData.observe(lifecycleOwner, zoomObserver)

            val exposureState = camera.cameraInfo.exposureState
            val range = exposureState.exposureCompensationRange
            val step = exposureState.exposureCompensationStep.toFloat()
            _controlState.update {
                it.copy(
                    isCameraReady = true,
                    isExposureSupported = exposureState.isExposureCompensationSupported,
                    exposureIndex = exposureState.exposureCompensationIndex,
                    exposureRange = range.lower..range.upper,
                    exposureStepEv = step,
                    lastError = null
                )
            }
        } catch (error: Throwable) {
            boundCamera = null
            _controlState.update { state ->
                if (error.isBenignCameraError()) {
                    state.copy(isCameraReady = false)
                } else {
                    state.copy(
                        isCameraReady = false,
                        lastError = error.message ?: "Failed to bind CameraX use cases"
                    )
                }
            }
        }
    }

    private fun resolveAvailableCameraSelector(
        provider: ProcessCameraProvider,
        preferredFacing: CameraLensFacing
    ): CameraSelector {
        val preferred = if (preferredFacing == CameraLensFacing.FRONT) {
            CameraSelector.DEFAULT_FRONT_CAMERA
        } else {
            CameraSelector.DEFAULT_BACK_CAMERA
        }
        if (runCatching { provider.hasCamera(preferred) }.getOrDefault(false)) {
            return preferred
        }
        val fallback = if (preferredFacing == CameraLensFacing.FRONT) {
            CameraSelector.DEFAULT_BACK_CAMERA
        } else {
            CameraSelector.DEFAULT_FRONT_CAMERA
        }
        return if (runCatching { provider.hasCamera(fallback) }.getOrDefault(false)) {
            fallback
        } else {
            preferred
        }
    }

    private fun clearZoomObserver() {
        observedZoomLiveData?.removeObserver(zoomObserver)
        observedZoomLiveData = null
    }

    private fun <T> ListenableFuture<T>.observeNonCancellationFailures(fallbackMessage: String) {
        addListener(
            {
                try {
                    get()
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                } catch (error: Throwable) {
                    if (!error.isBenignCameraError()) {
                        _controlState.update {
                            it.copy(lastError = error.message ?: fallbackMessage)
                        }
                    }
                }
            },
            mainExecutor
        )
    }

    private fun Throwable?.isBenignCameraError(): Boolean {
        var current: Throwable? = this
        val visited = HashSet<Throwable>()
        while (current != null && visited.add(current)) {
            if (current is CameraControl.OperationCanceledException ||
                current is CancellationException ||
                current.message?.contains(CAMERA_CLOSED_SUBSTRING, ignoreCase = true) == true
            ) {
                return true
            }
            current = current.cause
        }
        return false
    }

    private fun CameraFlashMode.toCameraXFlashMode(): Int = when (this) {
        CameraFlashMode.OFF -> ImageCapture.FLASH_MODE_OFF
        CameraFlashMode.ON -> ImageCapture.FLASH_MODE_ON
        CameraFlashMode.AUTO -> ImageCapture.FLASH_MODE_AUTO
    }

    companion object {
        private const val FOCUS_AUTO_CANCEL_SECONDS = 3L
        private const val CAMERA_CLOSED_SUBSTRING = "Camera is closed"
    }
}
