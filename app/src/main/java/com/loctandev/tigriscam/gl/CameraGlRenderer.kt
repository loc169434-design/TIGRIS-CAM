package com.loctandev.tigriscam.gl

import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs

/**
 * OpenGL ES 3.0 [GLSurfaceView.Renderer] that renders CameraX OES preview frames through
 * [LutShaderProgram] at display refresh / camera frame rate with zero per-frame allocations.
 */
class CameraGlRenderer(
    private val onSurfaceTextureReady: (SurfaceTexture) -> Unit = {},
    private val onSurfaceTextureReleased: () -> Unit = {}
) : GLSurfaceView.Renderer {

    private val lutLock = Any()
    private val surfaceLock = Any()
    private val frameAvailable = AtomicBoolean(false)

    // Pre-allocated matrices & direct buffer to guarantee zero per-frame allocations.
    private val texMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)
    private val reusableCubeBuffer: ByteBuffer = HaldCubeLoader.createDirectCubeBuffer()

    // GL-thread owned state.
    private var shaderProgram: LutShaderProgram? = null
    private var oesTextureId: Int = 0
    private var lutTextureId: Int = 0
    private var lutStorageAllocated: Boolean = false
    private var uploadedPackId: String? = null

    @Volatile
    private var surfaceTexture: SurfaceTexture? = null
    private var hasFirstFrame: Boolean = false
    private var startTimeNanos: Long = System.nanoTime()

    // Shared view/buffer geometry.
    @Volatile
    private var viewWidth: Int = 0

    @Volatile
    private var viewHeight: Int = 0

    @Volatile
    private var bufferWidth: Int = 0

    @Volatile
    private var bufferHeight: Int = 0

    @Volatile
    private var requestRenderCallback: (() -> Unit)? = null

    // LUT state protected by lutLock.
    private var pendingPackId: String? = null
    private var pendingCubeBytes: ByteArray? = null
    private var pendingParams: LutRenderParams = LutRenderParams.IDENTITY

    /**
     * Connects the [GLSurfaceView] render trigger so incoming frames and LUT updates trigger draws.
     */
    fun attachGlSurfaceView(glSurfaceView: GLSurfaceView) {
        requestRenderCallback = { glSurfaceView.requestRender() }
    }

    /**
     * Detaches the render trigger callback.
     */
    fun detachGlSurfaceView() {
        requestRenderCallback = null
    }

    /**
     * Updates the active CameraX preview buffer dimensions for aspect-correct center cropping.
     */
    fun setPreviewBufferSize(width: Int, height: Int) {
        bufferWidth = width
        bufferHeight = height
        requestRenderCallback?.invoke()
    }

    /**
     * Sets the active 3D LUT from a 512x512 Hald level 8 bitmap and render parameters.
     *
     * Pixel extraction and GPU upload occur only when [packId] changes.
     */
    fun setLut(packId: String, haldBitmap: Bitmap, params: LutRenderParams) {
        val cubeBytes = synchronized(lutLock) {
            if (packId == pendingPackId && pendingCubeBytes != null) {
                pendingCubeBytes
            } else {
                null
            }
        } ?: HaldCubeLoader.extractRgbaBytes(haldBitmap)

        setLutCubeBytes(packId = packId, cubeBytes = cubeBytes, params = params)
    }

    /**
     * Sets the active 3D LUT using pre-packed `64x64x64` RGBA cube bytes.
     */
    fun setLutCubeBytes(packId: String, cubeBytes: ByteArray, params: LutRenderParams) {
        require(cubeBytes.size == HaldCubeLoader.CUBE_RGBA_BYTE_COUNT) {
            "Invalid cube byte size: ${cubeBytes.size}"
        }
        synchronized(lutLock) {
            pendingPackId = packId
            pendingCubeBytes = cubeBytes
            pendingParams = params
        }
        requestRenderCallback?.invoke()
    }

    /**
     * Updates only the shader parameters while preserving the currently loaded 3D LUT.
     */
    fun updateLutParams(params: LutRenderParams) {
        synchronized(lutLock) {
            pendingParams = params
        }
        requestRenderCallback?.invoke()
    }

    /**
     * Clears the active LUT and reverts preview rendering to identity pass-through.
     */
    fun clearLut() {
        synchronized(lutLock) {
            pendingPackId = null
            pendingCubeBytes = null
            pendingParams = LutRenderParams.IDENTITY
        }
        requestRenderCallback?.invoke()
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        releaseGlResourcesInternal()
        startTimeNanos = System.nanoTime()

        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDisable(GLES30.GL_CULL_FACE)
        GLES30.glClearColor(0.031f, 0.035f, 0.047f, 1.0f)

        shaderProgram = LutShaderProgram(useExternalOes = true)
        oesTextureId = createExternalOesTexture()
        lutTextureId = HaldCubeLoader.createTexture3d()
        lutStorageAllocated = false
        uploadedPackId = null
        hasFirstFrame = false
        frameAvailable.set(false)

        val newSurfaceTexture = SurfaceTexture(oesTextureId).apply {
            setOnFrameAvailableListener {
                frameAvailable.set(true)
                requestRenderCallback?.invoke()
            }
        }
        synchronized(surfaceLock) {
            surfaceTexture = newSurfaceTexture
        }
        onSurfaceTextureReady(newSurfaceTexture)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewWidth = width
        viewHeight = height
        GLES30.glViewport(0, 0, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)

        val activeSurfaceTexture = surfaceTexture ?: return
        if (frameAvailable.compareAndSet(true, false)) {
            try {
                activeSurfaceTexture.updateTexImage()
                hasFirstFrame = true
            } catch (_: RuntimeException) {
                return
            }
        }
        if (!hasFirstFrame) return

        activeSurfaceTexture.getTransformMatrix(texMatrix)

        val drawParams: LutRenderParams
        val hasLut: Boolean
        synchronized(lutLock) {
            val targetPackId = pendingPackId
            val targetCubeBytes = pendingCubeBytes
            drawParams = pendingParams

            if (targetPackId != uploadedPackId) {
                if (targetPackId != null && targetCubeBytes != null) {
                    HaldCubeLoader.uploadCubeBytes(
                        textureId = lutTextureId,
                        rgbaBytes = targetCubeBytes,
                        reusableDirectBuffer = reusableCubeBuffer,
                        storageAllocated = lutStorageAllocated
                    )
                    lutStorageAllocated = true
                    uploadedPackId = targetPackId
                } else {
                    uploadedPackId = null
                }
            }
            hasLut = uploadedPackId != null
        }

        val frameAspect = computeFillCenterMvpMatrix()
        val elapsedNanos = (System.nanoTime() - startTimeNanos) % GRAIN_TIME_WRAP_NANOS
        val timeSeconds = elapsedNanos / NANOS_PER_SECOND

        shaderProgram?.draw(
            inputTextureId = oesTextureId,
            lutTextureId = lutTextureId,
            hasLut = hasLut,
            params = drawParams,
            mvpMatrix = mvpMatrix,
            texMatrix = texMatrix,
            timeSeconds = timeSeconds,
            aspectRatio = frameAspect
        )
    }

    /**
     * Releases GL textures, program, and [SurfaceTexture] on the GL thread when possible,
     * and guarantees [SurfaceTexture] teardown even if the GL thread is already paused.
     */
    fun release(glSurfaceView: GLSurfaceView? = null) {
        detachGlSurfaceView()
        releaseSurfaceTextureOnly()
        if (glSurfaceView != null) {
            glSurfaceView.queueEvent {
                releaseGlResourcesInternal()
            }
        }
    }

    private fun releaseSurfaceTextureOnly() {
        val currentSurfaceTexture = synchronized(surfaceLock) {
            val existing = surfaceTexture
            surfaceTexture = null
            hasFirstFrame = false
            frameAvailable.set(false)
            existing
        }
        if (currentSurfaceTexture != null) {
            onSurfaceTextureReleased()
            try {
                currentSurfaceTexture.setOnFrameAvailableListener(null)
                currentSurfaceTexture.release()
            } catch (_: RuntimeException) {
                // Ignore if already released by surface teardown.
            }
        }
    }

    private fun releaseGlResourcesInternal() {
        releaseSurfaceTextureOnly()

        shaderProgram?.release()
        shaderProgram = null

        if (oesTextureId != 0) {
            val ids = intArrayOf(oesTextureId)
            GLES30.glDeleteTextures(1, ids, 0)
            oesTextureId = 0
        }
        if (lutTextureId != 0) {
            val ids = intArrayOf(lutTextureId)
            GLES30.glDeleteTextures(1, ids, 0)
            lutTextureId = 0
        }
        lutStorageAllocated = false
        uploadedPackId = null
    }

    private fun computeFillCenterMvpMatrix(): Float {
        Matrix.setIdentityM(mvpMatrix, 0)
        val rawW = bufferWidth
        val rawH = bufferHeight
        val dstW = viewWidth
        val dstH = viewHeight
        if (rawW <= 0 || rawH <= 0 || dstW <= 0 || dstH <= 0) {
            return if (dstW > 0 && dstH > 0) dstW.toFloat() / dstH.toFloat() else 1.0f
        }

        val rotated90Or270 = abs(texMatrix[0]) < abs(texMatrix[1])
        val uprightW = if (rotated90Or270) rawH else rawW
        val uprightH = if (rotated90Or270) rawW else rawH
        val frameAspect = uprightW.toFloat() / uprightH.toFloat()
        val viewAspect = dstW.toFloat() / dstH.toFloat()

        if (frameAspect > viewAspect) {
            Matrix.scaleM(mvpMatrix, 0, frameAspect / viewAspect, 1.0f, 1.0f)
        } else if (viewAspect > frameAspect) {
            Matrix.scaleM(mvpMatrix, 0, 1.0f, viewAspect / frameAspect, 1.0f)
        }
        return frameAspect
    }

    private fun createExternalOesTexture(): Int {
        val textures = IntArray(1)
        GLES30.glGenTextures(1, textures, 0)
        val textureId = textures[0]
        check(textureId != 0) { "Failed to generate GL_TEXTURE_EXTERNAL_OES handle" }

        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_MIN_FILTER,
            GLES30.GL_LINEAR
        )
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_MAG_FILTER,
            GLES30.GL_LINEAR
        )
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_WRAP_S,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_WRAP_T,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, 0)
        return textureId
    }

    companion object {
        private const val GRAIN_TIME_WRAP_NANOS = 60_000_000_000L
        private const val NANOS_PER_SECOND = 1_000_000_000.0f
    }
}
