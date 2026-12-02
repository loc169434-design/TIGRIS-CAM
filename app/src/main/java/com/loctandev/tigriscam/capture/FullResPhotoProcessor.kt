package com.loctandev.tigriscam.capture

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLUtils
import androidx.exifinterface.media.ExifInterface
import com.loctandev.tigriscam.gl.HaldCubeLoader
import com.loctandev.tigriscam.gl.LutRenderParams
import com.loctandev.tigriscam.gl.LutShaderProgram
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Processed full-resolution photo ready for persistence with preserved EXIF metadata.
 */
data class ProcessedPhoto(
    val jpegBytes: ByteArray,
    val width: Int,
    val height: Int,
    val preservedExifTags: Map<String, String>
)

/**
 * Renders full-resolution CameraX captures through an offscreen OpenGL ES 3.0 EGL pbuffer + FBO
 * using the exact same [LutShaderProgram] 5-step pipeline as the live preview.
 */
class FullResPhotoProcessor {

    /**
     * Processes raw captured [jpegBytes] with an optional 512x512 Hald level 8 [haldBitmap]
     * and [params], returning a JPEG (quality 95) upright bitmap encoded with preserved EXIF tags.
     */
    fun processJpeg(
        jpegBytes: ByteArray,
        haldBitmap: Bitmap?,
        params: LutRenderParams
    ): ProcessedPhoto {
        val cubeBytes = haldBitmap?.let { HaldCubeLoader.extractRgbaBytes(it) }
        return processJpegWithCubeBytes(
            jpegBytes = jpegBytes,
            lutCubeBytes = cubeBytes,
            params = params
        )
    }

    /**
     * Processes raw captured [jpegBytes] using pre-packed `64x64x64` RGBA [lutCubeBytes] and [params].
     */
    fun processJpegWithCubeBytes(
        jpegBytes: ByteArray,
        lutCubeBytes: ByteArray?,
        params: LutRenderParams
    ): ProcessedPhoto {
        val sourceExif = ExifInterface(ByteArrayInputStream(jpegBytes))
        val exifOrientation = sourceExif.getAttributeInt(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL
        )
        val preservedTags = extractPreservedExifTags(sourceExif)

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size, bounds)
        val rawWidth = bounds.outWidth
        val rawHeight = bounds.outHeight
        require(rawWidth > 0 && rawHeight > 0) {
            "Failed to decode captured JPEG bounds"
        }

        val eglSession = createOffscreenEglSession()
        var decodedBitmap: Bitmap? = null
        var scaledBitmap: Bitmap? = null
        var outputBitmap: Bitmap? = null
        var shaderProgram: LutShaderProgram? = null
        var inputTextureId = 0
        var lutTextureId = 0
        var fboTextureId = 0
        var fboId = 0

        try {
            val maxTexSizeArr = IntArray(1)
            GLES30.glGetIntegerv(GLES30.GL_MAX_TEXTURE_SIZE, maxTexSizeArr, 0)
            val maxTextureSize = maxTexSizeArr[0]
            val targetDims = PhotoGeometry.computeCappedDimensions(
                rawWidth = rawWidth,
                rawHeight = rawHeight,
                exifOrientation = exifOrientation,
                maxTextureSize = maxTextureSize
            )

            val decodeOptions = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inMutable = false
                inSampleSize = PhotoGeometry.computeDecodeSampleSize(
                    rawWidth = rawWidth,
                    rawHeight = rawHeight,
                    targetMaxEdge = maxOf(targetDims.width, targetDims.height)
                )
            }
            decodedBitmap = BitmapFactory.decodeByteArray(
                jpegBytes,
                0,
                jpegBytes.size,
                decodeOptions
            ) ?: error("Failed to decode captured JPEG bitmap")

            val effectiveMaxEdge = if (maxTextureSize > 0) {
                minOf(PhotoGeometry.MAX_OFFSCREEN_EDGE, maxTextureSize)
            } else {
                PhotoGeometry.MAX_OFFSCREEN_EDGE
            }

            val uploadBitmap = if (maxOf(decodedBitmap.width, decodedBitmap.height) >
                effectiveMaxEdge
            ) {
                val uploadDims = PhotoGeometry.computeCappedDimensions(
                    rawWidth = decodedBitmap.width,
                    rawHeight = decodedBitmap.height,
                    exifOrientation = PhotoGeometry.ORIENTATION_NORMAL,
                    maxTextureSize = maxTextureSize
                )
                scaledBitmap = Bitmap.createScaledBitmap(
                    decodedBitmap,
                    uploadDims.width,
                    uploadDims.height,
                    true
                )
                decodedBitmap.recycle()
                decodedBitmap = null
                scaledBitmap
            } else {
                decodedBitmap
            }

            inputTextureId = createTexture2dFromBitmap(uploadBitmap)
            uploadBitmap.recycle()
            decodedBitmap = null
            scaledBitmap = null

            lutTextureId = HaldCubeLoader.createTexture3d()
            val hasLut = lutCubeBytes != null
            if (lutCubeBytes != null) {
                val cubeBuffer = HaldCubeLoader.createDirectCubeBuffer()
                HaldCubeLoader.uploadCubeBytes(
                    textureId = lutTextureId,
                    rgbaBytes = lutCubeBytes,
                    reusableDirectBuffer = cubeBuffer,
                    storageAllocated = false
                )
            }

            val outW = targetDims.width
            val outH = targetDims.height
            fboTextureId = createEmptyRgbaTexture2d(outW, outH)
            fboId = createFramebuffer(fboTextureId)

            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
            GLES30.glViewport(0, 0, outW, outH)
            GLES30.glDisable(GLES30.GL_DEPTH_TEST)
            GLES30.glDisable(GLES30.GL_CULL_FACE)

            shaderProgram = LutShaderProgram(useExternalOes = false)
            val texMatrix = PhotoGeometry.buildExifTextureMatrix(exifOrientation)
            val mvpMatrix = FloatArray(16).apply {
                this[0] = 1.0f
                this[5] = 1.0f
                this[10] = 1.0f
                this[15] = 1.0f
            }

            shaderProgram.draw(
                inputTextureId = inputTextureId,
                lutTextureId = lutTextureId,
                hasLut = hasLut,
                params = params,
                mvpMatrix = mvpMatrix,
                texMatrix = texMatrix,
                timeSeconds = (System.nanoTime() % TIME_WRAP_NANOS) / NANOS_PER_SECOND,
                aspectRatio = outW.toFloat() / outH.toFloat()
            )
            GLES30.glFinish()

            val pixelBuffer = ByteBuffer
                .allocateDirect(outW * outH * 4)
                .order(ByteOrder.nativeOrder())
            GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 1)
            GLES30.glReadPixels(
                0,
                0,
                outW,
                outH,
                GLES30.GL_RGBA,
                GLES30.GL_UNSIGNED_BYTE,
                pixelBuffer
            )
            pixelBuffer.rewind()

            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)

            outputBitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            outputBitmap.copyPixelsFromBuffer(pixelBuffer)

            val jpegOut = ByteArrayOutputStream()
            val compressed = outputBitmap.compress(
                Bitmap.CompressFormat.JPEG,
                JPEG_QUALITY,
                jpegOut
            )
            check(compressed) { "Failed to encode processed JPEG" }

            return ProcessedPhoto(
                jpegBytes = jpegOut.toByteArray(),
                width = outW,
                height = outH,
                preservedExifTags = preservedTags
            )
        } finally {
            decodedBitmap?.takeIf { !it.isRecycled }?.recycle()
            scaledBitmap?.takeIf { !it.isRecycled }?.recycle()
            outputBitmap?.takeIf { !it.isRecycled }?.recycle()

            shaderProgram?.release()
            deleteTextureIfAllocated(inputTextureId)
            deleteTextureIfAllocated(lutTextureId)
            deleteTextureIfAllocated(fboTextureId)
            if (fboId != 0) {
                GLES30.glDeleteFramebuffers(1, intArrayOf(fboId), 0)
            }
            eglSession.release()
        }
    }

    private fun extractPreservedExifTags(sourceExif: ExifInterface): Map<String, String> {
        val result = LinkedHashMap<String, String>()
        for (tag in PRESERVED_EXIF_TAGS) {
            val value = sourceExif.getAttribute(tag)
            if (!value.isNullOrEmpty()) {
                result[tag] = value
            }
        }
        return result
    }

    private fun createTexture2dFromBitmap(bitmap: Bitmap): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        val textureId = ids[0]
        check(textureId != 0) { "Failed to generate GL_TEXTURE_2D input handle" }

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_WRAP_S,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_WRAP_T,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bitmap, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
        return textureId
    }

    private fun createEmptyRgbaTexture2d(width: Int, height: Int): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        val textureId = ids[0]
        check(textureId != 0) { "Failed to generate GL_TEXTURE_2D FBO target handle" }

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_WRAP_S,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_WRAP_T,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            GLES30.GL_RGBA8,
            width,
            height,
            0,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            null
        )
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
        return textureId
    }

    private fun createFramebuffer(colorTextureId: Int): Int {
        val fbos = IntArray(1)
        GLES30.glGenFramebuffers(1, fbos, 0)
        val fboId = fbos[0]
        check(fboId != 0) { "Failed to generate FBO handle" }

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
        GLES30.glFramebufferTexture2D(
            GLES30.GL_FRAMEBUFFER,
            GLES30.GL_COLOR_ATTACHMENT0,
            GLES30.GL_TEXTURE_2D,
            colorTextureId,
            0
        )
        val status = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
        check(status == GLES30.GL_FRAMEBUFFER_COMPLETE) {
            "Offscreen FBO incomplete: status=$status"
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        return fboId
    }

    private fun deleteTextureIfAllocated(textureId: Int) {
        if (textureId != 0) {
            GLES30.glDeleteTextures(1, intArrayOf(textureId), 0)
        }
    }

    private fun createOffscreenEglSession(): OffscreenEglSession {
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(display !== EGL14.EGL_NO_DISPLAY) { "eglGetDisplay failed" }

        val version = IntArray(2)
        check(EGL14.eglInitialize(display, version, 0, version, 1)) {
            "eglInitialize failed"
        }

        val config = chooseEglConfig(display)
        val pbufferAttribs = intArrayOf(
            EGL14.EGL_WIDTH,
            1,
            EGL14.EGL_HEIGHT,
            1,
            EGL14.EGL_NONE
        )
        val pbufferSurface = EGL14.eglCreatePbufferSurface(display, config, pbufferAttribs, 0)
        check(pbufferSurface !== EGL14.EGL_NO_SURFACE) { "eglCreatePbufferSurface failed" }

        val contextAttribs = intArrayOf(
            EGL14.EGL_CONTEXT_CLIENT_VERSION,
            3,
            EGL14.EGL_NONE
        )
        val context = EGL14.eglCreateContext(
            display,
            config,
            EGL14.EGL_NO_CONTEXT,
            contextAttribs,
            0
        )
        check(context !== EGL14.EGL_NO_CONTEXT) { "eglCreateContext (GLES 3.0) failed" }

        check(EGL14.eglMakeCurrent(display, pbufferSurface, pbufferSurface, context)) {
            "eglMakeCurrent failed"
        }
        return OffscreenEglSession(display, pbufferSurface, context)
    }

    private fun chooseEglConfig(display: EGLDisplay): EGLConfig {
        val configs = arrayOfNulls<EGLConfig>(1)
        val numConfig = IntArray(1)
        val es3Attribs = buildEglConfigAttribs(EGLExt.EGL_OPENGL_ES3_BIT_KHR)
        if (EGL14.eglChooseConfig(display, es3Attribs, 0, configs, 0, 1, numConfig, 0) &&
            numConfig[0] > 0 &&
            configs[0] != null
        ) {
            return configs[0]!!
        }

        val es2FallbackAttribs = buildEglConfigAttribs(EGL14.EGL_OPENGL_ES2_BIT)
        check(
            EGL14.eglChooseConfig(display, es2FallbackAttribs, 0, configs, 0, 1, numConfig, 0) &&
                numConfig[0] > 0 &&
                configs[0] != null
        ) {
            "No compatible EGLConfig found for offscreen GLES 3.0 rendering"
        }
        return configs[0]!!
    }

    private fun buildEglConfigAttribs(renderableType: Int): IntArray = intArrayOf(
        EGL14.EGL_SURFACE_TYPE,
        EGL14.EGL_PBUFFER_BIT,
        EGL14.EGL_RENDERABLE_TYPE,
        renderableType,
        EGL14.EGL_RED_SIZE,
        8,
        EGL14.EGL_GREEN_SIZE,
        8,
        EGL14.EGL_BLUE_SIZE,
        8,
        EGL14.EGL_ALPHA_SIZE,
        8,
        EGL14.EGL_NONE
    )

    private class OffscreenEglSession(
        private val display: EGLDisplay,
        private val pbufferSurface: EGLSurface,
        private val context: EGLContext
    ) {
        fun release() {
            EGL14.eglMakeCurrent(
                display,
                EGL14.EGL_NO_SURFACE,
                EGL14.EGL_NO_SURFACE,
                EGL14.EGL_NO_CONTEXT
            )
            EGL14.eglDestroySurface(display, pbufferSurface)
            EGL14.eglDestroyContext(display, context)
            EGL14.eglTerminate(display)
        }
    }

    companion object {
        const val JPEG_QUALITY = 95
        private const val TIME_WRAP_NANOS = 60_000_000_000L
        private const val NANOS_PER_SECOND = 1_000_000_000.0f

        private val PRESERVED_EXIF_TAGS = listOf(
            ExifInterface.TAG_APERTURE_VALUE,
            ExifInterface.TAG_ARTIST,
            ExifInterface.TAG_COPYRIGHT,
            ExifInterface.TAG_DATETIME,
            ExifInterface.TAG_DATETIME_DIGITIZED,
            ExifInterface.TAG_DATETIME_ORIGINAL,
            ExifInterface.TAG_DIGITAL_ZOOM_RATIO,
            ExifInterface.TAG_EXPOSURE_BIAS_VALUE,
            ExifInterface.TAG_EXPOSURE_MODE,
            ExifInterface.TAG_EXPOSURE_PROGRAM,
            ExifInterface.TAG_EXPOSURE_TIME,
            ExifInterface.TAG_FLASH,
            ExifInterface.TAG_FOCAL_LENGTH,
            ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM,
            ExifInterface.TAG_F_NUMBER,
            ExifInterface.TAG_GPS_ALTITUDE,
            ExifInterface.TAG_GPS_ALTITUDE_REF,
            ExifInterface.TAG_GPS_DATESTAMP,
            ExifInterface.TAG_GPS_LATITUDE,
            ExifInterface.TAG_GPS_LATITUDE_REF,
            ExifInterface.TAG_GPS_LONGITUDE,
            ExifInterface.TAG_GPS_LONGITUDE_REF,
            ExifInterface.TAG_GPS_TIMESTAMP,
            ExifInterface.TAG_LENS_MAKE,
            ExifInterface.TAG_LENS_MODEL,
            ExifInterface.TAG_LIGHT_SOURCE,
            ExifInterface.TAG_MAKE,
            ExifInterface.TAG_METERING_MODE,
            ExifInterface.TAG_MODEL,
            ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY,
            ExifInterface.TAG_SCENE_CAPTURE_TYPE,
            ExifInterface.TAG_SHUTTER_SPEED_VALUE,
            ExifInterface.TAG_SUBSEC_TIME,
            ExifInterface.TAG_SUBSEC_TIME_DIGITIZED,
            ExifInterface.TAG_SUBSEC_TIME_ORIGINAL,
            ExifInterface.TAG_WHITE_BALANCE
        )
    }
}
