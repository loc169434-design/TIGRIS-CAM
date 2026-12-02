package com.loctandev.tigriscam.gl

import android.graphics.Bitmap
import android.opengl.GLES30
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Loads and converts standard Hald level 8 (512x512) 3D-LUT bitmaps into OpenGL ES 3.0
 * `GL_TEXTURE_3D` (`GL_RGBA8`, 64x64x64) buffers.
 *
 * In row-major 512x512 Hald level 8 pixel order:
 * - `index = y * 512 + x`
 * - `r = index % 64`
 * - `g = (index / 64) % 64`
 * - `b = index / 4096`
 *
 * Thus `index = b * 4096 + g * 64 + r`, which maps 1:1 to `GL_TEXTURE_3D` texel order
 * `(x = r, y = g, z = b)` when packed in RGBA byte order `[R, G, B, 0xFF]`.
 */
object HaldCubeLoader {
    const val HALD_LEVEL = 8
    const val CUBE_SIZE = 64
    const val HALD_IMAGE_SIZE = 512
    const val HALD_PIXEL_COUNT = HALD_IMAGE_SIZE * HALD_IMAGE_SIZE
    const val CUBE_RGBA_BYTE_COUNT = CUBE_SIZE * CUBE_SIZE * CUBE_SIZE * 4

    /**
     * Computes the linear 3D-texture texel index for cube coordinates `(r, g, b)` in `0..63`.
     */
    fun cubeIndex(r: Int, g: Int, b: Int): Int {
        require(r in 0 until CUBE_SIZE) { "r out of range: $r" }
        require(g in 0 until CUBE_SIZE) { "g out of range: $g" }
        require(b in 0 until CUBE_SIZE) { "b out of range: $b" }
        return b * CUBE_SIZE * CUBE_SIZE + g * CUBE_SIZE + r
    }

    /**
     * Returns the `(r, g, b)` cube coordinates in `0..63` for a row-major Hald8 pixel [index].
     */
    fun cubeCoordsForPixelIndex(index: Int): Triple<Int, Int, Int> {
        require(index in 0 until HALD_PIXEL_COUNT) { "Hald pixel index out of range: $index" }
        val r = index % CUBE_SIZE
        val g = (index / CUBE_SIZE) % CUBE_SIZE
        val b = index / (CUBE_SIZE * CUBE_SIZE)
        return Triple(r, g, b)
    }

    /**
     * Computes the row-major Hald8 pixel index for `(x, y)` in `0..511`.
     */
    fun pixelIndexForBitmapCoords(x: Int, y: Int): Int {
        require(x in 0 until HALD_IMAGE_SIZE) { "x out of range: $x" }
        require(y in 0 until HALD_IMAGE_SIZE) { "y out of range: $y" }
        return y * HALD_IMAGE_SIZE + x
    }

    /**
     * Converts row-major `ARGB_8888` integer pixels from a 512x512 Hald8 image into packed
     * `RGBA` bytes (`[R, G, B, 0xFF]`) ready for `GL_TEXTURE_3D` upload (`GL_RGBA8`, 64x64x64).
     */
    fun packArgbPixelsToRgbaBytes(
        argbPixels: IntArray,
        dstRgbaBytes: ByteArray = ByteArray(CUBE_RGBA_BYTE_COUNT)
    ): ByteArray {
        require(argbPixels.size == HALD_PIXEL_COUNT) {
            "Expected $HALD_PIXEL_COUNT Hald8 pixels, got ${argbPixels.size}"
        }
        require(dstRgbaBytes.size >= CUBE_RGBA_BYTE_COUNT) {
            "Destination buffer too small: ${dstRgbaBytes.size} < $CUBE_RGBA_BYTE_COUNT"
        }

        for (index in 0 until HALD_PIXEL_COUNT) {
            val argb = argbPixels[index]
            val byteOffset = index shl 2
            dstRgbaBytes[byteOffset] = ((argb ushr 16) and 0xFF).toByte()
            dstRgbaBytes[byteOffset + 1] = ((argb ushr 8) and 0xFF).toByte()
            dstRgbaBytes[byteOffset + 2] = (argb and 0xFF).toByte()
            dstRgbaBytes[byteOffset + 3] = 0xFF.toByte()
        }
        return dstRgbaBytes
    }

    /**
     * Extracts packed `RGBA` bytes (`64*64*64*4`) from a 512x512 Hald level 8 [haldBitmap].
     */
    fun extractRgbaBytes(haldBitmap: Bitmap): ByteArray {
        require(!haldBitmap.isRecycled) { "Hald bitmap must not be recycled" }
        require(haldBitmap.width == HALD_IMAGE_SIZE && haldBitmap.height == HALD_IMAGE_SIZE) {
            "Hald8 bitmap must be ${HALD_IMAGE_SIZE}x$HALD_IMAGE_SIZE, " +
                "got ${haldBitmap.width}x${haldBitmap.height}"
        }

        val argbPixels = IntArray(HALD_PIXEL_COUNT)
        val softwareBitmap = if (haldBitmap.config == Bitmap.Config.ARGB_8888) {
            haldBitmap
        } else {
            haldBitmap.copy(Bitmap.Config.ARGB_8888, false)
                ?: error("Failed to convert Hald8 bitmap to ARGB_8888")
        }

        try {
            softwareBitmap.getPixels(
                argbPixels,
                0,
                HALD_IMAGE_SIZE,
                0,
                0,
                HALD_IMAGE_SIZE,
                HALD_IMAGE_SIZE
            )
        } finally {
            if (softwareBitmap !== haldBitmap) {
                softwareBitmap.recycle()
            }
        }
        return packArgbPixelsToRgbaBytes(argbPixels)
    }

    /**
     * Allocates a reusable direct [ByteBuffer] sized for one 64x64x64 RGBA 3D LUT texture.
     */
    fun createDirectCubeBuffer(): ByteBuffer =
        ByteBuffer.allocateDirect(CUBE_RGBA_BYTE_COUNT).order(ByteOrder.nativeOrder())

    /**
     * Creates and configures a `GL_TEXTURE_3D` handle with `GL_LINEAR` filtering and
     * `GL_CLAMP_TO_EDGE` wrapping on all three axes.
     */
    fun createTexture3d(): Int {
        val textures = IntArray(1)
        GLES30.glGenTextures(1, textures, 0)
        val textureId = textures[0]
        check(textureId != 0) { "Failed to generate GL_TEXTURE_3D handle" }

        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, textureId)
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_3D,
            GLES30.GL_TEXTURE_MIN_FILTER,
            GLES30.GL_LINEAR
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_3D,
            GLES30.GL_TEXTURE_MAG_FILTER,
            GLES30.GL_LINEAR
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_3D,
            GLES30.GL_TEXTURE_WRAP_S,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_3D,
            GLES30.GL_TEXTURE_WRAP_T,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_3D,
            GLES30.GL_TEXTURE_WRAP_R,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        return textureId
    }

    /**
     * Uploads [rgbaBytes] (`64*64*64*4`) into [textureId] using [reusableDirectBuffer].
     *
     * Must be called on the active GL thread.
     */
    fun uploadCubeBytes(
        textureId: Int,
        rgbaBytes: ByteArray,
        reusableDirectBuffer: ByteBuffer,
        storageAllocated: Boolean
    ) {
        require(rgbaBytes.size == CUBE_RGBA_BYTE_COUNT) {
            "Expected $CUBE_RGBA_BYTE_COUNT RGBA bytes, got ${rgbaBytes.size}"
        }
        require(reusableDirectBuffer.capacity() >= CUBE_RGBA_BYTE_COUNT) {
            "Direct buffer capacity too small: ${reusableDirectBuffer.capacity()}"
        }

        reusableDirectBuffer.clear()
        reusableDirectBuffer.put(rgbaBytes)
        reusableDirectBuffer.flip()

        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, textureId)
        if (storageAllocated) {
            GLES30.glTexSubImage3D(
                GLES30.GL_TEXTURE_3D,
                0,
                0,
                0,
                0,
                CUBE_SIZE,
                CUBE_SIZE,
                CUBE_SIZE,
                GLES30.GL_RGBA,
                GLES30.GL_UNSIGNED_BYTE,
                reusableDirectBuffer
            )
        } else {
            GLES30.glTexImage3D(
                GLES30.GL_TEXTURE_3D,
                0,
                GLES30.GL_RGBA8,
                CUBE_SIZE,
                CUBE_SIZE,
                CUBE_SIZE,
                0,
                GLES30.GL_RGBA,
                GLES30.GL_UNSIGNED_BYTE,
                reusableDirectBuffer
            )
        }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
    }
}
