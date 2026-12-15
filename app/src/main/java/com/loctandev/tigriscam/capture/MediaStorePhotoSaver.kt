package com.loctandev.tigriscam.capture

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Metadata returned after saving a processed full-resolution photo to `MediaStore`.
 */
data class SavedPhotoResult(val uri: Uri, val displayName: String, val width: Int, val height: Int)

/**
 * Persists full-resolution processed JPEGs to `MediaStore.Images.Media` under `Pictures/TigrisCam`,
 * preserving EXIF attributes and using `IS_PENDING` on API 29+.
 */
class MediaStorePhotoSaver(private val context: Context) {
    /**
     * Writes [photo] with EXIF metadata to `Pictures/TigrisCam` and returns the inserted [SavedPhotoResult].
     */
    fun save(
        photo: ProcessedPhoto,
        timestampMillis: Long = System.currentTimeMillis(),
        filePrefix: String = DEFAULT_FILE_PREFIX
    ): SavedPhotoResult {
        val displayName = buildDisplayName(timestampMillis, filePrefix)
        val tempFile = File.createTempFile("tigris_export_", ".jpg", context.cacheDir)
        val resolver = context.contentResolver
        var insertedUri: Uri? = null

        try {
            tempFile.writeBytes(photo.jpegBytes)
            applyExifAttributes(
                file = tempFile,
                width = photo.width,
                height = photo.height,
                preservedTags = photo.preservedExifTags
            )

            val contentValues = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
                put(MediaStore.Images.Media.MIME_TYPE, MIME_TYPE_JPEG)
                put(MediaStore.Images.Media.DATE_TAKEN, timestampMillis)
                put(MediaStore.Images.Media.WIDTH, photo.width)
                put(MediaStore.Images.Media.HEIGHT, photo.height)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Images.Media.RELATIVE_PATH, RELATIVE_PATH_TIGRIS_CAM)
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
            }

            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)
                ?: error("Failed to create MediaStore entry for $displayName")
            insertedUri = uri

            val outputStream = resolver.openOutputStream(uri)
                ?: error("Failed to open MediaStore output stream for $uri")
            outputStream.use { stream ->
                tempFile.inputStream().use { input ->
                    input.copyTo(stream)
                }
                stream.flush()
            }

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val publishValues = ContentValues().apply {
                    put(MediaStore.Images.Media.IS_PENDING, 0)
                }
                resolver.update(uri, publishValues, null, null)
            }

            return SavedPhotoResult(
                uri = uri,
                displayName = displayName,
                width = photo.width,
                height = photo.height
            )
        } catch (error: Throwable) {
            insertedUri?.let { uri ->
                runCatching { resolver.delete(uri, null, null) }
            }
            throw error
        } finally {
            runCatching { tempFile.delete() }
        }
    }

    private fun applyExifAttributes(
        file: File,
        width: Int,
        height: Int,
        preservedTags: Map<String, String>
    ) {
        val exif = ExifInterface(file.absolutePath)
        for ((tag, value) in preservedTags) {
            exif.setAttribute(tag, value)
        }
        exif.setAttribute(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL.toString()
        )
        exif.setAttribute(ExifInterface.TAG_PIXEL_X_DIMENSION, width.toString())
        exif.setAttribute(ExifInterface.TAG_PIXEL_Y_DIMENSION, height.toString())
        exif.setAttribute(ExifInterface.TAG_SOFTWARE, SOFTWARE_TAG)
        exif.saveAttributes()
    }

    companion object {
        const val DEFAULT_FILE_PREFIX = "TIGRIS"
        const val FILE_NAME_PATTERN = "yyyyMMdd_HHmmss_SSS"
        const val MIME_TYPE_JPEG = "image/jpeg"
        const val SOFTWARE_TAG = "TIGRIS CAM"
        val RELATIVE_PATH_TIGRIS_CAM = "${Environment.DIRECTORY_PICTURES}/TigrisCam"

        fun buildDisplayName(
            timestampMillis: Long,
            filePrefix: String = DEFAULT_FILE_PREFIX
        ): String {
            val formatter = SimpleDateFormat(FILE_NAME_PATTERN, Locale.US)
            return "${filePrefix}_${formatter.format(Date(timestampMillis))}.jpg"
        }
    }
}
