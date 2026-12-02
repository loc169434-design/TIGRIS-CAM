package com.loctandev.tigriscam.data.pose

import android.content.Context
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Abstraction over bundled Android pose assets for JVM unit testing.
 */
internal interface PoseAssetSource {
    fun readAssetBytes(assetPath: String): ByteArray
}

internal class AndroidPoseAssetSource(private val assetManager: AssetManager) : PoseAssetSource {
    override fun readAssetBytes(assetPath: String): ByteArray =
        assetManager.open(assetPath).use { it.readBytes() }
}

/**
 * Abstraction over unscaled ARGB_8888 PNG decoding into [ImageBitmap] for JVM unit testing.
 */
internal interface PoseImageDecoder {
    fun decodeImageBitmap(bytes: ByteArray): ImageBitmap
}

internal object AndroidPoseImageDecoder : PoseImageDecoder {
    override fun decodeImageBitmap(bytes: ByteArray): ImageBitmap {
        val options =
            BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inScaled = false
            }
        val bitmap =
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
                ?: throw IllegalStateException("Failed to decode pose outline PNG")
        return bitmap.asImageBitmap()
    }
}

/**
 * Default [PoseTemplateRepository] loading bundled pose templates from `assets/poses/poses.json`
 * and caching decoded white-on-transparent [ImageBitmap] outlines in memory.
 */
class DefaultPoseTemplateRepository internal constructor(
    private val assetSource: PoseAssetSource,
    private val imageDecoder: PoseImageDecoder,
    private val manifestParser: PoseManifestParser = PoseManifestParser(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO
) : PoseTemplateRepository {
    constructor(context: Context) : this(
        assetSource = AndroidPoseAssetSource(context.applicationContext.assets),
        imageDecoder = AndroidPoseImageDecoder
    )

    private val cacheMutex = Mutex()
    private val outlineCache = HashMap<String, ImageBitmap>()
    private val templateById = LinkedHashMap<String, PoseTemplate>()

    private val _templates = MutableStateFlow<List<PoseTemplate>>(emptyList())
    override val templates: StateFlow<List<PoseTemplate>> = _templates.asStateFlow()

    init {
        loadTemplatesSync()
    }

    override suspend fun loadOutline(poseId: String): ImageBitmap = withContext(ioDispatcher) {
        cacheMutex.withLock {
            outlineCache[poseId]?.let { return@withLock it }

            val template =
                templateById[poseId]
                    ?: throw IllegalArgumentException("Unknown pose template: '$poseId'")
            val bytes = assetSource.readAssetBytes(template.assetPath)
            val decoded = imageDecoder.decodeImageBitmap(bytes)
            outlineCache[poseId] = decoded
            decoded
        }
    }

    private fun loadTemplatesSync() {
        val rawManifest = assetSource.readAssetBytes(MANIFEST_ASSET_PATH).toString(Charsets.UTF_8)
        val parsed = manifestParser.parseTemplates(rawManifest)
        for (template in parsed) {
            templateById[template.id] = template
        }
        _templates.value = parsed
    }

    companion object {
        const val MANIFEST_ASSET_PATH = "${PoseManifestParser.POSES_ASSET_DIR}/poses.json"
    }
}
