package com.loctandev.tigriscam.data.filter

import android.content.Context
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.File
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient

/**
 * Abstraction over Android assets for JVM unit testing.
 */
internal interface FilterAssetSource {
    fun listPackDirectories(): List<String>

    fun readAssetBytes(relativePath: String): ByteArray
}

internal class AndroidFilterAssetSource(private val assetManager: AssetManager) :
    FilterAssetSource {
    override fun listPackDirectories(): List<String> =
        assetManager.list(ASSETS_FILTERS_DIR)?.toList().orEmpty()

    override fun readAssetBytes(relativePath: String): ByteArray =
        assetManager.open("$ASSETS_FILTERS_DIR/$relativePath").use { it.readBytes() }

    companion object {
        const val ASSETS_FILTERS_DIR = "filters"
    }
}

/**
 * Abstraction over unscaled ARGB_8888 Hald8 bitmap decoding for JVM unit testing.
 */
internal interface HaldBitmapDecoder {
    fun decodeArgb8888Unscaled(bytes: ByteArray): Bitmap?
}

internal object AndroidHaldBitmapDecoder : HaldBitmapDecoder {
    override fun decodeArgb8888Unscaled(bytes: ByteArray): Bitmap? {
        val options =
            BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inScaled = false
            }
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
    }
}

/**
 * Default [FilterRepository] loading bundled `.tigrpack` assets, verifying SHA-256 on load,
 * caching decoded 512x512 ARGB_8888 Hald8 bitmaps, and hot-adding OTA filter packs.
 */
class DefaultFilterRepository internal constructor(
    private val assetSource: FilterAssetSource,
    private val bitmapDecoder: HaldBitmapDecoder,
    private val remoteFilterSource: RemoteFilterSource,
    private val manifestParser: FilterManifestParser = FilterManifestParser(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    baseUrl: String = "",
    autoSync: Boolean = true
) : FilterRepository {
    @JvmOverloads
    constructor(
        context: Context,
        baseUrl: String = "",
        okHttpClient: OkHttpClient = DefaultRemoteFilterSource.defaultOkHttpClient()
    ) : this(
        assetSource = AndroidFilterAssetSource(context.applicationContext.assets),
        bitmapDecoder = AndroidHaldBitmapDecoder,
        remoteFilterSource =
            DefaultRemoteFilterSource(
                context = context.applicationContext,
                baseUrl = baseUrl,
                okHttpClient = okHttpClient
            ),
        baseUrl = baseUrl
    )

    private sealed interface PackLocation {
        data class BundledAsset(val relativeLutPath: String) : PackLocation

        data class LocalStorage(val lutFile: File) : PackLocation
    }

    private data class PackRecord(val manifest: FilterManifest, val location: PackLocation)

    private val registryMutex = Mutex()
    private val lutCacheMutex = Mutex()
    private val packRecords = LinkedHashMap<String, PackRecord>()
    private val lutBitmapCache = HashMap<String, Bitmap>()
    private val syncScope = CoroutineScope(SupervisorJob() + ioDispatcher)

    private val _packs = MutableStateFlow<List<FilterPack>>(emptyList())
    override val packs: StateFlow<List<FilterPack>> = _packs.asStateFlow()

    @Volatile
    private var isInitialized = false

    init {
        loadBundledPacksSync()
        syncScope.launch {
            ensureInitialized()
            if (baseUrl.isNotBlank() && autoSync) {
                syncRemoteFilters()
            }
        }
    }

    override suspend fun loadHaldLut(packId: String): Bitmap = withContext(ioDispatcher) {
        ensureInitialized()

        lutCacheMutex.withLock {
            val cached = lutBitmapCache[packId]
            if (cached != null && !cached.isRecycled) {
                return@withLock cached
            }

            val record =
                registryMutex.withLock { packRecords[packId] }
                    ?: throw IllegalArgumentException("Unknown filter pack: $packId")

            val lutBytes = readLutBytes(record)
            if (!Sha256Verifier.verify(lutBytes, record.manifest.sha256)) {
                throw SecurityException(
                    "SHA-256 verification failed for filter pack '${record.manifest.id}'"
                )
            }

            val bitmap =
                bitmapDecoder.decodeArgb8888Unscaled(lutBytes)
                    ?: throw IllegalStateException(
                        "Failed to decode Hald8 LUT bitmap for pack '${record.manifest.id}'"
                    )

            if (!HaldLutMath.validateDimensions(bitmap.width, bitmap.height)) {
                bitmap.recycle()
                throw IllegalStateException(
                    "Invalid Hald8 dimensions ${bitmap.width}x${bitmap.height} for '$packId'"
                )
            }
            if (bitmap.config != Bitmap.Config.ARGB_8888) {
                bitmap.recycle()
                throw IllegalStateException(
                    "Expected ARGB_8888 Hald8 bitmap for '$packId', got ${bitmap.config}"
                )
            }

            lutBitmapCache[packId] = bitmap
            bitmap
        }
    }

    override suspend fun refreshRemoteFilters(): Result<List<FilterPack>> = syncRemoteFilters()

    /**
     * Fetches remote OTA packs (if `baseUrl` is non-blank), verifies SHA-256, and hot-adds them
     * to [packs]. Returns the full updated list of packs on success.
     */
    suspend fun syncRemoteFilters(): Result<List<FilterPack>> = withContext(ioDispatcher) {
        runCatching {
            ensureInitialized()
            val installedVersions =
                registryMutex.withLock {
                    packRecords.mapValues { (_, record) -> record.manifest.version }
                }
            val downloaded = remoteFilterSource.syncPacks(installedVersions)
            if (downloaded.isNotEmpty()) {
                mergeLocalPacks(downloaded)
            }
            _packs.value
        }
    }

    private suspend fun ensureInitialized() {
        if (isInitialized) return
        val cachedRemote = remoteFilterSource.loadCachedPacks()
        registryMutex.withLock {
            if (isInitialized) return
            if (packRecords.isEmpty()) {
                loadBundledPacksInternal()
            }
            if (cachedRemote.isNotEmpty()) {
                mergeLocalPacksLocked(cachedRemote)
            } else {
                _packs.value = buildSortedPacksLocked()
            }
            isInitialized = true
        }
    }

    private fun loadBundledPacksSync() {
        loadBundledPacksInternal()
        _packs.value = buildSortedPacksLocked()
    }

    private fun loadBundledPacksInternal() {
        val packDirs = assetSource.listPackDirectories()
        for (dirName in packDirs) {
            runCatching {
                val manifestBytes = assetSource.readAssetBytes("$dirName/$MANIFEST_FILE_NAME")
                val manifest = manifestParser.parseManifest(manifestBytes.toString(Charsets.UTF_8))
                val record =
                    PackRecord(
                        manifest = manifest,
                        location = PackLocation.BundledAsset("$dirName/${manifest.lutFile}")
                    )
                val existing = packRecords[manifest.id]
                if (existing == null || manifest.version >= existing.manifest.version) {
                    packRecords[manifest.id] = record
                }
            }
        }
    }

    private suspend fun mergeLocalPacks(localPacks: List<LocalFilterPack>) {
        val updatedIds =
            registryMutex.withLock {
                mergeLocalPacksLocked(localPacks)
            }
        if (updatedIds.isNotEmpty()) {
            lutCacheMutex.withLock {
                updatedIds.forEach { lutBitmapCache.remove(it) }
            }
        }
    }

    private fun mergeLocalPacksLocked(localPacks: List<LocalFilterPack>): List<String> {
        val updatedIds = mutableListOf<String>()
        for (local in localPacks) {
            val existing = packRecords[local.manifest.id]
            if (existing == null || local.manifest.version >= existing.manifest.version) {
                packRecords[local.manifest.id] =
                    PackRecord(
                        manifest = local.manifest,
                        location = PackLocation.LocalStorage(local.lutFile)
                    )
                updatedIds.add(local.manifest.id)
            }
        }
        _packs.value = buildSortedPacksLocked()
        return updatedIds
    }

    private fun readLutBytes(record: PackRecord): ByteArray = when (val loc = record.location) {
        is PackLocation.BundledAsset -> assetSource.readAssetBytes(loc.relativeLutPath)
        is PackLocation.LocalStorage -> loc.lutFile.readBytes()
    }

    private fun buildSortedPacksLocked(): List<FilterPack> = packRecords.values
        .map { it.manifest.toFilterPack() }
        .sortedWith(
            compareBy<FilterPack>(
                { pack ->
                    val index = PREFERRED_PACK_ORDER.indexOf(pack.id)
                    if (index >= 0) index else Int.MAX_VALUE
                },
                { pack -> pack.displayName },
                { pack -> pack.id }
            )
        )

    companion object {
        const val MANIFEST_FILE_NAME = "manifest.json"
        private val PREFERRED_PACK_ORDER =
            listOf(
                "original",
                "tiger_gold_200",
                "instax_cream",
                "noel_velvet_500t",
                "tet_blossom_400h",
                "seoul_latte",
                "portra_velvet",
                "cinestill_800t",
                "nostalgic_amber",
                "okinawa_sea",
                "fuji_classic_jade",
                "obsidian_noir"
            )
    }
}
