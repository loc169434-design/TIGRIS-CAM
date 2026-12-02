package com.loctandev.tigriscam.data.filter

import android.content.Context
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request

/**
 * Verified filter pack stored on local filesystem after OTA download.
 */
data class LocalFilterPack(val manifest: FilterManifest, val lutFile: File)

/**
 * Remote OTA `.tigrpack` source responsible for fetching, verifying, and activating filter packs.
 */
interface RemoteFilterSource {
    /** Reads already downloaded, SHA-256 verified packs from local storage. */
    suspend fun loadCachedPacks(): List<LocalFilterPack>

    /** Syncs catalog updates from remote vault, returning newly activated or updated packs. */
    suspend fun syncPacks(installedVersions: Map<String, Int>): List<LocalFilterPack>
}

/**
 * OkHttp + kotlinx.serialization implementation of [RemoteFilterSource].
 *
 * When [baseUrl] is empty or blank, [syncPacks] is a clean no-op.
 */
class DefaultRemoteFilterSource(
    private val baseUrl: String,
    private val filesDir: File,
    private val okHttpClient: OkHttpClient = defaultOkHttpClient(),
    private val parser: FilterManifestParser = FilterManifestParser(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO
) : RemoteFilterSource {
    constructor(
        context: Context,
        baseUrl: String,
        okHttpClient: OkHttpClient = defaultOkHttpClient(),
        parser: FilterManifestParser = FilterManifestParser(),
        ioDispatcher: CoroutineDispatcher = Dispatchers.IO
    ) : this(
        baseUrl = baseUrl,
        filesDir = context.filesDir,
        okHttpClient = okHttpClient,
        parser = parser,
        ioDispatcher = ioDispatcher
    )

    private val filtersRootDir: File
        get() = File(filesDir, FILTERS_DIR_NAME)

    private val stagingRootDir: File
        get() = File(filtersRootDir, STAGING_DIR_NAME)

    override suspend fun loadCachedPacks(): List<LocalFilterPack> = withContext(ioDispatcher) {
        val root = filtersRootDir
        if (!root.isDirectory) return@withContext emptyList()

        val loaded = mutableListOf<LocalFilterPack>()
        val dirs =
            root.listFiles { file -> file.isDirectory && file.name != STAGING_DIR_NAME }
                ?: emptyArray()
        for (packDir in dirs) {
            val manifestFile = File(packDir, MANIFEST_FILE_NAME)
            if (!manifestFile.isFile) continue
            runCatching {
                val manifest = parser.parseManifest(manifestFile.readText(Charsets.UTF_8))
                if (manifest.id != packDir.name) return@runCatching null
                val lutFile = File(packDir, manifest.lutFile)
                if (!Sha256Verifier.verifyFile(
                        lutFile,
                        manifest.sha256
                    )
                ) {
                    return@runCatching null
                }
                LocalFilterPack(manifest = manifest, lutFile = lutFile)
            }.getOrNull()?.let { loaded.add(it) }
        }
        loaded
    }

    override suspend fun syncPacks(installedVersions: Map<String, Int>): List<LocalFilterPack> =
        withContext(ioDispatcher) {
            val normalizedBaseUrl = baseUrl.trim().trimEnd('/')
            if (normalizedBaseUrl.isEmpty()) {
                return@withContext emptyList()
            }

            val catalogJson = executeGetString("$normalizedBaseUrl/$DEFAULT_CATALOG_PATH")
            val entries = parser.parseCatalog(catalogJson)
            val activated = mutableListOf<LocalFilterPack>()

            for (entry in entries) {
                val installedVersion = installedVersions[entry.id] ?: 0
                val existingLutFile = File(File(filtersRootDir, entry.id), entry.lutFile)
                val alreadyValid =
                    installedVersion >= entry.version &&
                        Sha256Verifier.verifyFile(existingLutFile, entry.sha256)
                if (alreadyValid) {
                    continue
                }

                val pack = downloadVerifyAndActivate(normalizedBaseUrl, entry)
                activated.add(pack)
            }
            activated
        }

    private fun downloadVerifyAndActivate(
        normalizedBaseUrl: String,
        entry: RemoteFilterCatalogEntry
    ): LocalFilterPack {
        val manifest = entry.toManifest()
        val lutUrl = resolveLutUrl(normalizedBaseUrl, entry)
        val lutBytes = executeGetBytes(lutUrl)

        if (!hasPngSignature(lutBytes)) {
            throw IllegalArgumentException("Downloaded LUT for '${entry.id}' is not a valid PNG")
        }
        if (!Sha256Verifier.verify(lutBytes, manifest.sha256)) {
            throw SecurityException("SHA-256 verification failed for remote pack '${entry.id}'")
        }

        val stagingDir = File(stagingRootDir, manifest.id)
        stagingDir.deleteRecursively()
        if (!stagingDir.mkdirs()) {
            throw IOException("Failed to create staging directory: ${stagingDir.absolutePath}")
        }

        try {
            val stagedLut = File(stagingDir, manifest.lutFile)
            stagedLut.writeBytes(lutBytes)
            val stagedManifest = File(stagingDir, MANIFEST_FILE_NAME)
            stagedManifest.writeText(parser.encodeManifest(manifest), Charsets.UTF_8)

            val targetDir = File(filtersRootDir, manifest.id)
            targetDir.deleteRecursively()
            targetDir.parentFile?.mkdirs()

            if (!stagingDir.renameTo(targetDir)) {
                if (!stagingDir.copyRecursively(targetDir, overwrite = true)) {
                    throw IOException("Failed to activate staged pack '${manifest.id}'")
                }
                stagingDir.deleteRecursively()
            }
            return LocalFilterPack(
                manifest = manifest,
                lutFile = File(targetDir, manifest.lutFile)
            )
        } catch (exception: Exception) {
            stagingDir.deleteRecursively()
            throw exception
        }
    }

    private fun resolveLutUrl(normalizedBaseUrl: String, entry: RemoteFilterCatalogEntry): String {
        val rawUrl = entry.lutUrl?.trim().orEmpty()
        return when {
            rawUrl.startsWith("https://") || rawUrl.startsWith("http://") -> rawUrl
            rawUrl.isNotEmpty() -> "$normalizedBaseUrl/${rawUrl.trimStart('/')}"
            else -> "$normalizedBaseUrl/$DEFAULT_CATALOG_PATH/${entry.id}/${entry.lutFile}"
        }
    }

    private fun executeGetString(url: String): String {
        val request = Request.Builder().url(url).get().build()
        okHttpClient.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IOException("HTTP ${response.code} fetching $url")
            }
            return response.body.string()
        }
    }

    private fun executeGetBytes(url: String): ByteArray {
        val request = Request.Builder().url(url).get().build()
        okHttpClient.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IOException("HTTP ${response.code} downloading $url")
            }
            return response.body.bytes()
        }
    }

    private fun hasPngSignature(bytes: ByteArray): Boolean {
        if (bytes.size < PNG_SIGNATURE.size) return false
        for (i in PNG_SIGNATURE.indices) {
            if (bytes[i] != PNG_SIGNATURE[i]) return false
        }
        return true
    }

    companion object {
        const val FILTERS_DIR_NAME = "filters"
        const val STAGING_DIR_NAME = ".staging"
        const val MANIFEST_FILE_NAME = "manifest.json"
        const val DEFAULT_CATALOG_PATH = "filters"
        const val CONNECT_TIMEOUT_SECONDS = 10L
        const val READ_TIMEOUT_SECONDS = 20L

        private val PNG_SIGNATURE =
            byteArrayOf(
                0x89.toByte(),
                0x50,
                0x4E,
                0x47,
                0x0D,
                0x0A,
                0x1A,
                0x0A
            )

        /** Creates the default OkHttpClient configured for OTA `.tigrpack` downloads. */
        fun defaultOkHttpClient(): OkHttpClient = OkHttpClient
            .Builder()
            .connectTimeout(CONNECT_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .readTimeout(READ_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .build()
    }
}
