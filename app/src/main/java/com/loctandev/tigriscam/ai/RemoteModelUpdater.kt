package com.loctandev.tigriscam.ai

import android.content.Context
import com.loctandev.tigriscam.BuildConfig
import com.loctandev.tigriscam.data.filter.Sha256Verifier
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlin.math.max
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient
import okhttp3.Request

/**
 * Metadata contract for bundled and OTA `TigrisDirectorNet` FP16 `.tflite` bundles.
 */
@Serializable
data class DirectorModelMeta(
    val id: String = RemoteModelUpdater.DEFAULT_MODEL_ID,
    val version: Int = RemoteModelUpdater.DEFAULT_BUNDLED_VERSION,
    val sha256: String = "",
    @SerialName("model_file")
    val modelFile: String = RemoteModelUpdater.MODEL_FILE_NAME,
    @SerialName("model_url")
    val modelUrl: String? = null,
    @SerialName("size_bytes")
    val sizeBytes: Long? = null
)

/**
 * Resolved active `TigrisDirectorNet` model weights (either bundled APK asset or verified OTA
 * override) together with its version and source for runtime telemetry.
 */
data class ActiveDirectorModelSelection(
    val overrideFile: File? = null,
    val version: Int = RemoteModelUpdater.DEFAULT_BUNDLED_VERSION,
    val source: DirectorModelSource = DirectorModelSource.BUNDLED
)

/**
 * Abstraction for reading bundled `assets/ml/tigris_director_meta.json` in production and JVM tests.
 */
fun interface BundledModelMetaSource {
    fun readBundledMetaJson(): String?
}

/**
 * Reads `ml/tigris_director_meta.json` from Android APK assets.
 */
class AssetBundledModelMetaSource(
    private val context: Context,
    private val metaAssetPath: String = RemoteModelUpdater.BUNDLED_META_ASSET_PATH
) : BundledModelMetaSource {
    override fun readBundledMetaJson(): String? = runCatching {
        context.assets.open(metaAssetPath).bufferedReader(Charsets.UTF_8).use { reader ->
            reader.readText()
        }
    }.getOrNull()
}

/**
 * Resolves active local OTA `.tflite` overrides and atomically downloads newer models from
 * `GET /v1/models/director` without requiring an APK rebuild.
 */
class RemoteModelUpdater(
    private val filesDir: File,
    private val bundledMetaSource: BundledModelMetaSource,
    private val baseUrl: String = BuildConfig.FILTER_VAULT_BASE_URL,
    private val okHttpClient: OkHttpClient = defaultOkHttpClient()
) {
    constructor(
        context: Context,
        baseUrl: String = BuildConfig.FILTER_VAULT_BASE_URL,
        okHttpClient: OkHttpClient = defaultOkHttpClient()
    ) : this(
        filesDir = context.applicationContext.filesDir,
        bundledMetaSource = AssetBundledModelMetaSource(context.applicationContext),
        baseUrl = baseUrl,
        okHttpClient = okHttpClient
    )

    private val mlRootDir: File
        get() = File(filesDir, ML_DIR_NAME)

    private val stagingDir: File
        get() = File(mlRootDir, STAGING_DIR_NAME)

    private val localModelFile: File
        get() = File(mlRootDir, MODEL_FILE_NAME)

    private val localMetaFile: File
        get() = File(mlRootDir, META_FILE_NAME)

    /**
     * Resolves the active `TigrisDirectorNet` model selection: uses `filesDir/ml/tigris_director_fp16.tflite`
     * iff its version strictly exceeds the bundled asset version AND both the `"TFL3"` FlatBuffer
     * magic and SHA-256 digest pass; otherwise falls back to the bundled APK asset.
     */
    fun resolveActiveModelSelection(): ActiveDirectorModelSelection {
        val bundledVersion = readBundledVersion()
        val localMeta = readLocalMeta()
            ?: return ActiveDirectorModelSelection(
                overrideFile = null,
                version = bundledVersion,
                source = DirectorModelSource.BUNDLED
            )
        val candidateFile = localModelFile
        if (!candidateFile.isFile) {
            return ActiveDirectorModelSelection(
                overrideFile = null,
                version = bundledVersion,
                source = DirectorModelSource.BUNDLED
            )
        }

        val isIntegrityValid =
            hasValidTfliteHeader(candidateFile) &&
                Sha256Verifier.verifyFile(candidateFile, localMeta.sha256)
        if (!isIntegrityValid) {
            runCatching { candidateFile.delete() }
            runCatching { localMetaFile.delete() }
            return ActiveDirectorModelSelection(
                overrideFile = null,
                version = bundledVersion,
                source = DirectorModelSource.BUNDLED
            )
        }

        return if (localMeta.version > bundledVersion) {
            ActiveDirectorModelSelection(
                overrideFile = candidateFile,
                version = localMeta.version,
                source = DirectorModelSource.OTA
            )
        } else {
            ActiveDirectorModelSelection(
                overrideFile = null,
                version = bundledVersion,
                source = DirectorModelSource.BUNDLED
            )
        }
    }

    /**
     * Returns `filesDir/ml/tigris_director_fp16.tflite` iff its version strictly exceeds the
     * bundled asset version AND both the `"TFL3"` FlatBuffer magic and SHA-256 digest pass.
     */
    fun resolveActiveModelFile(): File? = resolveActiveModelSelection().overrideFile

    /**
     * Checks `GET <baseUrl>/models/director` and atomically downloads & verifies a newer `.tflite`
     * via `.staging` so the next engine reload/launch hot-loads the updated model.
     */
    fun syncLatestModel(): File? {
        val normalizedBaseUrl = baseUrl.trim().trimEnd('/')
        if (normalizedBaseUrl.isEmpty()) {
            return resolveActiveModelFile()
        }

        val remoteMetaJson = executeGetString("$normalizedBaseUrl/$DIRECTOR_META_ENDPOINT")
        val remoteMeta = jsonCodec.decodeFromString(DirectorModelMeta.serializer(), remoteMetaJson)
        if (!Sha256Verifier.isValidHexDigest(remoteMeta.sha256)) {
            throw SecurityException("Invalid SHA-256 digest in remote director model metadata")
        }

        val bundledVersion = readBundledVersion()
        val verifiedLocalVersion = resolveVerifiedLocalVersion()
        val effectiveInstalledVersion = max(bundledVersion, verifiedLocalVersion)
        if (remoteMeta.version <= effectiveInstalledVersion) {
            return resolveActiveModelFile()
        }

        val downloadUrl = resolveModelDownloadUrl(normalizedBaseUrl, remoteMeta)
        return downloadVerifyAndActivate(downloadUrl, remoteMeta)
    }

    /** Returns the parsed bundled `tigris_director_meta.json` version (defaults to `1`). */
    fun readBundledVersion(): Int {
        val raw = bundledMetaSource.readBundledMetaJson()?.takeIf { it.isNotBlank() }
            ?: return DEFAULT_BUNDLED_VERSION
        return runCatching {
            jsonCodec.decodeFromString(DirectorModelMeta.serializer(), raw).version
                .coerceAtLeast(DEFAULT_BUNDLED_VERSION)
        }.getOrDefault(DEFAULT_BUNDLED_VERSION)
    }

    private fun resolveVerifiedLocalVersion(): Int {
        val meta = readLocalMeta() ?: return 0
        val file = localModelFile
        val valid =
            file.isFile &&
                hasValidTfliteHeader(file) &&
                Sha256Verifier.verifyFile(file, meta.sha256)
        return if (valid) meta.version else 0
    }

    private fun readLocalMeta(): DirectorModelMeta? {
        val metaFile = localMetaFile
        if (!metaFile.isFile) return null
        return runCatching {
            jsonCodec.decodeFromString(
                DirectorModelMeta.serializer(),
                metaFile.readText(Charsets.UTF_8)
            )
        }.getOrNull()
    }

    private fun downloadVerifyAndActivate(
        downloadUrl: String,
        remoteMeta: DirectorModelMeta
    ): File {
        stagingDir.deleteRecursively()
        if (!stagingDir.mkdirs()) {
            throw IOException(
                "Failed to create model staging directory: ${stagingDir.absolutePath}"
            )
        }

        try {
            val stagedTflite = File(stagingDir, MODEL_FILE_NAME)
            streamUrlToFile(downloadUrl, stagedTflite)

            val expectedSize = remoteMeta.sizeBytes
            if (expectedSize != null && stagedTflite.length() != expectedSize) {
                throw SecurityException(
                    "Downloaded TFLite size ${stagedTflite.length()} != expected $expectedSize"
                )
            }
            if (!hasValidTfliteHeader(stagedTflite)) {
                throw SecurityException("Downloaded model is missing valid TFL3 FlatBuffer header")
            }
            if (!Sha256Verifier.verifyFile(stagedTflite, remoteMeta.sha256)) {
                throw SecurityException("SHA-256 verification failed for downloaded TFLite model")
            }

            val normalizedMeta =
                remoteMeta.copy(
                    id = remoteMeta.id.ifBlank { DEFAULT_MODEL_ID },
                    modelFile = MODEL_FILE_NAME,
                    sha256 = remoteMeta.sha256.lowercase(),
                    sizeBytes = stagedTflite.length()
                )
            val stagedMeta = File(stagingDir, META_FILE_NAME)
            stagedMeta.writeText(
                jsonCodec.encodeToString(DirectorModelMeta.serializer(), normalizedMeta),
                Charsets.UTF_8
            )

            if (!mlRootDir.exists() && !mlRootDir.mkdirs()) {
                throw IOException("Failed to create local ml directory: ${mlRootDir.absolutePath}")
            }

            moveAtomically(stagedTflite, localModelFile)
            moveAtomically(stagedMeta, localMetaFile)
            stagingDir.deleteRecursively()
            return localModelFile
        } catch (exception: Throwable) {
            stagingDir.deleteRecursively()
            throw exception
        }
    }

    private fun moveAtomically(source: File, target: File) {
        val backupFile = File(target.parentFile, "${target.name}.bak")
        backupFile.delete()
        val hadExistingTarget = target.isFile
        if (hadExistingTarget && !target.renameTo(backupFile)) {
            target.copyTo(backupFile, overwrite = true)
            target.delete()
        }

        val moved =
            source.renameTo(target) ||
                runCatching {
                    source.copyTo(target, overwrite = true)
                    source.delete()
                    true
                }.getOrDefault(false)

        if (!moved) {
            if (hadExistingTarget && backupFile.isFile) {
                backupFile.renameTo(target)
            }
            throw IOException("Failed to activate staged file ${target.name}")
        }
        backupFile.delete()
    }

    private fun resolveModelDownloadUrl(
        normalizedBaseUrl: String,
        remoteMeta: DirectorModelMeta
    ): String {
        val rawUrl = remoteMeta.modelUrl?.trim().orEmpty()
        return when {
            rawUrl.startsWith("https://") || rawUrl.startsWith("http://") -> rawUrl
            rawUrl.isNotEmpty() -> "$normalizedBaseUrl/${rawUrl.trimStart('/')}"
            else -> "$normalizedBaseUrl/$DIRECTOR_META_ENDPOINT/${remoteMeta.modelFile}"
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

    private fun streamUrlToFile(url: String, destination: File) {
        val request = Request.Builder().url(url).get().build()
        okHttpClient.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IOException("HTTP ${response.code} downloading $url")
            }
            response.body.byteStream().use { input ->
                FileOutputStream(destination).use { output ->
                    val buffer = ByteArray(STREAM_BUFFER_BYTES)
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                    }
                    output.flush()
                }
            }
        }
    }

    companion object {
        const val ML_DIR_NAME = "ml"
        const val STAGING_DIR_NAME = ".staging"
        const val DEFAULT_MODEL_ID = "tigris_director_fp16"
        const val MODEL_FILE_NAME = "tigris_director_fp16.tflite"
        const val META_FILE_NAME = "tigris_director_meta.json"
        const val BUNDLED_META_ASSET_PATH = "ml/tigris_director_meta.json"
        const val DIRECTOR_META_ENDPOINT = "models/director"
        const val DEFAULT_BUNDLED_VERSION = 1
        const val MIN_TFLITE_BYTES = 8L
        const val CONNECT_TIMEOUT_SECONDS = 10L
        const val READ_TIMEOUT_SECONDS = 30L

        private const val STREAM_BUFFER_BYTES = 16_384
        private val TFL3_MAGIC_BYTES = byteArrayOf(0x54, 0x46, 0x4C, 0x33) // "TFL3"

        private val jsonCodec =
            Json {
                ignoreUnknownKeys = true
                encodeDefaults = true
            }

        /**
         * Verifies that [file] exists, has at least 8 bytes, and contains `"TFL3"` at bytes `4..7`.
         */
        fun hasValidTfliteHeader(file: File): Boolean {
            if (!file.isFile || file.length() < MIN_TFLITE_BYTES) return false
            return runCatching {
                val header = ByteArray(8)
                file.inputStream().use { stream ->
                    var offset = 0
                    while (offset < header.size) {
                        val read = stream.read(header, offset, header.size - offset)
                        if (read <= 0) return@runCatching false
                        offset += read
                    }
                }
                hasValidTfliteHeader(header)
            }.getOrDefault(false)
        }

        /**
         * Verifies that [bytes] has at least 8 bytes and contains `"TFL3"` at bytes `4..7`.
         */
        fun hasValidTfliteHeader(bytes: ByteArray): Boolean {
            if (bytes.size < 8) return false
            for (i in TFL3_MAGIC_BYTES.indices) {
                if (bytes[4 + i] != TFL3_MAGIC_BYTES[i]) return false
            }
            return true
        }

        /** Creates the default [OkHttpClient] configured for OTA `.tflite` model sync. */
        fun defaultOkHttpClient(): OkHttpClient = OkHttpClient
            .Builder()
            .connectTimeout(CONNECT_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .readTimeout(READ_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .build()
    }
}
