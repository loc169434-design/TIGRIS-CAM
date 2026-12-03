package com.loctandev.tigriscam.data.filter

import android.graphics.Bitmap
import java.io.File
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runTest
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class FilterRepositoryAndRemoteSourceTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun syncPacks_blankBaseUrl_returnsEmptyWithoutNetworkCall() = runTest {
        val callCount = AtomicInteger(0)
        val client =
            fakeOkHttpClient { request ->
                callCount.incrementAndGet()
                error("Unexpected network request: ${request.url}")
            }
        val source =
            DefaultRemoteFilterSource(
                baseUrl = "   ",
                filesDir = tempFolder.newFolder("files"),
                okHttpClient = client,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler)
            )

        val synced = source.syncPacks(emptyMap())
        assertTrue(synced.isEmpty())
        assertEquals(0, callCount.get())
    }

    @Test
    fun syncPacks_validRemotePack_verifiesSha256AndActivatesToFilesDir() = runTest {
        val filesDir = tempFolder.newFolder("files_valid")
        val pngBytes = minimalValidPngBytes()
        val sha = Sha256Verifier.computeHex(pngBytes)
        val catalogJson = buildCatalogJson(id = "hanoi_dusk", version = 1, sha256 = sha)

        val client =
            fakeOkHttpClient { request ->
                when (request.url.encodedPath) {
                    "/filters" -> jsonResponse(request, catalogJson)
                    "/filters/hanoi_dusk/lut_hald8.png" -> pngResponse(request, pngBytes)
                    else -> notFoundResponse(request)
                }
            }

        val source =
            DefaultRemoteFilterSource(
                baseUrl = "https://vault.tigriscam.local",
                filesDir = filesDir,
                okHttpClient = client,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler)
            )

        val activated = source.syncPacks(emptyMap())
        assertEquals(1, activated.size)
        assertEquals("hanoi_dusk", activated.first().manifest.id)

        val installedLut = File(filesDir, "filters/hanoi_dusk/lut_hald8.png")
        assertTrue(installedLut.isFile)
        assertTrue(Sha256Verifier.verifyFile(installedLut, sha))

        val cached = source.loadCachedPacks()
        assertEquals(1, cached.size)
        assertEquals("hanoi_dusk", cached.first().manifest.id)
    }

    @Test
    fun syncPacks_corruptedRemoteLut_rejectsWithoutActivating() = runTest {
        val filesDir = tempFolder.newFolder("files_corrupt")
        val validPng = minimalValidPngBytes()
        val expectedSha = Sha256Verifier.computeHex(validPng)
        val tamperedPng = validPng.copyOf().also {
            it[it.lastIndex] =
                (it.last().toInt() xor 0x01).toByte()
        }
        val catalogJson =
            buildCatalogJson(id = "tampered_pack", version = 1, sha256 = expectedSha)

        val client =
            fakeOkHttpClient { request ->
                when (request.url.encodedPath) {
                    "/filters" -> jsonResponse(request, catalogJson)
                    "/filters/tampered_pack/lut_hald8.png" -> pngResponse(request, tamperedPng)
                    else -> notFoundResponse(request)
                }
            }

        val source =
            DefaultRemoteFilterSource(
                baseUrl = "https://vault.tigriscam.local",
                filesDir = filesDir,
                okHttpClient = client,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler)
            )

        val failure = runCatching { source.syncPacks(emptyMap()) }.exceptionOrNull()
        assertTrue(failure is SecurityException)
        assertFalse(File(filesDir, "filters/tampered_pack/lut_hald8.png").exists())
        assertTrue(source.loadCachedPacks().isEmpty())
    }

    @Test
    fun loadHaldLut_tamperedBundledLut_throwsSecurityExceptionBeforeDecode() = runTest {
        val validBytes = minimalValidPngBytes()
        val validSha = Sha256Verifier.computeHex(validBytes)
        val tamperedBytes = validBytes.copyOf().also { it[0] = 0x00 }
        val decodeCalled = AtomicInteger(0)

        val repository =
            DefaultFilterRepository(
                assetSource =
                    FakeAssetSource(
                        manifests =
                            mapOf(
                                "tiger_gold_200" to
                                    buildManifestJson("tiger_gold_200", 1, validSha)
                            ),
                        luts = mapOf("tiger_gold_200/lut_hald8.png" to tamperedBytes)
                    ),
                bitmapDecoder =
                    object : HaldBitmapDecoder {
                        override fun decodeArgb8888Unscaled(bytes: ByteArray): Bitmap? {
                            decodeCalled.incrementAndGet()
                            return null
                        }
                    },
                remoteFilterSource =
                    DefaultRemoteFilterSource(
                        baseUrl = "",
                        filesDir = tempFolder.newFolder("repo_tamper"),
                        ioDispatcher = UnconfinedTestDispatcher(testScheduler)
                    ),
                ioDispatcher = UnconfinedTestDispatcher(testScheduler),
                autoSync = false
            )

        val failure = runCatching { repository.loadHaldLut("tiger_gold_200") }.exceptionOrNull()
        assertTrue(failure is SecurityException)
        assertEquals(0, decodeCalled.get())
    }

    @Test
    fun loadHaldLut_unknownPackId_throwsIllegalArgumentException() = runTest {
        val validBytes = minimalValidPngBytes()
        val validSha = Sha256Verifier.computeHex(validBytes)
        val repository =
            DefaultFilterRepository(
                assetSource =
                    FakeAssetSource(
                        manifests = mapOf(
                            "original" to buildManifestJson("original", 1, validSha)
                        ),
                        luts = mapOf("original/lut_hald8.png" to validBytes)
                    ),
                bitmapDecoder =
                    object : HaldBitmapDecoder {
                        override fun decodeArgb8888Unscaled(bytes: ByteArray): Bitmap? = null
                    },
                remoteFilterSource =
                    DefaultRemoteFilterSource(
                        baseUrl = "",
                        filesDir = tempFolder.newFolder("repo_unknown"),
                        ioDispatcher = UnconfinedTestDispatcher(testScheduler)
                    ),
                ioDispatcher = UnconfinedTestDispatcher(testScheduler),
                autoSync = false
            )

        val failure = runCatching { repository.loadHaldLut("missing_pack") }.exceptionOrNull()
        assertTrue(failure is IllegalArgumentException)
    }

    @Test
    fun syncRemoteFilters_newRemotePack_hotAddsToPacksStateFlow() = runTest {
        val bundledBytes = minimalValidPngBytes()
        val bundledSha = Sha256Verifier.computeHex(bundledBytes)
        val remoteBytes = bundledBytes + byteArrayOf(0x42)
        val remoteSha = Sha256Verifier.computeHex(remoteBytes)
        val catalogJson = buildCatalogJson(id = "dalat_pine", version = 1, sha256 = remoteSha)

        val client =
            fakeOkHttpClient { request ->
                when (request.url.encodedPath) {
                    "/filters" -> jsonResponse(request, catalogJson)
                    "/filters/dalat_pine/lut_hald8.png" -> pngResponse(request, remoteBytes)
                    else -> notFoundResponse(request)
                }
            }

        val filesDir = tempFolder.newFolder("repo_hotsync")
        val remoteSource =
            DefaultRemoteFilterSource(
                baseUrl = "https://vault.tigriscam.local",
                filesDir = filesDir,
                okHttpClient = client,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler)
            )

        val repository =
            DefaultFilterRepository(
                assetSource =
                    FakeAssetSource(
                        manifests =
                            mapOf(
                                "original" to buildManifestJson("original", 1, bundledSha),
                                "tiger_gold_200" to
                                    buildManifestJson("tiger_gold_200", 1, bundledSha)
                            ),
                        luts =
                            mapOf(
                                "original/lut_hald8.png" to bundledBytes,
                                "tiger_gold_200/lut_hald8.png" to bundledBytes
                            )
                    ),
                bitmapDecoder =
                    object : HaldBitmapDecoder {
                        override fun decodeArgb8888Unscaled(bytes: ByteArray): Bitmap? = null
                    },
                remoteFilterSource = remoteSource,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler),
                baseUrl = "https://vault.tigriscam.local",
                autoSync = false
            )

        assertEquals(
            listOf("original", "tiger_gold_200"),
            repository.packs.value.map { it.id }
        )

        val syncResult = repository.syncRemoteFilters()
        assertTrue(syncResult.isSuccess)
        assertEquals(
            listOf("original", "tiger_gold_200", "dalat_pine"),
            repository.packs.value.map { it.id }
        )
    }

    @Test
    fun refreshRemoteFilters_newRemotePack_updatesPacksStateFlow() = runTest {
        val bundledBytes = minimalValidPngBytes()
        val bundledSha = Sha256Verifier.computeHex(bundledBytes)
        val remoteBytes = bundledBytes + byteArrayOf(0x55)
        val remoteSha = Sha256Verifier.computeHex(remoteBytes)
        val catalogJson = buildCatalogJson(id = "saigon_dusk_400", version = 1, sha256 = remoteSha)

        val client =
            fakeOkHttpClient { request ->
                when (request.url.encodedPath) {
                    "/v1/filters" -> jsonResponse(request, catalogJson)
                    "/v1/filters/saigon_dusk_400/lut_hald8.png" -> pngResponse(request, remoteBytes)
                    else -> notFoundResponse(request)
                }
            }

        val filesDir = tempFolder.newFolder("repo_refresh")
        val remoteSource =
            DefaultRemoteFilterSource(
                baseUrl = "http://127.0.0.1:8000/v1",
                filesDir = filesDir,
                okHttpClient = client,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler)
            )

        val repository: FilterRepository =
            DefaultFilterRepository(
                assetSource =
                    FakeAssetSource(
                        manifests = mapOf(
                            "original" to buildManifestJson("original", 1, bundledSha)
                        ),
                        luts = mapOf("original/lut_hald8.png" to bundledBytes)
                    ),
                bitmapDecoder =
                    object : HaldBitmapDecoder {
                        override fun decodeArgb8888Unscaled(bytes: ByteArray): Bitmap? = null
                    },
                remoteFilterSource = remoteSource,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler),
                baseUrl = "http://127.0.0.1:8000/v1",
                autoSync = false
            )

        assertEquals(listOf("original"), repository.packs.value.map { it.id })

        val refreshResult = repository.refreshRemoteFilters()
        assertTrue(refreshResult.isSuccess)
        assertEquals(
            listOf("original", "saigon_dusk_400"),
            repository.packs.value.map { it.id }
        )
    }

    @Test
    fun init_cachedLocalPacksPresent_mergesCachedPacksOnStartup() = runTest {
        val bundledBytes = minimalValidPngBytes()
        val bundledSha = Sha256Verifier.computeHex(bundledBytes)
        val cachedBytes = bundledBytes + byteArrayOf(0x77)
        val cachedSha = Sha256Verifier.computeHex(cachedBytes)

        val filesDir = tempFolder.newFolder("repo_cached_startup")
        val cachedPackDir = File(filesDir, "filters/saigon_dusk_400").apply { mkdirs() }
        File(cachedPackDir, "lut_hald8.png").writeBytes(cachedBytes)
        File(cachedPackDir, "manifest.json").writeText(
            buildManifestJson("saigon_dusk_400", 1, cachedSha),
            Charsets.UTF_8
        )

        val remoteSource =
            DefaultRemoteFilterSource(
                baseUrl = "",
                filesDir = filesDir,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler)
            )

        val repository =
            DefaultFilterRepository(
                assetSource =
                    FakeAssetSource(
                        manifests = mapOf(
                            "original" to buildManifestJson("original", 1, bundledSha)
                        ),
                        luts = mapOf("original/lut_hald8.png" to bundledBytes)
                    ),
                bitmapDecoder =
                    object : HaldBitmapDecoder {
                        override fun decodeArgb8888Unscaled(bytes: ByteArray): Bitmap? = null
                    },
                remoteFilterSource = remoteSource,
                ioDispatcher = UnconfinedTestDispatcher(testScheduler),
                baseUrl = "",
                autoSync = false
            )

        assertEquals(
            listOf("original", "saigon_dusk_400"),
            repository.packs.value.map { it.id }
        )
    }

    private class FakeAssetSource(
        private val manifests: Map<String, String>,
        private val luts: Map<String, ByteArray>
    ) : FilterAssetSource {
        override fun listPackDirectories(): List<String> = manifests.keys.toList()

        override fun readAssetBytes(relativePath: String): ByteArray {
            if (relativePath.endsWith("/manifest.json")) {
                val packId = relativePath.substringBefore("/")
                return manifests[packId]?.toByteArray(Charsets.UTF_8)
                    ?: error("Missing manifest for $packId")
            }
            return luts[relativePath] ?: error("Missing LUT at $relativePath")
        }
    }

    private fun fakeOkHttpClient(handler: (okhttp3.Request) -> Response): OkHttpClient =
        OkHttpClient
            .Builder()
            .addInterceptor(
                Interceptor { chain ->
                    handler(chain.request())
                }
            ).build()

    private fun jsonResponse(request: okhttp3.Request, body: String): Response = Response
        .Builder()
        .request(request)
        .protocol(Protocol.HTTP_1_1)
        .code(200)
        .message("OK")
        .body(body.toResponseBody("application/json".toMediaType()))
        .build()

    private fun pngResponse(request: okhttp3.Request, bytes: ByteArray): Response = Response
        .Builder()
        .request(request)
        .protocol(Protocol.HTTP_1_1)
        .code(200)
        .message("OK")
        .body(bytes.toResponseBody("image/png".toMediaType()))
        .build()

    private fun notFoundResponse(request: okhttp3.Request): Response = Response
        .Builder()
        .request(request)
        .protocol(Protocol.HTTP_1_1)
        .code(404)
        .message("Not Found")
        .body(ByteArray(0).toResponseBody(null))
        .build()

    private fun minimalValidPngBytes(): ByteArray = byteArrayOf(
        0x89.toByte(),
        0x50,
        0x4E,
        0x47,
        0x0D,
        0x0A,
        0x1A,
        0x0A,
        0x00,
        0x00,
        0x00,
        0x0D,
        0x49,
        0x48,
        0x44,
        0x52
    )

    private fun buildManifestJson(id: String, version: Int, sha256: String): String =
        """
        {
          "id": "$id",
          "display_name": "$id",
          "version": $version,
          "scene_tags": ["street"],
          "default_params": {
            "lut_intensity": 0.85,
            "skin_protect": 0.7,
            "halation": 0.2,
            "grain": 0.25,
            "vignette": 0.2
          },
          "lut_file": "lut_hald8.png",
          "sha256": "$sha256"
        }
        """.trimIndent()

    private fun buildCatalogJson(id: String, version: Int, sha256: String): String =
        """{"packs": [${buildManifestJson(id, version, sha256)}]}"""
}
