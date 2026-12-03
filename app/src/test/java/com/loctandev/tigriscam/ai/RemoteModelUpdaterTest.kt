package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.data.filter.Sha256Verifier
import java.io.File
import java.io.IOException
import java.util.concurrent.AbstractExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class RemoteModelUpdaterTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun resolveActiveModelFile_higherLocalVersionWithValidTfl3AndSha256_returnsOverrideFile() {
        val filesDir = tempFolder.newFolder("files_valid_local")
        val modelBytes = validTfl3Bytes("director_v3_weights")
        val sha256 = Sha256Verifier.computeHex(modelBytes)
        writeLocalModelBundle(filesDir, version = 3, bytes = modelBytes, sha256 = sha256)

        val updater =
            RemoteModelUpdater(
                filesDir = filesDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = ""
            )

        val activeFile = updater.resolveActiveModelFile()
        assertNotNull(activeFile)
        assertEquals(File(filesDir, "ml/tigris_director_fp16.tflite"), activeFile)

        val mapped = TigrisDirectorInterpreter.loadMappedOverrideFile(activeFile!!)
        val readBack = ByteArray(modelBytes.size)
        mapped.get(readBack)
        assertArrayEquals(modelBytes, readBack)
    }

    @Test
    fun resolveActiveModelFile_localVersionNotNewerThanBundled_returnsNullForBundledAsset() {
        val filesDir = tempFolder.newFolder("files_same_version")
        val modelBytes = validTfl3Bytes("director_v2_weights")
        val sha256 = Sha256Verifier.computeHex(modelBytes)
        writeLocalModelBundle(filesDir, version = 2, bytes = modelBytes, sha256 = sha256)

        val updater =
            RemoteModelUpdater(
                filesDir = filesDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = ""
            )

        assertNull(updater.resolveActiveModelFile())
    }

    @Test
    fun resolveActiveModelFile_invalidTfl3HeaderOrTamperedSha256_rejectsAndDeletesCorruptFile() {
        val badHeaderDir = tempFolder.newFolder("files_bad_header")
        val nonTfl3Bytes = "CORRUPT_HEADER_PAYLOAD".toByteArray(Charsets.UTF_8)
        val nonTfl3Sha = Sha256Verifier.computeHex(nonTfl3Bytes)
        writeLocalModelBundle(badHeaderDir, version = 5, bytes = nonTfl3Bytes, sha256 = nonTfl3Sha)

        val badHeaderUpdater =
            RemoteModelUpdater(
                filesDir = badHeaderDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = ""
            )
        assertNull(badHeaderUpdater.resolveActiveModelFile())
        assertFalse(File(badHeaderDir, "ml/tigris_director_fp16.tflite").exists())

        val badShaDir = tempFolder.newFolder("files_bad_sha")
        val validBytes = validTfl3Bytes("untampered")
        val expectedSha = Sha256Verifier.computeHex(validBytes)
        val tamperedBytes = validBytes.copyOf().also { it[it.lastIndex] = 0x7F }
        writeLocalModelBundle(badShaDir, version = 5, bytes = tamperedBytes, sha256 = expectedSha)

        val badShaUpdater =
            RemoteModelUpdater(
                filesDir = badShaDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = ""
            )
        assertNull(badShaUpdater.resolveActiveModelFile())
        assertFalse(File(badShaDir, "ml/tigris_director_fp16.tflite").exists())
    }

    @Test
    fun syncLatestModel_newerValidRemoteBundle_stagesVerifiesAndActivatesAtomically() {
        val filesDir = tempFolder.newFolder("files_ota_upgrade")
        val remoteBytes = validTfl3Bytes("v3_vnasia_finetuned_fp16")
        val remoteSha = Sha256Verifier.computeHex(remoteBytes)
        val metaJson =
            """
            {
              "id": "tigris_director_fp16",
              "version": 3,
              "sha256": "$remoteSha",
              "model_file": "tigris_director_fp16.tflite",
              "model_url": "models/director/tigris_director_fp16.tflite",
              "size_bytes": ${remoteBytes.size}
            }
            """.trimIndent()

        val downloadCalls = AtomicInteger(0)
        val client =
            fakeOkHttpClient { request ->
                when (request.url.encodedPath) {
                    "/v1/models/director" -> jsonResponse(request, metaJson)

                    "/v1/models/director/tigris_director_fp16.tflite" -> {
                        downloadCalls.incrementAndGet()
                        binaryResponse(request, remoteBytes)
                    }

                    else -> notFoundResponse(request)
                }
            }

        val updater =
            RemoteModelUpdater(
                filesDir = filesDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = "http://127.0.0.1:8000/v1",
                okHttpClient = client
            )

        val syncedFile = updater.syncLatestModel()
        assertNotNull(syncedFile)
        assertEquals(1, downloadCalls.get())
        assertFalse(File(filesDir, "ml/.staging").exists())
        assertTrue(Sha256Verifier.verifyFile(syncedFile!!, remoteSha))
        assertTrue(RemoteModelUpdater.hasValidTfliteHeader(syncedFile))
        assertEquals(syncedFile, updater.resolveActiveModelFile())

        // Second sync at same version skips re-downloading binary.
        val secondSync = updater.syncLatestModel()
        assertEquals(syncedFile, secondSync)
        assertEquals(1, downloadCalls.get())
    }

    @Test
    fun syncLatestModel_corruptRemotePayload_rejectsWithoutOverwritingExistingValidOverride() {
        val filesDir = tempFolder.newFolder("files_keep_existing")
        val existingV3Bytes = validTfl3Bytes("verified_v3_local")
        val existingV3Sha = Sha256Verifier.computeHex(existingV3Bytes)
        writeLocalModelBundle(
            filesDir,
            version = 3,
            bytes = existingV3Bytes,
            sha256 = existingV3Sha
        )

        val expectedV4Bytes = validTfl3Bytes("expected_v4_remote")
        val expectedV4Sha = Sha256Verifier.computeHex(expectedV4Bytes)
        val corruptedV4Bytes = expectedV4Bytes.copyOf().also { it[it.lastIndex] = 0x00 }
        val metaJson =
            """
            {
              "id": "tigris_director_fp16",
              "version": 4,
              "sha256": "$expectedV4Sha",
              "model_file": "tigris_director_fp16.tflite",
              "model_url": "models/director/tigris_director_fp16.tflite",
              "size_bytes": ${expectedV4Bytes.size}
            }
            """.trimIndent()

        val client =
            fakeOkHttpClient { request ->
                when (request.url.encodedPath) {
                    "/v1/models/director" -> jsonResponse(request, metaJson)

                    "/v1/models/director/tigris_director_fp16.tflite" ->
                        binaryResponse(request, corruptedV4Bytes)

                    else -> notFoundResponse(request)
                }
            }

        val updater =
            RemoteModelUpdater(
                filesDir = filesDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = "http://127.0.0.1:8000/v1",
                okHttpClient = client
            )

        val error = runCatching { updater.syncLatestModel() }.exceptionOrNull()
        assertTrue(error is SecurityException)
        assertFalse(File(filesDir, "ml/.staging").exists())

        val preserved = updater.resolveActiveModelFile()
        assertNotNull(preserved)
        assertTrue(Sha256Verifier.verifyFile(preserved!!, existingV3Sha))
    }

    @Test
    fun syncLatestModel_offlineNetworkFailureAndEngineWarmup_degradesSilentlyToFallback() {
        val filesDir = tempFolder.newFolder("files_offline")
        val networkCalls = AtomicInteger(0)
        val offlineClient =
            fakeOkHttpClient {
                networkCalls.incrementAndGet()
                throw IOException("Simulated airplane mode / offline socket failure")
            }

        val blankUrlUpdater =
            RemoteModelUpdater(
                filesDir = filesDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = "   ",
                okHttpClient = offlineClient
            )
        assertNull(blankUrlUpdater.syncLatestModel())
        assertEquals(0, networkCalls.get())

        val offlineUpdater =
            RemoteModelUpdater(
                filesDir = filesDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 2}""" },
                baseUrl = "http://127.0.0.1:8000/v1",
                okHttpClient = offlineClient
            )

        val executor = ImmediateQueueExecutor()
        val syncAttempts = AtomicInteger(0)
        val engine =
            OnDeviceDirectorEngine(
                interpreterProvider = {
                    throw IllegalStateException("No native TFLite in JVM unit test")
                },
                visionAnalyzerProvider = {
                    object : VisionPerceptionAnalyzer {
                        override fun analyze(bitmap: android.graphics.Bitmap): MediaPipePerception =
                            MediaPipePerception()

                        override fun close() = Unit
                    }
                },
                poseTemplatesProvider = { emptyMap() },
                isThermallyThrottledProvider = { false },
                modelUpdateAction = {
                    syncAttempts.incrementAndGet()
                    offlineUpdater.syncLatestModel()
                },
                executor = executor
            )

        executor.runAll()
        assertEquals(1, syncAttempts.get())
        assertEquals(1, networkCalls.get())
        assertNull(offlineUpdater.resolveActiveModelFile())
        engine.close()
    }

    @Test
    fun resolveActiveModelSelection_distinguishesBundledV5AndNewerOtaOverride() {
        val bundledOnlyDir = tempFolder.newFolder("files_selection_bundled_only")
        val bundledOnlyUpdater =
            RemoteModelUpdater(
                filesDir = bundledOnlyDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 5}""" },
                baseUrl = ""
            )
        val bundledSelection = bundledOnlyUpdater.resolveActiveModelSelection()
        assertNull(bundledSelection.overrideFile)
        assertEquals(5, bundledSelection.version)
        assertEquals(DirectorModelSource.BUNDLED, bundledSelection.source)

        val sameVersionDir = tempFolder.newFolder("files_selection_same_version")
        val v5Bytes = validTfl3Bytes("director_v5_weights")
        writeLocalModelBundle(
            sameVersionDir,
            version = 5,
            bytes = v5Bytes,
            sha256 = Sha256Verifier.computeHex(v5Bytes)
        )
        val sameVersionUpdater =
            RemoteModelUpdater(
                filesDir = sameVersionDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 5}""" },
                baseUrl = ""
            )
        val sameVersionSelection = sameVersionUpdater.resolveActiveModelSelection()
        assertNull(sameVersionSelection.overrideFile)
        assertEquals(5, sameVersionSelection.version)
        assertEquals(DirectorModelSource.BUNDLED, sameVersionSelection.source)

        val otaDir = tempFolder.newFolder("files_selection_ota_v6")
        val v6Bytes = validTfl3Bytes("director_v6_weights")
        writeLocalModelBundle(
            otaDir,
            version = 6,
            bytes = v6Bytes,
            sha256 = Sha256Verifier.computeHex(v6Bytes)
        )
        val otaUpdater =
            RemoteModelUpdater(
                filesDir = otaDir,
                bundledMetaSource = BundledModelMetaSource { """{"version": 5}""" },
                baseUrl = ""
            )
        val otaSelection = otaUpdater.resolveActiveModelSelection()
        assertEquals(File(otaDir, "ml/tigris_director_fp16.tflite"), otaSelection.overrideFile)
        assertEquals(6, otaSelection.version)
        assertEquals(DirectorModelSource.OTA, otaSelection.source)
    }

    private fun validTfl3Bytes(payloadText: String): ByteArray {
        val prefix = byteArrayOf(0x1C, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4C, 0x33)
        return prefix + payloadText.toByteArray(Charsets.UTF_8)
    }

    private fun writeLocalModelBundle(
        filesDir: File,
        version: Int,
        bytes: ByteArray,
        sha256: String
    ) {
        val mlDir = File(filesDir, "ml").apply { mkdirs() }
        File(mlDir, "tigris_director_fp16.tflite").writeBytes(bytes)
        File(mlDir, "tigris_director_meta.json").writeText(
            """
            {
              "id": "tigris_director_fp16",
              "version": $version,
              "sha256": "$sha256",
              "model_file": "tigris_director_fp16.tflite"
            }
            """.trimIndent(),
            Charsets.UTF_8
        )
    }

    private fun fakeOkHttpClient(handler: (Request) -> Response): OkHttpClient = OkHttpClient
        .Builder()
        .addInterceptor(Interceptor { chain -> handler(chain.request()) })
        .build()

    private fun jsonResponse(request: Request, body: String): Response = Response
        .Builder()
        .request(request)
        .protocol(Protocol.HTTP_1_1)
        .code(200)
        .message("OK")
        .body(body.toResponseBody("application/json".toMediaType()))
        .build()

    private fun binaryResponse(request: Request, bytes: ByteArray): Response = Response
        .Builder()
        .request(request)
        .protocol(Protocol.HTTP_1_1)
        .code(200)
        .message("OK")
        .body(bytes.toResponseBody("application/octet-stream".toMediaType()))
        .build()

    private fun notFoundResponse(request: Request): Response = Response
        .Builder()
        .request(request)
        .protocol(Protocol.HTTP_1_1)
        .code(404)
        .message("Not Found")
        .body(ByteArray(0).toResponseBody(null))
        .build()

    private class ImmediateQueueExecutor : AbstractExecutorService() {
        private var shutdown = false
        private val tasks = ArrayDeque<Runnable>()

        fun runAll() {
            while (tasks.isNotEmpty()) {
                tasks.removeFirst().run()
            }
        }

        override fun shutdown() {
            shutdown = true
        }

        override fun shutdownNow(): MutableList<Runnable> {
            shutdown = true
            val list = tasks.toMutableList()
            tasks.clear()
            return list
        }

        override fun isShutdown(): Boolean = shutdown

        override fun isTerminated(): Boolean = shutdown && tasks.isEmpty()

        override fun awaitTermination(timeout: Long, unit: TimeUnit): Boolean = true

        override fun execute(command: Runnable) {
            if (!shutdown) {
                tasks.addLast(command)
            }
        }
    }
}
