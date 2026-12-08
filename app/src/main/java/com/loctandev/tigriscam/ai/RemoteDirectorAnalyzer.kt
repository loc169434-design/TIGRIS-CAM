package com.loctandev.tigriscam.ai

import android.graphics.Bitmap
import android.util.Base64
import com.loctandev.tigriscam.BuildConfig
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.data.pose.PoseCategory
import java.io.ByteArrayOutputStream
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody

/**
 * Actionable director coaching prescription returned by 1-tap `"AI Tìm Góc"` (either from
 * Cloud VLM `POST /v1/director/analyze` or instant on-device spatial affordance synthesis).
 */
data class DirectorScenePrescription(
    val source: String,
    val poseId: String,
    val filterId: String?,
    val anchor: NormalizedAnchor,
    val zoomPreset: CameraZoomPreset?,
    val vietnameseTip: String,
    val targetZoomRatio: Float? = null
)

/**
 * Port for 1-tap deep scene analysis (`"AI Tìm Góc"`).
 */
interface DeepSceneDirector {
    suspend fun analyzeScene(
        frameBitmap: Bitmap?,
        latestOutput: DirectorFrameOutput?,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        preferredCategory: PoseCategory?
    ): DirectorScenePrescription?
}

/**
 * Calls `POST /v1/director/analyze` (`Gemini 2.5 Flash` VLM gateway) when reachable and
 * gracefully falls back to on-device [SpatialAffordanceSolver] + `EfficientDet` coaching offline.
 */
class RemoteDirectorAnalyzer(
    private val baseUrl: String = BuildConfig.FILTER_VAULT_BASE_URL,
    private val okHttpClient: OkHttpClient = defaultOkHttpClient(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val jpegEncoder: (Bitmap) -> String? = ::encodeBitmapBase64Jpeg
) : DeepSceneDirector {

    override suspend fun analyzeScene(
        frameBitmap: Bitmap?,
        latestOutput: DirectorFrameOutput?,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        preferredCategory: PoseCategory?
    ): DirectorScenePrescription? {
        val trimmedBase = baseUrl.trim().trimEnd('/')
        if (trimmedBase.isNotEmpty() && frameBitmap != null) {
            val remoteResult = withContext(ioDispatcher) {
                runCatching {
                    callRemoteVlm(
                        endpointUrl = "$trimmedBase/director/analyze",
                        bitmap = frameBitmap,
                        pitchDeg = pitchDeg,
                        rollDeg = rollDeg,
                        zoomRatio = zoomRatio,
                        subjectCount = latestOutput?.perception?.personCount?.coerceAtLeast(1) ?: 1,
                        preferredCategory = preferredCategory
                    )
                }.getOrNull()
            }
            if (remoteResult != null) {
                return remoteResult
            }
        }
        return buildOnDeviceSpatialPrescription(
            output = latestOutput,
            preferredCategory = preferredCategory,
            currentZoomRatio = zoomRatio,
            currentPitchDeg = pitchDeg,
            currentRollDeg = rollDeg
        )
    }

    private fun callRemoteVlm(
        endpointUrl: String,
        bitmap: Bitmap,
        pitchDeg: Float,
        rollDeg: Float,
        zoomRatio: Float,
        subjectCount: Int,
        preferredCategory: PoseCategory?
    ): DirectorScenePrescription? {
        val b64 = jpegEncoder(bitmap) ?: return null
        val payload = AnalyzeRequestDto(
            imageBase64 = b64,
            pitchDeg = pitchDeg.coerceIn(-89f, 89f),
            rollDeg = rollDeg.coerceIn(-89f, 89f),
            zoomRatio = zoomRatio.coerceIn(0.4f, 8.0f),
            subjectCount = subjectCount.coerceIn(0, 10),
            preferredCategory = preferredCategory?.name
        )
        val bodyStr = jsonCodec.encodeToString(AnalyzeRequestDto.serializer(), payload)
        val request = Request.Builder()
            .url(endpointUrl)
            .post(bodyStr.toRequestBody(JSON_MEDIA_TYPE))
            .build()

        okHttpClient.newCall(request).execute().use { response ->
            if (!response.isSuccessful) return null
            val raw = response.body?.string()?.takeIf { it.isNotBlank() } ?: return null
            val dto = jsonCodec.decodeFromString(AnalyzeResponseDto.serializer(), raw)
            val chosenPose = dto.topPoseIds.firstOrNull { it in DirectorTaxonomy.POSE_CLASSES }
                ?: return null
            val zoomPreset = resolveSuggestedZoomPreset(
                shotScale = dto.shotScale,
                deltaZoomLog2 = dto.cameraGuidance.deltaZoomLog2,
                currentZoomRatio = zoomRatio
            )
            return DirectorScenePrescription(
                source = dto.source,
                poseId = chosenPose,
                filterId = dto.recommendedFilterId,
                anchor = NormalizedAnchor(
                    cx = dto.cameraGuidance.anchor.cx.coerceIn(0.26f, 0.74f),
                    cy = dto.cameraGuidance.anchor.cy.coerceIn(0.42f, 0.58f),
                    h = dto.cameraGuidance.anchor.h.coerceIn(0.36f, 0.64f)
                ),
                zoomPreset = zoomPreset,
                vietnameseTip = dto.cameraGuidance.vietnameseTip
            )
        }
    }

    @Serializable
    private data class AnalyzeRequestDto(
        @SerialName("image_base64")
        val imageBase64: String,
        @SerialName("pitch_deg")
        val pitchDeg: Float,
        @SerialName("roll_deg")
        val rollDeg: Float,
        @SerialName("zoom_ratio")
        val zoomRatio: Float,
        @SerialName("subject_count")
        val subjectCount: Int,
        @SerialName("preferred_category")
        val preferredCategory: String? = null
    )

    @Serializable
    private data class AnalyzeAnchorDto(
        val cx: Float = 0.5f,
        val cy: Float = 0.52f,
        val h: Float = 0.58f
    )

    @Serializable
    private data class AnalyzeGuidanceDto(
        @SerialName("delta_pitch_deg")
        val deltaPitchDeg: Float = 0f,
        @SerialName("delta_roll_deg")
        val deltaRollDeg: Float = 0f,
        @SerialName("delta_zoom_log2")
        val deltaZoomLog2: Float = 0f,
        val anchor: AnalyzeAnchorDto = AnalyzeAnchorDto(),
        @SerialName("vietnamese_tip")
        val vietnameseTip: String = "Đã khóa góc chụp đẹp"
    )

    @Serializable
    private data class AnalyzeResponseDto(
        val source: String = "vlm",
        @SerialName("scene_id")
        val sceneId: String = "street_walkway",
        @SerialName("shot_scale")
        val shotScale: String = "FULL_BODY",
        @SerialName("top_pose_ids")
        val topPoseIds: List<String> = emptyList(),
        @SerialName("recommended_filter_id")
        val recommendedFilterId: String? = null,
        @SerialName("camera_guidance")
        val cameraGuidance: AnalyzeGuidanceDto = AnalyzeGuidanceDto()
    )

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
        private val jsonCodec = Json {
            ignoreUnknownKeys = true
            encodeDefaults = true
        }

        fun defaultOkHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(2_500, TimeUnit.MILLISECONDS)
            .readTimeout(4_500, TimeUnit.MILLISECONDS)
            .build()

        private fun encodeBitmapBase64Jpeg(bitmap: Bitmap): String? = runCatching {
            val out = ByteArrayOutputStream()
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 84, out)) return null
            Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
        }.getOrNull()

        /**
         * Deterministic zero-latency spatial prescription synthesizing `EfficientDet` objects,
         * obstacle avoidance, `7x7` heatmap peak, and `TigrisDirectorNet` recommendations offline.
         */
        fun buildOnDeviceSpatialPrescription(
            output: DirectorFrameOutput?,
            preferredCategory: PoseCategory?,
            currentZoomRatio: Float,
            currentPitchDeg: Float = 0f,
            currentRollDeg: Float = 0f,
            minZoomRatio: Float = 0.6f,
            maxZoomRatio: Float = 2.4f
        ): DirectorScenePrescription? {
            if (output == null) return null
            val plan = SceneCameraDirectorSolver.solve(
                output = output,
                currentPitchDeg = currentPitchDeg,
                currentRollDeg = currentRollDeg,
                isSensorAvailable = true,
                currentZoomRatio = currentZoomRatio,
                minZoomRatio = minZoomRatio,
                maxZoomRatio = maxZoomRatio,
                preferredCategory = preferredCategory
            )

            val tip = when (output.affordanceKind) {
                AffordanceKind.CLUTTER_RESCUE ->
                    "Đã né xe/nền rối · Tự zoom 2x & điền dáng cận"

                AffordanceKind.VERTICAL_LEAN ->
                    "Đã khóa dáng tựa cột/gốc cây & tiêu cự ${String.format(
                        java.util.Locale.US,
                        "%.1fx",
                        plan.targetZoomRatio
                    )}"

                AffordanceKind.SIT_PROP ->
                    "Đã khớp dáng ngồi lên ghế/bệ · ${plan.cameraAngleBadgeVi}"

                AffordanceKind.TABLE_INTERACT ->
                    "Đã căn dáng ngồi bàn cafe & góc máy ${plan.cameraAngleBadgeVi}"

                AffordanceKind.BOOK_WORKSPACE ->
                    "Đã căn dáng đọc sách / kệ sách · ${plan.cameraAngleBadgeVi}"

                AffordanceKind.FLORAL_GARDEN ->
                    "Đã căn dáng bên hoa / tán lá · ${plan.cameraAngleBadgeVi}"

                AffordanceKind.VEHICLE_SIDE ->
                    "Đã căn dáng đứng bên xe phố · ${plan.cameraAngleBadgeVi}"

                AffordanceKind.FREE_STANDING ->
                    "Đã tự điền dáng & tiêu cự ${String.format(
                        java.util.Locale.US,
                        "%.1fx",
                        plan.targetZoomRatio
                    )} hợp cảnh"
            }

            return DirectorScenePrescription(
                source = "on_device_spatial",
                poseId = plan.recommendedPoseId,
                filterId = plan.recommendedFilterId ?: output.recommendedFilterId,
                anchor = plan.groundedAnchor,
                zoomPreset = plan.nearestZoomPreset,
                vietnameseTip = tip,
                targetZoomRatio = plan.targetZoomRatio
            )
        }

        internal fun resolveSuggestedZoomPreset(
            shotScale: String,
            deltaZoomLog2: Float,
            currentZoomRatio: Float
        ): CameraZoomPreset? = when {
            shotScale == "PORTRAIT_CLOSEUP" && currentZoomRatio < 1.6f -> CameraZoomPreset.TELEPHOTO
            deltaZoomLog2 >= 0.65f && currentZoomRatio < 1.5f -> CameraZoomPreset.TELEPHOTO
            deltaZoomLog2 <= -0.65f && currentZoomRatio > 0.8f -> CameraZoomPreset.ULTRA_WIDE
            else -> null
        }
    }
}
