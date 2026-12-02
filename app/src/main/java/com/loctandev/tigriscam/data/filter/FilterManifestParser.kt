package com.loctandev.tigriscam.data.filter

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject

/**
 * Serializable representation of `default_params` inside a `.tigrpack` manifest.
 */
@Serializable
data class FilterParamsDto(
    @SerialName("lut_intensity")
    val lutIntensity: Float,
    @SerialName("skin_protect")
    val skinProtect: Float,
    @SerialName("halation")
    val halation: Float,
    @SerialName("grain")
    val grain: Float,
    @SerialName("vignette")
    val vignette: Float
) {
    /** Converts DTO values to domain [FilterParams]. */
    fun toDomain(): FilterParams = FilterParams(
        lutIntensity = lutIntensity,
        skinProtect = skinProtect,
        halation = halation,
        grain = grain,
        vignette = vignette
    )
}

/**
 * Serializable representation of a `.tigrpack` `manifest.json`.
 */
@Serializable
data class FilterManifest(
    val id: String,
    @SerialName("display_name")
    val displayName: String,
    val version: Int,
    val description: String? = null,
    @SerialName("scene_tags")
    val sceneTags: List<String>,
    @SerialName("default_params")
    val defaultParams: FilterParamsDto,
    @SerialName("lut_file")
    val lutFile: String,
    @SerialName("preview_file")
    val previewFile: String? = null,
    val sha256: String
) {
    /** Converts this manifest into a domain [FilterPack]. */
    fun toFilterPack(): FilterPack = FilterPack(
        id = id,
        displayName = displayName,
        sceneTags = sceneTags,
        defaultParams = defaultParams.toDomain()
    )
}

/**
 * Serializable catalog item returned by the remote OTA Filter Vault endpoint.
 */
@Serializable
data class RemoteFilterCatalogEntry(
    val id: String,
    @SerialName("display_name")
    val displayName: String,
    val version: Int,
    val description: String? = null,
    @SerialName("scene_tags")
    val sceneTags: List<String>,
    @SerialName("default_params")
    val defaultParams: FilterParamsDto,
    @SerialName("lut_file")
    val lutFile: String = DEFAULT_LUT_FILE_NAME,
    @SerialName("lut_url")
    val lutUrl: String? = null,
    @SerialName("preview_file")
    val previewFile: String? = null,
    val sha256: String
) {
    /** Converts this remote catalog entry to a local [FilterManifest]. */
    fun toManifest(): FilterManifest = FilterManifest(
        id = id,
        displayName = displayName,
        version = version,
        description = description,
        sceneTags = sceneTags,
        defaultParams = defaultParams,
        lutFile = lutFile,
        previewFile = previewFile,
        sha256 = sha256.lowercase()
    )

    companion object {
        const val DEFAULT_LUT_FILE_NAME = "lut_hald8.png"
    }
}

/**
 * Wrapper payload for `{ "packs": [...] }` catalog responses.
 */
@Serializable
data class RemoteFilterCatalog(val packs: List<RemoteFilterCatalogEntry>)

/**
 * Parses and validates `.tigrpack` manifests and OTA filter catalogs using `kotlinx.serialization`.
 */
class FilterManifestParser(private val json: Json = DEFAULT_JSON) {
    /** Decodes and validates a `.tigrpack` `manifest.json` string. */
    fun parseManifest(rawJson: String): FilterManifest {
        val manifest = json.decodeFromString(FilterManifest.serializer(), rawJson)
        validateManifest(manifest)
        return manifest.copy(sha256 = manifest.sha256.lowercase())
    }

    /** Serializes [manifest] into formatted JSON for local OTA storage. */
    fun encodeManifest(manifest: FilterManifest): String {
        validateManifest(manifest)
        return json.encodeToString(FilterManifest.serializer(), manifest)
    }

    /** Decodes and validates a remote OTA catalog JSON (supports `{ "packs": [...] }` or `[...]`). */
    fun parseCatalog(rawJson: String): List<RemoteFilterCatalogEntry> {
        val element = json.parseToJsonElement(rawJson)
        val entries =
            when (element) {
                is JsonArray ->
                    json.decodeFromString(
                        kotlinx.serialization.builtins.ListSerializer(
                            RemoteFilterCatalogEntry.serializer()
                        ),
                        rawJson
                    )

                is JsonObject ->
                    json.decodeFromString(RemoteFilterCatalog.serializer(), rawJson).packs

                else -> throw IllegalArgumentException("Catalog JSON must be an array or object")
            }
        entries.forEach { validateCatalogEntry(it) }
        return entries
    }

    /** Validates that [manifest] meets `.tigrpack` constraints and contains safe paths. */
    fun validateManifest(manifest: FilterManifest) {
        validatePackId(manifest.id)
        require(manifest.displayName.isNotBlank()) { "display_name must not be blank" }
        require(manifest.version >= MIN_PACK_VERSION) { "version must be >= $MIN_PACK_VERSION" }
        require(manifest.sceneTags.isNotEmpty() && manifest.sceneTags.all { it.isNotBlank() }) {
            "scene_tags must contain at least one non-blank tag"
        }
        validateParams(manifest.defaultParams)
        validateSafeRelativeFileName(manifest.lutFile)
        manifest.previewFile?.let { validateSafeRelativeFileName(it) }
        require(Sha256Verifier.isValidHexDigest(manifest.sha256)) {
            "sha256 must be a 64-character hex digest"
        }
    }

    private fun validateCatalogEntry(entry: RemoteFilterCatalogEntry) {
        validateManifest(entry.toManifest())
    }

    private fun validateParams(params: FilterParamsDto) {
        validateUnitRange("lut_intensity", params.lutIntensity)
        validateUnitRange("skin_protect", params.skinProtect)
        validateUnitRange("halation", params.halation)
        validateUnitRange("grain", params.grain)
        validateUnitRange("vignette", params.vignette)
    }

    private fun validateUnitRange(name: String, value: Float) {
        require(value.isFinite() && value in MIN_PARAM_VALUE..MAX_PARAM_VALUE) {
            "$name must be in [$MIN_PARAM_VALUE, $MAX_PARAM_VALUE], got $value"
        }
    }

    /** Ensures [packId] is a safe lowercase snake_case identifier without path traversal characters. */
    fun validatePackId(packId: String) {
        require(PACK_ID_REGEX.matches(packId)) {
            "Invalid pack id '$packId': must match ${PACK_ID_REGEX.pattern}"
        }
    }

    /** Ensures [fileName] is a single relative filename without directory separators. */
    fun validateSafeRelativeFileName(fileName: String) {
        require(fileName.isNotBlank()) { "Filename must not be blank" }
        require(!fileName.contains('/') && !fileName.contains('\\') && !fileName.contains("..")) {
            "Unsafe relative filename: $fileName"
        }
    }

    companion object {
        const val MIN_PACK_VERSION = 1
        const val MIN_PARAM_VALUE = 0f
        const val MAX_PARAM_VALUE = 1f
        val PACK_ID_REGEX = Regex("^[a-z0-9_]{1,64}$")

        val DEFAULT_JSON: Json =
            Json {
                ignoreUnknownKeys = true
                prettyPrint = true
            }
    }
}
