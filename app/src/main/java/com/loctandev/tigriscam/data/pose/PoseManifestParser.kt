package com.loctandev.tigriscam.data.pose

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.Json

/**
 * Serializable manifest entry matching `assets/poses/poses.json`.
 */
@Serializable
internal data class PoseManifestEntry(
    val id: String,
    val category: String,
    @SerialName("shot_scale")
    val shotScale: String = PoseManifestParser.DEFAULT_SHOT_SCALE,
    @SerialName("display_name_vi")
    val displayNameVi: String,
    val asset: String
)

/**
 * Parses and validates `poses.json` manifests into [PoseTemplate] domain models.
 */
class PoseManifestParser(private val json: Json = DEFAULT_JSON) {
    /** Decodes and validates a `poses.json` array into ordered [PoseTemplate] items. */
    fun parseTemplates(rawJson: String): List<PoseTemplate> {
        val entries = json.decodeFromString(ListSerializer(PoseManifestEntry.serializer()), rawJson)
        val seenIds = HashSet<String>(entries.size)
        return entries.map { entry ->
            validateEntry(entry, seenIds)
            PoseTemplate(
                id = entry.id,
                category = parseCategory(entry.category),
                displayName = entry.displayNameVi.trim(),
                assetPath = "$POSES_ASSET_DIR/${entry.asset}",
                shotScale = validateShotScale(entry.shotScale)
            )
        }
    }

    private fun validateEntry(entry: PoseManifestEntry, seenIds: MutableSet<String>) {
        require(POSE_ID_REGEX.matches(entry.id)) {
            "Invalid pose id '${entry.id}': must match ${POSE_ID_REGEX.pattern}"
        }
        require(seenIds.add(entry.id)) {
            "Duplicate pose id '${entry.id}' in poses manifest"
        }
        require(entry.displayNameVi.isNotBlank()) {
            "display_name_vi must not be blank for pose '${entry.id}'"
        }
        validateShotScale(entry.shotScale)
        validateSafeRelativeFileName(entry.asset)
    }

    private fun parseCategory(rawCategory: String): PoseCategory =
        PoseCategory.entries.firstOrNull { it.name == rawCategory }
            ?: throw IllegalArgumentException("Unknown pose category: '$rawCategory'")

    private fun validateShotScale(rawShotScale: String): String {
        require(rawShotScale in ALLOWED_SHOT_SCALES) {
            "Unknown shot_scale: '$rawShotScale'"
        }
        return rawShotScale
    }

    private fun validateSafeRelativeFileName(fileName: String) {
        require(fileName.isNotBlank()) { "Asset filename must not be blank" }
        require(!fileName.contains('/') && !fileName.contains('\\') && !fileName.contains("..")) {
            "Unsafe relative asset filename: '$fileName'"
        }
    }

    companion object {
        const val POSES_ASSET_DIR = "poses"
        const val DEFAULT_SHOT_SCALE = "FULL_BODY"
        val ALLOWED_SHOT_SCALES = setOf("FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP")
        val POSE_ID_REGEX = Regex("^[a-z0-9_]{1,64}$")

        val DEFAULT_JSON: Json =
            Json {
                ignoreUnknownKeys = false
            }
    }
}
