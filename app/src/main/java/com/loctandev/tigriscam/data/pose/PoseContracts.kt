package com.loctandev.tigriscam.data.pose

import androidx.compose.ui.graphics.ImageBitmap
import kotlinx.coroutines.flow.StateFlow

/**
 * Subject grouping for pose guide outlines.
 */
enum class PoseCategory {
    HER,
    HIM,
    DUO,
    CREW
}

/**
 * Metadata describing a bundled pose outline template.
 */
data class PoseTemplate(
    val id: String,
    val category: PoseCategory,
    val displayName: String,
    val assetPath: String,
    val shotScale: String = "FULL_BODY"
)

/**
 * Provides pose outline templates and caches decoded transparent-background outlines.
 */
interface PoseTemplateRepository {
    val templates: StateFlow<List<PoseTemplate>>

    /** Loads and caches the white-on-transparent outline [ImageBitmap] for [poseId]. */
    suspend fun loadOutline(poseId: String): ImageBitmap
}
