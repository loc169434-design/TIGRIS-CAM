package com.loctandev.tigriscam.data.filter

import android.graphics.Bitmap
import kotlinx.coroutines.flow.StateFlow

/**
 * Default shader tuning parameters bundled with a filter pack.
 */
data class FilterParams(
    val lutIntensity: Float,
    val skinProtect: Float,
    val halation: Float,
    val grain: Float,
    val vignette: Float
)

/**
 * Metadata for an available 3D-LUT film filter pack.
 */
data class FilterPack(
    val id: String,
    val displayName: String,
    val sceneTags: List<String>,
    val defaultParams: FilterParams
)

/**
 * Repository exposing available bundled and OTA filter packs and verified Hald8 LUT bitmaps.
 */
interface FilterRepository {
    val packs: StateFlow<List<FilterPack>>

    /** Loads the verified 512x512 ARGB_8888 Hald level 8 LUT bitmap for [packId]. */
    suspend fun loadHaldLut(packId: String): Bitmap

    /** Fetches remote OTA packs and merges newly activated packs into [packs]. */
    suspend fun refreshRemoteFilters(): Result<List<FilterPack>> = Result.success(packs.value)
}
