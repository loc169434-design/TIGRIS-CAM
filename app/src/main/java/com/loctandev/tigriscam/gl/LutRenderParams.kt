package com.loctandev.tigriscam.gl

/**
 * Parameters controlling the 5-step film-grade 3D-LUT GPU pipeline.
 *
 * Shared between live 60fps OpenGL ES 3.0 preview and full-resolution offscreen capture.
 */
data class LutRenderParams(
    val lutIntensity: Float = 1.0f,
    val skinProtect: Float = 0.0f,
    val halation: Float = 0.0f,
    val grain: Float = 0.0f,
    val vignette: Float = 0.0f
) {
    companion object {
        val IDENTITY = LutRenderParams(
            lutIntensity = 0.0f,
            skinProtect = 0.0f,
            halation = 0.0f,
            grain = 0.0f,
            vignette = 0.0f
        )
    }
}
