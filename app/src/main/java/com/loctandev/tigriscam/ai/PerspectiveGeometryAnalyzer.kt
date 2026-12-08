package com.loctandev.tigriscam.ai

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Dominant architectural / road perspective geometry detected in the live camera frame.
 */
enum class PerspectiveSide {
    NONE,
    LEFT_WALL,
    RIGHT_WALL,
    TUNNEL_CENTER
}

/**
 * Vanishing-point and converging leading-line estimate computed per frame for perspective posing.
 */
data class PerspectiveGeometry(
    val vanishingPointX: Float? = null,
    val vanishingPointY: Float? = null,
    val convergenceScore: Float = 0f,
    val dominantSide: PerspectiveSide = PerspectiveSide.NONE
) {
    val hasStrongPerspective: Boolean
        get() = vanishingPointX != null &&
            vanishingPointY != null &&
            convergenceScore >= STRONG_CONVERGENCE_THRESHOLD

    companion object {
        const val STRONG_CONVERGENCE_THRESHOLD = 0.30f
    }
}

/**
 * Fast `< 1.0ms` pure-JVM vanishing-point & leading-line analyzer on downsampled `72x72` luma.
 *
 * Detects 1-point perspective tunnels (corridors, alleys, tree-lined walkways, bridges) and
 * single-side receding walls/railings so TIGRIS CAM can auto-fill perspective poses and render
 * golden leading-line guides toward the real scene vanishing point.
 */
object PerspectiveGeometryAnalyzer {
    private const val GRID_SIZE = 72
    private const val VP_COLS = 9
    private const val VP_ROWS = 5
    private const val MIN_EDGE_MAG = 0.11f
    private const val LINE_DIST_TOLERANCE = 0.055f

    private val CANDIDATE_VP_X = FloatArray(VP_COLS) { i -> 0.22f + i * (0.56f / (VP_COLS - 1)) }
    private val CANDIDATE_VP_Y = FloatArray(VP_ROWS) { j -> 0.28f + j * (0.32f / (VP_ROWS - 1)) }

    fun analyzeArgb(argbPixels: IntArray, width: Int, height: Int): PerspectiveGeometry {
        if (width < 16 || height < 16 || argbPixels.size < width * height) {
            return PerspectiveGeometry()
        }

        val luma = FloatArray(GRID_SIZE * GRID_SIZE)
        for (gy in 0 until GRID_SIZE) {
            val sy = (gy * height / GRID_SIZE).coerceIn(0, height - 1)
            val rowOffset = sy * width
            for (gx in 0 until GRID_SIZE) {
                val sx = (gx * width / GRID_SIZE).coerceIn(0, width - 1)
                val px = argbPixels[rowOffset + sx]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                luma[gy * GRID_SIZE + gx] = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
            }
        }

        val leftVotes = FloatArray(VP_COLS * VP_ROWS)
        val rightVotes = FloatArray(VP_COLS * VP_ROWS)
        var totalDiagonalEnergy = 0f

        for (y in 2 until GRID_SIZE - 2) {
            val yn = (y + 0.5f) / GRID_SIZE
            for (x in 2 until GRID_SIZE - 2) {
                val idx = y * GRID_SIZE + x
                val gx = (
                    (luma[idx + 1 - GRID_SIZE] + 2f * luma[idx + 1] + luma[idx + 1 + GRID_SIZE]) -
                        (luma[idx - 1 - GRID_SIZE] + 2f * luma[idx - 1] + luma[idx - 1 + GRID_SIZE])
                    ) * 0.25f
                val gy = (
                    (
                        luma[idx - 1 + GRID_SIZE] + 2f * luma[idx + GRID_SIZE] +
                            luma[idx + 1 + GRID_SIZE]
                        ) -
                        (
                            luma[idx - 1 - GRID_SIZE] + 2f * luma[idx - GRID_SIZE] +
                                luma[idx + 1 - GRID_SIZE]
                            )
                    ) * 0.25f

                val absGx = abs(gx)
                val absGy = abs(gy)
                // Keep only genuinely diagonal perspective rays (~18 deg .. 72 deg)
                if (absGx < 0.28f * absGy || absGy < 0.28f * absGx) continue

                val mag = sqrt(gx * gx + gy * gy)
                if (mag < MIN_EDGE_MAG) continue

                totalDiagonalEnergy += mag
                val nx = gx / mag
                val ny = gy / mag
                val xn = (x + 0.5f) / GRID_SIZE

                for (r in 0 until VP_ROWS) {
                    val vy = CANDIDATE_VP_Y[r]
                    val dy = vy - yn
                    // Leading lines primarily converge from foreground/outer edges inward
                    if (abs(dy) < 0.06f) continue
                    for (c in 0 until VP_COLS) {
                        val vx = CANDIDATE_VP_X[c]
                        val dx = vx - xn
                        if (abs(dx) < 0.06f) continue
                        val perpDist = abs(nx * dx + ny * dy)
                        if (perpDist <= LINE_DIST_TOLERANCE) {
                            val weight = mag * (1f - perpDist / LINE_DIST_TOLERANCE)
                            val cell = r * VP_COLS + c
                            if (xn < vx) {
                                leftVotes[cell] += weight
                            } else {
                                rightVotes[cell] += weight
                            }
                        }
                    }
                }
            }
        }

        if (totalDiagonalEnergy < 6.0f) {
            return PerspectiveGeometry()
        }

        var bestCell = -1
        var bestScore = 0f
        for (cell in leftVotes.indices) {
            val l = leftVotes[cell]
            val r = rightVotes[cell]
            // Bonus when both left and right leading lines converge to the same vanishing point
            val bilateralBonus = 1.15f * min(l, r)
            val combined = l + r + bilateralBonus
            if (combined > bestScore) {
                bestScore = combined
                bestCell = cell
            }
        }

        if (bestCell < 0) return PerspectiveGeometry()

        val normScore = (bestScore / max(22.0f, totalDiagonalEnergy * 0.42f)).coerceIn(0f, 1f)
        if (normScore < 0.18f) {
            return PerspectiveGeometry(convergenceScore = normScore)
        }

        val bestRow = bestCell / VP_COLS
        val bestCol = bestCell % VP_COLS
        val vpX = CANDIDATE_VP_X[bestCol]
        val vpY = CANDIDATE_VP_Y[bestRow]
        val leftW = leftVotes[bestCell]
        val rightW = rightVotes[bestCell]

        val side = when {
            normScore < PerspectiveGeometry.STRONG_CONVERGENCE_THRESHOLD -> PerspectiveSide.NONE
            leftW > rightW * 1.55f -> PerspectiveSide.LEFT_WALL
            rightW > leftW * 1.55f -> PerspectiveSide.RIGHT_WALL
            else -> PerspectiveSide.TUNNEL_CENTER
        }

        return PerspectiveGeometry(
            vanishingPointX = vpX,
            vanishingPointY = vpY,
            convergenceScore = normScore,
            dominantSide = side
        )
    }
}
