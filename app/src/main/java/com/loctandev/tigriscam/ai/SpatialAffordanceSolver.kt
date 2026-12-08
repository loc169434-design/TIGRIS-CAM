package com.loctandev.tigriscam.ai

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Output of [SpatialAffordanceSolver] combining real object/prop boxes, obstacle avoidance,
 * geometric vertical props, and neural `7x7` spatial placement heatmap across 20 scenes & 56 poses.
 */
data class SpatialAffordanceSolution(
    val affordanceKind: AffordanceKind,
    val anchor: NormalizedAnchor,
    val rankedPoseIds: List<String>,
    val effectivePropCx: Float?,
    val obstacleCoverage: Float,
    val primaryPropLabel: String?
)

/**
 * High-sensitivity spatial composition solver for `TigrisDirector 3.0`:
 * 1. Recognizes cafe tables & drinkware (`dining table`, `cup`, `wine glass`, `bowl`, `bottle`),
 *    bookstore/study props (`book`, `laptop`), chairs/benches, vertical poles/trees/doorframes,
 *    floral planters (`potted plant`, `vase`), and single hero vehicles (`motorcycle`, `bicycle`, `car`).
 * 2. Distinguishes 1 parked hero scooter/car (`VEHICLE_SIDE` pose docking) from multi-vehicle
 *    traffic clutter (`CLUTTER_RESCUE` `2x` telephoto portrait).
 * 3. Decodes the `7x7` neural `anchorHeatmap` while avoiding vehicle obstacles.
 */
object SpatialAffordanceSolver {
    private const val SAFE_MIN_CX = 0.26f
    private const val SAFE_MAX_CX = 0.74f
    private const val SAFE_MIN_CY = 0.42f
    private const val SAFE_MAX_CY = 0.58f
    private const val SAFE_MIN_H = 0.38f
    private const val SAFE_MAX_H = 0.64f
    private const val HEATMAP_GRID = 7
    private const val PROP_LEAN_OFFSET_CX = 0.13f
    private const val SUBJECT_HALF_WIDTH = 0.11f
    private const val OBSTACLE_RESCUE_COVERAGE = 0.46f

    private val TABLE_CATEGORIES = setOf("dining table")
    private val DRINKWARE_CATEGORIES = setOf("cup", "wine glass", "bowl", "bottle", "cake")
    private val BOOK_WORKSPACE_CATEGORIES = setOf("book", "laptop", "keyboard")
    private val SEAT_CATEGORIES = setOf("bench", "chair", "couch")
    private val FLORAL_CATEGORIES = setOf("potted plant", "vase")
    private val VERTICAL_OBJECT_CATEGORIES = setOf(
        "potted plant",
        "stop sign",
        "traffic light",
        "fire hydrant",
        "parking meter"
    )
    private val VEHICLE_CATEGORIES = setOf(
        "motorcycle",
        "bicycle",
        "car"
    )
    private val OBSTACLE_CATEGORIES = setOf(
        "motorcycle",
        "bicycle",
        "car",
        "bus",
        "truck",
        "suitcase"
    )

    fun solve(
        detectedObjects: List<DetectedSceneObject>,
        verticalProp: VerticalPropDetection,
        neuralAnchor: NormalizedAnchor,
        anchorHeatmap49: FloatArray?,
        neuralTopPoseIds: List<String>,
        topSceneId: String,
        topSceneScore: Float,
        subjectGroupCode: Int,
        zoomRatio: Float
    ): SpatialAffordanceSolution {
        val obstacles = detectedObjects.filter {
            it.category in OBSTACLE_CATEGORIES && it.score >= 0.26f && it.area >= 0.014f
        }
        val obstacleCoverage = computeHorizontalCoverage(obstacles)

        val tables = detectedObjects
            .filter { it.category in TABLE_CATEGORIES && it.score >= 0.26f && it.area >= 0.022f }
            .sortedByDescending { it.area * it.score }
        val drinkware = detectedObjects
            .filter { it.category in DRINKWARE_CATEGORIES && it.score >= 0.25f }
            .sortedByDescending { it.score }
        val workspaceProps = detectedObjects
            .filter { it.category in BOOK_WORKSPACE_CATEGORIES && it.score >= 0.25f }
            .sortedByDescending { it.area * it.score }
        val seats = detectedObjects
            .filter { it.category in SEAT_CATEGORIES && it.score >= 0.26f && it.area >= 0.018f }
            .filter { seat -> !isOccludedByObstacles(seat.centerX, obstacles) }
            .sortedByDescending { it.area * it.score }
        val verticalObjects = detectedObjects
            .filter {
                it.category in VERTICAL_OBJECT_CATEGORIES &&
                    it.score >= 0.26f &&
                    it.height >= 0.24f
            }
            .sortedByDescending { it.height * it.score }
        val floralObjects = detectedObjects
            .filter {
                it.category in FLORAL_CATEGORIES &&
                    it.score >= 0.25f &&
                    it.height < 0.42f
            }
            .sortedByDescending { it.area * it.score }
        val heroVehicles = detectedObjects
            .filter {
                it.category in VEHICLE_CATEGORIES &&
                    it.score >= 0.30f &&
                    it.area in 0.045f..0.40f
            }
            .sortedByDescending { it.area * it.score }

        val hasVerticalStructure =
            verticalObjects.isNotEmpty() ||
                verticalProp.isDetected ||
                topSceneId in setOf("tree_pole_pillar", "doorway_shopfront")
        val resolvedPropCx: Float? =
            verticalObjects.firstOrNull()?.centerX
                ?: verticalProp.propCx
                ?: verticalProp.candidateCx
                ?: if (topSceneId in setOf("tree_pole_pillar", "doorway_shopfront")) {
                    neuralAnchor.cx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
                } else {
                    null
                }
        val resolvedVerticalLabel: String? = when {
            verticalObjects.isNotEmpty() -> verticalObjects.first().category
            topSceneId == "doorway_shopfront" -> "doorframe"
            verticalProp.isDetected || topSceneId == "tree_pole_pillar" -> "tree_or_pole"
            else -> null
        }

        // 1. Heavy multi-vehicle clutter or unknown cluttered corner -> 2x Clutter Rescue
        // Never hijack a detected utility pole / tree trunk / hero vehicle into clutter rescue!
        val isUnknownCluttered =
            topSceneScore < 0.28f &&
                verticalProp.clutterScore >= 0.18f &&
                !hasVerticalStructure &&
                heroVehicles.isEmpty() &&
                seats.isEmpty() &&
                tables.isEmpty() &&
                drinkware.isEmpty()
        if (zoomRatio < 1.55f &&
            (obstacleCoverage >= OBSTACLE_RESCUE_COVERAGE || isUnknownCluttered)
        ) {
            val preferredPeakCx =
                decodeCleanHeatmapPeakCx(anchorHeatmap49, obstacles) ?: neuralAnchor.cx
            val cleanCx = findCleanestHorizontalSpot(
                preferredCx = preferredPeakCx,
                obstacles = obstacles
            )
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.CLUTTER_RESCUE,
                anchor = NormalizedAnchor(cx = cleanCx, cy = 0.50f, h = 0.56f),
                rankedPoseIds = mergePoses(
                    priority = posesForAffordance(
                        kind = AffordanceKind.CLUTTER_RESCUE,
                        subjectGroupCode = subjectGroupCode,
                        zoomRatio = zoomRatio,
                        topSceneId = topSceneId
                    ),
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = null,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = obstacles.firstOrNull()?.category ?: "clutter"
            )
        }

        // 2. Book / laptop / study workspace -> reading & bookstore poses
        val topBookProp = workspaceProps.firstOrNull()
        if (topBookProp != null || topSceneId == "bookstore_workspace") {
            val dockedCx = (topBookProp?.centerX ?: neuralAnchor.cx)
                .coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.BOOK_WORKSPACE,
                anchor = NormalizedAnchor(
                    cx = dockedCx,
                    cy = 0.50f,
                    h = neuralAnchor.h.coerceIn(0.48f, 0.60f)
                ),
                rankedPoseIds = mergePoses(
                    priority = posesForAffordance(
                        AffordanceKind.BOOK_WORKSPACE,
                        subjectGroupCode,
                        zoomRatio,
                        topSceneId
                    ),
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = null,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = topBookProp?.category ?: "book"
            )
        }

        // 3. Cafe table or coffee cup / wine glass -> dock torso above table/cup
        val topTable = tables.firstOrNull { !isOccludedByObstacles(it.centerX, obstacles) }
        val topDrink = drinkware.firstOrNull { !isOccludedByObstacles(it.centerX, obstacles) }
        if (topTable != null || topDrink != null) {
            val refCx = topTable?.centerX ?: topDrink?.centerX ?: neuralAnchor.cx
            val dockedCx = refCx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            val dockedCy = if (topTable != null) {
                (topTable.top - 0.04f).coerceIn(SAFE_MIN_CY, SAFE_MAX_CY)
            } else {
                0.50f
            }
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.TABLE_INTERACT,
                anchor = NormalizedAnchor(
                    cx = dockedCx,
                    cy = dockedCy,
                    h = neuralAnchor.h.coerceIn(0.48f, 0.60f)
                ),
                rankedPoseIds = mergePoses(
                    priority = posesForAffordance(
                        AffordanceKind.TABLE_INTERACT,
                        subjectGroupCode,
                        zoomRatio,
                        topSceneId
                    ),
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = null,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = topTable?.category ?: topDrink?.category
            )
        }

        // 4. Clean bench / chair / couch -> dock sitting pose onto seat box
        val topSeat = seats.firstOrNull()
        if (topSeat != null && zoomRatio <= 2.10f) {
            val dockedCx = topSeat.centerX.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            val dockedCy = (topSeat.centerY - 0.06f).coerceIn(SAFE_MIN_CY, SAFE_MAX_CY)
            val scaledH = (topSeat.height * 1.45f).coerceIn(0.48f, SAFE_MAX_H)
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.SIT_PROP,
                anchor = NormalizedAnchor(cx = dockedCx, cy = dockedCy, h = scaledH),
                rankedPoseIds = mergePoses(
                    priority = posesForAffordance(
                        AffordanceKind.SIT_PROP,
                        subjectGroupCode,
                        zoomRatio,
                        topSceneId
                    ),
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = null,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = topSeat.category
            )
        }

        // 5. Vertical pole / tree trunk / street sign / doorway frame -> dock on obstacle-free side
        if (resolvedPropCx != null && hasVerticalStructure && zoomRatio <= 2.10f) {
            val dockedCx = chooseCleanSideOfVerticalProp(resolvedPropCx, obstacles)
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.VERTICAL_LEAN,
                anchor = NormalizedAnchor(
                    cx = dockedCx,
                    cy = neuralAnchor.cy.coerceIn(0.48f, SAFE_MAX_CY),
                    h = max(0.54f, neuralAnchor.h).coerceIn(SAFE_MIN_H, SAFE_MAX_H)
                ),
                rankedPoseIds = mergePoses(
                    priority = posesForAffordance(
                        AffordanceKind.VERTICAL_LEAN,
                        subjectGroupCode,
                        zoomRatio,
                        topSceneId
                    ),
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = resolvedPropCx,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = resolvedVerticalLabel
            )
        }

        // 6. Low floral bush / potted flowers -> crouch or floral closeup pose
        val topFloral = floralObjects.firstOrNull()
        if (topFloral != null || topSceneId == "garden_flowers") {
            val floralCx = if (topFloral != null) {
                chooseCleanSideOfVerticalProp(topFloral.centerX, obstacles)
            } else {
                neuralAnchor.cx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            }
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.FLORAL_GARDEN,
                anchor = NormalizedAnchor(
                    cx = floralCx,
                    cy = 0.53f,
                    h = neuralAnchor.h.coerceIn(0.50f, 0.62f)
                ),
                rankedPoseIds = mergePoses(
                    priority = posesForAffordance(
                        AffordanceKind.FLORAL_GARDEN,
                        subjectGroupCode,
                        zoomRatio,
                        topSceneId
                    ),
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = topFloral?.centerX,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = topFloral?.category ?: "flowers"
            )
        }

        // 7. Single parked hero scooter / motorbike / car -> dock street-vehicle pose beside it!
        val heroVehicle = heroVehicles.firstOrNull()
        if (zoomRatio <= 2.10f &&
            (
                (obstacles.size == 1 && heroVehicle != null && obstacleCoverage < 0.44f) ||
                    topSceneId == "vehicle_motorbike_side"
                )
        ) {
            val vCx = heroVehicle?.centerX ?: 0.50f
            val dockedCx = if (vCx <= 0.50f) {
                (vCx + 0.14f).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            } else {
                (vCx - 0.14f).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            }
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.VEHICLE_SIDE,
                anchor = NormalizedAnchor(cx = dockedCx, cy = 0.53f, h = 0.58f),
                rankedPoseIds = mergePoses(
                    priority = posesForAffordance(
                        AffordanceKind.VEHICLE_SIDE,
                        subjectGroupCode,
                        zoomRatio,
                        topSceneId
                    ),
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = vCx,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = heroVehicle?.category ?: "motorcycle"
            )
        }

        // 8. Open / free-standing scene: use 7x7 heatmap peak + obstacle avoidance
        val heatmapAnchor = decodeCleanHeatmapAnchor(anchorHeatmap49, obstacles, neuralAnchor)
        val safeCx = findCleanestHorizontalSpot(heatmapAnchor.cx, obstacles)
        return SpatialAffordanceSolution(
            affordanceKind = AffordanceKind.FREE_STANDING,
            anchor = heatmapAnchor.copy(
                cx = safeCx,
                cy = heatmapAnchor.cy.coerceIn(SAFE_MIN_CY, SAFE_MAX_CY),
                h = heatmapAnchor.h.coerceIn(SAFE_MIN_H, SAFE_MAX_H)
            ),
            rankedPoseIds = neuralTopPoseIds,
            effectivePropCx = null,
            obstacleCoverage = obstacleCoverage,
            primaryPropLabel = null
        )
    }

    internal fun computeHorizontalCoverage(boxes: List<DetectedSceneObject>): Float {
        if (boxes.isEmpty()) return 0f
        val bins = BooleanArray(50)
        for (box in boxes) {
            val i0 = (box.left * 50f).toInt().coerceIn(0, 49)
            val i1 = (box.right * 50f).toInt().coerceIn(i0, 49)
            for (i in i0..i1) {
                bins[i] = true
            }
        }
        return bins.count { it }.toFloat() / 50f
    }

    internal fun isOccludedByObstacles(
        candidateCx: Float,
        obstacles: List<DetectedSceneObject>
    ): Boolean {
        if (obstacles.isEmpty()) return false
        val left = candidateCx - SUBJECT_HALF_WIDTH
        val right = candidateCx + SUBJECT_HALF_WIDTH
        val width = (right - left).coerceAtLeast(1e-4f)
        for (obs in obstacles) {
            val overlap = (min(right, obs.right) - max(left, obs.left)).coerceAtLeast(0f)
            if (overlap / width >= 0.25f) {
                return true
            }
        }
        return false
    }

    private fun chooseCleanSideOfVerticalProp(
        propCx: Float,
        obstacles: List<DetectedSceneObject>
    ): Float {
        val rightSide = (propCx + PROP_LEAN_OFFSET_CX).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val leftSide = (propCx - PROP_LEAN_OFFSET_CX).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val rightBlocked = isOccludedByObstacles(rightSide, obstacles)
        val leftBlocked = isOccludedByObstacles(leftSide, obstacles)

        return when {
            !rightBlocked && leftBlocked -> rightSide
            !leftBlocked && rightBlocked -> leftSide
            propCx <= 0.50f -> rightSide
            else -> leftSide
        }
    }

    internal fun findCleanestHorizontalSpot(
        preferredCx: Float,
        obstacles: List<DetectedSceneObject>
    ): Float {
        val clamped = preferredCx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        if (!isOccludedByObstacles(clamped, obstacles)) {
            return clamped
        }
        val candidates = listOf(0.34f, 0.66f, 0.30f, 0.70f, 0.50f, 0.42f, 0.58f)
            .sortedBy { abs(it - clamped) }
        for (cand in candidates) {
            if (!isOccludedByObstacles(cand, obstacles)) {
                return cand
            }
        }
        return candidates.minByOrNull { cand ->
            obstacles.sumOf { obs ->
                val overlap =
                    (
                        min(cand + SUBJECT_HALF_WIDTH, obs.right) -
                            max(cand - SUBJECT_HALF_WIDTH, obs.left)
                        )
                        .coerceAtLeast(0f)
                overlap.toDouble()
            }
        } ?: clamped
    }

    private fun decodeCleanHeatmapPeakCx(
        heatmap49: FloatArray?,
        obstacles: List<DetectedSceneObject>
    ): Float? = decodeCleanHeatmapAnchor(heatmap49, obstacles, NormalizedAnchor()).cx.takeIf {
        heatmap49 != null && heatmap49.size == HEATMAP_GRID * HEATMAP_GRID
    }

    internal fun decodeCleanHeatmapAnchor(
        heatmap49: FloatArray?,
        obstacles: List<DetectedSceneObject>,
        fallback: NormalizedAnchor
    ): NormalizedAnchor {
        if (heatmap49 == null || heatmap49.size != HEATMAP_GRID * HEATMAP_GRID) {
            return fallback
        }
        var bestScore = Float.NEGATIVE_INFINITY
        var bestRow = -1
        var bestCol = -1
        for (r in 0 until HEATMAP_GRID) {
            for (c in 0 until HEATMAP_GRID) {
                val cellCx = (c + 0.5f) / HEATMAP_GRID.toFloat()
                if (cellCx < 0.18f || cellCx > 0.82f) continue
                val penalty = if (isOccludedByObstacles(cellCx, obstacles)) 2.5f else 0f
                val score = heatmap49[r * HEATMAP_GRID + c] - penalty
                if (score > bestScore) {
                    bestScore = score
                    bestRow = r
                    bestCol = c
                }
            }
        }
        if (bestRow < 0 || bestCol < 0) return fallback

        var sumW = 0f
        var sumX = 0f
        var sumY = 0f
        val peakVal = heatmap49[bestRow * HEATMAP_GRID + bestCol]
        for (dr in -1..1) {
            for (dc in -1..1) {
                val nr = bestRow + dr
                val nc = bestCol + dc
                if (nr !in 0 until HEATMAP_GRID || nc !in 0 until HEATMAP_GRID) continue
                val rawLogit = heatmap49[nr * HEATMAP_GRID + nc]
                val w = exp((rawLogit - peakVal).coerceIn(-10f, 0f).toDouble()).toFloat()
                sumW += w
                sumX += w * ((nc + 0.5f) / HEATMAP_GRID.toFloat())
                sumY += w * ((nr + 0.5f) / HEATMAP_GRID.toFloat())
            }
        }
        if (sumW <= 1e-6f) return fallback
        return NormalizedAnchor(
            cx = (sumX / sumW).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX),
            cy = (sumY / sumW).coerceIn(SAFE_MIN_CY, SAFE_MAX_CY),
            h = fallback.h
        )
    }

    private fun posesForAffordance(
        kind: AffordanceKind,
        subjectGroupCode: Int,
        zoomRatio: Float,
        topSceneId: String
    ): List<String> = when (kind) {
        AffordanceKind.BOOK_WORKSPACE -> when (subjectGroupCode) {
            1 -> listOf("him_bookstore_browse", "him_cafe_hold_cup", "him_cafe_lean_forward")
            2 -> listOf("duo_halfbody_embrace", "duo_bench_sit_chat")
            3 -> listOf("crew_table_toast")
            else -> listOf("her_reading_book_cafe", "her_window_daydream", "her_cafe_hold_cup")
        }

        AffordanceKind.TABLE_INTERACT -> when (subjectGroupCode) {
            1 -> listOf("him_cafe_lean_forward", "him_cafe_hold_cup", "him_bookstore_browse")
            2 -> listOf("duo_halfbody_embrace", "duo_portrait_cheek")
            3 -> listOf("crew_table_toast", "crew_four_v_formation")
            else -> listOf("her_cafe_chin_rest", "her_cafe_hold_cup", "her_window_daydream")
        }

        AffordanceKind.SIT_PROP -> when (subjectGroupCode) {
            1 -> listOf("him_sitting_steps", "him_stairs_elbow_knee", "him_cafe_lean_forward")
            2 -> listOf("duo_bench_sit_chat", "duo_halfbody_embrace")
            3 -> listOf("crew_table_toast", "crew_four_v_formation")
            else -> listOf("her_sitting_ledge", "her_bench_side_stretch", "her_stairs_sit_knees")
        }

        AffordanceKind.VERTICAL_LEAN -> {
            val isDoorway = topSceneId == "doorway_shopfront"
            when (subjectGroupCode) {
                1 -> if (isDoorway) {
                    listOf("him_doorway_frame_lean", "him_tree_pole_lean", "him_wall_depth_lean")
                } else {
                    listOf("him_tree_pole_lean", "him_doorway_frame_lean", "him_wall_depth_lean")
                }

                2 -> listOf("duo_lean_shoulder", "duo_back_to_back_cool")

                3 -> listOf("crew_four_v_formation", "crew_three_standing")

                else -> if (isDoorway) {
                    listOf("her_doorway_peek_lean", "her_wall_cross_legs", "her_tree_pole_lean")
                } else {
                    listOf("her_tree_pole_lean", "her_doorway_peek_lean", "her_wall_cross_legs")
                }
            }
        }

        AffordanceKind.FLORAL_GARDEN -> when (subjectGroupCode) {
            1 -> listOf("him_street_crouch_cool", "him_portrait_three_quarter")

            2 -> listOf("duo_bench_sit_chat", "duo_portrait_cheek")

            3 -> listOf("crew_four_v_formation")

            else -> if (zoomRatio >= 1.45f) {
                listOf("her_flower_smell_closeup", "her_beach_hat_breeze")
            } else {
                listOf(
                    "her_flower_crouch_touch",
                    "her_beach_hat_breeze",
                    "her_flower_smell_closeup"
                )
            }
        }

        AffordanceKind.VEHICLE_SIDE -> when (subjectGroupCode) {
            1 -> listOf(
                "him_motorbike_sit_cool",
                "him_street_crouch_cool",
                "him_jacket_over_shoulder"
            )

            2 -> listOf("duo_back_to_back_cool", "duo_lean_shoulder")

            3 -> listOf("crew_four_v_formation", "crew_three_standing")

            else -> listOf("her_motorbike_hip_lean", "her_street_bag_ootd", "her_standing_hip")
        }

        AffordanceKind.CLUTTER_RESCUE -> when (subjectGroupCode) {
            1 -> listOf("him_portrait_three_quarter", "him_arms_crossed_wall")

            2 -> listOf("duo_portrait_cheek", "duo_back_to_back_cool")

            3 -> listOf("crew_table_toast")

            else -> listOf(
                "her_portrait_side_glow",
                "her_portrait_hand_hair",
                "her_flower_smell_closeup"
            )
        }

        AffordanceKind.FREE_STANDING -> if (zoomRatio >= 1.6f) {
            when (subjectGroupCode) {
                1 -> listOf("him_portrait_three_quarter", "him_arms_crossed_wall")

                2 -> listOf("duo_portrait_cheek", "duo_back_to_back_cool")

                else -> listOf(
                    "her_portrait_side_glow",
                    "her_portrait_hand_hair",
                    "her_flower_smell_closeup"
                )
            }
        } else {
            emptyList()
        }
    }

    private fun mergePoses(priority: List<String>, fallback: List<String>): List<String> {
        if (priority.isEmpty()) return fallback
        val merged = buildList {
            for (id in priority) {
                if (id !in this) add(id)
            }
            for (id in fallback) {
                if (id !in this) add(id)
            }
        }
        return merged.take(min(3, merged.size))
    }
}
