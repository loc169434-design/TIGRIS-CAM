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
 *    floral planters (`potted plant`, `vase`), and single hero vehicles (`motorcycle`,
 *    `bicycle`, `car`).
 * 2. Distinguishes 1 parked hero scooter/car (`VEHICLE_SIDE` pose docking) from multi-vehicle
 *    traffic clutter (`CLUTTER_RESCUE` `2x` telephoto portrait).
 * 3. Decodes the `7x7` neural `anchorHeatmap` while avoiding vehicle obstacles.
 */
object SpatialAffordanceSolver {
    private const val SAFE_MIN_CX = 0.16f
    private const val SAFE_MAX_CX = 0.84f
    private const val SAFE_MIN_CY = 0.14f
    private const val SAFE_MAX_CY = 0.88f
    private const val SAFE_MIN_H = 0.12f
    private const val SAFE_MAX_H = 0.94f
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
    private val PROP_DEPENDENT_POSE_IDS = setOf(
        "her_tree_pole_lean",
        "him_tree_pole_lean",
        "her_doorway_peek_lean",
        "him_doorway_frame_lean",
        "her_motorbike_hip_lean",
        "him_motorbike_sit_cool",
        "her_sitting_ledge",
        "her_bench_side_stretch",
        "duo_bench_sit_chat",
        "him_sitting_steps",
        "her_cafe_chair_table_sit",
        "her_car_hood_casual_lean",
        "her_car_window_portrait",
        "her_bicycle_basket_stand",
        "her_cafe_chin_rest",
        "her_cafe_hold_cup",
        "him_cafe_hold_cup",
        "him_cafe_lean_forward",
        "her_reading_book_cafe",
        "him_bookstore_browse",
        "him_car_hood_casual_lean",
        "him_car_window_portrait",
        "him_cafe_chair_table_sit",
        "him_sidewalk_stool_coffee",
        "her_sidewalk_stool_coffee",
        "her_tree_trunk_peek",
        "duo_car_side_lean",
        "duo_cafe_table_chat",
        "her_scooter_side_stand_far",
        "him_scooter_lean_casual",
        "her_aodai_wooden_chair_tea",
        "her_holiday_cafe_warm_cup",
        "crew_holiday_party_toast",
        "crew_cafe_patio_gather"
    )

    private fun isLowSidewalkStoolBox(seat: DetectedSceneObject?): Boolean = seat != null &&
        seat.category == "chair" &&
        seat.height <= 0.23f &&
        seat.top >= 0.46f &&
        (seat.height / seat.width.coerceAtLeast(0.03f)) <= 1.28f

    fun solve(
        detectedObjects: List<DetectedSceneObject>,
        verticalProp: VerticalPropDetection,
        neuralAnchor: NormalizedAnchor,
        anchorHeatmap49: FloatArray?,
        neuralTopPoseIds: List<String>,
        topSceneId: String,
        topSceneScore: Float,
        subjectGroupCode: Int,
        zoomRatio: Float,
        poseLandmarks: List<List<PoseLandmarkPoint>> = emptyList(),
        neuralAffordanceKind: AffordanceKind? = null,
        neuralContactXy: Pair<Float, Float>? = null,
        seatFacesLeft: Boolean? = null,
        primaryReferenceKind: ReferenceAnchorKind? = null,
        hasStrongRecedingAlley: Boolean = false,
        argbPixels: IntArray? = null,
        frameWidth: Int = 0,
        frameHeight: Int = 0
    ): SpatialAffordanceSolution {
        val effectiveObjects = if (
            argbPixels != null &&
            frameWidth >= 32 &&
            frameHeight >= 32 &&
            argbPixels.size >= frameWidth * frameHeight
        ) {
            ObjectContactDocker.upgradeMislabeledScooterDetections(
                argbPixels = argbPixels,
                width = frameWidth,
                height = frameHeight,
                detectedObjects = detectedObjects
            )
        } else {
            detectedObjects
        }
        val resolvedSeatFacesLeft = seatFacesLeft ?: if (
            argbPixels != null &&
            frameWidth >= 32 &&
            frameHeight >= 32 &&
            argbPixels.size >= frameWidth * frameHeight
        ) {
            ObjectContactDocker.inferSeatFacesLeft(
                argbPixels = argbPixels,
                width = frameWidth,
                height = frameHeight,
                detectedObjects = effectiveObjects
            )
        } else {
            null
        }
        val observedPerson = measureObservedPersonScale(effectiveObjects, poseLandmarks)
        val neuralBodyH = neuralAnchor.h.coerceIn(SAFE_MIN_H, 0.93f)
        val neuralFootY = (neuralAnchor.cy + 0.5f * neuralBodyH).coerceIn(0.60f, 0.985f)
        val obstacles = effectiveObjects.filter {
            it.category in OBSTACLE_CATEGORIES &&
                !(topSceneId == "mountain_scenic_view" && it.score < 0.75f) &&
                it.score >= 0.26f &&
                it.area >= 0.014f
        }
        val obstacleCoverage = computeHorizontalCoverage(obstacles)

        val tables = effectiveObjects
            .filter {
                it.category in TABLE_CATEGORIES &&
                    it.score >= 0.26f &&
                    it.area >= 0.022f &&
                    (!verticalProp.hasForegroundDoorwayPortal || it.area >= 0.10f)
            }
            .sortedByDescending { it.area * it.score }
        val drinkware = effectiveObjects
            .filter {
                it.category in DRINKWARE_CATEGORIES &&
                    it.score >= 0.25f &&
                    (!verticalProp.hasForegroundDoorwayPortal || it.area >= 0.03f)
            }
            .sortedByDescending { it.score }
        val workspaceProps = effectiveObjects
            .filter { it.category in BOOK_WORKSPACE_CATEGORIES && it.score >= 0.38f }
            .sortedByDescending { it.area * it.score }
        val minVehScore = if (zoomRatio >= 1.18f) 0.18f else 0.30f
        val heroVehicles = effectiveObjects
            .filter {
                it.category in VEHICLE_CATEGORIES &&
                    !(topSceneId == "mountain_scenic_view" && it.score < 0.75f) &&
                    it.score >= minVehScore &&
                    (
                        it.area in 0.045f..1.00f ||
                            (
                                it.category in setOf("motorcycle", "bicycle") &&
                                    it.score >= 0.28f &&
                                    it.area >= 0.014f
                                )
                        )
            }
            .sortedByDescending { it.area * it.score }
        val dominantMinScore = if (zoomRatio >= 1.18f) 0.18f else 0.34f
        val dominantHeroVehicle =
            heroVehicles.firstOrNull {
                (it.score >= dominantMinScore && it.area >= 0.055f) ||
                    (
                        it.category in setOf("motorcycle", "bicycle") &&
                            it.score >= 0.30f &&
                            it.area >= 0.014f
                        )
            }
        val distinctLargeVehicleCount = countDistinctHorizontalClusters(
            obstacles.filter { it.area >= 0.055f }
        )
        val isReferenceCar = primaryReferenceKind == ReferenceAnchorKind.CAR_VEHICLE
        // A single parked vintage sedan/scooter/bicycle is NEVER multi-vehicle traffic clutter,
        // even when a side-profile car spans 90-100% of a vertical smartphone screen!
        val hasSingleHeroVehicle =
            (
                dominantHeroVehicle != null &&
                    distinctLargeVehicleCount <= 1 &&
                    (
                        dominantHeroVehicle.category == "car" ||
                            obstacleCoverage <= 0.72f
                        )
                ) ||
                (isReferenceCar && distinctLargeVehicleCount <= 1)
        val seats = effectiveObjects
            .filter {
                it.category in SEAT_CATEGORIES &&
                    it.score >= 0.32f &&
                    (it.bottom >= 0.54f || it.score >= 0.46f) &&
                    it.area >= 0.018f &&
                    (!verticalProp.hasForegroundDoorwayPortal || it.area >= 0.12f)
            }
            .filter { seat ->
                // Ignore wide railings or false chair/bench detections on a scooter/motorbike saddle!
                val overlapsHeroVehicle = heroVehicles.any { veh ->
                    abs(seat.centerX - veh.centerX) < 0.26f &&
                        abs(seat.centerY - veh.centerY) < 0.28f &&
                        veh.area >= seat.area * 0.75f
                }
                seat.width < 0.84f &&
                    !overlapsHeroVehicle &&
                    !isOccludedByObstacles(seat.centerX, obstacles)
            }
            .sortedByDescending { it.area * it.score }
        val verticalObjects = effectiveObjects
            .filter {
                it.category in VERTICAL_OBJECT_CATEGORIES &&
                    it.score >= 0.26f &&
                    it.height >= 0.24f &&
                    !(
                        it.category == "fire hydrant" &&
                            it.score < 0.65f &&
                            verticalProp.isDetected &&
                            abs(it.centerX - (verticalProp.propCx ?: 0.5f)) <= 0.16f
                        )
            }
            .sortedByDescending { it.height * it.score }
        val floralObjects = effectiveObjects
            .filter {
                it.category in FLORAL_CATEGORIES &&
                    it.score >= 0.25f &&
                    it.height < 0.42f
            }
            .sortedByDescending { it.area * it.score }
        val hasPixelFloralCanopy = run {
            if (argbPixels == null ||
                frameWidth < 32 ||
                frameHeight < 32 ||
                argbPixels.size < frameWidth * frameHeight
            ) {
                false
            } else {
                var petalHits = 0
                var foliageHits = 0
                var sampled = 0
                val inv255 = 1f / 255f
                val maxY = (frameHeight * 0.75f).toInt().coerceAtLeast(8)
                for (y in 2 until maxY step 3) {
                    val row = y * frameWidth
                    for (x in 2 until frameWidth - 2 step 3) {
                        val px = argbPixels[row + x]
                        val r = ((px ushr 16) and 0xFF) * inv255
                        val g = ((px ushr 8) and 0xFF) * inv255
                        val b = (px and 0xFF) * inv255
                        val mx = max(r, max(g, b))
                        val mn = min(r, min(g, b))
                        val s = if (mx > 1e-4f) (mx - mn) / mx else 0f
                        if ((r >= 0.40f && s >= 0.30f && (r - g) >= 0.11f) ||
                            (b >= 0.40f && s >= 0.28f && b > g * 1.06f && r >= 0.22f)
                        ) {
                            petalHits++
                        } else if (g >= 0.20f && s >= 0.20f && g > r * 1.05f && g > b * 1.08f) {
                            foliageHits++
                        }
                        sampled++
                    }
                }
                sampled > 0 &&
                    (petalHits.toFloat() / sampled) >= 0.045f &&
                    (foliageHits.toFloat() / sampled) >= 0.14f
            }
        }
        val hasFloralBush =
            floralObjects.isNotEmpty() || verticalProp.hasFloralCluster || hasPixelFloralCanopy

        // Festive Noel Christmas Tree vs Vietnamese Tet Mai/Dao/Lantern vs Night Fairy-Light cues
        var isNoelXmasScene =
            topSceneId == "festive_holiday_tet" &&
                neuralTopPoseIds.firstOrNull()?.contains("xmas") == true
        var isTetBlossomScene =
            topSceneId == "festive_holiday_tet" && !isNoelXmasScene
        var isNightFairyLightWalkway = topSceneId == "night_city"
        var detectedXmasTreeCx: Float? = null
        if (argbPixels != null &&
            frameWidth >= 32 &&
            frameHeight >= 32 &&
            argbPixels.size >= frameWidth * frameHeight
        ) {
            var pineHits = 0
            var fairyHits = 0
            var crimsonAll = 0
            var crimsonTop = 0
            var topSampled = 0
            var maiYellowHits = 0
            var daoPinkHits = 0
            var lumaSum = 0f
            var treeXSum = 0f
            var treeXCnt = 0
            var totalSampled = 0
            val inv255 = 1f / 255f
            val halfH = frameHeight / 2
            for (y in 2 until frameHeight - 2 step 3) {
                val row = y * frameWidth
                val inTopHalf = y < halfH
                for (x in 2 until frameWidth - 2 step 3) {
                    val px = argbPixels[row + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    val lum = 0.299f * r + 0.587f * g + 0.114f * b
                    lumaSum += lum
                    val isPine = g > r + 0.015f && g > b + 0.030f && lum in 0.05f..0.36f
                    val isCrimson = r >= 0.48f && (r - max(g, b)) >= 0.22f
                    if (isPine) {
                        pineHits++
                        treeXSum += x.toFloat() / frameWidth.toFloat()
                        treeXCnt++
                    }
                    if (r >= 0.80f && g >= 0.62f && (r - b) >= 0.28f) {
                        fairyHits++
                    }
                    if (isCrimson) {
                        crimsonAll++
                        if (inTopHalf) crimsonTop++
                        treeXSum += x.toFloat() / frameWidth.toFloat()
                        treeXCnt++
                    }
                    if (r >= 0.62f && g >= 0.48f && b <= 0.26f && (g - b) >= 0.24f) {
                        maiYellowHits++
                    }
                    if (r >= 0.56f && b >= 0.34f && (r - g) >= 0.15f && (b - g) >= -0.05f) {
                        daoPinkHits++
                    }
                    if (inTopHalf) topSampled++
                    totalSampled++
                }
            }
            if (totalSampled > 0 && topSampled > 0) {
                val pineRatio = pineHits.toFloat() / totalSampled
                val fairyRatio = fairyHits.toFloat() / totalSampled
                val crimRatio = crimsonAll.toFloat() / totalSampled
                val crimTopRatio = crimsonTop.toFloat() / topSampled
                val maiRatio = maiYellowHits.toFloat() / totalSampled
                val daoRatio = daoPinkHits.toFloat() / totalSampled
                val meanLum = lumaSum / totalSampled
                if (pineRatio >= 0.025f &&
                    fairyRatio >= 0.003f &&
                    crimRatio >= 0.004f &&
                    maiRatio < 0.006f
                ) {
                    isNoelXmasScene = true
                    isTetBlossomScene = false
                    if (treeXCnt >= 8) {
                        detectedXmasTreeCx = (treeXSum / treeXCnt).coerceIn(0.15f, 0.88f)
                    }
                } else if (crimTopRatio >= 0.018f && (maiRatio >= 0.010f || daoRatio >= 0.006f)) {
                    isTetBlossomScene = true
                } else if (
                    meanLum in 0.08f..0.37f &&
                    pineRatio < 0.015f &&
                    fairyRatio >= 0.006f &&
                    tables.isEmpty() &&
                    seats.isEmpty()
                ) {
                    isNightFairyLightWalkway = true
                }
            }
        }
        val isFestiveHolidayPrimary =
            isNoelXmasScene || isTetBlossomScene || topSceneId == "festive_holiday_tet"

        val isSideWallInRecedingAlley =
            hasStrongRecedingAlley &&
                !verticalProp.hasForegroundDoorwayPortal &&
                !verticalProp.hasForegroundTreeTrunk &&
                topSceneId != "tree_pole_pillar" &&
                verticalObjects.isEmpty() &&
                (
                    (verticalProp.propCx ?: 0.5f) !in 0.28f..0.72f ||
                        verticalProp.propScore < 0.62f
                    )
        val isFloralGardenPrimary =
            (
                topSceneId == "garden_flowers" ||
                    hasPixelFloralCanopy ||
                    (verticalProp.hasFloralCluster && topSceneId == "park_foliage")
                ) &&
                verticalObjects.isEmpty() &&
                !verticalProp.hasForegroundDoorwayPortal
        val hasVerticalStructure =
            !isSideWallInRecedingAlley &&
                !isFloralGardenPrimary &&
                !isFestiveHolidayPrimary &&
                !verticalProp.hasFullLengthMirrorFrame &&
                (!verticalProp.hasCrosswalkStripes || verticalProp.propScore >= 0.44f) &&
                topSceneId !in setOf(
                    "night_city",
                    "mirror_elevator_indoor",
                    "mountain_scenic_view",
                    "festive_holiday_tet"
                ) &&
                (
                    verticalObjects.isNotEmpty() ||
                        verticalProp.isDetected ||
                        topSceneId in setOf("tree_pole_pillar", "doorway_shopfront")
                    )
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
            verticalProp.hasForegroundDoorwayPortal -> "doorframe"
            verticalObjects.isNotEmpty() -> verticalObjects.first().category
            topSceneId == "doorway_shopfront" -> "doorframe"
            verticalProp.isDetected || topSceneId == "tree_pole_pillar" -> "tree_or_pole"
            else -> null
        }

        // 1. Heavy multi-vehicle clutter or unknown cluttered corner -> 2x Clutter Rescue
        // Never hijack a single parked hero Vespa/scooter, utility pole, floral bush, or crosswalk!
        val isUnknownCluttered =
            zoomRatio < 1.18f &&
                !isReferenceCar &&
                topSceneScore < 0.28f &&
                verticalProp.clutterScore >= 0.18f &&
                !hasVerticalStructure &&
                !hasSingleHeroVehicle &&
                !hasFloralBush &&
                !verticalProp.hasCrosswalkStripes &&
                heroVehicles.isEmpty() &&
                seats.isEmpty() &&
                tables.isEmpty() &&
                drinkware.isEmpty()
        val isMultiObstacleClutter =
            !hasSingleHeroVehicle &&
                (
                    obstacleCoverage >= OBSTACLE_RESCUE_COVERAGE ||
                        distinctLargeVehicleCount >= 2 ||
                        obstacles.size >= 3
                    )
        if (isMultiObstacleClutter || (zoomRatio < 1.18f && isUnknownCluttered)) {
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

        val topTable = tables.firstOrNull { !isOccludedByObstacles(it.centerX, obstacles) }
        val topDrink = drinkware.firstOrNull { !isOccludedByObstacles(it.centerX, obstacles) }

        // 1.5. Full-length indoor mirror / elevator OOTD (`c04`): solve plane-mirror virtual
        // reflection optics (`d_virtual = 2 * d_mirror`) so your reflection is scaled smaller
        // (~half the 2.0m mirror height) and contained 100% inside `[mirrorLeft .. mirrorRight]`!
        if ((verticalProp.hasFullLengthMirrorFrame || topSceneId == "mirror_elevator_indoor") &&
            observedPerson == null &&
            heroVehicles.isEmpty() &&
            tables.isEmpty()
        ) {
            val mirrorOptics = MetricReferenceScaleSolver.analyzeMirrorReflectionOptics(
                verticalProp = verticalProp,
                detectedObjects = detectedObjects,
                argbPixels = argbPixels,
                width = frameWidth,
                height = frameHeight,
                subjectGroupCode = subjectGroupCode,
                zoomRatio = zoomRatio
            )
            val mirrorCx = (0.5f * (mirrorOptics.leftX + mirrorOptics.rightX)).coerceIn(
                0.28f,
                0.72f
            )
            val mirrorSpan = (mirrorOptics.rightX - mirrorOptics.leftX).coerceAtLeast(0.24f)
            val mirrorPriority = if (mirrorOptics.isCloseHalfBodyMirror) {
                when (subjectGroupCode) {
                    1 -> listOf(
                        "him_mirror_casual_fit",
                        "him_portrait_three_quarter",
                        "him_hands_pocket"
                    )

                    2 -> listOf(
                        "duo_mirror_ootd_selfie",
                        "duo_halfbody_embrace",
                        "duo_lean_shoulder"
                    )

                    3 -> listOf("crew_three_standing", "crew_table_toast")

                    else -> listOf(
                        "her_mirror_phone_ootd",
                        "her_portrait_side_glow",
                        "her_street_bag_ootd"
                    )
                }
            } else {
                when (subjectGroupCode) {
                    1 -> listOf(
                        "him_mirror_standing_ootd",
                        "him_hands_pocket",
                        "him_mirror_casual_fit"
                    )

                    2 -> listOf(
                        "duo_mirror_standing_ootd",
                        "duo_lean_shoulder",
                        "duo_mirror_ootd_selfie"
                    )

                    3 -> listOf("crew_three_standing", "crew_four_v_formation")

                    else -> listOf(
                        "her_mirror_standing_ootd",
                        "her_street_bag_ootd",
                        "her_mirror_phone_ootd"
                    )
                }
            }
            val estPoseAspect = when {
                mirrorOptics.isCloseHalfBodyMirror && subjectGroupCode == 2 -> 0.78f
                mirrorOptics.isCloseHalfBodyMirror -> 0.58f
                subjectGroupCode == 2 -> 0.48f
                subjectGroupCode == 3 -> 0.74f
                else -> 0.36f
            }
            val spanAllowance = when {
                mirrorOptics.isCloseHalfBodyMirror -> 0.88f
                subjectGroupCode >= 2 -> 1.55f
                else -> 1.25f
            }
            val maxContainedBodyH =
                (mirrorSpan * spanAllowance * 0.68f / estPoseAspect).coerceIn(0.28f, 0.84f)
            val finalMirrorBodyH =
                min(mirrorOptics.reflectedHumanBodyH, maxContainedBodyH).coerceIn(0.28f, 0.80f)
            val footVForPose = if (mirrorOptics.isCloseHalfBodyMirror) 0.985f else 0.962f
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.FREE_STANDING,
                anchor = NormalizedAnchor.fromGroundFoot(
                    cx = mirrorCx,
                    footY = mirrorOptics.reflectedFootY,
                    bodyHeight = finalMirrorBodyH,
                    headV = 0.037f,
                    footV = footVForPose
                ),
                rankedPoseIds = mergePoses(mirrorPriority, neuralTopPoseIds),
                effectivePropCx = mirrorCx,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = "mirror_frame"
            )
        }

        // 2. Explicit Book / Laptop workspace (requires real book/laptop object or high-conf scene)
        val topBookProp = workspaceProps.firstOrNull()
        val hasLaptop = workspaceProps.any { it.category == "laptop" && it.score >= 0.38f }
        val hasOpenBook = workspaceProps.any { it.category == "book" && it.score >= 0.36f }
        val refTableOrPropX =
            topTable?.centerX ?: topBookProp?.centerX ?: topDrink?.centerX ?: 0.5f
        val adjacentWorkspaceChair = seats.firstOrNull {
            it.area >= 0.036f &&
                it.bottom >= 0.64f &&
                it.top >= 0.14f &&
                !isLowSidewalkStoolBox(it) &&
                abs(it.centerX - refTableOrPropX) >= 0.05f
        }
        val isOpenLegTableWithSideChair =
            adjacentWorkspaceChair != null &&
                (
                    topTable == null ||
                        (
                            topTable.top <= 0.54f &&
                                !(
                                    topTable.top >= 0.535f &&
                                        topTable.width >= 0.90f &&
                                        adjacentWorkspaceChair.bottom < topTable.bottom - 0.14f
                                    )
                            )
                    )
        val isForegroundOccludingDesk =
            topTable != null &&
                topTable.bottom >= 0.91f &&
                topTable.area >= 0.32f &&
                !isOpenLegTableWithSideChair
        val preferBistroChairOverLaptopDesk =
            !isForegroundOccludingDesk &&
                adjacentWorkspaceChair != null &&
                (topTable != null || topBookProp != null || topDrink != null) &&
                zoomRatio <= 1.65f
        val hasStrongBookOrLaptop =
            !preferBistroChairOverLaptopDesk &&
                (
                    hasLaptop ||
                        (topBookProp != null && (drinkware.isEmpty() || topBookProp.score >= 0.56f))
                    )
        val isConfidentBookstore =
            !preferBistroChairOverLaptopDesk &&
                topSceneId == "bookstore_workspace" &&
                topSceneScore >= 0.52f &&
                drinkware.isEmpty()
        if (hasStrongBookOrLaptop || isConfidentBookstore) {
            val rawDeskCx = when {
                observedPerson != null -> observedPerson.cx
                hasLaptop && topTable != null -> topTable.centerX
                else -> topBookProp?.centerX ?: neuralAnchor.cx
            }
            val dockedCx = rawDeskCx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            val bookAnchor = if (observedPerson != null) {
                val obsFootY = if (observedPerson.isCloseupOrHalfBody) {
                    0.98f
                } else {
                    observedPerson.footBottomY
                }
                NormalizedAnchor.fromGroundFoot(
                    cx = dockedCx,
                    footY = obsFootY,
                    bodyHeight = observedPerson.bodyHeight.coerceIn(0.32f, 0.90f)
                )
            } else {
                val deskY = topTable?.centerY?.coerceIn(0.76f, 0.96f)
                    ?: neuralFootY.coerceIn(0.78f, 0.96f)
                NormalizedAnchor.fromGroundFoot(
                    cx = dockedCx,
                    footY = deskY,
                    bodyHeight = neuralBodyH.coerceIn(0.36f, 0.82f)
                )
            }
            val workspacePriority = if (hasLaptop && subjectGroupCode == 1) {
                listOf("him_cafe_lean_forward", "him_cafe_hold_cup", "him_bookstore_browse")
            } else {
                posesForAffordance(
                    AffordanceKind.BOOK_WORKSPACE,
                    subjectGroupCode,
                    zoomRatio,
                    topSceneId
                )
            }
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.BOOK_WORKSPACE,
                anchor = bookAnchor,
                rankedPoseIds = mergePoses(
                    priority = workspacePriority,
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = null,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = topBookProp?.category ?: "book"
            )
        }

        // 3. Cafe table or coffee cup / wine glass -> if a full-body bistro/bentwood side chair
        // co-occurs alongside the table (e.g. c01 cafe laptop table or b6 sidewalk cafe), dock
        // seated chair-at-table pose facing the table!
        val hasPatioPlanters = effectiveObjects.any {
            it.category in FLORAL_CATEGORIES && it.score >= 0.28f
        }
        val impliedCafeChair = seats.firstOrNull { seat ->
            seat.area >= 0.040f &&
                seat.bottom >= 0.64f &&
                seat.top >= 0.14f &&
                (
                    topSceneId == "cafe_table" ||
                        (
                            hasPatioPlanters &&
                                (
                                    seat.category == "chair" ||
                                        seat.width < 0.50f ||
                                        (seat.width / seat.height.coerceAtLeast(0.05f)) < 1.05f
                                    )
                            )
                    )
        }
        if (topTable != null ||
            topDrink != null ||
            impliedCafeChair != null ||
            preferBistroChairOverLaptopDesk
        ) {
            val bistroChair = adjacentWorkspaceChair ?: impliedCafeChair ?: seats.firstOrNull {
                it.area >= 0.036f &&
                    it.bottom >= 0.64f &&
                    it.top >= 0.14f &&
                    abs(it.centerX - refTableOrPropX) >= 0.05f
            }
            if (bistroChair != null &&
                !isForegroundOccludingDesk &&
                observedPerson == null &&
                zoomRatio <= 1.65f
            ) {
                val isIndoorHighDeskChairBackrest =
                    hasLaptop ||
                        hasOpenBook ||
                        topSceneId == "bookstore_workspace" ||
                        (
                            topTable != null &&
                                topTable.bottom >= 0.88f &&
                                topTable.area >= 0.24f &&
                                bistroChair.bottom < topTable.bottom - 0.04f
                            )
                if (isLowSidewalkStoolBox(bistroChair) && !isIndoorHighDeskChairBackrest) {
                    val stoolPoses = when (subjectGroupCode) {
                        1 -> listOf(
                            "him_sidewalk_stool_coffee",
                            "him_sitting_steps",
                            "him_stairs_elbow_knee"
                        )

                        2 -> listOf("duo_bench_sit_chat", "duo_cafe_table_chat")

                        3 -> listOf("crew_stairs_sit_tier", "crew_table_toast")

                        else -> listOf(
                            "her_sidewalk_stool_coffee",
                            "her_sitting_ledge",
                            "her_cafe_hold_cup"
                        )
                    }
                    val rankedStool = mergePoses(stoolPoses, neuralTopPoseIds)
                    val tableRefX = topTable?.centerX ?: topDrink?.centerX ?: 0.42f
                    val stoolFacesLeft = resolvedSeatFacesLeft ?: (tableRefX < bistroChair.centerX)
                    val dockedStool = ObjectContactDocker.dockPoseToScene(
                        poseId = rankedStool.firstOrNull().orEmpty(),
                        baseAnchor = NormalizedAnchor.fromGroundFoot(
                            cx = bistroChair.centerX.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX),
                            footY = bistroChair.bottom.coerceIn(0.72f, 0.96f),
                            bodyHeight = neuralBodyH.coerceIn(0.42f, 0.78f)
                        ),
                        affordanceKind = AffordanceKind.SIT_PROP,
                        detectedObjects = effectiveObjects,
                        verticalPropCx = null,
                        neuralBodyH = neuralBodyH,
                        neuralContactXy = neuralContactXy,
                        seatFacesLeft = stoolFacesLeft
                    )
                    return SpatialAffordanceSolution(
                        affordanceKind = AffordanceKind.SIT_PROP,
                        anchor = dockedStool.anchor,
                        rankedPoseIds = rankedStool,
                        effectivePropCx = bistroChair.centerX,
                        obstacleCoverage = obstacleCoverage,
                        primaryPropLabel = "low_sidewalk_stool"
                    )
                }

                val isOutdoorFloralGardenCafe =
                    !hasLaptop &&
                        !hasOpenBook &&
                        (
                            hasPixelFloralCanopy ||
                                verticalProp.hasFloralCluster ||
                                topSceneId in
                                setOf("garden_flowers", "park_foliage", "mountain_scenic_view") ||
                                (hasFloralBush && topSceneId != "bookstore_workspace")
                            )
                val bistroPriority = when (subjectGroupCode) {
                    1 -> listOf(
                        "him_cafe_chair_table_sit",
                        "him_cafe_lean_forward",
                        "him_cafe_hold_cup"
                    )

                    2 -> if (zoomRatio >= 1.38f) {
                        listOf("duo_cafe_table_chat", "duo_bench_sit_chat")
                    } else {
                        listOf("duo_bench_sit_chat", "duo_cafe_table_chat", "duo_halfbody_embrace")
                    }

                    3 -> listOf("crew_table_toast", "crew_four_v_formation")

                    else -> if (
                        isTetBlossomScene ||
                        topSceneId == "festive_holiday_tet" ||
                        neuralTopPoseIds.contains("her_aodai_wooden_chair_tea")
                    ) {
                        listOf(
                            "her_aodai_wooden_chair_tea",
                            "her_cafe_garden_chair_chill",
                            "her_cafe_chair_table_sit"
                        )
                    } else if (isOutdoorFloralGardenCafe) {
                        listOf(
                            "her_cafe_garden_chair_chill",
                            "her_cafe_chair_table_sit",
                            "her_cafe_hold_cup"
                        )
                    } else {
                        listOf(
                            "her_cafe_chair_table_sit",
                            "her_cafe_hold_cup",
                            "her_cafe_chin_rest"
                        )
                    }
                }
                val ranked = mergePoses(priority = bistroPriority, fallback = neuralTopPoseIds)
                val inferredSideTableX = if (bistroChair.centerX >= 0.50f) {
                    (bistroChair.left - 0.12f).coerceAtLeast(0.24f)
                } else {
                    (bistroChair.right + 0.12f).coerceAtMost(0.76f)
                }
                val tableRefX =
                    topTable?.centerX
                        ?: topBookProp?.centerX
                        ?: topDrink?.centerX
                        ?: inferredSideTableX
                val chairFacesLeft = resolvedSeatFacesLeft ?: (tableRefX < bistroChair.centerX)
                val docked = ObjectContactDocker.dockPoseToScene(
                    poseId = ranked.firstOrNull().orEmpty(),
                    baseAnchor = NormalizedAnchor.fromGroundFoot(
                        cx = bistroChair.centerX.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX),
                        footY = bistroChair.bottom.coerceIn(0.72f, 0.96f),
                        bodyHeight = neuralBodyH.coerceIn(0.42f, 0.60f)
                    ),
                    affordanceKind = AffordanceKind.TABLE_INTERACT,
                    detectedObjects = effectiveObjects,
                    verticalPropCx = null,
                    neuralBodyH = neuralBodyH,
                    neuralContactXy = neuralContactXy,
                    seatFacesLeft = chairFacesLeft
                )
                val bistroPropLabel = if (ranked.firstOrNull() == "her_aodai_wooden_chair_tea") {
                    "tet_wooden_chair_tea"
                } else {
                    "bistro_chair_table"
                }
                val propRefCx = if (bistroPropLabel == "tet_wooden_chair_tea") {
                    bistroChair.centerX
                } else {
                    tableRefX
                }
                return SpatialAffordanceSolution(
                    affordanceKind = AffordanceKind.TABLE_INTERACT,
                    anchor = docked.anchor,
                    rankedPoseIds = ranked,
                    effectivePropCx = propRefCx,
                    obstacleCoverage = obstacleCoverage,
                    primaryPropLabel = bistroPropLabel
                )
            }

            val refCx =
                observedPerson?.cx ?: topTable?.centerX ?: topDrink?.centerX ?: neuralAnchor.cx
            val dockedCx = refCx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            val tableAnchor = if (observedPerson != null) {
                val obsFootY = if (observedPerson.isCloseupOrHalfBody) {
                    0.98f
                } else {
                    observedPerson.footBottomY
                }
                NormalizedAnchor.fromGroundFoot(
                    cx = dockedCx,
                    footY = obsFootY,
                    bodyHeight = observedPerson.bodyHeight.coerceIn(0.32f, 0.90f)
                )
            } else {
                val tableFootY = (topTable?.top?.plus(0.28f * topTable.height))
                    ?.coerceIn(0.64f, 0.95f)
                    ?: topDrink?.bottom?.coerceIn(0.66f, 0.95f)
                    ?: neuralFootY.coerceIn(0.76f, 0.96f)
                NormalizedAnchor.fromGroundFoot(
                    cx = dockedCx,
                    footY = tableFootY,
                    bodyHeight = neuralBodyH.coerceIn(0.34f, 0.82f)
                )
            }
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.TABLE_INTERACT,
                anchor = tableAnchor,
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

        val hasStandingOrCloseupPerson =
            observedPerson != null &&
                (
                    observedPerson.isCloseupOrHalfBody ||
                        (observedPerson.isFullBodyOnGround && observedPerson.bodyHeight >= 0.44f)
                    )
        val hasForegroundCloseupPerson =
            observedPerson?.isCloseupOrHalfBody == true ||
                (observedPerson?.bodyHeight ?: 0f) >= 0.74f ||
                detectedObjects.any {
                    it.category == "person" &&
                        it.score >= 0.50f &&
                        it.width >= 0.40f &&
                        it.height >= 0.55f
                }
        // 4. Clean bench / chair / couch -> dock seat contact (ignore tiny shop-window chair behind a hero scooter or far inside a cafe doorway!)
        val topSeat = seats.firstOrNull { it.area >= 0.024f && it.bottom >= 0.54f }
        val seatDominatedByHeroVehicle =
            dominantHeroVehicle != null &&
                topSeat != null &&
                (dominantHeroVehicle.area > topSeat.area * 1.15f || topSeat.area < 0.075f)
        val seatIsFalseScooterSaddle =
            topSeat != null &&
                !isLowSidewalkStoolBox(topSeat) &&
                topDrink == null &&
                topTable == null &&
                (
                    topSceneId == "vehicle_motorbike_side" ||
                        neuralAffordanceKind == AffordanceKind.VEHICLE_SIDE
                    ) &&
                topSeat.area < 0.62f
        if (topSeat != null &&
            !seatDominatedByHeroVehicle &&
            !seatIsFalseScooterSaddle &&
            !hasStandingOrCloseupPerson &&
            zoomRatio <= 2.10f
        ) {
            val isLowSidewalkStool = isLowSidewalkStoolBox(topSeat)
            val seatPriority = if (isLowSidewalkStool) {
                when (subjectGroupCode) {
                    1 -> listOf(
                        "him_sidewalk_stool_coffee",
                        "him_sitting_steps",
                        "him_stairs_elbow_knee"
                    )

                    2 -> listOf(
                        "duo_sidewalk_stool_chat",
                        "duo_bench_sit_chat",
                        "duo_cafe_table_chat"
                    )

                    3 -> listOf(
                        "crew_cafe_patio_gather",
                        "crew_stairs_sit_tier",
                        "crew_table_toast"
                    )

                    else -> listOf(
                        "her_sidewalk_stool_coffee",
                        "her_sitting_ledge",
                        "her_cafe_hold_cup"
                    )
                }
            } else if (
                (
                    isTetBlossomScene ||
                        topSceneId == "festive_holiday_tet" ||
                        neuralTopPoseIds.contains("her_aodai_wooden_chair_tea")
                    ) &&
                subjectGroupCode == 0
            ) {
                listOf(
                    "her_aodai_wooden_chair_tea",
                    "her_cafe_garden_chair_chill",
                    "her_sitting_ledge"
                )
            } else {
                posesForAffordance(
                    AffordanceKind.SIT_PROP,
                    subjectGroupCode,
                    zoomRatio,
                    topSceneId
                )
            }
            val ranked = mergePoses(
                priority = seatPriority,
                fallback = neuralTopPoseIds
            )
            val docked = ObjectContactDocker.dockPoseToScene(
                poseId = ranked.firstOrNull().orEmpty(),
                baseAnchor = NormalizedAnchor.fromGroundFoot(
                    cx = topSeat.centerX.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX),
                    footY = topSeat.bottom.coerceIn(0.72f, 0.96f),
                    bodyHeight = (0.55f * (topSeat.height * 1.60f) + 0.45f * neuralBodyH)
                        .coerceIn(0.20f, 0.72f)
                ),
                affordanceKind = AffordanceKind.SIT_PROP,
                detectedObjects = effectiveObjects,
                verticalPropCx = null,
                neuralBodyH = neuralBodyH,
                neuralContactXy = neuralContactXy,
                seatFacesLeft = resolvedSeatFacesLeft
            )
            val seatLabel = when {
                isLowSidewalkStool -> "low_sidewalk_stool"
                ranked.firstOrNull() == "her_aodai_wooden_chair_tea" -> "tet_wooden_chair_tea"
                else -> topSeat.category
            }
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.SIT_PROP,
                anchor = docked.anchor,
                rankedPoseIds = ranked,
                effectivePropCx = topSeat.centerX,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = seatLabel
            )
        }

        // 5. Single parked hero scooter / motorbike / bicycle / car -> subtype-matched pose & dock!
        val heroVehicle = heroVehicles.firstOrNull()
        val isFarParkedScooter =
            heroVehicle != null &&
                heroVehicle.category in setOf("motorcycle", "bicycle") &&
                heroVehicle.height < 0.34f
        val hasDominantStandalonePole =
            resolvedPropCx != null &&
                verticalProp.propScore >= (if (isFarParkedScooter) 0.70f else 0.58f) &&
                verticalProp.propBaseY >= 0.78f &&
                topSceneId !in setOf("vehicle_motorbike_side", "wall_facade") &&
                (
                    heroVehicle == null ||
                        (
                            heroVehicle.area < 0.22f &&
                                (
                                    !isFarParkedScooter ||
                                        verticalProp.propBaseY > heroVehicle.bottom + 0.12f
                                    )
                            )
                    )
        if (zoomRatio <= 2.25f &&
            !hasForegroundCloseupPerson &&
            !hasDominantStandalonePole &&
            !verticalProp.hasForegroundDoorwayPortal &&
            (hasSingleHeroVehicle || !verticalProp.hasCrosswalkStripes) &&
            (
                hasSingleHeroVehicle ||
                    topSceneId == "vehicle_motorbike_side" ||
                    neuralAffordanceKind == AffordanceKind.VEHICLE_SIDE
                )
        ) {
            val vehicleProxy = heroVehicle ?: if (seatIsFalseScooterSaddle) topSeat else null
            val rawVehCat = heroVehicle?.category ?: if (isReferenceCar) "car" else "motorcycle"
            val isCloseThreeQuarterScooter =
                rawVehCat == "motorcycle" &&
                    (
                        vehicleProxy == null ||
                            seatIsFalseScooterSaddle ||
                            (
                                vehicleProxy.height >= 0.52f &&
                                    (
                                        vehicleProxy.width / vehicleProxy.height.coerceAtLeast(
                                            0.05f
                                        )
                                        ) < 0.88f
                                )
                        )
            val resolvedVehicleLabel = when {
                rawVehCat == "car" -> "car"
                rawVehCat == "bicycle" -> "bicycle"
                isCloseThreeQuarterScooter -> "scooter_front_angle"
                else -> "motorcycle"
            }
            val vehiclePriority = posesForVehicleSubtype(
                vehicleSubtype = resolvedVehicleLabel,
                subjectGroupCode = subjectGroupCode,
                zoomRatio = zoomRatio,
                vehicleBox = vehicleProxy
            )
            val ranked = mergePoses(
                priority = vehiclePriority,
                fallback = neuralTopPoseIds
            )
            val effectiveObjects = if (heroVehicle == null && vehicleProxy != null) {
                detectedObjects + vehicleProxy.copy(category = "motorcycle")
            } else {
                detectedObjects
            }
            val docked = ObjectContactDocker.dockPoseToScene(
                poseId = ranked.firstOrNull().orEmpty(),
                baseAnchor = neuralAnchor,
                affordanceKind = AffordanceKind.VEHICLE_SIDE,
                detectedObjects = effectiveObjects,
                verticalPropCx = vehicleProxy?.centerX,
                neuralBodyH = neuralBodyH,
                neuralContactXy = neuralContactXy
            )
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.VEHICLE_SIDE,
                anchor = docked.anchor,
                rankedPoseIds = ranked,
                effectivePropCx = docked.contactTargetXy?.first ?: vehicleProxy?.centerX,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = resolvedVehicleLabel
            )
        }

        // 6. Vertical pole / tree trunk / doorway -> plant shoes on sidewalk at pole/tree base
        // and use MetricReferenceScaleSolver-calibrated `neuralBodyH`!
        if (resolvedPropCx != null &&
            hasVerticalStructure &&
            !hasForegroundCloseupPerson &&
            zoomRatio <= 2.10f
        ) {
            val propFootY = verticalObjects.firstOrNull()?.bottom?.coerceIn(0.72f, 0.96f)
                ?: verticalProp.propBaseY.coerceIn(0.72f, 0.96f)
            val effectiveSceneForLean = if (verticalProp.hasForegroundDoorwayPortal) {
                "doorway_shopfront"
            } else {
                topSceneId
            }
            val ranked = mergePoses(
                priority = posesForAffordance(
                    AffordanceKind.VERTICAL_LEAN,
                    subjectGroupCode,
                    zoomRatio,
                    effectiveSceneForLean
                ),
                fallback = neuralTopPoseIds
            )
            val primaryVerticalPose = ranked.firstOrNull().orEmpty()
            val poseSpec = ObjectContactDocker.specForPose(primaryVerticalPose)
            val trueHumanBodyH = if (observedPerson?.isFullBodyOnGround == true) {
                val depthRatio =
                    (propFootY / observedPerson.footBottomY.coerceAtLeast(0.58f))
                        .coerceIn(0.75f, 1.22f)
                (observedPerson.bodyHeight * depthRatio).coerceIn(SAFE_MIN_H, 0.88f)
            } else {
                neuralBodyH.coerceIn(SAFE_MIN_H, 0.84f)
            }
            val basePoleAnchor = NormalizedAnchor.fromGroundFoot(
                cx = resolvedPropCx,
                footY = propFootY,
                bodyHeight = trueHumanBodyH,
                headV = poseSpec?.headV ?: 0.037f,
                footV = poseSpec?.footV ?: 0.962f
            )
            val docked = ObjectContactDocker.dockPoseToScene(
                poseId = primaryVerticalPose,
                baseAnchor = basePoleAnchor,
                affordanceKind = AffordanceKind.VERTICAL_LEAN,
                detectedObjects = effectiveObjects,
                verticalPropCx = resolvedPropCx,
                verticalPropWidthFrac = verticalProp.propWidthFraction,
                neuralBodyH = trueHumanBodyH,
                neuralContactXy = neuralContactXy,
                hasRealPersonInFrame = observedPerson != null,
                hasForegroundDoorwayPortal = verticalProp.hasForegroundDoorwayPortal
            )
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.VERTICAL_LEAN,
                anchor = docked.anchor,
                rankedPoseIds = ranked,
                effectivePropCx = resolvedPropCx,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = resolvedVerticalLabel
            )
        }

        // 6.5. Short porch / entrance staircase (4..10 steps, often flanked by fern planters &
        // front door like b3): evaluate BEFORE floral garden so flanking planters never hijack
        // the porch steps into a sideways flower-bed crouch!
        val isStaircase =
            obstacles.isEmpty() &&
                (
                    topSceneId == "stairs_steps" ||
                        (
                            topSceneId !in setOf(
                                "mountain_scenic_view",
                                "garden_flowers",
                                "park_foliage"
                            ) &&
                                !hasFloralBush &&
                                verticalProp.stairRiserCount >= 4
                            )
                    )
        val isShortEntranceSteps =
            isStaircase &&
                observedPerson == null &&
                (
                    (topSceneId == "stairs_steps" && floralObjects.isNotEmpty()) ||
                        (
                            verticalProp.stairRiserCount in 4..10 &&
                                (
                                    topSceneId == "stairs_steps" ||
                                        (floralObjects.isEmpty() && !verticalProp.hasFloralCluster)
                                    )
                            )
                    )
        if (isShortEntranceSteps && !hasForegroundCloseupPerson) {
            val porchPriority = when (subjectGroupCode) {
                1 -> listOf("him_stairs_elbow_knee", "him_sitting_steps", "him_hands_pocket")

                2 -> listOf("duo_bench_sit_chat", "duo_holding_hands")

                3 -> listOf("crew_stairs_sit_tier", "crew_four_v_formation", "crew_three_standing")

                else -> listOf(
                    "her_stairs_sit_knees",
                    "her_stairs_walk_up_back",
                    "her_sitting_ledge"
                )
            }
            val ranked = mergePoses(porchPriority, neuralTopPoseIds)
            val stepFootY = max(neuralFootY, 0.87f).coerceIn(0.84f, 0.94f)
            val seatedH = max(neuralBodyH, 0.58f).coerceIn(0.54f, 0.66f)
            val porchAnchor = NormalizedAnchor.fromGroundFoot(
                cx = 0.50f,
                footY = stepFootY,
                bodyHeight = seatedH
            )
            return SpatialAffordanceSolution(
                affordanceKind = AffordanceKind.SIT_PROP,
                anchor = porchAnchor,
                rankedPoseIds = ranked,
                effectivePropCx = 0.50f,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = "porch_steps"
            )
        }

        // 6.8. Festive Noel Christmas Tree & Vietnamese Tet Mai/Dao Courtyard (before generic floral!)
        if (!hasForegroundCloseupPerson && isFestiveHolidayPrimary) {
            if (isNoelXmasScene) {
                val treeCx = detectedXmasTreeCx
                    ?: detectedObjects
                        .filter { it.category == "potted plant" && it.height >= 0.40f }
                        .maxByOrNull { it.area }
                        ?.centerX
                val noelCx = when {
                    treeCx != null && treeCx >= 0.50f -> (treeCx - 0.36f).coerceIn(0.30f, 0.44f)
                    treeCx != null -> (treeCx + 0.36f).coerceIn(0.56f, 0.70f)
                    else -> 0.40f
                }
                val noelPriority = when (subjectGroupCode) {
                    1 -> listOf("him_tet_courtyard_stand", "him_hands_pocket")

                    2 -> listOf("duo_xmas_lights_close", "duo_holding_hands")

                    3 -> if (zoomRatio >= 1.25f) {
                        listOf("crew_holiday_party_toast", "crew_table_toast")
                    } else {
                        listOf("crew_tet_family_reunion", "crew_three_standing")
                    }

                    else -> if (zoomRatio >= 1.28f) {
                        listOf("her_holiday_cafe_warm_cup", "her_xmas_tree_glow_stand")
                    } else {
                        listOf("her_xmas_tree_glow_stand", "her_holiday_cafe_warm_cup")
                    }
                }
                return SpatialAffordanceSolution(
                    affordanceKind = AffordanceKind.FREE_STANDING,
                    anchor = NormalizedAnchor.fromGroundFoot(
                        cx = noelCx,
                        footY = max(0.86f, neuralFootY).coerceIn(0.84f, 0.94f),
                        bodyHeight = neuralBodyH.coerceIn(0.42f, 0.52f)
                    ),
                    rankedPoseIds = mergePoses(noelPriority, neuralTopPoseIds),
                    effectivePropCx = treeCx,
                    obstacleCoverage = obstacleCoverage,
                    primaryPropLabel = "noel_xmas_tree"
                )
            } else {
                val tetCx = if (subjectGroupCode >= 2) 0.50f else 0.46f
                val tetPriority = when (subjectGroupCode) {
                    1 -> listOf("him_tet_courtyard_stand", "him_doorway_frame_lean")

                    2 -> listOf("duo_tet_aodai_stroll", "duo_holding_hands")

                    3 -> listOf("crew_tet_family_reunion", "crew_four_v_formation")

                    else -> if (zoomRatio >= 1.28f) {
                        listOf("her_holiday_cafe_warm_cup", "her_bouquet_sun_shield_smile")
                    } else {
                        listOf("her_aodai_blossom_branch", "her_aodai_graceful_walk")
                    }
                }
                return SpatialAffordanceSolution(
                    affordanceKind = AffordanceKind.FREE_STANDING,
                    anchor = NormalizedAnchor.fromGroundFoot(
                        cx = tetCx,
                        footY = max(0.88f, neuralFootY).coerceIn(0.85f, 0.95f),
                        bodyHeight = neuralBodyH.coerceIn(0.44f, 0.54f)
                    ),
                    rankedPoseIds = mergePoses(tetPriority, neuralTopPoseIds),
                    effectivePropCx = null,
                    obstacleCoverage = obstacleCoverage,
                    primaryPropLabel = "tet_blossom_courtyard"
                )
            }
        }

        // 7. Floral garden: distinguish overhead blossoms (stand on alley ground at metric depth)
        // from low ground flower beds (crouch on ground next to bush!)
        val topFloral = floralObjects.firstOrNull()
        if (!hasForegroundCloseupPerson && (hasFloralBush || topSceneId == "garden_flowers")) {
            val rawFloralCx = topFloral?.centerX ?: verticalProp.floralCx
            val rawFloralCy = topFloral?.centerY ?: verticalProp.floralCy ?: 0.52f
            val isOverheadBlossoms = rawFloralCy < 0.56f || topFloral == null
            val floralCx = if (rawFloralCx != null) {
                // Place subject on the adjacent stone pathway / open pocket next to the flowers!
                when {
                    rawFloralCx < 0.44f -> (rawFloralCx + 0.18f).coerceIn(0.36f, 0.66f)
                    rawFloralCx > 0.56f -> (rawFloralCx - 0.18f).coerceIn(0.34f, 0.64f)
                    else -> 0.36f
                }
            } else {
                neuralAnchor.cx.coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
            }
            val groundFootY = if (isOverheadBlossoms) {
                max(0.84f, 0.65f * neuralFootY + 0.35f * verticalProp.groundLineY)
                    .coerceIn(0.78f, 0.95f)
            } else {
                (topFloral?.bottom ?: neuralFootY).coerceIn(0.76f, 0.95f)
            }
            val floralBodyH = if (isOverheadBlossoms) {
                neuralBodyH.coerceIn(0.36f, 0.58f)
            } else {
                (neuralBodyH * 0.85f).coerceIn(0.28f, 0.64f)
            }
            val floralPriority = if (isOverheadBlossoms) {
                when (subjectGroupCode) {
                    1 -> listOf("him_hands_pocket", "him_jacket_over_shoulder")

                    2 -> listOf("duo_walking_look_each", "duo_holding_hands")

                    3 -> listOf("crew_four_v_formation", "crew_three_standing")

                    else -> if (zoomRatio >= 1.28f) {
                        listOf(
                            "her_bouquet_sun_shield_smile",
                            "her_floral_branch_gentle_touch",
                            "her_look_back"
                        )
                    } else {
                        listOf(
                            "her_floral_branch_gentle_touch",
                            "her_look_back",
                            "her_courtyard_plant_stand"
                        )
                    }
                }
            } else {
                posesForAffordance(
                    AffordanceKind.FLORAL_GARDEN,
                    subjectGroupCode,
                    zoomRatio,
                    topSceneId
                )
            }
            return SpatialAffordanceSolution(
                affordanceKind = if (isOverheadBlossoms) {
                    AffordanceKind.FREE_STANDING
                } else {
                    AffordanceKind.FLORAL_GARDEN
                },
                anchor = NormalizedAnchor.fromGroundFoot(
                    cx = floralCx,
                    footY = groundFootY,
                    bodyHeight = floralBodyH
                ),
                rankedPoseIds = mergePoses(
                    priority = floralPriority,
                    fallback = neuralTopPoseIds
                ),
                effectivePropCx = rawFloralCx,
                obstacleCoverage = obstacleCoverage,
                primaryPropLabel = topFloral?.category ?: "flowers"
            )
        }

        // 8. Open / free-standing scene: match real person scale 1:1 if present (0.12..0.94),
        // else use TigrisDirectorNet's calibrated metric depth scale `neuralBodyH` & `neuralFootY`!
        val sandyShorePlacement = if (
            topSceneId == "waterfront_beach" &&
            observedPerson == null &&
            obstacles.isEmpty()
        ) {
            locateSandyShorelinePlacement(
                argbPixels = argbPixels,
                width = frameWidth,
                height = frameHeight
            )
        } else {
            null
        }
        val heatmapAnchor = decodeCleanHeatmapAnchor(anchorHeatmap49, obstacles, neuralAnchor)
        val safeCx = sandyShorePlacement?.first
            ?: findCleanestHorizontalSpot(heatmapAnchor.cx, obstacles)
        val freeAnchor = when {
            observedPerson?.isCloseupOrHalfBody == true ->
                NormalizedAnchor.fromGroundFoot(
                    cx = observedPerson.cx,
                    footY = 0.985f,
                    bodyHeight = (0.985f - observedPerson.headTopY).coerceIn(0.48f, 0.93f)
                )

            observedPerson?.isFullBodyOnGround == true ->
                NormalizedAnchor.fromGroundFoot(
                    cx = observedPerson.cx,
                    footY = observedPerson.footBottomY,
                    bodyHeight = observedPerson.bodyHeight
                )

            else -> {
                // Calibrate staircase scale against detected step-riser density (~10 risers = 1.62m human)
                val stairAwareBodyH = if (verticalProp.stairRiserCount >= 12) {
                    val riserScaleH = (9.6f / verticalProp.stairRiserCount.toFloat() * 0.78f)
                        .coerceIn(0.28f, 0.44f)
                    (0.45f * neuralBodyH + 0.55f * riserScaleH).coerceIn(0.26f, 0.46f)
                } else {
                    neuralBodyH
                }
                val effectiveFreeFootY = sandyShorePlacement?.second
                    ?: neuralFootY.coerceIn(0.66f, 0.96f)
                NormalizedAnchor.fromGroundFoot(
                    cx = safeCx,
                    footY = effectiveFreeFootY,
                    bodyHeight = stairAwareBodyH
                )
            }
        }
        val cleanFreeFallback = neuralTopPoseIds
            .filterNot { it in PROP_DEPENDENT_POSE_IDS }
            .ifEmpty {
                when (subjectGroupCode) {
                    1 -> listOf("him_jacket_over_shoulder", "him_hands_pocket")
                    2 -> listOf("duo_walking_look_each", "duo_holding_hands")
                    3 -> listOf("crew_four_v_formation", "crew_three_standing")
                    else -> listOf("her_street_bag_ootd", "her_look_back", "her_standing_hip")
                }
            }
        val isCrosswalkScene =
            (verticalProp.hasCrosswalkStripes && topSceneId != "park_foliage") ||
                topSceneId == "crosswalk_intersection"
        val freePoses = if (isStaircase) {
            val stairPriority = when (subjectGroupCode) {
                1 -> listOf("him_low_angle_stride", "him_stairs_elbow_knee", "him_sitting_steps")

                2 -> listOf("duo_pov_follow_me", "duo_bench_sit_chat")

                3 -> listOf("crew_stairs_sit_tier", "crew_four_v_formation", "crew_three_standing")

                else -> listOf(
                    "her_stairs_walk_up_back",
                    "her_low_angle_stride",
                    "her_stairs_sit_knees"
                )
            }
            mergePoses(stairPriority, cleanFreeFallback)
        } else if (isCrosswalkScene) {
            val crossPriority = when (subjectGroupCode) {
                1 -> listOf("him_crosswalk_stride", "him_low_angle_stride")
                2 -> listOf("duo_walking_look_each", "duo_holding_hands")
                3 -> listOf("crew_three_standing", "crew_four_v_formation")
                else -> listOf("her_crosswalk_stride", "her_low_angle_stride")
            }
            mergePoses(crossPriority, cleanFreeFallback)
        } else if (topSceneId == "mountain_scenic_view") {
            val mountainPriority = when (subjectGroupCode) {
                1 -> listOf("him_rooftop_railing_lean", "him_railing_look_away")

                2 -> listOf("duo_mountain_cafe_balcony_chill", "duo_pov_follow_me")

                3 -> listOf("crew_four_v_formation", "crew_three_standing")

                else -> if (zoomRatio >= 1.25f) {
                    listOf(
                        "her_cafe_terrace_mountain_gaze",
                        "her_bouquet_sun_shield_smile",
                        "her_mountain_railing_back_look"
                    )
                } else {
                    listOf(
                        "her_mountain_railing_back_look",
                        "her_hillside_meadow_dress_breeze",
                        "her_cafe_terrace_mountain_gaze"
                    )
                }
            }
            mergePoses(mountainPriority, cleanFreeFallback)
        } else if (topSceneId == "railing_balcony" && zoomRatio < 1.28f) {
            val balconyPriority = when (subjectGroupCode) {
                1 -> listOf("him_rooftop_railing_lean", "him_railing_look_away")

                2 -> listOf("duo_mountain_cafe_balcony_chill", "duo_walking_look_each")

                3 -> listOf("crew_four_v_formation", "crew_three_standing")

                else -> listOf(
                    "her_mountain_railing_back_look",
                    "her_railing_sea_breeze",
                    "her_cafe_terrace_mountain_gaze"
                )
            }
            mergePoses(balconyPriority, cleanFreeFallback)
        } else if (topSceneId == "indoor_window") {
            val windowPriority = when (subjectGroupCode) {
                1 -> listOf("him_cafe_lean_forward", "him_cafe_hold_cup")

                2 -> listOf("duo_halfbody_embrace", "duo_cafe_table_chat")

                3 -> listOf("crew_table_toast")

                else -> listOf(
                    "her_cafe_window_cup_daydream",
                    "her_window_daydream",
                    "her_cafe_hold_cup"
                )
            }
            mergePoses(windowPriority, cleanFreeFallback)
        } else if (topSceneId == "festive_holiday_tet") {
            val festivePriority = when (subjectGroupCode) {
                1 -> listOf("him_tet_courtyard_stand", "him_doorway_frame_lean")

                2 -> listOf("duo_tet_aodai_stroll", "duo_xmas_lights_close", "duo_holding_hands")

                3 -> if (zoomRatio >= 1.25f) {
                    listOf("crew_holiday_party_toast", "crew_table_toast")
                } else {
                    listOf("crew_tet_family_reunion", "crew_three_standing")
                }

                else -> if (zoomRatio >= 1.25f) {
                    listOf("her_holiday_cafe_warm_cup", "her_bouquet_sun_shield_smile")
                } else {
                    listOf(
                        "her_aodai_blossom_branch",
                        "her_xmas_tree_glow_stand",
                        "her_aodai_graceful_walk"
                    )
                }
            }
            mergePoses(festivePriority, cleanFreeFallback)
        } else if (topSceneId == "waterfront_beach" && zoomRatio < 1.32f) {
            val hasSandyShoreNeuralCue = sandyShorePlacement != null || neuralTopPoseIds.any {
                it in setOf(
                    "her_beach_wave_walk_back",
                    "her_beach_hat_breeze",
                    "duo_beach_sunset_stroll"
                )
            }
            val beachPriority = when (subjectGroupCode) {
                1 -> listOf("him_rooftop_railing_lean", "him_railing_look_away")

                2 -> listOf("duo_beach_sunset_stroll", "duo_walking_look_each", "duo_holding_hands")

                3 -> listOf("crew_four_v_formation", "crew_three_standing")

                else -> if (hasSandyShoreNeuralCue) {
                    listOf(
                        "her_beach_wave_walk_back",
                        "her_beach_hat_breeze",
                        "her_railing_sea_breeze"
                    )
                } else {
                    listOf(
                        "her_railing_sea_breeze",
                        "her_beach_wave_walk_back",
                        "her_beach_hat_breeze"
                    )
                }
            }
            mergePoses(beachPriority, cleanFreeFallback)
        } else if (isNightFairyLightWalkway || topSceneId == "night_city") {
            val nightPriority = when (subjectGroupCode) {
                1 -> listOf("him_hands_pocket", "him_jacket_over_shoulder")

                2 -> listOf("duo_xmas_lights_close", "duo_walking_look_each", "duo_holding_hands")

                3 -> listOf("crew_holiday_party_toast", "crew_four_v_formation")

                else -> if (zoomRatio >= 1.28f) {
                    listOf("her_holiday_cafe_warm_cup", "her_portrait_side_glow")
                } else {
                    listOf("her_xmas_tree_glow_stand", "her_street_bag_ootd", "her_look_back")
                }
            }
            mergePoses(nightPriority, cleanFreeFallback)
        } else if (
            hasStrongRecedingAlley ||
            topSceneId in setOf("street_walkway", "wall_facade", "corridor_arch")
        ) {
            val alleyPriority = when (subjectGroupCode) {
                1 -> listOf("him_jacket_over_shoulder", "him_hands_pocket", "him_wall_depth_lean")
                2 -> listOf("duo_walking_look_each", "duo_pov_follow_me")
                3 -> listOf("crew_four_v_formation", "crew_three_standing")
                else -> listOf("her_street_bag_ootd", "her_wall_cross_legs", "her_look_back")
            }
            mergePoses(alleyPriority, cleanFreeFallback)
        } else {
            cleanFreeFallback
        }
        return SpatialAffordanceSolution(
            affordanceKind = AffordanceKind.FREE_STANDING,
            anchor = freeAnchor,
            rankedPoseIds = freePoses,
            effectivePropCx = null,
            obstacleCoverage = obstacleCoverage,
            primaryPropLabel = when {
                isCrosswalkScene -> "crosswalk"
                isNightFairyLightWalkway || topSceneId == "night_city" -> "night_fairy_lights"
                sandyShorePlacement != null -> "sandy_shoreline"
                else -> null
            }
        )
    }

    /**
     * On open coastal beaches (`waterfront_beach`, e.g. `v6_06`), identifies which side of the
     * frame holds the warm wet/dry sand beach vs breaking ocean surf so bare feet walk cleanly on
     * the sand (`cx ~ 0.65..0.73` or `0.27..0.35`, `footY ~ 0.80..0.85`).
     */
    internal fun locateSandyShorelinePlacement(
        argbPixels: IntArray?,
        width: Int,
        height: Int
    ): Pair<Float, Float>? {
        if (argbPixels == null ||
            width < 32 ||
            height < 32 ||
            argbPixels.size < width * height
        ) {
            return null
        }
        val inv255 = 1f / 255f
        fun lumaAt(x: Int, y: Int): Float {
            val px = argbPixels[y * width + x]
            val r = ((px ushr 16) and 0xFF) * inv255
            val g = ((px ushr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            return 0.299f * r + 0.587f * g + 0.114f * b
        }

        fun scoreSandSide(x0Frac: Float, x1Frac: Float): Pair<Float, Int> {
            val x0 = (x0Frac * width).toInt().coerceIn(2, width - 4)
            val x1 = (x1Frac * width).toInt().coerceIn(x0 + 2, width - 3)
            val y0 = (height * 0.46f).toInt().coerceIn(2, height - 6)
            val y1 = (height * 0.88f).toInt().coerceIn(y0 + 4, height - 3)
            var warmthSum = 0f
            var coolWaterHits = 0
            var foamWaveSum = 0f
            var samples = 0
            for (y in y0..y1 step 2) {
                for (x in x0..x1 step 2) {
                    val px = argbPixels[y * width + x]
                    val r = ((px ushr 16) and 0xFF) * inv255
                    val g = ((px ushr 8) and 0xFF) * inv255
                    val b = (px and 0xFF) * inv255
                    warmthSum += (r - b)
                    if (b >= r - 0.01f && g >= r * 0.94f) {
                        coolWaterHits++
                    }
                    foamWaveSum += abs(lumaAt(x, y + 1) - lumaAt(x, y - 1))
                    samples++
                }
            }
            if (samples == 0) return -1f to 0
            val meanWarmth = warmthSum / samples.toFloat()
            val waterRatio = coolWaterHits.toFloat() / samples.toFloat()
            val meanWaveGy = foamWaveSum / samples.toFloat()
            return (meanWarmth - 0.75f * waterRatio - 1.40f * meanWaveGy) to samples
        }

        val (leftScore, leftCnt) = scoreSandSide(0.10f, 0.46f)
        val (rightScore, rightCnt) = scoreSandSide(0.54f, 0.90f)
        if (leftCnt == 0 || rightCnt == 0) return null
        if (max(leftScore, rightScore) < -0.15f) return null

        val sandCx = if (rightScore >= leftScore - 0.005f) {
            0.68f
        } else {
            0.32f
        }
        return sandCx to 0.82f
    }

    private fun countDistinctHorizontalClusters(boxes: List<DetectedSceneObject>): Int {
        if (boxes.isEmpty()) return 0
        val sorted = boxes.sortedBy { it.left }
        var clusters = 1
        var curRight = sorted.first().right
        for (i in 1 until sorted.size) {
            val b = sorted[i]
            if (b.left > curRight + 0.03f) {
                clusters++
                curRight = b.right
            } else {
                curRight = max(curRight, b.right)
            }
        }
        return clusters
    }

    private fun posesForVehicleSubtype(
        vehicleSubtype: String,
        subjectGroupCode: Int,
        zoomRatio: Float,
        vehicleBox: DetectedSceneObject?
    ): List<String> = when (subjectGroupCode) {
        1 -> when (vehicleSubtype) {
            "car" -> {
                val preferPortraitWithCar =
                    zoomRatio >= 1.28f ||
                        (
                            vehicleBox != null && vehicleBox.height >= 0.66f &&
                                vehicleBox.bottom >= 0.95f
                            )
                if (preferPortraitWithCar) {
                    listOf(
                        "him_car_window_portrait",
                        "him_car_hood_casual_lean",
                        "him_arms_crossed_wall"
                    )
                } else {
                    listOf(
                        "him_car_hood_casual_lean",
                        "him_car_window_portrait",
                        "him_jacket_over_shoulder"
                    )
                }
            }

            "bicycle" -> listOf(
                "him_jacket_over_shoulder",
                "him_hands_pocket",
                "him_motorbike_sit_cool"
            )

            else -> if (vehicleBox != null && vehicleBox.height < 0.34f && zoomRatio < 1.35f) {
                listOf(
                    "him_scooter_lean_casual",
                    "him_motorbike_sit_cool",
                    "him_hands_pocket"
                )
            } else {
                listOf(
                    "him_motorbike_sit_cool",
                    "him_scooter_lean_casual",
                    "him_jacket_over_shoulder"
                )
            }
        }

        2 -> when (vehicleSubtype) {
            "car" -> listOf("duo_car_side_lean", "duo_back_to_back_cool", "duo_lean_shoulder")
            else -> listOf("duo_back_to_back_cool", "duo_lean_shoulder")
        }

        3 -> listOf("crew_four_v_formation", "crew_three_standing")

        else -> when (vehicleSubtype) {
            "car" -> {
                val preferPortraitWithCar =
                    zoomRatio >= 1.28f ||
                        (
                            vehicleBox != null && vehicleBox.height >= 0.66f &&
                                vehicleBox.bottom >= 0.95f
                            )
                if (preferPortraitWithCar) {
                    listOf(
                        "her_car_window_portrait",
                        "her_car_hood_casual_lean",
                        "her_street_bag_ootd"
                    )
                } else {
                    listOf(
                        "her_car_hood_casual_lean",
                        "her_car_window_portrait",
                        "her_street_bag_ootd"
                    )
                }
            }

            "bicycle", "scooter_front_angle" -> listOf(
                "her_bicycle_basket_stand",
                "her_street_bag_ootd",
                "her_motorbike_hip_lean"
            )

            else -> if (vehicleBox != null && vehicleBox.height < 0.34f && zoomRatio < 1.35f) {
                listOf(
                    "her_scooter_side_stand_far",
                    "her_motorbike_hip_lean",
                    "her_street_bag_ootd"
                )
            } else {
                listOf(
                    "her_motorbike_hip_lean",
                    "her_scooter_side_stand_far",
                    "her_bicycle_basket_stand"
                )
            }
        }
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

    private data class ObservedPersonScale(
        val cx: Float,
        val headTopY: Float,
        val footBottomY: Float,
        val bodyHeight: Float,
        val isCloseupOrHalfBody: Boolean,
        val isFullBodyOnGround: Boolean
    )

    private fun measureObservedPersonScale(
        detectedObjects: List<DetectedSceneObject>,
        poseLandmarks: List<List<PoseLandmarkPoint>>
    ): ObservedPersonScale? {
        val personBoxes = detectedObjects
            .filter { it.category == "person" && it.score >= 0.42f }
            .sortedByDescending { it.area }
        val validSkeletons = poseLandmarks.filter { it.size >= 29 }
        if (personBoxes.isEmpty() && validSkeletons.isEmpty()) return null

        var minX = 1f
        var maxX = 0f
        var minY = 1f
        var maxY = 0f
        var hasPoints = false
        var anyAnkleVisible = false
        var allKneesLowOrHidden = true

        for (p in validSkeletons) {
            val nose = p[0]
            val lShoulder = p[11]
            val rShoulder = p[12]
            if (nose.visibility >= 0.35f &&
                (lShoulder.visibility >= 0.35f || rShoulder.visibility >= 0.35f)
            ) {
                val shY = if (lShoulder.visibility >= 0.35f && rShoulder.visibility >= 0.35f) {
                    0.5f * (lShoulder.y + rShoulder.y)
                } else if (lShoulder.visibility >= 0.35f) {
                    lShoulder.y
                } else {
                    rShoulder.y
                }
                val crownY = (nose.y - 0.65f * (shY - nose.y).coerceAtLeast(0.03f))
                    .coerceIn(0.02f, 0.90f)
                minY = min(minY, crownY)
            }
            if (p[27].visibility >= 0.40f || p[28].visibility >= 0.40f) {
                anyAnkleVisible = true
            }
            val kneeVisible = p[25].visibility >= 0.35f || p[26].visibility >= 0.35f
            if (kneeVisible && maxOf(p[25].y, p[26].y) < 0.88f) {
                allKneesLowOrHidden = false
            }
            for (pt in p) {
                if (pt.visibility >= 0.32f && pt.x in 0f..1f && pt.y in 0f..1f) {
                    minX = min(minX, pt.x)
                    maxX = max(maxX, pt.x)
                    minY = min(minY, pt.y)
                    maxY = max(maxY, pt.y)
                    hasPoints = true
                }
            }
        }

        // Fuse with EfficientDet person box(es) when available for crisp crown & shoe bounds
        val topBoxes = personBoxes.take(max(1, validSkeletons.size))
        for (b in topBoxes) {
            minX = min(minX, b.left)
            maxX = max(maxX, b.right)
            minY = min(minY, b.top)
            maxY = max(maxY, b.bottom)
            hasPoints = true
        }
        if (!hasPoints) return null

        val cx = (0.5f * (minX + maxX)).coerceIn(0.10f, 0.90f)
        val topY = minY.coerceIn(0.03f, 0.85f)
        val bottomY = (if (anyAnkleVisible) maxY + 0.015f else maxY).coerceIn(topY + 0.12f, 0.99f)
        val spanH = (bottomY - topY).coerceIn(SAFE_MIN_H, 0.95f)
        val spanW = (maxX - minX).coerceAtLeast(0.08f)

        val isCloseup =
            (!anyAnkleVisible && allKneesLowOrHidden && bottomY >= 0.93f && spanH >= 0.46f) ||
                (spanW >= 0.48f && bottomY >= 0.94f && !anyAnkleVisible)
        val isFullBody = !isCloseup && spanH in SAFE_MIN_H..0.96f && bottomY in 0.56f..0.99f

        return ObservedPersonScale(
            cx = cx,
            headTopY = topY,
            footBottomY = bottomY,
            bodyHeight = spanH,
            isCloseupOrHalfBody = isCloseup,
            isFullBodyOnGround = isFullBody
        )
    }

    private fun chooseCleanSideOfVerticalProp(
        propCx: Float,
        obstacles: List<DetectedSceneObject>,
        offsetCx: Float = PROP_LEAN_OFFSET_CX
    ): Float {
        val rightSide = (propCx + offsetCx).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
        val leftSide = (propCx - offsetCx).coerceIn(SAFE_MIN_CX, SAFE_MAX_CX)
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
            1 -> listOf("him_cafe_lean_forward", "him_cafe_hold_cup", "him_cafe_chair_table_sit")

            2 -> listOf("duo_cafe_table_chat", "duo_halfbody_embrace", "duo_portrait_cheek")

            3 -> if (zoomRatio < 1.35f) {
                listOf("crew_cafe_patio_gather", "crew_table_toast", "crew_four_v_formation")
            } else {
                listOf("crew_table_toast", "crew_cafe_patio_gather", "crew_four_v_formation")
            }

            else -> listOf("her_cafe_chin_rest", "her_cafe_hold_cup", "her_window_daydream")
        }

        AffordanceKind.SIT_PROP -> when (subjectGroupCode) {
            1 -> listOf("him_sitting_steps", "him_stairs_elbow_knee", "him_sidewalk_stool_coffee")

            2 -> listOf("duo_bench_sit_chat", "duo_halfbody_embrace")

            3 -> if (topSceneId == "stairs_steps") {
                listOf("crew_stairs_sit_tier", "crew_four_v_formation")
            } else {
                listOf("crew_table_toast", "crew_four_v_formation")
            }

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

                else -> when {
                    isDoorway ->
                        listOf("her_doorway_peek_lean", "her_wall_cross_legs", "her_tree_pole_lean")

                    zoomRatio >= 1.26f ->
                        listOf("her_tree_trunk_peek", "her_tree_pole_lean", "her_doorway_peek_lean")

                    else ->
                        listOf("her_tree_pole_lean", "her_tree_trunk_peek", "her_wall_cross_legs")
                }
            }
        }

        AffordanceKind.FLORAL_GARDEN -> when (subjectGroupCode) {
            1 -> listOf("him_street_crouch_cool", "him_portrait_three_quarter")

            2 -> listOf("duo_bench_sit_chat", "duo_portrait_cheek")

            3 -> listOf("crew_four_v_formation")

            else -> when {
                zoomRatio >= 1.50f ->
                    listOf("her_flower_smell_closeup", "her_bouquet_sun_shield_smile")

                zoomRatio >= 1.22f ->
                    listOf(
                        "her_bouquet_sun_shield_smile",
                        "her_floral_branch_gentle_touch",
                        "her_flower_smell_closeup"
                    )

                else ->
                    listOf(
                        "her_floral_branch_gentle_touch",
                        "her_flower_crouch_touch",
                        "her_bouquet_sun_shield_smile"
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
