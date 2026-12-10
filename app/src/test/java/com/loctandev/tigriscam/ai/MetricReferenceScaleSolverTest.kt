package com.loctandev.tigriscam.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MetricReferenceScaleSolverTest {

    @Test
    fun calibrate_withFarConcreteUtilityPoleWidth_deducesCompactHeightAndFarMeters() {
        val uniformScene = IntArray(64 * 64) { 0xFF8C8C8C.toInt() }
        val farPole = VerticalPropDetection(
            propCx = 0.34f,
            propScore = 0.78f,
            propBaseY = 0.80f,
            propWidthFraction = 0.042f,
            groundLineY = 0.82f
        )
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }

        val result = MetricReferenceScaleSolver.calibrate(
            argbPixels = uniformScene,
            width = 64,
            height = 64,
            detectedObjects = emptyList(),
            verticalProp = farPole,
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.62f,
            targetFootY = 0.80f,
            pitchDeg = 1.5f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )

        assertNotNull(result.primaryRuler)
        assertEquals(ReferenceAnchorKind.CONCRETE_UTILITY_POLE, result.primaryRuler?.kind)
        // Far pole (4.2% width ~ 25cm) pulls an over-tall 0.62 neural guess down below 0.42
        assertTrue(
            "Expected compact far pole height, got ${result.calibratedBodyH}",
            result.calibratedBodyH < 0.42f
        )
        assertTrue(
            "Expected distance > 4.0m, got ${result.estimatedDistanceMeters}",
            result.estimatedDistanceMeters > 4.0f
        )
        assertEquals(
            "tree_pole_pillar",
            DirectorTaxonomy.SCENE_CLASSES[result.refinedTopSceneIndex]
        )
    }

    @Test
    fun calibrate_distinguishesStandardChairFromLowVietnameseSidewalkStool() {
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }
        // Standard backrest chair occupying 26% height -> standing human ~ 2.0x = ~52%
        val standardChair = DetectedSceneObject(
            category = "chair",
            score = 0.82f,
            left = 0.38f,
            top = 0.60f,
            right = 0.56f,
            bottom = 0.86f
        )
        // Compact squat low sidewalk stool occupying 13% height -> standing human ~ 4.5x = ~58%
        val lowStool = DetectedSceneObject(
            category = "chair",
            score = 0.80f,
            left = 0.40f,
            top = 0.75f,
            right = 0.56f,
            bottom = 0.88f
        )

        val stdRes = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(standardChair),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.50f,
            targetFootY = 0.86f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )
        val stoolRes = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(lowStool),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.50f,
            targetFootY = 0.88f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )

        assertEquals(ReferenceAnchorKind.STANDARD_CHAIR_BENCH, stdRes.primaryRuler?.kind)
        assertEquals(ReferenceAnchorKind.LOW_SIDEWALK_STOOL, stoolRes.primaryRuler?.kind)
        assertTrue(stdRes.calibratedBodyH in 0.46f..0.58f)
        assertTrue(stoolRes.calibratedBodyH in 0.50f..0.64f)
    }

    @Test
    fun projectHeightViaGroundHorizon_scalesUpInForegroundAndDownInBackground() {
        val horizonY = 0.45f
        val refFootY = 0.70f
        val refImpliedH = 0.36f

        val foregroundH = MetricReferenceScaleSolver.projectHeightViaGroundHorizon(
            refImpliedH = refImpliedH,
            refFootY = refFootY,
            targetFootY = 0.90f,
            horizonY = horizonY
        )
        val backgroundH = MetricReferenceScaleSolver.projectHeightViaGroundHorizon(
            refImpliedH = refImpliedH,
            refFootY = refFootY,
            targetFootY = 0.58f,
            horizonY = horizonY
        )

        assertTrue("Foreground should scale larger: $foregroundH", foregroundH > 0.58f)
        assertTrue("Background should scale smaller: $backgroundH", backgroundH < 0.24f)
    }

    @Test
    fun calibrate_withTableAndChair_boostsCafeTableSceneAndConsensusScale() {
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }
        val table = DetectedSceneObject(
            category = "dining table",
            score = 0.78f,
            left = 0.25f,
            top = 0.62f,
            right = 0.72f,
            bottom = 0.88f
        )
        val chair = DetectedSceneObject(
            category = "chair",
            score = 0.84f,
            left = 0.16f,
            top = 0.59f,
            right = 0.38f,
            bottom = 0.88f
        )

        val cal = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(table, chair),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.55f,
            targetFootY = 0.88f,
            pitchDeg = -2.0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )

        assertEquals("cafe_table", DirectorTaxonomy.SCENE_CLASSES[cal.refinedTopSceneIndex])
        assertTrue(cal.calibratedBodyH in 0.52f..0.66f)
    }

    @Test
    fun calibrate_whenRealPersonPresent_preservesMeasuredHumanHeightExactly() {
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }
        val cal = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(
                DetectedSceneObject("chair", 0.90f, 0.3f, 0.7f, 0.5f, 0.85f)
            ),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.89f,
            targetFootY = 0.94f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 2,
            rawSceneProbabilities = baseScenes,
            hasRealPersonInFrame = true
        )

        assertEquals(0.89f, cal.calibratedBodyH, 1e-4f)
    }

    @Test
    fun calibrate_foregroundDoorwayPortal_locksDoorwayShopfrontAndCloseTwoMeterScale() {
        val uniformScene = IntArray(64 * 64) { 0xFF5A4030.toInt() }
        val portal = VerticalPropDetection(
            propCx = 0.24f,
            propScore = 0.78f,
            propBaseY = 0.95f,
            propWidthFraction = 0.055f,
            groundLineY = 0.95f,
            hasForegroundDoorwayPortal = true,
            portalLeftJambX = 0.24f,
            portalRightJambX = 0.74f
        )
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }

        val cal = MetricReferenceScaleSolver.calibrate(
            argbPixels = uniformScene,
            width = 64,
            height = 64,
            detectedObjects = emptyList(),
            verticalProp = portal,
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.40f,
            targetFootY = 0.95f,
            pitchDeg = 2.0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )

        assertEquals(ReferenceAnchorKind.DOORWAY_ENTRANCE, cal.primaryRuler?.kind)
        assertEquals(
            "doorway_shopfront",
            DirectorTaxonomy.SCENE_CLASSES[cal.refinedTopSceneIndex]
        )
        assertTrue(
            "Close cafe doorway portal should deduce ~0.62..0.76 human height, got ${cal.calibratedBodyH}",
            cal.calibratedBodyH in 0.60f..0.76f
        )
        assertTrue(
            "Close cafe doorway portal should report ~2.1..2.8m, got ${cal.estimatedDistanceMeters}",
            cal.estimatedDistanceMeters in 2.0f..2.9f
        )
    }

    @Test
    fun calibrate_mislabeledThreeQuarterScooterChair_reclassifiesAsScooterAtCloseSidewalkScale() {
        val baseScenes = MutableList(DirectorTaxonomy.SCENE_CLASSES.size) { 0.02f }
        val vehIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("vehicle_motorbike_side")
        baseScenes[vehIdx] = 0.36f
        val vespaAsChair = DetectedSceneObject(
            category = "chair",
            score = 0.74f,
            left = 0.02f,
            top = 0.24f,
            right = 0.44f,
            bottom = 0.98f
        )

        val cal = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(vespaAsChair),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.22f,
            targetFootY = 0.88f,
            pitchDeg = 2.0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes,
            neuralAffordanceKind = AffordanceKind.VEHICLE_SIDE
        )

        assertEquals(ReferenceAnchorKind.SCOOTER_MOTORBIKE, cal.primaryRuler?.kind)
        assertEquals(
            "vehicle_motorbike_side",
            DirectorTaxonomy.SCENE_CLASSES[cal.refinedTopSceneIndex]
        )
        assertTrue(
            "Close 3/4 Vespa must never report 8.6m, got ${cal.estimatedDistanceMeters}m",
            cal.estimatedDistanceMeters in 1.8f..3.1f
        )
    }

    @Test
    fun recalibrateForPlacedAnchor_seatedOnStool_usesDockedStoolRulerNotSeatedHeight() {
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }
        // Low 0.36m plastic stool occupying 21% of frame height -> ~1.8m from camera
        val stool = DetectedSceneObject("chair", 0.80f, 0.58f, 0.60f, 0.80f, 0.81f)
        val initial = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(stool),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.50f,
            targetFootY = 0.82f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )
        // Seated silhouette is much shorter than a standing body (h = 0.46, feet at ~0.83)
        val seatedAnchor = NormalizedAnchor(cx = 0.68f, cy = 0.62f, h = 0.46f)
        val recal = MetricReferenceScaleSolver.recalibrateForPlacedAnchor(
            initialCalibration = initial,
            placedAnchor = seatedAnchor,
            primaryPropLabel = "low_sidewalk_stool",
            verticalProp = VerticalPropDetection(),
            detectedObjects = listOf(stool),
            argbPixels = null,
            width = 0,
            height = 0,
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertTrue(
            "Docked stool ruler should give ~1.4..2.4m, got ${recal.estimatedDistanceMeters}",
            recal.estimatedDistanceMeters in 1.4f..2.4f
        )
    }

    @Test
    fun analyzeMirrorReflectionOptics_deducesMirrorHeightFromReflectedPlantAndPlacesUserInFront() {
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }
        // Tall lobby floor mirror (`c04`): topY = 0.16, bottomY = 0.84 (`mép dưới gương`)
        val mirrorProp = VerticalPropDetection(
            hasFullLengthMirrorFrame = true,
            portalLeftJambX = 0.34f,
            portalRightJambX = 0.65f,
            mirrorTopY = 0.16f,
            mirrorBottomY = 0.84f
        )
        // Reflected hallway potted tree (`~1.08m`) touching reflected floor at y = 0.62
        val reflectedHallwayPlant = DetectedSceneObject(
            category = "potted plant",
            score = 0.72f,
            left = 0.54f,
            top = 0.495f,
            right = 0.61f,
            bottom = 0.62f
        )

        val optics1x = MetricReferenceScaleSolver.analyzeMirrorReflectionOptics(
            verticalProp = mirrorProp,
            detectedObjects = listOf(reflectedHallwayPlant),
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertTrue(
            "Reflected plant should deduce tall ~2.3..2.75m lobby mirror, got ${optics1x.mirrorHeightMeters}",
            optics1x.mirrorHeightMeters in 2.30f..2.75f
        )
        assertTrue(
            "Subject must stand on real floor IN FRONT OF mép gương (>= 0.84), got ${optics1x.reflectedFootY}",
            optics1x.reflectedFootY >= 0.845f
        )
        assertTrue(
            "Standing bodyH at 1.0x in front of tall 2.5m mirror should be ~0.44..0.58, got ${optics1x.reflectedHumanBodyH}",
            optics1x.reflectedHumanBodyH in 0.44f..0.58f
        )
        assertTrue(optics1x.mirrorBadgeVi.contains("Kính ~"))

        // Smaller bedroom mirror where a reflected 1.08m plant near the glass occupies more height
        val bedroomPlant = DetectedSceneObject(
            category = "potted plant",
            score = 0.75f,
            left = 0.48f,
            top = 0.46f,
            right = 0.60f,
            bottom = 0.73f
        )
        val bedroomOptics = MetricReferenceScaleSolver.analyzeMirrorReflectionOptics(
            verticalProp = mirrorProp,
            detectedObjects = listOf(bedroomPlant),
            subjectGroupCode = 0,
            zoomRatio = 1.0f
        )
        assertTrue(
            "Closer/larger reflected plant should deduce shorter bedroom mirror than tall lobby mirror",
            bedroomOptics.mirrorHeightMeters < optics1x.mirrorHeightMeters
        )

        // Zoom-invariant mirror height & camera distance at 1.4x and 1.65x
        val optics16x = MetricReferenceScaleSolver.analyzeMirrorReflectionOptics(
            verticalProp = mirrorProp.copy(
                portalLeftJambX = 0.24f,
                portalRightJambX = 0.76f,
                mirrorTopY = 0.0f,
                mirrorBottomY = 0.98f,
                reflectedPlantTopY = 0.492f,
                reflectedPlantFootY = 0.692f
            ),
            detectedObjects = emptyList(),
            subjectGroupCode = 0,
            zoomRatio = 1.65f
        )
        assertEquals(optics1x.mirrorHeightMeters, optics16x.mirrorHeightMeters, 0.35f)
        assertTrue(optics16x.isCloseHalfBodyMirror)

        val zoomedMirror14x = mirrorProp.copy(
            portalLeftJambX = 0.27f,
            portalRightJambX = 0.71f,
            mirrorTopY = 0.0f,
            mirrorBottomY = 0.96f,
            reflectedPlantTopY = 0.492f,
            reflectedPlantFootY = 0.668f
        )
        val cal = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = emptyList(),
            verticalProp = zoomedMirror14x,
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.56f,
            targetFootY = 0.96f,
            pitchDeg = 0f,
            zoomRatio = 1.4f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )
        assertEquals(
            "mirror_elevator_indoor",
            DirectorTaxonomy.SCENE_CLASSES[cal.refinedTopSceneIndex]
        )
        assertTrue(
            "Subject distance in front of mirror must stay ~2.2..4.2m (never 8.1m!), got ${cal.estimatedDistanceMeters}",
            cal.estimatedDistanceMeters in 2.2f..4.2f
        )
    }

    @Test
    fun calibrate_crowdedMultiObjectNearMidFarScene_isolatesDepthLayerAndEnforcesMonotonicity() {
        val baseScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { 1f / 20f }
        // 5 simultaneous objects at 3 distinct depth layers:
        // - Foreground (~2.3m): chair at footY = 0.90 (h = 0.36 -> implied human ~0.72)
        // - Midground (~4.0m): motorcycle at footY = 0.74 (h = 0.28 -> implied human ~0.41)
        // - Far background (~7.5m): car, potted plant, and bench around footY = 0.58..0.61
        val fgChair = DetectedSceneObject("chair", 0.74f, 0.22f, 0.54f, 0.44f, 0.90f)
        val midScooter = DetectedSceneObject("motorcycle", 0.82f, 0.54f, 0.46f, 0.74f, 0.74f)
        val farCar = DetectedSceneObject("car", 0.90f, 0.08f, 0.42f, 0.36f, 0.61f)
        val farPlant = DetectedSceneObject("potted plant", 0.88f, 0.62f, 0.48f, 0.72f, 0.60f)
        val farBench = DetectedSceneObject("bench", 0.86f, 0.76f, 0.48f, 0.94f, 0.59f)

        val crowdedAll = listOf(fgChair, midScooter, farCar, farPlant, farBench)
        val fgCal = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = crowdedAll,
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.42f,
            targetFootY = 0.90f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )
        val midOnlyCal = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(midScooter, farCar, farPlant, farBench),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.42f,
            targetFootY = 0.74f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )
        val farOnlyCal = MetricReferenceScaleSolver.calibrate(
            argbPixels = null,
            width = 0,
            height = 0,
            detectedObjects = listOf(farCar, farPlant, farBench),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.42f,
            targetFootY = 0.60f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = baseScenes
        )

        assertTrue(
            "Foreground subject must NOT be shrunk by 3 high-score background objects: got ${fgCal.calibratedBodyH}",
            fgCal.calibratedBodyH >= 0.56f
        )
        assertTrue(
            "Strict near-to-far depth monotonicity required (fg=${fgCal.calibratedBodyH}, mid=${midOnlyCal.calibratedBodyH}, far=${farOnlyCal.calibratedBodyH})",
            fgCal.calibratedBodyH > midOnlyCal.calibratedBodyH &&
                midOnlyCal.calibratedBodyH > farOnlyCal.calibratedBodyH
        )
    }
}
