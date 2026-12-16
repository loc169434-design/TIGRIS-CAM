package com.loctandev.tigriscam.ai

import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.ui.pose.POSE_MIN_HEIGHT_FRACTION
import com.loctandev.tigriscam.ui.pose.computePoseOverlayBounds
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression test suite verifying all 5 real-world 3D geometry, object-docking, metric scale, and
 * extreme-angle veto fixes (`TigrisDirectorNet v24`):
 * 1. `v6_03_tet_wooden_chair_tea_table` — 3D right backrest faces LEFT (`isMirrored = false`),
 *    never flipped backwards into the right side tea-table!
 * 2. `c01_him_coffee_table_laptop` — open-leg table + right bentwood chair routes to seated
 *    `him_cafe_chair_table_sit` (`h in 0.50..0.58`), plus unboxed cafe chair recovery & `0.58m`
 *    waist-up tabletop torso cap (`drawWidthNorm <= 0.62 * table.width`).
 * 3. `v6_06_sunset_golden_beach_coast` — `waterfront_beach` under glare/backlight selects
 *    `duo_beach_sunset_stroll` / `her_beach_wave_walk_back` at wide coastal scale (`0.23..0.30`)
 *    walking on the sandy side (`cx in 0.65..0.73, footY in 0.80..0.85`).
 * 4. Statue / Plaza downward tilt (`-48°`) — `isTrueCloseGroundSurface` vetoes floating shoes on
 *    statues/buildings/sky (`DeadZoneTriageMode.NORMAL`) while activating on real stone tile floors.
 * 5. `13_pole_far_8m` — 12% min height floor, rolling-shutter false-stair rejection, sidewalk pole
 *    base (`0.73..0.77`), 30th-percentile bare concrete pole width, and ground-floor `mái tôn`
 *    awning ceiling (`h in 0.19..0.25`, head well below ground-floor awning).
 */
class V24RealWorldPhysicsFiveBugsTest {

    @Test
    fun bug1_tetWoodenChairWithSideTeaTable_facesForwardLeftAndSitsUnmirroredInSeatPocket() {
        val w = 224
        val h = 224
        val syntheticV603 = synthesizeTetWoodenChairAndSideTeaTable(w, h)
        val chairBox = DetectedSceneObject("chair", 0.54f, 0.397f, 0.473f, 0.719f, 0.737f)
        val sideTeaTable =
            DetectedSceneObject("dining table", 0.33f, 0.612f, 0.580f, 0.955f, 0.812f)
        val blossomVase = DetectedSceneObject("vase", 0.71f, 0.790f, 0.518f, 0.862f, 0.603f)
        val detections = listOf(chairBox, sideTeaTable, blossomVase)

        val facesLeft = ObjectContactDocker.inferSeatFacesLeft(
            argbPixels = syntheticV603,
            width = w,
            height = h,
            detectedObjects = detections
        )
        assertEquals(
            "Carved armchair with tall right backrest must face LEFT ignoring right side tea-table",
            true,
            facesLeft
        )

        // Also verify unboxed wooden chair recovery when EfficientDet only boxes table + vase
        val upgraded = ObjectContactDocker.upgradeMislabeledScooterDetections(
            argbPixels = syntheticV603,
            width = w,
            height = h,
            detectedObjects = listOf(sideTeaTable, blossomVase)
        )
        val recoveredChair = upgraded.firstOrNull { it.category == "chair" }
        assertNotNull("Expected unboxed dark wooden armchair to be recovered", recoveredChair)
        assertTrue(recoveredChair!!.left in 0.36f..0.64f)
        assertTrue(recoveredChair.top in 0.32f..0.50f)
        assertTrue(recoveredChair.bottom in 0.73f..0.82f)

        val docked = ObjectContactDocker.dockPoseToScene(
            poseId = "her_aodai_wooden_chair_tea",
            baseAnchor = NormalizedAnchor(cx = 0.54f, cy = 0.60f, h = 0.48f),
            affordanceKind = AffordanceKind.TABLE_INTERACT,
            detectedObjects = detections,
            verticalPropCx = null,
            neuralBodyH = 0.46f,
            seatFacesLeft = facesLeft
        )
        assertEquals(
            "her_aodai_wooden_chair_tea must NOT mirror when chair faces LEFT",
            false,
            docked.isMirrored
        )
        val spec = ObjectContactDocker.specForPose("her_aodai_wooden_chair_tea")!!
        assertEquals(0.73f, spec.contactU, 1e-4f)
        assertEquals(0.58f, spec.contactV, 1e-4f)
        assertEquals(NativePropSide.RIGHT, spec.nativeSide)

        // Optional verification on exact real v6_03 JPEG (both uncropped and 0.70f crop!)
        for (vp in listOf(null, 0.70f)) {
            loadReferenceArgb224(REF_V6_03_PATH, viewportAspect = vp)?.let { realPixels ->
                val realFacesLeft = ObjectContactDocker.inferSeatFacesLeft(
                    argbPixels = realPixels,
                    width = w,
                    height = h,
                    detectedObjects = detections
                )
                assertEquals(true, realFacesLeft)
            }
        }
    }

    @Test
    fun bug2_cafeOpenLegTableWithLaptopAndSideChair_docksSeatedHimAtProportionalChairScale() {
        val w = 224
        val h = 224
        val syntheticC01 = synthesizeCafeLaptopTableWithRightBentwoodChair(w, h)
        val laptop = DetectedSceneObject("laptop", 0.744f, 0.183f, 0.357f, 0.518f, 0.540f)
        val openLegTable =
            DetectedSceneObject("dining table", 0.611f, 0.027f, 0.411f, 0.786f, 0.973f)
        val latteBowl = DetectedSceneObject("bowl", 0.431f, 0.536f, 0.482f, 0.656f, 0.536f)
        val bentwoodChair = DetectedSceneObject("chair", 0.685f, 0.576f, 0.402f, 0.835f, 0.897f)

        // 1.Even when chair box is omitted, upgradeMislabeledScooterDetections recovers right chair
        val recovered = ObjectContactDocker.upgradeMislabeledScooterDetections(
            argbPixels = syntheticC01,
            width = w,
            height = h,
            detectedObjects = listOf(laptop, openLegTable, latteBowl)
        )
        assertTrue(
            "Expected unboxed adjacent right-side cafe chair to be detected",
            recovered.any { it.category == "chair" && it.centerX > 0.58f && it.bottom >= 0.72f }
        )

        // 2. Open-leg table (bottom = 0.973, area = 0.427, top = 0.411) + side chair routes to
        // seated him_cafe_chair_table_sit facing LEFT at h ~ 0.48..0.58 (NEVER 0.78 torso!)
        val allC01Objects = listOf(laptop, openLegTable, latteBowl, bentwoodChair)
        val sol = SpatialAffordanceSolver.solve(
            detectedObjects = allC01Objects,
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(cx = 0.50f, cy = 0.58f, h = 0.62f),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("him_cafe_lean_forward", "him_bookstore_browse"),
            topSceneId = "cafe_table",
            topSceneScore = 0.68f,
            subjectGroupCode = 1,
            zoomRatio = 1.0f,
            argbPixels = syntheticC01,
            frameWidth = w,
            frameHeight = h
        )
        assertEquals(AffordanceKind.TABLE_INTERACT, sol.affordanceKind)
        assertEquals("bistro_chair_table", sol.primaryPropLabel)
        assertEquals("him_cafe_chair_table_sit", sol.rankedPoseIds.first())
        assertTrue(
            "Seated cafe chair-at-table height must stay in 0.48..0.59, got ${sol.anchor.h}",
            sol.anchor.h in 0.48f..0.59f
        )

        val himSpec = ObjectContactDocker.specForPose("him_cafe_chair_table_sit")!!
        assertEquals(0.78f, himSpec.contactU, 1e-4f)
        assertEquals(0.56f, himSpec.contactV, 1e-4f)

        // 3. Genuine close-up tabletop with NO side chair: true 0.58m waist-up torso scale and
        // width strictly <= 0.62 * table.width (NEVER wider than table!)
        val closeTableOnly =
            DetectedSceneObject("dining table", 0.78f, 0.14f, 0.48f, 0.76f, 0.96f)
        val closeLaptopOnly = DetectedSceneObject("laptop", 0.80f, 0.22f, 0.34f, 0.56f, 0.54f)
        val dockedTorso = ObjectContactDocker.dockPoseToScene(
            poseId = "him_cafe_lean_forward",
            baseAnchor = NormalizedAnchor(cx = 0.45f, cy = 0.62f, h = 0.78f),
            affordanceKind = AffordanceKind.BOOK_WORKSPACE,
            detectedObjects = listOf(closeTableOnly, closeLaptopOnly),
            verticalPropCx = null,
            neuralBodyH = 0.78f,
            viewportAspect = 0.68f
        )
        val torsoSpec = ObjectContactDocker.specForPose("him_cafe_lean_forward")!!
        val drawWidthNorm = dockedTorso.anchor.h * (torsoSpec.pngAspect / 0.68f)
        assertTrue(
            "Waist-up torso width ($drawWidthNorm) must never exceed 0.62 * table.width (${closeTableOnly.width * 0.62f})",
            drawWidthNorm <= closeTableOnly.width * 0.62f + 1e-3f
        )
        assertTrue(
            "Waist-up torso pngH must use 0.58m torso scale (<= 0.58), got ${dockedTorso.anchor.h}",
            dockedTorso.anchor.h <= 0.58f
        )

        for (vp in listOf(null, 0.70f)) {
            loadReferenceArgb224(REF_C01_PATH, viewportAspect = vp)?.let { realC01 ->
                val realRecovered = ObjectContactDocker.upgradeMislabeledScooterDetections(
                    argbPixels = realC01,
                    width = w,
                    height = h,
                    detectedObjects = listOf(laptop, openLegTable, latteBowl)
                )
                assertTrue(realRecovered.any { it.category == "chair" && it.centerX > 0.56f })
            }
        }
    }

    @Test
    fun bug3_wideSunsetBeachCoast_calibratesEnvironmentalScaleAndSelectsBarefootShorelineStroll() {
        val w = 224
        val h = 224
        val beachPixels = synthesizeWideSunsetBeachShoreline(w, h)
        val beachIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("waterfront_beach")
        val rawScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { idx ->
            if (idx == beachIdx) 0.55f else 0.02f
        }

        val cal = MetricReferenceScaleSolver.calibrate(
            argbPixels = beachPixels,
            width = w,
            height = h,
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.56f,
            targetFootY = 0.82f,
            pitchDeg = 0f,
            zoomRatio = 1.0f,
            subjectGroupCode = 2,
            rawSceneProbabilities = rawScenes
        )
        assertEquals(
            "waterfront_beach",
            DirectorTaxonomy.SCENE_CLASSES[cal.refinedTopSceneIndex]
        )
        assertTrue(
            "Wide sunset beach must calibrate bodyH into 0.23..0.30 (not 0.56!), got ${cal.calibratedBodyH}",
            cal.calibratedBodyH in 0.23f..0.30f
        )
        assertTrue(
            "Wide sunset beach distance should be ~6.0..9.5m, got ${cal.estimatedDistanceMeters}",
            cal.estimatedDistanceMeters in 6.0f..9.8f
        )

        val spatial = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = VerticalPropDetection(),
            neuralAnchor = NormalizedAnchor(
                cx = 0.48f,
                cy = 0.82f - 0.5f * cal.calibratedBodyH,
                h = cal.calibratedBodyH
            ),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("duo_walking_look_each", "duo_holding_hands"),
            topSceneId = "waterfront_beach",
            topSceneScore = 0.72f,
            subjectGroupCode = 2,
            zoomRatio = 1.0f,
            argbPixels = beachPixels,
            frameWidth = w,
            frameHeight = h
        )
        assertEquals("duo_beach_sunset_stroll", spatial.rankedPoseIds.first())
        assertTrue(
            "Beach couple must stand on right sandy shore (0.64..0.74), got ${spatial.anchor.cx}",
            spatial.anchor.cx in 0.64f..0.74f
        )
        val footY = spatial.anchor.cy + 0.463f * spatial.anchor.h
        assertTrue(
            "Beach couple footY must land on wet sand (0.79..0.86), got $footY",
            footY in 0.79f..0.86f
        )

        // Verify HARSH_SUN_GLARE & HARSH_BACKLIGHT keep beach poses instead of winter-jacket street walk
        val glareOutput = DirectorFrameOutput(
            timestampMs = 1_000L,
            topSceneId = "waterfront_beach",
            topSceneScore = 0.75f,
            sceneScores = cal.refinedSceneProbabilities,
            shotScale = DirectorShotScale.FULL_BODY,
            shotScaleScore = 0.85f,
            topPoseIds = spatial.rankedPoseIds,
            topPoseScores = listOf(0.82f, 0.70f, 0.60f),
            recommendedFilterId = "tiger_gold_200",
            recommendedFilterScore = 0.78f,
            deltaPitchDeg = 0f,
            deltaRollDeg = 0f,
            deltaZoomLog2 = 0f,
            anchor = spatial.anchor,
            poseMatchScore = 0f,
            perception = MediaPipePerception(),
            autoShutterStatus = AutoShutterStatus(),
            inferenceLatencyMs = 5f,
            aiFps = 12f,
            isThrottled = false,
            affordanceKind = AffordanceKind.FREE_STANDING,
            primaryPropLabel = spatial.primaryPropLabel,
            lightingReport = SceneLightingReport(
                condition = LightingCondition.HARSH_SUN_GLARE,
                glareHotspotX = 0.50f
            ),
            neuralBodyH = cal.calibratedBodyH,
            estimatedDistanceMeters = cal.estimatedDistanceMeters
        )
        val duoGlarePlan = SceneCameraDirectorSolver.solve(
            output = glareOutput,
            currentPitchDeg = 1.5f,
            currentRollDeg = 0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.DUO
        )
        assertEquals("duo_beach_sunset_stroll", duoGlarePlan.recommendedPoseId)
        assertTrue(duoGlarePlan.groundedAnchor.h in 0.23f..0.33f)

        val herGlarePlan = SceneCameraDirectorSolver.solve(
            output = glareOutput,
            currentPitchDeg = 1.5f,
            currentRollDeg = 0f,
            isSensorAvailable = true,
            currentZoomRatio = 1.0f,
            minZoomRatio = 0.6f,
            maxZoomRatio = 2.4f,
            preferredCategory = PoseCategory.HER
        )
        assertEquals("her_beach_wave_walk_back", herGlarePlan.recommendedPoseId)

        for (vp in listOf(null, 0.70f)) {
            loadReferenceArgb224(REF_V6_06_PATH, viewportAspect = vp)?.let { realBeach ->
                val realCal = MetricReferenceScaleSolver.calibrate(
                    argbPixels = realBeach,
                    width = w,
                    height = h,
                    detectedObjects = emptyList(),
                    verticalProp = VerticalPropDetection(),
                    perspectiveGeometry = PerspectiveGeometry(),
                    neuralBodyH = 0.56f,
                    targetFootY = 0.82f,
                    pitchDeg = 0f,
                    zoomRatio = 1.0f,
                    subjectGroupCode = 2,
                    rawSceneProbabilities = rawScenes
                )
                assertTrue(
                    "Real v6_06 beach scale must be in 0.23..0.30, got ${realCal.calibratedBodyH}",
                    realCal.calibratedBodyH in 0.23f..0.30f
                )
            }
        }
    }

    @Test
    fun bug4_downwardPitchOnStatueFountainVsTrueStoneFloor_vetoesStatueAndAllowsTrueFloor() {
        val w = 128
        val h = 128
        val statuePlazaPixels = synthesizeFountainStatueAndFacadeWithSky(w, h)
        assertFalse(
            "Fountain statue + palazzo + sky must NEVER classify as close ground surface",
            DeadZoneAndExtremeAngleSolver.isTrueCloseGroundSurface(
                argbPixels = statuePlazaPixels,
                width = w,
                height = h,
                detectedObjects = emptyList(),
                topSceneId = "open_plaza"
            )
        )
        val statueTriage = DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
            argbPixels = statuePlazaPixels,
            width = w,
            height = h,
            pitchDeg = -48.0f,
            rollDeg = 0f,
            subjectGroupCode = 3,
            detectedObjects = emptyList(),
            affordanceKind = AffordanceKind.FREE_STANDING,
            obstacleCoverage = 0f,
            estimatedDistanceMeters = 5.0f,
            topSceneId = "open_plaza"
        )
        assertEquals(DeadZoneTriageMode.NORMAL, statueTriage.mode)
        assertFalse(statueTriage.isCloseGroundSurfaceFrame)

        // Even with 0% sky (tight downward crop onto dark brick wall + white statue + green basin):
        val noSkyStatuePixels = synthesizeNoSkyStatueOnFountainBasin(w, h)
        val noSkyStatueTriage = DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
            argbPixels = noSkyStatuePixels,
            width = w,
            height = h,
            pitchDeg = -48.0f,
            rollDeg = 0f,
            subjectGroupCode = 3,
            detectedObjects = emptyList(),
            affordanceKind = AffordanceKind.FREE_STANDING,
            obstacleCoverage = 0f,
            estimatedDistanceMeters = 4.5f,
            topSceneId = "open_plaza"
        )
        assertEquals(DeadZoneTriageMode.NORMAL, noSkyStatueTriage.mode)

        // Real top-down stone tile pavement at -48 deg -> activates GROUND_OVERHEAD_CREATIVE!
        val stoneTileFloor = synthesizeContinuousStoneTileFloor(w, h)
        assertTrue(
            "Continuous top-down stone tile floor must pass isTrueCloseGroundSurface",
            DeadZoneAndExtremeAngleSolver.isTrueCloseGroundSurface(
                argbPixels = stoneTileFloor,
                width = w,
                height = h,
                detectedObjects = emptyList(),
                topSceneId = "open_plaza"
            )
        )
        // Even if stone block mortar joints trigger stairRiserCount >= 4 & verticalProp.isDetected
        // under `0.70f` crop (`real_stone_floor.jpg`), pixel continuity still recognizes true floor!
        val mortarProp = VerticalPropDetection(
            propCx = 0.50f,
            propScore = 0.52f,
            propBaseY = 0.90f,
            propWidthFraction = 0.03f,
            stairRiserCount = 5
        )
        val floorTriage = DeadZoneAndExtremeAngleSolver.analyzeAndSolve(
            argbPixels = stoneTileFloor,
            width = w,
            height = h,
            pitchDeg = -48.0f,
            rollDeg = 0f,
            subjectGroupCode = 3,
            detectedObjects = emptyList(),
            affordanceKind = AffordanceKind.FREE_STANDING,
            obstacleCoverage = 0f,
            estimatedDistanceMeters = 1.4f,
            topSceneId = "open_plaza",
            verticalProp = mortarProp
        )
        assertEquals(DeadZoneTriageMode.GROUND_OVERHEAD_CREATIVE, floorTriage.mode)
        assertEquals("crew_ground_shoe_circle", floorTriage.recommendedPoseId)
    }

    @Test
    fun bug5_far8mUtilityPoleInFrontOfShophouse_rejectsShutterStairsAndScalesBelowGroundAwning() {
        assertEquals(0.12f, POSE_MIN_HEIGHT_FRACTION, 1e-4f)
        val tinyBounds = computePoseOverlayBounds(
            viewportWidthPx = 1080f,
            viewportHeightPx = 1920f,
            bitmapWidth = 400,
            bitmapHeight = 1280,
            heightFraction = 0.14f,
            anchorCx = 0.50f,
            anchorCy = 0.68f,
            topInsetPx = 80f,
            bottomInsetPx = 20f,
            sideInsetPx = 24f
        )
        assertNotNull(tinyBounds)
        assertEquals(0.14f, tinyBounds!!.heightPx / 1920f, 0.01f)

        // Verify hallucinated MediaPipe PoseLandmarker skeleton on an empty utility pole + cable box
        // (`OBJECTS: NONE, faces = 0`) is scrubbed to `personCount = 0`!
        val fakePoleLandmarks = List(33) { idx ->
            PoseLandmarkPoint(
                x = if (idx % 2 == 0) 0.49f else 0.51f,
                y = 0.42f + (idx * 0.01f),
                visibility = 0.86f,
                presence = 0.85f
            )
        }
        val scrubbed = OnDeviceDirectorEngine.sanitizeHallucinatedPolePosePerception(
            perception = MediaPipePerception(
                personCount = 1,
                poseLandmarks = listOf(fakePoleLandmarks),
                detectedFaceCount = 0,
                detectedObjects = emptyList()
            ),
            propDetection = VerticalPropDetection(
                propCx = 0.50f,
                propScore = 0.55f,
                propBaseY = 0.83f,
                propWidthFraction = 0.05f
            )
        )
        assertEquals(0, scrubbed.personCount)
        assertTrue(scrubbed.poseLandmarks.isEmpty())

        val w = 224
        val h = 224
        val pole8mPixels = synthesizeFar8mShophousePoleWithShutterAndAwning(w, h)
        val prop = VerticalPropAnalyzer.analyzePixels(pole8mPixels, w, h)
        assertTrue("Expected 8m pole to be detected", prop.isDetected)
        assertEquals(0.50f, prop.propCx ?: 0f, 0.05f)
        assertEquals(
            "Ground-floor corrugated rolling shutter ribs must NOT be counted as stairs!",
            0,
            prop.stairRiserCount
        )
        assertTrue(
            "Pole base must stop on sidewalk (0.72..0.78) above curb/asphalt, got ${prop.propBaseY}",
            prop.propBaseY in 0.72f..0.78f
        )
        assertTrue(
            "30th-percentile bare pole shaft width must ignore wider electrical boxes (<=0.055), got ${prop.propWidthFraction}",
            prop.propWidthFraction in 0.032f..0.055f
        )

        val stairIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("stairs_steps")
        val poleIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("tree_pole_pillar")
        val rawScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { idx ->
            when (idx) {
                poleIdx -> 0.24f
                stairIdx -> 0.16f
                else -> 0.03f
            }
        }
        val cal = MetricReferenceScaleSolver.calibrate(
            argbPixels = pole8mPixels,
            width = w,
            height = h,
            detectedObjects = emptyList(),
            verticalProp = prop,
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.38f,
            targetFootY = 0.84f,
            pitchDeg = 0.5f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = rawScenes
        )
        val refinedTopScene = DirectorTaxonomy.SCENE_CLASSES[cal.refinedTopSceneIndex]
        assertFalse(
            "SCENE must NEVER misclassify rolling shutter as stairs_steps, got $refinedTopScene",
            refinedTopScene == "stairs_steps"
        )
        assertTrue(
            "8m pole calibratedBodyH must sit below ground-floor awning (0.17..0.24), got ${cal.calibratedBodyH}",
            cal.calibratedBodyH in 0.17f..0.24f
        )

        val sol = SpatialAffordanceSolver.solve(
            detectedObjects = emptyList(),
            verticalProp = prop,
            neuralAnchor = NormalizedAnchor(
                cx = 0.50f,
                cy = prop.propBaseY - 0.5f * cal.calibratedBodyH,
                h = cal.calibratedBodyH
            ),
            anchorHeatmap49 = null,
            neuralTopPoseIds = listOf("her_tree_pole_lean"),
            topSceneId = refinedTopScene,
            topSceneScore = 0.52f,
            subjectGroupCode = 0,
            zoomRatio = 1.0f,
            argbPixels = pole8mPixels,
            frameWidth = w,
            frameHeight = h
        )
        assertEquals(AffordanceKind.VERTICAL_LEAN, sol.affordanceKind)
        assertEquals("her_tree_pole_lean", sol.rankedPoseIds.first())
        assertTrue(
            "Final docked anchor.h on 8m pole must be in 0.19..0.25 (well below Lầu 1!), got ${sol.anchor.h}",
            sol.anchor.h in 0.19f..0.25f
        )
        val shoeY = sol.anchor.cy + 0.461f * sol.anchor.h
        val headY = sol.anchor.cy - 0.463f * sol.anchor.h
        assertTrue("Shoes must stand on sidewalk (0.72..0.78), got $shoeY", shoeY in 0.72f..0.78f)
        assertTrue("Head ($headY) must stay below ground-floor awning (y=0.51)", headY >= 0.51f)

        // Also test when neural `metric_ref_out` fires a false-positive STAIR_RISER_FLIGHT logit
        // on corrugated rolling-shutter ribs AND raw `stairs_steps` probability is elevated (28%)!
        val facadeIdx = DirectorTaxonomy.SCENE_CLASSES.indexOf("wall_facade")
        val shutterConfusedScenes = List(DirectorTaxonomy.SCENE_CLASSES.size) { idx ->
            when (idx) {
                stairIdx -> 0.28f
                poleIdx -> 0.19f
                facadeIdx -> 0.16f
                else -> 0.02f
            }
        }
        val shutterConfusedMetricRef =
            FloatArray(MetricReferenceScaleSolver.METRIC_REF_OUT_DIM) { -4f }
        shutterConfusedMetricRef[ReferenceAnchorKind.STAIR_RISER_FLIGHT.index] = 2.4f
        shutterConfusedMetricRef[ReferenceAnchorKind.CROSSWALK_STRIPE_BAND.index] = 2.0f
        shutterConfusedMetricRef[MetricReferenceScaleSolver.REF_CLASS_COUNT] = 0.50f
        shutterConfusedMetricRef[MetricReferenceScaleSolver.REF_CLASS_COUNT + 1] = 0.82f
        shutterConfusedMetricRef[MetricReferenceScaleSolver.REF_CLASS_COUNT + 2] = 0.04f
        shutterConfusedMetricRef[MetricReferenceScaleSolver.REF_CLASS_COUNT + 3] = 0.28f
        shutterConfusedMetricRef[MetricReferenceScaleSolver.REF_CLASS_COUNT + 4] = 0.62f

        val confusedCal = MetricReferenceScaleSolver.calibrate(
            argbPixels = pole8mPixels,
            width = w,
            height = h,
            detectedObjects = emptyList(),
            verticalProp = prop,
            perspectiveGeometry = PerspectiveGeometry(),
            neuralBodyH = 0.36f,
            targetFootY = 0.84f,
            pitchDeg = 0.5f,
            zoomRatio = 1.0f,
            subjectGroupCode = 0,
            rawSceneProbabilities = shutterConfusedScenes,
            metricRefOut20 = shutterConfusedMetricRef
        )
        val confusedTopScene = DirectorTaxonomy.SCENE_CLASSES[confusedCal.refinedTopSceneIndex]
        assertTrue(
            "Expected tree_pole_pillar/wall_facade despite neural stair logit, got $confusedTopScene",
            confusedTopScene in setOf("tree_pole_pillar", "wall_facade")
        )

        // Run against exact real 13_pole_far_8m.jpg under Pixel_10 `0.70f` `ContentScale.Crop`!
        loadReferenceArgb224(REF_13_POLE_PATH, viewportAspect = 0.70f)?.let { croppedPole ->
            val croppedProp = VerticalPropAnalyzer.analyzePixels(croppedPole, w, h)
            assertTrue(croppedProp.isDetected)
            assertEquals(0, croppedProp.stairRiserCount)
            assertTrue(
                "0.70f-cropped 13_pole_far_8m propBaseY must reach sidewalk base (0.80..0.86), " +
                    "got ${croppedProp.propBaseY}",
                croppedProp.propBaseY in 0.80f..0.86f
            )
            val croppedCal = MetricReferenceScaleSolver.calibrate(
                argbPixels = croppedPole,
                width = w,
                height = h,
                detectedObjects = emptyList(),
                verticalProp = croppedProp,
                perspectiveGeometry = PerspectiveGeometry(),
                neuralBodyH = 0.36f,
                targetFootY = 0.84f,
                pitchDeg = 0.5f,
                zoomRatio = 1.0f,
                subjectGroupCode = 0,
                rawSceneProbabilities = shutterConfusedScenes,
                metricRefOut20 = shutterConfusedMetricRef
            )
            val croppedTopScene = DirectorTaxonomy.SCENE_CLASSES[croppedCal.refinedTopSceneIndex]
            assertTrue(
                "Live Pixel_10 SCENE must be tree_pole_pillar/wall_facade, got $croppedTopScene",
                croppedTopScene in setOf("tree_pole_pillar", "wall_facade")
            )
            val croppedSol = SpatialAffordanceSolver.solve(
                detectedObjects = emptyList(),
                verticalProp = croppedProp,
                neuralAnchor = NormalizedAnchor(
                    cx = 0.50f,
                    cy = croppedProp.propBaseY - 0.5f * croppedCal.calibratedBodyH,
                    h = croppedCal.calibratedBodyH
                ),
                anchorHeatmap49 = null,
                neuralTopPoseIds = listOf("her_tree_pole_lean"),
                topSceneId = croppedTopScene,
                topSceneScore = 0.55f,
                subjectGroupCode = 0,
                zoomRatio = 1.0f
            )
            assertEquals("her_tree_pole_lean", croppedSol.rankedPoseIds.first())
            assertTrue(
                "Live Pixel_10 0.70f-cropped anchor.h must be in 0.19..0.25, got ${croppedSol.anchor.h}",
                croppedSol.anchor.h in 0.19f..0.25f
            )
            val croppedShoeY = croppedSol.anchor.cy + 0.461f * croppedSol.anchor.h
            val croppedHeadY = croppedSol.anchor.cy - 0.463f * croppedSol.anchor.h
            assertTrue(
                "Live Pixel_10 shoes must plant at sidewalk base (0.80..0.86), got $croppedShoeY",
                croppedShoeY in 0.80f..0.86f
            )
            assertTrue(
                "Live Pixel_10 head ($croppedHeadY) must stay below mái tôn awning (0.54)",
                croppedHeadY >= 0.56f
            )
        }
    }

    private fun synthesizeTetWoodenChairAndSideTeaTable(w: Int, h: Int): IntArray {
        val px = IntArray(w * h)
        for (y in 0 until h) {
            val yf = y.toFloat() / h
            for (x in 0 until w) {
                val xf = x.toFloat() / w
                // Warm yellow heritage wall above y = 0.68, bright patterned floor tiles below
                var c = if (yf < 0.68f) {
                    argb(198, 152, 78)
                } else {
                    if (((x / 9) + (y / 9)) % 2 == 0) argb(214, 186, 132) else argb(176, 134, 92)
                }
                // Carved dark wooden armchair: tall carved backrest ONLY on RIGHT [0.55..0.71, 0.46..0.60]
                val inRightBackrest = xf in 0.55f..0.71f && yf in 0.46f..0.60f &&
                    ((x + y * 2) % 5 != 0)
                // Lower wooden seat + armrests + legs [0.40..0.71, 0.58..0.75]
                val inSeatAndLegs =
                    (xf in 0.40f..0.71f && yf in 0.58f..0.64f) ||
                        (
                            (xf in 0.40f..0.44f || xf in 0.57f..0.61f || xf in 0.68f..0.71f) &&
                                yf in 0.64f..0.75f
                            )
                // Round dark-wood side tea table next to right armrest [0.63..0.93, 0.59..0.80]
                val inSideTeaTable =
                    (xf in 0.63f..0.93f && yf in 0.59f..0.64f) ||
                        (
                            (xf in 0.65f..0.68f || xf in 0.76f..0.79f || xf in 0.88f..0.91f) &&
                                yf in 0.64f..0.80f
                            )
                if (inRightBackrest || inSeatAndLegs) {
                    c = argb(42, 24, 16)
                } else if (inSideTeaTable) {
                    c = argb(62, 38, 24)
                }
                px[y * w + x] = c
            }
        }
        return px
    }

    private fun synthesizeCafeLaptopTableWithRightBentwoodChair(w: Int, h: Int): IntArray {
        val px = IntArray(w * h)
        for (y in 0 until h) {
            val yf = y.toFloat() / h
            for (x in 0 until w) {
                val xf = x.toFloat() / w
                // Bright window on left, warm cafe interior wall on right, wooden floor below 0.64
                var c = when {
                    xf < 0.34f && yf < 0.56f -> argb(226, 230, 232)
                    yf < 0.60f -> argb(196, 184, 168)
                    else -> argb(122, 88, 56)
                }
                // Wooden table [0.05..0.76, 0.48..0.58] + 4 thin legs
                if ((xf in 0.05f..0.76f && yf in 0.48f..0.58f) ||
                    (
                        (xf in 0.09f..0.14f || xf in 0.50f..0.55f || xf in 0.70f..0.74f) &&
                            yf in 0.58f..0.95f
                        )
                ) {
                    c = argb(150, 106, 62)
                }
                // Curved dark-oak bentwood chair on right [0.60..0.86, 0.40..0.88]
                val inCurvedBack =
                    yf in 0.40f..0.62f &&
                        (
                            xf in 0.62f..0.66f || xf in 0.79f..0.84f ||
                                (yf in 0.40f..0.44f && xf in 0.64f..0.83f)
                            )
                val inSeatPan = yf in 0.61f..0.65f && xf in 0.60f..0.82f
                val inChairLegs =
                    yf in 0.65f..0.88f && (xf in 0.63f..0.66f || xf in 0.78f..0.82f)
                if (inCurvedBack || inSeatPan || inChairLegs) {
                    c = argb(68, 42, 22)
                }
                px[y * w + x] = c
            }
        }
        return px
    }

    private fun synthesizeWideSunsetBeachShoreline(w: Int, h: Int): IntArray {
        val px = IntArray(w * h)
        val horizonY = (h * 0.30f).toInt()
        for (y in 0 until h) {
            val yf = y.toFloat() / h
            for (x in 0 until w) {
                val xf = x.toFloat() / w
                val c = if (y < horizonY) {
                    // Golden sunset sky above horizon
                    argb(232, 192, 156)
                } else {
                    // Diagonal shoreline from (x=0.92, y=0.31) down-left to (x=0.05, y=0.72)
                    val shoreBoundaryX = 0.92f - (yf - 0.30f) * 2.0f
                    if (xf < shoreBoundaryX) {
                        // Ocean water with 4 horizontal white/golden surf wave-crest bands
                        val isWaveCrest =
                            y in setOf(
                                (h * 0.37f).toInt(),
                                (h * 0.43f).toInt(),
                                (h * 0.50f).toInt(),
                                (h * 0.58f).toInt()
                            ) || y - 1 in setOf(
                                (h * 0.37f).toInt(),
                                (h * 0.43f).toInt(),
                                (h * 0.50f).toInt(),
                                (h * 0.58f).toInt()
                            )
                        if (isWaveCrest) argb(228, 218, 206) else argb(104, 134, 142)
                    } else {
                        // Smooth warm wet/dry golden sand beach on the right & lower shore
                        argb(176, 144, 112)
                    }
                }
                px[y * w + x] = c
            }
        }
        return px
    }

    private fun synthesizeFountainStatueAndFacadeWithSky(w: Int, h: Int): IntArray =
        IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val xf = x.toFloat() / w
            val yf = y.toFloat() / h
            when {
                yf < 0.16f && xf < 0.45f -> argb(72, 126, 188)

                // Clear blue Roman sky
                yf < 0.52f && xf in 0.34f..0.64f -> argb(224, 218, 206)

                // Marble fountain statue
                yf < 0.52f -> if ((x / 7) % 2 == 0) argb(112, 68, 48) else argb(52, 34, 26)

                else -> argb(122, 132, 118) // Fountain water pool
            }
        }

    private fun synthesizeNoSkyStatueOnFountainBasin(w: Int, h: Int): IntArray =
        IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val xf = x.toFloat() / w
            val yf = y.toFloat() / h
            when {
                yf < 0.50f && xf in 0.36f..0.62f -> argb(232, 226, 214)

                // Bright marble statue
                yf < 0.50f -> if ((x / 6) % 2 == 0) argb(96, 56, 38) else argb(38, 24, 18)

                else -> argb(98, 126, 120) // Cool fountain water basin below
            }
        }

    private fun synthesizeContinuousStoneTileFloor(w: Int, h: Int): IntArray =
        IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val isGrout = (x % 16 == 0) || (y % 16 == 0)
            val grain = ((x * 7 + y * 11) % 18) - 9
            if (isGrout) {
                argb(96, 92, 86)
            } else {
                argb(
                    (152 + grain).coerceIn(0, 255),
                    (146 + grain).coerceIn(0, 255),
                    (136 + grain).coerceIn(0, 255)
                )
            }
        }

    private fun synthesizeFar8mShophousePoleWithShutterAndAwning(w: Int, h: Int): IntArray {
        val px = IntArray(w * h)
        for (y in 0 until h) {
            val yf = y.toFloat() / h
            for (x in 0 until w) {
                val xf = x.toFloat() / w
                var c = when {
                    yf < 0.11f -> argb(212, 222, 234)

                    // Top sky strip
                    yf < 0.50f -> {
                        // 2nd & 1st floor yellow facade with green wooden shutter windows
                        val inUpperWindow =
                            (yf in 0.18f..0.31f || yf in 0.35f..0.48f) &&
                                (xf in 0.18f..0.34f || xf in 0.64f..0.80f)
                        if (inUpperWindow) argb(48, 72, 62) else argb(196, 162, 98)
                    }

                    yf in 0.50f..0.54f -> argb(148, 158, 152)

                    // Ground-floor `mái tôn` awning!
                    yf < 0.72f -> {
                        // Ground-floor corrugated metal rolling shutter [0.24..0.46] + wooden doors
                        if (xf in 0.24f..0.46f) {
                            if ((y % 5) < 2) argb(104, 96, 84) else argb(144, 134, 118)
                        } else if (xf in 0.65f..0.77f) {
                            argb(112, 92, 68)
                        } else {
                            argb(176, 152, 108)
                        }
                    }

                    yf < 0.79f -> argb(182, 168, 138)

                    // Patterned sidewalk tiles
                    yf < 0.81f -> argb(92, 88, 84)

                    // Horizontal stone sidewalk curb
                    else -> argb(142, 140, 138) // Uniform flat gray asphalt street!
                }

                // Strapped electrical boxes at y = 0.43..0.52 (wider: x = 103..122)
                if (yf in 0.43f..0.52f && x in 103..122) {
                    c = argb(82, 82, 80)
                }
                // Bare 25cm weathered concrete utility pole at x = 107..116 (luma ~ 0.24..0.32 vs
                // bright sky/facade/sidewalk, matching real `13_pole_far_8m.jpg`!), terminating ON
                // THE SIDEWALK at y = 0.755!
                if (yf in 0.02f..0.755f && x in 107..116) {
                    val shade = (78 - (x - 107) * 2).coerceIn(54, 84)
                    c = argb(shade, shade - 1, shade - 3)
                }
                px[y * w + x] = c
            }
        }
        return px
    }

    private fun loadReferenceArgb224(path: String, viewportAspect: Float? = null): IntArray? {
        val file = File(path)
        if (!file.isFile || !file.canRead()) return null
        val src = runCatching { ImageIO.read(file) }.getOrNull() ?: return null
        val sw = src.width.coerceAtLeast(1)
        val sh = src.height.coerceAtLeast(1)
        val srcAspect = sw.toFloat() / sh.toFloat()
        val cropW: Int
        val cropH: Int
        if (viewportAspect != null && viewportAspect > 0f) {
            if (srcAspect < viewportAspect) {
                cropW = sw
                cropH = (sw.toFloat() / viewportAspect).toInt().coerceIn(16, sh)
            } else {
                cropW = (sh.toFloat() * viewportAspect).toInt().coerceIn(16, sw)
                cropH = sh
            }
        } else {
            cropW = sw
            cropH = sh
        }
        val left = ((sw - cropW) / 2).coerceAtLeast(0)
        val top = ((sh - cropH) / 2).coerceAtLeast(0)
        val cropped = src.getSubimage(left, top, cropW, cropH)
        val resized = BufferedImage(224, 224, BufferedImage.TYPE_INT_ARGB)
        val g2 = resized.createGraphics()
        g2.setRenderingHint(
            RenderingHints.KEY_INTERPOLATION,
            RenderingHints.VALUE_INTERPOLATION_BILINEAR
        )
        g2.drawImage(cropped, 0, 0, 224, 224, null)
        g2.dispose()
        val out = IntArray(224 * 224)
        resized.getRGB(0, 0, 224, 224, out, 0, 224)
        return out
    }

    private fun argb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

    companion object {
        private const val BRAIN_DIR =
            "/Users/loc.nguyen2/.gemini/antigravity/brain/504a2e4d-c09f-4a38-85f6-f190f3fa139d"
        private const val REF_V6_03_PATH =
            "$BRAIN_DIR/v6_03_tet_wooden_chair_tea_table_1797307001017.jpg"
        private const val REF_C01_PATH =
            "$BRAIN_DIR/c01_him_coffee_table_laptop_1796871968571.jpg"
        private const val REF_V6_06_PATH =
            "$BRAIN_DIR/v6_06_sunset_golden_beach_coast_1797307046467.jpg"
        private const val REF_13_POLE_PATH =
            "$BRAIN_DIR/13_pole_far_8m_1796791830348.jpg"
    }
}
