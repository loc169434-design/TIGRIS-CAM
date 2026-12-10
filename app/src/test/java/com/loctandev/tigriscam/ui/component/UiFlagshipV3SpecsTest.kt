package com.loctandev.tigriscam.ui.component

import com.loctandev.tigriscam.ai.AutoShutterStatus
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ai.DirectorModelSource
import com.loctandev.tigriscam.ai.DirectorShotScale
import com.loctandev.tigriscam.ai.MediaPipePerception
import com.loctandev.tigriscam.ai.NormalizedAnchor
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.data.pose.PoseTemplate
import com.loctandev.tigriscam.feature.camera.filterPosesByCategory
import com.loctandev.tigriscam.ui.pose.computePoseOverlayBounds
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UiFlagshipV3SpecsTest {

    @Test
    fun formatCompactCardLabel_filmStocksAndPoses_producesConciseLabelsWithoutTruncation() {
        assertEquals("Chống cằm", formatCompactCardLabel("Chống cằm bàn cafe"))
        assertEquals("Tựa lan can", formatCompactCardLabel("Tựa lan can"))
        assertEquals("Góc nghiêng", formatCompactCardLabel("Chân dung góc nghiêng"))
        assertEquals("Vuốt tóc", formatCompactCardLabel("Chân dung vuốt tóc"))
        assertEquals("Ngồi tựa bàn", formatCompactCardLabel("Ngồi tựa bàn"))
        assertEquals("Nhìn xa", formatCompactCardLabel("Tựa lan can nhìn xa"))
        assertEquals("Nam 3/4", formatCompactCardLabel("Chân dung nam 3/4"))
        assertEquals("Đôi bán thân", formatCompactCardLabel("Cặp đôi bán thân"))
        assertEquals("Đôi cận mặt", formatCompactCardLabel("Chân dung đôi cận mặt"))
        assertEquals("Saigon Dusk", formatCompactCardLabel("Saigon Dusk 400"))
        assertEquals("Tiger Gold", formatCompactCardLabel("Tiger Gold 200"))
        assertEquals("Portra", formatCompactCardLabel("Portra Velvet"))
        assertEquals("CineStill", formatCompactCardLabel("CineStill 800T"))
        assertEquals("Fuji Jade", formatCompactCardLabel("Fuji Classic Jade"))
        assertEquals("Obsidian", formatCompactCardLabel("Obsidian Noir"))
        assertEquals("Original", formatCompactCardLabel("Original"))

        val allBundledLabels = listOf(
            "Không",
            "Đứng nghiêng",
            "Ngồi thả chân",
            "Ngoái lại",
            "Tay túi quần",
            "Ngồi bậc thềm",
            "Nắm tay",
            "Tựa vai",
            "Nhóm 3 người",
            "Chống cằm bàn cafe",
            "Tựa lan can",
            "Chân dung góc nghiêng",
            "Chân dung vuốt tóc",
            "Ngồi tựa bàn",
            "Tựa lan can nhìn xa",
            "Chân dung nam 3/4",
            "Cặp đôi bán thân",
            "Chân dung đôi cận mặt",
            "Nhóm ngồi bàn",
            "Nam tựa ô tô",
            "Nam bên kính xe",
            "Nam ngồi bàn cafe",
            "Nam ghế cóc cafe",
            "Nữ ghế cóc cafe",
            "Tựa lan can biển",
            "Bước bậc ngoái lại",
            "Nép gốc cây nắng",
            "Đôi tựa bên ô tô",
            "Đôi trò chuyện cafe",
            "Đôi chụp gương OOTD",
            "Nhóm ngồi bậc thang"
        )
        for (raw in allBundledLabels) {
            val formatted = formatCompactCardLabel(raw)
            assertTrue(
                "Expected '$formatted' (from '$raw') to be <= 12 chars",
                formatted.length <= 12
            )
            assertFalse(formatted.contains("..."))
        }
    }

    @Test
    fun shouldShowPitchGuidance_flatDeviceOrExtremeDelta_returnsFalse() {
        // Handheld within range -> visible
        assertTrue(
            shouldShowPitchGuidance(
                hasDirectorOutput = true,
                hasToast = false,
                isSensorAvailable = true,
                pitchDegrees = 12f,
                aiDeltaPitchDeg = 10.5f
            )
        )

        // Phone/emulator lying flat on desk -> hidden
        assertFalse(
            shouldShowPitchGuidance(
                hasDirectorOutput = true,
                hasToast = false,
                isSensorAvailable = true,
                pitchDegrees = 78f,
                aiDeltaPitchDeg = 12f
            )
        )

        // Extreme +51 deg AI delta -> hidden
        assertFalse(
            shouldShowPitchGuidance(
                hasDirectorOutput = true,
                hasToast = false,
                isSensorAvailable = true,
                pitchDegrees = 5f,
                aiDeltaPitchDeg = 51f
            )
        )

        // Minor < 6 deg delta -> hidden
        assertFalse(
            shouldShowPitchGuidance(
                hasDirectorOutput = true,
                hasToast = false,
                isSensorAvailable = true,
                pitchDegrees = 5f,
                aiDeltaPitchDeg = 4.2f
            )
        )

        // Sensor unavailable or toast visible -> hidden
        assertFalse(
            shouldShowPitchGuidance(
                hasDirectorOutput = true,
                hasToast = false,
                isSensorAvailable = false,
                pitchDegrees = 5f,
                aiDeltaPitchDeg = 12f
            )
        )
        assertFalse(
            shouldShowPitchGuidance(
                hasDirectorOutput = true,
                hasToast = true,
                isSensorAvailable = true,
                pitchDegrees = 5f,
                aiDeltaPitchDeg = 12f
            )
        )
    }

    @Test
    fun computePoseOverlayBounds_clampsHeightAndAnchorInsideSafeViewfinderInsets() {
        // Reproduces live AI telemetry ANCHOR=(0.44, 0.99, 0.85) on a 1080x1600 viewfinder
        val bounds = computePoseOverlayBounds(
            viewportWidthPx = 1080f,
            viewportHeightPx = 1600f,
            bitmapWidth = 600,
            bitmapHeight = 900,
            heightFraction = 0.85f,
            anchorCx = 0.44f,
            anchorCy = 0.99f,
            topInsetPx = 152f,
            bottomInsetPx = 112f,
            sideInsetPx = 48f
        )

        assertNotNull(bounds)
        val resolved = bounds!!
        assertEquals(1336f, resolved.heightPx, 1.0f)
        assertTrue(resolved.topPx >= 152f - 0.1f)
        assertTrue(resolved.topPx + resolved.heightPx <= 1600f - 112f + 0.1f)
        assertTrue(resolved.leftPx >= 48f - 0.1f)
        assertTrue(resolved.leftPx + resolved.widthPx <= 1080f - 48f + 0.1f)
    }

    @Test
    fun filterPosesByCategory_filtersSubjectGroupWhilePreservingAiOrder() {
        val poses = listOf(
            PoseTemplate("her_cafe_chin_rest", PoseCategory.HER, "Chống cằm bàn cafe", "a.png"),
            PoseTemplate("duo_holding_hands", PoseCategory.DUO, "Nắm tay", "b.png"),
            PoseTemplate("him_cafe_lean_forward", PoseCategory.HIM, "Ngồi tựa bàn", "c.png"),
            PoseTemplate("her_balcony_lean", PoseCategory.HER, "Tựa lan can", "d.png"),
            PoseTemplate("crew_table_toast", PoseCategory.CREW, "Nhóm ngồi bàn", "e.png")
        )

        assertEquals(poses, filterPosesByCategory(poses, category = null))
        assertEquals(
            listOf("her_cafe_chin_rest", "her_balcony_lean"),
            filterPosesByCategory(poses, category = PoseCategory.HER).map { it.id }
        )
        assertEquals(
            listOf("him_cafe_lean_forward"),
            filterPosesByCategory(poses, category = PoseCategory.HIM).map { it.id }
        )
        assertEquals(
            listOf("duo_holding_hands"),
            filterPosesByCategory(poses, category = PoseCategory.DUO).map { it.id }
        )
        assertEquals(
            listOf("crew_table_toast"),
            filterPosesByCategory(poses, category = PoseCategory.CREW).map { it.id }
        )
    }

    @Test
    fun buildTelemetryRows_includesActiveModelVersionAndSourceFirst() {
        val nullRows = buildTelemetryRows(output = null, autoShutterStatus = AutoShutterStatus())
        assertEquals("MODEL", nullRows.first().label)
        assertEquals("--", nullRows.first().value)

        val baseOutput =
            DirectorFrameOutput(
                timestampMs = 1_000L,
                topSceneId = "cafe_table",
                topSceneScore = 0.85f,
                sceneScores = List(12) { 0.08f },
                shotScale = DirectorShotScale.HALF_BODY,
                shotScaleScore = 0.9f,
                topPoseIds = listOf("her_cafe_chin_rest"),
                topPoseScores = listOf(0.8f),
                recommendedFilterId = "tiger_gold_200",
                recommendedFilterScore = 0.7f,
                deltaPitchDeg = 0f,
                deltaRollDeg = 0f,
                deltaZoomLog2 = 0f,
                anchor = NormalizedAnchor(),
                poseMatchScore = 0.6f,
                perception = MediaPipePerception(personCount = 1),
                autoShutterStatus = AutoShutterStatus(),
                inferenceLatencyMs = 7.5f,
                aiFps = 10.5f,
                isThrottled = false,
                modelVersion = 5,
                modelSource = DirectorModelSource.BUNDLED
            )

        val bundledRows =
            buildTelemetryRows(output = baseOutput, autoShutterStatus = AutoShutterStatus())
        assertEquals("MODEL", bundledRows.first().label)
        assertEquals("v5 (BUNDLED)", bundledRows.first().value)

        val otaRows =
            buildTelemetryRows(
                output = baseOutput.copy(modelVersion = 6, modelSource = DirectorModelSource.OTA),
                autoShutterStatus = AutoShutterStatus()
            )
        assertEquals("MODEL", otaRows.first().label)
        assertEquals("v6 (OTA)", otaRows.first().value)
    }
}
