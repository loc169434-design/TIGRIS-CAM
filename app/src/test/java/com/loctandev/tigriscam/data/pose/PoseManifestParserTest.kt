package com.loctandev.tigriscam.data.pose

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PoseManifestParserTest {
    private val parser = PoseManifestParser()

    @Test
    fun parseTemplates_validPosesJson_returnsOrderedTemplates() {
        val rawJson =
            """
            [
              {
                "id": "her_standing_hip",
                "category": "HER",
                "display_name_vi": "Đứng nghiêng",
                "asset": "her_standing_hip.png"
              },
              {
                "id": "him_hands_pocket",
                "category": "HIM",
                "display_name_vi": "Tay túi quần",
                "asset": "him_hands_pocket.png"
              },
              {
                "id": "duo_holding_hands",
                "category": "DUO",
                "display_name_vi": "Nắm tay",
                "asset": "duo_holding_hands.png"
              },
              {
                "id": "crew_three_standing",
                "category": "CREW",
                "display_name_vi": "Nhóm 3 người",
                "asset": "crew_three_standing.png"
              }
            ]
            """.trimIndent()

        val templates = parser.parseTemplates(rawJson)

        assertEquals(4, templates.size)
        assertEquals(
            PoseTemplate(
                id = "her_standing_hip",
                category = PoseCategory.HER,
                displayName = "Đứng nghiêng",
                assetPath = "poses/her_standing_hip.png"
            ),
            templates[0]
        )
        assertEquals(PoseCategory.HIM, templates[1].category)
        assertEquals(PoseCategory.DUO, templates[2].category)
        assertEquals(PoseCategory.CREW, templates[3].category)
    }

    @Test
    fun parseTemplates_bundledAssetsManifest_loadsAllEightPosesWithExistingPngs() {
        val posesDir =
            listOf(
                File("src/main/assets/poses"),
                File("app/src/main/assets/poses")
            ).firstOrNull { it.isDirectory }
                ?: error("Could not locate bundled assets/poses directory")

        val manifestFile = File(posesDir, "poses.json")
        assertTrue(manifestFile.isFile)

        val templates = parser.parseTemplates(manifestFile.readText(Charsets.UTF_8))
        assertEquals(8, templates.size)
        assertEquals(
            setOf(PoseCategory.HER, PoseCategory.HIM, PoseCategory.DUO, PoseCategory.CREW),
            templates.map { it.category }.toSet()
        )
        for (template in templates) {
            val fileName = template.assetPath.removePrefix("poses/")
            assertTrue("Missing pose PNG $fileName", File(posesDir, fileName).isFile)
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseTemplates_unknownCategory_throwsIllegalArgumentException() {
        val rawJson =
            """
            [
              {
                "id": "solo_jump",
                "category": "SOLO",
                "display_name_vi": "Nhảy",
                "asset": "solo_jump.png"
              }
            ]
            """.trimIndent()

        parser.parseTemplates(rawJson)
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseTemplates_blankDisplayName_throwsIllegalArgumentException() {
        val rawJson =
            """
            [
              {
                "id": "her_standing_hip",
                "category": "HER",
                "display_name_vi": "   ",
                "asset": "her_standing_hip.png"
              }
            ]
            """.trimIndent()

        parser.parseTemplates(rawJson)
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseTemplates_unsafeAssetPath_throwsIllegalArgumentException() {
        val rawJson =
            """
            [
              {
                "id": "her_standing_hip",
                "category": "HER",
                "display_name_vi": "Đứng nghiêng",
                "asset": "../her_standing_hip.png"
              }
            ]
            """.trimIndent()

        parser.parseTemplates(rawJson)
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseTemplates_duplicatePoseId_throwsIllegalArgumentException() {
        val rawJson =
            """
            [
              {
                "id": "her_standing_hip",
                "category": "HER",
                "display_name_vi": "Đứng nghiêng",
                "asset": "her_standing_hip.png"
              },
              {
                "id": "her_standing_hip",
                "category": "HER",
                "display_name_vi": "Đứng nghiêng 2",
                "asset": "her_standing_hip.png"
              }
            ]
            """.trimIndent()

        parser.parseTemplates(rawJson)
    }
}
