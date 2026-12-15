package com.loctandev.tigriscam.data.filter

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FilterManifestParserTest {
    private val parser = FilterManifestParser()

    @Test
    fun parseManifest_validJson_returnsExpectedManifestAndDomainPack() {
        val sha = "a".repeat(64)
        val json =
            """
            {
              "id": "tiger_gold_200",
              "display_name": "Tiger Gold 200",
              "version": 1,
              "scene_tags": ["golden_hour", "street"],
              "default_params": {
                "lut_intensity": 0.85,
                "skin_protect": 0.75,
                "halation": 0.22,
                "grain": 0.28,
                "vignette": 0.25
              },
              "lut_file": "lut_hald8.png",
              "sha256": "$sha"
            }
            """.trimIndent()

        val manifest = parser.parseManifest(json)
        val pack = manifest.toFilterPack()

        assertEquals("tiger_gold_200", pack.id)
        assertEquals("Tiger Gold 200", pack.displayName)
        assertEquals(listOf("golden_hour", "street"), pack.sceneTags)
        assertEquals(0.85f, pack.defaultParams.lutIntensity, 0.0001f)
        assertEquals(0.75f, pack.defaultParams.skinProtect, 0.0001f)
        assertEquals(0.22f, pack.defaultParams.halation, 0.0001f)
        assertEquals(0.28f, pack.defaultParams.grain, 0.0001f)
        assertEquals(0.25f, pack.defaultParams.vignette, 0.0001f)
    }

    @Test
    fun parseManifest_bundledAssetPacks_allSixManifestsValidAndHashesMatchLutFiles() {
        val assetsRoot =
            listOf(
                File("src/main/assets/filters"),
                File("app/src/main/assets/filters")
            ).firstOrNull { it.isDirectory }
                ?: error("Could not locate bundled assets/filters directory")

        val expectedIds =
            setOf(
                "original",
                "tiger_gold_200",
                "obsidian_noir",
                "portra_velvet",
                "cinestill_800t",
                "fuji_classic_jade",
                "instax_cream",
                "noel_velvet_500t",
                "tet_blossom_400h",
                "seoul_latte",
                "nostalgic_amber",
                "okinawa_sea"
            )
        val dirs = assetsRoot.listFiles { file -> file.isDirectory }?.toList().orEmpty()
        assertEquals(expectedIds, dirs.map { it.name }.toSet())

        for (dir in dirs) {
            val manifestFile = File(dir, "manifest.json")
            val manifest = parser.parseManifest(manifestFile.readText(Charsets.UTF_8))
            assertEquals(dir.name, manifest.id)
            val lutFile = File(dir, manifest.lutFile)
            assertTrue("Missing LUT file for ${dir.name}", lutFile.isFile)
            assertTrue(
                "SHA-256 mismatch for bundled ${dir.name}",
                Sha256Verifier.verifyFile(lutFile, manifest.sha256)
            )
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseManifest_pathTraversalLutFile_throwsIllegalArgument() {
        val sha = "b".repeat(64)
        val json =
            """
            {
              "id": "bad_pack",
              "display_name": "Bad Pack",
              "version": 1,
              "scene_tags": ["street"],
              "default_params": {
                "lut_intensity": 0.5,
                "skin_protect": 0.5,
                "halation": 0.1,
                "grain": 0.1,
                "vignette": 0.1
              },
              "lut_file": "../secret.png",
              "sha256": "$sha"
            }
            """.trimIndent()
        parser.parseManifest(json)
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseManifest_invalidSha256Length_throwsIllegalArgument() {
        val json =
            """
            {
              "id": "bad_sha",
              "display_name": "Bad Sha",
              "version": 1,
              "scene_tags": ["street"],
              "default_params": {
                "lut_intensity": 0.5,
                "skin_protect": 0.5,
                "halation": 0.1,
                "grain": 0.1,
                "vignette": 0.1
              },
              "lut_file": "lut_hald8.png",
              "sha256": "1234"
            }
            """.trimIndent()
        parser.parseManifest(json)
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseManifest_outOfRangeParam_throwsIllegalArgument() {
        val sha = "c".repeat(64)
        val json =
            """
            {
              "id": "bad_param",
              "display_name": "Bad Param",
              "version": 1,
              "scene_tags": ["street"],
              "default_params": {
                "lut_intensity": 1.5,
                "skin_protect": 0.5,
                "halation": 0.1,
                "grain": 0.1,
                "vignette": 0.1
              },
              "lut_file": "lut_hald8.png",
              "sha256": "$sha"
            }
            """.trimIndent()
        parser.parseManifest(json)
    }

    @Test
    fun parseCatalog_objectWrapperAndArrayFormats_parsesEntries() {
        val sha = "d".repeat(64)
        val entryJson =
            """
            {
              "id": "saigon_mist",
              "display_name": "Saigon Mist",
              "version": 2,
              "scene_tags": ["rain", "neon"],
              "default_params": {
                "lut_intensity": 0.9,
                "skin_protect": 0.7,
                "halation": 0.4,
                "grain": 0.3,
                "vignette": 0.2
              },
              "lut_file": "lut_hald8.png",
              "sha256": "$sha"
            }
            """.trimIndent()

        val wrapped = parser.parseCatalog("""{"packs": [$entryJson]}""")
        val arrayOnly = parser.parseCatalog("""[$entryJson]""")

        assertEquals(1, wrapped.size)
        assertEquals(1, arrayOnly.size)
        assertEquals("saigon_mist", wrapped.first().id)
        assertEquals(2, arrayOnly.first().version)
    }
}
