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
    fun parseTemplates_explicitAndDefaultShotScales_parsesExpectedShotScales() {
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
                "id": "her_cafe_chin_rest",
                "category": "HER",
                "shot_scale": "HALF_BODY",
                "display_name_vi": "Chống cằm bàn cafe",
                "asset": "her_cafe_chin_rest.png"
              },
              {
                "id": "her_portrait_side_glow",
                "category": "HER",
                "shot_scale": "PORTRAIT_CLOSEUP",
                "display_name_vi": "Chân dung góc nghiêng",
                "asset": "her_portrait_side_glow.png"
              }
            ]
            """.trimIndent()

        val templates = parser.parseTemplates(rawJson)

        assertEquals(3, templates.size)
        assertEquals("FULL_BODY", templates[0].shotScale)
        assertEquals("HALF_BODY", templates[1].shotScale)
        assertEquals("PORTRAIT_CLOSEUP", templates[2].shotScale)
    }

    @Test
    fun parseTemplates_bundledAssetsManifest_loadsAllEighteenPosesWithExpectedMetadata() {
        val posesDir =
            listOf(
                File("src/main/assets/poses"),
                File("app/src/main/assets/poses")
            ).firstOrNull { it.isDirectory }
                ?: error("Could not locate bundled assets/poses directory")

        val manifestFile = File(posesDir, "poses.json")
        assertTrue(manifestFile.isFile)

        val templates = parser.parseTemplates(manifestFile.readText(Charsets.UTF_8))
        val expectedPoses =
            listOf(
                Triple("her_standing_hip", PoseCategory.HER, "FULL_BODY"),
                Triple("her_sitting_ledge", PoseCategory.HER, "FULL_BODY"),
                Triple("her_look_back", PoseCategory.HER, "FULL_BODY"),
                Triple("him_hands_pocket", PoseCategory.HIM, "FULL_BODY"),
                Triple("him_sitting_steps", PoseCategory.HIM, "FULL_BODY"),
                Triple("duo_holding_hands", PoseCategory.DUO, "FULL_BODY"),
                Triple("duo_lean_shoulder", PoseCategory.DUO, "FULL_BODY"),
                Triple("crew_three_standing", PoseCategory.CREW, "FULL_BODY"),
                Triple("her_cafe_chin_rest", PoseCategory.HER, "HALF_BODY"),
                Triple("her_balcony_lean", PoseCategory.HER, "HALF_BODY"),
                Triple("her_portrait_side_glow", PoseCategory.HER, "PORTRAIT_CLOSEUP"),
                Triple("her_portrait_hand_hair", PoseCategory.HER, "PORTRAIT_CLOSEUP"),
                Triple("him_cafe_lean_forward", PoseCategory.HIM, "HALF_BODY"),
                Triple("him_railing_look_away", PoseCategory.HIM, "HALF_BODY"),
                Triple("him_portrait_three_quarter", PoseCategory.HIM, "PORTRAIT_CLOSEUP"),
                Triple("duo_halfbody_embrace", PoseCategory.DUO, "HALF_BODY"),
                Triple("duo_portrait_cheek", PoseCategory.DUO, "PORTRAIT_CLOSEUP"),
                Triple("crew_table_toast", PoseCategory.CREW, "HALF_BODY"),
                Triple("her_tree_pole_lean", PoseCategory.HER, "FULL_BODY"),
                Triple("him_tree_pole_lean", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_low_angle_stride", PoseCategory.HER, "FULL_BODY"),
                Triple("him_low_angle_stride", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_pov_hand_reach", PoseCategory.HER, "HALF_BODY"),
                Triple("her_high_angle_look_up", PoseCategory.HER, "HALF_BODY"),
                Triple("him_wall_depth_lean", PoseCategory.HIM, "FULL_BODY"),
                Triple("duo_pov_follow_me", PoseCategory.DUO, "FULL_BODY"),
                Triple("her_cafe_hold_cup", PoseCategory.HER, "HALF_BODY"),
                Triple("him_cafe_hold_cup", PoseCategory.HIM, "HALF_BODY"),
                Triple("her_doorway_peek_lean", PoseCategory.HER, "FULL_BODY"),
                Triple("him_doorway_frame_lean", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_reading_book_cafe", PoseCategory.HER, "HALF_BODY"),
                Triple("him_bookstore_browse", PoseCategory.HIM, "HALF_BODY"),
                Triple("her_window_daydream", PoseCategory.HER, "HALF_BODY"),
                Triple("her_crosswalk_stride", PoseCategory.HER, "FULL_BODY"),
                Triple("him_crosswalk_stride", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_motorbike_hip_lean", PoseCategory.HER, "FULL_BODY"),
                Triple("him_motorbike_sit_cool", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_street_bag_ootd", PoseCategory.HER, "FULL_BODY"),
                Triple("him_jacket_over_shoulder", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_wall_cross_legs", PoseCategory.HER, "FULL_BODY"),
                Triple("him_arms_crossed_wall", PoseCategory.HIM, "HALF_BODY"),
                Triple("her_flower_crouch_touch", PoseCategory.HER, "FULL_BODY"),
                Triple("her_flower_smell_closeup", PoseCategory.HER, "PORTRAIT_CLOSEUP"),
                Triple("her_stairs_sit_knees", PoseCategory.HER, "FULL_BODY"),
                Triple("him_stairs_elbow_knee", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_rooftop_breeze_arms", PoseCategory.HER, "HALF_BODY"),
                Triple("him_rooftop_railing_lean", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_beach_hat_breeze", PoseCategory.HER, "HALF_BODY"),
                Triple("her_bench_side_stretch", PoseCategory.HER, "FULL_BODY"),
                Triple("him_street_crouch_cool", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_mirror_phone_ootd", PoseCategory.HER, "HALF_BODY"),
                Triple("him_mirror_casual_fit", PoseCategory.HIM, "HALF_BODY"),
                Triple("duo_back_to_back_cool", PoseCategory.DUO, "HALF_BODY"),
                Triple("duo_bench_sit_chat", PoseCategory.DUO, "FULL_BODY"),
                Triple("duo_walking_look_each", PoseCategory.DUO, "FULL_BODY"),
                Triple("crew_four_v_formation", PoseCategory.CREW, "FULL_BODY"),
                Triple("her_car_window_portrait", PoseCategory.HER, "HALF_BODY"),
                Triple("her_car_hood_casual_lean", PoseCategory.HER, "FULL_BODY"),
                Triple("her_bicycle_basket_stand", PoseCategory.HER, "FULL_BODY"),
                Triple("her_cafe_chair_table_sit", PoseCategory.HER, "FULL_BODY"),
                Triple("him_car_hood_casual_lean", PoseCategory.HIM, "FULL_BODY"),
                Triple("him_car_window_portrait", PoseCategory.HIM, "HALF_BODY"),
                Triple("him_cafe_chair_table_sit", PoseCategory.HIM, "FULL_BODY"),
                Triple("him_sidewalk_stool_coffee", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_sidewalk_stool_coffee", PoseCategory.HER, "FULL_BODY"),
                Triple("her_railing_sea_breeze", PoseCategory.HER, "FULL_BODY"),
                Triple("her_stairs_walk_up_back", PoseCategory.HER, "FULL_BODY"),
                Triple("her_tree_trunk_peek", PoseCategory.HER, "HALF_BODY"),
                Triple("duo_car_side_lean", PoseCategory.DUO, "FULL_BODY"),
                Triple("duo_cafe_table_chat", PoseCategory.DUO, "HALF_BODY"),
                Triple("duo_mirror_ootd_selfie", PoseCategory.DUO, "HALF_BODY"),
                Triple("crew_stairs_sit_tier", PoseCategory.CREW, "FULL_BODY"),
                Triple("her_mirror_standing_ootd", PoseCategory.HER, "FULL_BODY"),
                Triple("him_mirror_standing_ootd", PoseCategory.HIM, "FULL_BODY"),
                Triple("duo_mirror_standing_ootd", PoseCategory.DUO, "FULL_BODY"),
                Triple("her_scooter_side_stand_far", PoseCategory.HER, "FULL_BODY"),
                Triple("him_scooter_lean_casual", PoseCategory.HIM, "FULL_BODY"),
                Triple("her_courtyard_plant_stand", PoseCategory.HER, "FULL_BODY"),
                Triple("duo_sidewalk_stool_chat", PoseCategory.DUO, "FULL_BODY"),
                Triple("crew_cafe_patio_gather", PoseCategory.CREW, "FULL_BODY"),
                Triple("her_cafe_terrace_mountain_gaze", PoseCategory.HER, "HALF_BODY"),
                Triple("her_mountain_railing_back_look", PoseCategory.HER, "FULL_BODY"),
                Triple("her_cafe_garden_chair_chill", PoseCategory.HER, "FULL_BODY"),
                Triple("her_cafe_window_cup_daydream", PoseCategory.HER, "HALF_BODY"),
                Triple("her_floral_branch_gentle_touch", PoseCategory.HER, "FULL_BODY"),
                Triple("her_bouquet_sun_shield_smile", PoseCategory.HER, "HALF_BODY"),
                Triple("her_hillside_meadow_dress_breeze", PoseCategory.HER, "FULL_BODY"),
                Triple("duo_mountain_cafe_balcony_chill", PoseCategory.DUO, "FULL_BODY"),
                Triple("her_xmas_tree_glow_stand", PoseCategory.HER, "FULL_BODY"),
                Triple("her_holiday_cafe_warm_cup", PoseCategory.HER, "HALF_BODY"),
                Triple("duo_xmas_lights_close", PoseCategory.DUO, "FULL_BODY"),
                Triple("crew_holiday_party_toast", PoseCategory.CREW, "HALF_BODY"),
                Triple("her_aodai_blossom_branch", PoseCategory.HER, "FULL_BODY"),
                Triple("her_aodai_graceful_walk", PoseCategory.HER, "FULL_BODY"),
                Triple("her_aodai_wooden_chair_tea", PoseCategory.HER, "FULL_BODY"),
                Triple("him_tet_courtyard_stand", PoseCategory.HIM, "FULL_BODY"),
                Triple("duo_tet_aodai_stroll", PoseCategory.DUO, "FULL_BODY"),
                Triple("crew_tet_family_reunion", PoseCategory.CREW, "FULL_BODY"),
                Triple("her_beach_wave_walk_back", PoseCategory.HER, "FULL_BODY"),
                Triple("duo_beach_sunset_stroll", PoseCategory.DUO, "FULL_BODY"),
                Triple("her_ground_shoe_shadow_step", PoseCategory.HER, "FULL_BODY"),
                Triple("duo_ground_sneakers_touch", PoseCategory.DUO, "FULL_BODY"),
                Triple("crew_ground_shoe_circle", PoseCategory.CREW, "FULL_BODY"),
                Triple("her_sky_lookup_canopy_reach", PoseCategory.HER, "HALF_BODY")
            )

        assertEquals(104, templates.size)
        assertEquals(
            expectedPoses,
            templates.map { Triple(it.id, it.category, it.shotScale) }
        )
        assertEquals(
            setOf(PoseCategory.HER, PoseCategory.HIM, PoseCategory.DUO, PoseCategory.CREW),
            templates.map { it.category }.toSet()
        )
        assertEquals(
            setOf("FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP"),
            templates.map { it.shotScale }.toSet()
        )
        for (template in templates) {
            val fileName = template.assetPath.removePrefix("poses/")
            val pngFile = File(posesDir, fileName)
            assertTrue("Missing pose PNG $fileName", pngFile.isFile)
            assertTrue("Empty pose PNG $fileName", pngFile.length() > 0L)
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseTemplates_invalidShotScale_throwsIllegalArgumentException() {
        val rawJson =
            """
            [
              {
                "id": "her_standing_hip",
                "category": "HER",
                "shot_scale": "EXTREME_WIDE",
                "display_name_vi": "Đứng nghiêng",
                "asset": "her_standing_hip.png"
              }
            ]
            """.trimIndent()

        parser.parseTemplates(rawJson)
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
