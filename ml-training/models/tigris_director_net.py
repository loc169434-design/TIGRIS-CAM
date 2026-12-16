"""TigrisDirectorNet v22: 22-Scene Multi-Prop Mastery + 104-Pose Extreme-Angle Router + Aesthetic Thirds Head."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

SCENE_CLASSES: tuple[str, ...] = (
    "cafe_table",
    "stairs_steps",
    "ledge_bench",
    "railing_balcony",
    "street_walkway",
    "wall_facade",
    "park_foliage",
    "waterfront_beach",
    "indoor_window",
    "corridor_arch",
    "night_city",
    "open_plaza",
    "tree_pole_pillar",
    "doorway_shopfront",
    "vehicle_motorbike_side",
    "crosswalk_intersection",
    "garden_flowers",
    "rooftop_skyline",
    "mirror_elevator_indoor",
    "bookstore_workspace",
    "mountain_scenic_view",
    "festive_holiday_tet",
)

SHOT_SCALE_CLASSES: tuple[str, ...] = (
    "FULL_BODY",
    "HALF_BODY",
    "PORTRAIT_CLOSEUP",
)

# Deterministic `shot_scale` index (`0=FULL_BODY, 1=HALF_BODY, 2=PORTRAIT_CLOSEUP`) for each of the 104 POSE_CLASSES
POSE_SHOT_SCALE_INDICES: tuple[int, ...] = (
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 1, 2, 1, 0, 0,
    0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
    1, 0, 2, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0,
    0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1,
)

POSE_CLASSES: tuple[str, ...] = (
    "her_standing_hip",
    "her_sitting_ledge",
    "her_look_back",
    "him_hands_pocket",
    "him_sitting_steps",
    "duo_holding_hands",
    "duo_lean_shoulder",
    "crew_three_standing",
    "her_cafe_chin_rest",
    "her_balcony_lean",
    "her_portrait_side_glow",
    "her_portrait_hand_hair",
    "him_cafe_lean_forward",
    "him_railing_look_away",
    "him_portrait_three_quarter",
    "duo_halfbody_embrace",
    "duo_portrait_cheek",
    "crew_table_toast",
    "her_tree_pole_lean",
    "him_tree_pole_lean",
    "her_low_angle_stride",
    "him_low_angle_stride",
    "her_pov_hand_reach",
    "her_high_angle_look_up",
    "him_wall_depth_lean",
    "duo_pov_follow_me",
    "her_cafe_hold_cup",
    "him_cafe_hold_cup",
    "her_doorway_peek_lean",
    "him_doorway_frame_lean",
    "her_reading_book_cafe",
    "him_bookstore_browse",
    "her_window_daydream",
    "her_crosswalk_stride",
    "him_crosswalk_stride",
    "her_motorbike_hip_lean",
    "him_motorbike_sit_cool",
    "her_street_bag_ootd",
    "him_jacket_over_shoulder",
    "her_wall_cross_legs",
    "him_arms_crossed_wall",
    "her_flower_crouch_touch",
    "her_flower_smell_closeup",
    "her_stairs_sit_knees",
    "him_stairs_elbow_knee",
    "her_rooftop_breeze_arms",
    "him_rooftop_railing_lean",
    "her_beach_hat_breeze",
    "her_bench_side_stretch",
    "him_street_crouch_cool",
    "her_mirror_phone_ootd",
    "him_mirror_casual_fit",
    "duo_back_to_back_cool",
    "duo_bench_sit_chat",
    "duo_walking_look_each",
    "crew_four_v_formation",
    "her_car_window_portrait",
    "her_car_hood_casual_lean",
    "her_bicycle_basket_stand",
    "her_cafe_chair_table_sit",
    "him_car_hood_casual_lean",
    "him_car_window_portrait",
    "him_cafe_chair_table_sit",
    "him_sidewalk_stool_coffee",
    "her_sidewalk_stool_coffee",
    "her_railing_sea_breeze",
    "her_stairs_walk_up_back",
    "her_tree_trunk_peek",
    "duo_car_side_lean",
    "duo_cafe_table_chat",
    "duo_mirror_ootd_selfie",
    "crew_stairs_sit_tier",
    "her_mirror_standing_ootd",
    "him_mirror_standing_ootd",
    "duo_mirror_standing_ootd",
    "her_scooter_side_stand_far",
    "him_scooter_lean_casual",
    "her_courtyard_plant_stand",
    "duo_sidewalk_stool_chat",
    "crew_cafe_patio_gather",
    "her_cafe_terrace_mountain_gaze",
    "her_mountain_railing_back_look",
    "her_cafe_garden_chair_chill",
    "her_cafe_window_cup_daydream",
    "her_floral_branch_gentle_touch",
    "her_bouquet_sun_shield_smile",
    "her_hillside_meadow_dress_breeze",
    "duo_mountain_cafe_balcony_chill",
    "her_xmas_tree_glow_stand",
    "her_holiday_cafe_warm_cup",
    "duo_xmas_lights_close",
    "crew_holiday_party_toast",
    "her_aodai_blossom_branch",
    "her_aodai_graceful_walk",
    "her_aodai_wooden_chair_tea",
    "him_tet_courtyard_stand",
    "duo_tet_aodai_stroll",
    "crew_tet_family_reunion",
    "her_beach_wave_walk_back",
    "duo_beach_sunset_stroll",
    "her_ground_shoe_shadow_step",
    "duo_ground_sneakers_touch",
    "crew_ground_shoe_circle",
    "her_sky_lookup_canopy_reach",
)

FILTER_CLASSES: tuple[str, ...] = (
    "original",
    "tiger_gold_200",
    "obsidian_noir",
    "portra_velvet",
    "cinestill_800t",
    "fuji_classic_jade",
)

AFFORDANCE_CLASSES: tuple[str, ...] = (
    "FREE_STANDING",
    "VERTICAL_LEAN",
    "SIT_PROP",
    "TABLE_INTERACT",
    "CLUTTER_RESCUE",
    "VEHICLE_SIDE",
    "BOOK_WORKSPACE",
    "FLORAL_GARDEN",
)

REF_ANCHOR_CLASSES: tuple[str, ...] = (
    "concrete_utility_pole",
    "street_lamp_post",
    "doorway_entrance",
    "ground_window_shutter",
    "stair_riser_flight",
    "balcony_railing_ledge",
    "low_wall_curb_bench",
    "scooter_motorbike",
    "bicycle_frame",
    "car_vehicle",
    "standard_chair_bench",
    "low_sidewalk_stool",
    "cafe_work_table",
    "crosswalk_stripe_band",
    "full_length_mirror",
    "potted_plant_planter",
)

HEATMAP_GRID = 7
FPN_GRID = 14
ANCHOR_HEATMAP_DIM = HEATMAP_GRID * HEATMAP_GRID
CONTACT_XY_DIM = 2
REF_CLASS_DIM = len(REF_ANCHOR_CLASSES)
REF_GEOM_DIM = 6  # [ref_cx, ref_foot_y, ref_obs_size, ref_implied_h_norm, y_horizon_norm, dist_m_norm]
METRIC_REF_OUT_DIM = REF_CLASS_DIM + REF_GEOM_DIM  # 20

OUTPUT_NAMES: tuple[str, ...] = (
    "scene_logits",
    "shot_scale_logits",
    "pose_logits",
    "filter_logits",
    "camera_reg",
    "anchor_heatmap",
    "affordance_logits",
    "contact_xy",
    "metric_ref_out",
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_BACKBONE = "mobilenetv4_conv_small.e2400_r224_in1k"


def _build_coord_grid(grid_h: int, grid_w: int) -> torch.Tensor:
    ys = (torch.arange(grid_h, dtype=torch.float32) + 0.5) / float(grid_h)
    xs = (torch.arange(grid_w, dtype=torch.float32) + 0.5) / float(grid_w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx, yy), dim=0).unsqueeze(0)  # [1, 2, H, W]


class TigrisDirectorNet(nn.Module):
    """Multi-head MobileNetV4 + 14x14 Spatial FPN + Canonical Reference-Object Metric Ruler (`v11`).

    Inputs:
        image: float32 tensor `[B, 3, 224, 224]` in `[0, 1]`.
        telemetry: float32 tensor `[B, 7]`:
            `[sin(pitch), cos(pitch), sin(roll), cos(roll),
              log2(zoom_ratio), subject_group_code / 3.0, shot_scale_hint]`.

    Outputs (`dict` / `OUTPUT_NAMES`):
        0. `scene_logits`: `[B, 20]` (global + FPN ROI + 14-class reference-object evidence)
        1. `shot_scale_logits`: `[B, 3]`
        2. `pose_logits`: `[B, 72]`
        3. `filter_logits`: `[B, 6]`
        4. `camera_reg`: `[B, 6]` -> `(delta_pitch_deg, delta_roll_deg, delta_zoom_log2, cx, cy, h)`
        5. `anchor_heatmap`: `[B, 49]` (`7x7` spatial placement grid)
        6. `affordance_logits`: `[B, 8]`
        7. `contact_xy`: `[B, 2]`
        8. `metric_ref_out`: `[B, 20]` -> `14` reference-anchor logits + `6` normalized metric geometry
           values `[ref_cx, ref_foot_y, ref_obs_size, ref_implied_h_norm, y_horizon_norm, dist_m_norm]`.
    """

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = False,
        telemetry_dim: int = 7,
        telemetry_hidden_dim: int = 64,
        fusion_dim: int = 256,
        fpn_dim: int = 128,
        telemetry_dropout: float = 0.03,
        shot_scale_hint_dropout: float = 0.18,
        head_dropout: float = 0.14,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.telemetry_dim = telemetry_dim
        self.fpn_dim = fpn_dim
        self.telemetry_dropout = telemetry_dropout
        self.shot_scale_hint_dropout = shot_scale_hint_dropout

        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean, persistent=True)
        self.register_buffer("imagenet_std", std, persistent=True)
        self.register_buffer(
            "delta_output_scale",
            torch.tensor([[25.0, 25.0, 1.0]], dtype=torch.float32),
            persistent=True,
        )
        coord_14 = _build_coord_grid(FPN_GRID, FPN_GRID)
        self.register_buffer("coord_grid_14", coord_14, persistent=True)
        self.register_buffer(
            "coord_flat_14",
            coord_14.reshape(1, 2, FPN_GRID * FPN_GRID),
            persistent=True,
        )
        self.register_buffer(
            "spatial_telemetry_mask",
            torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0]], dtype=torch.float32),
            persistent=False,
        )
        # [h_offset, h_span, h_temp, ref_conf_floor] -> persisted for bit-exact v14/v15 eval vs v16/v17 tail range
        self.register_buffer(
            "body_h_act_params",
            torch.tensor([0.11, 0.86, 1.20, 0.38], dtype=torch.float32),
            persistent=True,
        )
        scale_compat = torch.zeros((len(SHOT_SCALE_CLASSES), len(POSE_CLASSES)), dtype=torch.float32)
        for p_idx, s_idx in enumerate(POSE_SHOT_SCALE_INDICES):
            scale_compat[s_idx, p_idx] = 1.0
        self.register_buffer("pose_scale_compat_3x80", scale_compat, persistent=False)
        self.pose_scale_gate = nn.Parameter(torch.tensor([1.15], dtype=torch.float32))

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            final_f, inters = self.backbone.forward_intermediates(dummy)
            pooled = self.backbone.forward_head(final_f)
            visual_dim = int(pooled.shape[1])
            c14_dim = int(inters[-2].shape[1])
            c7_dim = int(final_f.shape[1])
        self.backbone.train(was_training)

        self.visual_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, fusion_dim),
            nn.SiLU(),
            nn.Dropout(p=0.22),
        )

        self.telemetry_mlp = nn.Sequential(
            nn.Linear(telemetry_dim, telemetry_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(telemetry_hidden_dim, telemetry_hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim + telemetry_hidden_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=head_dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(inplace=True),
        )

        # 14x14 Spatial Metric Feature Pyramid + CoordConv (x, y)
        self.fpn_lat14 = nn.Conv2d(c14_dim, 96, kernel_size=1)
        self.fpn_lat7 = nn.Conv2d(c7_dim, 96, kernel_size=1)
        self.fpn_neck = nn.Sequential(
            nn.Conv2d(96 + 2, fpn_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # 2-channel 2D soft-argmax spatial attention: [0] Reference Object ROI, [1] Standing Foot ROI
        self.fpn_spatial_attn = nn.Conv2d(fpn_dim, 2, kernel_size=1)
        self.fpn_heatmap_conv = nn.Conv2d(fpn_dim, 1, kernel_size=1)
        # v16 2x2 Quadrant Multi-Object FPN Pool (sees co-occurring chairs, tables, plants, mirrors in all 4 quadrants)
        self.fpn_quad_pool = nn.MaxPool2d(kernel_size=7, stride=7)
        self.fpn_quad_proj = nn.Sequential(
            nn.Linear(fpn_dim * 4, fpn_dim),
            nn.SiLU(),
            nn.Linear(fpn_dim, fpn_dim),
        )
        nn.init.zeros_(self.fpn_quad_proj[2].weight)
        nn.init.zeros_(self.fpn_quad_proj[2].bias)
        # v16 14-Band Vertical Horizon-to-Floor Strip Head (captures FAR vs NEAR ground-plane depth gradient)
        self.fpn_vert_band_proj = nn.Sequential(
            nn.Linear(fpn_dim, 16),
            nn.SiLU(),
        )
        self.fpn_vert_strip_head = nn.Sequential(
            nn.Linear(FPN_GRID * 16 + telemetry_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 3),
        )
        nn.init.zeros_(self.fpn_vert_strip_head[2].weight)
        nn.init.zeros_(self.fpn_vert_strip_head[2].bias)
        # v17 14-Column Horizontal Strip Projection (sharpens thin vertical poles, lamp posts, mirrors & bicycles)
        self.fpn_horiz_band_proj = nn.Sequential(
            nn.Linear(fpn_dim, 12),
            nn.SiLU(),
        )
        strip_2d_dim = FPN_GRID * (16 + 12)
        self.strip_2d_proj = nn.Sequential(
            nn.Linear(strip_2d_dim, 48),
            nn.SiLU(),
        )
        self.metric_ref_strip_head = nn.Linear(48, REF_CLASS_DIM)
        nn.init.zeros_(self.metric_ref_strip_head.weight)
        nn.init.zeros_(self.metric_ref_strip_head.bias)
        self.scene_context_head = nn.Sequential(
            nn.Linear(48 + len(AFFORDANCE_CLASSES) + REF_CLASS_DIM, 36),
            nn.SiLU(),
            nn.Linear(36, len(SCENE_CLASSES)),
        )
        nn.init.zeros_(self.scene_context_head[2].weight)
        nn.init.zeros_(self.scene_context_head[2].bias)
        self.zoom_scale_head = nn.Sequential(
            nn.Linear(telemetry_dim + len(SHOT_SCALE_CLASSES) + fpn_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.zoom_scale_head[2].weight)
        nn.init.zeros_(self.zoom_scale_head[2].bias)
        # v18 Pinterest Rule-of-Thirds & Head-Clutter Harmony Head (`strip_2d` 14-col profile + `scene_probs` -> dx, dy)
        self.aesthetic_thirds_head = nn.Sequential(
            nn.Linear(48 + len(SCENE_CLASSES), 24),
            nn.SiLU(),
            nn.Linear(24, 2),
        )
        nn.init.zeros_(self.aesthetic_thirds_head[2].weight)
        nn.init.zeros_(self.aesthetic_thirds_head[2].bias)

        head_in_dim = fusion_dim + telemetry_dim
        fpn_spatial_dim = fpn_dim * 2 + 4 + telemetry_dim  # ref_roi(128) + foot_roi(128) + coords(4) + tel(7)

        self.scene_head = nn.Linear(head_in_dim, len(SCENE_CLASSES))
        self.scene_fpn_ref_head = nn.Sequential(
            nn.Linear(fpn_dim * 2 + REF_CLASS_DIM, 128),
            nn.SiLU(),
            nn.Dropout(p=0.12),
            nn.Linear(128, len(SCENE_CLASSES)),
        )

        self.shot_scale_head = nn.Linear(head_in_dim, len(SHOT_SCALE_CLASSES))
        self.pose_head = nn.Sequential(
            nn.Linear(head_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, len(POSE_CLASSES)),
        )
        pose_ref_in_dim = fpn_dim + REF_CLASS_DIM + len(SCENE_CLASSES) + telemetry_dim
        self.pose_fpn_ref_head = nn.Sequential(
            nn.Linear(pose_ref_in_dim, 128),
            nn.SiLU(),
            nn.Dropout(p=0.10),
            nn.Linear(128, len(POSE_CLASSES)),
        )
        nn.init.zeros_(self.pose_fpn_ref_head[3].weight)
        nn.init.zeros_(self.pose_fpn_ref_head[3].bias)
        pose_sym_in_dim = len(SCENE_CLASSES) + REF_CLASS_DIM + len(SHOT_SCALE_CLASSES) + telemetry_dim
        self.pose_scene_ruler_head = nn.Sequential(
            nn.Linear(pose_sym_in_dim, 96),
            nn.SiLU(),
            nn.Linear(96, len(POSE_CLASSES)),
        )
        nn.init.zeros_(self.pose_scene_ruler_head[2].weight)
        nn.init.zeros_(self.pose_scene_ruler_head[2].bias)
        self.filter_head = nn.Linear(head_in_dim, len(FILTER_CLASSES))
        self.camera_reg_head = nn.Sequential(
            nn.Linear(head_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self.fpn_spatial_reg_head = nn.Sequential(
            nn.Linear(fpn_spatial_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 3),
        )
        self.anchor_heatmap_head = nn.Sequential(
            nn.Linear(head_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, ANCHOR_HEATMAP_DIM),
        )
        self.affordance_head = nn.Sequential(
            nn.Linear(head_in_dim + fpn_dim, 96),
            nn.SiLU(),
            nn.Linear(96, len(AFFORDANCE_CLASSES)),
        )
        self.contact_head = nn.Sequential(
            nn.Linear(head_in_dim + fpn_dim, 64),
            nn.SiLU(),
            nn.Linear(64, CONTACT_XY_DIM),
        )

        # Canonical 14-class Reference-Object Metric Ruler & Horizon Head
        metric_in_dim = fpn_dim * 2 + 4 + head_in_dim
        self.metric_ref_class_head = nn.Sequential(
            nn.Linear(metric_in_dim, 128),
            nn.SiLU(),
            nn.Dropout(p=0.10),
            nn.Linear(128, REF_CLASS_DIM),
        )
        self.metric_ref_geom_head = nn.Sequential(
            nn.Linear(metric_in_dim + REF_CLASS_DIM, 96),
            nn.SiLU(),
            nn.Linear(96, REF_GEOM_DIM),
        )
        # Confidence gate blending direct FPN height with Reference-Object Horizon-Projected height
        self.ref_scale_gate = nn.Sequential(
            nn.Linear(fpn_dim * 2 + REF_GEOM_DIM, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        self.telemetry_delta_skip = nn.Linear(telemetry_dim, 3, bias=False)

    def _apply_telemetry_dropout(self, telemetry: torch.Tensor) -> torch.Tensor:
        if self.training and self.telemetry_dropout > 0.0:
            keep_prob = 1.0 - self.telemetry_dropout
            keep_mask = (
                torch.rand((telemetry.shape[0], 1), device=telemetry.device) < keep_prob
            ).to(telemetry.dtype)
            return telemetry * keep_mask
        return telemetry

    def _apply_pose_hint_masking(self, telemetry: torch.Tensor) -> torch.Tensor:
        """Mask `shot_scale_hint` (col 6) during training so pose heads inspect visual context."""
        if self.training and self.shot_scale_hint_dropout > 0.0 and telemetry.shape[1] >= 7:
            keep_prob = 1.0 - self.shot_scale_hint_dropout
            hint_keep = (
                torch.rand((telemetry.shape[0], 1), device=telemetry.device) < keep_prob
            ).to(telemetry.dtype)
            col_mask = torch.ones_like(telemetry)
            col_mask[:, 6:7] = hint_keep
            return telemetry * col_mask
        return telemetry

    def _apply_spatial_scale_masking(self, telemetry: torch.Tensor) -> torch.Tensor:
        """Zero `log2(zoom_ratio)` (col 4) and `shot_scale_hint` (col 6) for spatial metric heads."""
        return telemetry * self.spatial_telemetry_mask

    def forward(
        self,
        image: torch.Tensor,
        telemetry: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz = image.shape[0]
        normalized_image = (image - self.imagenet_mean) / self.imagenet_std
        bb_grad = self.training and next(self.backbone.parameters()).requires_grad
        with torch.set_grad_enabled(bb_grad):
            final_f, inters = self.backbone.forward_intermediates(normalized_image)
            if self.backbone.training and bsz == 1:
                # Safeguard 1-sample BatchNorm in norm_head during B=1 edge batches
                self.backbone.norm_head.eval()
                pooled_backbone = self.backbone.forward_head(final_f)
                self.backbone.norm_head.train(True)
            else:
                pooled_backbone = self.backbone.forward_head(final_f)
        visual_features = self.visual_proj(pooled_backbone)

        # Build 14x14 CoordConv Spatial Metric Feature Pyramid
        feat_14 = inters[-2]
        up_7 = F.interpolate(
            self.fpn_lat7(final_f),
            size=(FPN_GRID, FPN_GRID),
            mode="bilinear",
            align_corners=False,
        )
        lat_merged = F.relu(self.fpn_lat14(feat_14) + up_7, inplace=False)
        coords_14 = (
            self.coord_grid_14
            if bsz == 1
            else self.coord_grid_14.repeat(bsz, 1, 1, 1)
        )
        fpn_map = self.fpn_neck(torch.cat((lat_merged, coords_14), dim=1))  # [B, fpn_dim, 14, 14]

        # 2D Soft-Argmax Spatial ROI Pooling (Reference Object ROI & Ground-Foot ROI)
        fpn_flat = fpn_map.reshape(bsz, self.fpn_dim, FPN_GRID * FPN_GRID)  # [B, C, 196]
        attn_logits = self.fpn_spatial_attn(fpn_map).reshape(bsz, 2, FPN_GRID * FPN_GRID)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # [B, 2, 196]
        roi_feats = torch.bmm(attn_weights, fpn_flat.transpose(1, 2))  # [B, 2, C]
        ref_roi_feat = roi_feats[:, 0, :]
        foot_roi_feat = roi_feats[:, 1, :]
        quad_flat = self.fpn_quad_pool(fpn_map).reshape(bsz, self.fpn_dim * 4)
        multi_ref_feat = ref_roi_feat + self.fpn_quad_proj(quad_flat)
        coord_mat_196x2 = self.coord_flat_14[0].transpose(0, 1)  # [196, 2]
        roi_coords = torch.matmul(attn_weights, coord_mat_196x2).reshape(bsz, 4)

        # 14-band vertical horizon-to-floor strip ([B, 224]) + 14-column horizontal profile ([B, 168])
        vert_bands = self.fpn_vert_band_proj(fpn_map.mean(dim=3).transpose(1, 2)).reshape(
            bsz, FPN_GRID * 16
        )
        horiz_bands = self.fpn_horiz_band_proj(fpn_map.mean(dim=2).transpose(1, 2)).reshape(
            bsz, FPN_GRID * 12
        )
        strip_2d = self.strip_2d_proj(torch.cat((vert_bands, horiz_bands), dim=1))

        dropped_telemetry = self._apply_telemetry_dropout(telemetry)
        pose_telemetry = self._apply_pose_hint_masking(dropped_telemetry)
        spatial_telemetry = self._apply_spatial_scale_masking(dropped_telemetry)

        # Decouple director stream (retains zoom for pose/shot_scale) from spatial metric stream
        director_fused = self.fusion(
            torch.cat((visual_features, self.telemetry_mlp(pose_telemetry)), dim=1)
        )
        spatial_fused = self.fusion(
            torch.cat((visual_features, self.telemetry_mlp(spatial_telemetry)), dim=1)
        )

        head_in = torch.cat((director_fused, dropped_telemetry), dim=1)
        pose_head_in = torch.cat((director_fused, pose_telemetry), dim=1)
        spatial_head_in = torch.cat((spatial_fused, spatial_telemetry), dim=1)

        shot_scale_logits = self.shot_scale_head(pose_head_in)
        shot_scale_probs = torch.softmax(shot_scale_logits, dim=-1)

        affordance_in = torch.cat((spatial_head_in, multi_ref_feat), dim=1)
        affordance_logits = self.affordance_head(affordance_in)
        affordance_probs = torch.softmax(affordance_logits, dim=-1)
        contact_xy = 0.05 + 0.93 * torch.sigmoid(self.contact_head(affordance_in))

        # Canonical 16-class Reference-Object Metric Ruler & Horizon prediction
        metric_in = torch.cat((multi_ref_feat, foot_roi_feat, roi_coords, spatial_head_in), dim=1)
        ref_class_logits = self.metric_ref_class_head(metric_in) + self.metric_ref_strip_head(strip_2d)
        ref_class_probs = torch.sigmoid(ref_class_logits)
        ref_geom = torch.sigmoid(
            self.metric_ref_geom_head(torch.cat((metric_in, ref_class_probs), dim=1))
        )
        metric_ref_out = torch.cat((ref_class_logits, ref_geom), dim=1)  # [B, 22]

        # Multi-quadrant + 2D Strip + Affordance conditioned Scene & Shot-Scale-Locked 88-Pose Heads
        scene_ctx_in = torch.cat((strip_2d, affordance_probs, ref_class_probs), dim=1)
        scene_logits = (
            self.scene_head(head_in)
            + self.scene_fpn_ref_head(torch.cat((multi_ref_feat, foot_roi_feat, ref_class_probs), dim=1))
            + self.scene_context_head(scene_ctx_in)
        )
        scene_probs = torch.softmax(scene_logits, dim=-1)

        # Camera deltas + Spatial FPN + 14-Band Vertical Strip + Aesthetic Thirds Harmony + Lens-Zoom Residual
        raw_delta_reg = self.camera_reg_head(head_in)
        raw_spatial_base = self.camera_reg_head(spatial_head_in)[:, 3:]
        fpn_spatial_in = torch.cat((foot_roi_feat, multi_ref_feat, roi_coords, spatial_telemetry), dim=1)
        vert_strip_in = torch.cat((vert_bands, spatial_telemetry), dim=1)
        thirds_xy_delta = self.aesthetic_thirds_head(torch.cat((strip_2d, scene_probs), dim=1))
        raw_spatial_anchor = (
            raw_spatial_base
            + self.fpn_spatial_reg_head(fpn_spatial_in)
            + self.fpn_vert_strip_head(vert_strip_in)
        )
        raw_spatial_xy = raw_spatial_anchor[:, :2] + thirds_xy_delta
        zoom_h_delta = self.zoom_scale_head(
            torch.cat((pose_telemetry, shot_scale_probs, foot_roi_feat), dim=1)
        )
        deltas = (
            raw_delta_reg[:, :3] + self.telemetry_delta_skip(dropped_telemetry)
        ) * self.delta_output_scale

        sig_anchor_xy = torch.sigmoid(raw_spatial_xy)
        foot_cx = 0.12 + 0.76 * sig_anchor_xy[:, 0:1]
        foot_y = 0.54 + 0.445 * sig_anchor_xy[:, 1:2]
        h_off = self.body_h_act_params[0]
        h_span = self.body_h_act_params[1]
        h_temp = self.body_h_act_params[2]
        ref_conf_floor = self.body_h_act_params[3]
        raw_h_logit = raw_spatial_anchor[:, 2:3] + zoom_h_delta
        fpn_body_h = torch.clamp(
            h_off + h_span * torch.sigmoid(h_temp * raw_h_logit),
            min=0.14,
            max=0.95,
        )

        # Project reference-object implied height onto subject `foot_y` via ground-plane horizon
        ref_foot_y = ref_geom[:, 1:2]
        ref_implied_h = 0.15 + 0.80 * ref_geom[:, 3:4]
        y_horizon = -0.15 + 1.00 * ref_geom[:, 4:5]
        persp_ratio = torch.clamp(
            torch.clamp(foot_y - y_horizon, min=0.07) / torch.clamp(ref_foot_y - y_horizon, min=0.07),
            min=0.48,
            max=2.15,
        )
        ref_projected_h = torch.clamp(ref_implied_h * persp_ratio, min=0.15, max=0.95)
        max_ref_conf = torch.max(ref_class_probs, dim=1, keepdim=True).values
        eff_ref_conf = torch.clamp(
            (max_ref_conf - ref_conf_floor) / torch.clamp(1.0 - ref_conf_floor, min=0.10),
            min=0.0,
            max=1.0,
        )
        blend_gate = 0.58 * eff_ref_conf * torch.sigmoid(
            self.ref_scale_gate(torch.cat((multi_ref_feat, foot_roi_feat, ref_geom), dim=1))
        )
        body_h = torch.clamp((1.0 - blend_gate) * fpn_body_h + blend_gate * ref_projected_h, min=0.14, max=0.95)
        cy = torch.clamp(foot_y - 0.5 * body_h, min=0.06, max=0.92)
        anchors = torch.cat((foot_cx, cy, body_h), dim=1)
        camera_reg = torch.cat((deltas, anchors), dim=1)

        # 2D FPN residual into 7x7 placement heatmap
        fpn_7x7 = F.avg_pool2d(fpn_map, kernel_size=2, stride=2)
        fpn_hm = self.fpn_heatmap_conv(fpn_7x7).reshape(bsz, ANCHOR_HEATMAP_DIM)
        anchor_heatmap = self.anchor_heatmap_head(spatial_head_in) + fpn_hm

        pose_ref_in = torch.cat(
            (multi_ref_feat, ref_class_probs, scene_probs, pose_telemetry),
            dim=1,
        )
        pose_sym_in = torch.cat(
            (scene_probs, ref_class_probs, shot_scale_probs, pose_telemetry),
            dim=1,
        )
        scale_compat_prob = torch.matmul(shot_scale_probs, self.pose_scale_compat_3x80)
        scale_log_prior = torch.log(torch.clamp(scale_compat_prob, min=0.05, max=1.0))
        pose_logits = (
            self.pose_head(pose_head_in)
            + self.pose_fpn_ref_head(pose_ref_in)
            + self.pose_scene_ruler_head(pose_sym_in)
            + torch.relu(self.pose_scale_gate) * scale_log_prior
        )

        return {
            "scene_logits": scene_logits,
            "shot_scale_logits": shot_scale_logits,
            "pose_logits": pose_logits,
            "filter_logits": self.filter_head(head_in),
            "camera_reg": camera_reg,
            "anchor_heatmap": anchor_heatmap,
            "affordance_logits": affordance_logits,
            "contact_xy": contact_xy,
            "metric_ref_out": metric_ref_out,
        }


class ExportWrapper(nn.Module):
    """Wraps TigrisDirectorNet to return an ordered tuple of 9 output tensors for ONNX/TFLite export."""

    def __init__(self, model: TigrisDirectorNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        image: torch.Tensor,
        telemetry: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        outputs = self.model(image, telemetry)
        return (
            outputs["scene_logits"],
            outputs["shot_scale_logits"],
            outputs["pose_logits"],
            outputs["filter_logits"],
            outputs["camera_reg"],
            outputs["anchor_heatmap"],
            outputs["affordance_logits"],
            outputs["contact_xy"],
            outputs["metric_ref_out"],
        )
