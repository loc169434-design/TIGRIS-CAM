"""TigrisDirectorNet: lightweight multi-head vision + IMU/telemetry model for on-device framing."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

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
)

SHOT_SCALE_CLASSES: tuple[str, ...] = (
    "FULL_BODY",
    "HALF_BODY",
    "PORTRAIT_CLOSEUP",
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
)

FILTER_CLASSES: tuple[str, ...] = (
    "original",
    "tiger_gold_200",
    "obsidian_noir",
    "portra_velvet",
    "cinestill_800t",
    "fuji_classic_jade",
)

HEATMAP_GRID = 7
ANCHOR_HEATMAP_DIM = HEATMAP_GRID * HEATMAP_GRID

OUTPUT_NAMES: tuple[str, ...] = (
    "scene_logits",
    "shot_scale_logits",
    "pose_logits",
    "filter_logits",
    "camera_reg",
    "anchor_heatmap",
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_BACKBONE = "mobilenetv4_conv_small.e2400_r224_in1k"


class TigrisDirectorNet(nn.Module):
    """Multi-head MobileNet + telemetry director model.

    Inputs:
        image: float32 tensor [B, 3, 224, 224] in [0, 1] range.
        telemetry: float32 tensor [B, 7]:
            [sin(pitch), cos(pitch), sin(roll), cos(roll),
             log2(zoom_ratio), subject_group_code / 3.0, shot_scale_hint].

    Outputs (dict):
        scene_logits: [B, 13]
        shot_scale_logits: [B, 3]
        pose_logits: [B, 20]
        filter_logits: [B, 6]
        camera_reg: [B, 6] -> (delta_pitch_deg, delta_roll_deg, delta_zoom_log2,
                              anchor_cx, anchor_cy, anchor_h) where last 3 are sigmoid-bounded.
    """

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = False,
        telemetry_dim: int = 7,
        telemetry_hidden_dim: int = 64,
        fusion_dim: int = 256,
        telemetry_dropout: float = 0.05,
        shot_scale_hint_dropout: float = 0.50,
        head_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.telemetry_dim = telemetry_dim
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

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            visual_dim = int(self.backbone(torch.zeros(1, 3, 224, 224)).shape[1])
        self.backbone.train(was_training)

        self.visual_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, fusion_dim),
            nn.SiLU(),
            nn.Dropout(p=0.30),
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

        head_in_dim = fusion_dim + telemetry_dim
        self.scene_head = nn.Linear(head_in_dim, len(SCENE_CLASSES))
        self.shot_scale_head = nn.Linear(head_in_dim, len(SHOT_SCALE_CLASSES))
        self.pose_head = nn.Sequential(
            nn.Linear(head_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, len(POSE_CLASSES)),
        )
        self.filter_head = nn.Linear(head_in_dim, len(FILTER_CLASSES))
        self.camera_reg_head = nn.Sequential(
            nn.Linear(head_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self.anchor_heatmap_head = nn.Sequential(
            nn.Linear(head_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, ANCHOR_HEATMAP_DIM),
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
        """Mask `shot_scale_hint` (col 6) during training so pose/heatmap heads must inspect visual pixels."""
        if self.training and self.shot_scale_hint_dropout > 0.0 and telemetry.shape[1] >= 7:
            keep_prob = 1.0 - self.shot_scale_hint_dropout
            hint_keep = (
                torch.rand((telemetry.shape[0], 1), device=telemetry.device) < keep_prob
            ).to(telemetry.dtype)
            col_mask = torch.ones_like(telemetry)
            col_mask[:, 6:7] = hint_keep
            return telemetry * col_mask
        return telemetry

    def forward(
        self,
        image: torch.Tensor,
        telemetry: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        normalized_image = (image - self.imagenet_mean) / self.imagenet_std
        visual_features = self.visual_proj(self.backbone(normalized_image))

        dropped_telemetry = self._apply_telemetry_dropout(telemetry)
        pose_telemetry = self._apply_pose_hint_masking(dropped_telemetry)

        telemetry_features = self.telemetry_mlp(dropped_telemetry)
        fused = self.fusion(torch.cat((visual_features, telemetry_features), dim=1))
        head_in = torch.cat((fused, dropped_telemetry), dim=1)
        pose_head_in = torch.cat((fused, pose_telemetry), dim=1)

        raw_reg = self.camera_reg_head(head_in)
        deltas = (raw_reg[:, :3] + self.telemetry_delta_skip(dropped_telemetry)) * self.delta_output_scale
        anchors = torch.sigmoid(raw_reg[:, 3:])
        camera_reg = torch.cat((deltas, anchors), dim=1)

        return {
            "scene_logits": self.scene_head(head_in),
            "shot_scale_logits": self.shot_scale_head(pose_head_in),
            "pose_logits": self.pose_head(pose_head_in),
            "filter_logits": self.filter_head(head_in),
            "camera_reg": camera_reg,
            "anchor_heatmap": self.anchor_heatmap_head(pose_head_in),
        }


class ExportWrapper(nn.Module):
    """Wraps TigrisDirectorNet to return an ordered tuple of output tensors for export."""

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
    ]:
        outputs = self.model(image, telemetry)
        return (
            outputs["scene_logits"],
            outputs["shot_scale_logits"],
            outputs["pose_logits"],
            outputs["filter_logits"],
            outputs["camera_reg"],
            outputs["anchor_heatmap"],
        )
