"""Vectorized PyTorch Physical & Aesthetic Reward Environment for TigrisDirectorNet Curriculum GRPO RL (v21).

Evaluates `K` rollouts across a batch of `B` `3x224x224` images on GPU (MPS/CUDA) or CPU in milliseconds:
  R_k = 0.40 * R_pose_compat + 0.25 * R_metric_scale + 0.20 * R_ground_physics + 0.15 * R_harmony
Supports joint discrete `(pose, shot_scale, scene)` + continuous `(cx, cy, h)` rollouts and
Curriculum Hard-Focus image weighting `w_{hard,i} = 1.0 + 0.6 * I(R_bar_i < 0.65)`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.paths import REPO_ROOT
from models.tigris_director_net import (
    POSE_CLASSES,
    POSE_SHOT_SCALE_INDICES,
    REF_ANCHOR_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
)

DEFAULT_TAXONOMY_PATH = REPO_ROOT / "shared-spec" / "poses" / "taxonomy_v1.json"
DEFAULT_CURRICULUM_HARD_THRESHOLD = 0.65
DEFAULT_CURRICULUM_HARD_BONUS = 0.60

# Canonical physical heights (meters) for the 16 REF_ANCHOR_CLASSES metric rulers
CANONICAL_RULER_HEIGHTS_M: dict[str, float] = {
    "concrete_utility_pole": 3.20,
    "street_lamp_post": 2.80,
    "doorway_entrance": 2.10,
    "ground_window_shutter": 1.35,
    "stair_riser_flight": 1.45,
    "balcony_railing_ledge": 1.05,
    "low_wall_curb_bench": 0.55,
    "scooter_motorbike": 1.12,
    "bicycle_frame": 1.00,
    "car_vehicle": 1.48,
    "standard_chair_bench": 0.82,
    "low_sidewalk_stool": 0.42,
    "cafe_work_table": 0.75,
    "crosswalk_stripe_band": 1.65,
    "full_length_mirror": 2.25,
    "potted_plant_planter": 1.60,
}

FESTIVE_TREE_HEIGHT_M = 2.25
HUMAN_HEIGHT_BY_GROUP_M: tuple[float, float, float, float] = (1.63, 1.72, 1.69, 1.70)

SCENIC_RULE_OF_THIRDS_SCENES: tuple[str, ...] = (
    "mountain_scenic_view",
    "waterfront_beach",
    "festive_holiday_tet",
    "garden_flowers",
    "night_city",
)

# Explicit prop-dependent poses mapped to acceptable 16-class ruler indices (`REF_ANCHOR_CLASSES`)
_PROP_POSE_REQUIRED_RULERS: dict[str, tuple[str, ...]] = {
    # Mirror poses -> full_length_mirror (2.25m)
    "her_mirror_phone_ootd": ("full_length_mirror",),
    "him_mirror_casual_fit": ("full_length_mirror",),
    "duo_mirror_ootd_selfie": ("full_length_mirror",),
    "her_mirror_standing_ootd": ("full_length_mirror",),
    "him_mirror_standing_ootd": ("full_length_mirror",),
    "duo_mirror_standing_ootd": ("full_length_mirror",),
    # Motorbike / scooter poses -> scooter_motorbike (1.12m)
    "her_motorbike_hip_lean": ("scooter_motorbike",),
    "him_motorbike_sit_cool": ("scooter_motorbike",),
    "her_scooter_side_stand_far": ("scooter_motorbike",),
    "him_scooter_lean_casual": ("scooter_motorbike",),
    # Bicycle pose -> bicycle_frame (1.00m)
    "her_bicycle_basket_stand": ("bicycle_frame",),
    # Car poses -> car_vehicle (1.48m)
    "her_car_window_portrait": ("car_vehicle",),
    "her_car_hood_casual_lean": ("car_vehicle",),
    "him_car_hood_casual_lean": ("car_vehicle",),
    "him_car_window_portrait": ("car_vehicle",),
    "duo_car_side_lean": ("car_vehicle",),
    # Seated chair / bench / table poses -> chair (0.82m), bench/curb, or table
    "her_cafe_chair_table_sit": ("standard_chair_bench", "cafe_work_table", "low_wall_curb_bench"),
    "him_cafe_chair_table_sit": ("standard_chair_bench", "cafe_work_table", "low_wall_curb_bench"),
    "her_cafe_garden_chair_chill": ("standard_chair_bench", "cafe_work_table", "low_wall_curb_bench"),
    "her_aodai_wooden_chair_tea": ("standard_chair_bench", "cafe_work_table", "low_wall_curb_bench"),
    # Sidewalk stool poses
    "him_sidewalk_stool_coffee": ("low_sidewalk_stool", "standard_chair_bench", "low_wall_curb_bench"),
    "her_sidewalk_stool_coffee": ("low_sidewalk_stool", "standard_chair_bench", "low_wall_curb_bench"),
    "duo_sidewalk_stool_chat": ("low_sidewalk_stool", "standard_chair_bench", "low_wall_curb_bench"),
    # Ledge / bench seated poses
    "her_sitting_ledge": (
        "low_wall_curb_bench",
        "standard_chair_bench",
        "stair_riser_flight",
        "balcony_railing_ledge",
    ),
    "her_bench_side_stretch": ("low_wall_curb_bench", "standard_chair_bench"),
    "duo_bench_sit_chat": ("low_wall_curb_bench", "standard_chair_bench", "stair_riser_flight"),
    # Staircase poses
    "him_sitting_steps": ("stair_riser_flight", "low_wall_curb_bench"),
    "her_stairs_sit_knees": ("stair_riser_flight", "low_wall_curb_bench"),
    "him_stairs_elbow_knee": ("stair_riser_flight", "low_wall_curb_bench"),
    "her_stairs_walk_up_back": ("stair_riser_flight",),
    "crew_stairs_sit_tier": ("stair_riser_flight", "low_wall_curb_bench"),
    # Railing / balcony lean poses
    "her_balcony_lean": ("balcony_railing_ledge",),
    "him_railing_look_away": ("balcony_railing_ledge",),
    "him_rooftop_railing_lean": ("balcony_railing_ledge",),
    "her_railing_sea_breeze": ("balcony_railing_ledge",),
    "her_mountain_railing_back_look": ("balcony_railing_ledge",),
    "duo_mountain_cafe_balcony_chill": ("balcony_railing_ledge", "cafe_work_table"),
    # Doorway frame poses -> doorway_entrance (2.10m)
    "her_doorway_peek_lean": ("doorway_entrance",),
    "him_doorway_frame_lean": ("doorway_entrance",),
    # Tree / utility pole / lamp post lean poses
    "her_tree_pole_lean": ("concrete_utility_pole", "street_lamp_post", "potted_plant_planter"),
    "him_tree_pole_lean": ("concrete_utility_pole", "street_lamp_post", "potted_plant_planter"),
    "her_tree_trunk_peek": ("concrete_utility_pole", "street_lamp_post", "potted_plant_planter"),
    # Festive tree / blossom / courtyard plant poses -> potted_plant_planter / festive tree (1.60m-2.25m)
    "her_courtyard_plant_stand": ("potted_plant_planter",),
    "her_floral_branch_gentle_touch": ("potted_plant_planter",),
    "her_xmas_tree_glow_stand": ("potted_plant_planter", "street_lamp_post", "doorway_entrance"),
    "her_aodai_blossom_branch": ("potted_plant_planter",),
    # Cafe table / cup / elbow-rest poses
    "her_cafe_chin_rest": ("cafe_work_table", "ground_window_shutter", "standard_chair_bench"),
    "him_cafe_lean_forward": ("cafe_work_table", "ground_window_shutter", "standard_chair_bench"),
    "her_cafe_hold_cup": ("cafe_work_table", "ground_window_shutter", "standard_chair_bench", "doorway_entrance"),
    "him_cafe_hold_cup": ("cafe_work_table", "standard_chair_bench", "doorway_entrance", "balcony_railing_ledge"),
    "her_reading_book_cafe": ("cafe_work_table", "ground_window_shutter", "standard_chair_bench"),
    "duo_cafe_table_chat": ("cafe_work_table", "ground_window_shutter", "standard_chair_bench"),
    "her_cafe_terrace_mountain_gaze": ("cafe_work_table", "balcony_railing_ledge", "standard_chair_bench"),
    "her_cafe_window_cup_daydream": ("ground_window_shutter", "cafe_work_table", "standard_chair_bench"),
    "her_holiday_cafe_warm_cup": ("cafe_work_table", "ground_window_shutter", "potted_plant_planter"),
    "crew_holiday_party_toast": ("cafe_work_table", "potted_plant_planter"),
    # Crosswalk poses
    "her_crosswalk_stride": ("crosswalk_stripe_band",),
    "him_crosswalk_stride": ("crosswalk_stripe_band",),
}


def compute_curriculum_hard_weights(
    rollout_rewards: torch.Tensor,
    hard_threshold: float = DEFAULT_CURRICULUM_HARD_THRESHOLD,
    hard_bonus: float = DEFAULT_CURRICULUM_HARD_BONUS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-image curriculum hard-example weights `w_{hard,i} = 1.0 + hard_bonus * I(R_bar_i < hard_threshold)`.

    Images whose group-mean rollout reward `R_bar_i` falls below `hard_threshold` (e.g. difficult prop/scale/clutter
    scenes) receive amplified policy-gradient updates (`1.0 + hard_bonus`, default `1.6x`).

    Args:
        rollout_rewards: `[B, K]` scalar rollout rewards `R_{i,k}`.
        hard_threshold: Mean rollout reward cutoff (`0.65`).
        hard_bonus: Additive weight bonus for hard images (`0.60`).

    Returns:
        `(w_hard, is_hard)` where `w_hard` has shape `[B, 1]` and `is_hard` is `[B, 1]` boolean mask.
    """
    mean_r = rollout_rewards.mean(dim=1, keepdim=True)
    is_hard = mean_r < float(hard_threshold)
    w_hard = 1.0 + float(hard_bonus) * is_hard.to(rollout_rewards.dtype)
    return w_hard, is_hard


class TigrisDirectorRewardEnv(nn.Module):
    """Vectorized physical + aesthetic RL reward environment for TigrisDirectorNet (22 scenes, 100 poses, 16 rulers).

    Total scalar reward:
        R_k = 0.40 * R_pose_compat + 0.25 * R_metric_scale + 0.20 * R_ground_physics + 0.15 * R_harmony
    """

    def __init__(self, taxonomy_path: Path = DEFAULT_TAXONOMY_PATH) -> None:
        super().__init__()
        raw = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
        group_map = {str(k): int(v) for k, v in raw["subject_groups"].items()}
        scene_to_idx = {name: i for i, name in enumerate(SCENE_CLASSES)}
        pose_to_idx = {name: i for i, name in enumerate(POSE_CLASSES)}
        ruler_to_idx = {name: i for i, name in enumerate(REF_ANCHOR_CLASSES)}

        num_poses = len(POSE_CLASSES)
        num_scenes = len(SCENE_CLASSES)
        num_rulers = len(REF_ANCHOR_CLASSES)

        pose_group = torch.zeros(num_poses, dtype=torch.long)
        pose_scale = torch.tensor(POSE_SHOT_SCALE_INDICES, dtype=torch.long)
        pose_scene_compat = torch.zeros((num_poses, num_scenes), dtype=torch.bool)

        for p in raw["poses"]:
            p_idx = int(p["index"])
            pose_group[p_idx] = group_map[str(p["category"])]
            pose_scale[p_idx] = SHOT_SCALE_CLASSES.index(str(p["shot_scale"]))
            for sc_name in p["compatible_scenes"]:
                if sc_name in scene_to_idx:
                    pose_scene_compat[p_idx, scene_to_idx[sc_name]] = True

        pose_prop_mask = torch.zeros(num_poses, dtype=torch.bool)
        pose_req_rulers = torch.zeros((num_poses, num_rulers), dtype=torch.float32)
        for p_name, req_names in _PROP_POSE_REQUIRED_RULERS.items():
            if p_name not in pose_to_idx:
                continue
            p_idx = pose_to_idx[p_name]
            pose_prop_mask[p_idx] = True
            for r_name in req_names:
                pose_req_rulers[p_idx, ruler_to_idx[r_name]] = 1.0

        scenic_mask = torch.zeros(num_scenes, dtype=torch.bool)
        for sc_name in SCENIC_RULE_OF_THIRDS_SCENES:
            scenic_mask[scene_to_idx[sc_name]] = True

        ruler_heights = torch.tensor(
            [CANONICAL_RULER_HEIGHTS_M[r] for r in REF_ANCHOR_CLASSES],
            dtype=torch.float32,
        )
        human_heights = torch.tensor(HUMAN_HEIGHT_BY_GROUP_M, dtype=torch.float32)

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 4.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ) / 4.0
        sobel_kernels = torch.stack((sobel_x, sobel_y), dim=0).unsqueeze(1)  # [2, 1, 3, 3]

        self.register_buffer("pose_subject_group", pose_group, persistent=False)
        self.register_buffer("pose_shot_scale", pose_scale, persistent=False)
        self.register_buffer("pose_scene_compat", pose_scene_compat, persistent=False)
        self.register_buffer("pose_prop_mask", pose_prop_mask, persistent=False)
        self.register_buffer("pose_req_rulers", pose_req_rulers, persistent=False)
        self.register_buffer("scenic_scene_mask", scenic_mask, persistent=False)
        self.register_buffer("ruler_heights_m", ruler_heights, persistent=False)
        self.register_buffer("human_heights_m", human_heights, persistent=False)
        self.register_buffer("sobel_kernels", sobel_kernels, persistent=False)
        self.festive_scene_idx = scene_to_idx["festive_holiday_tet"]
        self.planter_ruler_idx = ruler_to_idx["potted_plant_planter"]

    def precompute_head_clutter_map(self, images: torch.Tensor) -> torch.Tensor:
        """Compute `[B, 1, H, W]` high-frequency Sobel edge + dark-branch head-halo clutter map."""
        with torch.no_grad():
            gray = (
                0.299 * images[:, 0:1, :, :]
                + 0.587 * images[:, 1:2, :, :]
                + 0.114 * images[:, 2:3, :, :]
            )
            grads = F.conv2d(gray, self.sobel_kernels, padding=1)
            edge_mag = torch.sqrt(grads[:, 0:1].square() + grads[:, 1:2].square() + 1e-6)
            local_bg = F.avg_pool2d(gray, kernel_size=15, stride=1, padding=7)
            dark_intrusion = F.relu(local_bg - gray - 0.08) * edge_mag
            raw_clutter = 0.65 * edge_mag + 1.85 * dark_intrusion
            return F.avg_pool2d(raw_clutter, kernel_size=25, stride=1, padding=12)

    def compute_ruler_implied_human_height(
        self,
        ruler_obs_height: torch.Tensor,
        ref_anchor_multi_hot: torch.Tensor,
        scene_index: torch.Tensor,
        subject_group: torch.Tensor,
    ) -> torch.Tensor:
        """Convert observed 16-class metric ruler height fraction into physical human height fraction."""
        bsz = ruler_obs_height.shape[0]
        ruler_m = self.ruler_heights_m.unsqueeze(0).expand(bsz, -1).clone()
        is_festive = scene_index == self.festive_scene_idx
        if bool(is_festive.any().item()):
            ruler_m[is_festive, self.planter_ruler_idx] = FESTIVE_TREE_HEIGHT_M

        active = (ref_anchor_multi_hot > 0.5).to(torch.float32)
        active_sum = active.sum(dim=1)
        eff_ruler_m = torch.where(
            active_sum > 0.5,
            (active * ruler_m).sum(dim=1) / torch.clamp(active_sum, min=1.0),
            torch.full_like(active_sum, 1.65),
        )
        human_m = self.human_heights_m[subject_group.clamp(0, 3)]
        implied = ruler_obs_height * (human_m / torch.clamp(eff_ruler_m, min=0.35))
        return torch.clamp(implied, min=0.15, max=0.95)

    def _resolve_subject_group(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if "subject_group_code" in batch:
            return batch["subject_group_code"].long().clamp(0, 3)
        telemetry = batch["telemetry"]
        return torch.round(telemetry[:, 5] * 3.0).long().clamp(0, 3)

    def compute_reward(
        self,
        batch: dict[str, torch.Tensor],
        pose_k: torch.Tensor,
        scale_k: torch.Tensor,
        cx_k: torch.Tensor,
        cy_k: torch.Tensor,
        h_k: torch.Tensor,
        delta_zoom_k: torch.Tensor | None = None,
        head_clutter_map: torch.Tensor | None = None,
        scene_k: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute vectorized physical & aesthetic RL rewards on GPU/CPU without Python loops.

        Args:
            batch: Ground-truth batch dict with `image` `[B, 3, 224, 224]`, `telemetry` `[B, 7]`,
                   `scene_index` `[B]`, `pose_multi_hot` `[B, 100]`, `camera_reg_target` `[B, 6]`,
                   and optional `ref_anchor_multi_hot` `[B, 16]`, `has_ref_labels` `[B]`,
                   `metric_ref_geom_target` `[B, 6]`.
            pose_k: Sampled pose indices `[B, K]` or `[B]` in `0..99`.
            scale_k: Sampled shot scale indices `[B, K]` or `[B]` in `0..2`.
            cx_k: Sampled normalized horizontal center `[B, K]` or `[B]`.
            cy_k: Sampled normalized vertical center `[B, K]` or `[B]`.
            h_k: Sampled normalized human bounding-box height `[B, K]` or `[B]`.
            delta_zoom_k: Optional sampled log2 zoom delta `[B, K]` or `[B]`.
            head_clutter_map: Optional precomputed `[B, 1, H, W]` clutter tensor from `precompute_head_clutter_map`.
            scene_k: Optional sampled scene indices `[B, K]` or `[B]` in `0..21` for joint discrete
                     `(pose, shot_scale, scene)` GRPO policy optimization.

        Returns:
            Dict containing `"total_reward"`, `"pose_compat"`, `"metric_scale"`, `"ground_physics"`, `"harmony"`.
        """
        with torch.no_grad():
            squeeze_k = pose_k.ndim == 1
            if squeeze_k:
                pose_idx = pose_k.unsqueeze(1).long()
                scale_idx = scale_k.unsqueeze(1).long()
                cx = cx_k.unsqueeze(1).to(torch.float32)
                cy = cy_k.unsqueeze(1).to(torch.float32)
                bh = h_k.unsqueeze(1).to(torch.float32)
                dz = delta_zoom_k.unsqueeze(1).to(torch.float32) if delta_zoom_k is not None else None
                sc_pred = scene_k.unsqueeze(1).long() if scene_k is not None else None
            else:
                pose_idx = pose_k.long()
                scale_idx = scale_k.long()
                cx = cx_k.to(torch.float32)
                cy = cy_k.to(torch.float32)
                bh = h_k.to(torch.float32)
                dz = delta_zoom_k.to(torch.float32) if delta_zoom_k is not None else None
                sc_pred = scene_k.long() if scene_k is not None else None

            images = batch["image"]
            bsz, k_rollouts = pose_idx.shape
            device = images.device
            pose_idx = pose_idx.clamp(0, len(POSE_CLASSES) - 1)
            scale_idx = scale_idx.clamp(0, len(SHOT_SCALE_CLASSES) - 1)
            if sc_pred is not None:
                sc_pred = sc_pred.clamp(0, len(SCENE_CLASSES) - 1)

            scene_index = batch["scene_index"].long().clamp(0, len(SCENE_CLASSES) - 1)
            gt_group = self._resolve_subject_group(batch)
            # Telemetry subject_group one-hot consistency (`[B, 4]`)
            gt_group_onehot = F.one_hot(gt_group, num_classes=4).to(torch.float32)
            sampled_pose_group = self.pose_subject_group[pose_idx]  # [B, K]
            sampled_group_onehot = F.one_hot(sampled_pose_group, num_classes=4).to(torch.float32)
            same_group = (sampled_group_onehot * gt_group_onehot.unsqueeze(1)).sum(dim=-1) > 0.5  # [B, K]

            # 1. R_pose_compat in [-0.5, +1.0]
            pose_mh = batch["pose_multi_hot"].to(torch.float32)
            in_gt_pose = torch.gather(pose_mh, dim=1, index=pose_idx) > 0.5  # [B, K]

            scene_expand = scene_index.unsqueeze(1).expand(bsz, k_rollouts)
            is_scene_compat = self.pose_scene_compat[pose_idx, scene_expand]  # [B, K]

            is_prop_pose = self.pose_prop_mask[pose_idx]  # [B, K]
            if "ref_anchor_multi_hot" in batch:
                ref_mh = batch["ref_anchor_multi_hot"].to(torch.float32)  # [B, 16]
                if "has_ref_labels" in batch:
                    has_ref_lbl = batch["has_ref_labels"].to(torch.float32) > 0.5
                else:
                    has_ref_lbl = torch.ones(bsz, dtype=torch.bool, device=device)
                req_rulers_bk = self.pose_req_rulers[pose_idx]  # [B, K, 16]
                has_req_ruler = (ref_mh.unsqueeze(1) * req_rulers_bk).sum(dim=-1) > 0.5  # [B, K]
                missing_prop = is_prop_pose & torch.where(
                    has_ref_lbl.unsqueeze(1),
                    ~has_req_ruler,
                    ~is_scene_compat,
                )
            else:
                missing_prop = is_prop_pose & (~is_scene_compat)

            expected_pose_scale = self.pose_shot_scale[pose_idx]  # [B, K]
            scale_matches = scale_idx == expected_pose_scale

            # Compose R_pose_compat:
            # +1.0 if in ground-truth pose_multi_hot (slight -0.18 if scale_k mismatches pose scale)
            # +0.35 if compatible with scene_index & matching subject_group & no missing prop
            # -0.5 if wrong subject_group OR prop-dependent pose without required ruler/prop
            # -0.15 if matching subject_group & no missing prop, but scene incompatible
            r_pose = torch.full((bsz, k_rollouts), -0.15, dtype=torch.float32, device=device)
            compat_valid = same_group & (~missing_prop) & is_scene_compat
            r_pose = torch.where(
                compat_valid,
                torch.where(scale_matches, torch.full_like(r_pose, 0.35), torch.full_like(r_pose, 0.22)),
                r_pose,
            )
            gt_valid = same_group & in_gt_pose
            r_pose = torch.where(
                gt_valid,
                torch.where(scale_matches, torch.full_like(r_pose, 1.00), torch.full_like(r_pose, 0.82)),
                r_pose,
            )
            hard_violation = (~same_group) | ((~in_gt_pose) & missing_prop)
            r_pose = torch.where(hard_violation, torch.full_like(r_pose, -0.50), r_pose)

            if sc_pred is not None:
                scene_matches_gt = sc_pred == scene_expand
                pred_scene_pose_compat = self.pose_scene_compat[pose_idx, sc_pred]
                wrong_scene_pen = torch.where(
                    pred_scene_pose_compat,
                    torch.full_like(r_pose, 0.24),
                    torch.full_like(r_pose, 0.38),
                )
                r_pose = r_pose - torch.where(scene_matches_gt, torch.zeros_like(r_pose), wrong_scene_pen)

            r_pose = torch.clamp(r_pose, min=-0.50, max=1.00)

            # 2. R_metric_scale in [0.0, +1.0]
            if "ruler_target_h" in batch:
                h_ref = batch["ruler_target_h"].to(torch.float32)
                h_gt = batch["camera_reg_target"][:, 5].to(torch.float32) if "camera_reg_target" in batch else h_ref
            elif "camera_reg_target" in batch:
                h_gt = batch["camera_reg_target"][:, 5].to(torch.float32)
                h_ref = h_gt
            elif "ruler_obs_height" in batch and "ref_anchor_multi_hot" in batch:
                h_ref = self.compute_ruler_implied_human_height(
                    batch["ruler_obs_height"].to(torch.float32),
                    batch["ref_anchor_multi_hot"].to(torch.float32),
                    scene_index,
                    gt_group,
                )
                h_gt = h_ref
            else:
                h_gt = torch.full((bsz,), 0.52, dtype=torch.float32, device=device)
                h_ref = h_gt

            denom_h = torch.clamp(h_gt, min=0.18).unsqueeze(1)
            r_scale = torch.exp(-4.0 * torch.abs(bh - h_ref.unsqueeze(1)) / denom_h)
            if dz is not None and "camera_reg_target" in batch:
                dz_gt = batch["camera_reg_target"][:, 2:3].to(torch.float32)
                zoom_bonus = 0.94 + 0.06 * torch.exp(-2.0 * torch.abs(dz - dz_gt))
                r_scale = r_scale * zoom_bonus
            r_scale = torch.clamp(r_scale, min=0.0, max=1.0)

            # 3. R_ground_physics in [-0.4, +0.8]
            foot_y = cy + 0.5 * bh
            head_top_y = cy - 0.5 * bh

            if "camera_reg_target" in batch:
                cy_gt = batch["camera_reg_target"][:, 4].to(torch.float32)
                foot_gt = cy_gt + 0.5 * h_gt
            else:
                foot_gt = torch.full((bsz,), 0.88, dtype=torch.float32, device=device)

            if "y_horizon" in batch:
                y_hor = batch["y_horizon"].to(torch.float32)
            elif "metric_ref_geom_target" in batch:
                y_hor = torch.clamp(-0.15 + 1.00 * batch["metric_ref_geom_target"][:, 4].to(torch.float32), -0.10, 0.58)
                y_hor = torch.minimum(y_hor, foot_gt - 0.05)
            else:
                y_hor = torch.minimum(torch.full((bsz,), 0.42, dtype=torch.float32, device=device), foot_gt - 0.05)

            above_horizon = F.relu(y_hor.unsqueeze(1) - foot_y)
            corridor_floor = torch.minimum(torch.full_like(foot_gt, 0.64), foot_gt - 0.03).unsqueeze(1)
            below_corridor = F.relu(corridor_floor - foot_y)
            off_bottom = F.relu(foot_y - 0.986)
            clipped_head = head_top_y < 0.01
            head_clip_depth = F.relu(0.01 - head_top_y)

            foot_align = torch.exp(-4.5 * torch.abs(foot_y - foot_gt.unsqueeze(1)))
            r_ground = 0.52 + 0.28 * foot_align
            r_ground = r_ground - torch.where(
                above_horizon > 0.0,
                0.88 + 3.0 * above_horizon,
                torch.zeros_like(r_ground),
            )
            r_ground = r_ground - 3.5 * below_corridor - 4.0 * off_bottom
            r_ground = r_ground - torch.where(
                clipped_head,
                0.98 + 4.0 * head_clip_depth,
                torch.zeros_like(r_ground),
            )
            r_ground = torch.clamp(r_ground, min=-0.40, max=0.80)

            # 4. R_harmony in [0.0, +0.7]
            clutter_map = (
                head_clutter_map
                if head_clutter_map is not None
                else self.precompute_head_clutter_map(images)
            )
            y_head_center = torch.clamp(cy - 0.36 * bh, min=0.04, max=0.92)
            gx = 2.0 * torch.clamp(cx, min=0.02, max=0.98) - 1.0
            gy = 2.0 * y_head_center - 1.0
            sample_grid = torch.stack((gx, gy), dim=-1).unsqueeze(2)  # [B, K, 1, 2]
            head_clutter = (
                F.grid_sample(
                    clutter_map,
                    sample_grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )
                .squeeze(1)
                .squeeze(-1)
            )  # [B, K]
            low_clutter_score = torch.exp(-1.35 * torch.clamp(head_clutter, min=0.0))

            dist_thirds = torch.minimum(torch.abs(cx - 0.34), torch.abs(cx - 0.66))
            thirds_score = torch.exp(-8.5 * dist_thirds)

            if "camera_reg_target" in batch:
                cx_gt = batch["camera_reg_target"][:, 3:4].to(torch.float32)
            else:
                cx_gt = torch.full((bsz, 1), 0.50, dtype=torch.float32, device=device)
            non_scenic_score = 0.65 * torch.exp(-4.0 * torch.abs(cx - cx_gt)) + 0.35 * torch.exp(
                -6.0 * F.relu(torch.abs(cx - 0.50) - 0.22)
            )

            is_scenic = self.scenic_scene_mask[scene_index].unsqueeze(1)  # [B, 1]
            comp_score = torch.where(is_scenic, thirds_score, non_scenic_score)
            r_harmony = torch.clamp(0.40 * low_clutter_score + 0.30 * comp_score, min=0.0, max=0.70)

            total = 0.40 * r_pose + 0.25 * r_scale + 0.20 * r_ground + 0.15 * r_harmony

            out = {
                "total_reward": total,
                "pose_compat": r_pose,
                "metric_scale": r_scale,
                "ground_physics": r_ground,
                "harmony": r_harmony,
            }
            if squeeze_k:
                return {k: v.squeeze(1) for k, v in out.items()}
            return out

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        pose_k: torch.Tensor,
        scale_k: torch.Tensor,
        cx_k: torch.Tensor,
        cy_k: torch.Tensor,
        h_k: torch.Tensor,
        delta_zoom_k: torch.Tensor | None = None,
        head_clutter_map: torch.Tensor | None = None,
        scene_k: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.compute_reward(
            batch=batch,
            pose_k=pose_k,
            scale_k=scale_k,
            cx_k=cx_k,
            cy_k=cy_k,
            h_k=h_k,
            delta_zoom_k=delta_zoom_k,
            head_clutter_map=head_clutter_map,
            scene_k=scene_k,
        )


def evaluate_policy_outputs_reward(
    reward_env: TigrisDirectorRewardEnv,
    batch: dict[str, torch.Tensor],
    outputs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Evaluate greedy policy outputs (`argmax` pose & scale, continuous `camera_reg`) under `reward_env`."""
    pred_pose = torch.argmax(outputs["pose_logits"], dim=-1)
    pred_scale = torch.argmax(outputs["shot_scale_logits"], dim=-1)
    cam_reg = outputs["camera_reg"]
    return reward_env.compute_reward(
        batch=batch,
        pose_k=pred_pose,
        scale_k=pred_scale,
        cx_k=cam_reg[:, 3],
        cy_k=cam_reg[:, 4],
        h_k=cam_reg[:, 5],
        delta_zoom_k=cam_reg[:, 2],
    )
