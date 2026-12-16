"""Vectorized PyTorch Physics-Calibrated Log-Scale, Hero-Scene & Ground-Gated Reward Env for TigrisDirectorNet v24.

Evaluates `K` rollouts across a batch of `B` `3x224x224` images + `7D` IMU telemetry on GPU (MPS/CUDA) or CPU:
  R_k = 0.36 * R_pose_compat + 0.22 * R_metric_scale_eff + 0.20 * R_ground_physics + 0.12 * R_harmony + 0.10 * R_hero_scene
        - 0.50 * I(shoe pose 100..102 on a non-ground / upright-architecture row)
        + R_priority_compat (chair+table sit, wooden armchair tea, beach stroll / wave walk)
        - 0.20 * I(stairs_steps predicted on pole / facade / shopfront / street / plaza rows)

v24 upgrades (user-flagged Pixel_10 physics flaws):
1. Log-scale height floor lowered `0.12 -> 0.10` (`|log(max(h_hat, 0.10) / max(h_gt, 0.10))|`).
2. `2.2x` Far-Scale focus for `h_gt <= 0.28` and wide-beach (`waterfront_beach`, `h_gt <= 0.32`) rows, plus an explicit
   over-prediction penalty (up to `-0.60` effective scale reward) whenever `h_hat > 1.30 * h_gt` on those rows.
3. Strict visual ground-only gate: the steep-down creative ground law only applies to real ground-surface rows
   (`ground_surface_mask` or shoe-pose GT); upright plaza / facade / statue rows at `pitch <= -24` are scored with the
   normal standing law and any shoe pose `100..102` costs an extra `-0.50`.
4. Compatibility boosts for `him_cafe_chair_table_sit`, `her_cafe_chair_table_sit`, `her_aodai_wooden_chair_tea`,
   `duo_beach_sunset_stroll`, and `her_beach_wave_walk_back`.

Prior v23 notes (kept for reference):

Includes v23 upgrades (preserving 100% of v22 Hero-Scene Dominance & Extreme-Pitch Physics Laws):
1. **Symmetric Log-Scale Metric Depth Reward (`R_metric_scale`) + Far-Depth Focus Multiplier (`1.8x` when `h_gt <= 0.32`)**:
   - Combines scale-invariant symmetric log-ratio `exp(-3.2 * |log(max(h_k, 0.12) / max(h_gt, 0.12))|)` with
     relative height error so `6m..12m` `FAR` scenes (`h_gt in 0.17..0.31`) have sharp gradient parity with `NEAR`/`MID`.
   - Applies a `1.8x` Far-Depth Focus Multiplier on scale advantage when `h_gt <= 0.32` (`R_metric_scale_eff = 1.8 * R_scale - 0.8`),
     strongly penalizing over-predictions (`0.45` on a `0.22` far plaza/beach scene) while giving `+1.0` maximum scale reward
     to accurate `0.20..0.24` far predictions.
2. **Subject-Group Balanced RL Weighting**: `HIM` (`1.35x`) and `DUO` (`1.25x`) advantage multipliers for GRPO + Pairwise DPO.
3. **Hero-Scene Dominance & Extreme-Pitch IMU Physics Laws** (`pitch <= -24°` ground shoe creative poses; `pitch >= +20°`
   bottom-flush waist-up sky poses) + **Curriculum Hard-Focus Weighting** (`w_{hard,i} = 1.0 + 0.6 * I(R_bar_i < 0.65)`).
"""

from __future__ import annotations

import json
from pathlib import Path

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

STEEP_DOWN_PITCH_DEG = -24.0
STEEP_UP_PITCH_DEG = 20.0
SKY_BOTTOM_FLUSH_MIN_FOOT_Y = 0.93
SKY_FLOATING_FEET_MAX_FOOT_Y = 0.90

FAR_DEPTH_MAX_H = 0.32
FAR_DEPTH_SCALE_MULTIPLIER = 1.80
FAR_SCALE_V24_MAX_H = 0.28
FAR_SCALE_V24_MULTIPLIER = 2.20
OVERPRED_RATIO_V24 = 1.30
OVERPRED_PENALTY_V24 = 0.60
SYMMETRIC_LOG_H_MIN = 0.10
SYMMETRIC_LOG_H_BETA = 3.20

SHOE_GROUND_POSES: tuple[str, ...] = (
    "her_ground_shoe_shadow_step",
    "duo_ground_sneakers_touch",
    "crew_ground_shoe_circle",
)
ANTI_SHOE_UPRIGHT_PENALTY = 0.50

PRIORITY_COMPAT_POSES: tuple[str, ...] = (
    "him_cafe_chair_table_sit",
    "her_cafe_chair_table_sit",
    "her_aodai_wooden_chair_tea",
    "duo_beach_sunset_stroll",
    "her_beach_wave_walk_back",
)
PRIORITY_COMPAT_BONUS_GT = 0.10
PRIORITY_COMPAT_BONUS_COMPAT = 0.04

STAIRS_CONFUSION_GT_SCENES: tuple[str, ...] = (
    "tree_pole_pillar",
    "wall_facade",
    "doorway_shopfront",
    "street_walkway",
    "open_plaza",
)
STAIRS_CONFUSION_PENALTY = 0.20

DEFAULT_HIM_RL_WEIGHT = 1.35
DEFAULT_DUO_RL_WEIGHT = 1.25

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

HERO_DOMINANCE_SCENES: tuple[str, ...] = (
    "festive_holiday_tet",
    "waterfront_beach",
    "mountain_scenic_view",
    "mirror_elevator_indoor",
)

BACKGROUND_DISTRACTOR_SCENES: tuple[str, ...] = (
    "ledge_bench",
    "wall_facade",
    "street_walkway",
    "open_plaza",
    "corridor_arch",
)

BACKGROUND_DISTRACTOR_POSES: tuple[str, ...] = (
    "her_sitting_ledge",
    "her_bench_side_stretch",
    "duo_bench_sit_chat",
    "her_wall_cross_legs",
    "him_arms_crossed_wall",
    "him_wall_depth_lean",
)

CREATIVE_GROUND_POSES: tuple[str, ...] = (
    "her_ground_shoe_shadow_step",
    "duo_ground_sneakers_touch",
    "crew_ground_shoe_circle",
    "her_high_angle_look_up",
)

SOLO_CREATIVE_GROUND_POSES: tuple[str, ...] = (
    "her_ground_shoe_shadow_step",
    "her_high_angle_look_up",
)

SKY_CREATIVE_LOOKUP_POSES: tuple[str, ...] = (
    "her_sky_lookup_canopy_reach",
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


def decode_telemetry_pitch_deg(telemetry: torch.Tensor) -> torch.Tensor:
    """Decode camera pitch angle in degrees (`[-180, +180]`) from `telemetry[:, 0:2] = [sin(pitch), cos(pitch)]`."""
    sin_p = telemetry[:, 0].to(torch.float32)
    cos_p = telemetry[:, 1].to(torch.float32)
    return torch.rad2deg(torch.atan2(sin_p, cos_p))


def decode_telemetry_roll_deg(telemetry: torch.Tensor) -> torch.Tensor:
    """Decode camera roll angle in degrees (`[-180, +180]`) from `telemetry[:, 2:4] = [sin(roll), cos(roll)]`."""
    sin_r = telemetry[:, 2].to(torch.float32)
    cos_r = telemetry[:, 3].to(torch.float32)
    return torch.rad2deg(torch.atan2(sin_r, cos_r))


def compute_symmetric_log_scale_reward(
    h_pred: torch.Tensor,
    h_gt: torch.Tensor,
    h_ref: torch.Tensor | None = None,
    min_h: float = SYMMETRIC_LOG_H_MIN,
    log_beta: float = SYMMETRIC_LOG_H_BETA,
) -> torch.Tensor:
    """Combine symmetric log-ratio `exp(-3.2 * |log(max(h_k, 0.10) / max(h_gt, 0.10))|)` with relative height error."""
    target_ref = h_gt if h_ref is None else h_ref
    h_p_safe = torch.clamp(h_pred.to(torch.float32), min=float(min_h))
    h_g_safe = torch.clamp(h_gt.to(torch.float32), min=float(min_h))
    h_r = target_ref.to(torch.float32)
    if h_g_safe.ndim < h_p_safe.ndim:
        h_g_safe = h_g_safe.unsqueeze(1)
    if h_r.ndim < h_p_safe.ndim:
        h_r = h_r.unsqueeze(1)

    log_ratio_err = torch.abs(torch.log(h_p_safe / h_g_safe))
    r_log = torch.exp(-float(log_beta) * log_ratio_err)
    rel_err = torch.abs(h_pred.to(torch.float32) - h_r) / torch.clamp(h_g_safe, min=0.14)
    r_rel = torch.exp(-1.80 * rel_err)
    return torch.clamp(r_log * r_rel, min=0.0, max=1.0)


def compute_far_scale_effective_reward(
    r_scale: torch.Tensor,
    h_pred: torch.Tensor,
    h_gt: torch.Tensor,
    is_wide_beach: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply v24 Far-Scale focus (`2.2x` for `h_gt <= 0.28` / wide beach, `1.8x` for `h_gt <= 0.32`) + over-prediction.

    Args:
        r_scale: `[B, K]` raw scale reward in `[0, 1]`.
        h_pred: `[B, K]` predicted heights.
        h_gt: `[B]` ground-truth heights.
        is_wide_beach: optional `[B]` boolean mask of wide-beach rows (`2.2x` focus + over-prediction penalty).

    Returns:
        `(r_scale_eff, overpred_penalty)` both `[B, K]`.
    """
    h_g = h_gt.to(torch.float32).unsqueeze(1)
    focus = h_g <= FAR_SCALE_V24_MAX_H
    if is_wide_beach is not None:
        focus = focus | is_wide_beach.unsqueeze(1)
    mult = torch.where(
        focus,
        torch.full_like(h_g, FAR_SCALE_V24_MULTIPLIER),
        torch.where(h_g <= FAR_DEPTH_MAX_H, torch.full_like(h_g, FAR_DEPTH_SCALE_MULTIPLIER), torch.ones_like(h_g)),
    )
    r_eff = mult * r_scale - (mult - 1.0)
    over_frac = torch.clamp(
        F.relu(h_pred.to(torch.float32) - OVERPRED_RATIO_V24 * h_g) / torch.clamp(0.5 * h_g, min=0.05),
        min=0.0,
        max=1.0,
    )
    overpred_pen = torch.where(focus, OVERPRED_PENALTY_V24 * over_frac, torch.zeros_like(over_frac))
    return r_eff - overpred_pen, overpred_pen


def compute_subject_group_rl_weights(
    subject_group: torch.Tensor,
    him_weight: float = DEFAULT_HIM_RL_WEIGHT,
    duo_weight: float = DEFAULT_DUO_RL_WEIGHT,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return per-image subject-group policy gradient weights (`HER=1.0, HIM=1.35, DUO=1.25, CREW=1.0`)."""
    grp = subject_group.long().clamp(0, 3)
    lut = torch.tensor(
        [1.0, float(him_weight), float(duo_weight), 1.0],
        device=subject_group.device,
        dtype=dtype,
    )
    return lut[grp]


def compute_curriculum_hard_weights(
    rollout_rewards: torch.Tensor,
    hard_threshold: float = DEFAULT_CURRICULUM_HARD_THRESHOLD,
    hard_bonus: float = DEFAULT_CURRICULUM_HARD_BONUS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-image curriculum hard-example weights `w_{hard,i} = 1.0 + hard_bonus * I(R_bar_i < hard_threshold)`.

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
    """Vectorized physical, hero-scene & extreme-pitch RL reward environment for TigrisDirectorNet v22.

    Total scalar reward:
        R_k = 0.36 * R_pose_compat
            + 0.22 * R_metric_scale
            + 0.20 * R_ground_physics
            + 0.12 * R_harmony
            + 0.10 * R_hero_scene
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
        pose_scale = torch.zeros(num_poses, dtype=torch.long)
        for i, s_idx in enumerate(POSE_SHOT_SCALE_INDICES[:num_poses]):
            pose_scale[i] = int(s_idx)
        pose_scene_compat = torch.zeros((num_poses, num_scenes), dtype=torch.bool)

        for p in raw["poses"]:
            p_idx = int(p["index"])
            if not (0 <= p_idx < num_poses):
                continue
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
            if sc_name in scene_to_idx:
                scenic_mask[scene_to_idx[sc_name]] = True

        hero_scene_mask = torch.zeros(num_scenes, dtype=torch.bool)
        for sc_name in HERO_DOMINANCE_SCENES:
            if sc_name in scene_to_idx:
                hero_scene_mask[scene_to_idx[sc_name]] = True

        bg_distractor_scene_mask = torch.zeros(num_scenes, dtype=torch.bool)
        for sc_name in BACKGROUND_DISTRACTOR_SCENES:
            if sc_name in scene_to_idx:
                bg_distractor_scene_mask[scene_to_idx[sc_name]] = True

        bg_distractor_pose_mask = torch.zeros(num_poses, dtype=torch.bool)
        for p_name in BACKGROUND_DISTRACTOR_POSES:
            if p_name in pose_to_idx:
                bg_distractor_pose_mask[pose_to_idx[p_name]] = True

        creative_ground_pose_mask = torch.zeros(num_poses, dtype=torch.bool)
        for p_name in CREATIVE_GROUND_POSES:
            if p_name in pose_to_idx:
                creative_ground_pose_mask[pose_to_idx[p_name]] = True

        solo_creative_ground_pose_mask = torch.zeros(num_poses, dtype=torch.bool)
        for p_name in SOLO_CREATIVE_GROUND_POSES:
            if p_name in pose_to_idx:
                solo_creative_ground_pose_mask[pose_to_idx[p_name]] = True

        sky_lookup_pose_mask = torch.zeros(num_poses, dtype=torch.bool)
        for p_name in SKY_CREATIVE_LOOKUP_POSES:
            if p_name in pose_to_idx:
                sky_lookup_pose_mask[pose_to_idx[p_name]] = True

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
        self.register_buffer("hero_scene_mask", hero_scene_mask, persistent=False)
        self.register_buffer("bg_distractor_scene_mask", bg_distractor_scene_mask, persistent=False)
        self.register_buffer("bg_distractor_pose_mask", bg_distractor_pose_mask, persistent=False)
        self.register_buffer("creative_ground_pose_mask", creative_ground_pose_mask, persistent=False)
        self.register_buffer("solo_creative_ground_pose_mask", solo_creative_ground_pose_mask, persistent=False)
        self.register_buffer("sky_lookup_pose_mask", sky_lookup_pose_mask, persistent=False)
        self.register_buffer("ruler_heights_m", ruler_heights, persistent=False)
        self.register_buffer("human_heights_m", human_heights, persistent=False)
        self.register_buffer("sobel_kernels", sobel_kernels, persistent=False)
        shoe_pose_mask = torch.zeros(num_poses, dtype=torch.bool)
        for p_name in SHOE_GROUND_POSES:
            if p_name in pose_to_idx:
                shoe_pose_mask[pose_to_idx[p_name]] = True
        priority_pose_mask = torch.zeros(num_poses, dtype=torch.bool)
        for p_name in PRIORITY_COMPAT_POSES:
            if p_name in pose_to_idx:
                priority_pose_mask[pose_to_idx[p_name]] = True
        stairs_conf_scene_mask = torch.zeros(num_scenes, dtype=torch.bool)
        for sc_name in STAIRS_CONFUSION_GT_SCENES:
            if sc_name in scene_to_idx:
                stairs_conf_scene_mask[scene_to_idx[sc_name]] = True
        self.register_buffer("shoe_pose_mask", shoe_pose_mask, persistent=False)
        self.register_buffer("priority_pose_mask", priority_pose_mask, persistent=False)
        self.register_buffer("stairs_conf_scene_mask", stairs_conf_scene_mask, persistent=False)
        self.stairs_scene_idx = scene_to_idx["stairs_steps"]
        self.beach_scene_idx = scene_to_idx["waterfront_beach"]
        self.festive_scene_idx = scene_to_idx["festive_holiday_tet"]
        self.planter_ruler_idx = ruler_to_idx["potted_plant_planter"]
        self.full_body_scale_idx = SHOT_SCALE_CLASSES.index("FULL_BODY")
        self.half_body_scale_idx = SHOT_SCALE_CLASSES.index("HALF_BODY")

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

    def resolve_ground_surface_rows(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return `[B]` bool: True only for real ground-surface rows (explicit mask or shoe-pose `100..102` GT)."""
        if "ground_surface_mask" in batch:
            return batch["ground_surface_mask"].to(torch.float32) > 0.5
        pose_mh = batch["pose_multi_hot"].to(torch.float32)
        n = min(pose_mh.shape[1], self.shoe_pose_mask.shape[0])
        shoe = self.shoe_pose_mask[:n].to(pose_mh.dtype)
        return (pose_mh[:, :n] * shoe.unsqueeze(0)).sum(dim=1) > 0.5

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
        """Compute vectorized physical, hero-scene & extreme-pitch RL rewards on GPU/CPU without Python loops."""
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
            gt_group_onehot = F.one_hot(gt_group, num_classes=4).to(torch.float32)
            sampled_pose_group = self.pose_subject_group[pose_idx]  # [B, K]
            sampled_group_onehot = F.one_hot(sampled_pose_group, num_classes=4).to(torch.float32)
            same_group = (sampled_group_onehot * gt_group_onehot.unsqueeze(1)).sum(dim=-1) > 0.5  # [B, K]

            # Decode IMU camera pitch_deg from telemetry[:, 0:2] = [sin(pitch), cos(pitch)]
            pitch_deg = decode_telemetry_pitch_deg(batch["telemetry"])  # [B]
            gt_ground_row = self.resolve_ground_surface_rows(batch).unsqueeze(1)  # [B, 1]
            # v24 strict visual ground-only gate: steep-down creative law applies ONLY to real ground-surface rows.
            is_steep_down = (pitch_deg <= STEEP_DOWN_PITCH_DEG).unsqueeze(1) & gt_ground_row  # [B, 1]
            is_steep_up = (pitch_deg >= STEEP_UP_PITCH_DEG).unsqueeze(1)  # [B, 1]
            is_extreme_pitch = is_steep_down | is_steep_up  # [B, 1]

            foot_y = cy + 0.5 * bh  # [B, K]
            head_top_y = cy - 0.5 * bh  # [B, K]

            # 1. R_pose_compat (normal [-0.5, +1.0]; extreme pitch [-0.9, +1.0])
            pose_mh = batch["pose_multi_hot"].to(torch.float32)
            if pose_mh.shape[1] < len(POSE_CLASSES):
                pad_cols = len(POSE_CLASSES) - pose_mh.shape[1]
                pose_mh = F.pad(pose_mh, (0, pad_cols), value=0.0)
            in_gt_pose = torch.gather(pose_mh, dim=1, index=pose_idx) > 0.5  # [B, K]

            scene_expand = scene_index.unsqueeze(1).expand(bsz, k_rollouts)
            is_scene_compat = self.pose_scene_compat[pose_idx, scene_expand]  # [B, K]

            is_prop_pose = self.pose_prop_mask[pose_idx]  # [B, K]
            if "ref_anchor_multi_hot" in batch:
                ref_mh = batch["ref_anchor_multi_hot"].to(torch.float32)
                if "has_ref_labels" in batch:
                    has_ref_lbl = batch["has_ref_labels"].to(torch.float32) > 0.5
                else:
                    has_ref_lbl = torch.ones(bsz, dtype=torch.bool, device=device)
                req_rulers_bk = self.pose_req_rulers[pose_idx]
                has_req_ruler = (ref_mh.unsqueeze(1) * req_rulers_bk).sum(dim=-1) > 0.5
                missing_prop = is_prop_pose & torch.where(
                    has_ref_lbl.unsqueeze(1),
                    ~has_req_ruler,
                    ~is_scene_compat,
                )
            else:
                missing_prop = is_prop_pose & (~is_scene_compat)

            expected_pose_scale = self.pose_shot_scale[pose_idx]  # [B, K]
            scale_matches = scale_idx == expected_pose_scale

            r_pose_normal = torch.full((bsz, k_rollouts), -0.15, dtype=torch.float32, device=device)
            compat_valid = same_group & (~missing_prop) & is_scene_compat
            r_pose_normal = torch.where(
                compat_valid,
                torch.where(scale_matches, torch.full_like(r_pose_normal, 0.35), torch.full_like(r_pose_normal, 0.22)),
                r_pose_normal,
            )
            gt_valid = same_group & in_gt_pose
            r_pose_normal = torch.where(
                gt_valid,
                torch.where(scale_matches, torch.full_like(r_pose_normal, 1.00), torch.full_like(r_pose_normal, 0.82)),
                r_pose_normal,
            )
            # Penalize shooting ground-only/sky-only extreme-angle specialist poses at normal eye-level pitch
            is_ground_only_new = self.creative_ground_pose_mask[pose_idx] & (~in_gt_pose) & (pose_idx >= 100)
            is_sky_only_new = self.sky_lookup_pose_mask[pose_idx] & (~in_gt_pose)
            r_pose_normal = torch.where(
                is_ground_only_new | is_sky_only_new,
                torch.full_like(r_pose_normal, -0.45),
                r_pose_normal,
            )
            hard_violation = (~same_group) | ((~in_gt_pose) & missing_prop)
            r_pose_normal = torch.where(hard_violation, torch.full_like(r_pose_normal, -0.50), r_pose_normal)

            if sc_pred is not None:
                scene_matches_gt = sc_pred == scene_expand
                pred_scene_pose_compat = self.pose_scene_compat[pose_idx, sc_pred]
                wrong_scene_pen = torch.where(
                    pred_scene_pose_compat,
                    torch.full_like(r_pose_normal, 0.24),
                    torch.full_like(r_pose_normal, 0.38),
                )
                r_pose_normal = r_pose_normal - torch.where(
                    scene_matches_gt,
                    torch.zeros_like(r_pose_normal),
                    wrong_scene_pen,
                )
            r_pose_normal = torch.clamp(r_pose_normal, min=-0.50, max=1.00)

            # Extreme-Pitch Law A: Steep downward ground shot (`pitch_deg <= -24°`)
            # +1.0 for creative ground poses (`100..102` or `her_high_angle_look_up`), -0.8 for upright standing poses
            is_creative_ground = self.creative_ground_pose_mask[pose_idx]
            is_solo_ground = self.solo_creative_ground_pose_mask[pose_idx]
            gt_is_solo = (gt_group == 0) | (gt_group == 1)
            ground_group_ok = same_group | (gt_is_solo.unsqueeze(1) & is_solo_ground)
            r_pose_down = torch.full((bsz, k_rollouts), -0.80, dtype=torch.float32, device=device)
            r_pose_down = torch.where(
                is_creative_ground & (~ground_group_ok),
                torch.full_like(r_pose_down, -0.45),
                r_pose_down,
            )
            r_pose_down = torch.where(
                is_creative_ground & ground_group_ok,
                torch.where(scale_matches, torch.full_like(r_pose_down, 1.00), torch.full_like(r_pose_down, 0.88)),
                r_pose_down,
            )
            if sc_pred is not None:
                r_pose_down = r_pose_down - torch.where(
                    sc_pred == scene_expand,
                    torch.zeros_like(r_pose_down),
                    torch.full_like(r_pose_down, 0.18),
                )
            r_pose_down = torch.clamp(r_pose_down, min=-0.90, max=1.00)

            # Extreme-Pitch Law B: Steep upward sky/canopy shot (`pitch_deg >= +20°`)
            # +1.0 for bottom-flush half-body (`103: her_sky_lookup_canopy_reach` or `HALF_BODY` with `footY >= 0.93`),
            # -0.9 penalty for `FULL_BODY` poses with floating feet (`footY < 0.90`)
            is_sky_pose = self.sky_lookup_pose_mask[pose_idx]
            is_half_pose = expected_pose_scale == self.half_body_scale_idx
            is_full_pose_or_scale = (expected_pose_scale == self.full_body_scale_idx) | (
                scale_idx == self.full_body_scale_idx
            )
            is_bottom_flush = foot_y >= SKY_BOTTOM_FLUSH_MIN_FOOT_Y
            is_floating_feet = foot_y < SKY_FLOATING_FEET_MAX_FOOT_Y

            not_flush_shaped = 0.25 - 2.5 * F.relu(SKY_BOTTOM_FLUSH_MIN_FOOT_Y - foot_y)
            r_pose_up = torch.where(
                same_group & (is_sky_pose | is_half_pose),
                torch.where(is_bottom_flush, torch.full_like(foot_y, 1.00), not_flush_shaped),
                torch.full_like(foot_y, -0.45),
            )
            r_pose_up = torch.where(~same_group, torch.full_like(r_pose_up, -0.65), r_pose_up)
            r_pose_up = torch.where(
                is_full_pose_or_scale & (~is_floating_feet),
                torch.full_like(r_pose_up, -0.60),
                r_pose_up,
            )
            r_pose_up = torch.where(
                is_full_pose_or_scale & is_floating_feet,
                torch.full_like(r_pose_up, -0.90),
                r_pose_up,
            )
            if sc_pred is not None:
                r_pose_up = r_pose_up - torch.where(
                    sc_pred == scene_expand,
                    torch.zeros_like(r_pose_up),
                    torch.full_like(r_pose_up, 0.18),
                )
            r_pose_up = torch.clamp(r_pose_up, min=-0.90, max=1.00)

            r_pose = torch.where(is_steep_down, r_pose_down, torch.where(is_steep_up, r_pose_up, r_pose_normal))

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

            r_scale = compute_symmetric_log_scale_reward(
                h_pred=bh,
                h_gt=h_gt,
                h_ref=h_ref,
                min_h=SYMMETRIC_LOG_H_MIN,
                log_beta=SYMMETRIC_LOG_H_BETA,
            )
            if dz is not None and "camera_reg_target" in batch:
                dz_gt = batch["camera_reg_target"][:, 2:3].to(torch.float32)
                zoom_bonus = 0.94 + 0.06 * torch.exp(-2.0 * torch.abs(dz - dz_gt))
                r_scale = r_scale * zoom_bonus
            r_scale = torch.clamp(r_scale, min=0.0, max=1.0)

            # v24 Far-Scale Focus: 2.2x for h_gt <= 0.28 / wide beach, 1.8x for h_gt <= 0.32, plus explicit
            # over-prediction penalty when h_hat > 1.30 * h_gt (e.g. 0.38 on an 8m pole with h_gt = 0.22).
            is_wide_beach = (scene_index == self.beach_scene_idx) & (h_gt <= FAR_DEPTH_MAX_H)
            r_scale_eff, overpred_pen = compute_far_scale_effective_reward(
                r_scale=r_scale,
                h_pred=bh,
                h_gt=h_gt,
                is_wide_beach=is_wide_beach,
            )

            # 3. R_ground_physics in [-0.4, +0.8]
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
            off_bottom_normal = F.relu(foot_y - 0.986)
            clipped_head = head_top_y < 0.01
            head_clip_depth = F.relu(0.01 - head_top_y)

            foot_align = torch.exp(-4.5 * torch.abs(foot_y - foot_gt.unsqueeze(1)))
            r_ground_normal = 0.52 + 0.28 * foot_align
            r_ground_normal = r_ground_normal - torch.where(
                above_horizon > 0.0,
                0.88 + 3.0 * above_horizon,
                torch.zeros_like(r_ground_normal),
            )
            r_ground_normal = r_ground_normal - 3.5 * below_corridor - 4.0 * off_bottom_normal
            r_ground_normal = r_ground_normal - torch.where(
                clipped_head,
                0.98 + 4.0 * head_clip_depth,
                torch.zeros_like(r_ground_normal),
            )

            # Steep-down floor plane: whole frame is ground surface (no sky horizon cut)
            r_ground_down = (
                0.52
                + 0.28 * foot_align
                - 4.0 * F.relu(foot_y - 0.995)
                - 3.0 * F.relu(0.68 - foot_y)
                - torch.where(clipped_head, 0.98 + 4.0 * head_clip_depth, torch.zeros_like(foot_align))
            )

            # Steep-up sky plane: waist-up must sit flush to bottom edge (`foot_y >= 0.93`, up to `1.005`), never float!
            sky_foot_target = torch.clamp(foot_gt, min=0.955, max=0.995).unsqueeze(1)
            sky_flush_align = torch.exp(-6.0 * torch.abs(foot_y - sky_foot_target))
            sky_float_pen = F.relu(SKY_BOTTOM_FLUSH_MIN_FOOT_Y - foot_y)
            r_ground_up = (
                0.52
                + 0.28 * sky_flush_align
                - torch.where(sky_float_pen > 0.0, 0.55 + 4.5 * sky_float_pen, torch.zeros_like(foot_y))
                - 4.0 * F.relu(foot_y - 1.015)
                - torch.where(clipped_head, 0.98 + 4.0 * head_clip_depth, torch.zeros_like(foot_y))
            )

            r_ground = torch.where(
                is_steep_down,
                r_ground_down,
                torch.where(is_steep_up, r_ground_up, r_ground_normal),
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

            is_scenic = self.scenic_scene_mask[scene_index].unsqueeze(1) & (~is_extreme_pitch)
            comp_score = torch.where(is_scenic, thirds_score, non_scenic_score)
            r_harmony = torch.clamp(0.40 * low_clutter_score + 0.30 * comp_score, min=0.0, max=0.70)

            # 5. R_hero_scene in [-0.50, +1.00] (Hero-Scene Dominance over background bench/wall props)
            gt_is_hero = self.hero_scene_mask[scene_index].unsqueeze(1)  # [B, 1]
            pose_is_bg_distractor = self.bg_distractor_pose_mask[pose_idx]  # [B, K]
            hero_pose_good = same_group & (in_gt_pose | (is_scene_compat & (~pose_is_bg_distractor)))

            hero_pose_term = torch.where(
                same_group & in_gt_pose,
                torch.full_like(r_pose, 0.65),
                torch.where(
                    hero_pose_good,
                    torch.full_like(r_pose, 0.45),
                    torch.where(
                        pose_is_bg_distractor,
                        torch.full_like(r_pose, -0.40),
                        torch.full_like(r_pose, -0.25),
                    ),
                ),
            )
            if sc_pred is not None:
                pred_is_bg_distractor = self.bg_distractor_scene_mask[sc_pred]
                hero_scene_term = torch.where(
                    sc_pred == scene_expand,
                    torch.full_like(r_pose, 0.35),
                    torch.where(
                        pred_is_bg_distractor,
                        torch.full_like(r_pose, -0.45),
                        torch.full_like(r_pose, -0.20),
                    ),
                )
                non_hero_score = torch.where(
                    sc_pred == scene_expand,
                    torch.full_like(r_pose, 0.50),
                    torch.zeros_like(r_pose),
                )
            else:
                hero_scene_term = torch.where(
                    hero_pose_good,
                    torch.full_like(r_pose, 0.35),
                    torch.full_like(r_pose, -0.10),
                )
                non_hero_score = torch.where(
                    same_group & (in_gt_pose | is_scene_compat),
                    torch.full_like(r_pose, 0.50),
                    torch.zeros_like(r_pose),
                )

            r_hero_normal = torch.where(gt_is_hero, hero_pose_term + hero_scene_term, non_hero_score)
            r_hero_extreme = torch.where(r_pose >= 0.75, torch.full_like(r_pose, 0.85), torch.full_like(r_pose, -0.35))
            r_hero = torch.clamp(
                torch.where(is_extreme_pitch, r_hero_extreme, r_hero_normal),
                min=-0.50,
                max=1.00,
            )

            # 6. v24 anti-shoe-on-upright-scene penalty (-0.50 whenever 100..102 predicted on a non-ground row)
            is_shoe_pose = self.shoe_pose_mask[pose_idx]  # [B, K]
            anti_shoe = (is_shoe_pose & (~gt_ground_row)).to(torch.float32) * ANTI_SHOE_UPRIGHT_PENALTY

            # 7. v24 priority compatibility boosts (chair+table sit, wooden armchair tea, beach stroll / wave walk)
            is_priority = self.priority_pose_mask[pose_idx] & same_group
            priority_bonus = torch.where(
                is_priority & in_gt_pose,
                torch.full_like(r_pose, PRIORITY_COMPAT_BONUS_GT),
                torch.where(
                    is_priority & compat_valid,
                    torch.full_like(r_pose, PRIORITY_COMPAT_BONUS_COMPAT),
                    torch.zeros_like(r_pose),
                ),
            )

            # 8. v24 rolling-shutter / facade -> stairs_steps scene confusion penalty
            if sc_pred is not None:
                gt_stairs_conf = self.stairs_conf_scene_mask[scene_index].unsqueeze(1)
                stairs_pen = ((sc_pred == self.stairs_scene_idx) & gt_stairs_conf).to(torch.float32) * STAIRS_CONFUSION_PENALTY
            else:
                stairs_pen = torch.zeros_like(r_pose)

            total = (
                0.36 * r_pose
                + 0.22 * r_scale_eff
                + 0.20 * r_ground
                + 0.12 * r_harmony
                + 0.10 * r_hero
                - anti_shoe
                + priority_bonus
                - stairs_pen
            )

            out = {
                "total_reward": total,
                "pose_compat": r_pose,
                "metric_scale": r_scale,
                "metric_scale_effective": r_scale_eff,
                "overpred_penalty": overpred_pen,
                "ground_physics": r_ground,
                "harmony": r_harmony,
                "hero_scene": r_hero,
                "anti_shoe_penalty": anti_shoe,
                "priority_bonus": priority_bonus,
                "stairs_confusion_penalty": stairs_pen,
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
    """Evaluate greedy policy outputs (`argmax` pose, scale & scene + continuous `camera_reg`) under `reward_env`."""
    pred_pose = torch.argmax(outputs["pose_logits"], dim=-1)
    pred_scale = torch.argmax(outputs["shot_scale_logits"], dim=-1)
    pred_scene = torch.argmax(outputs["scene_logits"], dim=-1)
    cam_reg = outputs["camera_reg"]
    return reward_env.compute_reward(
        batch=batch,
        pose_k=pred_pose,
        scale_k=pred_scale,
        cx_k=cam_reg[:, 3],
        cy_k=cam_reg[:, 4],
        h_k=cam_reg[:, 5],
        delta_zoom_k=cam_reg[:, 2],
        scene_k=pred_scene,
    )
