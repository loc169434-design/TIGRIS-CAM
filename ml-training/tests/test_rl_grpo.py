"""Unit tests for v23 `TigrisDirectorRewardEnv` (Symmetric Log-Scale Far-Depth, Hero-Scene & Extreme-Pitch)
and Subject-Group Balanced (`HIM=1.35x`, `DUO=1.25x`) GRPO + Pairwise DPO + Log-Height Loss RL."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch

from common.paths import load_weights_payload
from models.tigris_director_net import (
    POSE_CLASSES,
    REF_ANCHOR_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
    TigrisDirectorNet,
)
from rl.reward_env import (
    ANTI_SHOE_UPRIGHT_PENALTY,
    FAR_SCALE_V24_MULTIPLIER,
    OVERPRED_PENALTY_V24,
    PRIORITY_COMPAT_BONUS_GT,
    STAIRS_CONFUSION_PENALTY,
    TigrisDirectorRewardEnv,
    compute_curriculum_hard_weights,
    compute_far_scale_effective_reward,
    compute_subject_group_rl_weights,
    compute_symmetric_log_scale_reward,
    decode_telemetry_pitch_deg,
    decode_telemetry_roll_deg,
)
from rl.train_grpo_mps import (
    GRPOConfig,
    compute_grpo_step_loss,
    compute_shoe_gate_loss,
    compute_symmetric_log_height_loss,
    compute_v24_supervised_loss,
    train_grpo_model,
)
from tests.test_train_eval import _build_synthetic_dataset


def _make_festive_test_batch(
    batch_size: int = 2,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    subject_group_idx: int = 0,
    shot_scale_hint: float = 0.0,
    target_h: float = 0.50,
    target_cy: float = 0.63,
) -> dict[str, torch.Tensor]:
    """Create a scenic `festive_holiday_tet` batch with Sobel clutter at center (cx=0.50) and configurable IMU angles."""
    scene_to_idx = {s: i for i, s in enumerate(SCENE_CLASSES)}
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    ruler_to_idx = {r: i for i, r in enumerate(REF_ANCHOR_CLASSES)}

    images = torch.full((batch_size, 3, 224, 224), 0.72, dtype=torch.float32)
    y0, y1 = int(0.18 * 224), int(0.48 * 224)
    x0, x1 = int(0.43 * 224), int(0.57 * 224)
    yy = torch.arange(y0, y1).view(-1, 1)
    xx = torch.arange(x0, x1).view(1, -1)
    checker = (((yy // 2 + xx // 2) % 2 == 0).to(torch.float32) * 0.85 + 0.05).unsqueeze(0).expand(3, -1, -1)
    images[:, :, y0:y1, x0:x1] = checker.unsqueeze(0)

    p_rad = math.radians(pitch_deg)
    r_rad = math.radians(roll_deg)
    telemetry = torch.tensor(
        [
            [
                math.sin(p_rad),
                math.cos(p_rad),
                math.sin(r_rad),
                math.cos(r_rad),
                0.0,
                float(subject_group_idx) / 3.0,
                shot_scale_hint,
            ]
        ]
        * batch_size,
        dtype=torch.float32,
    )
    scene_index = torch.full((batch_size,), scene_to_idx["festive_holiday_tet"], dtype=torch.long)

    pose_mh = torch.zeros((batch_size, len(POSE_CLASSES)), dtype=torch.float32)
    if subject_group_idx == 1:
        pose_mh[:, pose_to_idx["him_tet_courtyard_stand"]] = 1.0
    elif subject_group_idx == 2:
        pose_mh[:, pose_to_idx["duo_tet_aodai_stroll"]] = 1.0
    else:
        pose_mh[:, pose_to_idx["her_xmas_tree_glow_stand"]] = 1.0
        pose_mh[:, pose_to_idx["her_aodai_blossom_branch"]] = 1.0

    ref_mh = torch.zeros((batch_size, len(REF_ANCHOR_CLASSES)), dtype=torch.float32)
    ref_mh[:, ruler_to_idx["potted_plant_planter"]] = 1.0

    camera_reg_target = torch.tensor(
        [[0.0, -roll_deg, 0.0, 0.34, target_cy, target_h]] * batch_size,
        dtype=torch.float32,
    )
    metric_ref_geom = torch.tensor(
        [[0.66, 0.88, 0.68, (target_h - 0.15) / 0.80, 0.55, 0.25]] * batch_size,
        dtype=torch.float32,
    )

    return {
        "image": images,
        "telemetry": telemetry,
        "scene_index": scene_index,
        "shot_scale_index": torch.zeros(batch_size, dtype=torch.long),
        "subject_group_code": torch.full((batch_size,), subject_group_idx, dtype=torch.long),
        "pose_multi_hot": pose_mh,
        "filter_index": torch.ones(batch_size, dtype=torch.long),
        "camera_reg_target": camera_reg_target,
        "ref_anchor_multi_hot": ref_mh,
        "has_ref_labels": torch.ones(batch_size, dtype=torch.float32),
        "metric_ref_geom_target": metric_ref_geom,
        "has_metric_ref": torch.ones(batch_size, dtype=torch.float32),
    }


def test_reward_env_pose_scale_ground_harmony_and_hero_scene() -> None:
    env = TigrisDirectorRewardEnv()
    batch = _make_festive_test_batch(batch_size=1)
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    scale_to_idx = {s: i for i, s in enumerate(SHOT_SCALE_CLASSES)}
    ruler_to_idx = {r: i for i, r in enumerate(REF_ANCHOR_CLASSES)}
    scene_to_idx = {s: i for i, s in enumerate(SCENE_CLASSES)}

    implied_h = env.compute_ruler_implied_human_height(
        ruler_obs_height=torch.tensor([0.68]),
        ref_anchor_multi_hot=batch["ref_anchor_multi_hot"],
        scene_index=batch["scene_index"],
        subject_group=torch.tensor([0]),
    )
    assert 0.46 <= float(implied_h.item()) <= 0.53

    chair_mh = torch.zeros((1, len(REF_ANCHOR_CLASSES)))
    chair_mh[0, ruler_to_idx["standard_chair_bench"]] = 1.0
    chair_implied = env.compute_ruler_implied_human_height(
        ruler_obs_height=torch.tensor([0.25]),
        ref_anchor_multi_hot=chair_mh,
        scene_index=torch.tensor([0]),
        subject_group=torch.tensor([0]),
    )
    assert 0.47 <= float(chair_implied.item()) <= 0.53

    pose_k = torch.tensor(
        [
            [
                pose_to_idx["her_xmas_tree_glow_stand"],
                pose_to_idx["her_aodai_graceful_walk"],
                pose_to_idx["duo_xmas_lights_close"],
                pose_to_idx["her_motorbike_hip_lean"],
                pose_to_idx["her_xmas_tree_glow_stand"],
                pose_to_idx["her_xmas_tree_glow_stand"],
            ]
        ],
        dtype=torch.long,
    )
    scale_k = torch.full((1, 6), scale_to_idx["FULL_BODY"], dtype=torch.long)
    cx_k = torch.tensor([[0.34, 0.34, 0.34, 0.34, 0.50, 0.50]], dtype=torch.float32)
    cy_k = torch.tensor([[0.63, 0.63, 0.63, 0.63, 0.35, 0.20]], dtype=torch.float32)
    h_k = torch.tensor([[0.50, 0.50, 0.50, 0.50, 0.92, 0.24]], dtype=torch.float32)
    dz_k = torch.zeros((1, 6), dtype=torch.float32)

    rew = env.compute_reward(batch, pose_k, scale_k, cx_k, cy_k, h_k, dz_k)
    tot = rew["total_reward"][0]
    p_comp = rew["pose_compat"][0]
    m_scale = rew["metric_scale"][0]
    g_phys = rew["ground_physics"][0]
    harm = rew["harmony"][0]
    hero = rew["hero_scene"][0]

    assert torch.all((p_comp >= -0.5001) & (p_comp <= 1.0001))
    assert torch.all((m_scale >= -1e-5) & (m_scale <= 1.0001))
    assert torch.all((g_phys >= -0.4001) & (g_phys <= 0.8001))
    assert torch.all((harm >= -1e-5) & (harm <= 0.7001))
    assert torch.all((hero >= -0.5001) & (hero <= 1.0001))

    expected_tot = 0.36 * p_comp + 0.22 * m_scale + 0.20 * g_phys + 0.12 * harm + 0.10 * hero
    assert torch.allclose(tot, expected_tot, atol=1e-5)

    assert abs(float(p_comp[0].item()) - 1.0) < 1e-5
    assert abs(float(p_comp[1].item()) - 0.35) < 1e-5
    assert abs(float(p_comp[2].item()) - (-0.5)) < 1e-5
    assert abs(float(p_comp[3].item()) - (-0.5)) < 1e-5

    assert float(m_scale[0].item()) > 0.98
    assert float(m_scale[4].item()) < 0.05
    assert float(g_phys[0].item()) > 0.75
    assert float(g_phys[4].item()) < 0.0
    assert abs(float(g_phys[5].item()) - (-0.4)) < 1e-5
    assert float(harm[0].item()) > float(harm[4].item()) + 0.20

    for bad_idx in (1, 2, 3, 4, 5):
        assert float(tot[0].item()) > float(tot[bad_idx].item()), f"Action 0 should beat action {bad_idx}"

    # Verify Hero-Scene Dominance: hero festive_holiday_tet pose+scene strictly beats background ledge_bench/wall_facade
    multi_prop_batch = _make_festive_test_batch(batch_size=1)
    multi_prop_batch["ref_anchor_multi_hot"][0, ruler_to_idx["low_wall_curb_bench"]] = 1.0
    scene_k = torch.tensor(
        [
            [
                scene_to_idx["festive_holiday_tet"],
                scene_to_idx["ledge_bench"],
                scene_to_idx["wall_facade"],
            ]
        ],
        dtype=torch.long,
    )
    p_hero = torch.tensor(
        [
            [
                pose_to_idx["her_xmas_tree_glow_stand"],
                pose_to_idx["her_sitting_ledge"],
                pose_to_idx["her_wall_cross_legs"],
            ]
        ],
        dtype=torch.long,
    )
    s_hero = torch.tensor(
        [[scale_to_idx["FULL_BODY"], scale_to_idx["FULL_BODY"], scale_to_idx["HALF_BODY"]]],
        dtype=torch.long,
    )
    cx3 = torch.full((1, 3), 0.34, dtype=torch.float32)
    cy3 = torch.full((1, 3), 0.63, dtype=torch.float32)
    h3 = torch.full((1, 3), 0.50, dtype=torch.float32)
    rew_hero = env.compute_reward(multi_prop_batch, p_hero, s_hero, cx3, cy3, h3, scene_k=scene_k)
    assert abs(float(rew_hero["hero_scene"][0, 0].item()) - 1.0) < 1e-5
    assert float(rew_hero["hero_scene"][0, 1].item()) < -0.25
    assert float(rew_hero["hero_scene"][0, 2].item()) < -0.25
    assert float(rew_hero["total_reward"][0, 0].item()) > float(rew_hero["total_reward"][0, 1].item()) + 0.25

    dummy_rollouts = torch.tensor([[0.40, 0.55, 0.60, 0.50], [0.70, 0.75, 0.80, 0.72]], dtype=torch.float32)
    w_hard, is_hard = compute_curriculum_hard_weights(dummy_rollouts, hard_threshold=0.65, hard_bonus=0.60)
    assert bool(is_hard[0, 0].item()) is True and bool(is_hard[1, 0].item()) is False
    assert abs(float(w_hard[0, 0].item()) - 1.60) < 1e-5
    assert abs(float(w_hard[1, 0].item()) - 1.00) < 1e-5


def test_v24_symmetric_log_scale_far_focus_overpred_and_group_weights() -> None:
    """Verify v24 symmetric log-scale reward (floor 0.10), 2.2x far focus (`h_gt <= 0.28`), over-pred penalty, HIM/DUO."""
    env = TigrisDirectorRewardEnv()
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    scale_to_idx = {s: i for i, s in enumerate(SHOT_SCALE_CLASSES)}

    # Symmetric log-ratio invariance: 2x error at FAR (0.22 -> 0.44) equals 2x error at MID (0.44 -> 0.88)
    loss_far = compute_symmetric_log_height_loss(torch.tensor([0.44]), torch.tensor([0.22]))
    loss_mid = compute_symmetric_log_height_loss(torch.tensor([0.88]), torch.tensor([0.44]))
    assert torch.allclose(loss_far, loss_mid, atol=1e-6)
    assert abs(float(loss_far.item()) - math.log(2.0)) < 1e-5

    rew_far_sym = compute_symmetric_log_scale_reward(torch.tensor([0.22, 0.24, 0.45]), torch.tensor([0.22, 0.22, 0.22]))
    assert abs(float(rew_far_sym[0].item()) - 1.0) < 1e-6
    assert float(rew_far_sym[1].item()) > 0.60
    assert float(rew_far_sym[2].item()) < 0.03

    # Far plaza/beach batch with h_gt = 0.22 (<= 0.32 -> 1.8x Far-Depth Focus Multiplier active!)
    far_batch = _make_festive_test_batch(
        batch_size=1,
        roll_deg=-12.5,
        subject_group_idx=1,  # HIM
        target_h=0.22,
        target_cy=0.69,  # foot_y = 0.80
    )
    assert abs(float(decode_telemetry_roll_deg(far_batch["telemetry"]).item()) - (-12.5)) < 1e-3

    p_far = torch.full((1, 4), pose_to_idx["him_tet_courtyard_stand"], dtype=torch.long)
    s_far = torch.full((1, 4), scale_to_idx["FULL_BODY"], dtype=torch.long)
    cx_far = torch.full((1, 4), 0.34, dtype=torch.float32)
    h_far = torch.tensor([[0.22, 0.20, 0.24, 0.45]], dtype=torch.float32)
    cy_far = 0.80 - 0.5 * h_far  # keep foot_y identical at 0.80 to isolate scale reward & 1.8x advantage!

    out_far = env.compute_reward(far_batch, p_far, s_far, cx_far, cy_far, h_far)
    r_eff = out_far["metric_scale_effective"][0]
    r_raw = out_far["metric_scale"][0]
    tot_far = out_far["total_reward"][0]

    assert abs(float(r_eff[0].item()) - 1.0) < 1e-5
    assert float(r_eff[3].item()) < -0.70  # strong negative effective scale penalty for over-predicting 0.45 on 0.22!
    # 0.45 > 1.30 * 0.22 -> full explicit over-prediction penalty; 0.20 / 0.24 stay within tolerance (no penalty)
    pen = out_far["overpred_penalty"][0]
    assert abs(float(pen[3].item()) - OVERPRED_PENALTY_V24) < 1e-5
    assert float(pen[0].item()) == 0.0 and float(pen[1].item()) == 0.0 and float(pen[2].item()) == 0.0
    # Check exact 2.2x scale advantage slope (+ over-pred penalty) on total_reward
    scale_delta_raw = float((r_raw[0] - r_raw[3]).item())
    eff_delta = float((r_eff[0] - r_eff[3]).item())
    assert abs(eff_delta - (FAR_SCALE_V24_MULTIPLIER * scale_delta_raw + OVERPRED_PENALTY_V24)) < 1e-4
    expected_scale_swing = 0.22 * eff_delta
    actual_tot_swing = float((tot_far[0] - tot_far[3]).item())
    assert actual_tot_swing > 0.45
    assert abs(actual_tot_swing - expected_scale_swing) < 0.03  # (tiny harmony head-y shift < 0.03)
    assert float(tot_far[1].item()) > float(tot_far[3].item()) + 0.22
    assert float(tot_far[2].item()) > float(tot_far[3].item()) + 0.22

    # Log floor 0.10: a 0.12 prediction on a 0.14 far pole target is no longer clamped to parity
    r_low = compute_symmetric_log_scale_reward(torch.tensor([0.14, 0.12]), torch.tensor([0.14, 0.14]))
    assert float(r_low[0].item()) > float(r_low[1].item())
    # 1.8x mid-far band (0.28 < h_gt <= 0.32) without over-pred penalty, 1.0x on MID rows
    eff_mid, pen_mid = compute_far_scale_effective_reward(
        torch.tensor([[0.5, 0.5]]), torch.tensor([[0.50, 0.50]]), torch.tensor([0.30])
    )
    assert abs(float(eff_mid[0, 0].item()) - (1.8 * 0.5 - 0.8)) < 1e-5
    assert float(pen_mid.abs().sum().item()) == 0.0

    # Subject-group balanced RL weights: HER=1.0, HIM=1.35, DUO=1.25, CREW=1.0
    grp_w = compute_subject_group_rl_weights(torch.tensor([0, 1, 2, 3]))
    assert torch.allclose(grp_w, torch.tensor([1.0, 1.35, 1.25, 1.0]), atol=1e-6)


def test_extreme_pitch_ground_and_sky_physics_laws() -> None:
    env = TigrisDirectorRewardEnv()
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    scale_to_idx = {s: i for i, s in enumerate(SHOT_SCALE_CLASSES)}

    # 1. Steep downward ground shot (`pitch_deg = -48° <= -24°`) on a REAL ground-surface row (shoe-pose GT)
    batch_down = _make_festive_test_batch(batch_size=1, pitch_deg=-48.0, subject_group_idx=0)
    batch_down["pose_multi_hot"][:, pose_to_idx["her_ground_shoe_shadow_step"]] = 1.0
    decoded_down = decode_telemetry_pitch_deg(batch_down["telemetry"])
    assert abs(float(decoded_down.item()) - (-48.0)) < 1e-3

    creative_ground_name = (
        "her_ground_shoe_shadow_step"
        if "her_ground_shoe_shadow_step" in pose_to_idx
        else "her_high_angle_look_up"
    )
    creative_ground_scale = (
        scale_to_idx["FULL_BODY"]
        if creative_ground_name == "her_ground_shoe_shadow_step"
        else scale_to_idx["HALF_BODY"]
    )
    p_down = torch.tensor(
        [[pose_to_idx[creative_ground_name], pose_to_idx["her_standing_hip"]]],
        dtype=torch.long,
    )
    s_down = torch.tensor([[creative_ground_scale, scale_to_idx["FULL_BODY"]]], dtype=torch.long)
    cx_down = torch.tensor([[0.50, 0.50]], dtype=torch.float32)
    cy_down = torch.tensor([[0.58, 0.58]], dtype=torch.float32)
    h_down = torch.tensor([[0.60, 0.60]], dtype=torch.float32)
    rew_down = env.compute_reward(batch_down, p_down, s_down, cx_down, cy_down, h_down)
    assert abs(float(rew_down["pose_compat"][0, 0].item()) - 1.00) < 1e-5
    assert abs(float(rew_down["pose_compat"][0, 1].item()) - (-0.80)) < 1e-5
    assert float(rew_down["total_reward"][0, 0].item()) > float(rew_down["total_reward"][0, 1].item()) + 0.60

    # 2. Steep upward sky/canopy shot (`pitch_deg = +32° >= +20°`)
    batch_up = _make_festive_test_batch(batch_size=1, pitch_deg=32.0, subject_group_idx=0, shot_scale_hint=0.5)
    batch_up["camera_reg_target"] = torch.tensor([[0.0, 0.0, 0.0, 0.50, 0.69, 0.58]], dtype=torch.float32)
    sky_pose_name = (
        "her_sky_lookup_canopy_reach"
        if "her_sky_lookup_canopy_reach" in pose_to_idx
        else "her_holiday_cafe_warm_cup"
    )
    p_up = torch.tensor(
        [[pose_to_idx[sky_pose_name], pose_to_idx["her_standing_hip"]]],
        dtype=torch.long,
    )
    s_up = torch.tensor([[scale_to_idx["HALF_BODY"], scale_to_idx["FULL_BODY"]]], dtype=torch.long)
    cx_up = torch.tensor([[0.50, 0.50]], dtype=torch.float32)
    cy_up = torch.tensor([[0.69, 0.52]], dtype=torch.float32)
    h_up = torch.tensor([[0.58, 0.52]], dtype=torch.float32)
    rew_up = env.compute_reward(batch_up, p_up, s_up, cx_up, cy_up, h_up)
    assert abs(float(rew_up["pose_compat"][0, 0].item()) - 1.00) < 1e-5
    assert abs(float(rew_up["pose_compat"][0, 1].item()) - (-0.90)) < 1e-5
    assert float(rew_up["ground_physics"][0, 0].item()) > 0.70
    assert float(rew_up["ground_physics"][0, 1].item()) < 0.15
    assert float(rew_up["total_reward"][0, 0].item()) > float(rew_up["total_reward"][0, 1].item()) + 0.75


def test_v24_ground_gate_priority_compat_and_stairs_confusion() -> None:
    """Upright plaza at pitch -48 -> standing pose wins, shoe poses get -0.50; priority & stairs penalties apply."""
    env = TigrisDirectorRewardEnv()
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    scale_to_idx = {s: i for i, s in enumerate(SHOT_SCALE_CLASSES)}
    scene_to_idx = {s: i for i, s in enumerate(SCENE_CLASSES)}

    upright = _make_festive_test_batch(batch_size=1, pitch_deg=-48.0, subject_group_idx=3, target_h=0.40, target_cy=0.68)
    upright["scene_index"] = torch.tensor([scene_to_idx["open_plaza"]], dtype=torch.long)
    upright["pose_multi_hot"] = torch.zeros((1, len(POSE_CLASSES)))
    upright["pose_multi_hot"][0, pose_to_idx["crew_three_standing"]] = 1.0
    upright["ref_anchor_multi_hot"] = torch.zeros((1, len(REF_ANCHOR_CLASSES)))
    assert not bool(env.resolve_ground_surface_rows(upright).item())

    p = torch.tensor([[pose_to_idx["crew_three_standing"], pose_to_idx["crew_ground_shoe_circle"]]], dtype=torch.long)
    s = torch.full((1, 2), scale_to_idx["FULL_BODY"], dtype=torch.long)
    cx = torch.full((1, 2), 0.50)
    cy = torch.full((1, 2), 0.68)
    h = torch.full((1, 2), 0.40)
    rew = env.compute_reward(upright, p, s, cx, cy, h)
    assert abs(float(rew["pose_compat"][0, 0].item()) - 1.0) < 1e-5  # normal standing law, NOT the -0.80 steep law
    assert float(rew["anti_shoe_penalty"][0, 0].item()) == 0.0
    assert abs(float(rew["anti_shoe_penalty"][0, 1].item()) - ANTI_SHOE_UPRIGHT_PENALTY) < 1e-6
    assert float(rew["total_reward"][0, 0].item()) > float(rew["total_reward"][0, 1].item()) + 0.60

    # Same image explicitly marked as a real ground surface -> shoe pose allowed, no anti-shoe penalty
    ground = {k: v.clone() for k, v in upright.items()}
    ground["ground_surface_mask"] = torch.ones(1)
    rew_g = env.compute_reward(ground, p, s, cx, cy, h)
    assert float(rew_g["anti_shoe_penalty"].abs().sum().item()) == 0.0

    # Priority compatibility boost: him_cafe_chair_table_sit (GT) vs him_cafe_lean_forward
    cafe = _make_festive_test_batch(batch_size=1, subject_group_idx=1, target_h=0.53, target_cy=0.64)
    cafe["scene_index"] = torch.tensor([scene_to_idx["cafe_table"]], dtype=torch.long)
    cafe["pose_multi_hot"] = torch.zeros((1, len(POSE_CLASSES)))
    cafe["pose_multi_hot"][0, pose_to_idx["him_cafe_chair_table_sit"]] = 1.0
    cafe["ref_anchor_multi_hot"] = torch.zeros((1, len(REF_ANCHOR_CLASSES)))
    cafe["ref_anchor_multi_hot"][0, REF_ANCHOR_CLASSES.index("standard_chair_bench")] = 1.0
    cafe["ref_anchor_multi_hot"][0, REF_ANCHOR_CLASSES.index("cafe_work_table")] = 1.0
    p_c = torch.tensor([[pose_to_idx["him_cafe_chair_table_sit"], pose_to_idx["him_cafe_lean_forward"]]], dtype=torch.long)
    s_c = torch.tensor([[scale_to_idx["FULL_BODY"], scale_to_idx["HALF_BODY"]]], dtype=torch.long)
    rew_c = env.compute_reward(cafe, p_c, s_c, torch.full((1, 2), 0.62), torch.full((1, 2), 0.64), torch.full((1, 2), 0.53))
    assert abs(float(rew_c["priority_bonus"][0, 0].item()) - PRIORITY_COMPAT_BONUS_GT) < 1e-6
    assert float(rew_c["priority_bonus"][0, 1].item()) == 0.0
    assert float(rew_c["total_reward"][0, 0].item()) > float(rew_c["total_reward"][0, 1].item())

    # Rolling-shutter facade predicted as stairs_steps -> -0.20 scene confusion penalty
    pole = _make_festive_test_batch(batch_size=1, subject_group_idx=0, target_h=0.22, target_cy=0.63)
    pole["scene_index"] = torch.tensor([scene_to_idx["tree_pole_pillar"]], dtype=torch.long)
    sc_k = torch.tensor([[scene_to_idx["tree_pole_pillar"], scene_to_idx["stairs_steps"]]], dtype=torch.long)
    p_p = torch.full((1, 2), pose_to_idx["her_tree_pole_lean"], dtype=torch.long)
    rew_p = env.compute_reward(
        pole, p_p, torch.zeros((1, 2), dtype=torch.long), torch.full((1, 2), 0.5), torch.full((1, 2), 0.63),
        torch.full((1, 2), 0.22), scene_k=sc_k,
    )
    assert float(rew_p["stairs_confusion_penalty"][0, 0].item()) == 0.0
    assert abs(float(rew_p["stairs_confusion_penalty"][0, 1].item()) - STAIRS_CONFUSION_PENALTY) < 1e-6


def test_v24_supervised_overpred_and_shoe_gate_losses() -> None:
    """Shoe-gate loss fires only on non-ground steep-down rows; over-pred hinge only on far-focus rows."""
    torch.manual_seed(5)
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    b_up = _make_festive_test_batch(batch_size=2, pitch_deg=-40.0, subject_group_idx=3, target_h=0.22, target_cy=0.63)
    b_up["pose_multi_hot"] = torch.zeros((2, len(POSE_CLASSES)))
    b_up["pose_multi_hot"][:, pose_to_idx["crew_three_standing"]] = 1.0
    logits = torch.zeros((2, len(POSE_CLASSES)))
    logits[:, pose_to_idx["crew_ground_shoe_circle"]] = 4.0
    gate_up = compute_shoe_gate_loss({"pose_logits": logits}, b_up)
    b_ground = {k: v.clone() for k, v in b_up.items()}
    b_ground["pose_multi_hot"][:, pose_to_idx["crew_ground_shoe_circle"]] = 1.0
    gate_ground = compute_shoe_gate_loss({"pose_logits": logits}, b_ground)
    assert float(gate_up.item()) > 4.0 and float(gate_ground.item()) == 0.0

    model = TigrisDirectorNet(pretrained=False).eval()
    with torch.no_grad():
        outputs = model(b_up["image"], b_up["telemetry"])
    outputs = dict(outputs)
    cam = outputs["camera_reg"].clone()
    cam[:, 5] = 0.45  # over-predict a 0.22 far target (> 1.30x)
    outputs["camera_reg"] = cam
    reg_scales = torch.tensor([[5.0, 5.0, 0.5, 0.15, 0.15, 0.15]])
    _, comp = compute_v24_supervised_loss(outputs, b_up, reg_scales)
    assert comp["overpred_far"] > 0.4
    assert comp["shoe_gate"] >= 0.0


def test_mini_cpu_grpo_dpo_step_and_end_to_end_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(123)
    env = TigrisDirectorRewardEnv()
    # Mix FAR HIM (h=0.22, group=1) + MID DUO (h=0.50, group=2) in batch
    b_him_far = _make_festive_test_batch(batch_size=2, subject_group_idx=1, target_h=0.22, target_cy=0.69)
    b_duo_mid = _make_festive_test_batch(batch_size=2, subject_group_idx=2, target_h=0.50, target_cy=0.63)
    batch = {k: torch.cat((b_him_far[k], b_duo_mid[k]), dim=0) for k in b_him_far}

    policy = TigrisDirectorNet(pretrained=False)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    ref_snapshot = {k: v.clone() for k, v in ref_policy.state_dict().items()}

    policy.telemetry_dropout = 0.0
    policy.shot_scale_hint_dropout = 0.0
    policy.train(True)
    for mod in policy.modules():
        if isinstance(mod, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.dropout._DropoutNd)):
            mod.eval()

    reg_scales = torch.tensor([[5.0, 5.0, 0.5, 0.15, 0.15, 0.15]], dtype=torch.float32)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)

    loss, metrics = compute_grpo_step_loss(
        policy_model=policy,
        ref_model=ref_policy,
        reward_env=env,
        batch=batch,
        reg_scales=reg_scales,
        group_size=8,
        spatial_sigma=0.03,
        beta_kl=0.045,
        sup_anchor_weight=0.35,
        hard_reward_threshold=0.65,
        hard_focus_bonus=0.60,
        dpo_beta=1.25,
        dpo_loss_weight=0.25,
        dpo_min_reward_gap=0.15,
        log_height_loss_weight=0.30,
        far_depth_scale_mult=1.80,
        him_rl_weight=1.35,
        duo_rl_weight=1.25,
    )
    assert torch.isfinite(loss)
    assert 0.0 <= metrics["kl_div"] < 1e-5
    assert metrics["dpo_pair_loss"] >= 0.0
    assert metrics["sym_log_height"] >= 0.0
    assert abs(metrics["mean_group_weight"] - 1.30) < 1e-4  # (2 * 1.35 + 2 * 1.25) / 4 = 1.30
    assert abs(metrics["far_fraction"] - 0.50) < 1e-4
    if metrics["dpo_valid_fraction"] > 0.0:
        assert abs(metrics["dpo_pair_loss"] - math.log(2.0)) < 1e-4
    assert 1.0 <= metrics["mean_hard_weight"] <= 1.6001
    assert 0.0 <= metrics["hard_fraction"] <= 1.0

    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in policy.parameters() if p.grad is not None]
    assert len(grad_norms) > 20 and sum(grad_norms) > 0.0
    for head_mod in (policy.scene_head, policy.pose_head, policy.shot_scale_head, policy.camera_reg_head):
        assert any(p.grad is not None for p in head_mod.parameters())
    assert all(p.grad is None for p in ref_policy.parameters())
    opt.step()

    for k, v_old in ref_snapshot.items():
        assert torch.equal(ref_policy.state_dict()[k], v_old)

    # End-to-end 1+1 epoch Stage A + Stage B GRPO+DPO + WiSE-FT {0.75, 0.85, 0.92, 1.00} run on synthetic fixture
    data_dir = _build_synthetic_dataset(tmp_path)
    ckpt_dir = tmp_path / "checkpoints" / "v24"
    cfg = GRPOConfig(
        data_dir=data_dir,
        checkpoint_dir=ckpt_dir,
        warmstart_from=None,
        pretrained_fallback=False,
        stage_a_epochs=1,
        stage_b_epochs=1,
        batch_size=6,
        group_size=4,
        num_workers=0,
        device="cpu",
        seed=7,
    )
    summary = train_grpo_model(cfg)
    assert summary.checkpoint_path.is_file()
    assert (tmp_path / "checkpoints" / "best_director.pt").is_file()
    assert len(summary.rl_history) == 2
    assert summary.rl_history[0]["stage"] == "stage_a_supervised"
    assert summary.rl_history[1]["stage"] == "stage_b_grpo_dpo_rl"
    assert "dpo_pair_loss" in summary.rl_history[1]
    assert "val_sym_log_height" in summary.rl_history[1]
    assert "mean_group_weight" in summary.rl_history[1]

    state_dict, backbone_name, meta = load_weights_payload(summary.checkpoint_path, policy.backbone_name)
    assert backbone_name == policy.backbone_name
    assert len(state_dict) == len(policy.state_dict())
    assert meta["epoch"] in (1, 2)
