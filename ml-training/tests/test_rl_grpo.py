"""Unit tests for vectorized `TigrisDirectorRewardEnv` physics/aesthetics and v21 Curriculum Hard-Focus GRPO RL."""

from __future__ import annotations

import copy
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
from rl.reward_env import TigrisDirectorRewardEnv, compute_curriculum_hard_weights
from rl.train_grpo_mps import GRPOConfig, compute_grpo_step_loss, train_grpo_model
from tests.test_train_eval import _build_synthetic_dataset


def _make_festive_test_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """Create a scenic `festive_holiday_tet` (`HER`, `FULL_BODY`) batch with Sobel clutter at center (cx=0.50)."""
    scene_to_idx = {s: i for i, s in enumerate(SCENE_CLASSES)}
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    ruler_to_idx = {r: i for i, r in enumerate(REF_ANCHOR_CLASSES)}

    # Smooth clean image, except a harsh dark/bright checkerboard Sobel clutter block around head at (cx=0.50, y=0.24..0.46)
    images = torch.full((batch_size, 3, 224, 224), 0.72, dtype=torch.float32)
    y0, y1 = int(0.18 * 224), int(0.48 * 224)
    x0, x1 = int(0.43 * 224), int(0.57 * 224)
    yy = torch.arange(y0, y1).view(-1, 1)
    xx = torch.arange(x0, x1).view(1, -1)
    checker = (((yy // 2 + xx // 2) % 2 == 0).to(torch.float32) * 0.85 + 0.05).unsqueeze(0).expand(3, -1, -1)
    images[:, :, y0:y1, x0:x1] = checker.unsqueeze(0)

    # Telemetry: pitch=0, roll=0, log2(zoom)=0, subject_group=HER (0.0 / 3.0), shot_scale_hint=0.0
    telemetry = torch.tensor(
        [[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * batch_size,
        dtype=torch.float32,
    )
    scene_index = torch.full((batch_size,), scene_to_idx["festive_holiday_tet"], dtype=torch.long)

    pose_mh = torch.zeros((batch_size, len(POSE_CLASSES)), dtype=torch.float32)
    pose_mh[:, pose_to_idx["her_xmas_tree_glow_stand"]] = 1.0
    pose_mh[:, pose_to_idx["her_aodai_blossom_branch"]] = 1.0

    # Only festive display tree (`potted_plant_planter`, 2.25m) present — NO mirror, NO scooter, NO chair!
    ref_mh = torch.zeros((batch_size, len(REF_ANCHOR_CLASSES)), dtype=torch.float32)
    ref_mh[:, ruler_to_idx["potted_plant_planter"]] = 1.0

    # Ground-truth calibrated human: cx=0.34, cy=0.63, h=0.50 -> foot_y=0.88, horizon=0.40 (mrg[4]=0.55)
    camera_reg_target = torch.tensor(
        [[0.0, 0.0, 0.0, 0.34, 0.63, 0.50]] * batch_size,
        dtype=torch.float32,
    )
    metric_ref_geom = torch.tensor(
        [[0.66, 0.88, 0.68, (0.50 - 0.15) / 0.80, 0.55, 0.25]] * batch_size,
        dtype=torch.float32,
    )

    return {
        "image": images,
        "telemetry": telemetry,
        "scene_index": scene_index,
        "shot_scale_index": torch.zeros(batch_size, dtype=torch.long),
        "pose_multi_hot": pose_mh,
        "filter_index": torch.ones(batch_size, dtype=torch.long),
        "camera_reg_target": camera_reg_target,
        "ref_anchor_multi_hot": ref_mh,
        "has_ref_labels": torch.ones(batch_size, dtype=torch.float32),
        "metric_ref_geom_target": metric_ref_geom,
        "has_metric_ref": torch.ones(batch_size, dtype=torch.float32),
    }


def test_reward_env_pose_scale_ground_and_harmony_ordering() -> None:
    env = TigrisDirectorRewardEnv()
    batch = _make_festive_test_batch(batch_size=1)
    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    scale_to_idx = {s: i for i, s in enumerate(SHOT_SCALE_CLASSES)}
    ruler_to_idx = {r: i for i, r in enumerate(REF_ANCHOR_CLASSES)}
    scene_to_idx = {s: i for i, s in enumerate(SCENE_CLASSES)}

    # Check 2.25m festive tree ruler implied human height (~1.63m / 2.25m * 0.68 = ~0.493)
    implied_h = env.compute_ruler_implied_human_height(
        ruler_obs_height=torch.tensor([0.68]),
        ref_anchor_multi_hot=batch["ref_anchor_multi_hot"],
        scene_index=batch["scene_index"],
        subject_group=torch.tensor([0]),
    )
    assert 0.46 <= float(implied_h.item()) <= 0.53

    # Check 0.82m chair ruler occupying 0.25 of frame -> implied standing human ~0.50m fraction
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

    # Verify exact component bounds
    assert torch.all((p_comp >= -0.5001) & (p_comp <= 1.0001))
    assert torch.all((m_scale >= -1e-5) & (m_scale <= 1.0001))
    assert torch.all((g_phys >= -0.4001) & (g_phys <= 0.8001))
    assert torch.all((harm >= -1e-5) & (harm <= 0.7001))

    # Verify exact weighted sum R_k = 0.40*pose + 0.25*scale + 0.20*ground + 0.15*harmony
    expected_tot = 0.40 * p_comp + 0.25 * m_scale + 0.20 * g_phys + 0.15 * harm
    assert torch.allclose(tot, expected_tot, atol=1e-5)

    # Verify sub-reward semantics
    assert abs(float(p_comp[0].item()) - 1.0) < 1e-5  # GT pose
    assert abs(float(p_comp[1].item()) - 0.35) < 1e-5  # Scene+group compatible pose
    assert abs(float(p_comp[2].item()) - (-0.5)) < 1e-5  # Wrong subject_group
    assert abs(float(p_comp[3].item()) - (-0.5)) < 1e-5  # Missing scooter prop/ruler

    assert float(m_scale[0].item()) > 0.98
    assert float(m_scale[4].item()) < 0.05  # Giant human next to 2.25m festive tree

    assert float(g_phys[0].item()) > 0.75  # Grounded on floor below horizon
    assert float(g_phys[4].item()) < 0.0  # Clipped head off top of frame
    assert abs(float(g_phys[5].item()) - (-0.4)) < 1e-5  # Floating above horizon in sky

    # Clean 1/3 pocket (k=0, cx=0.34) strictly beats high-Sobel-clutter center (k=4, cx=0.50)
    assert float(harm[0].item()) > float(harm[4].item()) + 0.20

    # Strict overall reward ordering: accurate action beats every flawed action
    for bad_idx in (1, 2, 3, 4, 5):
        assert float(tot[0].item()) > float(tot[bad_idx].item()), f"Action 0 should beat action {bad_idx}"

    # Verify v21 joint discrete `scene_k` scoring & Curriculum Hard-Focus weights `w_{hard,i} = 1 + 0.6 * I(R_bar_i < 0.65)`
    scene_k = torch.tensor(
        [[scene_to_idx["festive_holiday_tet"], scene_to_idx["mirror_elevator_indoor"]]],
        dtype=torch.long,
    )
    p2 = torch.full((1, 2), pose_to_idx["her_xmas_tree_glow_stand"], dtype=torch.long)
    s2 = torch.full((1, 2), scale_to_idx["FULL_BODY"], dtype=torch.long)
    cx2 = torch.full((1, 2), 0.34, dtype=torch.float32)
    cy2 = torch.full((1, 2), 0.63, dtype=torch.float32)
    h2 = torch.full((1, 2), 0.50, dtype=torch.float32)
    rew_sc = env.compute_reward(batch, p2, s2, cx2, cy2, h2, scene_k=scene_k)
    assert float(rew_sc["total_reward"][0, 0].item()) > float(rew_sc["total_reward"][0, 1].item()) + 0.12

    dummy_rollouts = torch.tensor([[0.40, 0.55, 0.60, 0.50], [0.70, 0.75, 0.80, 0.72]], dtype=torch.float32)
    w_hard, is_hard = compute_curriculum_hard_weights(dummy_rollouts, hard_threshold=0.65, hard_bonus=0.60)
    assert bool(is_hard[0, 0].item()) is True and bool(is_hard[1, 0].item()) is False
    assert abs(float(w_hard[0, 0].item()) - 1.60) < 1e-5
    assert abs(float(w_hard[1, 0].item()) - 1.00) < 1e-5


def test_mini_cpu_grpo_step_and_end_to_end_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(123)
    env = TigrisDirectorRewardEnv()
    batch = _make_festive_test_batch(batch_size=4)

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
        beta_kl=0.04,
        sup_anchor_weight=0.42,
        hard_reward_threshold=0.65,
        hard_focus_bonus=0.60,
    )
    assert torch.isfinite(loss)
    # Before step, policy == ref_policy (with BN/Dropout in eval), so KL divergence must be ~0!
    assert 0.0 <= metrics["kl_div"] < 1e-5
    assert 1.0 <= metrics["mean_hard_weight"] <= 1.6001
    assert 0.0 <= metrics["hard_fraction"] <= 1.0

    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in policy.parameters() if p.grad is not None]
    assert len(grad_norms) > 20 and sum(grad_norms) > 0.0
    # Confirm discrete scene_head, pose_head, shot_scale_head, and continuous camera_reg_head all receive gradients
    for head_mod in (policy.scene_head, policy.pose_head, policy.shot_scale_head, policy.camera_reg_head):
        assert any(p.grad is not None for p in head_mod.parameters())
    assert all(p.grad is None for p in ref_policy.parameters())
    opt.step()

    # Confirm reference policy stayed 100% frozen while policy updated
    for k, v_old in ref_snapshot.items():
        assert torch.equal(ref_policy.state_dict()[k], v_old)

    # End-to-end 1+1 epoch Stage A + Stage B run on synthetic fixture
    data_dir = _build_synthetic_dataset(tmp_path)
    ckpt_dir = tmp_path / "checkpoints" / "v21"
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
    assert len(summary.rl_history) == 2
    assert summary.rl_history[0]["stage"] == "stage_a_supervised"
    assert summary.rl_history[1]["stage"] == "stage_b_grpo_rl"
    assert "hard_fraction" in summary.rl_history[1]

    # Verify checkpoint loads cleanly under strict weights_only=True loader
    state_dict, backbone_name, meta = load_weights_payload(summary.checkpoint_path, policy.backbone_name)
    assert backbone_name == policy.backbone_name
    assert len(state_dict) == len(policy.state_dict())
    assert meta["epoch"] in (1, 2)
