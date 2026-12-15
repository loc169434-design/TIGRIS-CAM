"""Curriculum Hard-Focus GRPO + Continuous Anchor Policy Gradient Trainer for TigrisDirectorNet v21.

Implements a 2-stage Hybrid Supervised + Curriculum Hard-Focus GRPO Reinforcement Learning pipeline on Apple MPS / CUDA / CPU:
  - Warm-starts policy pi_theta AND frozen KL reference policy pi_ref from `checkpoints/v20/best_director.pt`.
  - Stage A (default 2 epochs): supervised multi-head adaptation on the expanded ~77,600+-row v21 dataset (+2,500+ CC photos across v20+v21).
  - Stage B (default 3 epochs): Curriculum Hard-Focus GRPO RL across all ~35,000+ real-photo rows with `K=8` rollouts/image:
    * Optimizes BOTH discrete `(pose, shot_scale, scene)` log-probabilities AND continuous Gaussian spatial anchor
      log-probabilities `(cx, cy, h)` (sigma=0.03) weighted by group-normalized advantages `A_{i,k}`.
    * Applies a hard-example curriculum weight `w_{hard,i} = 1.0 + 0.6 * I(R_bar_i < 0.65)` so difficult
      prop/scale/clutter images receive amplified policy-gradient updates while KL-regularized (beta_KL=0.04) against v20.
  - Selects and saves the best checkpoint to `checkpoints/v21/best_director.pt`.
"""

from __future__ import annotations

import argparse
import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from common.paths import ML_TRAINING_ROOT, resolve_ml_dir
from common.timing import ElapsedLogger, ensure_ssl_certs
from models.tigris_director_net import DEFAULT_BACKBONE, TigrisDirectorNet
from rl.reward_env import (
    DEFAULT_CURRICULUM_HARD_BONUS,
    DEFAULT_CURRICULUM_HARD_THRESHOLD,
    TigrisDirectorRewardEnv,
    compute_curriculum_hard_weights,
    evaluate_policy_outputs_reward,
)
from train.dataset import (
    DEFAULT_DATA_DIR,
    DirectorDataset,
    compute_regression_loss_scales,
)
from train.train_mps import (
    BEST_CHECKPOINT_FILENAME,
    DEVICE_CHOICES,
    LossWeights,
    _apply_anti_overfit_spatial_augmentation,
    _load_training_splits,
    _move_batch_to_device,
    _set_batchnorm_eval,
    compute_multitask_loss,
    compute_pose_pos_weights,
    compute_ref_pos_weights,
    compute_scene_class_weights,
    load_warmstart_weights,
    resolve_device,
    set_seed,
)

DEFAULT_V20_CHECKPOINT = ML_TRAINING_ROOT / "checkpoints" / "v20" / BEST_CHECKPOINT_FILENAME
DEFAULT_V21_CHECKPOINT_DIR = resolve_ml_dir("checkpoints") / "v21"


@dataclass(frozen=True)
class GRPOConfig:
    """Configuration for Hybrid Supervised + Curriculum Hard-Focus GRPO RL training of TigrisDirectorNet v21."""

    data_dir: Path = DEFAULT_DATA_DIR
    checkpoint_dir: Path = DEFAULT_V21_CHECKPOINT_DIR
    warmstart_from: Path | None = DEFAULT_V20_CHECKPOINT
    backbone: str = DEFAULT_BACKBONE
    pretrained_fallback: bool = False
    stage_a_epochs: int = 2
    stage_b_epochs: int = 3
    batch_size: int = 64
    lr_stage_a: float = 1.8e-4
    lr_stage_b: float = 5.5e-5
    grad_clip: float = 1.0
    group_size: int = 8
    spatial_sigma: float = 0.03
    beta_kl: float = 0.04
    hard_reward_threshold: float = DEFAULT_CURRICULUM_HARD_THRESHOLD
    hard_focus_bonus: float = DEFAULT_CURRICULUM_HARD_BONUS
    sup_anchor_weight: float = 0.42
    composite_loss_penalty: float = 0.015
    num_workers: int = 2
    device: str = "auto"
    seed: int = 42


@dataclass(frozen=True)
class GRPOTrainSummary:
    """Summary returned upon completing Stage A + Stage B Curriculum GRPO training."""

    checkpoint_path: Path
    best_epoch: int
    best_stage: str
    best_val_loss: float
    best_val_reward: float
    best_composite_score: float
    device: str
    rl_history: list[dict[str, Any]]


def _set_bn_and_dropout_eval(model: nn.Module) -> None:
    """Freeze BatchNorm running stats and disable Dropout stochasticity while keeping parameters trainable."""
    for module in model.modules():
        if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd)):
            module.eval()


def _is_synthetic_clone_record(rec: dict[str, Any]) -> bool:
    sid = str(rec.get("sample_id", ""))
    if "_v15_" in sid or "_v20bal_" in sid or "_v21bal_" in sid:
        return True
    for flag in (
        "is_v16_synth",
        "is_v17_synth",
        "is_v18_synth",
        "is_v19_synth",
        "is_v20_synth",
        "is_v21_synth",
    ):
        if bool(rec.get(flag, False)):
            return True
    return False


def build_v21_sample_weights(
    records: Sequence[dict[str, Any]],
    user_local_weight: float = 5.0,
) -> list[float]:
    """Compute per-sample `WeightedRandomSampler` weights emphasizing real v21/v20/v19/v18 CC photographs."""
    minority_scenes = {
        "festive_holiday_tet",
        "mountain_scenic_view",
        "waterfront_beach",
        "night_city",
        "garden_flowers",
        "railing_balcony",
        "indoor_window",
        "stairs_steps",
        "tree_pole_pillar",
        "doorway_shopfront",
        "rooftop_skyline",
        "mirror_elevator_indoor",
        "bookstore_workspace",
        "crosswalk_intersection",
        "corridor_arch",
    }
    weights_out: list[float] = []
    for rec in records:
        ds = str(rec.get("source_dataset", ""))
        if ds == "user_local":
            base_w = float(user_local_weight)
        elif ds.startswith("v21"):
            base_w = 1.95
        elif ds.startswith("v20"):
            base_w = 1.65
        elif ds == "v19_wikimedia_holiday_beach":
            base_w = 1.55
        elif ds == "v18_wikimedia_scenic":
            base_w = 1.45
        else:
            base_w = 1.0

        if rec.get("is_inpainted") and ds != "user_local":
            base_w *= 1.15

        if _is_synthetic_clone_record(rec):
            sc = str(rec.get("scene_class", ""))
            base_w *= 0.56 if sc in minority_scenes else 0.42

        weights_out.append(base_w)
    return weights_out


build_v20_sample_weights = build_v21_sample_weights


def filter_real_photograph_records(train_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return authentic real-photograph records for Stage B Curriculum GRPO RL (falling back on tiny test fixtures)."""
    real_rows = [r for r in train_records if not _is_synthetic_clone_record(r)]
    if len(real_rows) < 16:
        return list(train_records)
    return real_rows


def compute_grpo_step_loss(
    policy_model: TigrisDirectorNet,
    ref_model: TigrisDirectorNet,
    reward_env: TigrisDirectorRewardEnv,
    batch: dict[str, torch.Tensor],
    reg_scales: torch.Tensor,
    loss_weights: LossWeights = LossWeights(),
    group_size: int = 8,
    spatial_sigma: float = 0.03,
    beta_kl: float = 0.04,
    sup_anchor_weight: float = 0.42,
    hard_reward_threshold: float = DEFAULT_CURRICULUM_HARD_THRESHOLD,
    hard_focus_bonus: float = DEFAULT_CURRICULUM_HARD_BONUS,
    scene_class_weights: torch.Tensor | None = None,
    pose_pos_weights: torch.Tensor | None = None,
    ref_pos_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Execute one vectorized Curriculum Hard-Focus GRPO + Continuous Anchor Policy Gradient step.

    For each image `i` in `[0..B-1]`:
      1. Sample `K = group_size` discrete `(pose_k, shot_scale_k, scene_k)` actions from `pi_theta(. | s_i)`
         and `K` Gaussian-perturbed continuous spatial anchors `u_tilde_{i,k} = mu_theta(s_i) + sigma * eps_{i,k}`
         (`(cx, cy, h)`, `sigma = 0.03`).
      2. Score `R_{i, 1..K}` in parallel via `reward_env` and compute group-normalized advantages:
         `A_{i,k} = (R_{i,k} - R_bar_i) / (std_k(R_i) + 1e-5)` plus curriculum hard-example weight:
         `w_{hard,i} = 1.0 + 0.6 * I(R_bar_i < 0.65)`.
      3. Maximize `E[w_{hard,i} * A_{i,k} * log pi_theta(a_{i,k} | s_i)] - beta_kl * D_KL(pi_theta || pi_ref)`
         combined with `sup_anchor_weight * L_supervised`.
    """
    images = batch["image"]
    telemetry = batch["telemetry"]
    bsz = int(images.shape[0])
    k_rollouts = max(2, int(group_size))
    sigma = max(1e-3, float(spatial_sigma))

    outputs = policy_model(images, telemetry)
    with torch.no_grad():
        ref_outputs = ref_model(images, telemetry)

    pose_logits = outputs["pose_logits"]
    scale_logits = outputs["shot_scale_logits"]
    scene_logits = outputs["scene_logits"]
    cam_reg = outputs["camera_reg"]
    mu_zoom = cam_reg[:, 2:3]  # [B, 1]
    mu_spatial = cam_reg[:, 3:6]  # [B, 3] -> (cx, cy, h)

    pose_log_probs = F.log_softmax(pose_logits, dim=-1)
    pose_probs = torch.softmax(pose_logits, dim=-1)
    scale_log_probs = F.log_softmax(scale_logits, dim=-1)
    scale_probs = torch.softmax(scale_logits, dim=-1)
    scene_log_probs = F.log_softmax(scene_logits, dim=-1)
    scene_probs = torch.softmax(scene_logits, dim=-1)

    with torch.no_grad():
        pose_actions = torch.multinomial(pose_probs.detach(), num_samples=k_rollouts, replacement=True)  # [B, K]
        scale_actions = torch.multinomial(scale_probs.detach(), num_samples=k_rollouts, replacement=True)  # [B, K]
        scene_actions = torch.multinomial(scene_probs.detach(), num_samples=k_rollouts, replacement=True)  # [B, K]
        eps_spatial = torch.randn((bsz, k_rollouts, 3), device=images.device, dtype=mu_spatial.dtype)
        u_tilde = mu_spatial.detach().unsqueeze(1) + sigma * eps_spatial  # [B, K, 3]
        eps_zoom = torch.randn((bsz, k_rollouts), device=images.device, dtype=mu_zoom.dtype)
        dz_tilde = mu_zoom.detach() + sigma * eps_zoom  # [B, K]

        cx_eval = torch.clamp(u_tilde[:, :, 0], min=0.06, max=0.94)
        cy_eval = torch.clamp(u_tilde[:, :, 1], min=0.05, max=0.95)
        h_eval = torch.clamp(u_tilde[:, :, 2], min=0.14, max=0.95)

        clutter_map = reward_env.precompute_head_clutter_map(images)
        rollout_rewards_dict = reward_env.compute_reward(
            batch=batch,
            pose_k=pose_actions,
            scale_k=scale_actions,
            cx_k=cx_eval,
            cy_k=cy_eval,
            h_k=h_eval,
            delta_zoom_k=dz_tilde,
            head_clutter_map=clutter_map,
            scene_k=scene_actions,
        )
        rewards_bk = rollout_rewards_dict["total_reward"]  # [B, K]
        mean_r = rewards_bk.mean(dim=1, keepdim=True)
        std_r = rewards_bk.std(dim=1, unbiased=False, keepdim=True)
        advantages = (rewards_bk - mean_r) / (std_r + 1e-5)  # [B, K]
        w_hard, is_hard = compute_curriculum_hard_weights(
            rewards_bk,
            hard_threshold=hard_reward_threshold,
            hard_bonus=hard_focus_bonus,
        )  # [B, 1]

    log_pi_pose = torch.gather(pose_log_probs, dim=1, index=pose_actions)  # [B, K]
    log_pi_scale = torch.gather(scale_log_probs, dim=1, index=scale_actions)  # [B, K]
    log_pi_scene = torch.gather(scene_log_probs, dim=1, index=scene_actions)  # [B, K]

    # Gaussian continuous log-density N(u_tilde; mu_spatial, sigma^2 I_3), scaled by sigma so
    # d/d(mu) [sigma * log N] = (u_tilde - mu) / sigma = eps_spatial ~ O(1), matching discrete score scale
    gauss_norm_const = 3.0 * math.log(sigma * math.sqrt(2.0 * math.pi))
    gauss_log_prob = (
        -0.5 * ((u_tilde - mu_spatial.unsqueeze(1)) / sigma).square().sum(dim=-1) - gauss_norm_const
    )
    log_pi_total = log_pi_pose + 0.50 * log_pi_scale + 0.45 * log_pi_scene + sigma * gauss_log_prob

    pg_loss = -(w_hard * advantages * log_pi_total).mean()

    # Analytical KL divergence D_KL(pi_theta || pi_ref) across all 3 discrete heads + continuous spatial anchor
    ref_pose_log_probs = F.log_softmax(ref_outputs["pose_logits"], dim=-1)
    kl_pose = torch.clamp((pose_probs * (pose_log_probs - ref_pose_log_probs)).sum(dim=-1).mean(), min=0.0)

    ref_scale_log_probs = F.log_softmax(ref_outputs["shot_scale_logits"], dim=-1)
    kl_scale = torch.clamp((scale_probs * (scale_log_probs - ref_scale_log_probs)).sum(dim=-1).mean(), min=0.0)

    ref_scene_log_probs = F.log_softmax(ref_outputs["scene_logits"], dim=-1)
    kl_scene = torch.clamp((scene_probs * (scene_log_probs - ref_scene_log_probs)).sum(dim=-1).mean(), min=0.0)

    ref_mu_spatial = ref_outputs["camera_reg"][:, 3:6]
    kl_spatial = (0.5 / sigma) * (mu_spatial - ref_mu_spatial).square().sum(dim=-1).mean()
    kl_div = kl_pose + 0.50 * kl_scale + 0.45 * kl_scene + kl_spatial

    sup_loss, sup_components = compute_multitask_loss(
        outputs=outputs,
        batch=batch,
        reg_scales=reg_scales,
        weights=loss_weights,
        scene_class_weights=scene_class_weights,
        pose_pos_weights=pose_pos_weights,
        ref_pos_weights=ref_pos_weights,
    )

    total_loss = pg_loss + float(beta_kl) * kl_div + float(sup_anchor_weight) * sup_loss

    metrics = {
        "total_obj_loss": float(total_loss.detach().item()),
        "sup_loss": float(sup_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_div": float(kl_div.detach().item()),
        "rollout_reward": float(rewards_bk.mean().item()),
        "hard_fraction": float(is_hard.to(torch.float32).mean().item()),
        "mean_hard_weight": float(w_hard.mean().item()),
        "pose_compat_reward": float(rollout_rewards_dict["pose_compat"].mean().item()),
        "metric_scale_reward": float(rollout_rewards_dict["metric_scale"].mean().item()),
        "ground_physics_reward": float(rollout_rewards_dict["ground_physics"].mean().item()),
        "harmony_reward": float(rollout_rewards_dict["harmony"].mean().item()),
        "scene_loss": sup_components["scene"],
        "pose_loss": sup_components["pose"],
        "camera_reg_loss": sup_components["camera_reg"],
    }
    return total_loss, metrics


def _build_optimizer(model: TigrisDirectorNet, lr: float) -> torch.optim.AdamW:
    backbone_param_ids = {id(p) for p in model.backbone.parameters()}
    skip_param_ids = {id(p) for p in model.telemetry_delta_skip.parameters()}
    excluded_ids = backbone_param_ids | skip_param_ids
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    skip_params = [p for p in model.telemetry_delta_skip.parameters() if p.requires_grad]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in excluded_ids]
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.04, "weight_decay": 1.5e-2},
            {"params": head_params, "lr": lr, "weight_decay": 1.5e-3},
            {"params": skip_params, "lr": lr * 2.0, "weight_decay": 0.0},
        ]
    )


def _evaluate_val_loss_and_reward(
    model: TigrisDirectorNet,
    reward_env: TigrisDirectorRewardEnv,
    val_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    reg_scales: torch.Tensor,
    loss_weights: LossWeights,
    scene_class_weights: torch.Tensor,
    pose_pos_weights: torch.Tensor,
    ref_pos_weights: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    totals = {
        "val_loss": 0.0,
        "scene": 0.0,
        "shot_scale": 0.0,
        "filter": 0.0,
        "pose": 0.0,
        "camera_reg": 0.0,
        "metric_ref": 0.0,
        "mean_val_reward": 0.0,
        "val_pose_compat": 0.0,
        "val_metric_scale": 0.0,
        "val_ground_physics": 0.0,
        "val_harmony": 0.0,
    }
    n_samples = 0
    with torch.no_grad():
        for raw_batch in val_loader:
            bsz = int(raw_batch["image"].shape[0])
            batch = _move_batch_to_device(raw_batch, device)
            outputs = model(batch["image"], batch["telemetry"])
            _, comp = compute_multitask_loss(
                outputs=outputs,
                batch=batch,
                reg_scales=reg_scales,
                weights=loss_weights,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            rew = evaluate_policy_outputs_reward(reward_env, batch, outputs)
            totals["val_loss"] += comp["total"] * bsz
            for k in ("scene", "shot_scale", "filter", "pose", "camera_reg", "metric_ref"):
                totals[k] += comp[k] * bsz
            totals["mean_val_reward"] += float(rew["total_reward"].sum().item())
            totals["val_pose_compat"] += float(rew["pose_compat"].sum().item())
            totals["val_metric_scale"] += float(rew["metric_scale"].sum().item())
            totals["val_ground_physics"] += float(rew["ground_physics"].sum().item())
            totals["val_harmony"] += float(rew["harmony"].sum().item())
            n_samples += bsz

    if device.type == "mps":
        torch.mps.empty_cache()

    denom = max(1, n_samples)
    return {k: v / denom for k, v in totals.items()}


def _run_stage_a_epoch(
    model: TigrisDirectorNet,
    reward_env: TigrisDirectorRewardEnv,
    train_loader: DataLoader[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    reg_scales: torch.Tensor,
    loss_weights: LossWeights,
    grad_clip: float,
    freeze_bn_stats: bool,
    scene_class_weights: torch.Tensor,
    pose_pos_weights: torch.Tensor,
    ref_pos_weights: torch.Tensor,
) -> dict[str, float]:
    model.train(True)
    if freeze_bn_stats:
        _set_batchnorm_eval(model)

    total_loss_sum = 0.0
    total_reward_sum = 0.0
    n_samples = 0

    for raw_batch in train_loader:
        bsz = int(raw_batch["image"].shape[0])
        if bsz < 2 and not freeze_bn_stats:
            _set_batchnorm_eval(model)

        batch = _move_batch_to_device(raw_batch, device)
        batch = _apply_anti_overfit_spatial_augmentation(batch)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch["image"], batch["telemetry"])
        loss, comp = compute_multitask_loss(
            outputs=outputs,
            batch=batch,
            reg_scales=reg_scales,
            weights=loss_weights,
            scene_class_weights=scene_class_weights,
            pose_pos_weights=pose_pos_weights,
            ref_pos_weights=ref_pos_weights,
        )
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        if bsz < 2 and not freeze_bn_stats:
            model.train(True)

        rew = evaluate_policy_outputs_reward(reward_env, batch, outputs)
        total_loss_sum += comp["total"] * bsz
        total_reward_sum += float(rew["total_reward"].sum().item())
        n_samples += bsz

    if device.type == "mps":
        torch.mps.empty_cache()

    denom = max(1, n_samples)
    return {
        "train_loss": total_loss_sum / denom,
        "mean_train_reward": total_reward_sum / denom,
        "pg_loss": 0.0,
        "kl_div": 0.0,
        "hard_fraction": 0.0,
        "mean_hard_weight": 1.0,
    }


def _run_stage_b_grpo_epoch(
    policy_model: TigrisDirectorNet,
    ref_model: TigrisDirectorNet,
    reward_env: TigrisDirectorRewardEnv,
    real_train_loader: DataLoader[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    reg_scales: torch.Tensor,
    loss_weights: LossWeights,
    config: GRPOConfig,
    scene_class_weights: torch.Tensor,
    pose_pos_weights: torch.Tensor,
    ref_pos_weights: torch.Tensor,
) -> dict[str, float]:
    orig_tel_drop = policy_model.telemetry_dropout
    orig_hint_drop = policy_model.shot_scale_hint_dropout
    policy_model.telemetry_dropout = 0.0
    policy_model.shot_scale_hint_dropout = 0.0

    policy_model.train(True)
    _set_bn_and_dropout_eval(policy_model)
    ref_model.eval()

    sums = {
        "train_loss": 0.0,
        "mean_train_reward": 0.0,
        "pg_loss": 0.0,
        "kl_div": 0.0,
        "hard_fraction": 0.0,
        "mean_hard_weight": 0.0,
        "pose_compat_reward": 0.0,
        "metric_scale_reward": 0.0,
        "ground_physics_reward": 0.0,
        "harmony_reward": 0.0,
    }
    n_samples = 0

    try:
        for raw_batch in real_train_loader:
            bsz = int(raw_batch["image"].shape[0])
            batch = _move_batch_to_device(raw_batch, device)
            batch = _apply_anti_overfit_spatial_augmentation(batch)
            optimizer.zero_grad(set_to_none=True)

            loss, step_metrics = compute_grpo_step_loss(
                policy_model=policy_model,
                ref_model=ref_model,
                reward_env=reward_env,
                batch=batch,
                reg_scales=reg_scales,
                loss_weights=loss_weights,
                group_size=config.group_size,
                spatial_sigma=config.spatial_sigma,
                beta_kl=config.beta_kl,
                sup_anchor_weight=config.sup_anchor_weight,
                hard_reward_threshold=config.hard_reward_threshold,
                hard_focus_bonus=config.hard_focus_bonus,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            loss.backward()
            if config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=config.grad_clip)
            optimizer.step()

            sums["train_loss"] += step_metrics["sup_loss"] * bsz
            sums["mean_train_reward"] += step_metrics["rollout_reward"] * bsz
            sums["pg_loss"] += step_metrics["pg_loss"] * bsz
            sums["kl_div"] += step_metrics["kl_div"] * bsz
            sums["hard_fraction"] += step_metrics["hard_fraction"] * bsz
            sums["mean_hard_weight"] += step_metrics["mean_hard_weight"] * bsz
            sums["pose_compat_reward"] += step_metrics["pose_compat_reward"] * bsz
            sums["metric_scale_reward"] += step_metrics["metric_scale_reward"] * bsz
            sums["ground_physics_reward"] += step_metrics["ground_physics_reward"] * bsz
            sums["harmony_reward"] += step_metrics["harmony_reward"] * bsz
            n_samples += bsz
    finally:
        policy_model.telemetry_dropout = orig_tel_drop
        policy_model.shot_scale_hint_dropout = orig_hint_drop

    if device.type == "mps":
        torch.mps.empty_cache()

    denom = max(1, n_samples)
    return {k: v / denom for k, v in sums.items()}


def train_grpo_model(
    config: GRPOConfig,
    loss_weights: LossWeights = LossWeights(),
) -> GRPOTrainSummary:
    """Run Stage A Supervised Adaptation + Stage B Curriculum Hard-Focus GRPO RL and save best checkpoint."""
    ensure_ssl_certs()
    set_seed(config.seed)
    logger = ElapsedLogger("tigris.rl.grpo_v21")
    device = resolve_device(config.device)

    train_records, val_records = _load_training_splits(config.data_dir, logger)
    real_train_records = filter_real_photograph_records(train_records)

    reg_scales_np = compute_regression_loss_scales(train_records)
    reg_scales = torch.tensor(reg_scales_np, dtype=torch.float32, device=device).view(1, 6)

    sample_weights_a = build_v21_sample_weights(train_records)
    sample_weights_b = build_v21_sample_weights(real_train_records)

    scene_weights_np = compute_scene_class_weights(train_records, sample_weights=sample_weights_a)
    pose_pos_weights_np = compute_pose_pos_weights(train_records)
    ref_pos_weights_np = compute_ref_pos_weights(train_records)

    scene_class_weights = torch.tensor(scene_weights_np, dtype=torch.float32, device=device)
    pose_pos_weights = torch.tensor(pose_pos_weights_np, dtype=torch.float32, device=device)
    ref_pos_weights = torch.tensor(ref_pos_weights_np, dtype=torch.float32, device=device)

    train_dataset_a = DirectorDataset(train_records, data_dir=config.data_dir)
    train_dataset_b = DirectorDataset(real_train_records, data_dir=config.data_dir)
    val_dataset = DirectorDataset(val_records, data_dir=config.data_dir)

    eff_bsz_a = max(1, min(int(config.batch_size), len(train_dataset_a)))
    eff_bsz_b = max(1, min(int(config.batch_size), len(train_dataset_b)))
    freeze_bn_a = len(train_dataset_a) < 16 or eff_bsz_a < 2

    use_persistent = config.num_workers > 0
    pin_memory = device.type == "cuda"

    def _make_weighted_loader(
        ds: DirectorDataset,
        weights_list: list[float],
        bsz: int,
        seed_offset: int,
    ) -> DataLoader[dict[str, Any]]:
        drop_last = len(ds) > bsz and (len(ds) % bsz == 1)
        sampler: WeightedRandomSampler | None = None
        if weights_list and (max(weights_list) - min(weights_list) > 1e-6):
            gen = torch.Generator()
            gen.manual_seed(config.seed + seed_offset)
            sampler = WeightedRandomSampler(
                weights=torch.tensor(weights_list, dtype=torch.double),
                num_samples=len(ds),
                replacement=True,
                generator=gen,
            )
        return DataLoader(
            ds,
            batch_size=bsz,
            shuffle=(sampler is None),
            sampler=sampler,
            drop_last=drop_last,
            num_workers=config.num_workers,
            persistent_workers=use_persistent,
            pin_memory=pin_memory,
        )

    train_loader_a = _make_weighted_loader(train_dataset_a, sample_weights_a, eff_bsz_a, seed_offset=0)
    train_loader_b = _make_weighted_loader(train_dataset_b, sample_weights_b, eff_bsz_b, seed_offset=100)
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(1, min(int(config.batch_size), len(val_dataset))),
        shuffle=False,
        drop_last=False,
        num_workers=config.num_workers,
        persistent_workers=use_persistent,
        pin_memory=pin_memory,
    )

    if config.warmstart_from is not None and Path(config.warmstart_from).is_file():
        policy_model, warm_meta = load_warmstart_weights(config.warmstart_from, default_backbone=config.backbone)
        logger.info(
            "Warm-started pi_theta and frozen v20 pi_ref from %s (meta=%s)",
            config.warmstart_from,
            warm_meta,
        )
    else:
        policy_model = TigrisDirectorNet(
            backbone_name=config.backbone,
            pretrained=config.pretrained_fallback,
        )
        logger.info("Initialized fresh TigrisDirectorNet (%s) for pi_theta and pi_ref", config.backbone)

    ref_model = copy.deepcopy(policy_model)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model = ref_model.to(device).eval()
    policy_model = policy_model.to(device)
    reward_env = TigrisDirectorRewardEnv().to(device)

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.checkpoint_dir / BEST_CHECKPOINT_FILENAME

    # Evaluate warmstart v20 baseline before updates so v21 strictly tracks progress over v20
    init_val = _evaluate_val_loss_and_reward(
        model=policy_model,
        reward_env=reward_env,
        val_loader=val_loader,
        device=device,
        reg_scales=reg_scales,
        loss_weights=loss_weights,
        scene_class_weights=scene_class_weights,
        pose_pos_weights=pose_pos_weights,
        ref_pos_weights=ref_pos_weights,
    )
    init_comp = init_val["mean_val_reward"] - config.composite_loss_penalty * init_val["val_loss"]
    logger.info(
        "Warmstart v20 baseline on val (%d rows) -> mean_val_reward=%.4f | val_loss=%.4f | composite=%.4f",
        len(val_dataset),
        init_val["mean_val_reward"],
        init_val["val_loss"],
        init_comp,
    )

    best_composite_score = float("-inf")
    best_val_loss = float("inf")
    best_val_reward = float("-inf")
    best_epoch = 0
    best_stage = "init"
    best_state_dict: dict[str, torch.Tensor] | None = None

    history: list[dict[str, float]] = []
    rl_history: list[dict[str, Any]] = []
    global_epoch = 0

    def _record_and_maybe_save(
        stage_label: str,
        lr_now: float,
        train_stats: dict[str, float],
        val_stats: dict[str, float],
    ) -> None:
        nonlocal best_composite_score, best_val_loss, best_val_reward, best_epoch, best_stage, best_state_dict
        comp_score = val_stats["mean_val_reward"] - config.composite_loss_penalty * val_stats["val_loss"]
        history.append(
            {
                "epoch": float(global_epoch),
                "lr": float(lr_now),
                "train_loss": float(train_stats["train_loss"]),
                "val_loss": float(val_stats["val_loss"]),
                "val_scene_loss": float(val_stats["scene"]),
                "val_scale_loss": float(val_stats["shot_scale"]),
                "val_pose_loss": float(val_stats["pose"]),
                "val_filter_loss": float(val_stats["filter"]),
                "val_reg_loss": float(val_stats["camera_reg"]),
            }
        )
        rl_entry = {
            "epoch": int(global_epoch),
            "stage": str(stage_label),
            "lr": float(lr_now),
            "train_loss": float(train_stats["train_loss"]),
            "val_loss": float(val_stats["val_loss"]),
            "mean_train_reward": float(train_stats["mean_train_reward"]),
            "mean_val_reward": float(val_stats["mean_val_reward"]),
            "composite_val_score": float(comp_score),
            "pg_loss": float(train_stats.get("pg_loss", 0.0)),
            "kl_div": float(train_stats.get("kl_div", 0.0)),
            "hard_fraction": float(train_stats.get("hard_fraction", 0.0)),
            "mean_hard_weight": float(train_stats.get("mean_hard_weight", 1.0)),
            "val_pose_compat_reward": float(val_stats["val_pose_compat"]),
            "val_metric_scale_reward": float(val_stats["val_metric_scale"]),
            "val_ground_physics_reward": float(val_stats["val_ground_physics"]),
            "val_harmony_reward": float(val_stats["val_harmony"]),
        }
        rl_history.append(rl_entry)

        logger.info(
            "[%s] Epoch %02d | lr=%.2e | train_R=%.4f | val_R=%.4f (pose=%.3f scale=%.3f gnd=%.3f harm=%.3f) | "
            "hard_frac=%.2f | train_loss=%.4f | val_loss=%.4f | KL=%.4f | composite=%.4f",
            stage_label,
            global_epoch,
            lr_now,
            train_stats["mean_train_reward"],
            val_stats["mean_val_reward"],
            val_stats["val_pose_compat"],
            val_stats["val_metric_scale"],
            val_stats["val_ground_physics"],
            val_stats["val_harmony"],
            train_stats.get("hard_fraction", 0.0),
            train_stats["train_loss"],
            val_stats["val_loss"],
            train_stats.get("kl_div", 0.0),
            comp_score,
        )

        if comp_score > best_composite_score:
            best_composite_score = float(comp_score)
            best_val_loss = float(val_stats["val_loss"])
            best_val_reward = float(val_stats["mean_val_reward"])
            best_epoch = int(global_epoch)
            best_stage = str(stage_label)
            best_state_dict = {k: v.detach().cpu().clone() for k, v in policy_model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": best_state_dict,
                    "backbone": policy_model.backbone_name,
                    "epoch": best_epoch,
                    "stage": best_stage,
                    "val_loss": best_val_loss,
                    "mean_val_reward": best_val_reward,
                    "composite_val_score": best_composite_score,
                    "reg_scales": reg_scales_np.tolist(),
                    "loss_weights": asdict(loss_weights),
                    "history": history,
                    "rl_history": rl_history,
                },
                checkpoint_path,
            )

    # -------------------------------------------------------------------------
    # Stage A: Fast Supervised Adaptation on expanded ~77,600+ row v21 dataset
    # -------------------------------------------------------------------------
    if config.stage_a_epochs > 0:
        logger.info(
            "Starting Stage A (Supervised Adaptation) on %s | rows=%d | epochs=%d | lr=%.2e",
            device.type,
            len(train_dataset_a),
            config.stage_a_epochs,
            config.lr_stage_a,
        )
        opt_a = _build_optimizer(policy_model, config.lr_stage_a)
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_a,
            T_max=max(1, config.stage_a_epochs),
            eta_min=config.lr_stage_a * 0.25,
        )
        for _ep_a in range(1, config.stage_a_epochs + 1):
            global_epoch += 1
            lr_now = float(opt_a.param_groups[1]["lr"])
            train_stats_a = _run_stage_a_epoch(
                model=policy_model,
                reward_env=reward_env,
                train_loader=train_loader_a,
                optimizer=opt_a,
                device=device,
                reg_scales=reg_scales,
                loss_weights=loss_weights,
                grad_clip=config.grad_clip,
                freeze_bn_stats=freeze_bn_a,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            val_stats_a = _evaluate_val_loss_and_reward(
                model=policy_model,
                reward_env=reward_env,
                val_loader=val_loader,
                device=device,
                reg_scales=reg_scales,
                loss_weights=loss_weights,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            sched_a.step()
            _record_and_maybe_save("stage_a_supervised", lr_now, train_stats_a, val_stats_a)

    # Restore best Stage A weights before starting Stage B Curriculum Hard-Focus GRPO RL
    if best_state_dict is not None:
        policy_model.load_state_dict(best_state_dict, strict=True)

    # -------------------------------------------------------------------------
    # Stage B: Curriculum Hard-Focus GRPO RL + Continuous Anchor PG on real photos
    # -------------------------------------------------------------------------
    if config.stage_b_epochs > 0:
        logger.info(
            "Starting Stage B (Curriculum GRPO RL, K=%d, sigma=%.3f, beta_KL=%.3f, hard_thr=%.2f, hard_bonus=%.2f, sup_w=%.2f) "
            "on %s | real_photos=%d | epochs=%d | lr=%.2e",
            config.group_size,
            config.spatial_sigma,
            config.beta_kl,
            config.hard_reward_threshold,
            config.hard_focus_bonus,
            config.sup_anchor_weight,
            device.type,
            len(train_dataset_b),
            config.stage_b_epochs,
            config.lr_stage_b,
        )
        opt_b = _build_optimizer(policy_model, config.lr_stage_b)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_b,
            T_max=max(1, config.stage_b_epochs),
            eta_min=config.lr_stage_b * 0.20,
        )
        for _ep_b in range(1, config.stage_b_epochs + 1):
            global_epoch += 1
            lr_now = float(opt_b.param_groups[1]["lr"])
            train_stats_b = _run_stage_b_grpo_epoch(
                policy_model=policy_model,
                ref_model=ref_model,
                reward_env=reward_env,
                real_train_loader=train_loader_b,
                optimizer=opt_b,
                device=device,
                reg_scales=reg_scales,
                loss_weights=loss_weights,
                config=config,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            val_stats_b = _evaluate_val_loss_and_reward(
                model=policy_model,
                reward_env=reward_env,
                val_loader=val_loader,
                device=device,
                reg_scales=reg_scales,
                loss_weights=loss_weights,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            sched_b.step()
            _record_and_maybe_save("stage_b_grpo_rl", lr_now, train_stats_b, val_stats_b)

    if best_state_dict is None:
        best_state_dict = {k: v.detach().cpu().clone() for k, v in policy_model.state_dict().items()}
        best_val_loss = float(init_val["val_loss"])
        best_val_reward = float(init_val["mean_val_reward"])
        best_composite_score = float(init_comp)

    # WiSE-FT KL-reference weight-space calibration on val_loader (strictly selected on val.jsonl)
    if config.warmstart_from is not None and Path(config.warmstart_from).is_file() and best_state_dict is not None:
        ref_cpu_sd = {k: v.detach().cpu() for k, v in ref_model.state_dict().items()}
        cand_best_sd = best_state_dict
        for alpha in (0.80, 0.72, 0.65):
            blend_sd: dict[str, torch.Tensor] = {}
            for k, v_pol in cand_best_sd.items():
                if v_pol.is_floating_point():
                    blend_sd[k] = (alpha * v_pol + (1.0 - alpha) * ref_cpu_sd[k]).to(v_pol.dtype)
                else:
                    blend_sd[k] = v_pol.clone()
            policy_model.load_state_dict(blend_sd, strict=True)
            wise_val = _evaluate_val_loss_and_reward(
                model=policy_model,
                reward_env=reward_env,
                val_loader=val_loader,
                device=device,
                reg_scales=reg_scales,
                loss_weights=loss_weights,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            wise_comp = wise_val["mean_val_reward"] - config.composite_loss_penalty * wise_val["val_loss"]
            logger.info(
                "[wise_ft_ref_calibration] alpha=%.2f | val_R=%.4f | val_loss=%.4f | composite=%.4f",
                alpha,
                wise_val["mean_val_reward"],
                wise_val["val_loss"],
                wise_comp,
            )
            if wise_comp > best_composite_score:
                best_composite_score = float(wise_comp)
                best_val_loss = float(wise_val["val_loss"])
                best_val_reward = float(wise_val["mean_val_reward"])
                best_stage = f"stage_b_grpo_rl_wiseft_{int(round(alpha * 100))}"
                best_state_dict = blend_sd

    final_payload = {
        "model_state_dict": best_state_dict,
        "backbone": policy_model.backbone_name,
        "epoch": best_epoch,
        "stage": best_stage,
        "val_loss": best_val_loss,
        "mean_val_reward": best_val_reward,
        "composite_val_score": best_composite_score,
        "reg_scales": reg_scales_np.tolist(),
        "loss_weights": asdict(loss_weights),
        "history": history,
        "rl_history": rl_history,
    }
    torch.save(final_payload, checkpoint_path)
    logger.info(
        "Saved best v21 Curriculum GRPO checkpoint to %s (epoch=%d [%s] | mean_val_reward=%.4f | val_loss=%.4f | composite=%.4f)",
        checkpoint_path,
        best_epoch,
        best_stage,
        best_val_reward,
        best_val_loss,
        best_composite_score,
    )

    return GRPOTrainSummary(
        checkpoint_path=checkpoint_path,
        best_epoch=best_epoch,
        best_stage=best_stage,
        best_val_loss=best_val_loss,
        best_val_reward=best_val_reward,
        best_composite_score=best_composite_score,
        device=device.type,
        rl_history=rl_history,
    )


def parse_args(argv: list[str] | None = None) -> GRPOConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_V21_CHECKPOINT_DIR)
    parser.add_argument("--warmstart-from", type=Path, default=DEFAULT_V20_CHECKPOINT)
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--stage-a-epochs", type=int, default=2)
    parser.add_argument("--stage-b-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-stage-a", type=float, default=1.8e-4)
    parser.add_argument("--lr-stage-b", type=float, default=5.5e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--spatial-sigma", type=float, default=0.03)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--hard-reward-threshold", type=float, default=DEFAULT_CURRICULUM_HARD_THRESHOLD)
    parser.add_argument("--hard-focus-bonus", type=float, default=DEFAULT_CURRICULUM_HARD_BONUS)
    parser.add_argument("--sup-anchor-weight", type=float, default=0.42)
    parser.add_argument("--composite-loss-penalty", type=float, default=0.015)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    return GRPOConfig(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        warmstart_from=args.warmstart_from,
        backbone=args.backbone,
        stage_a_epochs=args.stage_a_epochs,
        stage_b_epochs=args.stage_b_epochs,
        batch_size=args.batch_size,
        lr_stage_a=args.lr_stage_a,
        lr_stage_b=args.lr_stage_b,
        grad_clip=args.grad_clip,
        group_size=args.group_size,
        spatial_sigma=args.spatial_sigma,
        beta_kl=args.beta_kl,
        hard_reward_threshold=args.hard_reward_threshold,
        hard_focus_bonus=args.hard_focus_bonus,
        sup_anchor_weight=args.sup_anchor_weight,
        composite_loss_penalty=args.composite_loss_penalty,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    train_grpo_model(cfg)


if __name__ == "__main__":
    main()
