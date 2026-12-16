"""Physics-Calibrated Far-Scale, Ground-Gated & HIM/DUO Group-Balanced GRPO + Pairwise DPO Trainer for TigrisDirectorNet v24.

v24 (user-flagged Pixel_10 physics flaws) on top of the v23 pipeline:
  - Warm-starts `pi_theta` AND KL reference `pi_ref` from `checkpoints/v23/best_director.pt` (locked taxonomy).
  - Log-scale height floor lowered `0.12 -> 0.10`; `2.2x` Far-Scale focus for `h_gt <= 0.28` & wide-beach rows plus an
    explicit over-prediction hinge (`h_hat > 1.30 * h_gt`) in both the supervised anchor loss and the RL reward.
  - Ground-only shoe gate: extra supervised suppression of shoe poses `100..102` on non-ground rows at steep pitch, and
    the `-0.50` anti-shoe-on-upright penalty in `reward_env.py`.
  - Saves `checkpoints/v24/best_director.pt` (and syncs `checkpoints/best_director.pt`).

Original v23 description:

Implements a 2-stage Hybrid Supervised + Log-Scale & Subject-Group-Balanced GRPO + Pairwise DPO RL pipeline on MPS / CUDA / CPU:
  - Warm-starts policy `pi_theta` AND KL reference policy `pi_ref` from `checkpoints/v22/best_director.pt`
    (locked taxonomy: `22` scenes x `104` poses x `16` metric rulers, 100% warm-start compatible).
  - Stage A (default 2 epochs): supervised multi-head adaptation on the ~114,500+-row v23 dataset
    (10,650+ total unique CC photos) augmented with scale-invariant symmetric log-height anchor loss
    `0.30 * |log(max(h_hat, 0.12) / max(h_gt, 0.12))|` + `1.8x` far-depth focus (`h_gt <= 0.32`).
  - Stage B (default 3 epochs): Subject-Group-Balanced & Far-Depth GRPO (`K=8` rollouts/image) + Pairwise DPO:
    * Weights `HIM` (`1.35x`) and `DUO` (`1.25x`) samples in GRPO + Pairwise DPO policy gradients so male & couple
      pose accuracy catches up to `HER`.
    * Applies `1.8x` Far-Depth Focus Multiplier on `h_gt <= 0.32` continuous spatial Gaussian anchor policy gradients
      and symmetric log-scale metric depth rewards.
    * Contrasts best rollout `a^+` vs worst rollout `a^-` whenever `R^+ - R^- >= 0.15` via Pairwise DPO loss (`weight=0.25`)
      alongside GRPO advantage loss + `beta_KL * D_KL` + `0.35 * L_sup`.
    * Sweeps `val.jsonl` Multi-Benchmark WiSE-FT (`alpha in {0.75, 0.85, 0.92, 1.00}`) and saves the best checkpoint to
      `checkpoints/v23/best_director.pt` (and `checkpoints/best_director.pt`).
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from common.paths import ML_TRAINING_ROOT, resolve_ml_dir
from common.timing import ElapsedLogger, ensure_ssl_certs
from models.tigris_director_net import DEFAULT_BACKBONE, POSE_CLASSES, REF_CLASS_DIM, SCENE_CLASSES, TigrisDirectorNet
from rl.reward_env import (
    DEFAULT_CURRICULUM_HARD_BONUS,
    DEFAULT_CURRICULUM_HARD_THRESHOLD,
    DEFAULT_DUO_RL_WEIGHT,
    DEFAULT_HIM_RL_WEIGHT,
    FAR_DEPTH_MAX_H,
    FAR_DEPTH_SCALE_MULTIPLIER,
    FAR_SCALE_V24_MAX_H,
    FAR_SCALE_V24_MULTIPLIER,
    OVERPRED_RATIO_V24,
    SHOE_GROUND_POSES,
    STEEP_DOWN_PITCH_DEG,
    SYMMETRIC_LOG_H_MIN,
    TigrisDirectorRewardEnv,
    compute_curriculum_hard_weights,
    compute_subject_group_rl_weights,
    decode_telemetry_pitch_deg,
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

DEFAULT_V22_CHECKPOINT = ML_TRAINING_ROOT / "checkpoints" / "v22" / BEST_CHECKPOINT_FILENAME
DEFAULT_V23_CHECKPOINT = ML_TRAINING_ROOT / "checkpoints" / "v23" / BEST_CHECKPOINT_FILENAME
DEFAULT_V23_CHECKPOINT_DIR = resolve_ml_dir("checkpoints") / "v23"
DEFAULT_V24_CHECKPOINT_DIR = resolve_ml_dir("checkpoints") / "v24"
LEGACY_POSE_COUNT_V21 = 100
DEFAULT_WISE_FT_ALPHAS: tuple[float, ...] = (0.75, 0.85, 0.92, 1.00)
SHOE_POSE_INDICES: tuple[int, ...] = tuple(POSE_CLASSES.index(p) for p in SHOE_GROUND_POSES)
BEACH_SCENE_INDEX = SCENE_CLASSES.index("waterfront_beach")


@dataclass(frozen=True)
class GRPOConfig:
    """Configuration for Hybrid Supervised + Physics-Calibrated Log-Scale & Group-Balanced GRPO + DPO RL (v24)."""

    data_dir: Path = DEFAULT_DATA_DIR
    checkpoint_dir: Path = DEFAULT_V24_CHECKPOINT_DIR
    warmstart_from: Path | None = DEFAULT_V23_CHECKPOINT
    backbone: str = DEFAULT_BACKBONE
    pretrained_fallback: bool = False
    stage_a_epochs: int = 2
    stage_b_epochs: int = 3
    batch_size: int = 64
    lr_stage_a: float = 1.6e-4
    lr_stage_b: float = 4.2e-5
    grad_clip: float = 1.0
    group_size: int = 8
    spatial_sigma: float = 0.03
    beta_kl: float = 0.045
    dpo_beta: float = 1.25
    dpo_loss_weight: float = 0.25
    dpo_min_reward_gap: float = 0.15
    hard_reward_threshold: float = DEFAULT_CURRICULUM_HARD_THRESHOLD
    hard_focus_bonus: float = DEFAULT_CURRICULUM_HARD_BONUS
    log_height_loss_weight: float = 0.30
    far_depth_scale_mult: float = FAR_DEPTH_SCALE_MULTIPLIER
    far_scale_mult_v24: float = FAR_SCALE_V24_MULTIPLIER
    overpred_loss_weight: float = 0.25
    shoe_gate_loss_weight: float = 1.00
    him_rl_weight: float = DEFAULT_HIM_RL_WEIGHT
    duo_rl_weight: float = DEFAULT_DUO_RL_WEIGHT
    wise_ft_alphas: tuple[float, ...] = DEFAULT_WISE_FT_ALPHAS
    sup_anchor_weight: float = 0.35
    composite_loss_penalty: float = 0.015
    v24_sample_weight: float = 2.60
    v24_val_focus_weight: float = 0.0
    num_workers: int = 2
    device: str = "auto"
    seed: int = 42


@dataclass(frozen=True)
class GRPOTrainSummary:
    """Summary returned upon completing Stage A + Stage B Log-Scale & Group-Balanced GRPO + Pairwise DPO training."""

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
    if any(tok in sid for tok in ("_v15_", "_v20bal_", "_v21bal_", "_v22bal_", "_v23bal_", "_v24bal_")):
        return True
    for flag in (
        "is_v16_synth",
        "is_v17_synth",
        "is_v18_synth",
        "is_v19_synth",
        "is_v20_synth",
        "is_v21_synth",
        "is_v22_synth",
        "is_v23_synth",
        "is_v24_synth",
    ):
        if bool(rec.get(flag, False)):
            return True
    return False


def build_v23_sample_weights(
    records: Sequence[dict[str, Any]],
    user_local_weight: float = 5.0,
    v24_weight: float = 2.60,
) -> list[float]:
    """Compute per-sample `WeightedRandomSampler` weights emphasizing FAR depth, HIM/DUO, tilted-roll & longitudinal replay."""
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
        elif ds.startswith("v24"):
            base_w = float(v24_weight)
        elif ds.startswith("v23"):
            base_w = 2.10
        elif ds.startswith("v22"):
            base_w = 1.85
        elif ds.startswith("v21"):
            base_w = 1.70
        elif ds.startswith("v20"):
            base_w = 1.55
        elif ds in {"v19_wikimedia_holiday_beach", "v18_wikimedia_scenic"}:
            base_w = 1.45
        else:
            base_w = 1.12

        # Longitudinal real-human GT replay protection so test.jsonl maintains / improves accuracy
        if (rec.get("is_real_human_gt") or rec.get("is_inpainted")) and ds != "user_local":
            base_w *= 1.38

        # 1. Far-depth (`h_gt <= 0.32`) emphasis (+ v24 `h_gt <= 0.28` far-scale focus)
        reg_t = rec.get("camera_reg_target")
        if isinstance(reg_t, (list, tuple)) and len(reg_t) >= 6 and float(reg_t[5]) <= FAR_DEPTH_MAX_H:
            base_w *= 1.32
            if float(reg_t[5]) <= FAR_SCALE_V24_MAX_H:
                base_w *= 1.12

        # v24 ground-gate hard negatives (upright scene at steep pitch, shoe poses strictly 0)
        if rec.get("v24_shoe_hard_negative") or rec.get("v24_relabeled_upright_negative"):
            base_w *= 1.30

        # 2. Subject-group (`HIM` & `DUO`) emphasis
        grp_code = int(rec.get("subject_group_code", 0))
        if grp_code == 1:  # HIM
            base_w *= 1.22
        elif grp_code == 2:  # DUO
            base_w *= 1.16

        # 3. Handheld roll-tilt (`|roll| >= 8°`) & extreme-pitch emphasis
        roll_val = abs(float(rec.get("applied_roll_deg", 0.0)))
        if roll_val >= 8.0:
            base_w *= 1.18
        pitch_val = float(rec.get("applied_pitch_deg", 0.0))
        if pitch_val <= -24.0 or pitch_val >= 20.0:
            base_w *= 1.15

        if _is_synthetic_clone_record(rec):
            sc = str(rec.get("scene_class", ""))
            base_w *= 0.54 if sc in minority_scenes else 0.40

        weights_out.append(base_w)
    return weights_out


build_v24_sample_weights = build_v23_sample_weights
build_v22_sample_weights = build_v23_sample_weights
build_v21_sample_weights = build_v23_sample_weights
build_v20_sample_weights = build_v23_sample_weights


def filter_real_photograph_records(train_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return authentic real-photograph records for Stage B GRPO+DPO RL (falling back on tiny test fixtures)."""
    real_rows = [r for r in train_records if not _is_synthetic_clone_record(r)]
    if len(real_rows) < 16:
        return list(train_records)
    return real_rows


def compute_symmetric_log_height_loss(
    h_pred: torch.Tensor,
    h_gt: torch.Tensor,
    min_h: float = SYMMETRIC_LOG_H_MIN,
) -> torch.Tensor:
    """Compute per-sample scale-invariant symmetric log-height error `|log(max(h_hat, 0.10) / max(h_gt, 0.10))|`."""
    h_p_safe = torch.clamp(h_pred, min=float(min_h))
    h_g_safe = torch.clamp(h_gt, min=float(min_h))
    return torch.abs(torch.log(h_p_safe / h_g_safe))


def compute_far_scale_loss_weights(
    h_gt: torch.Tensor,
    scene_index: torch.Tensor | None,
    far_depth_scale_mult: float = FAR_DEPTH_SCALE_MULTIPLIER,
    far_scale_mult_v24: float = FAR_SCALE_V24_MULTIPLIER,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(far_w, focus_mask)`: `2.2x` on `h_gt <= 0.28` / wide beach, `1.8x` on `h_gt <= 0.32`, else `1.0`."""
    focus = h_gt <= FAR_SCALE_V24_MAX_H
    if scene_index is not None:
        focus = focus | ((scene_index == BEACH_SCENE_INDEX) & (h_gt <= FAR_DEPTH_MAX_H))
    far_w = torch.where(
        focus,
        torch.full_like(h_gt, float(far_scale_mult_v24)),
        torch.where(h_gt <= FAR_DEPTH_MAX_H, torch.full_like(h_gt, float(far_depth_scale_mult)), torch.ones_like(h_gt)),
    )
    return far_w, focus


def compute_shoe_gate_loss(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Suppress shoe poses `100..102` on non-ground rows captured at steep-down pitch (`<= -24 deg`)."""
    pose_logits = outputs["pose_logits"]
    if pose_logits.shape[1] <= max(SHOE_POSE_INDICES):
        return torch.zeros((), device=pose_logits.device, dtype=pose_logits.dtype)
    shoe_idx = torch.tensor(SHOE_POSE_INDICES, device=pose_logits.device, dtype=torch.long)
    gt_shoe = batch["pose_multi_hot"].index_select(1, shoe_idx).sum(dim=1) > 0.5
    if "ground_surface_mask" in batch:
        gt_ground = batch["ground_surface_mask"].to(torch.float32) > 0.5
    else:
        gt_ground = gt_shoe
    steep = decode_telemetry_pitch_deg(batch["telemetry"]) <= STEEP_DOWN_PITCH_DEG
    mask = ((~gt_ground) & steep).to(pose_logits.dtype)
    if float(mask.sum().item()) < 0.5:
        return torch.zeros((), device=pose_logits.device, dtype=pose_logits.dtype)
    per_row = F.softplus(pose_logits.index_select(1, shoe_idx)).sum(dim=1)
    return (per_row * mask).sum() / torch.clamp(mask.sum(), min=1.0)


def compute_v24_supervised_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    reg_scales: torch.Tensor,
    weights: LossWeights = LossWeights(),
    scene_class_weights: torch.Tensor | None = None,
    pose_pos_weights: torch.Tensor | None = None,
    ref_pos_weights: torch.Tensor | None = None,
    log_height_loss_weight: float = 0.30,
    far_depth_scale_mult: float = FAR_DEPTH_SCALE_MULTIPLIER,
    far_scale_mult_v24: float = FAR_SCALE_V24_MULTIPLIER,
    overpred_loss_weight: float = 0.25,
    shoe_gate_loss_weight: float = 1.00,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-task loss + `0.30 * |log(max(h_hat, 0.10)/max(h_gt, 0.10))|` (2.2x/1.8x far focus) + over-pred + shoe gate."""
    base_loss, comp = compute_multitask_loss(
        outputs=outputs,
        batch=batch,
        reg_scales=reg_scales,
        weights=weights,
        scene_class_weights=scene_class_weights,
        pose_pos_weights=pose_pos_weights,
        ref_pos_weights=ref_pos_weights,
    )
    h_hat = outputs["camera_reg"][:, 5]
    h_gt = batch["camera_reg_target"][:, 5]
    per_cam_log_h = compute_symmetric_log_height_loss(h_hat, h_gt, min_h=SYMMETRIC_LOG_H_MIN)
    far_w, focus = compute_far_scale_loss_weights(
        h_gt, batch.get("scene_index"), far_depth_scale_mult=far_depth_scale_mult, far_scale_mult_v24=far_scale_mult_v24
    )

    if "metric_ref_out" in outputs and outputs["metric_ref_out"].shape[1] > REF_CLASS_DIM + 3:
        ref_implied_h = 0.15 + 0.80 * outputs["metric_ref_out"][:, REF_CLASS_DIM + 3]
        per_ref_log_h = compute_symmetric_log_height_loss(ref_implied_h, h_gt, min_h=SYMMETRIC_LOG_H_MIN)
        per_log_combined = per_cam_log_h + 0.35 * per_ref_log_h
    else:
        per_log_combined = per_cam_log_h

    per_overpred = F.relu(h_hat - OVERPRED_RATIO_V24 * h_gt) / torch.clamp(h_gt, min=SYMMETRIC_LOG_H_MIN)
    per_overpred = per_overpred * focus.to(per_overpred.dtype)

    real_mask = batch.get("real_anchor_mask")
    if real_mask is not None and float(real_mask.sum().item()) > 0.25:
        denom = torch.clamp(real_mask.sum(), min=1.0)
        sym_log_obj = (per_log_combined * far_w * real_mask).sum() / denom
        overpred_obj = (per_overpred * real_mask).sum() / denom
        raw_sym_metric = float(((per_cam_log_h * real_mask).sum() / denom).detach().item())
    else:
        sym_log_obj = (per_log_combined * far_w).mean()
        overpred_obj = per_overpred.mean()
        raw_sym_metric = float(per_cam_log_h.mean().detach().item())

    shoe_obj = compute_shoe_gate_loss(outputs, batch)
    total_loss = (
        base_loss
        + float(log_height_loss_weight) * weights.camera_reg * sym_log_obj
        + float(overpred_loss_weight) * weights.camera_reg * overpred_obj
        + float(shoe_gate_loss_weight) * shoe_obj
    )
    comp["sym_log_height"] = raw_sym_metric
    comp["overpred_far"] = float(overpred_obj.detach().item())
    comp["shoe_gate"] = float(shoe_obj.detach().item())
    comp["camera_reg"] = float(comp["camera_reg"] + float(log_height_loss_weight) * float(sym_log_obj.detach().item()))
    comp["total"] = float(total_loss.detach().item())
    return total_loss, comp


def compute_v23_supervised_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    reg_scales: torch.Tensor,
    weights: LossWeights = LossWeights(),
    scene_class_weights: torch.Tensor | None = None,
    pose_pos_weights: torch.Tensor | None = None,
    ref_pos_weights: torch.Tensor | None = None,
    log_height_loss_weight: float = 0.30,
    far_depth_scale_mult: float = FAR_DEPTH_SCALE_MULTIPLIER,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Backward-compatible entry point delegating to `compute_v24_supervised_loss` with active v24 loss params."""
    return compute_v24_supervised_loss(
        outputs=outputs,
        batch=batch,
        reg_scales=reg_scales,
        weights=weights,
        scene_class_weights=scene_class_weights,
        pose_pos_weights=pose_pos_weights,
        ref_pos_weights=ref_pos_weights,
        log_height_loss_weight=log_height_loss_weight,
        far_depth_scale_mult=far_depth_scale_mult,
        far_scale_mult_v24=float(_ACTIVE_V24_LOSS_PARAMS["far_scale_mult_v24"]),
        overpred_loss_weight=float(_ACTIVE_V24_LOSS_PARAMS["overpred_loss_weight"]),
        shoe_gate_loss_weight=float(_ACTIVE_V24_LOSS_PARAMS["shoe_gate_loss_weight"]),
    )


# Active v24 auxiliary loss parameters (set from `GRPOConfig` at the start of `train_grpo_model`).
_ACTIVE_V24_LOSS_PARAMS: dict[str, float] = {
    "far_scale_mult_v24": FAR_SCALE_V24_MULTIPLIER,
    "overpred_loss_weight": 0.25,
    "shoe_gate_loss_weight": 1.00,
}


def _update_ref_model_after_stage_a(
    ref_model: TigrisDirectorNet,
    warm_ref_sd: dict[str, torch.Tensor],
    stage_a_best_sd: dict[str, torch.Tensor],
    has_warmstart_prior: bool,
    device: torch.device,
    stage_a_blend: float = 0.75,
) -> None:
    """Update frozen `pi_ref` after Stage A while preserving `v22` 104-pose longitudinal & extreme-pitch priors."""
    pose_out_keys = {
        "pose_head.2.weight",
        "pose_head.2.bias",
        "pose_fpn_ref_head.3.weight",
        "pose_fpn_ref_head.3.bias",
        "pose_scene_ruler_head.2.weight",
        "pose_scene_ruler_head.2.bias",
    }
    updated_sd: dict[str, torch.Tensor] = {}
    for key, t_a in stage_a_best_sd.items():
        if not has_warmstart_prior or not t_a.is_floating_point():
            updated_sd[key] = t_a.clone()
            continue
        t_warm = warm_ref_sd[key]
        blended = (stage_a_blend * t_a + (1.0 - stage_a_blend) * t_warm).to(t_a.dtype)
        if key in pose_out_keys and t_warm.shape[0] < t_a.shape[0] and t_a.shape[0] > LEGACY_POSE_COUNT_V21:
            blended[LEGACY_POSE_COUNT_V21:] = t_a[LEGACY_POSE_COUNT_V21:].clone()
        updated_sd[key] = blended

    ref_model.load_state_dict(updated_sd, strict=True)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.to(device).eval()


def compute_grpo_step_loss(
    policy_model: TigrisDirectorNet,
    ref_model: TigrisDirectorNet,
    reward_env: TigrisDirectorRewardEnv,
    batch: dict[str, torch.Tensor],
    reg_scales: torch.Tensor,
    loss_weights: LossWeights = LossWeights(),
    group_size: int = 8,
    spatial_sigma: float = 0.03,
    beta_kl: float = 0.045,
    sup_anchor_weight: float = 0.35,
    hard_reward_threshold: float = DEFAULT_CURRICULUM_HARD_THRESHOLD,
    hard_focus_bonus: float = DEFAULT_CURRICULUM_HARD_BONUS,
    dpo_beta: float = 1.25,
    dpo_loss_weight: float = 0.25,
    dpo_min_reward_gap: float = 0.15,
    log_height_loss_weight: float = 0.30,
    far_depth_scale_mult: float = FAR_DEPTH_SCALE_MULTIPLIER,
    him_rl_weight: float = DEFAULT_HIM_RL_WEIGHT,
    duo_rl_weight: float = DEFAULT_DUO_RL_WEIGHT,
    scene_class_weights: torch.Tensor | None = None,
    pose_pos_weights: torch.Tensor | None = None,
    ref_pos_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Execute one vectorized Far-Depth Log-Scale & HIM/DUO Group-Balanced GRPO + Pairwise DPO + Continuous Anchor PG step."""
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
        pose_actions = torch.multinomial(pose_probs.detach(), num_samples=k_rollouts, replacement=True)
        scale_actions = torch.multinomial(scale_probs.detach(), num_samples=k_rollouts, replacement=True)
        scene_actions = torch.multinomial(scene_probs.detach(), num_samples=k_rollouts, replacement=True)
        eps_spatial = torch.randn((bsz, k_rollouts, 3), device=images.device, dtype=mu_spatial.dtype)
        u_tilde = mu_spatial.detach().unsqueeze(1) + sigma * eps_spatial  # [B, K, 3]
        eps_zoom = torch.randn((bsz, k_rollouts), device=images.device, dtype=mu_zoom.dtype)
        dz_tilde = mu_zoom.detach() + sigma * eps_zoom  # [B, K]

        cx_eval = torch.clamp(u_tilde[:, :, 0], min=0.06, max=0.94)
        cy_eval = torch.clamp(u_tilde[:, :, 1], min=0.05, max=0.95)
        h_eval = torch.clamp(u_tilde[:, :, 2], min=0.12, max=0.95)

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

        gt_group = reward_env._resolve_subject_group(batch)  # [B]
        w_group = compute_subject_group_rl_weights(
            gt_group,
            him_weight=him_rl_weight,
            duo_weight=duo_rl_weight,
            dtype=rewards_bk.dtype,
        ).unsqueeze(1)  # [B, 1]
        w_combined = w_hard * w_group  # [B, 1]

        if "camera_reg_target" in batch:
            h_gt_b = batch["camera_reg_target"][:, 5].to(mu_spatial.dtype)
            is_far_b = (h_gt_b <= FAR_DEPTH_MAX_H).unsqueeze(1)
            far_w_b, _ = compute_far_scale_loss_weights(
                h_gt_b,
                batch.get("scene_index"),
                far_depth_scale_mult=far_depth_scale_mult,
                far_scale_mult_v24=float(_ACTIVE_V24_LOSS_PARAMS["far_scale_mult_v24"]),
            )
            far_spatial_mult = far_w_b.unsqueeze(1).to(mu_spatial.dtype)
        else:
            is_far_b = torch.zeros((bsz, 1), dtype=torch.bool, device=images.device)
            far_spatial_mult = torch.ones((bsz, 1), dtype=mu_spatial.dtype, device=images.device)

    log_pi_pose = torch.gather(pose_log_probs, dim=1, index=pose_actions)  # [B, K]
    log_pi_scale = torch.gather(scale_log_probs, dim=1, index=scale_actions)  # [B, K]
    log_pi_scene = torch.gather(scene_log_probs, dim=1, index=scene_actions)  # [B, K]

    gauss_norm_const = 3.0 * math.log(sigma * math.sqrt(2.0 * math.pi))
    gauss_log_prob = (
        -0.5 * ((u_tilde - mu_spatial.unsqueeze(1)) / sigma).square().sum(dim=-1) - gauss_norm_const
    )
    log_pi_total = (
        log_pi_pose
        + 0.50 * log_pi_scale
        + 0.45 * log_pi_scene
        + far_spatial_mult * sigma * gauss_log_prob
    )

    pg_loss = -(w_combined * advantages * log_pi_total).mean()

    # Reference policy log-probabilities for analytical KL + Pairwise DPO log-ratios
    ref_pose_log_probs = F.log_softmax(ref_outputs["pose_logits"], dim=-1)
    ref_scale_log_probs = F.log_softmax(ref_outputs["shot_scale_logits"], dim=-1)
    ref_scene_log_probs = F.log_softmax(ref_outputs["scene_logits"], dim=-1)
    ref_mu_spatial = ref_outputs["camera_reg"][:, 3:6]

    with torch.no_grad():
        log_ref_pose = torch.gather(ref_pose_log_probs, dim=1, index=pose_actions)
        log_ref_scale = torch.gather(ref_scale_log_probs, dim=1, index=scale_actions)
        log_ref_scene = torch.gather(ref_scene_log_probs, dim=1, index=scene_actions)
        ref_gauss_log_prob = (
            -0.5 * ((u_tilde - ref_mu_spatial.unsqueeze(1)) / sigma).square().sum(dim=-1) - gauss_norm_const
        )
        log_ref_total = (
            log_ref_pose
            + 0.50 * log_ref_scale
            + 0.45 * log_ref_scene
            + far_spatial_mult * sigma * ref_gauss_log_prob
        )
        idx_plus = rewards_bk.argmax(dim=1, keepdim=True)  # [B, 1]
        idx_minus = rewards_bk.argmin(dim=1, keepdim=True)  # [B, 1]
        r_plus = torch.gather(rewards_bk, dim=1, index=idx_plus).squeeze(1)  # [B]
        r_minus = torch.gather(rewards_bk, dim=1, index=idx_minus).squeeze(1)  # [B]
        reward_gap = r_plus - r_minus
        valid_dpo_mask = (reward_gap >= float(dpo_min_reward_gap)).to(log_pi_total.dtype)  # [B]

    # Subject-Group-Balanced Pairwise DPO Margin Loss
    log_ratio_bk = log_pi_total - log_ref_total  # [B, K]
    log_ratio_plus = torch.gather(log_ratio_bk, dim=1, index=idx_plus).squeeze(1)  # [B]
    log_ratio_minus = torch.gather(log_ratio_bk, dim=1, index=idx_minus).squeeze(1)  # [B]
    dpo_margins = float(dpo_beta) * (log_ratio_plus - log_ratio_minus)
    dpo_per_img = -F.logsigmoid(dpo_margins)
    dpo_weights = w_combined.squeeze(1) * valid_dpo_mask
    dpo_pair_loss = torch.where(
        valid_dpo_mask.sum() > 0.5,
        (dpo_per_img * dpo_weights).sum() / torch.clamp(dpo_weights.sum(), min=1e-6),
        0.0 * dpo_per_img.sum(),
    )

    kl_pose = torch.clamp((pose_probs * (pose_log_probs - ref_pose_log_probs)).sum(dim=-1).mean(), min=0.0)
    kl_scale = torch.clamp((scale_probs * (scale_log_probs - ref_scale_log_probs)).sum(dim=-1).mean(), min=0.0)
    kl_scene = torch.clamp((scene_probs * (scene_log_probs - ref_scene_log_probs)).sum(dim=-1).mean(), min=0.0)
    kl_spatial = (0.5 / sigma) * (mu_spatial - ref_mu_spatial).square().sum(dim=-1).mean()
    kl_div = kl_pose + 0.50 * kl_scale + 0.45 * kl_scene + kl_spatial

    sup_loss, sup_components = compute_v23_supervised_loss(
        outputs=outputs,
        batch=batch,
        reg_scales=reg_scales,
        weights=loss_weights,
        scene_class_weights=scene_class_weights,
        pose_pos_weights=pose_pos_weights,
        ref_pos_weights=ref_pos_weights,
        log_height_loss_weight=log_height_loss_weight,
        far_depth_scale_mult=far_depth_scale_mult,
    )

    total_loss = (
        pg_loss
        + float(dpo_loss_weight) * dpo_pair_loss
        + float(beta_kl) * kl_div
        + float(sup_anchor_weight) * sup_loss
    )

    hero_rew = rollout_rewards_dict.get("hero_scene", torch.zeros_like(rewards_bk))
    metrics = {
        "total_obj_loss": float(total_loss.detach().item()),
        "sup_loss": float(sup_loss.detach().item()),
        "sym_log_height": float(sup_components.get("sym_log_height", 0.0)),
        "pg_loss": float(pg_loss.detach().item()),
        "dpo_pair_loss": float(dpo_pair_loss.detach().item()),
        "dpo_valid_fraction": float(valid_dpo_mask.mean().item()),
        "dpo_reward_gap": float(reward_gap.mean().item()),
        "kl_div": float(kl_div.detach().item()),
        "rollout_reward": float(rewards_bk.mean().item()),
        "hard_fraction": float(is_hard.to(torch.float32).mean().item()),
        "mean_hard_weight": float(w_hard.mean().item()),
        "mean_group_weight": float(w_group.mean().item()),
        "far_fraction": float(is_far_b.to(torch.float32).mean().item()),
        "pose_compat_reward": float(rollout_rewards_dict["pose_compat"].mean().item()),
        "metric_scale_reward": float(rollout_rewards_dict["metric_scale"].mean().item()),
        "ground_physics_reward": float(rollout_rewards_dict["ground_physics"].mean().item()),
        "harmony_reward": float(rollout_rewards_dict["harmony"].mean().item()),
        "hero_scene_reward": float(hero_rew.mean().item()),
        "anti_shoe_penalty": float(rollout_rewards_dict.get("anti_shoe_penalty", torch.zeros_like(rewards_bk)).mean().item()),
        "overpred_far": float(sup_components.get("overpred_far", 0.0)),
        "shoe_gate_loss": float(sup_components.get("shoe_gate", 0.0)),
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
    log_height_loss_weight: float = 0.30,
    far_depth_scale_mult: float = FAR_DEPTH_SCALE_MULTIPLIER,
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
        "sym_log_height": 0.0,
        "mean_val_reward": 0.0,
        "val_pose_compat": 0.0,
        "val_metric_scale": 0.0,
        "val_ground_physics": 0.0,
        "val_harmony": 0.0,
        "val_hero_scene": 0.0,
    }
    n_samples = 0
    with torch.no_grad():
        for raw_batch in val_loader:
            bsz = int(raw_batch["image"].shape[0])
            batch = _move_batch_to_device(raw_batch, device)
            outputs = model(batch["image"], batch["telemetry"])
            _, comp = compute_v23_supervised_loss(
                outputs=outputs,
                batch=batch,
                reg_scales=reg_scales,
                weights=loss_weights,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
                log_height_loss_weight=log_height_loss_weight,
                far_depth_scale_mult=far_depth_scale_mult,
            )
            rew = evaluate_policy_outputs_reward(reward_env, batch, outputs)
            totals["val_loss"] += comp["total"] * bsz
            for k in ("scene", "shot_scale", "filter", "pose", "camera_reg", "metric_ref", "sym_log_height"):
                totals[k] += comp.get(k, 0.0) * bsz
            totals["mean_val_reward"] += float(rew["total_reward"].sum().item())
            totals["val_pose_compat"] += float(rew["pose_compat"].sum().item())
            totals["val_metric_scale"] += float(rew["metric_scale"].sum().item())
            totals["val_ground_physics"] += float(rew["ground_physics"].sum().item())
            totals["val_harmony"] += float(rew["harmony"].sum().item())
            if "hero_scene" in rew:
                totals["val_hero_scene"] += float(rew["hero_scene"].sum().item())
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
    log_height_loss_weight: float = 0.30,
    far_depth_scale_mult: float = FAR_DEPTH_SCALE_MULTIPLIER,
) -> dict[str, float]:
    model.train(True)
    if freeze_bn_stats:
        _set_batchnorm_eval(model)

    total_loss_sum = 0.0
    total_log_h_sum = 0.0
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
        loss, comp = compute_v23_supervised_loss(
            outputs=outputs,
            batch=batch,
            reg_scales=reg_scales,
            weights=loss_weights,
            scene_class_weights=scene_class_weights,
            pose_pos_weights=pose_pos_weights,
            ref_pos_weights=ref_pos_weights,
            log_height_loss_weight=log_height_loss_weight,
            far_depth_scale_mult=far_depth_scale_mult,
        )
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        if bsz < 2 and not freeze_bn_stats:
            model.train(True)

        rew = evaluate_policy_outputs_reward(reward_env, batch, outputs)
        total_loss_sum += comp["total"] * bsz
        total_log_h_sum += comp.get("sym_log_height", 0.0) * bsz
        total_reward_sum += float(rew["total_reward"].sum().item())
        n_samples += bsz

    if device.type == "mps":
        torch.mps.empty_cache()

    denom = max(1, n_samples)
    return {
        "train_loss": total_loss_sum / denom,
        "sym_log_height": total_log_h_sum / denom,
        "mean_train_reward": total_reward_sum / denom,
        "pg_loss": 0.0,
        "dpo_pair_loss": 0.0,
        "dpo_valid_fraction": 0.0,
        "kl_div": 0.0,
        "hard_fraction": 0.0,
        "mean_hard_weight": 1.0,
        "mean_group_weight": 1.0,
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
        "sym_log_height": 0.0,
        "mean_train_reward": 0.0,
        "pg_loss": 0.0,
        "dpo_pair_loss": 0.0,
        "dpo_valid_fraction": 0.0,
        "kl_div": 0.0,
        "hard_fraction": 0.0,
        "mean_hard_weight": 0.0,
        "mean_group_weight": 0.0,
        "far_fraction": 0.0,
        "pose_compat_reward": 0.0,
        "metric_scale_reward": 0.0,
        "ground_physics_reward": 0.0,
        "harmony_reward": 0.0,
        "hero_scene_reward": 0.0,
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
                dpo_beta=config.dpo_beta,
                dpo_loss_weight=config.dpo_loss_weight,
                dpo_min_reward_gap=config.dpo_min_reward_gap,
                log_height_loss_weight=config.log_height_loss_weight,
                far_depth_scale_mult=config.far_depth_scale_mult,
                him_rl_weight=config.him_rl_weight,
                duo_rl_weight=config.duo_rl_weight,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )
            loss.backward()
            if config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=config.grad_clip)
            optimizer.step()

            sums["train_loss"] += step_metrics["sup_loss"] * bsz
            sums["sym_log_height"] += step_metrics["sym_log_height"] * bsz
            sums["mean_train_reward"] += step_metrics["rollout_reward"] * bsz
            sums["pg_loss"] += step_metrics["pg_loss"] * bsz
            sums["dpo_pair_loss"] += step_metrics["dpo_pair_loss"] * bsz
            sums["dpo_valid_fraction"] += step_metrics["dpo_valid_fraction"] * bsz
            sums["kl_div"] += step_metrics["kl_div"] * bsz
            sums["hard_fraction"] += step_metrics["hard_fraction"] * bsz
            sums["mean_hard_weight"] += step_metrics["mean_hard_weight"] * bsz
            sums["mean_group_weight"] += step_metrics["mean_group_weight"] * bsz
            sums["far_fraction"] += step_metrics["far_fraction"] * bsz
            sums["pose_compat_reward"] += step_metrics["pose_compat_reward"] * bsz
            sums["metric_scale_reward"] += step_metrics["metric_scale_reward"] * bsz
            sums["ground_physics_reward"] += step_metrics["ground_physics_reward"] * bsz
            sums["harmony_reward"] += step_metrics["harmony_reward"] * bsz
            sums["hero_scene_reward"] += step_metrics["hero_scene_reward"] * bsz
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
    """Run Stage A Log-Scale Supervised Adaptation + Stage B Far-Depth & HIM/DUO GRPO+DPO RL + WiSE-FT."""
    ensure_ssl_certs()
    set_seed(config.seed)
    logger = ElapsedLogger("tigris.rl.grpo_dpo_v24")
    device = resolve_device(config.device)
    _ACTIVE_V24_LOSS_PARAMS.update(
        {
            "far_scale_mult_v24": float(config.far_scale_mult_v24),
            "overpred_loss_weight": float(config.overpred_loss_weight),
            "shoe_gate_loss_weight": float(config.shoe_gate_loss_weight),
        }
    )

    train_records, val_records = _load_training_splits(config.data_dir, logger)
    real_train_records = filter_real_photograph_records(train_records)

    reg_scales_np = compute_regression_loss_scales(train_records)
    reg_scales = torch.tensor(reg_scales_np, dtype=torch.float32, device=device).view(1, 6)

    sample_weights_a = build_v23_sample_weights(train_records, v24_weight=config.v24_sample_weight)
    sample_weights_b = build_v23_sample_weights(real_train_records, v24_weight=config.v24_sample_weight)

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

    has_warmstart_prior = config.warmstart_from is not None and Path(config.warmstart_from).is_file()
    if has_warmstart_prior:
        assert config.warmstart_from is not None
        policy_model, warm_meta = load_warmstart_weights(config.warmstart_from, default_backbone=config.backbone)
        logger.info(
            "Warm-started pi_theta and v23->v24 pi_ref from %s (meta=%s)",
            config.warmstart_from,
            warm_meta,
        )
    else:
        policy_model = TigrisDirectorNet(
            backbone_name=config.backbone,
            pretrained=config.pretrained_fallback,
        )
        logger.info("Initialized fresh TigrisDirectorNet (%s) for pi_theta and pi_ref", config.backbone)

    warm_ref_sd = {k: v.detach().cpu().clone() for k, v in policy_model.state_dict().items()}
    ref_model = copy.deepcopy(policy_model)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model = ref_model.to(device).eval()
    policy_model = policy_model.to(device)
    reward_env = TigrisDirectorRewardEnv().to(device)

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.checkpoint_dir / BEST_CHECKPOINT_FILENAME

    # v24 physics-focus model selection: add `w * mean_reward` on the v24 physics val rows to the composite score.
    val_v24_records = [r for r in val_records if str(r.get("source_dataset", "")).startswith("v24")]
    val_v24_loader: DataLoader[dict[str, Any]] | None = None
    if config.v24_val_focus_weight > 0.0 and val_v24_records:
        val_v24_loader = DataLoader(
            DirectorDataset(val_v24_records, data_dir=config.data_dir),
            batch_size=max(1, min(int(config.batch_size), len(val_v24_records))),
            shuffle=False,
            num_workers=0,
        )

    def _v24_focus_bonus() -> float:
        if val_v24_loader is None:
            return 0.0
        stats = _evaluate_val_loss_and_reward(
            model=policy_model,
            reward_env=reward_env,
            val_loader=val_v24_loader,
            device=device,
            reg_scales=reg_scales,
            loss_weights=loss_weights,
            scene_class_weights=scene_class_weights,
            pose_pos_weights=pose_pos_weights,
            ref_pos_weights=ref_pos_weights,
            log_height_loss_weight=config.log_height_loss_weight,
            far_depth_scale_mult=config.far_depth_scale_mult,
        )
        bonus = float(config.v24_val_focus_weight) * float(stats["mean_val_reward"])
        logger.info("  [v24_physics_val] rows=%d mean_reward=%.4f -> focus_bonus=%.4f", len(val_v24_records), stats["mean_val_reward"], bonus)
        return bonus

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
        log_height_loss_weight=config.log_height_loss_weight,
        far_depth_scale_mult=config.far_depth_scale_mult,
    )
    init_comp = init_val["mean_val_reward"] - config.composite_loss_penalty * init_val["val_loss"] + _v24_focus_bonus()
    logger.info(
        "Warmstart baseline on val (%d rows) -> mean_val_reward=%.4f | val_loss=%.4f | log_h=%.4f | composite=%.4f",
        len(val_dataset),
        init_val["mean_val_reward"],
        init_val["val_loss"],
        init_val["sym_log_height"],
        init_comp,
    )

    best_composite_score = float("-inf")
    best_val_loss = float("inf")
    best_val_reward = float("-inf")
    best_epoch = 0
    best_stage = "init"
    best_state_dict: dict[str, torch.Tensor] | None = None

    best_stage_b_score = float("-inf")
    best_stage_b_epoch = 0
    best_stage_b_state_dict: dict[str, torch.Tensor] | None = None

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
        nonlocal best_stage_b_score, best_stage_b_epoch, best_stage_b_state_dict
        comp_score = (
            val_stats["mean_val_reward"] - config.composite_loss_penalty * val_stats["val_loss"] + _v24_focus_bonus()
        )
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
            "val_sym_log_height": float(val_stats.get("sym_log_height", 0.0)),
            "mean_train_reward": float(train_stats["mean_train_reward"]),
            "mean_val_reward": float(val_stats["mean_val_reward"]),
            "composite_val_score": float(comp_score),
            "pg_loss": float(train_stats.get("pg_loss", 0.0)),
            "dpo_pair_loss": float(train_stats.get("dpo_pair_loss", 0.0)),
            "dpo_valid_fraction": float(train_stats.get("dpo_valid_fraction", 0.0)),
            "kl_div": float(train_stats.get("kl_div", 0.0)),
            "hard_fraction": float(train_stats.get("hard_fraction", 0.0)),
            "mean_hard_weight": float(train_stats.get("mean_hard_weight", 1.0)),
            "mean_group_weight": float(train_stats.get("mean_group_weight", 1.0)),
            "val_pose_compat_reward": float(val_stats["val_pose_compat"]),
            "val_metric_scale_reward": float(val_stats["val_metric_scale"]),
            "val_ground_physics_reward": float(val_stats["val_ground_physics"]),
            "val_harmony_reward": float(val_stats["val_harmony"]),
            "val_hero_scene_reward": float(val_stats.get("val_hero_scene", 0.0)),
        }
        rl_history.append(rl_entry)

        logger.info(
            "[%s] Epoch %02d | lr=%.2e | train_R=%.4f | val_R=%.4f (pose=%.3f scale=%.3f gnd=%.3f harm=%.3f hero=%.3f) | "
            "DPO=%.4f (valid=%.2f) | log_h=%.4f | hard=%.2f | grp_w=%.2f | val_loss=%.4f | KL=%.4f | composite=%.4f",
            stage_label,
            global_epoch,
            lr_now,
            train_stats["mean_train_reward"],
            val_stats["mean_val_reward"],
            val_stats["val_pose_compat"],
            val_stats["val_metric_scale"],
            val_stats["val_ground_physics"],
            val_stats["val_harmony"],
            val_stats.get("val_hero_scene", 0.0),
            train_stats.get("dpo_pair_loss", 0.0),
            train_stats.get("dpo_valid_fraction", 0.0),
            val_stats.get("sym_log_height", 0.0),
            train_stats.get("hard_fraction", 0.0),
            train_stats.get("mean_group_weight", 1.0),
            val_stats["val_loss"],
            train_stats.get("kl_div", 0.0),
            comp_score,
        )

        if stage_label.startswith("stage_b") and comp_score > best_stage_b_score:
            best_stage_b_score = float(comp_score)
            best_stage_b_epoch = int(global_epoch)
            best_stage_b_state_dict = {k: v.detach().cpu().clone() for k, v in policy_model.state_dict().items()}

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
    # Stage A: Log-Scale Supervised Warm-Up on ~114,500+ row 104-pose v23 dataset
    # -------------------------------------------------------------------------
    if config.stage_a_epochs > 0:
        logger.info(
            "Starting Stage A (Supervised Log-Scale & HIM/DUO Adaptation, log_h_w=%.2f, far_mult=%.2f) "
            "on %s | rows=%d | epochs=%d | lr=%.2e",
            config.log_height_loss_weight,
            config.far_depth_scale_mult,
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
                log_height_loss_weight=config.log_height_loss_weight,
                far_depth_scale_mult=config.far_depth_scale_mult,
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
                log_height_loss_weight=config.log_height_loss_weight,
                far_depth_scale_mult=config.far_depth_scale_mult,
            )
            sched_a.step()
            _record_and_maybe_save("stage_a_supervised", lr_now, train_stats_a, val_stats_a)

    # Restore best Stage A weights & update frozen pi_ref for Stage B (blending Stage A with v22 prior)
    if best_state_dict is not None:
        policy_model.load_state_dict(best_state_dict, strict=True)
        _update_ref_model_after_stage_a(
            ref_model=ref_model,
            warm_ref_sd=warm_ref_sd,
            stage_a_best_sd=best_state_dict,
            has_warmstart_prior=has_warmstart_prior,
            device=device,
            stage_a_blend=0.75,
        )

    # -------------------------------------------------------------------------
    # Stage B: Far-Depth Log-Scale & Subject-Group Balanced GRPO + Pairwise DPO RL
    # -------------------------------------------------------------------------
    if config.stage_b_epochs > 0:
        logger.info(
            "Starting Stage B (Far-Depth & HIM/DUO GRPO + Pairwise DPO RL, K=%d, sigma=%.3f, beta_KL=%.3f, "
            "dpo_w=%.2f, him_w=%.2f, duo_w=%.2f, far_mult=%.2f, sup_w=%.2f) on %s | real_photos=%d | epochs=%d | lr=%.2e",
            config.group_size,
            config.spatial_sigma,
            config.beta_kl,
            config.dpo_loss_weight,
            config.him_rl_weight,
            config.duo_rl_weight,
            config.far_depth_scale_mult,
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
                log_height_loss_weight=config.log_height_loss_weight,
                far_depth_scale_mult=config.far_depth_scale_mult,
            )
            sched_b.step()
            _record_and_maybe_save("stage_b_grpo_dpo_rl", lr_now, train_stats_b, val_stats_b)

    if best_state_dict is None:
        best_state_dict = {k: v.detach().cpu().clone() for k, v in policy_model.state_dict().items()}
        best_val_loss = float(init_val["val_loss"])
        best_val_reward = float(init_val["mean_val_reward"])
        best_composite_score = float(init_comp)

    # Multi-Benchmark WiSE-FT reference weight-space sweep on val_loader (`alpha in {0.75, 0.85, 0.92, 1.00}`)
    # Evaluates interpolating Stage B RL policy against both Stage-A-adapted `pi_ref` and `warm_ref_sd` (v22 prior).
    cand_rl_sd = best_stage_b_state_dict if best_stage_b_state_dict is not None else best_state_dict
    cand_rl_ep = best_stage_b_epoch if best_stage_b_state_dict is not None else best_epoch
    if (has_warmstart_prior or config.stage_a_epochs > 0) and cand_rl_sd is not None:
        ref_cpu_sd = {k: v.detach().cpu() for k, v in ref_model.state_dict().items()}
        anchor_priors: list[tuple[str, dict[str, torch.Tensor]]] = [("ref", ref_cpu_sd)]
        if has_warmstart_prior:
            anchor_priors.append(("warm_prior", warm_ref_sd))
        for prior_tag, prior_sd in anchor_priors:
            for alpha in config.wise_ft_alphas:
                alpha_f = float(alpha)
                if abs(alpha_f - 1.0) < 1e-6 and prior_tag != "ref":
                    continue
                if abs(alpha_f - 1.0) < 1e-6:
                    blend_sd = {k: v.clone() for k, v in cand_rl_sd.items()}
                else:
                    blend_sd = {}
                    for k, v_pol in cand_rl_sd.items():
                        if v_pol.is_floating_point():
                            blend_sd[k] = (alpha_f * v_pol + (1.0 - alpha_f) * prior_sd[k]).to(v_pol.dtype)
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
                    log_height_loss_weight=config.log_height_loss_weight,
                    far_depth_scale_mult=config.far_depth_scale_mult,
                )
                wise_comp = (
                    wise_val["mean_val_reward"] - config.composite_loss_penalty * wise_val["val_loss"] + _v24_focus_bonus()
                )
                logger.info(
                    "[wise_ft_%s_calibration] alpha=%.2f | val_R=%.4f | log_h=%.4f | val_loss=%.4f | composite=%.4f",
                    prior_tag,
                    alpha_f,
                    wise_val["mean_val_reward"],
                    wise_val["sym_log_height"],
                    wise_val["val_loss"],
                    wise_comp,
                )
                if wise_comp > best_composite_score:
                    best_composite_score = float(wise_comp)
                    best_val_loss = float(wise_val["val_loss"])
                    best_val_reward = float(wise_val["mean_val_reward"])
                    best_epoch = int(cand_rl_ep)
                    best_stage = f"stage_b_grpo_dpo_rl_wiseft_{prior_tag}_{int(round(alpha_f * 100))}"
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
    if config.checkpoint_dir.name.startswith("v") and config.checkpoint_dir.parent.is_dir():
        root_best_path = config.checkpoint_dir.parent / BEST_CHECKPOINT_FILENAME
        shutil.copy2(checkpoint_path, root_best_path)
        logger.info("Synced active default checkpoint to %s", root_best_path)

    logger.info(
        "Saved best v24 GRPO+DPO checkpoint to %s (epoch=%d [%s] | mean_val_reward=%.4f | val_loss=%.4f | composite=%.4f)",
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
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_V24_CHECKPOINT_DIR)
    parser.add_argument("--warmstart-from", type=Path, default=DEFAULT_V23_CHECKPOINT)
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--stage-a-epochs", type=int, default=2)
    parser.add_argument("--stage-b-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-stage-a", type=float, default=1.6e-4)
    parser.add_argument("--lr-stage-b", type=float, default=4.2e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--spatial-sigma", type=float, default=0.03)
    parser.add_argument("--beta-kl", type=float, default=0.045)
    parser.add_argument("--dpo-beta", type=float, default=1.25)
    parser.add_argument("--dpo-loss-weight", type=float, default=0.25)
    parser.add_argument("--dpo-min-reward-gap", type=float, default=0.15)
    parser.add_argument("--hard-reward-threshold", type=float, default=DEFAULT_CURRICULUM_HARD_THRESHOLD)
    parser.add_argument("--hard-focus-bonus", type=float, default=DEFAULT_CURRICULUM_HARD_BONUS)
    parser.add_argument("--log-height-loss-weight", type=float, default=0.30)
    parser.add_argument("--far-depth-scale-mult", type=float, default=FAR_DEPTH_SCALE_MULTIPLIER)
    parser.add_argument("--far-scale-mult-v24", type=float, default=FAR_SCALE_V24_MULTIPLIER)
    parser.add_argument("--overpred-loss-weight", type=float, default=0.25)
    parser.add_argument("--shoe-gate-loss-weight", type=float, default=1.00)
    parser.add_argument("--him-rl-weight", type=float, default=DEFAULT_HIM_RL_WEIGHT)
    parser.add_argument("--duo-rl-weight", type=float, default=DEFAULT_DUO_RL_WEIGHT)
    parser.add_argument("--sup-anchor-weight", type=float, default=0.35)
    parser.add_argument("--composite-loss-penalty", type=float, default=0.015)
    parser.add_argument("--v24-sample-weight", type=float, default=2.60)
    parser.add_argument("--v24-val-focus-weight", type=float, default=0.0)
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
        dpo_beta=args.dpo_beta,
        dpo_loss_weight=args.dpo_loss_weight,
        dpo_min_reward_gap=args.dpo_min_reward_gap,
        hard_reward_threshold=args.hard_reward_threshold,
        hard_focus_bonus=args.hard_focus_bonus,
        log_height_loss_weight=args.log_height_loss_weight,
        far_depth_scale_mult=args.far_depth_scale_mult,
        far_scale_mult_v24=args.far_scale_mult_v24,
        overpred_loss_weight=args.overpred_loss_weight,
        shoe_gate_loss_weight=args.shoe_gate_loss_weight,
        him_rl_weight=args.him_rl_weight,
        duo_rl_weight=args.duo_rl_weight,
        sup_anchor_weight=args.sup_anchor_weight,
        composite_loss_penalty=args.composite_loss_penalty,
        v24_sample_weight=args.v24_sample_weight,
        v24_val_focus_weight=args.v24_val_focus_weight,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    train_grpo_model(cfg)


if __name__ == "__main__":
    main()
