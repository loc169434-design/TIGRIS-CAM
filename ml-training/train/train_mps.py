"""CUDA/MPS/CPU multi-task training loop for TigrisDirectorNet with portable warm-start."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from common.paths import (
    PORTABLE_V3_NPZ_PATH,
    adapt_state_dict_for_model,
    load_weights_payload,
    resolve_ml_dir,
)
from common.timing import ElapsedLogger, ensure_ssl_certs
from models.tigris_director_net import (
    DEFAULT_BACKBONE,
    POSE_CLASSES,
    REF_CLASS_DIM,
    SCENE_CLASSES,
    TigrisDirectorNet,
)
from train.dataset import (
    DEFAULT_DATA_DIR,
    DirectorDataset,
    assert_no_group_leakage,
    compute_regression_loss_scales,
    load_manifest,
)

DEFAULT_CHECKPOINT_DIR = resolve_ml_dir("checkpoints")
BEST_CHECKPOINT_FILENAME = "best_director.pt"
DEVICE_CHOICES: tuple[str, ...] = ("auto", "cuda", "mps", "cpu")


@dataclass(frozen=True)
class LossWeights:
    """Multi-task loss coefficients for TigrisDirectorNet v15."""

    scene: float = 2.45
    shot_scale: float = 1.15
    pose: float = 4.20
    filter: float = 0.55
    camera_reg: float = 5.80
    heatmap: float = 3.00
    affordance: float = 1.20
    contact: float = 2.30
    metric_ref: float = 3.40


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for training TigrisDirectorNet."""

    data_dir: Path = DEFAULT_DATA_DIR
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR
    resume_from: Path | None = None
    backbone: str = DEFAULT_BACKBONE
    pretrained: bool = True
    epochs: int = 18
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 6
    vietnam_open_weight: float = 1.0
    vnasia_weight: float = 1.0
    user_local_weight: float = 5.0
    freeze_backbone_epochs: int = 0
    num_workers: int = 0
    device: str = "auto"
    seed: int = 42


@dataclass(frozen=True)
class TrainSummary:
    """Result returned after training completes."""

    checkpoint_path: Path
    best_epoch: int
    best_val_loss: float
    epochs_ran: int
    device: str
    history: list[dict[str, float]]


def resolve_device(requested: str = "auto") -> torch.device:
    """Select CUDA -> MPS -> CPU when 'auto', or validate an explicitly requested device."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested device 'cuda' is not available on this machine")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("Requested device 'mps' is not available on this machine")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    """Set deterministic seeds across random, NumPy, and PyTorch (CPU/CUDA/MPS)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "manual_seed")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        torch.mps.manual_seed(seed)


def load_warmstart_weights(
    weights_path: str | Path,
    default_backbone: str = DEFAULT_BACKBONE,
) -> tuple[TigrisDirectorNet, dict[str, Any]]:
    """Instantiate `TigrisDirectorNet` and load weights from either `.pt` or portable `.npz`."""
    state_dict, backbone_name, meta = load_weights_payload(weights_path, default_backbone)
    model = TigrisDirectorNet(backbone_name=backbone_name, pretrained=False)
    adapted_state = adapt_state_dict_for_model(
        model,
        state_dict,
        pad_new_classes_for_eval=False,
    )
    model.load_state_dict(adapted_state, strict=True)
    return model, meta


def resolve_warmstart_source(
    config: TrainConfig,
    portable_npz_path: Path = PORTABLE_V3_NPZ_PATH,
) -> Path | None:
    """Resolve explicit `--resume-from` or automatic portable `v3` `.npz` fallback on fresh clones."""
    if config.resume_from is not None:
        if config.resume_from.is_file():
            return config.resume_from
        if config.resume_from.name == BEST_CHECKPOINT_FILENAME and portable_npz_path.is_file():
            return portable_npz_path
        raise FileNotFoundError(f"Resume checkpoint not found: {config.resume_from}")

    default_ckpt = config.checkpoint_dir / BEST_CHECKPOINT_FILENAME
    if config.pretrained and not default_ckpt.is_file() and portable_npz_path.is_file():
        return portable_npz_path
    return None


def build_sample_weights(
    train_records: Sequence[dict[str, Any]],
    config: TrainConfig,
) -> list[float]:
    """Compute per-sample `WeightedRandomSampler` weights (`user_local` defaults to `5.0x`)."""
    weight_by_ds = {
        "vietnam_open": float(config.vietnam_open_weight),
        "vnasia_commons": float(config.vnasia_weight),
        "v18_wikimedia_scenic": 1.45,
        "v19_wikimedia_holiday_beach": 1.50,
        "user_local": float(config.user_local_weight),
    }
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
    for rec in train_records:
        base_w = weight_by_ds.get(str(rec.get("source_dataset", "")), 1.0)
        if rec.get("is_inpainted") and str(rec.get("source_dataset", "")) != "user_local":
            base_w *= 1.15
        sid_str = str(rec.get("sample_id", ""))
        if "_v15_" in sid_str:
            base_w *= 0.62
        elif rec.get("is_v19_synth") or "_v19_" in sid_str:
            base_w *= 0.58 if str(rec.get("scene_class", "")) in minority_scenes else 0.42
        elif rec.get("is_v18_synth") or "_v18_" in sid_str:
            base_w *= 0.58 if str(rec.get("scene_class", "")) in minority_scenes else 0.42
        elif rec.get("is_v17_synth") or "_v17_" in sid_str:
            base_w *= 0.58 if str(rec.get("scene_class", "")) in minority_scenes else 0.42
        elif rec.get("is_v16_synth") or "_v16_" in sid_str:
            base_w *= 0.64 if str(rec.get("scene_class", "")) in minority_scenes else 0.50
        weights_out.append(base_w)
    return weights_out


def _load_manifest_if_nonempty(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
        return []
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return load_manifest(manifest_path)


def _load_training_splits(
    data_dir: Path,
    logger: ElapsedLogger,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `train` and `val` records, supporting small `user_local`-only datasets gracefully."""
    manifests_dir = Path(data_dir) / "manifests"
    train_records = load_manifest(manifests_dir / "train.jsonl")
    val_records = _load_manifest_if_nonempty(manifests_dir / "val.jsonl")
    test_records = _load_manifest_if_nonempty(manifests_dir / "test.jsonl")

    assert_no_group_leakage(train_records, val_records, test_records)

    if not val_records:
        logger.warning(
            "val.jsonl is empty (small single-source user_local dataset); "
            "evaluating checkpoint loss on train split in eval() mode."
        )
        val_records = list(train_records)
    return train_records, val_records


def compute_scene_class_weights(
    train_records: Sequence[dict[str, Any]],
    sample_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute gentle sampler-aware inverse-sqrt 20-scene weights (`[0.84, 1.32]`) without double-counting clones."""
    counts = np.zeros(len(SCENE_CLASSES), dtype=np.float32)
    for r_i, rec in enumerate(train_records):
        idx = int(rec.get("scene_index", 0))
        if 0 <= idx < len(SCENE_CLASSES):
            w_i = float(sample_weights[r_i]) if sample_weights is not None and r_i < len(sample_weights) else 1.0
            counts[idx] += w_i
    nonzero = counts[counts > 0]
    if len(nonzero) == 0:
        return np.ones(len(SCENE_CLASSES), dtype=np.float32)
    median_cnt = float(np.median(nonzero))
    weights = np.ones(len(SCENE_CLASSES), dtype=np.float32)
    for i in range(len(SCENE_CLASSES)):
        if counts[i] > 0:
            weights[i] = float(np.clip(np.sqrt(median_cnt / counts[i]), 0.84, 1.32))
    weights /= max(1e-6, float(np.mean(weights)))
    return weights.astype(np.float32)


def compute_pose_pos_weights(train_records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Compute clamped inverse-sqrt multi-label `pos_weight` (`[1.0, 4.5]`) strictly from `train_records`."""
    n = max(1, len(train_records))
    pos_counts = np.zeros(len(POSE_CLASSES), dtype=np.float32)
    for rec in train_records:
        mh = rec.get("pose_multi_hot")
        if mh is not None and len(mh) == len(POSE_CLASSES):
            pos_counts += np.asarray(mh, dtype=np.float32)
    neg_counts = np.maximum(1.0, float(n) - pos_counts)
    safe_pos = np.maximum(1.0, pos_counts)
    raw_ratio = np.sqrt(neg_counts / safe_pos)
    return np.clip(raw_ratio, 1.0, 1.95).astype(np.float32)


def compute_ref_pos_weights(train_records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Compute mild inverse-sqrt 16-ruler `pos_weight` (`[1.0, 1.85]`) strictly from `train_records`."""
    labeled_n = 0
    pos_counts = np.zeros(REF_CLASS_DIM, dtype=np.float32)
    for rec in train_records:
        rmh = rec.get("ref_anchor_multi_hot")
        if rmh is not None and len(rmh) == REF_CLASS_DIM:
            labeled_n += 1
            pos_counts += np.asarray(rmh, dtype=np.float32)
    if labeled_n == 0:
        return np.full(REF_CLASS_DIM, 1.5, dtype=np.float32)
    neg_counts = np.maximum(1.0, float(labeled_n) - pos_counts)
    safe_pos = np.maximum(1.0, pos_counts)
    raw_ratio = np.sqrt(neg_counts / safe_pos)
    return np.clip(raw_ratio, 1.0, 1.85).astype(np.float32)


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    reg_scales: torch.Tensor,
    weights: LossWeights = LossWeights(),
    scene_class_weights: torch.Tensor | None = None,
    pose_pos_weights: torch.Tensor | None = None,
    ref_pos_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute composite multi-task loss across classification, multi-label pose, and camera regression."""
    # Calibrated Cross-Entropy (`label_smoothing=0.06`) prevents minority-clone over-confidence
    scene_loss = F.cross_entropy(
        outputs["scene_logits"],
        batch["scene_index"],
        weight=scene_class_weights,
        label_smoothing=0.06,
    )

    scale_loss = F.cross_entropy(outputs["shot_scale_logits"], batch["shot_scale_index"])
    filter_loss = F.cross_entropy(
        outputs["filter_logits"],
        batch["filter_index"],
        label_smoothing=0.10,
    )
    pose_bce_loss = F.binary_cross_entropy_with_logits(
        outputs["pose_logits"],
        batch["pose_multi_hot"],
        pos_weight=pose_pos_weights,
    )
    # Within-sample Positive vs Top-4 Hard-Negative Pairwise Margin Ranking Loss (`margin=0.60`)
    pos_mask = batch["pose_multi_hot"] > 0.5
    neg_mask = ~pos_mask
    has_both = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if bool(has_both.any().item()):
        pl = outputs["pose_logits"][has_both]
        pm_f = pos_mask[has_both].to(pl.dtype)
        pos_mean = (pl * pm_f).sum(dim=1, keepdim=True) / torch.clamp(pm_f.sum(dim=1, keepdim=True), min=1.0)
        # Compare each individual positive pose logit against Top-4 hardest negative logits (`margin=0.65`)
        masked_neg = pl.masked_fill(~neg_mask[has_both], -1e4)
        k_hard = max(1, min(4, pl.shape[1] - 1))
        hard_neg_top = torch.topk(masked_neg, k=k_hard, dim=1).values.mean(dim=1, keepdim=True)
        # Minimum active positive pose logit in each sample must outrank hard negatives!
        min_pos = pl.masked_fill(~pos_mask[has_both], 1e4).min(dim=1, keepdim=True).values
        pose_rank_loss = 0.5 * F.relu(0.65 - (pos_mean - hard_neg_top)).mean() + 0.5 * F.relu(
            0.45 - (min_pos - hard_neg_top)
        ).mean()
    else:
        pose_rank_loss = torch.zeros((), device=pose_bce_loss.device, dtype=pose_bce_loss.dtype)
    pose_loss = pose_bce_loss + 0.32 * pose_rank_loss

    scaled_pred = outputs["camera_reg"] / reg_scales
    scaled_target = batch["camera_reg_target"] / reg_scales
    pred_angles = scaled_pred[:, :3].contiguous()
    target_angles = scaled_target[:, :3].contiguous()
    pred_anchors = scaled_pred[:, 3:].contiguous()
    target_anchors = scaled_target[:, 3:].contiguous()
    angle_zoom_loss = F.smooth_l1_loss(pred_angles, target_angles, beta=0.02)

    def _per_sample_spatial_scale_loss(
        raw_pred_anc: torch.Tensor,
        raw_true_anc: torch.Tensor,
        norm_pred_anc: torch.Tensor,
        norm_true_anc: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Normalized coordinate SmoothL1
        base_l1 = F.smooth_l1_loss(norm_pred_anc, norm_true_anc, beta=0.02, reduction="none").mean(dim=1)
        # 2. Scale-invariant Log-Height Ratio + Direct Relative Height Error (`|h_p - h_t| / h_t`)
        # Equalizes FAR (5-9m, h_t ~ 0.22) gradient with NEAR (h_t ~ 0.72)!
        h_p = torch.clamp(raw_pred_anc[:, 2], min=0.10, max=0.98)
        h_t = torch.clamp(raw_true_anc[:, 2], min=0.10, max=0.98)
        log_h_err = torch.abs(torch.log(h_p) - torch.log(h_t))
        far_over_boost = torch.where((h_t < 0.36) & (h_p > h_t), 1.65, 1.0)
        tail_boost = torch.where((h_t < 0.36) | (h_t > 0.68), 1.42, 1.0) * far_over_boost
        rel_h_err = (torch.abs(h_p - h_t) / torch.clamp(h_t, min=0.14)) * tail_boost
        # 3. Ground foot-point error (shoes must sit on ground plane, never float!)
        foot_p = raw_pred_anc[:, 1] + 0.5 * h_p
        foot_t = raw_true_anc[:, 1] + 0.5 * h_t
        foot_err = torch.abs(foot_p - foot_t) + 0.6 * torch.abs(raw_pred_anc[:, 0] - raw_true_anc[:, 0])
        # 4. Vertical 1D interval IoU loss on [top_y, foot_y]
        top_p = raw_pred_anc[:, 1] - 0.5 * h_p
        top_t = raw_true_anc[:, 1] - 0.5 * h_t
        inter = torch.clamp(torch.minimum(foot_p, foot_t) - torch.maximum(top_p, top_t), min=0.0)
        union = torch.clamp(torch.maximum(foot_p, foot_t) - torch.minimum(top_p, top_t), min=1e-4)
        vert_iou_loss = 1.0 - (inter / union)
        return 0.38 * base_l1 + 0.72 * log_h_err + 0.88 * rel_h_err + 1.15 * foot_err + 0.45 * vert_iou_loss

    raw_pred_anchors = outputs["camera_reg"][:, 3:].contiguous()
    raw_target_anchors = batch["camera_reg_target"][:, 3:].contiguous()
    per_sample_spatial = _per_sample_spatial_scale_loss(
        raw_pred_anchors,
        raw_target_anchors,
        pred_anchors,
        target_anchors,
    )

    real_mask = batch.get("real_anchor_mask")
    if real_mask is not None and float(real_mask.sum().item()) > 0.25:
        mask_denom = torch.clamp(real_mask.sum(), min=1.0)
        anchor_box_loss = (per_sample_spatial * real_mask).sum() / mask_denom

        if "anchor_heatmap" in outputs and "anchor_heatmap_target" in batch:
            per_sample_hm = F.binary_cross_entropy_with_logits(
                outputs["anchor_heatmap"],
                batch["anchor_heatmap_target"],
                reduction="none",
            ).mean(dim=1)
            heatmap_loss = (per_sample_hm * real_mask).sum() / mask_denom
        else:
            heatmap_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)
    else:
        anchor_box_loss = per_sample_spatial.mean()
        if "anchor_heatmap" in outputs and "anchor_heatmap_target" in batch:
            heatmap_loss = F.binary_cross_entropy_with_logits(
                outputs["anchor_heatmap"],
                batch["anchor_heatmap_target"],
            )
        else:
            heatmap_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)

    # Physical Affordance + 2D Object Contact Surface supervision
    aff_mask = batch.get("affordance_mask")
    if "affordance_logits" in outputs and "affordance_index" in batch and aff_mask is not None and float(aff_mask.sum().item()) > 0.25:
        per_aff = F.cross_entropy(
            outputs["affordance_logits"],
            batch["affordance_index"],
            reduction="none",
            label_smoothing=0.05,
        )
        affordance_loss = (per_aff * aff_mask).sum() / torch.clamp(aff_mask.sum(), min=1.0)
    else:
        affordance_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)

    c_mask = batch.get("contact_mask")
    if "contact_xy" in outputs and "contact_xy_target" in batch and c_mask is not None and float(c_mask.sum().item()) > 0.25:
        per_contact = F.smooth_l1_loss(
            outputs["contact_xy"],
            batch["contact_xy_target"],
            beta=0.025,
            reduction="none",
        ).mean(dim=1)
        contact_loss = (per_contact * c_mask).sum() / torch.clamp(c_mask.sum(), min=1.0)
    else:
        contact_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)

    # 16-class Reference-Object Metric Ruler + Horizon + Physical Distance supervision
    metric_ref_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)
    if "metric_ref_out" in outputs and "ref_anchor_multi_hot" in batch:
        pred_ref_logits = outputs["metric_ref_out"][:, :REF_CLASS_DIM].contiguous()
        pred_ref_geom = outputs["metric_ref_out"][:, REF_CLASS_DIM:].contiguous()
        ref_lbl_mask = batch.get("has_ref_labels")
        if ref_lbl_mask is not None and float(ref_lbl_mask.sum().item()) > 0.25:
            eff_ref_pos_w = (
                ref_pos_weights
                if ref_pos_weights is not None
                else torch.full(
                    (REF_CLASS_DIM,),
                    3.5,
                    device=pred_ref_logits.device,
                    dtype=pred_ref_logits.dtype,
                )
            )
            ref_targets = batch["ref_anchor_multi_hot"].contiguous()
            raw_ref_bce = F.binary_cross_entropy_with_logits(
                pred_ref_logits,
                ref_targets,
                pos_weight=eff_ref_pos_w,
                reduction="none",
            )
            with torch.no_grad():
                ref_p = torch.sigmoid(pred_ref_logits)
                asl_w = ref_targets * torch.pow(torch.clamp(1.0 - ref_p, 0.0, 1.0), 0.5) + (
                    1.0 - ref_targets
                ) * torch.pow(torch.clamp(ref_p, 0.0, 1.0), 1.5)
                asl_w = asl_w * 2.15
            per_ref_bce = (raw_ref_bce * asl_w).mean(dim=1)
            ref_cls_loss = (per_ref_bce * ref_lbl_mask).sum() / torch.clamp(ref_lbl_mask.sum(), min=1.0)
        else:
            ref_cls_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)

        # Horizon (idx 4) & distance_m (idx 5) apply on all calibrated rows; ref box [0..3] applies when has_metric_ref > 0.5
        geom_t = batch["metric_ref_geom_target"].contiguous()
        hor_dist_loss = F.smooth_l1_loss(
            pred_ref_geom[:, 4:6].contiguous(),
            geom_t[:, 4:6].contiguous(),
            beta=0.025,
        )
        # 1x optical distance-height consistency: at ~1x zoom, dist_m = (1.04 * 1.65) / body_h
        unzoomed_mask = (torch.abs(batch["telemetry"][:, 4]) < 0.08).to(pred_ref_geom.dtype)
        if real_mask is not None:
            unzoomed_mask = unzoomed_mask * (real_mask > 0.25).to(pred_ref_geom.dtype)
        if float(unzoomed_mask.sum().item()) > 0.5:
            h_pred_detached = torch.clamp(raw_pred_anchors[:, 2].detach(), min=0.15, max=0.95)
            implied_dist_norm = torch.clamp(((1.716 / h_pred_detached) - 1.0) / 11.0, 0.02, 0.98)
            per_cons = F.smooth_l1_loss(
                pred_ref_geom[:, 5].contiguous(),
                implied_dist_norm,
                beta=0.03,
                reduction="none",
            )
            dist_cons_loss = (per_cons * unzoomed_mask).sum() / torch.clamp(unzoomed_mask.sum(), min=1.0)
        else:
            dist_cons_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)

        has_mref = batch.get("has_metric_ref")
        if has_mref is not None and float(has_mref.sum().item()) > 0.25:
            per_ruler = F.smooth_l1_loss(
                pred_ref_geom[:, :4].contiguous(),
                geom_t[:, :4].contiguous(),
                beta=0.025,
                reduction="none",
            ).mean(dim=1)
            ruler_geom_loss = (per_ruler * has_mref).sum() / torch.clamp(has_mref.sum(), min=1.0)
        else:
            ruler_geom_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)
        metric_ref_loss = (
            0.95 * ref_cls_loss
            + 0.85 * ruler_geom_loss
            + 0.50 * hor_dist_loss
            + 0.25 * dist_cons_loss
        )

    reg_loss = 0.40 * angle_zoom_loss + 0.60 * anchor_box_loss

    total_loss = (
        weights.scene * scene_loss
        + weights.shot_scale * scale_loss
        + weights.filter * filter_loss
        + weights.pose * pose_loss
        + weights.camera_reg * reg_loss
        + weights.heatmap * heatmap_loss
        + weights.affordance * affordance_loss
        + weights.contact * contact_loss
        + weights.metric_ref * metric_ref_loss
    )
    components = {
        "total": float(total_loss.detach().item()),
        "scene": float(scene_loss.detach().item()),
        "shot_scale": float(scale_loss.detach().item()),
        "filter": float(filter_loss.detach().item()),
        "pose": float(pose_loss.detach().item()),
        "camera_reg": float(reg_loss.detach().item()),
        "heatmap": float(heatmap_loss.detach().item()),
        "affordance": float(affordance_loss.detach().item()),
        "contact": float(contact_loss.detach().item()),
        "metric_ref": float(metric_ref_loss.detach().item()),
    }
    return total_loss, components


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    tensor_keys = [
        "image",
        "telemetry",
        "scene_index",
        "shot_scale_index",
        "pose_multi_hot",
        "filter_index",
        "camera_reg_target",
    ]
    for opt_key in (
        "anchor_heatmap_target",
        "real_anchor_mask",
        "affordance_index",
        "affordance_mask",
        "contact_xy_target",
        "contact_mask",
        "ref_anchor_multi_hot",
        "has_ref_labels",
        "metric_ref_geom_target",
        "has_metric_ref",
    ):
        if opt_key in batch:
            tensor_keys.append(opt_key)
    return {key: batch[key].to(device) for key in tensor_keys}


def _apply_photometric_augmentation(images: torch.Tensor) -> torch.Tensor:
    """Apply brightness/contrast jitter plus occasional synthetic sun-glare / backlight gradient."""
    batch_size, _c, h, w = images.shape
    brightness = torch.empty((batch_size, 1, 1, 1), device=images.device, dtype=images.dtype).uniform_(-0.14, 0.14)
    contrast = torch.empty((batch_size, 1, 1, 1), device=images.device, dtype=images.dtype).uniform_(0.85, 1.16)
    augmented = (images - 0.5) * contrast + 0.5 + brightness

    # 25% chance of harsh sun glare / sunset rim-light radial flare so scale & pose remain glare-robust
    glare_mask = (torch.rand((batch_size, 1, 1, 1), device=images.device) < 0.25).to(images.dtype)
    if float(glare_mask.sum().item()) > 0.5:
        yy = torch.linspace(0.0, 1.0, h, device=images.device, dtype=images.dtype).view(1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=images.device, dtype=images.dtype).view(1, 1, 1, w)
        gx = torch.empty((batch_size, 1, 1, 1), device=images.device, dtype=images.dtype).uniform_(0.1, 0.9)
        gy = torch.empty((batch_size, 1, 1, 1), device=images.device, dtype=images.dtype).uniform_(0.05, 0.35)
        dist2 = (xx - gx) ** 2 + (yy - gy) ** 2
        flare = torch.exp(-dist2 / 0.08) * 0.28 * glare_mask
        augmented = augmented + flare
    return torch.clamp(augmented, 0.0, 1.0)


def _apply_anti_overfit_spatial_augmentation(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply label-consistent horizontal flip + dynamic scale-jitter zoom/pad so height cannot be memorized."""
    images = batch["image"]
    bsz, _c, h_px, w_px = images.shape
    device = images.device

    # 1. Random horizontal flip (50%) with exact geometry reflection
    flip = torch.rand((bsz,), device=device) < 0.50
    if bool(flip.any().item()):
        images = images.clone()
        images[flip] = torch.flip(images[flip], dims=[3])
        tel = batch["telemetry"].clone()
        reg = batch["camera_reg_target"].clone()
        # telemetry[2] = sin(roll) flips sign; camera_reg_target[1] = delta_roll flips sign; [3] = cx -> 1 - cx
        tel[flip, 2] = -tel[flip, 2]
        reg[flip, 1] = -reg[flip, 1]
        reg[flip, 3] = 1.0 - reg[flip, 3]
        batch["telemetry"] = tel
        batch["camera_reg_target"] = reg
        if "contact_xy_target" in batch:
            cxy = batch["contact_xy_target"].clone()
            cxy[flip, 0] = 1.0 - cxy[flip, 0]
            batch["contact_xy_target"] = cxy
        if "anchor_heatmap_target" in batch:
            hm = batch["anchor_heatmap_target"].view(bsz, 7, 7).clone()
            hm[flip] = torch.flip(hm[flip], dims=[2])
            batch["anchor_heatmap_target"] = hm.view(bsz, 49)
        if "metric_ref_geom_target" in batch:
            mrg = batch["metric_ref_geom_target"].clone()
            mrg[flip, 0] = 1.0 - mrg[flip, 0]
            batch["metric_ref_geom_target"] = mrg

    # 2. Clean Real-Pixel Crop-Zoom (scale >= 1.0 in [1.02, 1.18], 25% probability)
    # Preserves peripheral scene/ruler cues while enforcing exact 1:1 metric scale & heatmap sync!
    if bsz >= 4 and float(torch.rand((), device=device).item()) < 0.25:
        scale = float(torch.empty((), device=device).uniform_(1.02, 1.18).item())
        log2_s = float(np.log2(scale))
        theta = torch.zeros((bsz, 2, 3), device=device, dtype=images.dtype)
        inv_s = 1.0 / scale
        theta[:, 0, 0] = inv_s
        theta[:, 1, 1] = inv_s
        grid = F.affine_grid(theta, size=list(images.shape), align_corners=False)
        images = F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)

        tel = batch["telemetry"].clone()
        reg = batch["camera_reg_target"].clone()
        tel[:, 4] = tel[:, 4] + log2_s
        reg[:, 2] = reg[:, 2] - log2_s

        cx_old, cy_old, h_old = reg[:, 3], reg[:, 4], reg[:, 5]
        top_new = torch.clamp(0.5 + (cy_old - 0.5 * h_old - 0.5) * scale, min=0.03, max=0.80)
        bot_raw = torch.maximum(0.5 + (cy_old + 0.5 * h_old - 0.5) * scale, top_new + 0.16)
        bot_new = torch.clamp(bot_raw, max=0.985)
        h_new = torch.clamp(bot_new - top_new, min=0.16, max=0.95)
        cy_new = 0.5 * (top_new + bot_new)
        cx_new = torch.clamp(0.5 + (cx_old - 0.5) * scale, min=0.14, max=0.86)
        reg[:, 3], reg[:, 4], reg[:, 5] = cx_new, cy_new, h_new
        batch["telemetry"] = tel
        batch["camera_reg_target"] = reg
        if "anchor_heatmap_target" in batch:
            gx = (torch.clamp(cx_new, 0.0, 1.0) * 7.0 - 0.5).view(bsz, 1, 1)
            gy = (torch.clamp(cy_new, 0.0, 1.0) * 7.0 - 0.5).view(bsz, 1, 1)
            grid_rc = torch.arange(7, device=device, dtype=images.dtype)
            dy2 = (grid_rc.view(1, 7, 1) - gy) ** 2
            dx2 = (grid_rc.view(1, 1, 7) - gx) ** 2
            hm_new = torch.exp(-(dx2 + dy2) / (2.0 * 0.85 * 0.85)).reshape(bsz, 49)
            hm_peak = torch.clamp(hm_new.max(dim=1, keepdim=True).values, min=1e-6)
            batch["anchor_heatmap_target"] = hm_new / hm_peak

        if "contact_xy_target" in batch:
            cxy = batch["contact_xy_target"].clone()
            cxy[:, 0] = torch.clamp(0.5 + (cxy[:, 0] - 0.5) * scale, min=0.06, max=0.94)
            cxy[:, 1] = torch.clamp(0.5 + (cxy[:, 1] - 0.5) * scale, min=0.10, max=0.98)
            batch["contact_xy_target"] = cxy
        if "metric_ref_geom_target" in batch:
            mrg = batch["metric_ref_geom_target"].clone()
            mrg[:, 0] = torch.clamp(0.5 + (mrg[:, 0] - 0.5) * scale, min=0.05, max=0.95)
            mrg[:, 1] = torch.clamp(0.5 + (mrg[:, 1] - 0.5) * scale, min=0.45, max=0.98)
            mrg[:, 2] = torch.clamp(mrg[:, 2] * scale, min=0.0, max=0.96)
            raw_ref_h = (0.15 + 0.80 * mrg[:, 3]) * scale
            mrg[:, 3] = torch.clamp((raw_ref_h - 0.15) / 0.80, min=0.0, max=1.0)
            y_hor_raw = -0.15 + 1.00 * mrg[:, 4]
            y_hor_new = 0.5 + (y_hor_raw - 0.5) * scale
            mrg[:, 4] = torch.clamp(y_hor_new + 0.15, min=0.0, max=1.0)
            batch["metric_ref_geom_target"] = mrg

    batch["image"] = _apply_photometric_augmentation(images)
    return batch


def _set_batchnorm_eval(model: nn.Module) -> None:
    """Freeze BatchNorm running stats on small batches/datasets while keeping affine weights trainable."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def _run_epoch(
    model: TigrisDirectorNet,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    reg_scales: torch.Tensor,
    weights: LossWeights,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
    freeze_bn_stats: bool = False,
    scene_class_weights: torch.Tensor | None = None,
    pose_pos_weights: torch.Tensor | None = None,
    ref_pos_weights: torch.Tensor | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    if is_train and freeze_bn_stats:
        _set_batchnorm_eval(model)

    totals = {
        "total": 0.0,
        "scene": 0.0,
        "shot_scale": 0.0,
        "filter": 0.0,
        "pose": 0.0,
        "camera_reg": 0.0,
        "heatmap": 0.0,
        "affordance": 0.0,
        "contact": 0.0,
        "metric_ref": 0.0,
    }
    sample_count = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for raw_batch in loader:
            batch_size = int(raw_batch["image"].shape[0])
            if is_train and batch_size < 2 and not freeze_bn_stats:
                # Temporarily freeze BatchNorm running stats if a 1-sample tail batch arrives.
                _set_batchnorm_eval(model)

            batch = _move_batch_to_device(raw_batch, device)
            if is_train:
                batch = _apply_anti_overfit_spatial_augmentation(batch)
            images = batch["image"]
            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images, batch["telemetry"])
            loss, components = compute_multitask_loss(
                outputs,
                batch,
                reg_scales,
                weights,
                scene_class_weights=scene_class_weights,
                pose_pos_weights=pose_pos_weights,
                ref_pos_weights=ref_pos_weights,
            )

            if is_train:
                assert optimizer is not None
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
                if batch_size < 2 and not freeze_bn_stats:
                    model.train(True)

            for key, value in components.items():
                totals[key] += value * batch_size
            sample_count += batch_size

    if device.type == "mps":
        torch.mps.empty_cache()

    if sample_count == 0:
        raise RuntimeError("No batches processed in epoch (check dataset size and batch_size)")

    return {key: val / sample_count for key, val in totals.items()}


def train_model(config: TrainConfig, loss_weights: LossWeights = LossWeights()) -> TrainSummary:
    """Run full training with early stopping and save best checkpoint to `checkpoint_dir/best_director.pt`."""
    ensure_ssl_certs()
    set_seed(config.seed)
    logger = ElapsedLogger("tigris.train")

    device = resolve_device(config.device)
    train_records, val_records = _load_training_splits(config.data_dir, logger)
    reg_scales_np = compute_regression_loss_scales(train_records)
    reg_scales = torch.tensor(reg_scales_np, dtype=torch.float32, device=device).view(1, 6)
    sample_weights = build_sample_weights(train_records, config)
    scene_weights_np = compute_scene_class_weights(train_records, sample_weights=sample_weights)
    pose_pos_weights_np = compute_pose_pos_weights(train_records)
    ref_pos_weights_np = compute_ref_pos_weights(train_records)
    scene_class_weights = torch.tensor(scene_weights_np, dtype=torch.float32, device=device)
    pose_pos_weights = torch.tensor(pose_pos_weights_np, dtype=torch.float32, device=device)
    ref_pos_weights = torch.tensor(ref_pos_weights_np, dtype=torch.float32, device=device)

    train_dataset = DirectorDataset(train_records, data_dir=config.data_dir)
    val_dataset = DirectorDataset(val_records, data_dir=config.data_dir)

    effective_batch_size = max(1, min(int(config.batch_size), len(train_dataset)))
    freeze_bn_stats = len(train_dataset) < 16 or effective_batch_size < 2
    drop_last_train = (
        not freeze_bn_stats
        and len(train_dataset) > effective_batch_size
        and (len(train_dataset) % effective_batch_size == 1)
    )
    sampler: WeightedRandomSampler | None = None
    if sample_weights and (max(sample_weights) - min(sample_weights) > 1e-6):
        gen = torch.Generator()
        gen.manual_seed(config.seed)
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
            generator=gen,
        )

    use_persistent = config.num_workers > 0
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=drop_last_train,
        num_workers=config.num_workers,
        persistent_workers=use_persistent,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(1, min(int(config.batch_size), len(val_dataset))),
        shuffle=False,
        drop_last=False,
        num_workers=config.num_workers,
        persistent_workers=use_persistent,
        pin_memory=pin_memory,
    )

    warmstart_source = resolve_warmstart_source(config)
    if warmstart_source is not None:
        model, _ = load_warmstart_weights(warmstart_source, default_backbone=config.backbone)
        model = model.to(device)
        logger.info("Warm-started TigrisDirectorNet weights from %s", warmstart_source)
    else:
        model = TigrisDirectorNet(
            backbone_name=config.backbone,
            pretrained=config.pretrained,
        ).to(device)

    backbone_param_ids = {id(param) for param in model.backbone.parameters()}
    skip_param_ids = {id(param) for param in model.telemetry_delta_skip.parameters()}
    excluded_ids = backbone_param_ids | skip_param_ids
    backbone_params = [param for param in model.backbone.parameters() if param.requires_grad]
    skip_params = [param for param in model.telemetry_delta_skip.parameters() if param.requires_grad]
    non_backbone_params = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in excluded_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.lr * 0.04, "weight_decay": 2e-2},
            {"params": non_backbone_params, "lr": config.lr, "weight_decay": 2e-3},
            {"params": skip_params, "lr": config.lr * 3.0, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.epochs),
        eta_min=config.lr * 0.01,
    )

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.checkpoint_dir / BEST_CHECKPOINT_FILENAME

    logger.info(
        "Starting training on %s | train=%d val=%d epochs=%d batch_size=%d freeze_bn=%s",
        device.type,
        len(train_dataset),
        len(val_dataset),
        config.epochs,
        effective_batch_size,
        freeze_bn_stats,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        freeze_bb_now = epoch <= int(config.freeze_backbone_epochs)
        for p in model.backbone.parameters():
            p.requires_grad_(not freeze_bb_now)

        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            reg_scales=reg_scales,
            weights=loss_weights,
            optimizer=optimizer,
            grad_clip=config.grad_clip,
            freeze_bn_stats=freeze_bn_stats or freeze_bb_now,
            scene_class_weights=scene_class_weights,
            pose_pos_weights=pose_pos_weights,
            ref_pos_weights=ref_pos_weights,
        )
        val_metrics = _run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            reg_scales=reg_scales,
            weights=loss_weights,
            optimizer=None,
            scene_class_weights=scene_class_weights,
            pose_pos_weights=pose_pos_weights,
            ref_pos_weights=ref_pos_weights,
        )
        scheduler.step()

        lr_now = float(optimizer.param_groups[1]["lr"])
        epoch_record = {
            "epoch": float(epoch),
            "lr": lr_now,
            "train_loss": train_metrics["total"],
            "val_loss": val_metrics["total"],
            "val_scene_loss": val_metrics["scene"],
            "val_scale_loss": val_metrics["shot_scale"],
            "val_pose_loss": val_metrics["pose"],
            "val_filter_loss": val_metrics["filter"],
            "val_reg_loss": val_metrics["camera_reg"],
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %02d/%02d | lr=%.2e | train_loss=%.4f | val_loss=%.4f "
            "(scene=%.3f scale=%.3f pose=%.3f reg=%.3f mref=%.3f)",
            epoch,
            config.epochs,
            lr_now,
            train_metrics["total"],
            val_metrics["total"],
            val_metrics["scene"],
            val_metrics["shot_scale"],
            val_metrics["pose"],
            val_metrics["camera_reg"],
            val_metrics["metric_ref"],
        )

        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": best_state_dict,
                    "backbone": model.backbone_name,
                    "epoch": best_epoch,
                    "val_loss": float(best_val_loss),
                    "reg_scales": reg_scales_np.tolist(),
                    "loss_weights": asdict(loss_weights),
                    "history": history,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if config.patience > 0 and epochs_without_improvement >= config.patience:
                logger.info(
                    "Early stopping triggered at epoch %d (best epoch=%d, val_loss=%.4f)",
                    epoch,
                    best_epoch,
                    best_val_loss,
                )
                break

    if best_state_dict is None:
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    checkpoint_payload = {
        "model_state_dict": best_state_dict,
        "backbone": model.backbone_name,
        "epoch": best_epoch,
        "val_loss": float(best_val_loss),
        "reg_scales": reg_scales_np.tolist(),
        "loss_weights": asdict(loss_weights),
        "history": history,
    }
    torch.save(checkpoint_payload, checkpoint_path)
    logger.info(
        "Saved best checkpoint to %s (epoch=%d, val_loss=%.4f)",
        checkpoint_path,
        best_epoch,
        best_val_loss,
    )

    return TrainSummary(
        checkpoint_path=checkpoint_path,
        best_epoch=best_epoch,
        best_val_loss=float(best_val_loss),
        epochs_ran=len(history),
        device=device.type,
        history=history,
    )


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--vietnam-open-weight", type=float, default=1.0)
    parser.add_argument("--vnasia-weight", type=float, default=1.0)
    parser.add_argument("--user-local-weight", type=float, default=5.0)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    return TrainConfig(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        backbone=args.backbone,
        pretrained=args.pretrained,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        patience=args.patience,
        vietnam_open_weight=args.vietnam_open_weight,
        vnasia_weight=args.vnasia_weight,
        user_local_weight=args.user_local_weight,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    train_model(config)


if __name__ == "__main__":
    main()
