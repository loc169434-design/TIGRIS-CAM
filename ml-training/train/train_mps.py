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
from models.tigris_director_net import DEFAULT_BACKBONE, TigrisDirectorNet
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
    """Multi-task loss coefficients for TigrisDirectorNet."""

    scene: float = 0.8
    shot_scale: float = 1.0
    pose: float = 4.5
    filter: float = 0.6
    camera_reg: float = 5.0
    heatmap: float = 3.5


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
        "user_local": float(config.user_local_weight),
    }
    weights_out: list[float] = []
    for rec in train_records:
        base_w = weight_by_ds.get(str(rec.get("source_dataset", "")), 1.0)
        if rec.get("is_inpainted") and str(rec.get("source_dataset", "")) != "user_local":
            base_w *= 1.6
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


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    reg_scales: torch.Tensor,
    weights: LossWeights = LossWeights(),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute composite multi-task loss across classification, multi-label pose, and camera regression."""
    scene_loss = F.cross_entropy(
        outputs["scene_logits"],
        batch["scene_index"],
        label_smoothing=0.10,
    )
    scale_loss = F.cross_entropy(outputs["shot_scale_logits"], batch["shot_scale_index"])
    filter_loss = F.cross_entropy(
        outputs["filter_logits"],
        batch["filter_index"],
        label_smoothing=0.10,
    )
    pose_loss = F.binary_cross_entropy_with_logits(outputs["pose_logits"], batch["pose_multi_hot"])

    scaled_pred = outputs["camera_reg"] / reg_scales
    scaled_target = batch["camera_reg_target"] / reg_scales
    pred_angles = scaled_pred[:, :3].contiguous()
    target_angles = scaled_target[:, :3].contiguous()
    pred_anchors = scaled_pred[:, 3:].contiguous()
    target_anchors = scaled_target[:, 3:].contiguous()
    angle_zoom_loss = F.smooth_l1_loss(pred_angles, target_angles, beta=0.02)

    real_mask = batch.get("real_anchor_mask")
    if real_mask is not None and float(real_mask.sum().item()) > 0.5:
        mask_denom = torch.clamp(real_mask.sum(), min=1.0)
        per_sample_anchor = F.smooth_l1_loss(
            pred_anchors,
            target_anchors,
            beta=0.02,
            reduction="none",
        ).mean(dim=1)
        anchor_box_loss = (per_sample_anchor * real_mask).sum() / mask_denom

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
        anchor_box_loss = F.smooth_l1_loss(pred_anchors, target_anchors, beta=0.02)
        if "anchor_heatmap" in outputs and "anchor_heatmap_target" in batch:
            heatmap_loss = F.binary_cross_entropy_with_logits(
                outputs["anchor_heatmap"],
                batch["anchor_heatmap_target"],
            )
        else:
            heatmap_loss = torch.zeros((), device=angle_zoom_loss.device, dtype=angle_zoom_loss.dtype)

    reg_loss = 0.5 * (angle_zoom_loss + anchor_box_loss)

    total_loss = (
        weights.scene * scene_loss
        + weights.shot_scale * scale_loss
        + weights.filter * filter_loss
        + weights.pose * pose_loss
        + weights.camera_reg * reg_loss
        + weights.heatmap * heatmap_loss
    )
    components = {
        "total": float(total_loss.detach().item()),
        "scene": float(scene_loss.detach().item()),
        "shot_scale": float(scale_loss.detach().item()),
        "filter": float(filter_loss.detach().item()),
        "pose": float(pose_loss.detach().item()),
        "camera_reg": float(reg_loss.detach().item()),
        "heatmap": float(heatmap_loss.detach().item()),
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
    for opt_key in ("anchor_heatmap_target", "real_anchor_mask"):
        if opt_key in batch:
            tensor_keys.append(opt_key)
    return {key: batch[key].to(device) for key in tensor_keys}


def _apply_photometric_augmentation(images: torch.Tensor) -> torch.Tensor:
    """Apply per-sample brightness and contrast jitter around 0.5 on [B, 3, H, W] in [0, 1]."""
    batch_size = images.shape[0]
    brightness = torch.empty(
        (batch_size, 1, 1, 1),
        device=images.device,
        dtype=images.dtype,
    ).uniform_(-0.12, 0.12)
    contrast = torch.empty(
        (batch_size, 1, 1, 1),
        device=images.device,
        dtype=images.dtype,
    ).uniform_(0.88, 1.12)
    augmented = (images - 0.5) * contrast + 0.5 + brightness
    return torch.clamp(augmented, 0.0, 1.0)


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
            images = _apply_photometric_augmentation(batch["image"]) if is_train else batch["image"]
            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images, batch["telemetry"])
            loss, components = compute_multitask_loss(outputs, batch, reg_scales, weights)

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

    train_dataset = DirectorDataset(train_records, data_dir=config.data_dir)
    val_dataset = DirectorDataset(val_records, data_dir=config.data_dir)

    effective_batch_size = max(1, min(int(config.batch_size), len(train_dataset)))
    freeze_bn_stats = len(train_dataset) < 16 or effective_batch_size < 2
    drop_last_train = (
        not freeze_bn_stats
        and len(train_dataset) > effective_batch_size
        and (len(train_dataset) % effective_batch_size == 1)
    )

    sample_weights = build_sample_weights(train_records, config)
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
            {"params": backbone_params, "lr": config.lr * 0.15, "weight_decay": 1e-2},
            {"params": non_backbone_params, "lr": config.lr, "weight_decay": 1e-3},
            {"params": skip_params, "lr": config.lr * 5.0, "weight_decay": 0.0},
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
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            reg_scales=reg_scales,
            weights=loss_weights,
            optimizer=optimizer,
            grad_clip=config.grad_clip,
            freeze_bn_stats=freeze_bn_stats,
        )
        val_metrics = _run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            reg_scales=reg_scales,
            weights=loss_weights,
            optimizer=None,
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
            "(scene=%.3f scale=%.3f pose=%.3f reg=%.3f)",
            epoch,
            config.epochs,
            lr_now,
            train_metrics["total"],
            val_metrics["total"],
            val_metrics["scene"],
            val_metrics["shot_scale"],
            val_metrics["pose"],
            val_metrics["camera_reg"],
        )

        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    train_model(config)


if __name__ == "__main__":
    main()
