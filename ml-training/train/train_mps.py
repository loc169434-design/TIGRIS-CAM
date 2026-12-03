"""MPS/CPU multi-task training loop for TigrisDirectorNet."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from common.timing import ElapsedLogger, ensure_ssl_certs
from models.tigris_director_net import DEFAULT_BACKBONE, TigrisDirectorNet
from train.dataset import (
    DEFAULT_DATA_DIR,
    DirectorDataset,
    compute_regression_loss_scales,
    load_splits_manifests,
)

DEFAULT_CHECKPOINT_DIR = Path("/Users/loc.nguyen2/AndroidStudioProjects/TIGRISCAM/ml-training/checkpoints")
BEST_CHECKPOINT_FILENAME = "best_director.pt"


@dataclass(frozen=True)
class LossWeights:
    """Multi-task loss coefficients for TigrisDirectorNet."""

    scene: float = 0.8
    shot_scale: float = 1.0
    pose: float = 4.5
    filter: float = 0.6
    camera_reg: float = 5.0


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
    user_local_weight: float = 1.0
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
    """Select MPS when available (unless overridden), otherwise CPU."""
    if requested == "auto":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested device 'mps' is not available on this machine")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    """Set deterministic seeds across random, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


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
    reg_loss = F.smooth_l1_loss(scaled_pred, scaled_target, beta=0.02)

    total_loss = (
        weights.scene * scene_loss
        + weights.shot_scale * scale_loss
        + weights.filter * filter_loss
        + weights.pose * pose_loss
        + weights.camera_reg * reg_loss
    )
    components = {
        "total": float(total_loss.detach().item()),
        "scene": float(scene_loss.detach().item()),
        "shot_scale": float(scale_loss.detach().item()),
        "filter": float(filter_loss.detach().item()),
        "pose": float(pose_loss.detach().item()),
        "camera_reg": float(reg_loss.detach().item()),
    }
    return total_loss, components


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    tensor_keys = (
        "image",
        "telemetry",
        "scene_index",
        "shot_scale_index",
        "pose_multi_hot",
        "filter_index",
        "camera_reg_target",
    )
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


def _run_epoch(
    model: TigrisDirectorNet,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    reg_scales: torch.Tensor,
    weights: LossWeights,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    totals = {"total": 0.0, "scene": 0.0, "shot_scale": 0.0, "filter": 0.0, "pose": 0.0, "camera_reg": 0.0}
    sample_count = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for raw_batch in loader:
            batch_size = int(raw_batch["image"].shape[0])
            if is_train and batch_size < 2:
                # BatchNorm2d requires batch size >= 2 in train mode.
                continue

            batch = _move_batch_to_device(raw_batch, device)
            images = _apply_photometric_augmentation(batch["image"]) if is_train else batch["image"]
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images, batch["telemetry"])
            loss, components = compute_multitask_loss(outputs, batch, reg_scales, weights)

            if is_train:
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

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
    train_records, val_records, _ = load_splits_manifests(config.data_dir)
    reg_scales_np = compute_regression_loss_scales(train_records)
    reg_scales = torch.tensor(reg_scales_np, dtype=torch.float32, device=device).view(1, 6)

    train_dataset = DirectorDataset(train_records, data_dir=config.data_dir)
    val_dataset = DirectorDataset(val_records, data_dir=config.data_dir)

    drop_last_train = len(train_dataset) > config.batch_size and (len(train_dataset) % config.batch_size == 1)
    sampler: WeightedRandomSampler | None = None
    has_custom_weights = any(
        abs(float(w) - 1.0) > 1e-6
        for w in (config.vietnam_open_weight, config.vnasia_weight, config.user_local_weight)
    )
    if has_custom_weights:
        weight_by_ds = {
            "vietnam_open": float(config.vietnam_open_weight),
            "vnasia_commons": float(config.vnasia_weight),
            "user_local": float(config.user_local_weight),
        }
        sample_weights = [
            weight_by_ds.get(str(r.get("source_dataset", "")), 1.0)
            for r in train_records
        ]
        gen = torch.Generator()
        gen.manual_seed(config.seed)
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
            generator=gen,
        )

    use_persistent = config.num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=drop_last_train,
        num_workers=config.num_workers,
        persistent_workers=use_persistent,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=config.num_workers,
        persistent_workers=use_persistent,
        pin_memory=False,
    )

    if config.resume_from is not None:
        if not config.resume_from.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {config.resume_from}")
        ckpt = torch.load(config.resume_from, map_location="cpu", weights_only=True)
        backbone_name = (
            str(ckpt.get("backbone", config.backbone))
            if isinstance(ckpt, dict)
            else config.backbone
        )
        state_dict = (
            ckpt["model_state_dict"]
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt
            else ckpt
        )
        model = TigrisDirectorNet(backbone_name=backbone_name, pretrained=False)
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)
        logger.info("Warm-started TigrisDirectorNet weights from %s", config.resume_from)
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
        "Starting training on %s | train=%d val=%d epochs=%d batch_size=%d pretrained=%s",
        device.type,
        len(train_dataset),
        len(val_dataset),
        config.epochs,
        config.batch_size,
        config.pretrained,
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
        "backbone": config.backbone,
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
    parser.add_argument("--user-local-weight", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, choices=("auto", "mps", "cpu"), default="auto")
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
