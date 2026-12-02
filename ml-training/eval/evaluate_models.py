"""Evaluate Naive, Linear Probe, and TigrisDirectorNet with 1000-bootstrap 95% CIs, slices, and plots."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from common.timing import ElapsedLogger
from models.tigris_director_net import (
    DEFAULT_BACKBONE,
    POSE_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
    TigrisDirectorNet,
)
from train.baselines import LinearProbeBaseline, NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, DirectorDataset, load_splits_manifests
from train.train_mps import BEST_CHECKPOINT_FILENAME, DEFAULT_CHECKPOINT_DIR, resolve_device

DEFAULT_ARTIFACTS_DIR = Path("/Users/loc.nguyen2/AndroidStudioProjects/TIGRISCAM/ml-training/artifacts")
DEFAULT_BOOTSTRAP_ITERS = 1000
SUBJECT_GROUP_NAMES: tuple[str, ...] = ("HER", "HIM", "DUO", "CREW")


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for model benchmarking and artifact generation."""

    data_dir: Path = DEFAULT_DATA_DIR
    checkpoint: Path = DEFAULT_CHECKPOINT_DIR / BEST_CHECKPOINT_FILENAME
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    pretrained_linear_probe: bool = True
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS
    batch_size: int = 64
    device: str = "auto"
    seed: int = 42


def _macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    f1s: list[float] = []
    for cls_idx in range(3):
        tp = float(cm[cls_idx, cls_idx])
        fp = float(cm[:, cls_idx].sum() - tp)
        fn = float(cm[cls_idx, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(sum(f1s) / 3.0)


def _bootstrap_scalar_metric(
    values: np.ndarray,
    boot_indices: np.ndarray,
) -> dict[str, float]:
    point = float(np.mean(values))
    boot_means = np.mean(values[boot_indices], axis=1)
    return {
        "point_estimate": point,
        "bootstrap_mean": float(np.mean(boot_means)),
        "ci_95_low": float(np.percentile(boot_means, 2.5)),
        "ci_95_high": float(np.percentile(boot_means, 97.5)),
    }


def _extract_ground_truth(records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    roll_deg = np.array(
        [
            float(
                r["applied_roll_deg"]
                if "applied_roll_deg" in r
                else np.degrees(np.arctan2(r["telemetry"][2], r["telemetry"][3]))
            )
            for r in records
        ],
        dtype=np.float32,
    )
    return {
        "scene_index": np.asarray([int(r["scene_index"]) for r in records], dtype=np.int64),
        "shot_scale_index": np.asarray([int(r["shot_scale_index"]) for r in records], dtype=np.int64),
        "subject_group_code": np.asarray(
            [int(r["subject_group_code"]) for r in records], dtype=np.int64
        ),
        "primary_pose_index": np.asarray(
            [int(r["primary_pose_index"]) for r in records], dtype=np.int64
        ),
        "pose_multi_hot": np.asarray([r["pose_multi_hot"] for r in records], dtype=np.float32),
        "filter_index": np.asarray([int(r["filter_index"]) for r in records], dtype=np.int64),
        "camera_reg_target": np.asarray([r["camera_reg_target"] for r in records], dtype=np.float32),
        "roll_deg": roll_deg,
    }


def compute_metrics_with_bootstrap(
    gt: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and 1,000-iteration bootstrap 95% CIs on test predictions."""
    n_samples = len(gt["scene_index"])
    if n_samples == 0:
        raise ValueError("Cannot compute metrics on an empty test set")

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_samples, size=(n_bootstrap, n_samples))

    scene_pred = np.argmax(preds["scene_logits"], axis=1)
    scale_pred = np.argmax(preds["shot_scale_logits"], axis=1)
    filter_pred = np.argmax(preds["filter_logits"], axis=1)
    pose_top3 = np.argsort(preds["pose_logits"], axis=1)[:, -3:]
    reg_pred = preds["camera_reg"]
    reg_true = gt["camera_reg_target"]

    scene_hits = (scene_pred == gt["scene_index"]).astype(np.float64)
    filter_hits = (filter_pred == gt["filter_index"]).astype(np.float64)

    primary_pose = gt["primary_pose_index"]
    pose_multi_hot = gt["pose_multi_hot"]
    pose_top3_hits = np.array(
        [1.0 if primary_pose[i] in pose_top3[i] else 0.0 for i in range(n_samples)],
        dtype=np.float64,
    )
    pose_multilabel_hits = np.array(
        [1.0 if np.any(pose_multi_hot[i, pose_top3[i]] > 0.5) else 0.0 for i in range(n_samples)],
        dtype=np.float64,
    )

    pitch_err = np.abs(reg_pred[:, 0] - reg_true[:, 0]).astype(np.float64)
    roll_err = np.abs(reg_pred[:, 1] - reg_true[:, 1]).astype(np.float64)
    zoom_err = np.abs(reg_pred[:, 2] - reg_true[:, 2]).astype(np.float64)
    anchor_err = np.mean(np.abs(reg_pred[:, 3:6] - reg_true[:, 3:6]), axis=1).astype(np.float64)

    scale_true = gt["shot_scale_index"]
    scale_f1_point = float(
        f1_score(scale_true, scale_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    )
    scale_f1_boot = np.array(
        [_macro_f1_3class(scale_true[idx], scale_pred[idx]) for idx in boot_indices],
        dtype=np.float64,
    )

    return {
        "pose_top3_accuracy": _bootstrap_scalar_metric(pose_top3_hits, boot_indices),
        "pose_multilabel_top3_accuracy": _bootstrap_scalar_metric(
            pose_multilabel_hits, boot_indices
        ),
        "shot_scale_macro_f1": {
            "point_estimate": scale_f1_point,
            "bootstrap_mean": float(np.mean(scale_f1_boot)),
            "ci_95_low": float(np.percentile(scale_f1_boot, 2.5)),
            "ci_95_high": float(np.percentile(scale_f1_boot, 97.5)),
        },
        "scene_top1_accuracy": _bootstrap_scalar_metric(scene_hits, boot_indices),
        "filter_top1_accuracy": _bootstrap_scalar_metric(filter_hits, boot_indices),
        "angle_pitch_mae_deg": _bootstrap_scalar_metric(pitch_err, boot_indices),
        "angle_roll_mae_deg": _bootstrap_scalar_metric(roll_err, boot_indices),
        "zoom_mae_log2": _bootstrap_scalar_metric(zoom_err, boot_indices),
        "anchor_mae": _bootstrap_scalar_metric(anchor_err, boot_indices),
    }


def _compute_slice_summary(
    gt: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
    mask: np.ndarray,
) -> dict[str, Any]:
    count = int(np.sum(mask))
    if count == 0:
        return {
            "count": 0,
            "pose_top3_accuracy": None,
            "shot_scale_macro_f1": None,
            "scene_top1_accuracy": None,
            "angle_pitch_mae_deg": None,
            "angle_roll_mae_deg": None,
            "zoom_mae_log2": None,
            "anchor_mae": None,
        }

    scene_pred = np.argmax(preds["scene_logits"][mask], axis=1)
    scale_pred = np.argmax(preds["shot_scale_logits"][mask], axis=1)
    pose_top3 = np.argsort(preds["pose_logits"][mask], axis=1)[:, -3:]
    reg_pred = preds["camera_reg"][mask]
    reg_true = gt["camera_reg_target"][mask]

    primary_pose = gt["primary_pose_index"][mask]
    pose_top3_acc = float(
        np.mean([1.0 if primary_pose[i] in pose_top3[i] else 0.0 for i in range(count)])
    )
    scale_true = gt["shot_scale_index"][mask]
    present_labels = sorted(set(scale_true.tolist()) | set(scale_pred.tolist()))
    scale_f1 = float(
        f1_score(
            scale_true,
            scale_pred,
            labels=present_labels,
            average="macro",
            zero_division=0,
        )
    )
    return {
        "count": count,
        "pose_top3_accuracy": pose_top3_acc,
        "shot_scale_macro_f1": scale_f1,
        "scene_top1_accuracy": float(np.mean(scene_pred == gt["scene_index"][mask])),
        "angle_pitch_mae_deg": float(np.mean(np.abs(reg_pred[:, 0] - reg_true[:, 0]))),
        "angle_roll_mae_deg": float(np.mean(np.abs(reg_pred[:, 1] - reg_true[:, 1]))),
        "zoom_mae_log2": float(np.mean(np.abs(reg_pred[:, 2] - reg_true[:, 2]))),
        "anchor_mae": float(np.mean(np.abs(reg_pred[:, 3:6] - reg_true[:, 3:6]))),
    }


def compute_slice_analysis(
    gt: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute performance slices across shot_scale, roll tilt, and subject_group."""
    shot_scale_slices = {
        name: _compute_slice_summary(gt, preds, gt["shot_scale_index"] == idx)
        for idx, name in enumerate(SHOT_SCALE_CLASSES)
    }

    abs_roll = np.abs(gt["roll_deg"])
    roll_slices = {
        "level_abs_roll_le_5": _compute_slice_summary(gt, preds, abs_roll <= 5.0),
        "tilted_abs_roll_gt_8": _compute_slice_summary(gt, preds, abs_roll > 8.0),
    }

    subject_slices = {
        name: _compute_slice_summary(gt, preds, gt["subject_group_code"] == idx)
        for idx, name in enumerate(SUBJECT_GROUP_NAMES)
    }

    return {
        "shot_scale": shot_scale_slices,
        "roll_tilt": roll_slices,
        "subject_group": subject_slices,
    }


def predict_director_net(
    checkpoint_path: Path,
    test_records: Sequence[dict[str, Any]],
    data_dir: Path,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Load trained TigrisDirectorNet from checkpoint and run inference on `test_records`."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        backbone = str(ckpt.get("backbone", DEFAULT_BACKBONE))
        state_dict = ckpt["model_state_dict"]
    else:
        backbone = DEFAULT_BACKBONE
        state_dict = ckpt

    target_device = device if device is not None else torch.device("cpu")
    model = TigrisDirectorNet(backbone_name=backbone, pretrained=False)
    model.load_state_dict(state_dict)
    model = model.to(target_device).eval()

    dataset = DirectorDataset(test_records, data_dir=data_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    buckets: dict[str, list[np.ndarray]] = {
        "scene_logits": [],
        "shot_scale_logits": [],
        "pose_logits": [],
        "filter_logits": [],
        "camera_reg": [],
    }
    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["image"].to(target_device), batch["telemetry"].to(target_device))
            for key, tensor in outputs.items():
                buckets[key].append(tensor.detach().cpu().numpy())

    return {key: np.concatenate(chunks, axis=0) for key, chunks in buckets.items()}


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    title: str,
    output_path: Path,
    figsize: tuple[float, float],
) -> None:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Proportion")

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Ground Truth",
        xlabel="Predicted",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=7)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_angle_residuals(
    gt: dict[str, np.ndarray],
    all_preds: dict[str, dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    reg_true = gt["camera_reg_target"]
    net_reg = all_preds["tigris_director_net"]["camera_reg"]

    pitch_res = net_reg[:, 0] - reg_true[:, 0]
    roll_res = net_reg[:, 1] - reg_true[:, 1]
    zoom_res = net_reg[:, 2] - reg_true[:, 2]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, residuals, title, unit in (
        (axes[0, 0], pitch_res, "Delta Pitch Residuals (Pred - GT)", "deg"),
        (axes[0, 1], roll_res, "Delta Roll Residuals (Pred - GT)", "deg"),
        (axes[1, 0], zoom_res, "Delta Zoom Residuals (Pred - GT)", "log2"),
    ):
        mae = float(np.mean(np.abs(residuals)))
        ax.hist(residuals, bins=min(25, max(8, len(residuals) // 3)), color="#2E7D9B", alpha=0.85, edgecolor="white")
        ax.axvline(0.0, color="#D95F02", linestyle="--", linewidth=1.4, label="Zero Error")
        ax.set_title(f"{title}\nMAE = {mae:.3f} {unit}")
        ax.set_xlabel(f"Residual ({unit})")
        ax.set_ylabel("Samples")
        ax.legend(fontsize=8)

    ax_bar = axes[1, 1]
    model_keys = ("naive", "linear_probe", "tigris_director_net")
    model_labels = ("Naive", "Linear Probe", "TigrisDirectorNet")
    metric_names = ("Pitch MAE (deg)", "Roll MAE (deg)", "Zoom MAE (x10 log2)", "Anchor MAE (x10)")

    x = np.arange(len(metric_names))
    width = 0.25
    colors = ("#999999", "#E69F00", "#0072B2")
    for idx, (m_key, m_label, color) in enumerate(zip(model_keys, model_labels, colors)):
        pred_reg = all_preds[m_key]["camera_reg"]
        vals = [
            float(np.mean(np.abs(pred_reg[:, 0] - reg_true[:, 0]))),
            float(np.mean(np.abs(pred_reg[:, 1] - reg_true[:, 1]))),
            float(np.mean(np.abs(pred_reg[:, 2] - reg_true[:, 2])) * 10.0),
            float(np.mean(np.abs(pred_reg[:, 3:6] - reg_true[:, 3:6])) * 10.0),
        ]
        ax_bar.bar(x + (idx - 1) * width, vals, width=width, label=m_label, color=color)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_names, rotation=15, ha="right", fontsize=8)
    ax_bar.set_ylabel("Error Magnitude")
    ax_bar.set_title("Regression MAE Comparison Across Models")
    ax_bar.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _select_showcase_indices(records: Sequence[dict[str, Any]], n_panels: int = 12) -> list[int]:
    """Select up to 12 diverse test indices across shot scales and subject groups."""
    total = len(records)
    if total == 0:
        return []
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, rec in enumerate(records):
        key = (int(rec["shot_scale_index"]), int(rec["subject_group_code"]))
        buckets.setdefault(key, []).append(idx)

    selected: list[int] = []
    bucket_keys = sorted(buckets.keys())
    cursor = 0
    while len(selected) < min(n_panels, total):
        progressed = False
        for key in bucket_keys:
            if cursor < len(buckets[key]):
                selected.append(buckets[key][cursor])
                progressed = True
                if len(selected) == min(n_panels, total):
                    break
        if not progressed:
            break
        cursor += 1

    while len(selected) < n_panels:
        selected.append(selected[len(selected) % len(selected)])
    return selected


def _draw_anchor_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    h: float,
    img_w: int,
    img_h: int,
    color: str,
    linestyle: str,
    label: str,
) -> None:
    box_h = max(0.05, min(1.0, float(h))) * img_h
    box_w = box_h * 0.55
    x0 = float(cx) * img_w - box_w / 2.0
    y0 = float(cy) * img_h - box_h / 2.0
    rect = patches.Rectangle(
        (x0, y0),
        box_w,
        box_h,
        linewidth=1.8,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
        label=label,
    )
    ax.add_patch(rect)
    ax.plot(float(cx) * img_w, float(cy) * img_h, marker="o", markersize=3.5, color=color)


def _plot_test_predictions_showcase(
    records: Sequence[dict[str, Any]],
    preds: dict[str, np.ndarray],
    data_dir: Path,
    output_path: Path,
) -> None:
    indices = _select_showcase_indices(records, n_panels=12)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))

    for panel_idx, ax in enumerate(axes.flat):
        rec_idx = indices[panel_idx]
        rec = records[rec_idx]
        rel_path = Path(rec["image_rel_path"])
        img_path = rel_path if rel_path.is_absolute() else data_dir / rel_path
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            img_arr = np.asarray(rgb)

        ax.imshow(img_arr)
        gt_reg = rec["camera_reg_target"]
        pred_reg = preds["camera_reg"][rec_idx]

        _draw_anchor_box(ax, gt_reg[3], gt_reg[4], gt_reg[5], 224, 224, "#00FF7F", "--", "GT")
        _draw_anchor_box(ax, pred_reg[3], pred_reg[4], pred_reg[5], 224, 224, "#FFD700", "-", "Pred")

        gt_pose = POSE_CLASSES[int(rec["primary_pose_index"])]
        pred_pose = POSE_CLASSES[int(np.argmax(preds["pose_logits"][rec_idx]))]
        ax.set_title(
            f"GT: {gt_pose}\nPred: {pred_pose}\n"
            f"dP:{gt_reg[0]:+.1f}/{pred_reg[0]:+.1f}° "
            f"dR:{gt_reg[1]:+.1f}/{pred_reg[1]:+.1f}° "
            f"dZ:{gt_reg[2]:+.2f}/{pred_reg[2]:+.2f}",
            fontsize=7.5,
        )
        ax.axis("off")

    legend_handles = [
        patches.Patch(edgecolor="#00FF7F", facecolor="none", linestyle="--", linewidth=1.8, label="GT Anchor"),
        patches.Patch(edgecolor="#FFD700", facecolor="none", linestyle="-", linewidth=1.8, label="Pred Anchor"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=True, fontsize=10)
    fig.suptitle("TigrisDirectorNet Test Predictions Showcase (12-Panel)", fontsize=13, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=150, format="jpeg")
    plt.close(fig)


def evaluate_all(config: EvalConfig) -> dict[str, Any]:
    """Run full benchmark on test split across Naive, Linear Probe, and TigrisDirectorNet."""
    logger = ElapsedLogger("tigris.eval")
    train_records, val_records, test_records = load_splits_manifests(config.data_dir)
    gt_test = _extract_ground_truth(test_records)

    device = resolve_device(config.device)
    logger.info(
        "Evaluating Naive, LinearProbe, and TigrisDirectorNet on test=%d samples (bootstrap=%d, device=%s)",
        len(test_records),
        config.n_bootstrap,
        device.type,
    )

    naive = NaiveBaseline().fit(train_records)
    naive_preds = naive.predict(test_records)

    linear_probe = LinearProbeBaseline(
        pretrained=config.pretrained_linear_probe,
        batch_size=min(config.batch_size, max(1, len(train_records))),
        device=device,
        seed=config.seed,
    ).fit(train_records, data_dir=config.data_dir)
    linear_preds = linear_probe.predict(test_records, data_dir=config.data_dir)

    director_preds = predict_director_net(
        checkpoint_path=config.checkpoint,
        test_records=test_records,
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        device=device,
    )

    all_preds = {
        "naive": naive_preds,
        "linear_probe": linear_preds,
        "tigris_director_net": director_preds,
    }

    models_report = {
        model_name: compute_metrics_with_bootstrap(
            gt=gt_test,
            preds=preds,
            n_bootstrap=config.n_bootstrap,
            seed=config.seed,
        )
        for model_name, preds in all_preds.items()
    }
    slices_report = {
        model_name: compute_slice_analysis(gt=gt_test, preds=preds)
        for model_name, preds in all_preds.items()
    }

    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    confusion_scene_path = config.artifacts_dir / "confusion_scene.png"
    confusion_scale_path = config.artifacts_dir / "confusion_scale.png"
    angle_residuals_path = config.artifacts_dir / "angle_residuals.png"
    showcase_path = config.artifacts_dir / "test_predictions_showcase.jpg"
    report_path = config.artifacts_dir / "final_benchmark_report.json"

    _plot_confusion_matrix(
        y_true=gt_test["scene_index"],
        y_pred=np.argmax(director_preds["scene_logits"], axis=1),
        class_names=SCENE_CLASSES,
        title="TigrisDirectorNet Scene Confusion Matrix (Test)",
        output_path=confusion_scene_path,
        figsize=(10, 8.5),
    )
    _plot_confusion_matrix(
        y_true=gt_test["shot_scale_index"],
        y_pred=np.argmax(director_preds["shot_scale_logits"], axis=1),
        class_names=SHOT_SCALE_CLASSES,
        title="TigrisDirectorNet Shot-Scale Confusion Matrix (Test)",
        output_path=confusion_scale_path,
        figsize=(6.5, 5.5),
    )
    _plot_angle_residuals(gt=gt_test, all_preds=all_preds, output_path=angle_residuals_path)
    _plot_test_predictions_showcase(
        records=test_records,
        preds=director_preds,
        data_dir=config.data_dir,
        output_path=showcase_path,
    )

    report: dict[str, Any] = {
        "dataset_summary": {
            "train_count": len(train_records),
            "val_count": len(val_records),
            "test_count": len(test_records),
            "zero_group_leakage": True,
        },
        "bootstrap_iterations": int(config.n_bootstrap),
        "checkpoint_path": str(config.checkpoint),
        "models": models_report,
        "slices": slices_report,
        "artifacts": {
            "confusion_scene": str(confusion_scene_path),
            "confusion_scale": str(confusion_scale_path),
            "angle_residuals": str(angle_residuals_path),
            "test_predictions_showcase": str(showcase_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    net_metrics = models_report["tigris_director_net"]
    logger.info(
        "Evaluation complete -> Pose@3=%.3f [%.3f, %.3f] | ScaleF1=%.3f | Scene@1=%.3f | "
        "PitchMAE=%.2f° | RollMAE=%.2f° | Report=%s",
        net_metrics["pose_top3_accuracy"]["point_estimate"],
        net_metrics["pose_top3_accuracy"]["ci_95_low"],
        net_metrics["pose_top3_accuracy"]["ci_95_high"],
        net_metrics["shot_scale_macro_f1"]["point_estimate"],
        net_metrics["scene_top1_accuracy"]["point_estimate"],
        net_metrics["angle_pitch_mae_deg"]["point_estimate"],
        net_metrics["angle_roll_mae_deg"]["point_estimate"],
        report_path,
    )
    return report


def parse_args(argv: list[str] | None = None) -> EvalConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR / BEST_CHECKPOINT_FILENAME,
    )
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument(
        "--pretrained-linear-probe",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    return EvalConfig(
        data_dir=args.data_dir,
        checkpoint=args.checkpoint,
        artifacts_dir=args.artifacts_dir,
        pretrained_linear_probe=args.pretrained_linear_probe,
        n_bootstrap=args.n_bootstrap,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    evaluate_all(config)


if __name__ == "__main__":
    main()
