"""Manifest loading, group leakage verification, train-only scaling, and PyTorch Dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from common.paths import resolve_ml_dir
from models.tigris_director_net import (
    ANCHOR_HEATMAP_DIM,
    FILTER_CLASSES,
    HEATMAP_GRID,
    POSE_CLASSES,
    REF_ANCHOR_CLASSES,
    REF_GEOM_DIM,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
)

DEFAULT_DATA_DIR = resolve_ml_dir("data")
IMAGE_SIZE = (224, 224)
TELEMETRY_DIM = 7
CAMERA_REG_DIM = 6
MIN_REG_LOSS_SCALES = np.array([5.0, 5.0, 0.5, 0.15, 0.15, 0.15], dtype=np.float32)

REQUIRED_RECORD_KEYS: tuple[str, ...] = (
    "sample_id",
    "source_image_id",
    "split",
    "image_rel_path",
    "scene_index",
    "shot_scale_index",
    "subject_group_code",
    "pose_multi_hot",
    "primary_pose_index",
    "filter_index",
    "telemetry",
    "camera_reg_target",
)


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a JSONL manifest file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing = [k for k in REQUIRED_RECORD_KEYS if k not in record]
            if missing:
                raise ValueError(
                    f"Manifest {path} line {line_num} missing required keys: {missing}"
                )
            if len(record["pose_multi_hot"]) != len(POSE_CLASSES):
                raise ValueError(
                    f"Manifest {path} line {line_num} expected {len(POSE_CLASSES)} pose_multi_hot entries"
                )
            if len(record["telemetry"]) != TELEMETRY_DIM:
                raise ValueError(
                    f"Manifest {path} line {line_num} expected {TELEMETRY_DIM} telemetry features"
                )
            if len(record["camera_reg_target"]) != CAMERA_REG_DIM:
                raise ValueError(
                    f"Manifest {path} line {line_num} expected {CAMERA_REG_DIM} camera_reg_target values"
                )
            if not (0 <= int(record["scene_index"]) < len(SCENE_CLASSES)):
                raise ValueError(f"Invalid scene_index on line {line_num}: {record['scene_index']}")
            if not (0 <= int(record["shot_scale_index"]) < len(SHOT_SCALE_CLASSES)):
                raise ValueError(
                    f"Invalid shot_scale_index on line {line_num}: {record['shot_scale_index']}"
                )
            if not (0 <= int(record["filter_index"]) < len(FILTER_CLASSES)):
                raise ValueError(f"Invalid filter_index on line {line_num}: {record['filter_index']}")
            if not (0 <= int(record["primary_pose_index"]) < len(POSE_CLASSES)):
                raise ValueError(
                    f"Invalid primary_pose_index on line {line_num}: {record['primary_pose_index']}"
                )
            records.append(record)

    if not records:
        raise ValueError(f"Manifest file is empty: {path}")
    return records


def assert_no_group_leakage(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
) -> None:
    """Assert `source_image_id` sets across train, val, and test splits are strictly disjoint."""
    train_ids = {str(r["source_image_id"]) for r in train_records}
    val_ids = {str(r["source_image_id"]) for r in val_records}
    test_ids = {str(r["source_image_id"]) for r in test_records}

    overlaps: list[str] = []
    for name_a, ids_a, name_b, ids_b in (
        ("train", train_ids, "val", val_ids),
        ("train", train_ids, "test", test_ids),
        ("val", val_ids, "test", test_ids),
    ):
        shared = sorted(ids_a & ids_b)
        if shared:
            preview = ", ".join(shared[:5])
            overlaps.append(
                f"{name_a}<->{name_b} share {len(shared)} source_image_id(s) [{preview}]"
            )

    if overlaps:
        raise ValueError("Group leakage detected across splits: " + "; ".join(overlaps))


def load_splits_manifests(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load train/val/test JSONL manifests from `data_dir/manifests` and assert zero leakage."""
    root = Path(data_dir)
    manifests_dir = root / "manifests"
    train_records = load_manifest(manifests_dir / "train.jsonl")
    val_records = load_manifest(manifests_dir / "val.jsonl")
    test_records = load_manifest(manifests_dir / "test.jsonl")
    assert_no_group_leakage(train_records, val_records, test_records)
    return train_records, val_records, test_records


@dataclass(frozen=True)
class TrainSplitStatistics:
    """Feature and target scaling statistics fit strictly on the `train` split."""

    telemetry_mean: np.ndarray
    telemetry_std: np.ndarray
    camera_reg_mean: np.ndarray
    camera_reg_std: np.ndarray
    reg_loss_scales: np.ndarray

    def build_feature_scaler(self) -> StandardScaler:
        """Create a pre-fit sklearn StandardScaler from train-only telemetry stats."""
        scaler = StandardScaler()
        scaler.mean_ = self.telemetry_mean.astype(np.float64)
        scaler.scale_ = self.telemetry_std.astype(np.float64)
        scaler.var_ = np.square(scaler.scale_)
        scaler.n_features_in_ = int(self.telemetry_mean.shape[0])
        return scaler


def compute_regression_loss_scales(train_records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Compute per-dimension regression scales from `train` split only for balanced SmoothL1Loss."""
    if not train_records:
        raise ValueError("train_records must be non-empty to compute regression scales")
    targets = np.asarray(
        [r["camera_reg_target"] for r in train_records],
        dtype=np.float32,
    )
    std = np.std(targets, axis=0).astype(np.float32)
    return np.maximum(std, MIN_REG_LOSS_SCALES).astype(np.float32)


def fit_train_statistics(train_records: Sequence[dict[str, Any]]) -> TrainSplitStatistics:
    """Fit telemetry and regression statistics strictly on `train_records`."""
    if not train_records:
        raise ValueError("train_records must be non-empty to fit split statistics")
    telemetry = np.asarray([r["telemetry"] for r in train_records], dtype=np.float32)
    camera_reg = np.asarray([r["camera_reg_target"] for r in train_records], dtype=np.float32)

    tel_mean = np.mean(telemetry, axis=0).astype(np.float32)
    tel_std = np.maximum(np.std(telemetry, axis=0), 1e-6).astype(np.float32)
    reg_mean = np.mean(camera_reg, axis=0).astype(np.float32)
    reg_std = np.maximum(np.std(camera_reg, axis=0), 1e-6).astype(np.float32)
    reg_loss_scales = np.maximum(reg_std, MIN_REG_LOSS_SCALES).astype(np.float32)

    return TrainSplitStatistics(
        telemetry_mean=tel_mean,
        telemetry_std=tel_std,
        camera_reg_mean=reg_mean,
        camera_reg_std=reg_std,
        reg_loss_scales=reg_loss_scales,
    )


def decode_rgb_tensor(image_path: Path, image_size: tuple[int, int] = IMAGE_SIZE) -> torch.Tensor:
    """Decode an image file into a `[3, H, W]` float32 RGB tensor in `[0.0, 1.0]`."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if rgb.size != image_size:
            rgb = rgb.resize(image_size, Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw))


def build_gaussian_heatmap_7x7(
    cx: float,
    cy: float,
    sigma_cells: float = 0.85,
) -> torch.Tensor:
    """Create a flattened `[49]` (`7x7`) 2D Gaussian spatial target in `[0, 1]` centered at `(cx, cy)`."""
    gx = float(np.clip(cx, 0.0, 1.0)) * HEATMAP_GRID - 0.5
    gy = float(np.clip(cy, 0.0, 1.0)) * HEATMAP_GRID - 0.5
    inv_2sig2 = 1.0 / (2.0 * sigma_cells * sigma_cells)
    vals = np.empty((HEATMAP_GRID, HEATMAP_GRID), dtype=np.float32)
    for r in range(HEATMAP_GRID):
        dy2 = (r - gy) ** 2
        for c in range(HEATMAP_GRID):
            dx2 = (c - gx) ** 2
            vals[r, c] = np.exp(-(dx2 + dy2) * inv_2sig2)
    peak = float(np.max(vals))
    if peak > 1e-6:
        vals /= peak
    return torch.from_numpy(vals.reshape(ANCHOR_HEATMAP_DIM))


class DirectorDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset reading TigrisDirectorNet manifest rows and decoding RGB tensors."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        data_dir: str | Path = DEFAULT_DATA_DIR,
        image_size: tuple[int, int] = IMAGE_SIZE,
    ) -> None:
        self.records = list(records)
        self.data_dir = Path(data_dir)
        self.image_size = image_size

    def resolve_image_path(self, record: dict[str, Any]) -> Path:
        """Resolve `image_rel_path` relative to `data_dir`."""
        rel_path = Path(record["image_rel_path"])
        candidate = rel_path if rel_path.is_absolute() else self.data_dir / rel_path
        if not candidate.is_file():
            raise FileNotFoundError(f"Sample image not found: {candidate}")
        return candidate

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_tensor = decode_rgb_tensor(self.resolve_image_path(record), self.image_size)
        telemetry = torch.tensor(record["telemetry"], dtype=torch.float32)
        pose_multi_hot = torch.tensor(record["pose_multi_hot"], dtype=torch.float32)
        camera_reg_target = torch.tensor(record["camera_reg_target"], dtype=torch.float32)
        cx_t = float(record["camera_reg_target"][3])
        cy_t = float(record["camera_reg_target"][4])
        heatmap_target = build_gaussian_heatmap_7x7(cx_t, cy_t)

        # Weight 1.0 for real human GT (`is_real_human_gt` / `is_inpainted` / `user_local`),
        # 0.90 for depth/metric-ruler calibrated empty scenes (`body_h_target` present), 0.0 for legacy uncalibrated rows.
        if record.get("is_real_human_gt") or record.get("is_inpainted") or str(record.get("source_dataset")) == "user_local":
            anchor_weight = 1.0
        elif "body_h_target" in record:
            anchor_weight = 0.90
        elif "is_inpainted" in record:
            anchor_weight = 0.0
        else:
            anchor_weight = 1.0

        affordance_index = int(record.get("affordance_index", -1))
        has_affordance = 0 <= affordance_index < 8
        contact_raw = record.get("contact_xy_target")
        foot_y_fallback = min(0.985, cy_t + 0.5 * float(record["camera_reg_target"][5]))
        if isinstance(contact_raw, (list, tuple)) and len(contact_raw) == 2:
            contact_xy_t = torch.tensor([float(contact_raw[0]), float(contact_raw[1])], dtype=torch.float32)
            contact_mask = anchor_weight if anchor_weight > 0.0 else 0.5
        else:
            contact_xy_t = torch.tensor([cx_t, foot_y_fallback], dtype=torch.float32)
            contact_mask = 0.0

        ref_mh_raw = record.get("ref_anchor_multi_hot")
        if isinstance(ref_mh_raw, (list, tuple)) and len(ref_mh_raw) == len(REF_ANCHOR_CLASSES):
            ref_multi_hot_t = torch.tensor([float(v) for v in ref_mh_raw], dtype=torch.float32)
            has_ref_labels = 1.0
        else:
            ref_multi_hot_t = torch.zeros(len(REF_ANCHOR_CLASSES), dtype=torch.float32)
            has_ref_labels = 0.0

        ref_geom_raw = record.get("metric_ref_target")
        h_t = float(record["camera_reg_target"][5])
        h_norm_default = float(np.clip((h_t - 0.15) / 0.80, 0.0, 1.0))
        if isinstance(ref_geom_raw, (list, tuple)) and len(ref_geom_raw) == REF_GEOM_DIM:
            # Note: ref_geom_raw[3] in manifest is raw human height in [0.15, 0.95] -> normalize to [0, 1] for sigmoid target!
            r_h_norm = float(np.clip((float(ref_geom_raw[3]) - 0.15) / 0.80, 0.0, 1.0))
            metric_ref_geom_t = torch.tensor(
                [
                    float(ref_geom_raw[0]),
                    float(ref_geom_raw[1]),
                    float(ref_geom_raw[2]),
                    r_h_norm,
                    float(ref_geom_raw[4]),
                    float(ref_geom_raw[5]),
                ],
                dtype=torch.float32,
            )
            has_metric_ref = float(record.get("has_metric_ref", 0.0))
        else:
            metric_ref_geom_t = torch.tensor(
                [cx_t, foot_y_fallback, 0.0, h_norm_default, 0.55, 0.25],
                dtype=torch.float32,
            )
            has_metric_ref = 0.0

        return {
            "sample_id": str(record["sample_id"]),
            "image": image_tensor,
            "telemetry": telemetry,
            "scene_index": torch.tensor(int(record["scene_index"]), dtype=torch.long),
            "shot_scale_index": torch.tensor(int(record["shot_scale_index"]), dtype=torch.long),
            "pose_multi_hot": pose_multi_hot,
            "primary_pose_index": torch.tensor(int(record["primary_pose_index"]), dtype=torch.long),
            "filter_index": torch.tensor(int(record["filter_index"]), dtype=torch.long),
            "camera_reg_target": camera_reg_target,
            "anchor_heatmap_target": heatmap_target,
            "real_anchor_mask": torch.tensor(anchor_weight, dtype=torch.float32),
            "affordance_index": torch.tensor(affordance_index if has_affordance else 0, dtype=torch.long),
            "affordance_mask": torch.tensor(1.0 if has_affordance else 0.0, dtype=torch.float32),
            "contact_xy_target": contact_xy_t,
            "contact_mask": torch.tensor(contact_mask, dtype=torch.float32),
            "ref_anchor_multi_hot": ref_multi_hot_t,
            "has_ref_labels": torch.tensor(has_ref_labels, dtype=torch.float32),
            "metric_ref_geom_target": metric_ref_geom_t,
            "has_metric_ref": torch.tensor(has_metric_ref, dtype=torch.float32),
        }
