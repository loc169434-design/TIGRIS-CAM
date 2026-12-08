"""Naive and frozen-backbone linear probe baselines for TigrisDirectorNet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import timm
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from common.timing import ensure_ssl_certs
from models.tigris_director_net import (
    ANCHOR_HEATMAP_DIM,
    DEFAULT_BACKBONE,
    FILTER_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    POSE_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
)
from train.dataset import DEFAULT_DATA_DIR, DirectorDataset


@dataclass
class _SafeMulticlassProbe:
    """LogisticRegression wrapper that handles missing/single classes cleanly."""

    num_classes: int
    seed: int = 42
    max_iter: int = 1000
    _clf: LogisticRegression | None = None
    _single_class: int | None = None

    def fit(self, features: np.ndarray, targets: np.ndarray) -> _SafeMulticlassProbe:
        unique_classes = np.unique(targets)
        if len(unique_classes) <= 1:
            self._single_class = int(unique_classes[0]) if len(unique_classes) == 1 else 0
            self._clf = None
            return self

        self._single_class = None
        self._clf = LogisticRegression(max_iter=self.max_iter, random_state=self.seed)
        self._clf.fit(features, targets)
        return self

    def predict_logits(self, features: np.ndarray) -> np.ndarray:
        n_samples = features.shape[0]
        logits = np.full((n_samples, self.num_classes), -20.0, dtype=np.float32)
        if self._clf is None:
            cls_idx = 0 if self._single_class is None else self._single_class
            logits[:, cls_idx] = 20.0
            return logits

        probs = np.clip(self._clf.predict_proba(features), 1e-7, 1.0 - 1e-7)
        log_probs = np.log(probs).astype(np.float32)
        for col_idx, cls_id in enumerate(self._clf.classes_):
            logits[:, int(cls_id)] = log_probs[:, col_idx]
        return logits


class NaiveBaseline:
    """Majority-class, train-prior pose ranking, and train-mean regression baseline."""

    def __init__(self) -> None:
        self.majority_scene: int = 0
        self.majority_shot_scale: int = 0
        self.majority_filter: int = 0
        self.pose_prior_logits: np.ndarray = np.zeros(len(POSE_CLASSES), dtype=np.float32)
        self.camera_reg_mean: np.ndarray = np.zeros(6, dtype=np.float32)
        self._is_fit: bool = False

    def fit(self, train_records: Sequence[dict[str, Any]]) -> NaiveBaseline:
        if not train_records:
            raise ValueError("train_records must be non-empty")

        scenes = np.asarray([int(r["scene_index"]) for r in train_records], dtype=np.int64)
        scales = np.asarray([int(r["shot_scale_index"]) for r in train_records], dtype=np.int64)
        filters = np.asarray([int(r["filter_index"]) for r in train_records], dtype=np.int64)
        poses = np.asarray([r["pose_multi_hot"] for r in train_records], dtype=np.float32)
        reg = np.asarray([r["camera_reg_target"] for r in train_records], dtype=np.float32)

        self.majority_scene = int(np.argmax(np.bincount(scenes, minlength=len(SCENE_CLASSES))))
        self.majority_shot_scale = int(
            np.argmax(np.bincount(scales, minlength=len(SHOT_SCALE_CLASSES)))
        )
        self.majority_filter = int(np.argmax(np.bincount(filters, minlength=len(FILTER_CLASSES))))

        # Combine multi-hot frequency with tiny primary_pose tie-breaker so ranking is strict.
        primary_counts = np.bincount(
            np.asarray([int(r["primary_pose_index"]) for r in train_records], dtype=np.int64),
            minlength=len(POSE_CLASSES),
        ).astype(np.float32)
        pose_freq = np.clip(poses.mean(axis=0) + 1e-4 * (primary_counts / len(train_records)), 1e-6, 1.0 - 1e-6)
        self.pose_prior_logits = np.log(pose_freq / (1.0 - pose_freq)).astype(np.float32)
        self.camera_reg_mean = reg.mean(axis=0).astype(np.float32)
        self._is_fit = True
        return self

    def predict(self, records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        if not self._is_fit:
            raise RuntimeError("NaiveBaseline must be fit before calling predict")
        n_samples = len(records)

        scene_logits = np.full((n_samples, len(SCENE_CLASSES)), -10.0, dtype=np.float32)
        scene_logits[:, self.majority_scene] = 10.0

        shot_scale_logits = np.full((n_samples, len(SHOT_SCALE_CLASSES)), -10.0, dtype=np.float32)
        shot_scale_logits[:, self.majority_shot_scale] = 10.0

        filter_logits = np.full((n_samples, len(FILTER_CLASSES)), -10.0, dtype=np.float32)
        filter_logits[:, self.majority_filter] = 10.0

        pose_logits = np.repeat(self.pose_prior_logits[None, :], n_samples, axis=0)
        camera_reg = np.repeat(self.camera_reg_mean[None, :], n_samples, axis=0)

        return {
            "scene_logits": scene_logits,
            "shot_scale_logits": shot_scale_logits,
            "pose_logits": pose_logits,
            "filter_logits": filter_logits,
            "camera_reg": camera_reg,
            "anchor_heatmap": np.full((n_samples, ANCHOR_HEATMAP_DIM), -2.0, dtype=np.float32),
        }


class LinearProbeBaseline:
    """Frozen MobileNetV4-Conv-Small visual features + telemetry with LogisticRegression / Ridge."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = True,
        batch_size: int = 32,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> None:
        self.backbone_name = backbone_name
        self.pretrained = pretrained
        self.batch_size = batch_size
        self.seed = seed

        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.scaler = StandardScaler()
        self.scene_probe = _SafeMulticlassProbe(len(SCENE_CLASSES), seed=seed)
        self.shot_scale_probe = _SafeMulticlassProbe(len(SHOT_SCALE_CLASSES), seed=seed)
        self.filter_probe = _SafeMulticlassProbe(len(FILTER_CLASSES), seed=seed)
        self.pose_probes: list[LogisticRegression | float] = []
        self.reg_model = Ridge(alpha=1.0, random_state=seed)
        self._backbone: torch.nn.Module | None = None
        self._is_fit: bool = False

    def _get_backbone(self) -> torch.nn.Module:
        if self._backbone is None:
            ensure_ssl_certs()
            model = timm.create_model(
                self.backbone_name,
                pretrained=self.pretrained,
                num_classes=0,
            )
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            self._backbone = model.to(self.device)
        return self._backbone

    def extract_features(
        self,
        records: Sequence[dict[str, Any]],
        data_dir: str | Path = DEFAULT_DATA_DIR,
    ) -> np.ndarray:
        """Extract `[N, visual_dim + 7]` frozen backbone + telemetry features."""
        dataset = DirectorDataset(records=records, data_dir=data_dir)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)
        backbone = self._get_backbone()

        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                images = (batch["image"].to(self.device) - mean) / std
                visual = backbone(images).detach().cpu().numpy()
                telemetry = batch["telemetry"].numpy()
                chunks.append(np.concatenate([visual, telemetry], axis=1))
        return np.vstack(chunks).astype(np.float32)

    def fit(
        self,
        train_records: Sequence[dict[str, Any]],
        data_dir: str | Path = DEFAULT_DATA_DIR,
    ) -> LinearProbeBaseline:
        if not train_records:
            raise ValueError("train_records must be non-empty")

        raw_features = np.nan_to_num(
            self.extract_features(train_records, data_dir=data_dir).astype(np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        # Fit StandardScaler strictly on the train split; avoid amplifying near-zero ReLU noise.
        self.scaler.fit(raw_features)
        self.scaler.scale_ = np.where(self.scaler.scale_ < 1e-5, 1.0, self.scaler.scale_)
        self.scaler.var_ = np.square(self.scaler.scale_)
        scaled_features = self.scaler.transform(raw_features)

        scenes = np.asarray([int(r["scene_index"]) for r in train_records], dtype=np.int64)
        scales = np.asarray([int(r["shot_scale_index"]) for r in train_records], dtype=np.int64)
        filters = np.asarray([int(r["filter_index"]) for r in train_records], dtype=np.int64)
        poses = np.asarray([r["pose_multi_hot"] for r in train_records], dtype=np.int64)
        reg_targets = np.asarray([r["camera_reg_target"] for r in train_records], dtype=np.float32)

        self.scene_probe.fit(scaled_features, scenes)
        self.shot_scale_probe.fit(scaled_features, scales)
        self.filter_probe.fit(scaled_features, filters)

        self.pose_probes = []
        for pose_idx in range(len(POSE_CLASSES)):
            y_pose = (poses[:, pose_idx] > 0).astype(np.int64)
            unique_vals = np.unique(y_pose)
            if len(unique_vals) < 2:
                const_logit = 10.0 if unique_vals[0] == 1 else -10.0
                self.pose_probes.append(const_logit)
            else:
                clf = LogisticRegression(max_iter=500, random_state=self.seed)
                clf.fit(scaled_features, y_pose)
                self.pose_probes.append(clf)

        self.reg_model.fit(scaled_features, reg_targets)
        self._is_fit = True
        return self

    def predict(
        self,
        records: Sequence[dict[str, Any]],
        data_dir: str | Path = DEFAULT_DATA_DIR,
    ) -> dict[str, np.ndarray]:
        if not self._is_fit:
            raise RuntimeError("LinearProbeBaseline must be fit before calling predict")

        raw_features = np.nan_to_num(
            self.extract_features(records, data_dir=data_dir).astype(np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        scaled_features = self.scaler.transform(raw_features)
        n_samples = len(records)

        pose_logits = np.zeros((n_samples, len(POSE_CLASSES)), dtype=np.float32)
        for pose_idx, probe in enumerate(self.pose_probes):
            if isinstance(probe, float):
                pose_logits[:, pose_idx] = probe
            else:
                probs = np.clip(probe.predict_proba(scaled_features)[:, 1], 1e-7, 1.0 - 1e-7)
                pose_logits[:, pose_idx] = np.log(probs / (1.0 - probs)).astype(np.float32)

        camera_reg = self.reg_model.predict(scaled_features).astype(np.float32)
        camera_reg[:, 3:] = np.clip(camera_reg[:, 3:], 1e-4, 1.0 - 1e-4)

        return {
            "scene_logits": self.scene_probe.predict_logits(scaled_features),
            "shot_scale_logits": self.shot_scale_probe.predict_logits(scaled_features),
            "pose_logits": pose_logits,
            "filter_logits": self.filter_probe.predict_logits(scaled_features),
            "camera_reg": camera_reg,
            "anchor_heatmap": np.full((n_samples, ANCHOR_HEATMAP_DIM), -2.0, dtype=np.float32),
        }
