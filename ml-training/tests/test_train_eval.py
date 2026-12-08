"""End-to-end CPU tests for dataset anti-leakage, baselines, training, and evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eval.evaluate_models import EvalConfig, evaluate_all, main as eval_main
from models.tigris_director_net import (
    FILTER_CLASSES,
    POSE_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
    TigrisDirectorNet,
)
from train.baselines import LinearProbeBaseline, NaiveBaseline
from train.dataset import (
    DirectorDataset,
    assert_no_group_leakage,
    compute_regression_loss_scales,
    fit_train_statistics,
    load_splits_manifests,
)
from train.train_mps import (
    BEST_CHECKPOINT_FILENAME,
    TrainConfig,
    main as train_main,
    train_model,
)

SUBJECT_GROUPS = ("HER", "HIM", "DUO", "CREW")


def _build_synthetic_dataset(root: Path) -> Path:
    """Create a 36-sample (18 train / 6 val / 12 test) synthetic dataset matching manifest contract."""
    data_dir = root / "synthetic_data"
    manifests_dir = data_dir / "manifests"
    images_dir = data_dir / "images"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    split_specs = [("train", 18), ("val", 6), ("test", 12)]
    splits_index: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    global_idx = 0
    for split_name, count in split_specs:
        rows: list[str] = []
        for local_idx in range(count):
            source_image_id = f"src_{split_name}_{local_idx // 2 if split_name == 'train' else local_idx}"
            sample_id = f"{split_name}_{local_idx:03d}"
            splits_index[split_name].append(source_image_id)

            scene_idx = global_idx % len(SCENE_CLASSES)
            scale_idx = global_idx % len(SHOT_SCALE_CLASSES)
            group_idx = global_idx % len(SUBJECT_GROUPS)
            pose_idx = global_idx % len(POSE_CLASSES)
            filter_idx = global_idx % len(FILTER_CLASSES)

            # Ensure test split contains both level (|roll| <= 5) and tilted (|roll| > 8) samples.
            roll_deg = 2.5 if (local_idx % 2 == 0) else 12.0
            pitch_deg = -4.0 + float(local_idx % 5) * 2.0
            zoom_ratio = 0.8 + 0.5 * scale_idx

            rel_path = Path("images") / f"{sample_id}.jpg"
            img_arr = rng.integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
            img_arr[:, :, scene_idx % 3] = np.clip(
                img_arr[:, :, scene_idx % 3].astype(np.int32) + 40, 0, 255
            ).astype(np.uint8)
            Image.fromarray(img_arr, mode="RGB").save(data_dir / rel_path, format="JPEG")

            pose_multi_hot = [0.0] * len(POSE_CLASSES)
            pose_multi_hot[pose_idx] = 1.0
            pose_multi_hot[(pose_idx + 1) % len(POSE_CLASSES)] = 1.0

            telemetry = [
                math.sin(math.radians(pitch_deg)),
                math.cos(math.radians(pitch_deg)),
                math.sin(math.radians(roll_deg)),
                math.cos(math.radians(roll_deg)),
                math.log2(zoom_ratio),
                group_idx / 3.0,
                scale_idx * 0.5,
            ]
            camera_reg_target = [
                -pitch_deg * 0.5,
                -roll_deg * 0.8,
                0.25 * (1 - scale_idx),
                0.50,
                0.52,
                0.65,
            ]

            record = {
                "sample_id": sample_id,
                "source_image_id": source_image_id,
                "source_dataset": "vnasia_commons" if (local_idx % 3 == 0) else "synthetic_fixture",
                "split": split_name,
                "image_rel_path": str(rel_path),
                "scene_index": scene_idx,
                "scene_class": SCENE_CLASSES[scene_idx],
                "shot_scale_index": scale_idx,
                "shot_scale": SHOT_SCALE_CLASSES[scale_idx],
                "subject_group_code": group_idx,
                "subject_group": SUBJECT_GROUPS[group_idx],
                "pose_multi_hot": pose_multi_hot,
                "primary_pose_index": pose_idx,
                "filter_index": filter_idx,
                "telemetry": telemetry,
                "camera_reg_target": camera_reg_target,
                "is_inpainted": bool(local_idx % 3 == 0),
                "applied_pitch_deg": pitch_deg,
                "applied_roll_deg": roll_deg,
                "applied_zoom_ratio": zoom_ratio,
            }
            rows.append(json.dumps(record))
            global_idx += 1

        (manifests_dir / f"{split_name}.jsonl").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )

    (data_dir / "splits.json").write_text(
        json.dumps({k: sorted(set(v)) for k, v in splits_index.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    return data_dir


def test_anti_leakage_assertion_and_train_only_scaling(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path)
    train_records, val_records, test_records = load_splits_manifests(data_dir)
    assert len(train_records) == 18
    assert len(val_records) == 6
    assert len(test_records) == 12

    # Disjoint splits pass cleanly.
    assert_no_group_leakage(train_records, val_records, test_records)

    # Overlapping source_image_id across any pair must raise ValueError.
    leaked_val = [dict(val_records[0], source_image_id=train_records[0]["source_image_id"])]
    with pytest.raises(ValueError, match="Group leakage"):
        assert_no_group_leakage(train_records, leaked_val, test_records)

    leaked_test = [dict(test_records[0], source_image_id=val_records[0]["source_image_id"])]
    with pytest.raises(ValueError, match="Group leakage"):
        assert_no_group_leakage(train_records, val_records, leaked_test)

    # Train-only scaling statistics must be invariant to val/test values.
    stats_before = fit_train_statistics(train_records)
    scales_before = compute_regression_loss_scales(train_records)
    val_records[0]["camera_reg_target"] = [999.0, 999.0, 99.0, 0.99, 0.99, 0.99]
    test_records[0]["telemetry"] = [100.0] * 7
    stats_after = fit_train_statistics(train_records)
    scales_after = compute_regression_loss_scales(train_records)
    assert np.allclose(stats_before.telemetry_mean, stats_after.telemetry_mean)
    assert np.allclose(scales_before, scales_after)

    # Dataset decodes [3, 224, 224] float32 in [0, 1].
    ds = DirectorDataset(train_records, data_dir=data_dir)
    item = ds[0]
    assert item["image"].shape == (3, 224, 224)
    assert item["image"].dtype == torch.float32
    assert float(item["image"].min()) >= 0.0 and float(item["image"].max()) <= 1.0
    assert item["telemetry"].shape == (7,)
    assert item["pose_multi_hot"].shape == (len(POSE_CLASSES),)
    assert item["camera_reg_target"].shape == (6,)


def test_naive_and_linear_probe_baselines(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path)
    train_records, _, test_records = load_splits_manifests(data_dir)

    naive = NaiveBaseline().fit(train_records)
    naive_preds = naive.predict(test_records)
    assert naive_preds["scene_logits"].shape == (12, len(SCENE_CLASSES))
    assert naive_preds["shot_scale_logits"].shape == (12, len(SHOT_SCALE_CLASSES))
    assert naive_preds["pose_logits"].shape == (12, len(POSE_CLASSES))
    assert naive_preds["filter_logits"].shape == (12, len(FILTER_CLASSES))
    assert naive_preds["camera_reg"].shape == (12, 6)

    probe = LinearProbeBaseline(pretrained=False, batch_size=6, device="cpu", seed=7).fit(
        train_records, data_dir=data_dir
    )
    probe_preds = probe.predict(test_records, data_dir=data_dir)
    assert probe_preds["scene_logits"].shape == (12, len(SCENE_CLASSES))
    assert probe_preds["shot_scale_logits"].shape == (12, len(SHOT_SCALE_CLASSES))
    assert probe_preds["pose_logits"].shape == (12, len(POSE_CLASSES))
    assert probe_preds["filter_logits"].shape == (12, len(FILTER_CLASSES))
    assert probe_preds["camera_reg"].shape == (12, 6)
    assert np.all(np.isfinite(probe_preds["camera_reg"]))
    assert np.all((probe_preds["camera_reg"][:, 3:] > 0.0) & (probe_preds["camera_reg"][:, 3:] < 1.0))


def test_end_to_end_train_and_evaluate_cpu(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path)
    ckpt_dir = tmp_path / "checkpoints"
    artifacts_dir = tmp_path / "artifacts"

    # Train 2 epochs via CPU config and verify checkpoint creation + export compatibility.
    summary = train_model(
        TrainConfig(
            data_dir=data_dir,
            checkpoint_dir=ckpt_dir,
            pretrained=False,
            epochs=2,
            batch_size=6,
            patience=5,
            device="cpu",
            seed=42,
        )
    )
    ckpt_path = ckpt_dir / BEST_CHECKPOINT_FILENAME
    assert summary.checkpoint_path == ckpt_path
    assert ckpt_path.is_file()
    assert summary.epochs_ran == 2
    assert summary.device == "cpu"

    # Verify weights_only=True checkpoint loading matches export/export_models.py contract.
    loaded_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "model_state_dict" in loaded_ckpt
    reloaded = TigrisDirectorNet(backbone_name=loaded_ckpt["backbone"], pretrained=False)
    reloaded.load_state_dict(loaded_ckpt["model_state_dict"])

    # Also smoke-test CLI entrypoint for train_mps with --resume-from and --vnasia-weight (1 epoch).
    cli_ckpt_dir = tmp_path / "cli_checkpoints"
    train_main(
        [
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(cli_ckpt_dir),
            "--resume-from",
            str(ckpt_path),
            "--vnasia-weight",
            "2.5",
            "--epochs",
            "1",
            "--batch-size",
            "6",
            "--device",
            "cpu",
            "--no-pretrained",
        ]
    )
    v2_ckpt_path = cli_ckpt_dir / BEST_CHECKPOINT_FILENAME
    assert v2_ckpt_path.is_file()

    # Run evaluation suite producing 1000-bootstrap CIs, v1 vs v2, vnasia slice, JSON report, and all 4 plots.
    report = evaluate_all(
        EvalConfig(
            data_dir=data_dir,
            checkpoint=v2_ckpt_path,
            checkpoint_v1=ckpt_path,
            artifacts_dir=artifacts_dir,
            pretrained_linear_probe=False,
            n_bootstrap=1000,
            batch_size=6,
            device="cpu",
            seed=42,
        )
    )

    report_path = artifacts_dir / "final_benchmark_report.json"
    assert report_path.is_file()
    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["bootstrap_iterations"] == 1000
    assert parsed["dataset_summary"]["zero_group_leakage"] is True
    assert parsed["dataset_summary"]["test_count"] == 12
    assert parsed["vnasia_commons_test_slice"] is not None
    assert parsed["vnasia_commons_test_slice"]["count"] == 4
    assert "tigris_director_net_v1" in parsed["vnasia_commons_test_slice"]["models"]
    assert "tigris_director_net_v2" in parsed["vnasia_commons_test_slice"]["models"]

    for model_name in ("naive", "linear_probe", "tigris_director_net"):
        metrics = parsed["models"][model_name]
        for metric_key in (
            "pose_top3_accuracy",
            "shot_scale_macro_f1",
            "scene_top1_accuracy",
            "angle_pitch_mae_deg",
            "angle_roll_mae_deg",
            "zoom_mae_log2",
            "anchor_mae",
        ):
            entry = metrics[metric_key]
            assert math.isfinite(entry["point_estimate"])
            assert math.isfinite(entry["bootstrap_mean"])
            assert entry["ci_95_low"] <= entry["ci_95_high"]
            if metric_key in ("pose_top3_accuracy", "shot_scale_macro_f1", "scene_top1_accuracy"):
                assert 0.0 <= entry["ci_95_low"] <= entry["ci_95_high"] <= 1.0
                assert 0.0 <= entry["point_estimate"] <= 1.0
            else:
                assert 0.0 <= entry["ci_95_low"] <= entry["ci_95_high"]
                assert entry["point_estimate"] >= 0.0

        slices = parsed["slices"][model_name]
        assert set(slices["shot_scale"].keys()) == {"FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP"}
        assert set(slices["roll_tilt"].keys()) == {"level_abs_roll_le_5", "tilted_abs_roll_gt_8"}
        assert set(slices["subject_group"].keys()) == {"HER", "HIM", "DUO", "CREW"}
        assert slices["roll_tilt"]["level_abs_roll_le_5"]["count"] == 6
        assert slices["roll_tilt"]["tilted_abs_roll_gt_8"]["count"] == 6

    expected_plots = (
        "confusion_scene.png",
        "confusion_scale.png",
        "angle_residuals.png",
        "test_predictions_showcase.jpg",
    )
    for plot_name in expected_plots:
        plot_path = artifacts_dir / plot_name
        assert plot_path.is_file(), f"Missing plot: {plot_name}"
        assert plot_path.stat().st_size > 0
        with Image.open(plot_path) as img:
            assert img.width > 100 and img.height > 100

    # Smoke-test eval CLI entrypoint.
    cli_artifacts = tmp_path / "cli_artifacts"
    eval_main(
        [
            "--data-dir",
            str(data_dir),
            "--checkpoint",
            str(ckpt_path),
            "--artifacts-dir",
            str(cli_artifacts),
            "--no-pretrained-linear-probe",
            "--n-bootstrap",
            "100",
            "--batch-size",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert (cli_artifacts / "final_benchmark_report.json").is_file()
