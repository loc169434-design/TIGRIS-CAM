"""Held-out `test.jsonl` benchmark comparing Naive vs v9 vs v10.1 vs v11 (Reference-Object Metric Ruler)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eval.evaluate_models import (
    DEFAULT_ARTIFACTS_DIR,
    _extract_ground_truth,
    compute_metrics_with_bootstrap,
    compute_slice_analysis,
    predict_director_net,
)
from models.tigris_director_net import REF_CLASS_DIM
from train.baselines import NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, load_splits_manifests
from train.train_mps import resolve_device


def evaluate_forced_1x_slices(
    checkpoint_path: Path,
    test_records: list[dict[str, Any]],
    gt: dict[str, np.ndarray],
    data_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    forced_records = []
    for rec in test_records:
        rc = dict(rec)
        tel = list(rc["telemetry"])
        tel[4] = 0.0  # log2(1.0x)
        tel[6] = 0.0  # FULL_BODY hint
        rc["telemetry"] = tel
        forced_records.append(rc)
    preds = predict_director_net(checkpoint_path, forced_records, data_dir=data_dir, device=device)
    slices = compute_slice_analysis(gt, preds)
    return slices["distance_bucket"]


def compute_v11_reference_metrics(
    test_records: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, float]:
    scene_logits = preds["scene_logits"]
    scene_true = np.asarray([int(r["scene_index"]) for r in test_records], dtype=np.int64)
    top3_scenes = np.argsort(scene_logits, axis=1)[:, -3:]
    scene_top3 = float(np.mean([1.0 if scene_true[i] in top3_scenes[i] else 0.0 for i in range(len(test_records))]))

    pose_logits = preds["pose_logits"]
    pose_mh = np.asarray([r["pose_multi_hot"] for r in test_records], dtype=np.float32)
    top3_poses = np.argsort(pose_logits, axis=1)[:, -3:]
    pose_ml_top3 = float(
        np.mean([1.0 if np.any(pose_mh[i, top3_poses[i]] > 0.5) else 0.0 for i in range(len(test_records))])
    )

    out: dict[str, float] = {
        "scene_top3_accuracy": round(scene_top3, 4),
        "pose_multilabel_top3_accuracy": round(pose_ml_top3, 4),
    }
    if "affordance_logits" in preds:
        aff_true = np.asarray([int(r.get("affordance_index", 0)) for r in test_records], dtype=np.int64)
        aff_pred = np.argmax(preds["affordance_logits"], axis=1)
        out["affordance_top1_accuracy"] = round(float(np.mean(aff_pred == aff_true)), 4)

    if "metric_ref_out" in preds and "ref_anchor_multi_hot" in test_records[0]:
        mref = preds["metric_ref_out"]
        ref_logits = mref[:, :REF_CLASS_DIM]
        ref_probs = 1.0 / (1.0 + np.exp(-np.clip(ref_logits, -30.0, 30.0)))
        ref_pred = (ref_probs >= 0.45).astype(np.int32)
        ref_true = np.asarray([r["ref_anchor_multi_hot"] for r in test_records], dtype=np.int32)
        tp = float(np.sum((ref_pred == 1) & (ref_true == 1)))
        fp = float(np.sum((ref_pred == 1) & (ref_true == 0)))
        fn = float(np.sum((ref_pred == 0) & (ref_true == 1)))
        micro_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        out["ref_anchor_micro_f1"] = round(micro_f1, 4)

        geom_pred = mref[:, REF_CLASS_DIM:]
        hor_pred = -0.15 + 1.00 * geom_pred[:, 4]
        hor_true = np.asarray([float(r.get("y_horizon_target", 0.40)) for r in test_records], dtype=np.float32)
        out["horizon_y_mae"] = round(float(np.mean(np.abs(hor_pred - hor_true))), 4)

        dist_pred_m = 1.0 + 13.0 * geom_pred[:, 5]
        dist_true_m = np.asarray(
            [1.0 + 13.0 * float(r["metric_ref_target"][5]) for r in test_records],
            dtype=np.float32,
        )
        out["camera_distance_meters_mae"] = round(float(np.mean(np.abs(dist_pred_m - dist_true_m))), 4)

    return out


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    train_recs, _val_recs, test_recs = load_splits_manifests(DEFAULT_DATA_DIR)
    gt = _extract_ground_truth(test_recs)

    naive = NaiveBaseline().fit(train_recs)
    naive_preds = naive.predict(test_recs)

    ckpts = {
        "tigris_director_v9": Path("checkpoints/v9/best_director.pt"),
        "tigris_director_v10_1": Path("checkpoints/v10_1/best_director.pt"),
        "tigris_director_v11": Path("checkpoints/v11/best_director.pt"),
    }

    report: dict[str, Any] = {
        "test_sample_count": len(test_recs),
        "test_real_human_gt_count": int(np.sum(gt["is_real_human_gt"])),
        "naive_baseline": {
            "overall_95ci": compute_metrics_with_bootstrap(gt, naive_preds, n_bootstrap=400, seed=42),
            "slices": compute_slice_analysis(gt, naive_preds),
        },
    }

    for name, ckpt_path in ckpts.items():
        if not ckpt_path.is_file():
            continue
        preds = predict_director_net(ckpt_path, test_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        entry: dict[str, Any] = {
            "overall_95ci": compute_metrics_with_bootstrap(gt, preds, n_bootstrap=400, seed=42),
            "extra_metrics": compute_v11_reference_metrics(test_recs, preds),
            "slices": compute_slice_analysis(gt, preds),
            "forced_1x_zoom_slices": evaluate_forced_1x_slices(
                ckpt_path,
                test_recs,
                gt,
                data_dir=DEFAULT_DATA_DIR,
                device=device,
            ),
        }
        report[name] = entry

    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v11_reference_ruler_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote v11 benchmark to {out_path}")
    for key in ("tigris_director_v9", "tigris_director_v10_1", "tigris_director_v11"):
        if key not in report:
            continue
        ov = report[key]["overall_95ci"]
        sl = report[key]["slices"]
        ex = report[key]["extra_metrics"]
        f1x = report[key]["forced_1x_zoom_slices"]
        print(
            f"\n=== {key} ===\n"
            f"  Scene Top-1: {ov['scene_top1_accuracy']['point_estimate']*100:.2f}% "
            f"(Top-3: {ex['scene_top3_accuracy']*100:.2f}%, VN: {sl['geography']['vietnam_real']['scene_top1_accuracy']*100:.2f}%)\n"
            f"  Pose ML-Top3: {ex['pose_multilabel_top3_accuracy']*100:.2f}% | ShotScale F1: {ov['shot_scale_macro_f1']['point_estimate']*100:.2f}%\n"
            f"  Overall Height RelErr: {ov['height_rel_error']['point_estimate']*100:.2f}% | "
            f"Real-Human GT RelErr: {sl['supervision_origin']['real_human_gt_only']['height_rel_error']*100:.2f}% | "
            f"Empty-Scene RelErr: {sl['supervision_origin']['depth_calibrated_empty_scene']['height_rel_error']*100:.2f}%\n"
            f"  Forced 1.0x FAR/MID/NEAR RelErr: "
            f"{f1x['FAR']['height_rel_error']*100:.2f}% / {f1x['MID']['height_rel_error']*100:.2f}% / {f1x['NEAR']['height_rel_error']*100:.2f}%\n"
            f"  Foot-Ground MAE: {ov['foot_ground_mae']['point_estimate']:.4f} | Extra: {ex}"
        )


if __name__ == "__main__":
    main()
