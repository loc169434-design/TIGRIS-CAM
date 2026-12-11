"""Held-out `test.jsonl` + `test_v18_scenic.jsonl` benchmark comparing Naive vs v14 vs v15 vs v16 vs v17 vs v18.

Evaluates (`ml-best-practices`):
1. Longitudinal `test.jsonl` (`3,033` rows, `1,482` untouched `is_real_human_gt`) with 1,000-round
   Bootstrap 95% confidence intervals across 21 scenes, 88 poses, 16 metric rulers, and FAR/MID/NEAR height error.
2. Brand-new held-out CC Wikimedia Commons `test_v18_scenic.jsonl` (100% disjoint `source_image_id`
   and `dHash >= 8` from `train`, `val`, and `test`) testing real-world generalization on:
   - `mountain_scenic_view` (Đà Lạt, Sapa, Hà Giang, Mộc Châu, Tam Đảo, Ba Vì, misty hills),
   - `garden_flowers` (Hội An/Đà Lạt bougainvillea, hydrangea, floral pathways),
   - Aesthetic view cafes (`cafe_table`, `railing_balcony`, `indoor_window`),
   - Recall@3 / Recall@5 on the 8 new Pinterest poses (`80..87`) and Rule-of-Thirds `cx` MAE.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common.paths import ML_TRAINING_ROOT
from eval.benchmark_v16_hard_mined import (
    calibrate_ref_thresholds_on_val,
    compute_v16_slices,
    extract_checkpoint_generalization_curve,
)
from eval.benchmark_v17_core_mastery import compute_core_focus_metrics
from eval.evaluate_models import (
    DEFAULT_ARTIFACTS_DIR,
    _extract_ground_truth,
    compute_metrics_with_bootstrap,
    compute_slice_analysis,
    predict_director_net,
)
from models.tigris_director_net import (
    POSE_CLASSES,
    REF_ANCHOR_CLASSES,
    REF_CLASS_DIM,
    SCENE_CLASSES,
)
from train.baselines import NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, load_manifest, load_splits_manifests
from train.train_mps import resolve_device

V18_NEW_8_POSES: tuple[str, ...] = (
    "her_cafe_terrace_mountain_gaze",
    "her_mountain_railing_back_look",
    "her_cafe_garden_chair_chill",
    "her_cafe_window_cup_daydream",
    "her_floral_branch_gentle_touch",
    "her_bouquet_sun_shield_smile",
    "her_hillside_meadow_dress_breeze",
    "duo_mountain_cafe_balcony_chill",
)

V18_SCENIC_FOCUS_SCENES: tuple[str, ...] = (
    "mountain_scenic_view",
    "garden_flowers",
    "cafe_table",
    "railing_balcony",
    "indoor_window",
)


def compute_v18_pinterest_scenic_metrics(
    records: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute Recall@3/@5 on the 8 new Pinterest poses (`80..87`), 5 scenic/floral/cafe scenes, and Rule-of-Thirds `cx` MAE."""
    if not records:
        return {}
    scene_logits = preds["scene_logits"]
    scene_pred = np.argmax(scene_logits, axis=1)
    top3_scenes = np.argsort(scene_logits, axis=1)[:, -3:]
    scene_true = np.asarray([int(r["scene_index"]) for r in records], dtype=np.int64)

    pose_logits = preds["pose_logits"]
    top3_poses = np.argsort(pose_logits, axis=1)[:, -3:]
    top5_poses = np.argsort(pose_logits, axis=1)[:, -5:]
    pose_mh = np.asarray([r["pose_multi_hot"] for r in records], dtype=np.float32)

    cx_pred = preds["camera_reg"][:, 3]
    cx_true = np.asarray([float(r["camera_reg_target"][3]) for r in records], dtype=np.float32)
    thirds_cx_mae = float(np.mean(np.abs(cx_pred - cx_true)))

    pose_to_idx = {str(p): i for i, p in enumerate(POSE_CLASSES)}
    scene_to_idx = {str(s): i for i, s in enumerate(SCENE_CLASSES)}

    pose_detail: dict[str, dict[str, Any]] = {}
    r3_vals: list[float] = []
    r5_vals: list[float] = []
    for pid in V18_NEW_8_POSES:
        p_idx = pose_to_idx[pid]
        pos_rows = np.where(pose_mh[:, p_idx] > 0.5)[0]
        if len(pos_rows) == 0:
            pose_detail[pid] = {"count": 0, "recall_at_3": 0.0, "recall_at_5": 0.0}
            continue
        h3 = float(np.mean([1.0 if p_idx in top3_poses[i] else 0.0 for i in pos_rows]))
        h5 = float(np.mean([1.0 if p_idx in top5_poses[i] else 0.0 for i in pos_rows]))
        pose_detail[pid] = {
            "count": int(len(pos_rows)),
            "recall_at_3": round(h3, 4),
            "recall_at_5": round(h5, 4),
        }
        r3_vals.append(h3)
        r5_vals.append(h5)

    scene_detail: dict[str, dict[str, Any]] = {}
    for sc_name in V18_SCENIC_FOCUS_SCENES:
        s_idx = scene_to_idx[sc_name]
        idxs = np.where(scene_true == s_idx)[0]
        if len(idxs) == 0:
            scene_detail[sc_name] = {"count": 0, "top1": 0.0, "top3": 0.0}
            continue
        t1 = float(np.mean(scene_pred[idxs] == s_idx))
        t3 = float(np.mean([1.0 if s_idx in top3_scenes[i] else 0.0 for i in idxs]))
        scene_detail[sc_name] = {
            "count": int(len(idxs)),
            "top1": round(t1, 4),
            "top3": round(t3, 4),
        }

    return {
        "v18_8_poses_mean_recall_at_3": round(float(np.mean(r3_vals)) if r3_vals else 0.0, 4),
        "v18_8_poses_mean_recall_at_5": round(float(np.mean(r5_vals)) if r5_vals else 0.0, 4),
        "harmony_thirds_cx_mae": round(thirds_cx_mae, 4),
        "v18_8_poses_detail": pose_detail,
        "v18_5_scenic_scenes_detail": scene_detail,
    }


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    train_recs, val_recs, test_recs = load_splits_manifests(DEFAULT_DATA_DIR)
    scenic_test_path = Path(DEFAULT_DATA_DIR) / "manifests" / "test_v18_scenic.jsonl"
    scenic_test_recs = load_manifest(scenic_test_path) if scenic_test_path.is_file() else []

    gt = _extract_ground_truth(test_recs)
    gt_scenic = _extract_ground_truth(scenic_test_recs) if scenic_test_recs else None

    naive = NaiveBaseline().fit(train_recs)
    naive_preds = naive.predict(test_recs)
    naive_scenic_preds = naive.predict(scenic_test_recs) if scenic_test_recs else None

    ckpts = {
        "tigris_director_v14": ML_TRAINING_ROOT / "checkpoints" / "v14" / "best_director.pt",
        "tigris_director_v15": ML_TRAINING_ROOT / "checkpoints" / "v15" / "best_director.pt",
        "tigris_director_v16": ML_TRAINING_ROOT / "checkpoints" / "v16" / "best_director.pt",
        "tigris_director_v17": ML_TRAINING_ROOT / "checkpoints" / "v17" / "best_director.pt",
        "tigris_director_v18": ML_TRAINING_ROOT / "checkpoints" / "v18" / "best_director.pt",
    }

    report: dict[str, Any] = {
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": REF_CLASS_DIM,
        "split_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test_longitudinal": len(test_recs),
            "test_v18_scenic_cc_holdout": len(scenic_test_recs),
            "test_real_human_gt_untouched": int(np.sum(gt["is_real_human_gt"])),
        },
        "naive_baseline": {
            "overall_95ci": compute_metrics_with_bootstrap(gt, naive_preds, n_bootstrap=1000, seed=42),
            "v16_slices": compute_v16_slices(test_recs, naive_preds),
            "core_focus": compute_core_focus_metrics(test_recs, naive_preds),
            "v18_pinterest_focus_test": compute_v18_pinterest_scenic_metrics(test_recs, naive_preds),
            "standard_slices": compute_slice_analysis(gt, naive_preds),
        },
    }
    if scenic_test_recs and gt_scenic is not None and naive_scenic_preds is not None:
        report["naive_baseline"]["test_v18_scenic_holdout"] = {
            "overall_95ci": compute_metrics_with_bootstrap(gt_scenic, naive_scenic_preds, n_bootstrap=1000, seed=42),
            "v18_pinterest_focus": compute_v18_pinterest_scenic_metrics(scenic_test_recs, naive_scenic_preds),
        }

    for name, ckpt_path in ckpts.items():
        if not ckpt_path.is_file():
            continue
        val_preds = predict_director_net(ckpt_path, val_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        g_thr, pc_thrs = calibrate_ref_thresholds_on_val(val_recs, val_preds)
        preds = predict_director_net(ckpt_path, test_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        entry: dict[str, Any] = {
            "generalization_curve": extract_checkpoint_generalization_curve(ckpt_path),
            "val_calibrated_ruler_thresholds": {
                REF_ANCHOR_CLASSES[i]: pc_thrs[i] for i in range(REF_CLASS_DIM)
            },
            "overall_95ci": compute_metrics_with_bootstrap(gt, preds, n_bootstrap=1000, seed=42),
            "v16_slices": compute_v16_slices(
                test_recs,
                preds,
                val_global_thr=g_thr,
                val_per_ruler_thrs=pc_thrs,
            ),
            "core_focus": compute_core_focus_metrics(test_recs, preds),
            "v18_pinterest_focus_test": compute_v18_pinterest_scenic_metrics(test_recs, preds),
            "standard_slices": compute_slice_analysis(gt, preds),
        }
        if scenic_test_recs and gt_scenic is not None:
            scenic_preds = predict_director_net(
                ckpt_path, scenic_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
            entry["test_v18_scenic_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(
                    gt_scenic, scenic_preds, n_bootstrap=1000, seed=42
                ),
                "v18_pinterest_focus": compute_v18_pinterest_scenic_metrics(scenic_test_recs, scenic_preds),
            }
        report[name] = entry

    DEFAULT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v18_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote v18 vs v17 vs v16 vs v15 vs v14 benchmark to {out_path}")

    for key in (
        "naive_baseline",
        "tigris_director_v14",
        "tigris_director_v15",
        "tigris_director_v16",
        "tigris_director_v17",
        "tigris_director_v18",
    ):
        if key not in report:
            continue
        ov = report[key]["overall_95ci"]
        ms = report[key]["v16_slices"]
        cf = report[key]["core_focus"]
        pf = report[key]["v18_pinterest_focus_test"]
        ss = report[key]["standard_slices"]
        sc_t1 = ov["scene_top1_accuracy"]
        pose_ml3 = ov["pose_multilabel_top3_accuracy"]
        h_err = ov["height_rel_error"]
        real_rel = (
            ss.get("supervision_origin", {})
            .get("real_human_gt_only", {})
            .get("height_rel_error", 0.0)
        )
        far_rel = ss.get("distance_bucket", {}).get("FAR", {}).get("height_rel_error", 0.0)
        scenic_hold = report[key].get("test_v18_scenic_holdout", {})
        sh_ov = scenic_hold.get("overall_95ci", {})
        sh_pf = scenic_hold.get("v18_pinterest_focus", {})
        sh_sc = sh_ov.get("scene_top1_accuracy", {}).get("point_estimate", 0.0)
        sh_p3 = sh_ov.get("pose_multilabel_top3_accuracy", {}).get("point_estimate", 0.0)
        print(
            f"\n=== {key} ===\n"
            f"  [Longitudinal test.jsonl] 21-Scene Top-1: {sc_t1['point_estimate']*100:.2f}% "
            f"[{sc_t1['ci_95_low']*100:.2f}%, {sc_t1['ci_95_high']*100:.2f}%] | "
            f"Top-3: {ms['scene_top3_accuracy']*100:.2f}%\n"
            f"  [Longitudinal test.jsonl] 88-Pose ML-Top3: {pose_ml3['point_estimate']*100:.2f}% "
            f"[{pose_ml3['ci_95_low']*100:.2f}%, {pose_ml3['ci_95_high']*100:.2f}%] | "
            f"Core 17 Poses R@3/R@5: {cf['core_17_poses_mean_recall_at_3']*100:.2f}% / {cf['core_17_poses_mean_recall_at_5']*100:.2f}%\n"
            f"  [Longitudinal test.jsonl] 16-Ruler Cal Micro-F1: {ms.get('ref_anchor_per_ruler_calibrated_micro_f1', 0.0)*100:.2f}% | "
            f"Height RelErr: {h_err['point_estimate']*100:.2f}% (real_gt={real_rel*100:.2f}%, FAR={far_rel*100:.2f}%)\n"
            f"  [CC Wikimedia Scenic Holdout test_v18_scenic.jsonl] Scene Top-1: {sh_sc*100:.2f}% | "
            f"Pose ML-Top3: {sh_p3*100:.2f}% | New 8 Pinterest Poses R@3/R@5: "
            f"{sh_pf.get('v18_8_poses_mean_recall_at_3', 0.0)*100:.2f}% / {sh_pf.get('v18_8_poses_mean_recall_at_5', 0.0)*100:.2f}% | "
            f"Harmony Thirds cx MAE: {sh_pf.get('harmony_thirds_cx_mae', 0.0):.4f}\n"
            f"  Scenic Holdout 5 Scenes: {sh_pf.get('v18_5_scenic_scenes_detail', {})}\n"
            f"  Longitudinal v18 5 Scenes: {pf.get('v18_5_scenic_scenes_detail', {})}"
        )


if __name__ == "__main__":
    main()
