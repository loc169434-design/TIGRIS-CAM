"""Held-out `test.jsonl` benchmark comparing Naive Baseline vs TigrisDirectorNet v14 vs v15 vs v16 vs v17.

Reports 1,000-round Bootstrap 95% confidence intervals, 20-scene Top-1/Top-3 & minority-scene recall
(stairs, bookstore, rooftop, pole, doorway, mirror, crosswalk), 80-pose multi-label Top-1/Top-3,
specialist pose Recall@3/Recall@5 across `v14`, `v15`, and hard-mined specialist poses (bicycle, far
scooter, stairs, tree/pole, doorway, mirror, rooftop, bookstore), 16-class canonical reference ruler
Micro-F1 & Macro-F1 with per-ruler thresholds calibrated strictly on `val.jsonl` (`3,045` rows), and
NEAR/MID/FAR & `real_human_gt` (`1,482` untouched boxes) height relative error (`ml-best-practices`).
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
from train.dataset import DEFAULT_DATA_DIR, load_splits_manifests
from train.train_mps import resolve_device

CORE_FOCUS_POSES: tuple[str, ...] = (
    "her_bicycle_basket_stand",
    "her_scooter_side_stand_far",
    "him_scooter_lean_casual",
    "her_stairs_walk_up_back",
    "her_stairs_sit_knees",
    "him_stairs_elbow_knee",
    "crew_stairs_sit_tier",
    "her_reading_book_cafe",
    "him_bookstore_browse",
    "her_rooftop_breeze_arms",
    "him_rooftop_railing_lean",
    "her_tree_pole_lean",
    "him_tree_pole_lean",
    "her_doorway_peek_lean",
    "him_doorway_frame_lean",
    "her_mirror_standing_ootd",
    "him_mirror_standing_ootd",
)

CORE_FOCUS_SCENES: tuple[str, ...] = (
    "stairs_steps",
    "bookstore_workspace",
    "rooftop_skyline",
    "tree_pole_pillar",
    "doorway_shopfront",
    "mirror_elevator_indoor",
    "crosswalk_intersection",
    "vehicle_motorbike_side",
)


def compute_core_focus_metrics(
    test_records: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute Recall@3/@5 on the 17 user-priority core poses and 8 core scenes on `test.jsonl`."""
    scene_logits = preds["scene_logits"]
    scene_pred = np.argmax(scene_logits, axis=1)
    top3_scenes = np.argsort(scene_logits, axis=1)[:, -3:]
    scene_true = np.asarray([int(r["scene_index"]) for r in test_records], dtype=np.int64)

    pose_logits = preds["pose_logits"]
    top3_poses = np.argsort(pose_logits, axis=1)[:, -3:]
    top5_poses = np.argsort(pose_logits, axis=1)[:, -5:]
    pose_mh = np.asarray([r["pose_multi_hot"] for r in test_records], dtype=np.float32)

    pose_to_idx = {str(p): i for i, p in enumerate(POSE_CLASSES)}
    scene_to_idx = {str(s): i for i, s in enumerate(SCENE_CLASSES)}

    pose_detail: dict[str, dict[str, Any]] = {}
    r3_vals: list[float] = []
    r5_vals: list[float] = []
    for pid in CORE_FOCUS_POSES:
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
    for sc_name in CORE_FOCUS_SCENES:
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
        "core_17_poses_mean_recall_at_3": round(float(np.mean(r3_vals)) if r3_vals else 0.0, 4),
        "core_17_poses_mean_recall_at_5": round(float(np.mean(r5_vals)) if r5_vals else 0.0, 4),
        "core_17_poses_detail": pose_detail,
        "core_8_scenes_detail": scene_detail,
    }


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    train_recs, val_recs, test_recs = load_splits_manifests(DEFAULT_DATA_DIR)
    gt = _extract_ground_truth(test_recs)

    naive = NaiveBaseline().fit(train_recs)
    naive_preds = naive.predict(test_recs)

    ckpts = {
        "tigris_director_v14": ML_TRAINING_ROOT / "checkpoints" / "v14" / "best_director.pt",
        "tigris_director_v15": ML_TRAINING_ROOT / "checkpoints" / "v15" / "best_director.pt",
        "tigris_director_v16": ML_TRAINING_ROOT / "checkpoints" / "v16" / "best_director.pt",
        "tigris_director_v17": ML_TRAINING_ROOT / "checkpoints" / "v17" / "best_director.pt",
    }

    report: dict[str, Any] = {
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": REF_CLASS_DIM,
        "split_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
            "test_real_human_gt_untouched": int(np.sum(gt["is_real_human_gt"])),
        },
        "naive_baseline": {
            "overall_95ci": compute_metrics_with_bootstrap(gt, naive_preds, n_bootstrap=1000, seed=42),
            "v16_slices": compute_v16_slices(test_recs, naive_preds),
            "core_focus": compute_core_focus_metrics(test_recs, naive_preds),
            "standard_slices": compute_slice_analysis(gt, naive_preds),
        },
    }

    for name, ckpt_path in ckpts.items():
        if not ckpt_path.is_file():
            continue
        val_preds = predict_director_net(ckpt_path, val_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        g_thr, pc_thrs = calibrate_ref_thresholds_on_val(val_recs, val_preds)
        preds = predict_director_net(ckpt_path, test_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        report[name] = {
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
            "standard_slices": compute_slice_analysis(gt, preds),
        }

    DEFAULT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v17_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote v17 vs v16 vs v15 vs v14 benchmark to {out_path}")

    for key in (
        "naive_baseline",
        "tigris_director_v14",
        "tigris_director_v15",
        "tigris_director_v16",
        "tigris_director_v17",
    ):
        if key not in report:
            continue
        ov = report[key]["overall_95ci"]
        ms = report[key]["v16_slices"]
        cf = report[key]["core_focus"]
        ss = report[key]["standard_slices"]
        sc_t1 = ov["scene_top1_accuracy"]
        pose_ml3 = ov["pose_multilabel_top3_accuracy"]
        h_err = ov["height_rel_error"]
        empty_rel = (
            ss.get("supervision_origin", {})
            .get("depth_calibrated_empty_scene", {})
            .get("height_rel_error", 0.0)
        )
        real_rel = (
            ss.get("supervision_origin", {})
            .get("real_human_gt_only", {})
            .get("height_rel_error", 0.0)
        )
        far_rel = ss.get("distance_bucket", {}).get("FAR", {}).get("height_rel_error", 0.0)
        mid_rel = ss.get("distance_bucket", {}).get("MID", {}).get("height_rel_error", 0.0)
        near_rel = ss.get("distance_bucket", {}).get("NEAR", {}).get("height_rel_error", 0.0)
        vn_sc = ss.get("geography", {}).get("vietnam_real", {}).get("scene_top1_accuracy", 0.0)
        print(
            f"\n=== {key} ===\n"
            f"  20-Scene Top-1: {sc_t1['point_estimate']*100:.2f}% "
            f"[{sc_t1['ci_95_low']*100:.2f}%, {sc_t1['ci_95_high']*100:.2f}%] | "
            f"Top-3: {ms['scene_top3_accuracy']*100:.2f}% | Vietnam-Real Top-1: {vn_sc*100:.2f}%\n"
            f"  80-Pose ML-Top3: {pose_ml3['point_estimate']*100:.2f}% "
            f"[{pose_ml3['ci_95_low']*100:.2f}%, {pose_ml3['ci_95_high']*100:.2f}%] | "
            f"ML-Top1: {ms['pose_multilabel_top1_accuracy']*100:.2f}%\n"
            f"  Core 17 Poses (Bike/FarScooter/Stairs/Book/Roof/Pole/Door/Mirror) R@3 / R@5: "
            f"{cf['core_17_poses_mean_recall_at_3']*100:.2f}% / {cf['core_17_poses_mean_recall_at_5']*100:.2f}%\n"
            f"  16-Ruler Micro-F1 (@0.50 / Per-Ruler Cal) & Macro-F1: "
            f"{ms.get('ref_anchor_micro_f1_at_050', 0.0)*100:.2f}% / "
            f"{ms.get('ref_anchor_per_ruler_calibrated_micro_f1', 0.0)*100:.2f}% | "
            f"Macro: {ms.get('ref_anchor_macro_f1', 0.0)*100:.2f}%\n"
            f"  Height RelErr Overall: {h_err['point_estimate']*100:.2f}% | "
            f"real_human_gt: {real_rel*100:.2f}% | empty_scene: {empty_rel*100:.2f}% | "
            f"FAR: {far_rel*100:.2f}% | MID: {mid_rel*100:.2f}% | NEAR: {near_rel*100:.2f}%\n"
            f"  Core 8 Scenes: {cf['core_8_scenes_detail']}"
        )


if __name__ == "__main__":
    main()
