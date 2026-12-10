"""Held-out `test.jsonl` benchmark comparing Naive Baseline vs TigrisDirectorNet v14 vs v15 (80 poses, 16 rulers).

Reports 1,000-round Bootstrap 95% confidence intervals, 20-scene Top-1/Top-3 accuracy, 80-pose multi-label
Top-1/Top-3, Recall@3/Recall@5 across the 8 newly added `v15` poses (`indices 72..79`) and 12 `v14` poses
(`indices 60..71`), 16-class canonical reference ruler micro-F1 & per-ruler F1 breakdown, NEAR/MID/FAR &
`empty_scene` vs `real_human_gt` height relative error (`1,482` untouched real-human boxes), and train-vs-val
generalization curves (`ml-best-practices`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common.paths import ML_TRAINING_ROOT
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

NEW_8_V15_POSES: tuple[str, ...] = (
    "her_mirror_standing_ootd",
    "him_mirror_standing_ootd",
    "duo_mirror_standing_ootd",
    "her_scooter_side_stand_far",
    "him_scooter_lean_casual",
    "her_courtyard_plant_stand",
    "duo_sidewalk_stool_chat",
    "crew_cafe_patio_gather",
)

V14_12_POSES: tuple[str, ...] = (
    "him_car_hood_casual_lean",
    "him_car_window_portrait",
    "him_cafe_chair_table_sit",
    "him_sidewalk_stool_coffee",
    "her_sidewalk_stool_coffee",
    "her_railing_sea_breeze",
    "her_stairs_walk_up_back",
    "her_tree_trunk_peek",
    "duo_car_side_lean",
    "duo_cafe_table_chat",
    "duo_mirror_ootd_selfie",
    "crew_stairs_sit_tier",
)


def compute_v15_slices(
    test_records: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
    val_calibrated_thr: float = 0.50,
) -> dict[str, Any]:
    """Compute 20-scene, 80-pose, new-8-pose Recall@5, subject-group, and 16-ruler F1 on `test.jsonl`."""
    scene_logits = preds["scene_logits"]
    scene_pred = np.argmax(scene_logits, axis=1)
    top3_scenes = np.argsort(scene_logits, axis=1)[:, -3:]
    scene_true = np.asarray([int(r["scene_index"]) for r in test_records], dtype=np.int64)

    pose_logits = preds["pose_logits"]
    top1_pose = np.argmax(pose_logits, axis=1)
    top3_poses = np.argsort(pose_logits, axis=1)[:, -3:]
    top5_poses = np.argsort(pose_logits, axis=1)[:, -5:]
    pose_mh = np.asarray([r["pose_multi_hot"] for r in test_records], dtype=np.float32)

    legacy_mask = scene_true < 13
    new7_mask = scene_true >= 13

    def _masked_top1_top3(mask: np.ndarray) -> dict[str, Any]:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return {"count": 0, "top1": 0.0, "top3": 0.0}
        t1 = float(np.mean(scene_pred[idxs] == scene_true[idxs]))
        t3 = float(np.mean([1.0 if scene_true[i] in top3_scenes[i] else 0.0 for i in idxs]))
        return {"count": int(len(idxs)), "top1": round(t1, 4), "top3": round(t3, 4)}

    pose_to_idx = {str(p): i for i, p in enumerate(POSE_CLASSES)}

    def _pose_set_recall(pose_ids: tuple[str, ...]) -> tuple[float, float, dict[str, dict[str, Any]]]:
        detail: dict[str, dict[str, Any]] = {}
        hits3: list[float] = []
        hits5: list[float] = []
        for pid in pose_ids:
            p_idx = pose_to_idx[pid]
            pos_rows = np.where(pose_mh[:, p_idx] > 0.5)[0]
            if len(pos_rows) == 0:
                detail[pid] = {"count": 0, "recall_at_3": 0.0, "recall_at_5": 0.0}
                continue
            h3 = float(np.mean([1.0 if p_idx in top3_poses[i] else 0.0 for i in pos_rows]))
            h5 = float(np.mean([1.0 if p_idx in top5_poses[i] else 0.0 for i in pos_rows]))
            detail[pid] = {
                "count": int(len(pos_rows)),
                "recall_at_3": round(h3, 4),
                "recall_at_5": round(h5, 4),
            }
            hits3.append(h3)
            hits5.append(h5)
        mean3 = round(float(np.mean(hits3)) if hits3 else 0.0, 4)
        mean5 = round(float(np.mean(hits5)) if hits5 else 0.0, 4)
        return mean3, mean5, detail

    new8_r3, new8_r5, new8_detail = _pose_set_recall(NEW_8_V15_POSES)
    v14_12_r3, v14_12_r5, v14_12_detail = _pose_set_recall(V14_12_POSES)

    group_slices: dict[str, dict[str, Any]] = {}
    for grp in ("HER", "HIM", "DUO", "CREW"):
        g_idxs = [i for i, r in enumerate(test_records) if str(r.get("subject_group")) == grp]
        if not g_idxs:
            continue
        ml_t1 = float(np.mean([1.0 if pose_mh[i, top1_pose[i]] > 0.5 else 0.0 for i in g_idxs]))
        ml_t3 = float(np.mean([1.0 if np.any(pose_mh[i, top3_poses[i]] > 0.5) else 0.0 for i in g_idxs]))
        sc_t1 = float(np.mean([1.0 if scene_pred[i] == scene_true[i] else 0.0 for i in g_idxs]))
        group_slices[grp] = {
            "count": len(g_idxs),
            "scene_top1": round(sc_t1, 4),
            "pose_multilabel_top1": round(ml_t1, 4),
            "pose_multilabel_top3": round(ml_t3, 4),
        }

    out: dict[str, Any] = {
        "scene_top3_accuracy": round(
            float(np.mean([1.0 if scene_true[i] in top3_scenes[i] else 0.0 for i in range(len(test_records))])),
            4,
        ),
        "pose_multilabel_top1_accuracy": round(
            float(np.mean([1.0 if pose_mh[i, top1_pose[i]] > 0.5 else 0.0 for i in range(len(test_records))])),
            4,
        ),
        "pose_multilabel_top3_accuracy": round(
            float(np.mean([1.0 if np.any(pose_mh[i, top3_poses[i]] > 0.5) else 0.0 for i in range(len(test_records))])),
            4,
        ),
        "legacy_13_scenes_slice": _masked_top1_top3(legacy_mask),
        "new_7_scenes_slice": _masked_top1_top3(new7_mask),
        "new_8_v15_poses_mean_recall_at_3": new8_r3,
        "new_8_v15_poses_mean_recall_at_5": new8_r5,
        "new_8_v15_poses_detail": new8_detail,
        "v14_12_poses_mean_recall_at_3": v14_12_r3,
        "v14_12_poses_mean_recall_at_5": v14_12_r5,
        "v14_12_poses_detail": v14_12_detail,
        "subject_group_slices": group_slices,
    }

    if "metric_ref_out" in preds and "ref_anchor_multi_hot" in test_records[0]:
        mref = preds["metric_ref_out"]
        ref_logits = mref[:, :REF_CLASS_DIM]
        ref_probs = 1.0 / (1.0 + np.exp(-np.clip(ref_logits, -30.0, 30.0)))
        ref_true = np.asarray([r["ref_anchor_multi_hot"] for r in test_records], dtype=np.int32)

        ref_pred_050 = (ref_probs >= 0.50).astype(np.int32)
        tp05 = float(np.sum((ref_pred_050 == 1) & (ref_true == 1)))
        fp05 = float(np.sum((ref_pred_050 == 1) & (ref_true == 0)))
        fn05 = float(np.sum((ref_pred_050 == 0) & (ref_true == 1)))
        out["ref_anchor_micro_f1"] = round((2.0 * tp05) / max(1.0, 2.0 * tp05 + fp05 + fn05), 4)

        rp_cal = (ref_probs >= val_calibrated_thr).astype(np.int32)
        tp_c = float(np.sum((rp_cal == 1) & (ref_true == 1)))
        fp_c = float(np.sum((rp_cal == 1) & (ref_true == 0)))
        fn_c = float(np.sum((rp_cal == 0) & (ref_true == 1)))
        best_f1 = (2.0 * tp_c) / max(1.0, 2.0 * tp_c + fp_c + fn_c)
        out["ref_anchor_val_calibrated_threshold"] = round(float(val_calibrated_thr), 3)
        out["ref_anchor_calibrated_micro_f1"] = round(best_f1, 4)

        per_ruler: dict[str, dict[str, Any]] = {}
        for r_idx, r_name in enumerate(REF_ANCHOR_CLASSES):
            rt = ref_true[:, r_idx]
            rp = rp_cal[:, r_idx]
            tp_r = float(np.sum((rp == 1) & (rt == 1)))
            fp_r = float(np.sum((rp == 1) & (rt == 0)))
            fn_r = float(np.sum((rp == 0) & (rt == 1)))
            per_ruler[r_name] = {
                "positives": int(np.sum(rt == 1)),
                "f1": round((2.0 * tp_r) / max(1.0, 2.0 * tp_r + fp_r + fn_r), 4),
            }
        out["per_ruler_f1"] = per_ruler

    return out


def extract_checkpoint_generalization_curve(ckpt_path: Path) -> dict[str, Any]:
    """Extract train vs val loss history from PyTorch checkpoint to audit anti-overfitting."""
    if not ckpt_path.is_file():
        return {}
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    history = payload.get("history", [])
    best_ep = int(payload.get("epoch", 0))
    best_val = float(payload.get("val_loss", 0.0))
    return {
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 4),
        "epochs_ran": len(history),
        "history": [
            {
                "epoch": int(h["epoch"]),
                "train_loss": round(float(h["train_loss"]), 4),
                "val_loss": round(float(h["val_loss"]), 4),
                "gap_val_minus_train": round(float(h["val_loss"]) - float(h["train_loss"]), 4),
            }
            for h in history
        ],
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
            "v15_slices": compute_v15_slices(test_recs, naive_preds),
            "standard_slices": compute_slice_analysis(gt, naive_preds),
        },
    }

    def _calibrate_ref_thr_on_val(v_preds: dict[str, np.ndarray]) -> float:
        if "metric_ref_out" not in v_preds or "ref_anchor_multi_hot" not in val_recs[0]:
            return 0.50
        rl = v_preds["metric_ref_out"][:, :REF_CLASS_DIM]
        rp = 1.0 / (1.0 + np.exp(-np.clip(rl, -30.0, 30.0)))
        rt = np.asarray([r["ref_anchor_multi_hot"] for r in val_recs], dtype=np.int32)
        best_t, best_f = 0.50, -1.0
        for thr in (0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62):
            pred_b = (rp >= thr).astype(np.int32)
            tp = float(np.sum((pred_b == 1) & (rt == 1)))
            fp = float(np.sum((pred_b == 1) & (rt == 0)))
            fn = float(np.sum((pred_b == 0) & (rt == 1)))
            f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
            if f1 > best_f:
                best_f, best_t = f1, thr
        return best_t

    for name, ckpt_path in ckpts.items():
        if not ckpt_path.is_file():
            continue
        val_preds = predict_director_net(ckpt_path, val_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        cal_thr = _calibrate_ref_thr_on_val(val_preds)
        preds = predict_director_net(ckpt_path, test_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        report[name] = {
            "generalization_curve": extract_checkpoint_generalization_curve(ckpt_path),
            "overall_95ci": compute_metrics_with_bootstrap(gt, preds, n_bootstrap=1000, seed=42),
            "v15_slices": compute_v15_slices(test_recs, preds, val_calibrated_thr=cal_thr),
            "standard_slices": compute_slice_analysis(gt, preds),
        }

    DEFAULT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v15_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote v15 (80 poses, 16 rulers) vs v14 benchmark to {out_path}")

    for key in ("naive_baseline", "tigris_director_v14", "tigris_director_v15"):
        if key not in report:
            continue
        ov = report[key]["overall_95ci"]
        ms = report[key]["v15_slices"]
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
        vn_sc = ss.get("geography", {}).get("vietnam_real", {}).get("scene_top1_accuracy", 0.0)
        print(
            f"\n=== {key} ===\n"
            f"  20-Scene Top-1: {sc_t1['point_estimate']*100:.2f}% "
            f"[{sc_t1['ci_95_low']*100:.2f}%, {sc_t1['ci_95_high']*100:.2f}%] | "
            f"Top-3: {ms['scene_top3_accuracy']*100:.2f}% | Vietnam-Real Top-1: {vn_sc*100:.2f}%\n"
            f"  80-Pose ML-Top3: {pose_ml3['point_estimate']*100:.2f}% "
            f"[{pose_ml3['ci_95_low']*100:.2f}%, {pose_ml3['ci_95_high']*100:.2f}%] | "
            f"ML-Top1: {ms['pose_multilabel_top1_accuracy']*100:.2f}%\n"
            f"  New 8 v15 Poses (72..79) Mean Recall@3 / Recall@5: "
            f"{ms['new_8_v15_poses_mean_recall_at_3']*100:.2f}% / {ms['new_8_v15_poses_mean_recall_at_5']*100:.2f}%\n"
            f"  16-Ruler Micro-F1 (@0.50 / Calibrated): "
            f"{ms.get('ref_anchor_micro_f1', 0.0)*100:.2f}% / {ms.get('ref_anchor_calibrated_micro_f1', 0.0)*100:.2f}%\n"
            f"  Height RelErr Overall: {h_err['point_estimate']*100:.2f}% | "
            f"real_human_gt: {real_rel*100:.2f}% | empty_scene: {empty_rel*100:.2f}% | FAR(5-9m): {far_rel*100:.2f}%\n"
            f"  Group Slices: {ms['subject_group_slices']}"
        )


if __name__ == "__main__":
    main()
