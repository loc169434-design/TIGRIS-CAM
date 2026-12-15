"""Held-out `test.jsonl` + `test_v18_scenic.jsonl` + `test_v19_holiday_beach.jsonl` benchmark
comparing Naive vs v15 vs v16 vs v17 vs v18 vs v19.

Evaluates (`ml-best-practices`):
1. Longitudinal `test.jsonl` (`3,033` rows, `1,482` untouched `is_real_human_gt`) with 1,000-round
   Bootstrap 95% confidence intervals across 22 scenes, 100 poses, 16 metric rulers, and height error.
2. Unseen CC scenic holdout `test_v18_scenic.jsonl` (`72` views) to verify zero forgetting of v18
   mountain/floral/view-cafe mastery.
3. Brand-new unseen CC holiday/night/beach holdout `test_v19_holiday_beach.jsonl` (`100%` disjoint
   `source_image_id` and `dHash >= 8` from `train`, `val`, `test`, and `test_v18_scenic`) testing
   `festive_holiday_tet`, `night_city`, `waterfront_beach`, and the 12 new Noel/Ao Dai Tet/Beach poses (`88..99`).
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
from eval.benchmark_v18_pinterest_scenic import compute_v18_pinterest_scenic_metrics
from eval.evaluate_models import (
    DEFAULT_ARTIFACTS_DIR,
    _extract_ground_truth,
    compute_metrics_with_bootstrap,
    compute_slice_analysis,
    predict_director_net,
)
from models.tigris_director_net import (
    POSE_CLASSES,
    REF_CLASS_DIM,
    SCENE_CLASSES,
)
from train.baselines import NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, load_manifest, load_splits_manifests
from train.train_mps import resolve_device

V19_NEW_12_POSES: tuple[str, ...] = POSE_CLASSES[88:]

V19_HOLIDAY_BEACH_SCENES: tuple[str, ...] = (
    "festive_holiday_tet",
    "night_city",
    "waterfront_beach",
)


def compute_v19_holiday_beach_metrics(
    records: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute Recall@3/@5 on the 12 new v19 Noel/Ao Dai Tet/Beach poses (`88..99`) & 3 target scenes."""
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

    pose_to_idx = {str(p): i for i, p in enumerate(POSE_CLASSES)}
    scene_to_idx = {str(s): i for i, s in enumerate(SCENE_CLASSES)}

    pose_detail: dict[str, dict[str, Any]] = {}
    r3_vals: list[float] = []
    r5_vals: list[float] = []
    for pid in V19_NEW_12_POSES:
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
    for sc_name in V19_HOLIDAY_BEACH_SCENES:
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
        "v19_12_poses_mean_recall_at_3": round(float(np.mean(r3_vals)) if r3_vals else 0.0, 4),
        "v19_12_poses_mean_recall_at_5": round(float(np.mean(r5_vals)) if r5_vals else 0.0, 4),
        "v19_12_poses_detail": pose_detail,
        "v19_3_holiday_beach_scenes_detail": scene_detail,
    }


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    train_recs, val_recs, test_recs = load_splits_manifests(DEFAULT_DATA_DIR)
    manifests_dir = Path(DEFAULT_DATA_DIR) / "manifests"
    v18_test_path = manifests_dir / "test_v18_scenic.jsonl"
    v19_test_path = manifests_dir / "test_v19_holiday_beach.jsonl"
    v18_test_recs = load_manifest(v18_test_path) if v18_test_path.is_file() else []
    v19_test_recs = load_manifest(v19_test_path) if v19_test_path.is_file() else []

    gt = _extract_ground_truth(test_recs)
    gt_v18 = _extract_ground_truth(v18_test_recs) if v18_test_recs else None
    gt_v19 = _extract_ground_truth(v19_test_recs) if v19_test_recs else None

    naive = NaiveBaseline().fit(train_recs)
    naive_preds = naive.predict(test_recs)

    ckpts = {
        "tigris_director_v15": ML_TRAINING_ROOT / "checkpoints" / "v15" / "best_director.pt",
        "tigris_director_v16": ML_TRAINING_ROOT / "checkpoints" / "v16" / "best_director.pt",
        "tigris_director_v17": ML_TRAINING_ROOT / "checkpoints" / "v17" / "best_director.pt",
        "tigris_director_v18": ML_TRAINING_ROOT / "checkpoints" / "v18" / "best_director.pt",
        "tigris_director_v19": ML_TRAINING_ROOT / "checkpoints" / "v19" / "best_director.pt",
    }

    report: dict[str, Any] = {
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": REF_CLASS_DIM,
        "split_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test_longitudinal": len(test_recs),
            "test_v18_scenic_cc_holdout": len(v18_test_recs),
            "test_v19_holiday_beach_cc_holdout": len(v19_test_recs),
            "test_real_human_gt_untouched": int(np.sum(gt["is_real_human_gt"])),
        },
        "naive_baseline": {
            "overall_95ci": compute_metrics_with_bootstrap(gt, naive_preds, n_bootstrap=1000, seed=42),
            "core_focus": compute_core_focus_metrics(test_recs, naive_preds),
        },
    }

    for name, ckpt_path in ckpts.items():
        if not ckpt_path.is_file():
            continue
        val_preds = predict_director_net(ckpt_path, val_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        g_thr, pc_thrs = calibrate_ref_thresholds_on_val(val_recs, val_preds)
        preds = predict_director_net(ckpt_path, test_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        entry: dict[str, Any] = {
            "generalization_curve": extract_checkpoint_generalization_curve(ckpt_path),
            "overall_95ci": compute_metrics_with_bootstrap(gt, preds, n_bootstrap=1000, seed=42),
            "v16_slices": compute_v16_slices(
                test_recs,
                preds,
                val_global_thr=g_thr,
                val_per_ruler_thrs=pc_thrs,
            ),
            "core_focus": compute_core_focus_metrics(test_recs, preds),
            "v18_pinterest_focus_test": compute_v18_pinterest_scenic_metrics(test_recs, preds),
            "v19_holiday_beach_focus_test": compute_v19_holiday_beach_metrics(test_recs, preds),
            "standard_slices": compute_slice_analysis(gt, preds),
        }
        if v18_test_recs and gt_v18 is not None:
            v18_preds = predict_director_net(
                ckpt_path, v18_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
            entry["test_v18_scenic_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v18, v18_preds, n_bootstrap=1000, seed=42),
                "v18_pinterest_focus": compute_v18_pinterest_scenic_metrics(v18_test_recs, v18_preds),
            }
        if v19_test_recs and gt_v19 is not None:
            v19_preds = predict_director_net(
                ckpt_path, v19_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
            entry["test_v19_holiday_beach_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v19, v19_preds, n_bootstrap=1000, seed=42),
                "v19_holiday_beach_focus": compute_v19_holiday_beach_metrics(v19_test_recs, v19_preds),
            }
        report[name] = entry

        ov = entry["overall_95ci"]
        cf = entry["core_focus"]
        line = (
            f"[{name}] test.jsonl -> Scene={ov['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
            f"PoseML3={ov['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
            f"Core17-R@3={cf['core_17_poses_mean_recall_at_3']*100:.2f}% | "
            f"HeightRelErr={ov['height_rel_error']['point_estimate']*100:.2f}%"
        )
        if "test_v19_holiday_beach_holdout" in entry:
            h19 = entry["test_v19_holiday_beach_holdout"]
            ho = h19["overall_95ci"]
            hf = h19["v19_holiday_beach_focus"]
            line += (
                f" || v19_CC_Holdout -> Scene={ho['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
                f"PoseML3={ho['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
                f"New12Poses-R@3={hf['v19_12_poses_mean_recall_at_3']*100:.2f}%"
            )
        print(line)

    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v19_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved v19 benchmark report to {out_path}")


if __name__ == "__main__":
    main()
