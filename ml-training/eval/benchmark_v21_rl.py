"""Held-out `test.jsonl` + `test_v19_holiday_beach.jsonl` + `test_v20_1000plus_holdout.jsonl` + `test_v21_1000plus_holdout.jsonl`
RL & Supervised Benchmark comparing Naive Baseline vs TigrisDirectorNet v19 vs v20 vs v21 (Curriculum GRPO RL).

Evaluates (`ml-best-practices`):
1. 1,000-round Bootstrap 95% confidence intervals across 22 scenes, 100 poses, 16 metric rulers,
   and physical height relative error across all four longitudinal & unseen holdout splits.
2. Vectorized `TigrisDirectorRewardEnv` physical + aesthetic RL rewards (`total_reward`,
   `best_of_top3_pose_reward`, `pose_compat`, `metric_scale`, `ground_physics`, `harmony`)
   with 1,000-round Bootstrap 95% CIs on the actual `3x224x224` photographs across all splits.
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
from eval.benchmark_v19_holiday_tet_beach import compute_v19_holiday_beach_metrics
from eval.benchmark_v20_rl import (
    evaluate_models_rl_rewards_on_split,
    extract_rl_history_from_checkpoint,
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
    REF_CLASS_DIM,
    SCENE_CLASSES,
)
from rl.reward_env import TigrisDirectorRewardEnv
from train.baselines import NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, load_manifest, load_splits_manifests
from train.train_mps import resolve_device


def _compute_pair_delta(entry_new: dict[str, Any], entry_old: dict[str, Any]) -> dict[str, float]:
    return {
        "mean_rl_reward_delta": round(
            entry_new["rl_reward_95ci"]["total_reward"]["point_estimate"]
            - entry_old["rl_reward_95ci"]["total_reward"]["point_estimate"],
            5,
        ),
        "best_of_top3_rl_reward_delta": round(
            entry_new["rl_reward_95ci"]["best_of_top3_pose_reward"]["point_estimate"]
            - entry_old["rl_reward_95ci"]["best_of_top3_pose_reward"]["point_estimate"],
            5,
        ),
        "scene_top1_delta": round(
            entry_new["overall_95ci"]["scene_top1_accuracy"]["point_estimate"]
            - entry_old["overall_95ci"]["scene_top1_accuracy"]["point_estimate"],
            5,
        ),
        "pose_multilabel_top3_delta": round(
            entry_new["overall_95ci"]["pose_multilabel_top3_accuracy"]["point_estimate"]
            - entry_old["overall_95ci"]["pose_multilabel_top3_accuracy"]["point_estimate"],
            5,
        ),
        "height_rel_error_delta": round(
            entry_new["overall_95ci"]["height_rel_error"]["point_estimate"]
            - entry_old["overall_95ci"]["height_rel_error"]["point_estimate"],
            5,
        ),
    }


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    reward_env = TigrisDirectorRewardEnv().to(device)

    train_recs, val_recs, test_recs = load_splits_manifests(DEFAULT_DATA_DIR)
    manifests_dir = Path(DEFAULT_DATA_DIR) / "manifests"
    v19_test_path = manifests_dir / "test_v19_holiday_beach.jsonl"
    v20_test_path = manifests_dir / "test_v20_1000plus_holdout.jsonl"
    v21_test_path = manifests_dir / "test_v21_1000plus_holdout.jsonl"

    v19_test_recs = load_manifest(v19_test_path) if v19_test_path.is_file() else []
    v20_test_recs = load_manifest(v20_test_path) if v20_test_path.is_file() else []
    v21_test_recs = load_manifest(v21_test_path) if v21_test_path.is_file() else []

    gt_test = _extract_ground_truth(test_recs)
    gt_v19 = _extract_ground_truth(v19_test_recs) if v19_test_recs else None
    gt_v20 = _extract_ground_truth(v20_test_recs) if v20_test_recs else None
    gt_v21 = _extract_ground_truth(v21_test_recs) if v21_test_recs else None

    naive = NaiveBaseline().fit(train_recs)
    preds_test_all: dict[str, dict[str, np.ndarray]] = {"naive_baseline": naive.predict(test_recs)}
    preds_v19_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v19_test_recs)} if v19_test_recs else {}
    )
    preds_v20_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v20_test_recs)} if v20_test_recs else {}
    )
    preds_v21_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v21_test_recs)} if v21_test_recs else {}
    )

    ckpts = {
        "tigris_director_v19": ML_TRAINING_ROOT / "checkpoints" / "v19" / "best_director.pt",
        "tigris_director_v20": ML_TRAINING_ROOT / "checkpoints" / "v20" / "best_director.pt",
        "tigris_director_v21": ML_TRAINING_ROOT / "checkpoints" / "v21" / "best_director.pt",
    }

    val_thresholds: dict[str, tuple[float, list[float]]] = {}
    for name, ckpt_path in ckpts.items():
        if not ckpt_path.is_file():
            continue
        val_preds = predict_director_net(ckpt_path, val_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        val_thresholds[name] = calibrate_ref_thresholds_on_val(val_recs, val_preds)
        preds_test_all[name] = predict_director_net(ckpt_path, test_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        if v19_test_recs:
            preds_v19_all[name] = predict_director_net(
                ckpt_path, v19_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
        if v20_test_recs:
            preds_v20_all[name] = predict_director_net(
                ckpt_path, v20_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
        if v21_test_recs:
            preds_v21_all[name] = predict_director_net(
                ckpt_path, v21_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )

    rl_test_all = evaluate_models_rl_rewards_on_split(
        test_recs, preds_test_all, reward_env, DEFAULT_DATA_DIR, device
    )
    rl_v19_all = (
        evaluate_models_rl_rewards_on_split(v19_test_recs, preds_v19_all, reward_env, DEFAULT_DATA_DIR, device)
        if v19_test_recs
        else {}
    )
    rl_v20_all = (
        evaluate_models_rl_rewards_on_split(v20_test_recs, preds_v20_all, reward_env, DEFAULT_DATA_DIR, device)
        if v20_test_recs
        else {}
    )
    rl_v21_all = (
        evaluate_models_rl_rewards_on_split(v21_test_recs, preds_v21_all, reward_env, DEFAULT_DATA_DIR, device)
        if v21_test_recs
        else {}
    )

    report: dict[str, Any] = {
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": REF_CLASS_DIM,
        "split_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test_longitudinal": len(test_recs),
            "test_v19_holiday_beach_cc_holdout": len(v19_test_recs),
            "test_v20_1000plus_cc_holdout": len(v20_test_recs),
            "test_v21_1000plus_cc_holdout": len(v21_test_recs),
            "test_real_human_gt_untouched": int(np.sum(gt_test["is_real_human_gt"])),
        },
        "naive_baseline": {
            "overall_95ci": compute_metrics_with_bootstrap(
                gt_test, preds_test_all["naive_baseline"], n_bootstrap=1000, seed=42
            ),
            "rl_reward_95ci": rl_test_all["naive_baseline"],
            "core_focus": compute_core_focus_metrics(test_recs, preds_test_all["naive_baseline"]),
        },
    }
    if v19_test_recs and gt_v19 is not None:
        report["naive_baseline"]["test_v19_holiday_beach_holdout"] = {
            "overall_95ci": compute_metrics_with_bootstrap(
                gt_v19, preds_v19_all["naive_baseline"], n_bootstrap=1000, seed=42
            ),
            "rl_reward_95ci": rl_v19_all["naive_baseline"],
        }
    if v20_test_recs and gt_v20 is not None:
        report["naive_baseline"]["test_v20_1000plus_holdout"] = {
            "overall_95ci": compute_metrics_with_bootstrap(
                gt_v20, preds_v20_all["naive_baseline"], n_bootstrap=1000, seed=42
            ),
            "rl_reward_95ci": rl_v20_all["naive_baseline"],
        }
    if v21_test_recs and gt_v21 is not None:
        report["naive_baseline"]["test_v21_1000plus_holdout"] = {
            "overall_95ci": compute_metrics_with_bootstrap(
                gt_v21, preds_v21_all["naive_baseline"], n_bootstrap=1000, seed=42
            ),
            "rl_reward_95ci": rl_v21_all["naive_baseline"],
        }

    for name, ckpt_path in ckpts.items():
        if name not in preds_test_all:
            continue
        preds = preds_test_all[name]
        g_thr, pc_thrs = val_thresholds[name]
        entry: dict[str, Any] = {
            "generalization_curve": extract_checkpoint_generalization_curve(ckpt_path),
            "rl_training_history": extract_rl_history_from_checkpoint(ckpt_path),
            "overall_95ci": compute_metrics_with_bootstrap(gt_test, preds, n_bootstrap=1000, seed=42),
            "rl_reward_95ci": rl_test_all[name],
            "v16_slices": compute_v16_slices(
                test_recs,
                preds,
                val_global_thr=g_thr,
                val_per_ruler_thrs=pc_thrs,
            ),
            "core_focus": compute_core_focus_metrics(test_recs, preds),
            "v18_pinterest_focus_test": compute_v18_pinterest_scenic_metrics(test_recs, preds),
            "v19_holiday_beach_focus_test": compute_v19_holiday_beach_metrics(test_recs, preds),
            "standard_slices": compute_slice_analysis(gt_test, preds),
        }
        if v19_test_recs and gt_v19 is not None:
            v19_preds = preds_v19_all[name]
            entry["test_v19_holiday_beach_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v19, v19_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v19_all[name],
                "v19_holiday_beach_focus": compute_v19_holiday_beach_metrics(v19_test_recs, v19_preds),
            }
        if v20_test_recs and gt_v20 is not None:
            v20_preds = preds_v20_all[name]
            entry["test_v20_1000plus_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v20, v20_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v20_all[name],
                "v19_holiday_beach_focus": compute_v19_holiday_beach_metrics(v20_test_recs, v20_preds),
                "standard_slices": compute_slice_analysis(gt_v20, v20_preds),
            }
        if v21_test_recs and gt_v21 is not None:
            v21_preds = preds_v21_all[name]
            entry["test_v21_1000plus_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v21, v21_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v21_all[name],
                "v19_holiday_beach_focus": compute_v19_holiday_beach_metrics(v21_test_recs, v21_preds),
                "standard_slices": compute_slice_analysis(gt_v21, v21_preds),
            }
        report[name] = entry

        ov = entry["overall_95ci"]
        rw = entry["rl_reward_95ci"]
        line = (
            f"[{name}] test.jsonl -> Scene={ov['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
            f"PoseML3={ov['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
            f"HeightRelErr={ov['height_rel_error']['point_estimate']*100:.2f}% | "
            f"RL_R={rw['total_reward']['point_estimate']:.4f} (Top3={rw['best_of_top3_pose_reward']['point_estimate']:.4f})"
        )
        for holdout_key, label in (
            ("test_v19_holiday_beach_holdout", "v19_Holdout"),
            ("test_v20_1000plus_holdout", "v20_Holdout"),
            ("test_v21_1000plus_holdout", "v21_Holdout"),
        ):
            if holdout_key in entry:
                hk = entry[holdout_key]
                line += (
                    f" || {label} -> Scene={hk['overall_95ci']['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
                    f"PoseML3={hk['overall_95ci']['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
                    f"HeightRelErr={hk['overall_95ci']['height_rel_error']['point_estimate']*100:.2f}% | "
                    f"RL_R={hk['rl_reward_95ci']['total_reward']['point_estimate']:.4f}"
                )
        print(line)

    if "tigris_director_v21" in report:
        e21 = report["tigris_director_v21"]
        for base_tag, base_name in (("v20", "tigris_director_v20"), ("v19", "tigris_director_v19")):
            if base_name not in report:
                continue
            eb = report[base_name]
            comp_summary: dict[str, Any] = {
                f"test_longitudinal_delta_v21_minus_{base_tag}": _compute_pair_delta(e21, eb),
            }
            for holdout_key in (
                "test_v19_holiday_beach_holdout",
                "test_v20_1000plus_holdout",
                "test_v21_1000plus_holdout",
            ):
                if holdout_key in e21 and holdout_key in eb:
                    comp_summary[f"{holdout_key}_delta_v21_minus_{base_tag}"] = _compute_pair_delta(
                        e21[holdout_key], eb[holdout_key]
                    )
            report[f"v21_vs_{base_tag}_summary"] = comp_summary

    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v21_rl_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved v21 Curriculum GRPO RL benchmark report to {out_path}")


if __name__ == "__main__":
    main()
