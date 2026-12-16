"""Held-out `test.jsonl` + `test_v21` + `test_v22_hard_holdout` + `test_v23_10k_holdout.jsonl` RL & Supervised Benchmark
comparing Naive Baseline vs TigrisDirectorNet v20 vs v21 vs v22 vs v23 (Log-Scale Far-Depth & HIM/DUO Group-Balanced GRPO+DPO RL).

Evaluates (`ml-best-practices`):
1. 1,000-round Bootstrap 95% confidence intervals across 22 scenes, 104 poses, 16 metric rulers,
   and physical height relative error across longitudinal `test.jsonl`, `test_v20`, `test_v21`,
   `test_v22_hard_holdout.jsonl`, and `test_v23_10k_holdout.jsonl` (`320` unseen views from `160` unseen `v23` CC photos
   explicitly stratified across `FAR` `6m..12m` depth `h_gt in 0.17..0.30`, `MID`, `NEAR`, `HIM` & `DUO` & `HER` & `CREW`,
   handheld tilted `|roll| in 9°..16°`, and steep ground/sky angles).
2. Vectorized `TigrisDirectorRewardEnv` v23 Symmetric Log-Scale Far-Depth, Hero-Scene & Extreme-Pitch RL rewards
   (`total_reward`, `best_of_top3_pose_reward`, `pose_compat`, `metric_scale`, `ground_physics`, `harmony`, `hero_scene`)
   with 1,000-round Bootstrap 95% CIs on actual `3x224x224` photographs across all splits.
3. Dedicated bottleneck slice audit (`v23_bottleneck_slices`) quantifying `FAR` (`h_gt <= 0.32` & `< 0.36`) height error
   and over-prediction elimination, `HIM` & `DUO` Pose@3 / MultiLabel-Pose@3 accuracy gains, and handheld roll-tilt
   (`|roll| > 8°`) leveling & pose accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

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
from eval.benchmark_v20_rl import extract_rl_history_from_checkpoint
from eval.benchmark_v22_rl import (
    compute_v22_deadzone_hard_slices,
    evaluate_v22_models_rl_rewards_on_split,
)
from eval.evaluate_models import (
    DEFAULT_ARTIFACTS_DIR,
    SUBJECT_GROUP_NAMES,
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
from rl.reward_env import FAR_DEPTH_MAX_H, SYMMETRIC_LOG_H_MIN, TigrisDirectorRewardEnv
from train.baselines import NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, load_manifest, load_splits_manifests
from train.train_mps import resolve_device


def compute_v23_bottleneck_slices(
    records: Sequence[dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit the 3 target v23 bottlenecks: FAR (`h_gt <= 0.32` / `< 0.36`), `HIM`/`DUO` pose accuracy, & tilted `|roll| > 8°`."""
    if not records:
        return {}

    gt = _extract_ground_truth(records)
    reg_pred = preds["camera_reg"]
    reg_true = gt["camera_reg_target"]
    h_pred = np.clip(reg_pred[:, 5], 0.08, 0.98).astype(np.float64)
    h_true = np.clip(reg_true[:, 5], 0.08, 0.98).astype(np.float64)
    foot_pred = reg_pred[:, 4].astype(np.float64) + 0.5 * h_pred
    foot_true = reg_true[:, 4].astype(np.float64) + 0.5 * h_true

    scene_pred = np.argmax(preds["scene_logits"], axis=1)
    top3_poses = np.argsort(preds["pose_logits"], axis=1)[:, -3:]
    pose_mh = gt["pose_multi_hot"]
    prim_pose = gt["primary_pose_index"]
    abs_roll = np.abs(gt["roll_deg"])

    def _summarize_mask(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0}
        idxs = np.where(mask)[0]
        hp = h_pred[idxs]
        ht = h_true[idxs]
        h_mae = float(np.mean(np.abs(hp - ht)))
        h_rel = float(np.mean(np.abs(hp - ht) / np.maximum(0.12, ht)))
        sym_log_mae = float(
            np.mean(np.abs(np.log(np.maximum(SYMMETRIC_LOG_H_MIN, hp) / np.maximum(SYMMETRIC_LOG_H_MIN, ht))))
        )
        foot_mae = float(np.mean(np.abs(foot_pred[idxs] - foot_true[idxs])))
        overpred_040 = float(np.mean(hp > 0.40))
        pose_top3 = float(np.mean([1.0 if int(prim_pose[i]) in top3_poses[i] else 0.0 for i in idxs]))
        pose_ml3 = float(np.mean([1.0 if np.any(pose_mh[i, top3_poses[i]] > 0.5) else 0.0 for i in idxs]))
        sc_top1 = float(np.mean(scene_pred[idxs] == gt["scene_index"][idxs]))
        roll_mae = float(np.mean(np.abs(reg_pred[idxs, 1] - reg_true[idxs, 1])))
        return {
            "count": cnt,
            "pose_top3_accuracy": round(pose_top3, 4),
            "pose_multilabel_top3_accuracy": round(pose_ml3, 4),
            "scene_top1_accuracy": round(sc_top1, 4),
            "height_mae": round(h_mae, 5),
            "height_rel_error": round(h_rel, 5),
            "symmetric_log_height_mae": round(sym_log_mae, 5),
            "foot_ground_mae": round(foot_mae, 5),
            "overpredict_h_gt_040_rate": round(overpred_040, 4),
            "angle_roll_mae_deg": round(roll_mae, 5),
        }

    out: dict[str, Any] = {
        "far_depth_h_le_032": _summarize_mask(h_true <= FAR_DEPTH_MAX_H),
        "far_bucket_h_lt_036": _summarize_mask(h_true < 0.36),
        "mid_bucket_036_to_062": _summarize_mask((h_true >= 0.36) & (h_true <= 0.62)),
        "near_bucket_gt_062": _summarize_mask(h_true > 0.62),
        "handheld_tilted_abs_roll_gt_8": _summarize_mask(abs_roll > 8.0),
        "level_abs_roll_le_5": _summarize_mask(abs_roll <= 5.0),
        "subject_groups": {
            g_name: _summarize_mask(gt["subject_group_code"] == g_idx)
            for g_idx, g_name in enumerate(SUBJECT_GROUP_NAMES)
        },
        "extreme_pitch_and_hero": compute_v22_deadzone_hard_slices(records, preds),
    }
    return out


def _compute_pair_delta(entry_new: dict[str, Any], entry_old: dict[str, Any]) -> dict[str, float]:
    delta: dict[str, float] = {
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
        "metric_scale_reward_delta": round(
            entry_new["rl_reward_95ci"]["metric_scale"]["point_estimate"]
            - entry_old["rl_reward_95ci"]["metric_scale"]["point_estimate"],
            5,
        ),
        "scene_top1_delta": round(
            entry_new["overall_95ci"]["scene_top1_accuracy"]["point_estimate"]
            - entry_old["overall_95ci"]["scene_top1_accuracy"]["point_estimate"],
            5,
        ),
        "pose_top3_delta": round(
            entry_new["overall_95ci"]["pose_top3_accuracy"]["point_estimate"]
            - entry_old["overall_95ci"]["pose_top3_accuracy"]["point_estimate"],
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
    b_new = entry_new.get("v23_bottleneck_slices", {})
    b_old = entry_old.get("v23_bottleneck_slices", {})
    if b_new and b_old:
        if b_new.get("far_depth_h_le_032", {}).get("count", 0) > 0:
            delta["far_h_le_032_height_rel_error_delta"] = round(
                b_new["far_depth_h_le_032"]["height_rel_error"] - b_old["far_depth_h_le_032"]["height_rel_error"],
                5,
            )
        if b_new.get("far_bucket_h_lt_036", {}).get("count", 0) > 0:
            delta["far_bucket_height_rel_error_delta"] = round(
                b_new["far_bucket_h_lt_036"]["height_rel_error"] - b_old["far_bucket_h_lt_036"]["height_rel_error"],
                5,
            )
        sg_new = b_new.get("subject_groups", {})
        sg_old = b_old.get("subject_groups", {})
        for grp in ("HIM", "DUO", "HER"):
            if sg_new.get(grp, {}).get("count", 0) > 0 and sg_old.get(grp, {}).get("count", 0) > 0:
                delta[f"{grp.lower()}_pose_top3_delta"] = round(
                    sg_new[grp]["pose_top3_accuracy"] - sg_old[grp]["pose_top3_accuracy"],
                    5,
                )
                delta[f"{grp.lower()}_pose_ml3_delta"] = round(
                    sg_new[grp]["pose_multilabel_top3_accuracy"] - sg_old[grp]["pose_multilabel_top3_accuracy"],
                    5,
                )
        if b_new.get("handheld_tilted_abs_roll_gt_8", {}).get("count", 0) > 0:
            delta["tilted_roll_pose_ml3_delta"] = round(
                b_new["handheld_tilted_abs_roll_gt_8"]["pose_multilabel_top3_accuracy"]
                - b_old["handheld_tilted_abs_roll_gt_8"]["pose_multilabel_top3_accuracy"],
                5,
            )
    return delta


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    reward_env = TigrisDirectorRewardEnv().to(device)

    train_recs, val_recs, test_recs = load_splits_manifests(DEFAULT_DATA_DIR)
    manifests_dir = Path(DEFAULT_DATA_DIR) / "manifests"
    v20_test_path = manifests_dir / "test_v20_1000plus_holdout.jsonl"
    v21_test_path = manifests_dir / "test_v21_1000plus_holdout.jsonl"
    v22_test_path = manifests_dir / "test_v22_hard_holdout.jsonl"
    v23_test_path = manifests_dir / "test_v23_10k_holdout.jsonl"

    v20_test_recs = load_manifest(v20_test_path) if v20_test_path.is_file() else []
    v21_test_recs = load_manifest(v21_test_path) if v21_test_path.is_file() else []
    v22_test_recs = load_manifest(v22_test_path) if v22_test_path.is_file() else []
    v23_test_recs = load_manifest(v23_test_path) if v23_test_path.is_file() else []

    gt_test = _extract_ground_truth(test_recs)
    gt_v20 = _extract_ground_truth(v20_test_recs) if v20_test_recs else None
    gt_v21 = _extract_ground_truth(v21_test_recs) if v21_test_recs else None
    gt_v22 = _extract_ground_truth(v22_test_recs) if v22_test_recs else None
    gt_v23 = _extract_ground_truth(v23_test_recs) if v23_test_recs else None

    naive = NaiveBaseline().fit(train_recs)
    preds_test_all: dict[str, dict[str, np.ndarray]] = {"naive_baseline": naive.predict(test_recs)}
    preds_v20_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v20_test_recs)} if v20_test_recs else {}
    )
    preds_v21_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v21_test_recs)} if v21_test_recs else {}
    )
    preds_v22_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v22_test_recs)} if v22_test_recs else {}
    )
    preds_v23_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v23_test_recs)} if v23_test_recs else {}
    )

    ckpts = {
        "tigris_director_v20": ML_TRAINING_ROOT / "checkpoints" / "v20" / "best_director.pt",
        "tigris_director_v21": ML_TRAINING_ROOT / "checkpoints" / "v21" / "best_director.pt",
        "tigris_director_v22": ML_TRAINING_ROOT / "checkpoints" / "v22" / "best_director.pt",
        "tigris_director_v23": ML_TRAINING_ROOT / "checkpoints" / "v23" / "best_director.pt",
    }

    val_thresholds: dict[str, tuple[float, list[float]]] = {}
    for name, ckpt_path in ckpts.items():
        if not ckpt_path.is_file():
            continue
        val_preds = predict_director_net(ckpt_path, val_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        val_thresholds[name] = calibrate_ref_thresholds_on_val(val_recs, val_preds)
        preds_test_all[name] = predict_director_net(ckpt_path, test_recs, data_dir=DEFAULT_DATA_DIR, device=device)
        if v20_test_recs:
            preds_v20_all[name] = predict_director_net(
                ckpt_path, v20_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
        if v21_test_recs:
            preds_v21_all[name] = predict_director_net(
                ckpt_path, v21_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
        if v22_test_recs:
            preds_v22_all[name] = predict_director_net(
                ckpt_path, v22_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )
        if v23_test_recs:
            preds_v23_all[name] = predict_director_net(
                ckpt_path, v23_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )

    rl_test_all = evaluate_v22_models_rl_rewards_on_split(
        test_recs, preds_test_all, reward_env, DEFAULT_DATA_DIR, device
    )
    rl_v20_all = (
        evaluate_v22_models_rl_rewards_on_split(v20_test_recs, preds_v20_all, reward_env, DEFAULT_DATA_DIR, device)
        if v20_test_recs
        else {}
    )
    rl_v21_all = (
        evaluate_v22_models_rl_rewards_on_split(v21_test_recs, preds_v21_all, reward_env, DEFAULT_DATA_DIR, device)
        if v21_test_recs
        else {}
    )
    rl_v22_all = (
        evaluate_v22_models_rl_rewards_on_split(v22_test_recs, preds_v22_all, reward_env, DEFAULT_DATA_DIR, device)
        if v22_test_recs
        else {}
    )
    rl_v23_all = (
        evaluate_v22_models_rl_rewards_on_split(v23_test_recs, preds_v23_all, reward_env, DEFAULT_DATA_DIR, device)
        if v23_test_recs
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
            "test_v20_1000plus_cc_holdout": len(v20_test_recs),
            "test_v21_1000plus_cc_holdout": len(v21_test_recs),
            "test_v22_hard_holdout": len(v22_test_recs),
            "test_v23_10k_holdout": len(v23_test_recs),
            "test_real_human_gt_untouched": int(np.sum(gt_test["is_real_human_gt"])),
        },
        "naive_baseline": {
            "overall_95ci": compute_metrics_with_bootstrap(
                gt_test, preds_test_all["naive_baseline"], n_bootstrap=1000, seed=42
            ),
            "rl_reward_95ci": rl_test_all["naive_baseline"],
            "core_focus": compute_core_focus_metrics(test_recs, preds_test_all["naive_baseline"]),
            "v23_bottleneck_slices": compute_v23_bottleneck_slices(test_recs, preds_test_all["naive_baseline"]),
        },
    }
    for key_label, recs_h, gt_h, preds_h, rl_h in (
        ("test_v20_1000plus_holdout", v20_test_recs, gt_v20, preds_v20_all, rl_v20_all),
        ("test_v21_1000plus_holdout", v21_test_recs, gt_v21, preds_v21_all, rl_v21_all),
        ("test_v22_hard_holdout", v22_test_recs, gt_v22, preds_v22_all, rl_v22_all),
        ("test_v23_10k_holdout", v23_test_recs, gt_v23, preds_v23_all, rl_v23_all),
    ):
        if recs_h and gt_h is not None:
            report["naive_baseline"][key_label] = {
                "overall_95ci": compute_metrics_with_bootstrap(
                    gt_h, preds_h["naive_baseline"], n_bootstrap=1000, seed=42
                ),
                "rl_reward_95ci": rl_h["naive_baseline"],
                "v23_bottleneck_slices": compute_v23_bottleneck_slices(recs_h, preds_h["naive_baseline"]),
            }
            if key_label == "test_v22_hard_holdout":
                report["naive_baseline"][key_label]["v22_deadzone_slices"] = compute_v22_deadzone_hard_slices(
                    recs_h, preds_h["naive_baseline"]
                )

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
            "v23_bottleneck_slices": compute_v23_bottleneck_slices(test_recs, preds),
        }
        if v20_test_recs and gt_v20 is not None:
            v20_preds = preds_v20_all[name]
            entry["test_v20_1000plus_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v20, v20_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v20_all[name],
                "standard_slices": compute_slice_analysis(gt_v20, v20_preds),
                "v23_bottleneck_slices": compute_v23_bottleneck_slices(v20_test_recs, v20_preds),
            }
        if v21_test_recs and gt_v21 is not None:
            v21_preds = preds_v21_all[name]
            entry["test_v21_1000plus_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v21, v21_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v21_all[name],
                "standard_slices": compute_slice_analysis(gt_v21, v21_preds),
                "v23_bottleneck_slices": compute_v23_bottleneck_slices(v21_test_recs, v21_preds),
            }
        if v22_test_recs and gt_v22 is not None:
            v22_preds = preds_v22_all[name]
            entry["test_v22_hard_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v22, v22_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v22_all[name],
                "v22_deadzone_slices": compute_v22_deadzone_hard_slices(v22_test_recs, v22_preds),
                "standard_slices": compute_slice_analysis(gt_v22, v22_preds),
                "v23_bottleneck_slices": compute_v23_bottleneck_slices(v22_test_recs, v22_preds),
            }
        if v23_test_recs and gt_v23 is not None:
            v23_preds = preds_v23_all[name]
            entry["test_v23_10k_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v23, v23_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v23_all[name],
                "v22_deadzone_slices": compute_v22_deadzone_hard_slices(v23_test_recs, v23_preds),
                "standard_slices": compute_slice_analysis(gt_v23, v23_preds),
                "v23_bottleneck_slices": compute_v23_bottleneck_slices(v23_test_recs, v23_preds),
            }
        report[name] = entry

        ov = entry["overall_95ci"]
        rw = entry["rl_reward_95ci"]
        line = (
            f"[{name}] test.jsonl -> Scene={ov['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
            f"PoseML3={ov['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
            f"HeightRelErr={ov['height_rel_error']['point_estimate']*100:.2f}% | "
            f"RL_R={rw['total_reward']['point_estimate']:.4f}"
        )
        for holdout_key, label in (
            ("test_v21_1000plus_holdout", "v21"),
            ("test_v22_hard_holdout", "v22_Hard"),
            ("test_v23_10k_holdout", "v23_10k"),
        ):
            if holdout_key in entry:
                hk = entry[holdout_key]
                far_sl = hk.get("v23_bottleneck_slices", {}).get("far_depth_h_le_032", {})
                far_str = (
                    f" (FAR_Err={far_sl['height_rel_error']*100:.2f}%)" if far_sl.get("count", 0) > 0 else ""
                )
                line += (
                    f" || {label} -> Scene={hk['overall_95ci']['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
                    f"PoseML3={hk['overall_95ci']['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
                    f"HRelErr={hk['overall_95ci']['height_rel_error']['point_estimate']*100:.2f}%{far_str} | "
                    f"RL_R={hk['rl_reward_95ci']['total_reward']['point_estimate']:.4f}"
                )
        print(line)

    if "tigris_director_v23" in report:
        e23 = report["tigris_director_v23"]
        for base_tag, base_name in (
            ("v22", "tigris_director_v22"),
            ("v21", "tigris_director_v21"),
            ("v20", "tigris_director_v20"),
        ):
            if base_name not in report:
                continue
            eb = report[base_name]
            comp_summary: dict[str, Any] = {
                f"test_longitudinal_delta_v23_minus_{base_tag}": _compute_pair_delta(e23, eb),
            }
            for holdout_key in (
                "test_v20_1000plus_holdout",
                "test_v21_1000plus_holdout",
                "test_v22_hard_holdout",
                "test_v23_10k_holdout",
            ):
                if holdout_key in e23 and holdout_key in eb:
                    comp_summary[f"{holdout_key}_delta_v23_minus_{base_tag}"] = _compute_pair_delta(
                        e23[holdout_key], eb[holdout_key]
                    )
            report[f"v23_vs_{base_tag}_summary"] = comp_summary

    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v23_rl_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved v23 Far-Depth Log-Scale & HIM/DUO GRPO+DPO RL benchmark report to {out_path}")


if __name__ == "__main__":
    main()
