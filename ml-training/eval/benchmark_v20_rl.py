"""Held-out `test.jsonl` + `test_v19_holiday_beach.jsonl` + `test_v20_1000plus_holdout.jsonl` RL & Supervised Benchmark
comparing Naive Baseline vs TigrisDirectorNet v18 vs v19 vs v20 (GRPO RL).

Evaluates (`ml-best-practices`):
1. 1,000-round Bootstrap 95% confidence intervals across 22 scenes, 100 poses, 16 metric rulers,
   and physical height relative error on `test.jsonl`, `test_v19_holiday_beach.jsonl`, and
   `test_v20_1000plus_holdout.jsonl`.
2. Vectorized `TigrisDirectorRewardEnv` physical + aesthetic RL rewards (`total_reward`,
   `best_of_top3_pose_reward`, `pose_compat`, `metric_scale`, `ground_physics`, `harmony`)
   with 1,000-round Bootstrap 95% CIs on the actual `3x224x224` photographs across all splits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.paths import ML_TRAINING_ROOT
from eval.benchmark_v16_hard_mined import (
    calibrate_ref_thresholds_on_val,
    compute_v16_slices,
    extract_checkpoint_generalization_curve,
)
from eval.benchmark_v17_core_mastery import compute_core_focus_metrics
from eval.benchmark_v18_pinterest_scenic import compute_v18_pinterest_scenic_metrics
from eval.benchmark_v19_holiday_tet_beach import compute_v19_holiday_beach_metrics
from eval.evaluate_models import (
    DEFAULT_ARTIFACTS_DIR,
    _bootstrap_scalar_metric,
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
from train.dataset import DEFAULT_DATA_DIR, DirectorDataset, load_manifest, load_splits_manifests
from train.train_mps import _move_batch_to_device, resolve_device


def extract_rl_history_from_checkpoint(ckpt_path: Path) -> list[dict[str, Any]]:
    """Load `rl_history` metadata from a GRPO checkpoint if present."""
    if not ckpt_path.is_file():
        return []
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rl_hist = payload.get("rl_history")
    return list(rl_hist) if isinstance(rl_hist, list) else []


def evaluate_models_rl_rewards_on_split(
    records: Sequence[dict[str, Any]],
    preds_by_model: dict[str, dict[str, np.ndarray]],
    reward_env: TigrisDirectorRewardEnv,
    data_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    """Decode split images once and compute `TigrisDirectorRewardEnv` 95% Bootstrap CIs for all models."""
    if not records or not preds_by_model:
        return {}

    dataset = DirectorDataset(records, data_dir=data_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    reward_keys = (
        "total_reward",
        "best_of_top3_pose_reward",
        "pose_compat",
        "metric_scale",
        "ground_physics",
        "harmony",
    )
    accum: dict[str, dict[str, list[np.ndarray]]] = {
        m_name: {rk: [] for rk in reward_keys} for m_name in preds_by_model
    }

    offset = 0
    with torch.no_grad():
        for raw_batch in loader:
            bsz = int(raw_batch["image"].shape[0])
            batch = _move_batch_to_device(raw_batch, device)
            clutter_map = reward_env.precompute_head_clutter_map(batch["image"])

            sl = slice(offset, offset + bsz)
            for m_name, preds in preds_by_model.items():
                pose_logits_np = preds["pose_logits"][sl]
                scale_logits_np = preds["shot_scale_logits"][sl]
                cam_reg_np = preds["camera_reg"][sl]

                top1_pose = torch.from_numpy(np.argmax(pose_logits_np, axis=1)).to(device=device, dtype=torch.long)
                top3_poses = torch.from_numpy(np.argsort(pose_logits_np, axis=1)[:, -3:]).to(
                    device=device, dtype=torch.long
                )
                top1_scale = torch.from_numpy(np.argmax(scale_logits_np, axis=1)).to(
                    device=device, dtype=torch.long
                )
                cam_t = torch.from_numpy(cam_reg_np).to(device=device, dtype=torch.float32)
                dz_t = cam_t[:, 2]
                cx_t = cam_t[:, 3]
                cy_t = cam_t[:, 4]
                h_t = cam_t[:, 5]

                greedy_rew = reward_env.compute_reward(
                    batch=batch,
                    pose_k=top1_pose,
                    scale_k=top1_scale,
                    cx_k=cx_t,
                    cy_k=cy_t,
                    h_k=h_t,
                    delta_zoom_k=dz_t,
                    head_clutter_map=clutter_map,
                )

                top3_rew = reward_env.compute_reward(
                    batch=batch,
                    pose_k=top3_poses,
                    scale_k=top1_scale.unsqueeze(1).expand(bsz, 3),
                    cx_k=cx_t.unsqueeze(1).expand(bsz, 3),
                    cy_k=cy_t.unsqueeze(1).expand(bsz, 3),
                    h_k=h_t.unsqueeze(1).expand(bsz, 3),
                    delta_zoom_k=dz_t.unsqueeze(1).expand(bsz, 3),
                    head_clutter_map=clutter_map,
                )
                best_top3 = top3_rew["total_reward"].max(dim=1).values

                for k_sub in ("total_reward", "pose_compat", "metric_scale", "ground_physics", "harmony"):
                    accum[m_name][k_sub].append(greedy_rew[k_sub].detach().cpu().numpy().astype(np.float64))
                accum[m_name]["best_of_top3_pose_reward"].append(
                    best_top3.detach().cpu().numpy().astype(np.float64)
                )

            offset += bsz

    n_samples = len(records)
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_samples, size=(n_bootstrap, n_samples))

    results: dict[str, dict[str, dict[str, float]]] = {}
    for m_name in preds_by_model:
        m_out: dict[str, dict[str, float]] = {}
        for rk in reward_keys:
            arr = np.concatenate(accum[m_name][rk], axis=0)
            m_out[rk] = _bootstrap_scalar_metric(arr, boot_indices)
        results[m_name] = m_out
    return results


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    reward_env = TigrisDirectorRewardEnv().to(device)

    train_recs, val_recs, test_recs = load_splits_manifests(DEFAULT_DATA_DIR)
    manifests_dir = Path(DEFAULT_DATA_DIR) / "manifests"
    v19_test_path = manifests_dir / "test_v19_holiday_beach.jsonl"
    v20_test_path = manifests_dir / "test_v20_1000plus_holdout.jsonl"
    v19_test_recs = load_manifest(v19_test_path) if v19_test_path.is_file() else []
    v20_test_recs = load_manifest(v20_test_path) if v20_test_path.is_file() else []

    gt_test = _extract_ground_truth(test_recs)
    gt_v19 = _extract_ground_truth(v19_test_recs) if v19_test_recs else None
    gt_v20 = _extract_ground_truth(v20_test_recs) if v20_test_recs else None

    naive = NaiveBaseline().fit(train_recs)
    preds_test_all: dict[str, dict[str, np.ndarray]] = {"naive_baseline": naive.predict(test_recs)}
    preds_v19_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v19_test_recs)} if v19_test_recs else {}
    )
    preds_v20_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v20_test_recs)} if v20_test_recs else {}
    )

    ckpts = {
        "tigris_director_v18": ML_TRAINING_ROOT / "checkpoints" / "v18" / "best_director.pt",
        "tigris_director_v19": ML_TRAINING_ROOT / "checkpoints" / "v19" / "best_director.pt",
        "tigris_director_v20": ML_TRAINING_ROOT / "checkpoints" / "v20" / "best_director.pt",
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
        report[name] = entry

        ov = entry["overall_95ci"]
        rw = entry["rl_reward_95ci"]
        line = (
            f"[{name}] test.jsonl -> Scene={ov['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
            f"PoseML3={ov['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
            f"HeightRelErr={ov['height_rel_error']['point_estimate']*100:.2f}% | "
            f"RL_R={rw['total_reward']['point_estimate']:.4f} (Top3={rw['best_of_top3_pose_reward']['point_estimate']:.4f})"
        )
        if "test_v19_holiday_beach_holdout" in entry:
            h19 = entry["test_v19_holiday_beach_holdout"]
            line += (
                f" || v19_Holdout -> Scene={h19['overall_95ci']['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
                f"PoseML3={h19['overall_95ci']['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
                f"RL_R={h19['rl_reward_95ci']['total_reward']['point_estimate']:.4f}"
            )
        if "test_v20_1000plus_holdout" in entry:
            h20 = entry["test_v20_1000plus_holdout"]
            line += (
                f" || v20_1000plus_Holdout -> Scene={h20['overall_95ci']['scene_top1_accuracy']['point_estimate']*100:.2f}% | "
                f"PoseML3={h20['overall_95ci']['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% | "
                f"HeightRelErr={h20['overall_95ci']['height_rel_error']['point_estimate']*100:.2f}% | "
                f"RL_R={h20['rl_reward_95ci']['total_reward']['point_estimate']:.4f}"
            )
        print(line)

    if "tigris_director_v19" in report and "tigris_director_v20" in report:
        e19 = report["tigris_director_v19"]
        e20 = report["tigris_director_v20"]
        comp_summary: dict[str, Any] = {
            "test_longitudinal_delta_v20_minus_v19": {
                "mean_rl_reward_delta": round(
                    e20["rl_reward_95ci"]["total_reward"]["point_estimate"]
                    - e19["rl_reward_95ci"]["total_reward"]["point_estimate"],
                    5,
                ),
                "best_of_top3_rl_reward_delta": round(
                    e20["rl_reward_95ci"]["best_of_top3_pose_reward"]["point_estimate"]
                    - e19["rl_reward_95ci"]["best_of_top3_pose_reward"]["point_estimate"],
                    5,
                ),
                "scene_top1_delta": round(
                    e20["overall_95ci"]["scene_top1_accuracy"]["point_estimate"]
                    - e19["overall_95ci"]["scene_top1_accuracy"]["point_estimate"],
                    5,
                ),
                "pose_multilabel_top3_delta": round(
                    e20["overall_95ci"]["pose_multilabel_top3_accuracy"]["point_estimate"]
                    - e19["overall_95ci"]["pose_multilabel_top3_accuracy"]["point_estimate"],
                    5,
                ),
                "height_rel_error_delta": round(
                    e20["overall_95ci"]["height_rel_error"]["point_estimate"]
                    - e19["overall_95ci"]["height_rel_error"]["point_estimate"],
                    5,
                ),
            }
        }
        if "test_v20_1000plus_holdout" in e19 and "test_v20_1000plus_holdout" in e20:
            h19_20 = e19["test_v20_1000plus_holdout"]
            h20_20 = e20["test_v20_1000plus_holdout"]
            comp_summary["test_v20_1000plus_holdout_delta_v20_minus_v19"] = {
                "mean_rl_reward_delta": round(
                    h20_20["rl_reward_95ci"]["total_reward"]["point_estimate"]
                    - h19_20["rl_reward_95ci"]["total_reward"]["point_estimate"],
                    5,
                ),
                "best_of_top3_rl_reward_delta": round(
                    h20_20["rl_reward_95ci"]["best_of_top3_pose_reward"]["point_estimate"]
                    - h19_20["rl_reward_95ci"]["best_of_top3_pose_reward"]["point_estimate"],
                    5,
                ),
                "scene_top1_delta": round(
                    h20_20["overall_95ci"]["scene_top1_accuracy"]["point_estimate"]
                    - h19_20["overall_95ci"]["scene_top1_accuracy"]["point_estimate"],
                    5,
                ),
                "pose_multilabel_top3_delta": round(
                    h20_20["overall_95ci"]["pose_multilabel_top3_accuracy"]["point_estimate"]
                    - h19_20["overall_95ci"]["pose_multilabel_top3_accuracy"]["point_estimate"],
                    5,
                ),
                "height_rel_error_delta": round(
                    h20_20["overall_95ci"]["height_rel_error"]["point_estimate"]
                    - h19_20["overall_95ci"]["height_rel_error"]["point_estimate"],
                    5,
                ),
            }
        report["v20_vs_v19_summary"] = comp_summary

    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v20_rl_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved v20 RL benchmark report to {out_path}")


if __name__ == "__main__":
    main()
