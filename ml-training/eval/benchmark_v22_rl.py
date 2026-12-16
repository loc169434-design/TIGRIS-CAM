"""Held-out `test.jsonl` + `test_v20` + `test_v21` + `test_v22_hard_holdout.jsonl` RL & Supervised Benchmark
comparing Naive Baseline vs TigrisDirectorNet v19 vs v20 vs v21 vs v22 (Hero-Scene GRPO + Pairwise DPO + Extreme-Pitch RL).

Evaluates (`ml-best-practices`):
1. 1,000-round Bootstrap 95% confidence intervals across 22 scenes, 104 poses, 16 metric rulers,
   and physical height relative error across longitudinal `test.jsonl`, `test_v19`, `test_v20`,
   `test_v21`, and `test_v22_hard_holdout.jsonl` (`300` unseen views across multi-prop hero scenes,
   harsh lighting/night, steep-down ground `pitch in [-68, -26]`, and steep-up sky `pitch in [22, 58]`).
2. Vectorized `TigrisDirectorRewardEnv` physical, hero-scene & extreme-pitch RL rewards (`total_reward`,
   `best_of_top3_pose_reward`, `pose_compat`, `metric_scale`, `ground_physics`, `harmony`, `hero_scene`)
   with 1,000-round Bootstrap 95% CIs on the actual `3x224x224` photographs across all splits.
3. Slice-level audit on `test_v22_hard_holdout.jsonl` covering steep-down creative ground mode,
   steep-up bottom-flush sky mode (zero floating feet), multi-prop hero-scene dominance, harsh light/night,
   and Recall@3/@5 on the 4 new ground/sky poses (`100..103`).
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
from eval.benchmark_v20_rl import extract_rl_history_from_checkpoint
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
    SHOT_SCALE_CLASSES,
)
from rl.reward_env import (
    BACKGROUND_DISTRACTOR_SCENES,
    CREATIVE_GROUND_POSES,
    HERO_DOMINANCE_SCENES,
    SKY_BOTTOM_FLUSH_MIN_FOOT_Y,
    SKY_FLOATING_FEET_MAX_FOOT_Y,
    STEEP_DOWN_PITCH_DEG,
    STEEP_UP_PITCH_DEG,
    TigrisDirectorRewardEnv,
)
from train.baselines import NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, DirectorDataset, load_manifest, load_splits_manifests
from train.train_mps import _move_batch_to_device, resolve_device

V22_NEW_4_POSES: tuple[str, ...] = (
    "her_ground_shoe_shadow_step",
    "duo_ground_sneakers_touch",
    "crew_ground_shoe_circle",
    "her_sky_lookup_canopy_reach",
)


def evaluate_v22_models_rl_rewards_on_split(
    records: Sequence[dict[str, Any]],
    preds_by_model: dict[str, dict[str, np.ndarray]],
    reward_env: TigrisDirectorRewardEnv,
    data_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    """Decode split images once and compute v22 `TigrisDirectorRewardEnv` 95% Bootstrap CIs for all models."""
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
        "hero_scene",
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
                scene_logits_np = preds["scene_logits"][sl]
                cam_reg_np = preds["camera_reg"][sl]

                top1_pose = torch.from_numpy(np.argmax(pose_logits_np, axis=1)).to(device=device, dtype=torch.long)
                top3_poses = torch.from_numpy(np.argsort(pose_logits_np, axis=1)[:, -3:]).to(
                    device=device, dtype=torch.long
                )
                top1_scale = torch.from_numpy(np.argmax(scale_logits_np, axis=1)).to(
                    device=device, dtype=torch.long
                )
                top1_scene = torch.from_numpy(np.argmax(scene_logits_np, axis=1)).to(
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
                    scene_k=top1_scene,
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
                    scene_k=top1_scene.unsqueeze(1).expand(bsz, 3),
                )
                best_top3 = top3_rew["total_reward"].max(dim=1).values

                for k_sub in (
                    "total_reward",
                    "pose_compat",
                    "metric_scale",
                    "ground_physics",
                    "harmony",
                    "hero_scene",
                ):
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


def compute_v22_deadzone_hard_slices(
    records: Sequence[dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit v22 extreme-pitch ground/sky physics, multi-prop hero-scene dominance, and 4 new poses (`100..103`)."""
    if not records:
        return {}

    pose_to_idx = {p: i for i, p in enumerate(POSE_CLASSES)}
    scene_to_idx = {s: i for i, s in enumerate(SCENE_CLASSES)}
    full_body_idx = SHOT_SCALE_CLASSES.index("FULL_BODY")
    half_body_idx = SHOT_SCALE_CLASSES.index("HALF_BODY")

    pitches = np.array(
        [
            float(
                r.get(
                    "applied_pitch_deg",
                    np.degrees(np.arctan2(float(r["telemetry"][0]), float(r["telemetry"][1]))),
                )
            )
            for r in records
        ],
        dtype=np.float32,
    )
    scene_true = np.asarray([int(r["scene_index"]) for r in records], dtype=np.int64)
    pose_mh = np.asarray([r["pose_multi_hot"] for r in records], dtype=np.float32)

    scene_pred = np.argmax(preds["scene_logits"], axis=1)
    scale_pred = np.argmax(preds["shot_scale_logits"], axis=1)
    top1_pose = np.argmax(preds["pose_logits"], axis=1)
    top3_poses = np.argsort(preds["pose_logits"], axis=1)[:, -3:]
    top5_poses = np.argsort(preds["pose_logits"], axis=1)[:, -5:]

    cam_pred = preds["camera_reg"]
    pred_foot_y = cam_pred[:, 4] + 0.5 * np.clip(cam_pred[:, 5], 0.08, 0.98)

    creative_ground_idxs = {pose_to_idx[p] for p in CREATIVE_GROUND_POSES if p in pose_to_idx}
    hero_scene_idxs = {scene_to_idx[s] for s in HERO_DOMINANCE_SCENES if s in scene_to_idx}
    bg_distractor_idxs = {scene_to_idx[s] for s in BACKGROUND_DISTRACTOR_SCENES if s in scene_to_idx}

    down_mask = pitches <= STEEP_DOWN_PITCH_DEG
    up_mask = pitches >= STEEP_UP_PITCH_DEG
    normal_mask = (~down_mask) & (~up_mask)
    hero_mask = normal_mask & np.isin(scene_true, list(hero_scene_idxs))

    out: dict[str, Any] = {}

    if int(np.sum(down_mask)) > 0:
        d_idxs = np.where(down_mask)[0]
        creative_top1 = float(np.mean([1.0 if int(top1_pose[i]) in creative_ground_idxs else 0.0 for i in d_idxs]))
        creative_top3 = float(
            np.mean([1.0 if any(int(p) in creative_ground_idxs for p in top3_poses[i]) else 0.0 for i in d_idxs])
        )
        gt_ml_top3 = float(np.mean([1.0 if np.any(pose_mh[i, top3_poses[i]] > 0.5) else 0.0 for i in d_idxs]))
        out["steep_down_ground_pitch_le_neg24"] = {
            "count": int(len(d_idxs)),
            "creative_ground_pose_top1_rate": round(creative_top1, 4),
            "creative_ground_pose_top3_rate": round(creative_top3, 4),
            "pose_multilabel_top3_accuracy": round(gt_ml_top3, 4),
            "upright_standing_violation_rate": round(1.0 - creative_top1, 4),
        }

    if int(np.sum(up_mask)) > 0:
        u_idxs = np.where(up_mask)[0]
        bottom_flush_rate = float(np.mean(pred_foot_y[u_idxs] >= SKY_BOTTOM_FLUSH_MIN_FOOT_Y))
        halfbody_rate = float(np.mean(scale_pred[u_idxs] == half_body_idx))
        floating_full_viol = float(
            np.mean((scale_pred[u_idxs] == full_body_idx) & (pred_foot_y[u_idxs] < SKY_FLOATING_FEET_MAX_FOOT_Y))
        )
        gt_ml_top3 = float(np.mean([1.0 if np.any(pose_mh[i, top3_poses[i]] > 0.5) else 0.0 for i in u_idxs]))
        out["steep_up_sky_pitch_ge_pos20"] = {
            "count": int(len(u_idxs)),
            "bottom_flush_foot_y_ge_093_rate": round(bottom_flush_rate, 4),
            "half_body_scale_rate": round(halfbody_rate, 4),
            "floating_full_body_violation_rate": round(floating_full_viol, 4),
            "pose_multilabel_top3_accuracy": round(gt_ml_top3, 4),
        }

    if int(np.sum(hero_mask)) > 0:
        h_idxs = np.where(hero_mask)[0]
        hero_sc_top1 = float(np.mean(scene_pred[h_idxs] == scene_true[h_idxs]))
        bg_confuse_rate = float(np.mean(np.isin(scene_pred[h_idxs], list(bg_distractor_idxs))))
        hero_pose_ml3 = float(np.mean([1.0 if np.any(pose_mh[i, top3_poses[i]] > 0.5) else 0.0 for i in h_idxs]))
        out["multiprop_hero_scenes"] = {
            "count": int(len(h_idxs)),
            "hero_scene_top1_accuracy": round(hero_sc_top1, 4),
            "background_bench_wall_confusion_rate": round(bg_confuse_rate, 4),
            "pose_multilabel_top3_accuracy": round(hero_pose_ml3, 4),
        }

    pose_detail: dict[str, dict[str, Any]] = {}
    r3_list: list[float] = []
    r5_list: list[float] = []
    for pid in V22_NEW_4_POSES:
        if pid not in pose_to_idx:
            continue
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
        r3_list.append(h3)
        r5_list.append(h5)

    out["v22_new_4_poses_mean_recall_at_3"] = round(float(np.mean(r3_list)) if r3_list else 0.0, 4)
    out["v22_new_4_poses_mean_recall_at_5"] = round(float(np.mean(r5_list)) if r5_list else 0.0, 4)
    out["v22_new_4_poses_detail"] = pose_detail
    return out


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
    v22_test_path = manifests_dir / "test_v22_hard_holdout.jsonl"

    v19_test_recs = load_manifest(v19_test_path) if v19_test_path.is_file() else []
    v20_test_recs = load_manifest(v20_test_path) if v20_test_path.is_file() else []
    v21_test_recs = load_manifest(v21_test_path) if v21_test_path.is_file() else []
    v22_test_recs = load_manifest(v22_test_path) if v22_test_path.is_file() else []

    gt_test = _extract_ground_truth(test_recs)
    gt_v19 = _extract_ground_truth(v19_test_recs) if v19_test_recs else None
    gt_v20 = _extract_ground_truth(v20_test_recs) if v20_test_recs else None
    gt_v21 = _extract_ground_truth(v21_test_recs) if v21_test_recs else None
    gt_v22 = _extract_ground_truth(v22_test_recs) if v22_test_recs else None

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
    preds_v22_all: dict[str, dict[str, np.ndarray]] = (
        {"naive_baseline": naive.predict(v22_test_recs)} if v22_test_recs else {}
    )

    ckpts = {
        "tigris_director_v19": ML_TRAINING_ROOT / "checkpoints" / "v19" / "best_director.pt",
        "tigris_director_v20": ML_TRAINING_ROOT / "checkpoints" / "v20" / "best_director.pt",
        "tigris_director_v21": ML_TRAINING_ROOT / "checkpoints" / "v21" / "best_director.pt",
        "tigris_director_v22": ML_TRAINING_ROOT / "checkpoints" / "v22" / "best_director.pt",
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
        if v22_test_recs:
            preds_v22_all[name] = predict_director_net(
                ckpt_path, v22_test_recs, data_dir=DEFAULT_DATA_DIR, device=device
            )

    rl_test_all = evaluate_v22_models_rl_rewards_on_split(
        test_recs, preds_test_all, reward_env, DEFAULT_DATA_DIR, device
    )
    rl_v19_all = (
        evaluate_v22_models_rl_rewards_on_split(v19_test_recs, preds_v19_all, reward_env, DEFAULT_DATA_DIR, device)
        if v19_test_recs
        else {}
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
            "test_v22_hard_holdout": len(v22_test_recs),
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
    for key_label, recs_h, gt_h, preds_h, rl_h in (
        ("test_v19_holiday_beach_holdout", v19_test_recs, gt_v19, preds_v19_all, rl_v19_all),
        ("test_v20_1000plus_holdout", v20_test_recs, gt_v20, preds_v20_all, rl_v20_all),
        ("test_v21_1000plus_holdout", v21_test_recs, gt_v21, preds_v21_all, rl_v21_all),
        ("test_v22_hard_holdout", v22_test_recs, gt_v22, preds_v22_all, rl_v22_all),
    ):
        if recs_h and gt_h is not None:
            report["naive_baseline"][key_label] = {
                "overall_95ci": compute_metrics_with_bootstrap(
                    gt_h, preds_h["naive_baseline"], n_bootstrap=1000, seed=42
                ),
                "rl_reward_95ci": rl_h["naive_baseline"],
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
        if v22_test_recs and gt_v22 is not None:
            v22_preds = preds_v22_all[name]
            entry["test_v22_hard_holdout"] = {
                "overall_95ci": compute_metrics_with_bootstrap(gt_v22, v22_preds, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl_v22_all[name],
                "v22_deadzone_slices": compute_v22_deadzone_hard_slices(v22_test_recs, v22_preds),
                "standard_slices": compute_slice_analysis(gt_v22, v22_preds),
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
            ("test_v20_1000plus_holdout", "v20_Holdout"),
            ("test_v21_1000plus_holdout", "v21_Holdout"),
            ("test_v22_hard_holdout", "v22_Hard"),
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

    if "tigris_director_v22" in report:
        e22 = report["tigris_director_v22"]
        for base_tag, base_name in (
            ("v21", "tigris_director_v21"),
            ("v20", "tigris_director_v20"),
            ("v19", "tigris_director_v19"),
        ):
            if base_name not in report:
                continue
            eb = report[base_name]
            comp_summary: dict[str, Any] = {
                f"test_longitudinal_delta_v22_minus_{base_tag}": _compute_pair_delta(e22, eb),
            }
            for holdout_key in (
                "test_v19_holiday_beach_holdout",
                "test_v20_1000plus_holdout",
                "test_v21_1000plus_holdout",
                "test_v22_hard_holdout",
            ):
                if holdout_key in e22 and holdout_key in eb:
                    comp_summary[f"{holdout_key}_delta_v22_minus_{base_tag}"] = _compute_pair_delta(
                        e22[holdout_key], eb[holdout_key]
                    )
            report[f"v22_vs_{base_tag}_summary"] = comp_summary

    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v22_rl_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved v22 Hero-Scene GRPO + Pairwise DPO RL benchmark report to {out_path}")


if __name__ == "__main__":
    main()
