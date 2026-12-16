"""v23 -> v24 Physics-Calibrated RL & Supervised Benchmark (`test.jsonl`, `test_v20..test_v23`, `test_v24_physics_5bugs`).

Evaluates (`ml-best-practices`):
1. 1,000-round Bootstrap 95% CIs (scene / pose / height / RL reward) for Naive Baseline, v22, v23, v24 on the longitudinal
   `test.jsonl`, `test_v20`, `test_v21`, `test_v22_hard_holdout`, `test_v23_10k_holdout`, and the new
   `test_v24_physics_5bugs_holdout.jsonl` (unseen CC photos: far 8m..15m poles/facades, wide beaches, cafe chair+table
   HIM/HER, wooden armchairs, downward-tilted upright plazas vs real top-down pavement).
2. v24 5-bug slice audit (`v24_physics_slices`): far-pole height band & over-prediction & stairs confusion, wide-beach
   scale & top pose, chair-matched seated scale & top pose, wooden armchair tea top pose, shoe-pose false positives on
   upright steep-down scenes vs true positives on real ground textures.
3. Diagnostic probe on the exact 5 user-flagged photos (+ Rome fountain statue at `pitch=-48`) rendered the way the
   Android debug harness feeds them (full portrait squashed to 224x224). These photos are NEVER used for training or
   checkpoint selection; the probe is reported for transparency only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from common.paths import ML_TRAINING_ROOT, load_weights_payload
from data_synth.core import build_telemetry
from eval.benchmark_v16_hard_mined import extract_checkpoint_generalization_curve
from eval.benchmark_v20_rl import extract_rl_history_from_checkpoint
from eval.benchmark_v22_rl import compute_v22_deadzone_hard_slices, evaluate_v22_models_rl_rewards_on_split
from eval.benchmark_v23_rl import _compute_pair_delta, compute_v23_bottleneck_slices
from eval.evaluate_models import (
    DEFAULT_ARTIFACTS_DIR,
    _extract_ground_truth,
    compute_metrics_with_bootstrap,
    compute_slice_analysis,
    predict_director_net,
)
from models.tigris_director_net import POSE_CLASSES, REF_CLASS_DIM, SCENE_CLASSES, TigrisDirectorNet
from rl.reward_env import SHOE_GROUND_POSES, TigrisDirectorRewardEnv
from train.baselines import NaiveBaseline
from train.dataset import DEFAULT_DATA_DIR, load_manifest, load_splits_manifests
from train.train_mps import resolve_device

V24_HOLDOUT_NAME = "test_v24_physics_5bugs_holdout.jsonl"
FACADE_FAMILY = {"tree_pole_pillar", "wall_facade", "doorway_shopfront", "street_walkway"}
USER_PROBE_DIR = Path("/Users/loc.nguyen2/.gemini/antigravity/brain/504a2e4d-c09f-4a38-85f6-f190f3fa139d")
USER_PROBES: tuple[tuple[str, str, float, int], ...] = (
    ("shot5_far_pole_8m_HER", "13_pole_far_8m_1796791830348.jpg", 0.0, 0),
    ("shot3_sunset_beach_DUO", "v6_06_sunset_golden_beach_coast_1797307046467.jpg", 0.0, 2),
    ("shot3_sunset_beach_HER", "v6_06_sunset_golden_beach_coast_1797307046467.jpg", 0.0, 0),
    ("shot2_cafe_table_chair_HIM", "c01_him_coffee_table_laptop_1796871968571.jpg", 0.0, 1),
    ("shot1_wooden_armchair_tea_HER", "v6_03_tet_wooden_chair_tea_table_1797307001017.jpg", 0.0, 0),
)
ROME_STATUE_REL = "open_media/v23_shard_far/images/v23_cc_17034918.jpg"


def compute_v24_physics_slices(records: Sequence[dict[str, Any]], preds: dict[str, np.ndarray]) -> dict[str, Any]:
    """Audit the 5 user-flagged physics regimes on rows carrying a `v24_regime` tag."""
    if not records:
        return {}
    pose_logits = preds["pose_logits"]
    scene_pred = np.argmax(preds["scene_logits"], axis=1)
    top1 = np.argmax(pose_logits, axis=1)
    top3 = np.argsort(pose_logits, axis=1)[:, -3:]
    reg = preds["camera_reg"]
    h_pred = np.clip(reg[:, 5], 0.05, 0.99)
    foot_pred = reg[:, 4] + 0.5 * h_pred
    shoe_idx = {POSE_CLASSES.index(p) for p in SHOE_GROUND_POSES}
    stairs_idx = SCENE_CLASSES.index("stairs_steps")
    facade_idx = {SCENE_CLASSES.index(s) for s in FACADE_FAMILY}

    regs = np.array([str(r.get("v24_regime", "")) for r in records])
    h_true = np.array([float(r["camera_reg_target"][5]) for r in records])
    foot_true = np.array([float(r["camera_reg_target"][4]) + 0.5 * float(r["camera_reg_target"][5]) for r in records])
    prim = np.array([int(r["primary_pose_index"]) for r in records])
    pose_mh = np.array([r["pose_multi_hot"] for r in records], dtype=np.float32)

    def _base(mask: np.ndarray) -> dict[str, Any]:
        idx = np.where(mask)[0]
        hp, ht = h_pred[idx], h_true[idx]
        return {
            "count": int(len(idx)),
            "h_pred_mean": round(float(np.mean(hp)), 4),
            "h_gt_mean": round(float(np.mean(ht)), 4),
            "height_mae": round(float(np.mean(np.abs(hp - ht))), 5),
            "symmetric_log_height_mae": round(float(np.mean(np.abs(np.log(np.maximum(0.10, hp) / np.maximum(0.10, ht))))), 5),
            "overpredict_gt_1p30x_rate": round(float(np.mean(hp > 1.30 * ht)), 4),
            "foot_y_mae": round(float(np.mean(np.abs(foot_pred[idx] - foot_true[idx]))), 5),
            "primary_pose_top1_rate": round(float(np.mean(top1[idx] == prim[idx])), 4),
            "primary_pose_top3_rate": round(float(np.mean([prim[i] in top3[i] for i in idx])), 4),
            "pose_multilabel_top3_accuracy": round(float(np.mean([np.any(pose_mh[i, top3[i]] > 0.5) for i in idx])), 4),
            "shoe_pose_top1_rate": round(float(np.mean([int(top1[i]) in shoe_idx for i in idx])), 4),
            "shoe_pose_in_top3_rate": round(float(np.mean([any(int(p) in shoe_idx for p in top3[i]) for i in idx])), 4),
        }

    out: dict[str, Any] = {}
    for reg_name in sorted(set(regs.tolist()) - {""}):
        mask = regs == reg_name
        entry = _base(mask)
        idx = np.where(mask)[0]
        if reg_name == "FAR_POLE_FACADE":
            entry["h_pred_le_0p28_rate"] = round(float(np.mean(h_pred[idx] <= 0.28)), 4)
            entry["h_pred_in_0p14_0p28_rate"] = round(float(np.mean((h_pred[idx] >= 0.14) & (h_pred[idx] <= 0.28))), 4)
            entry["scene_stairs_steps_rate"] = round(float(np.mean(scene_pred[idx] == stairs_idx)), 4)
            entry["scene_facade_family_rate"] = round(float(np.mean([int(scene_pred[i]) in facade_idx for i in idx])), 4)
        elif reg_name == "WIDE_BEACH":
            entry["h_pred_in_0p20_0p33_rate"] = round(float(np.mean((h_pred[idx] >= 0.20) & (h_pred[idx] <= 0.33))), 4)
        elif reg_name == "CAFE_CHAIR_TABLE":
            entry["h_pred_in_0p45_0p62_rate"] = round(float(np.mean((h_pred[idx] >= 0.45) & (h_pred[idx] <= 0.62))), 4)
            entry["oversized_h_gt_0p70_rate"] = round(float(np.mean(h_pred[idx] > 0.70)), 4)
        elif reg_name == "TABLE_ELBOW_REST":
            entry["h_pred_in_0p38_0p58_rate"] = round(float(np.mean((h_pred[idx] >= 0.38) & (h_pred[idx] <= 0.58))), 4)
        elif reg_name == "WOODEN_ARMCHAIR_TEA":
            entry["h_pred_in_0p42_0p58_rate"] = round(float(np.mean((h_pred[idx] >= 0.42) & (h_pred[idx] <= 0.58))), 4)
        out[reg_name] = entry
    return out


def _load_model(ckpt: Path) -> TigrisDirectorNet:
    sd, bb, _ = load_weights_payload(ckpt, "mobilenetv4_conv_small.e2400_r224_in1k")
    m = TigrisDirectorNet(backbone_name=bb, pretrained=False)
    m.load_state_dict(sd, strict=True)
    return m.eval()


def _squash_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.transpose(np.asarray(rgb, dtype=np.float32) / 255.0, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def run_user_flagged_probe(ckpts: dict[str, Path], data_dir: Path) -> dict[str, Any]:
    """Diagnostic-only harness-equivalent probe on the 5 user-flagged photos + Rome statue at pitch=-48."""
    probes: list[tuple[str, Path, float, int]] = [
        (name, USER_PROBE_DIR / fname, pitch, grp) for name, fname, pitch, grp in USER_PROBES if (USER_PROBE_DIR / fname).is_file()
    ]
    if (data_dir / ROME_STATUE_REL).is_file():
        probes.append(("shot4a_rome_statue_pitch_m48_CREW", data_dir / ROME_STATUE_REL, -48.0, 3))
    result: dict[str, Any] = {"note": "diagnostic_probe_only_never_used_for_training_or_checkpoint_selection"}
    for m_name, ckpt in ckpts.items():
        if not ckpt.is_file():
            continue
        model = _load_model(ckpt)
        per: dict[str, Any] = {}
        for name, path, pitch, grp in probes:
            tel = torch.tensor([build_telemetry(pitch, 0.0, 1.0, grp, 0.0)], dtype=torch.float32)
            with torch.no_grad():
                out = model(_squash_tensor(path), tel)
            sc = torch.softmax(out["scene_logits"][0], dim=-1)
            pp = torch.sigmoid(out["pose_logits"][0])
            reg = out["camera_reg"][0].tolist()
            per[name] = {
                "top3_scenes": [(SCENE_CLASSES[i], round(float(sc[i]), 3)) for i in torch.topk(sc, 3).indices.tolist()],
                "top3_poses": [(POSE_CLASSES[i], round(float(pp[i]), 3)) for i in torch.topk(pp, 3).indices.tolist()],
                "cx": round(float(reg[3]), 4),
                "h": round(float(reg[5]), 4),
                "foot_y": round(float(reg[4] + 0.5 * reg[5]), 4),
            }
        result[m_name] = per
    return result


def main() -> None:
    device = resolve_device("mps" if torch.backends.mps.is_available() else "cpu")
    reward_env = TigrisDirectorRewardEnv().to(device)
    data_dir = Path(DEFAULT_DATA_DIR)
    train_recs, val_recs, test_recs = load_splits_manifests(data_dir)
    mdir = data_dir / "manifests"
    holdout_files = {
        "test_v20_1000plus_holdout": "test_v20_1000plus_holdout.jsonl",
        "test_v21_1000plus_holdout": "test_v21_1000plus_holdout.jsonl",
        "test_v22_hard_holdout": "test_v22_hard_holdout.jsonl",
        "test_v23_10k_holdout": "test_v23_10k_holdout.jsonl",
        "test_v24_physics_5bugs_holdout": V24_HOLDOUT_NAME,
    }
    holdouts = {k: (load_manifest(mdir / f) if (mdir / f).is_file() else []) for k, f in holdout_files.items()}

    ckpts = {
        "tigris_director_v22": ML_TRAINING_ROOT / "checkpoints" / "v22" / "best_director.pt",
        "tigris_director_v23": ML_TRAINING_ROOT / "checkpoints" / "v23" / "best_director.pt",
        "tigris_director_v24": ML_TRAINING_ROOT / "checkpoints" / "v24" / "best_director.pt",
    }
    naive = NaiveBaseline().fit(train_recs)
    split_recs: dict[str, list[dict[str, Any]]] = {"test_longitudinal": test_recs, **holdouts}
    preds: dict[str, dict[str, dict[str, np.ndarray]]] = {
        s: {"naive_baseline": naive.predict(r)} for s, r in split_recs.items() if r
    }
    for name, ckpt in ckpts.items():
        if not ckpt.is_file():
            continue
        for s, r in split_recs.items():
            if r:
                preds[s][name] = predict_director_net(ckpt, r, data_dir=data_dir, device=device)

    rl = {s: evaluate_v22_models_rl_rewards_on_split(split_recs[s], preds[s], reward_env, data_dir, device) for s in preds}
    gts = {s: _extract_ground_truth(split_recs[s]) for s in preds}

    report: dict[str, Any] = {
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": REF_CLASS_DIM,
        "split_counts": {"train": len(train_recs), "val": len(val_recs), **{s: len(r) for s, r in split_recs.items()}},
    }
    for name in ["naive_baseline", *ckpts.keys()]:
        if name not in preds["test_longitudinal"]:
            continue
        entry: dict[str, Any] = {}
        if name != "naive_baseline":
            entry["generalization_curve"] = extract_checkpoint_generalization_curve(ckpts[name])
            entry["rl_training_history"] = extract_rl_history_from_checkpoint(ckpts[name])
        for s in preds:
            p = preds[s][name]
            e_s: dict[str, Any] = {
                "overall_95ci": compute_metrics_with_bootstrap(gts[s], p, n_bootstrap=1000, seed=42),
                "rl_reward_95ci": rl[s][name],
                "v23_bottleneck_slices": compute_v23_bottleneck_slices(split_recs[s], p),
            }
            if s != "test_longitudinal":
                e_s["standard_slices"] = compute_slice_analysis(gts[s], p)
            if s in ("test_v22_hard_holdout", "test_v23_10k_holdout", "test_v24_physics_5bugs_holdout"):
                e_s["v22_deadzone_slices"] = compute_v22_deadzone_hard_slices(split_recs[s], p)
            if s == "test_v24_physics_5bugs_holdout":
                e_s["v24_physics_slices"] = compute_v24_physics_slices(split_recs[s], p)
            entry[s] = e_s
        report[name] = entry
        line = f"[{name}]"
        for s in preds:
            ov = entry[s]["overall_95ci"]
            line += (
                f" || {s.replace('_holdout', '')}: Scene={ov['scene_top1_accuracy']['point_estimate']*100:.2f}% "
                f"PoseML3={ov['pose_multilabel_top3_accuracy']['point_estimate']*100:.2f}% "
                f"HRel={ov['height_rel_error']['point_estimate']*100:.2f}% "
                f"RL={entry[s]['rl_reward_95ci']['total_reward']['point_estimate']:.4f}"
            )
        print(line)

    if "tigris_director_v24" in report and "tigris_director_v23" in report:
        e24, e23 = report["tigris_director_v24"], report["tigris_director_v23"]
        summary: dict[str, Any] = {}
        for s in preds:
            if s in e24 and s in e23:
                summary[f"{s}_delta_v24_minus_v23"] = _compute_pair_delta(e24[s], e23[s])
        s24 = e24.get("test_v24_physics_5bugs_holdout", {}).get("v24_physics_slices", {})
        s23 = e23.get("test_v24_physics_5bugs_holdout", {}).get("v24_physics_slices", {})
        bug_deltas: dict[str, dict[str, float]] = {}
        for reg_name, m24 in s24.items():
            m23 = s23.get(reg_name, {})
            bug_deltas[reg_name] = {
                k: round(float(m24[k]) - float(m23[k]), 5)
                for k in m24
                if k != "count" and k in m23 and isinstance(m24[k], (int, float)) and not math.isnan(float(m24[k]))
            }
        summary["v24_physics_slice_deltas_v24_minus_v23"] = bug_deltas
        report["v24_vs_v23_summary"] = summary

    report["user_flagged_probe_harness_squash"] = run_user_flagged_probe(
        {k: v for k, v in ckpts.items() if k != "tigris_director_v22"}, data_dir
    )
    out_path = DEFAULT_ARTIFACTS_DIR / "eval_v24_rl_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved v24 physics-calibrated RL benchmark report to {out_path}")


if __name__ == "__main__":
    main()
