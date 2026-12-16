"""Cross-platform path resolution and portable weight archive helpers for TIGRIS ML."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ML_TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_TRAINING_ROOT.parent
SHARED_MAC_ML_ROOT = Path("/Users/loc.nguyen2/AndroidStudioProjects/TIGRISCAM/ml-training")
PORTABLE_V3_NPZ_FILENAME = "tigris_director_v3_fp16.npz"
PORTABLE_V3_NPZ_PATH = ML_TRAINING_ROOT / "export" / "out" / PORTABLE_V3_NPZ_FILENAME

_ENV_VAR_BY_SUBDIR: dict[str, str] = {
    "data": "TIGRIS_ML_DATA_DIR",
    "checkpoints": "TIGRIS_ML_CHECKPOINT_DIR",
}


def resolve_ml_dir(
    subdir: str,
    *,
    platform_name: str | None = None,
    shared_mac_root: Path = SHARED_MAC_ML_ROOT,
) -> Path:
    """Resolve `ml-training/<subdir>` across Windows, Linux, and macOS git worktrees.

    Priority:
    1. Explicit `TIGRIS_ML_DATA_DIR` / `TIGRIS_ML_CHECKPOINT_DIR` environment variable if set.
    2. On non-Windows (`sys.platform != 'win32'`), shared macOS repo directory if it exists.
    3. Local `ML_TRAINING_ROOT / subdir` (native default on Windows `C:\\...\\ml-training\\<subdir>`).
    """
    env_key = _ENV_VAR_BY_SUBDIR.get(subdir, f"TIGRIS_ML_{subdir.upper()}_DIR")
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return Path(env_val).expanduser()

    active_platform = sys.platform if platform_name is None else platform_name
    if active_platform != "win32":
        shared_candidate = shared_mac_root / subdir
        if shared_candidate.exists():
            return shared_candidate

    return ML_TRAINING_ROOT / subdir


def save_state_dict_as_fp16_npz(
    state_dict: dict[str, torch.Tensor],
    output_path: str | Path,
    *,
    backbone: str,
    version: int = 3,
    epoch: int = 0,
    val_loss: float = 0.0,
) -> Path:
    """Serialize a PyTorch `state_dict` into a compact, pickle-free FP16 `.npz` archive."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "__meta__backbone": np.asarray(str(backbone)),
        "__meta__version": np.asarray(int(version), dtype=np.int64),
        "__meta__epoch": np.asarray(int(epoch), dtype=np.int64),
        "__meta__val_loss": np.asarray(float(val_loss), dtype=np.float32),
    }
    for key, tensor in state_dict.items():
        cpu_t = tensor.detach().cpu()
        if cpu_t.is_floating_point():
            arrays[key] = cpu_t.to(torch.float16).numpy()
        else:
            arrays[key] = cpu_t.numpy()

    np.savez_compressed(out_path, **arrays)
    return out_path


def load_weights_payload(
    weights_path: str | Path,
    default_backbone: str,
) -> tuple[dict[str, torch.Tensor], str, dict[str, Any]]:
    """Load `(state_dict_fp32, backbone_name, metadata)` from either `.pt`/`.pth` or `.npz`."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model weights file not found: {path}")

    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            files = set(archive.files)
            backbone = (
                str(archive["__meta__backbone"].item())
                if "__meta__backbone" in files
                else default_backbone
            )
            meta: dict[str, Any] = {}
            if "__meta__version" in files:
                meta["version"] = int(archive["__meta__version"].item())
            if "__meta__epoch" in files:
                meta["epoch"] = int(archive["__meta__epoch"].item())
            if "__meta__val_loss" in files:
                meta["val_loss"] = float(archive["__meta__val_loss"].item())

            state_dict: dict[str, torch.Tensor] = {}
            for key in archive.files:
                if key.startswith("__meta__"):
                    continue
                tensor = torch.from_numpy(archive[key])
                if tensor.is_floating_point():
                    tensor = tensor.to(torch.float32)
                state_dict[key] = tensor
        return state_dict, backbone, meta

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        backbone = str(ckpt.get("backbone", default_backbone))
        raw_state = ckpt["model_state_dict"]
        meta = {
            "epoch": int(ckpt.get("epoch", 0)),
            "val_loss": float(ckpt.get("val_loss", 0.0)),
        }
    else:
        backbone = default_backbone
        raw_state = ckpt
        meta = {}

    state_dict = {
        key: (val.detach().cpu().to(torch.float32) if val.is_floating_point() else val.detach().cpu())
        for key, val in raw_state.items()
    }
    return state_dict, backbone, meta


def adapt_state_dict_for_model(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    pad_new_classes_for_eval: bool = False,
) -> dict[str, torch.Tensor]:
    """Adapt a legacy (`12` scenes / `18` poses) or current `state_dict` to `model`'s exact head shapes.

    - When `pad_new_classes_for_eval=False` (training warm-start), newly added `scene_head` and
      `pose_head.2` output rows are warm-initialized from semantically related existing classes
      (`street_walkway` + `park_foliage` for `tree_pole_pillar`; `her_standing_hip`/`her_balcony_lean`
      and `him_hands_pocket`/`him_railing_look_away` for `her_tree_pole_lean`/`him_tree_pole_lean`).
    - When `pad_new_classes_for_eval=True` (evaluating legacy checkpoints), newly added rows get
      zero weights and `-20.0` bias so legacy models emit identical predictions on original classes.
    """
    target_state = model.state_dict()
    adapted: dict[str, torch.Tensor] = {}

    for key, target_tensor in target_state.items():
        if key not in state_dict:
            if key in ("coord_grid_14", "coord_flat_14"):
                adapted[key] = target_tensor.detach().cpu().clone()
                continue
            if key == "body_h_act_params":
                if pad_new_classes_for_eval:
                    adapted[key] = torch.tensor([0.15, 0.80, 1.00, 0.00], dtype=torch.float32)
                else:
                    adapted[key] = target_tensor.detach().cpu().clone()
                continue
            if key == "pose_scale_gate":
                if pad_new_classes_for_eval:
                    adapted[key] = torch.zeros_like(target_tensor.detach().cpu())
                else:
                    adapted[key] = target_tensor.detach().cpu().clone()
                continue
            if key.startswith(
                (
                    "anchor_heatmap_head.",
                    "affordance_head.",
                    "contact_head.",
                    "fpn_lat14.",
                    "fpn_lat7.",
                    "fpn_neck.",
                    "fpn_spatial_attn.",
                    "fpn_heatmap_conv.",
                    "fpn_quad_proj.",
                    "fpn_vert_band_proj.",
                    "fpn_vert_strip_head.",
                    "fpn_horiz_band_proj.",
                    "strip_2d_proj.",
                    "metric_ref_strip_head.",
                    "scene_context_head.",
                    "zoom_scale_head.",
                    "aesthetic_thirds_head.",
                    "scene_fpn_ref_head.",
                    "pose_fpn_ref_head.",
                    "pose_scene_ruler_head.",
                    "fpn_spatial_reg_head.",
                    "metric_ref_class_head.",
                    "metric_ref_geom_head.",
                    "ref_scale_gate.",
                )
            ):
                fresh = target_tensor.detach().cpu().clone()
                if pad_new_classes_for_eval:
                    if key.startswith(
                        (
                            "fpn_heatmap_conv.",
                            "fpn_quad_proj.2.",
                            "fpn_vert_strip_head.2.",
                            "metric_ref_strip_head.",
                            "scene_context_head.2.",
                            "zoom_scale_head.2.",
                            "aesthetic_thirds_head.2.",
                            "scene_fpn_ref_head.3.",
                            "pose_fpn_ref_head.3.",
                            "pose_scene_ruler_head.2.",
                            "fpn_spatial_reg_head.2.",
                            "ref_scale_gate.2.",
                        )
                    ):
                        fresh.zero_()
                        if key == "ref_scale_gate.2.bias":
                            fresh.fill_(-20.0)
                    elif key.startswith(("anchor_heatmap_head.", "affordance_head.", "contact_head.")):
                        if fresh.ndim == 2:
                            fresh.zero_()
                        else:
                            fresh.fill_(-2.0 if not key.startswith("contact_head.") else 0.0)
                adapted[key] = fresh
                continue
            raise KeyError(f"Missing required key '{key}' in checkpoint state_dict")
        src = state_dict[key]
        if src.shape == target_tensor.shape:
            adapted[key] = src
            continue

        # Handle widened input dimension (including mid-tensor `scene_probs` expansion 20 -> 21 in pose heads)
        if src.ndim == 2 and src.shape[0] == target_tensor.shape[0] and src.shape[1] < target_tensor.shape[1]:
            out = target_tensor.detach().cpu().clone()
            diff_cols = target_tensor.shape[1] - src.shape[1]
            if key == "pose_fpn_ref_head.0.weight" and src.shape[1] >= 151:
                # Layout: [multi_ref_feat(128), ref_class_probs(16), scene_probs(N_old -> N_new), pose_telemetry(7)]
                tail_cols = 7
                split_col = src.shape[1] - tail_cols
                if pad_new_classes_for_eval:
                    out.zero_()
                else:
                    out[:, split_col : split_col + diff_cols] *= 0.15
                out[:, :split_col] = src[:, :split_col]
                out[:, split_col + diff_cols :] = src[:, split_col:]
                adapted[key] = out
                continue
            if key == "pose_scene_ruler_head.0.weight" and src.shape[1] >= 38:
                # Layout: [scene_probs(N_old -> N_new), ref_class_probs(16), shot_scale_probs(3), pose_telemetry(7)]
                tail_cols = 16 + 3 + 7
                split_col = src.shape[1] - tail_cols
                if pad_new_classes_for_eval:
                    out.zero_()
                else:
                    out[:, split_col : split_col + diff_cols] *= 0.15
                out[:, :split_col] = src[:, :split_col]
                out[:, split_col + diff_cols :] = src[:, split_col:]
                adapted[key] = out
                continue
            if pad_new_classes_for_eval:
                out.zero_()
            else:
                out[:, src.shape[1] :] *= 0.15
            out[:, : src.shape[1]] = src
            adapted[key] = out
            continue

        if src.ndim in (1, 2) and src.shape[0] < target_tensor.shape[0] and src.shape[1:] == target_tensor.shape[1:]:
            n_old = src.shape[0]
            out = target_tensor.detach().cpu().clone()
            out[:n_old] = src

            if pad_new_classes_for_eval:
                if src.ndim == 2:
                    out[n_old:] = 0.0
                else:
                    out[n_old:] = -20.0
            elif key.startswith("scene_head.") and n_old >= 7:
                # Row 20 (`mountain_scenic_view`) <- 0.5 * `park_foliage` (6) + 0.5 * `rooftop_skyline` (17)
                if n_old == 20 and out.shape[0] >= 21:
                    out[20] = 0.5 * (src[6] + src[17])
                # Row 21 (`festive_holiday_tet`) <- 0.5 * `night_city` (10) + 0.5 * `garden_flowers` (16)
                if n_old <= 21 and out.shape[0] >= 22 and n_old >= 17:
                    out[21] = 0.5 * (out[10] + out[16])
                elif n_old < 20:
                    proto = 0.5 * (src[4] + src[6])
                    for r_idx in range(n_old, out.shape[0]):
                        out[r_idx] = proto
            elif key.startswith(("scene_fpn_ref_head.3.", "scene_context_head.2.")) and n_old >= 17:
                if n_old <= 20 and out.shape[0] >= 21:
                    out[20] = 0.5 * (src[6] + src[17])
                if n_old <= 21 and out.shape[0] >= 22:
                    out[21] = 0.5 * (out[10] + out[16])
            elif key.startswith("pose_head.2.") and n_old >= 14:
                # Row 18 (`her_tree_pole_lean`) <- 0.5 * `her_standing_hip` (0) + 0.5 * `her_balcony_lean` (9)
                if out.shape[0] > 18 and 18 >= n_old:
                    out[18] = 0.5 * (src[0] + src[9])
                # Row 19 (`him_tree_pole_lean`) <- 0.5 * `him_hands_pocket` (3) + 0.5 * `him_railing_look_away` (13)
                if out.shape[0] > 19 and 19 >= n_old:
                    out[19] = 0.5 * (src[3] + src[13])
                if n_old >= 56 and out.shape[0] >= 60 and n_old < 60:
                    # 56: her_car_window_portrait <- 0.5 * her_balcony_lean (9) + 0.5 * her_motorbike_hip_lean (35)
                    out[56] = 0.5 * (src[9] + src[35])
                    # 57: her_car_hood_casual_lean <- 0.5 * her_standing_hip (0) + 0.5 * her_motorbike_hip_lean (35)
                    out[57] = 0.5 * (src[0] + src[35])
                    # 58: her_bicycle_basket_stand <- 0.5 * her_street_bag_ootd (37) + 0.5 * her_motorbike_hip_lean (35)
                    out[58] = 0.5 * (src[37] + src[35])
                    # 59: her_cafe_chair_table_sit <- 0.5 * her_sitting_ledge (1) + 0.5 * her_cafe_chin_rest (8)
                    out[59] = 0.5 * (src[1] + src[8])
                if n_old >= 56 and out.shape[0] >= 72:
                    # Warm-start v14 poses 60..71 from semantically closest trained pose heads:
                    src_56 = out[56]
                    src_57 = out[57]
                    src_59 = out[59]
                    # 60: him_car_hood_casual_lean <- 0.5 * him_hands_pocket (3) + 0.5 * her_car_hood_casual_lean (57)
                    out[60] = 0.5 * (src[3] + src_57)
                    # 61: him_car_window_portrait <- 0.5 * him_railing_look_away (13) + 0.5 * her_car_window_portrait (56)
                    out[61] = 0.5 * (src[13] + src_56)
                    # 62: him_cafe_chair_table_sit <- 0.5 * him_cafe_lean_forward (12) + 0.5 * her_cafe_chair_table_sit (59)
                    out[62] = 0.5 * (src[12] + src_59)
                    # 63: him_sidewalk_stool_coffee <- 0.5 * him_sitting_steps (4) + 0.5 * him_cafe_hold_cup (27)
                    out[63] = 0.5 * (src[4] + src[27])
                    # 64: her_sidewalk_stool_coffee <- 0.5 * her_sitting_ledge (1) + 0.5 * her_cafe_hold_cup (26)
                    out[64] = 0.5 * (src[1] + src[26])
                    # 65: her_railing_sea_breeze <- 0.5 * her_balcony_lean (9) + 0.5 * her_beach_hat_breeze (47)
                    out[65] = 0.5 * (src[9] + src[47])
                    # 66: her_stairs_walk_up_back <- 0.5 * her_look_back (2) + 0.5 * her_stairs_sit_knees (43)
                    out[66] = 0.5 * (src[2] + src[43])
                    # 67: her_tree_trunk_peek <- 0.5 * her_tree_pole_lean (18) + 0.5 * her_portrait_hand_hair (11)
                    out[67] = 0.5 * (src[18] + src[11])
                    # 68: duo_car_side_lean <- 0.5 * duo_lean_shoulder (6) + 0.5 * her_car_hood_casual_lean (57)
                    out[68] = 0.5 * (src[6] + src_57)
                    # 69: duo_cafe_table_chat <- 0.5 * duo_halfbody_embrace (15) + 0.5 * her_cafe_hold_cup (26)
                    out[69] = 0.5 * (src[15] + src[26])
                    # 70: duo_mirror_ootd_selfie <- 0.5 * duo_halfbody_embrace (15) + 0.5 * her_mirror_phone_ootd (50)
                    out[70] = 0.5 * (src[15] + src[50])
                    # 71: crew_stairs_sit_tier <- 0.5 * crew_three_standing (7) + 0.5 * him_stairs_elbow_knee (44)
                    out[71] = 0.5 * (src[7] + src[44])
                if n_old >= 56 and out.shape[0] >= 80:
                    # Warm-start v15 poses 72..79 from closest trained pose prototypes:
                    src_37 = src[37]  # her_street_bag_ootd
                    src_50 = src[50]  # her_mirror_phone_ootd
                    src_51 = src[51]  # him_mirror_casual_fit
                    src_60 = out[60]  # him_car_hood_casual_lean
                    src_63 = out[63]  # him_sidewalk_stool_coffee
                    src_64 = out[64]  # her_sidewalk_stool_coffee
                    out[72] = 0.5 * (src_37 + src_50)
                    out[73] = 0.5 * (src_60 + src_51)
                    out[74] = 0.5 * (src[6] + out[70])
                    out[75] = 0.5 * (src[35] + out[57])
                    out[76] = 0.5 * (src[24] + src[36])
                    out[77] = 0.5 * (out[58] + src[41])
                    out[78] = 0.5 * (src[53] + 0.5 * (src_63 + src_64))
                    out[79] = 0.5 * (src[7] + src[55])
                if n_old >= 80 and out.shape[0] >= 88 and n_old < 88:
                    # Warm-start v18 Pinterest Cafe-View, Floral & Mountain poses (80..87):
                    out[80] = 0.5 * (out[26] + out[9])   # her_cafe_terrace_mountain_gaze
                    out[81] = 0.5 * (out[2] + out[45])   # her_mountain_railing_back_look
                    out[82] = 0.5 * (out[59] + out[48])  # her_cafe_garden_chair_chill
                    out[83] = 0.5 * (out[32] + out[8])   # her_cafe_window_cup_daydream
                    out[84] = 0.5 * (out[77] + out[41])  # her_floral_branch_gentle_touch
                    out[85] = 0.5 * (out[42] + out[26])  # her_bouquet_sun_shield_smile
                    out[86] = 0.5 * (out[47] + out[20])  # her_hillside_meadow_dress_breeze
                    out[87] = 0.5 * (out[6] + out[69])   # duo_mountain_cafe_balcony_chill
                if n_old >= 80 and out.shape[0] >= 100 and n_old < 100:
                    # Warm-start v19 Noel, Ao Dai Tet & Beach poses (88..99):
                    out[88] = 0.5 * (out[77] + out[28])  # her_xmas_tree_glow_stand
                    out[89] = 0.5 * (out[26] + out[83])  # her_holiday_cafe_warm_cup
                    out[90] = 0.5 * (out[6] + out[5])    # duo_xmas_lights_close
                    out[91] = 0.5 * (out[17] + out[7])   # crew_holiday_party_toast
                    out[92] = 0.5 * (out[84] + out[0])   # her_aodai_blossom_branch
                    out[93] = 0.5 * (out[20] + out[37])  # her_aodai_graceful_walk
                    out[94] = 0.5 * (out[82] + out[59])  # her_aodai_wooden_chair_tea
                    out[95] = 0.5 * (out[3] + out[29])   # him_tet_courtyard_stand
                    out[96] = 0.5 * (out[54] + out[5])   # duo_tet_aodai_stroll
                    out[97] = 0.5 * (out[7] + out[55])   # crew_tet_family_reunion
                    out[98] = 0.5 * (out[47] + out[2])   # her_beach_wave_walk_back
                    out[99] = 0.5 * (out[54] + out[65])  # duo_beach_sunset_stroll
                if n_old >= 80 and out.shape[0] >= 104 and n_old < 104:
                    # Warm-start v22 Extreme-Angle Ground & Sky-Lookup poses (100..103):
                    out[100] = 0.5 * (out[23] + out[33])  # her_ground_shoe_shadow_step
                    out[101] = 0.5 * (out[25] + out[54])  # duo_ground_sneakers_touch
                    out[102] = 0.5 * (out[55] + out[23])  # crew_ground_shoe_circle
                    out[103] = 0.5 * (out[22] + out[85])  # her_sky_lookup_canopy_reach
            elif key.startswith(("pose_fpn_ref_head.3.", "pose_scene_ruler_head.2.")) and n_old >= 80:
                if n_old < 88 and out.shape[0] >= 88:
                    out[80] = 0.5 * (out[26] + out[9])
                    out[81] = 0.5 * (out[2] + out[45])
                    out[82] = 0.5 * (out[59] + out[48])
                    out[83] = 0.5 * (out[32] + out[8])
                    out[84] = 0.5 * (out[77] + out[41])
                    out[85] = 0.5 * (out[42] + out[26])
                    out[86] = 0.5 * (out[47] + out[20])
                    out[87] = 0.5 * (out[6] + out[69])
                if n_old < 100 and out.shape[0] >= 100:
                    out[88] = 0.5 * (out[77] + out[28])
                    out[89] = 0.5 * (out[26] + out[83])
                    out[90] = 0.5 * (out[6] + out[5])
                    out[91] = 0.5 * (out[17] + out[7])
                    out[92] = 0.5 * (out[84] + out[0])
                    out[93] = 0.5 * (out[20] + out[37])
                    out[94] = 0.5 * (out[82] + out[59])
                    out[95] = 0.5 * (out[3] + out[29])
                    out[96] = 0.5 * (out[54] + out[5])
                    out[97] = 0.5 * (out[7] + out[55])
                    out[98] = 0.5 * (out[47] + out[2])
                    out[99] = 0.5 * (out[54] + out[65])
                if n_old < 104 and out.shape[0] >= 104:
                    out[100] = 0.5 * (out[23] + out[33])
                    out[101] = 0.5 * (out[25] + out[54])
                    out[102] = 0.5 * (out[55] + out[23])
                    out[103] = 0.5 * (out[22] + out[85])
            elif key.startswith("metric_ref_class_head.3.") and n_old >= 14 and out.shape[0] >= 16:
                out[14] = src[2]
                out[15] = src[6]
            adapted[key] = out
            continue

        raise RuntimeError(
            f"Incompatible tensor shape for '{key}': checkpoint {tuple(src.shape)} vs model {tuple(target_tensor.shape)}"
        )

    return adapted

