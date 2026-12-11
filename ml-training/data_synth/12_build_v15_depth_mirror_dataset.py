"""Step 12: Build zero-leakage v15 dataset (20 scenes, 80 Pinterest poses, 16 canonical metric rulers).

Key ML improvements over v14 (`11_build_v14_72poses_dataset.py`):
1. Expands `REF_ANCHOR_CLASSES` from 14 -> 16 classes (`14: full_length_mirror`,
   `15: potted_plant_planter`) and populates `ref_anchor_multi_hot` + target-depth-layer
   `metric_ref_target` from `v10_vision_teacher_cache.json` across `train`, `val`, and `test`.
2. Disambiguates medium/far parked scooters & bicycles (`4.0m..7.0m`) in front of building walls
   (`wall_facade` -> `vehicle_motorbike_side` when an unoccluded single motorbike/bicycle is parked).
3. Maps all 80 poses (`0..79`), separating Pinterest Style 1 full-body standing in front of
   `mép gương` (`72..74`) from Pinterest Style 2 close waist-up mirror selfie (`50, 51, 70`),
   plus mid/far scooter, multi-object courtyard, couple sidewalk-stool, and crew patio poses (`75..79`).
4. Fixes the v13/v14 un-cropped zoom bug: synthetic `HALF_BODY` and `PORTRAIT_CLOSEUP` clones
   STRICTLY inside `train` now optically center-crop the image pixels by `1 / rel_zoom` and scale
   `body_h` proportionally while keeping physical distance `dist_m_norm` zoom-invariant.
5. Verifies zero NULL/NaN values and zero `source_image_id` leakage across `train`, `val`, `test`,
   saving `ml-training/artifacts/data_eda_v15_summary.json`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.timing import ElapsedLogger
from data_synth.core import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_TAXONOMY_PATH,
    SAMPLE_JPEG_QUALITY,
    Taxonomy,
    build_telemetry,
    clamp_anchor_target,
    compute_pose_targets,
    load_taxonomy,
)
from models.tigris_director_net import (
    FILTER_CLASSES,
    POSE_CLASSES,
    REF_ANCHOR_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
)
from train.dataset import assert_no_group_leakage, load_manifest

_v13_mod = importlib.import_module("data_synth.10_build_v13_multistyle_balanced_dataset")
assign_v13_filter_index = _v13_mod.assign_v13_filter_index
infer_v13_scene_class = _v13_mod.infer_v13_scene_class
synthesize_mirror_bezel_224 = _v13_mod.synthesize_mirror_bezel_224

LOGGER = ElapsedLogger("tigris.data_synth.v15")

CANONICAL_METERS_BY_CAT: dict[str, tuple[int, float]] = {
    "motorcycle": (7, 1.12),
    "bicycle": (8, 1.00),
    "car": (9, 1.48),
    "chair": (10, 0.82),
    "bench": (10, 0.80),
    "couch": (10, 0.84),
    "dining table": (12, 0.73),
    "potted plant": (15, 1.05),
    "vase": (15, 0.50),
}

HUMAN_M_BY_GROUP: dict[str, float] = {
    "HER": 1.63,
    "HIM": 1.72,
    "DUO": 1.69,
    "CREW": 1.70,
}


def repair_empty_scene_v10_zoom_clip_target(rec: dict[str, Any]) -> None:
    """Fix v10 center-zoom off-bottom homography clipping artifact (`gt_h=0.185` on zoomed empty scenes).

    Strictly leaves all `is_real_human_gt` rows 100% untouched.
    """
    if rec.get("is_real_human_gt"):
        return
    reg = list(rec["camera_reg_target"])
    cx, cy, bh = float(reg[3]), float(reg[4]), float(reg[5])
    shot_scale = str(rec["shot_scale"])
    zoom_cur = max(0.60, float(rec.get("applied_zoom_ratio", 1.0)))

    repaired = False
    if shot_scale == "PORTRAIT_CLOSEUP" and bh < 0.56:
        bh = float(np.clip(max(bh * zoom_cur * 1.45, 0.65), 0.60, 0.82))
        foot_y = 0.982
        cy = float(np.clip(foot_y - 0.5 * bh, 0.44, 0.68))
        repaired = True
    elif shot_scale == "HALF_BODY" and bh < 0.48:
        bh = float(np.clip(max(bh * zoom_cur * 1.25, 0.55), 0.50, 0.76))
        foot_y = 0.978
        cy = float(np.clip(foot_y - 0.5 * bh, 0.42, 0.72))
        repaired = True
    elif shot_scale == "FULL_BODY" and zoom_cur >= 1.42 and bh < 0.32:
        bh = float(np.clip(bh * min(zoom_cur, 1.85), 0.34, 0.66))
        foot_y = float(np.clip(float(rec.get("foot_y_target", 0.91)), 0.76, 0.96))
        cy = float(np.clip(foot_y - 0.5 * bh, 0.34, 0.76))
        repaired = True

    if repaired:
        cx_c, cy_c, bh_c = clamp_anchor_target((cx, cy, bh))
        reg[3], reg[4], reg[5] = round(cx_c, 5), round(cy_c, 5), round(bh_c, 5)
        rec["camera_reg_target"] = reg
        rec["body_h_target"] = round(bh_c, 5)
        rec["foot_y_target"] = round(float(np.clip(cy_c + 0.5 * bh_c, 0.56, 0.985)), 5)


def upgrade_16class_metric_rulers(
    rec: dict[str, Any],
    t_m: dict[str, Any],
    scene_class: str,
    subject_group: str,
    is_mirror_bezel: bool = False,
) -> tuple[list[float], list[float], float]:
    """Populate 16-class `ref_anchor_multi_hot` and target-depth-layer `metric_ref_target` (6D)."""
    old_refs = list(rec.get("ref_anchor_multi_hot") or [])
    refs16 = [0.0] * 16
    for i in range(min(14, len(old_refs))):
        refs16[i] = 1.0 if float(old_refs[i]) > 0.5 else 0.0

    if scene_class == "mirror_elevator_indoor" or is_mirror_bezel:
        refs16[14] = 1.0
    if scene_class == "doorway_shopfront":
        refs16[2] = 1.0
    if scene_class == "stairs_steps":
        refs16[4] = 1.0
    if scene_class == "crosswalk_intersection":
        refs16[13] = 1.0
    if scene_class == "tree_pole_pillar":
        refs16[0] = 1.0
    if scene_class == "indoor_window":
        refs16[3] = 1.0
    if scene_class in {"railing_balcony", "rooftop_skyline"}:
        refs16[5] = 1.0
    if scene_class == "ledge_bench":
        refs16[6] = 1.0
    if scene_class in {"cafe_table", "bookstore_workspace"}:
        refs16[10] = 1.0
        refs16[12] = 1.0
    if scene_class == "garden_flowers":
        refs16[15] = 1.0

    human_m = HUMAN_M_BY_GROUP.get(subject_group, 1.66)
    reg = list(rec["camera_reg_target"])
    cx_subj, cy_subj, bh_subj = float(reg[3]), float(reg[4]), float(reg[5])
    target_foot_y = float(rec.get("foot_y_target", min(0.98, cy_subj + 0.5 * bh_subj)))
    y_horizon_raw = float(t_m.get("y_horizon", 0.45))
    y_hor_norm = float(np.clip((y_horizon_raw + 0.15) / 1.00, 0.05, 0.92))

    ruler_candidates: list[tuple[float, float, float, float, float]] = []
    for obj in t_m.get("objects", []):
        cat = str(obj.get("category", ""))
        sc = float(obj.get("score", 0.0))
        box = obj.get("box_norm")
        if not isinstance(box, list) or len(box) != 4 or sc < 0.30:
            continue
        x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bw = max(0.01, x1 - x0)
        bh = max(0.01, y1 - y0)
        area = bw * bh
        if cat == "chair" and bh <= 0.31 and y0 >= 0.38 and (bh / bw) <= 1.28:
            ref_idx, canon_m = 11, 0.36
        elif cat in CANONICAL_METERS_BY_CAT:
            ref_idx, canon_m = CANONICAL_METERS_BY_CAT[cat]
        else:
            continue
        if area < 0.014 and ref_idx != 15:
            continue
        refs16[ref_idx] = 1.0
        implied_h = float(np.clip(bh * (human_m / canon_m), 0.16, 0.93))
        ocx = 0.5 * (x0 + x1)
        ofoot = float(np.clip(y1, 0.45, 0.98))
        # Depth-layer proximity score: strongly prefer rulers on the same ground band as target_foot_y
        depth_prox = math.exp(-abs(ofoot - target_foot_y) / 0.11)
        ruler_candidates.append((sc * depth_prox, ocx, ofoot, bh, implied_h))

    if scene_class == "vehicle_motorbike_side" and refs16[8] < 0.5 and refs16[9] < 0.5:
        refs16[7] = 1.0

    old_geom = list(rec.get("metric_ref_target") or [])
    has_mref = float(rec.get("has_metric_ref", 0.0))

    if scene_class == "mirror_elevator_indoor" or is_mirror_bezel:
        # Mirror frame itself is the primary foreground metric reference (~2.35m tall glass)
        mirror_h_norm = float(np.clip(bh_subj / 0.72, 0.48, 0.96))
        dist_m = float(np.clip((1.04 * human_m) / max(0.16, bh_subj), 1.2, 12.0))
        dist_norm = float(np.clip((dist_m - 1.0) / 11.0, 0.02, 0.98))
        geom6 = [
            round(cx_subj, 5),
            round(float(np.clip(target_foot_y - 0.02, 0.68, 0.97)), 5),
            round(mirror_h_norm, 5),
            round(bh_subj, 5),
            round(y_hor_norm, 5),
            round(dist_norm, 5),
        ]
        return refs16, geom6, 1.0

    if ruler_candidates:
        ruler_candidates.sort(key=lambda item: item[0], reverse=True)
        _, r_cx, r_foot, r_size, r_imph = ruler_candidates[0]
        dist_m = float(np.clip((1.04 * human_m) / max(0.16, bh_subj), 1.0, 12.0))
        dist_norm = float(np.clip((dist_m - 1.0) / 11.0, 0.02, 0.98))
        geom6 = [
            round(float(np.clip(r_cx, 0.04, 0.96)), 5),
            round(r_foot, 5),
            round(float(np.clip(r_size, 0.03, 0.95)), 5),
            round(r_imph, 5),
            round(y_hor_norm, 5),
            round(dist_norm, 5),
        ]
        return refs16, geom6, 1.0

    if len(old_geom) == 6:
        return refs16, [round(float(v), 5) for v in old_geom], max(has_mref, 1.0 if sum(refs16) > 0.5 else 0.0)

    dist_m = float(np.clip((1.04 * human_m) / max(0.16, bh_subj), 1.0, 12.0))
    dist_norm = float(np.clip((dist_m - 1.0) / 11.0, 0.02, 0.98))
    geom6 = [
        round(cx_subj, 5),
        round(target_foot_y, 5),
        0.25,
        round(bh_subj, 5),
        round(y_hor_norm, 5),
        round(dist_norm, 5),
    ]
    return refs16, geom6, (1.0 if sum(refs16) > 0.5 else 0.0)


def compute_v15_pose_targets(
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    scene_class: str,
    subject_group: str,
    shot_scale: str,
    refs16: list[float],
    strong_objs: dict[str, float],
    body_h: float,
    zoom_ratio: float,
    rng: np.random.Generator,
    preferred_pose_id: str | None = None,
) -> tuple[list[float], int]:
    """Context-aware 80-pose multi-label target builder including Pinterest 2-style mirror & multi-object poses."""
    multi_hot, primary_idx = compute_pose_targets(
        taxonomy=taxonomy,
        scene_class=scene_class,
        subject_group=subject_group,
        shot_scale=shot_scale,
        rng=rng,
    )

    def _activate(pid: str, make_primary_prob: float = 0.80) -> None:
        nonlocal primary_idx
        idx = pose_id_to_idx.get(pid)
        if idx is None:
            return
        if taxonomy.poses[idx]["category"] != subject_group:
            return
        multi_hot[idx] = 1.0
        if rng.random() < make_primary_prob:
            primary_idx = idx

    has_pole_tree = refs16[0] > 0.5 or refs16[1] > 0.5
    has_stairs = refs16[4] > 0.5
    has_railing = refs16[5] > 0.5
    has_scooter = refs16[7] > 0.5 or strong_objs.get("motorcycle", 0.0) >= 0.34
    has_bike = refs16[8] > 0.5 or strong_objs.get("bicycle", 0.0) >= 0.34
    has_car = refs16[9] > 0.5 or strong_objs.get("car", 0.0) >= 0.34
    has_chair = refs16[10] > 0.5 or strong_objs.get("chair", 0.0) >= 0.30
    has_low_stool = refs16[11] > 0.5
    has_table = refs16[12] > 0.5 or strong_objs.get("dining table", 0.0) >= 0.30
    has_mirror = refs16[14] > 0.5 or scene_class == "mirror_elevator_indoor"
    has_plant = refs16[15] > 0.5 or strong_objs.get("potted plant", 0.0) >= 0.30
    has_laptop = strong_objs.get("laptop", 0.0) >= 0.32

    # 1. Pinterest 2-Style Indoor Mirror (`FULL_BODY` standing before mirror edge vs `HALF_BODY` close selfie!)
    if has_mirror or scene_class == "mirror_elevator_indoor":
        is_close_selfie = shot_scale != "FULL_BODY" or zoom_ratio >= 1.58
        if subject_group == "HER":
            if is_close_selfie:
                _activate("her_mirror_phone_ootd", 0.92)
            else:
                _activate("her_mirror_standing_ootd", 0.88)
                _activate("her_street_bag_ootd", 0.35)
        elif subject_group == "HIM":
            if is_close_selfie:
                _activate("him_mirror_casual_fit", 0.92)
            else:
                _activate("him_mirror_standing_ootd", 0.88)
                _activate("him_hands_pocket", 0.35)
        elif subject_group == "DUO":
            if is_close_selfie:
                _activate("duo_mirror_ootd_selfie", 0.92)
            else:
                _activate("duo_mirror_standing_ootd", 0.90)
                _activate("duo_lean_shoulder", 0.35)

    # 2. Vehicle scenes (`HER`, `HIM`, `DUO`) including mid/far scooter standing (`75, 76`)
    if scene_class == "vehicle_motorbike_side" or has_car or has_scooter:
        if subject_group == "HER":
            if has_car:
                if shot_scale == "FULL_BODY":
                    _activate("her_car_hood_casual_lean", 0.88)
                else:
                    _activate("her_car_window_portrait", 0.90)
            elif has_bike and scene_class == "vehicle_motorbike_side":
                _activate("her_bicycle_basket_stand", 0.90)
            elif has_scooter:
                if shot_scale == "FULL_BODY" and body_h <= 0.48:
                    _activate("her_scooter_side_stand_far", 0.88)
                    _activate("her_motorbike_hip_lean", 0.40)
                else:
                    _activate("her_motorbike_hip_lean", 0.85)
                    _activate("her_scooter_side_stand_far", 0.35)
        elif subject_group == "HIM":
            if has_car:
                if shot_scale == "FULL_BODY":
                    _activate("him_car_hood_casual_lean", 0.90)
                else:
                    _activate("him_car_window_portrait", 0.92)
            elif has_scooter or scene_class == "vehicle_motorbike_side":
                if shot_scale == "FULL_BODY" and body_h <= 0.48:
                    _activate("him_scooter_lean_casual", 0.86)
                    _activate("him_motorbike_sit_cool", 0.35)
                else:
                    _activate("him_motorbike_sit_cool", 0.72)
                    _activate("him_scooter_lean_casual", 0.55)
        elif subject_group == "DUO":
            if has_car or scene_class == "vehicle_motorbike_side":
                if shot_scale == "FULL_BODY":
                    _activate("duo_car_side_lean", 0.90)
                else:
                    _activate("duo_back_to_back_cool", 0.80)

    # 3. Cafe chair + table, courtyard plants, and CREW patio gathering (`77, 79`)
    if scene_class in {"cafe_table", "bookstore_workspace", "ledge_bench", "doorway_shopfront"}:
        if subject_group == "HER" and shot_scale == "FULL_BODY" and has_chair and has_table and not has_low_stool:
            _activate("her_cafe_chair_table_sit", 0.88)
        elif subject_group == "HIM" and shot_scale == "FULL_BODY" and (
            (has_chair and has_table) or (scene_class == "bookstore_workspace" and (has_laptop or has_chair))
        ) and not has_low_stool:
            _activate("him_cafe_chair_table_sit", 0.90)
        elif subject_group == "DUO" and shot_scale != "FULL_BODY" and (
            scene_class in {"cafe_table", "bookstore_workspace"} or has_table
        ):
            _activate("duo_cafe_table_chat", 0.90)
        elif subject_group == "CREW" and shot_scale == "FULL_BODY" and (has_chair or has_table or has_plant):
            _activate("crew_cafe_patio_gather", 0.88)

    if has_plant and shot_scale == "FULL_BODY":
        if subject_group == "HER" and scene_class in {"garden_flowers", "park_foliage", "cafe_table", "ledge_bench", "open_plaza", "corridor_arch"}:
            _activate("her_courtyard_plant_stand", 0.72)
        elif subject_group == "CREW" and scene_class in {"garden_flowers", "park_foliage", "cafe_table", "ledge_bench"}:
            _activate("crew_cafe_patio_gather", 0.82)

    # 4. Vietnamese low sidewalk stool (`0.36m`) coffee poses (`HIM`, `HER`, and `DUO` `78`!)
    if has_low_stool or (
        scene_class in {"cafe_table", "street_walkway", "doorway_shopfront", "ledge_bench"}
        and has_chair
        and not has_laptop
        and shot_scale == "FULL_BODY"
        and rng.random() < 0.30
    ):
        if subject_group == "HIM" and shot_scale == "FULL_BODY":
            _activate("him_sidewalk_stool_coffee", 0.90 if has_low_stool else 0.65)
        elif subject_group == "HER" and shot_scale == "FULL_BODY":
            _activate("her_sidewalk_stool_coffee", 0.90 if has_low_stool else 0.65)
        elif subject_group == "DUO" and shot_scale == "FULL_BODY":
            _activate("duo_sidewalk_stool_chat", 0.90 if has_low_stool else 0.70)

    # 5. Bookstore / workspace half-body
    if scene_class == "bookstore_workspace" and subject_group == "HIM" and shot_scale != "FULL_BODY":
        if has_laptop and has_table:
            _activate("him_cafe_lean_forward", 0.78)
            _activate("him_cafe_hold_cup", 0.45)
        else:
            _activate("him_bookstore_browse", 0.84)

    # 6. Waterfront / seaside / balcony full-body railing
    if scene_class in {"waterfront_beach", "railing_balcony", "rooftop_skyline"}:
        if subject_group == "HER" and shot_scale == "FULL_BODY" and (
            scene_class in {"waterfront_beach", "railing_balcony"} or has_railing
        ):
            _activate("her_railing_sea_breeze", 0.88)

    # 7. Stairs & Tree trunk peek
    if scene_class == "stairs_steps" or has_stairs:
        if subject_group == "HER" and shot_scale == "FULL_BODY":
            _activate("her_stairs_walk_up_back", 0.72)
            _activate("her_stairs_sit_knees", 0.55)
        elif subject_group == "CREW" and shot_scale == "FULL_BODY":
            _activate("crew_stairs_sit_tier", 0.90)

    if (scene_class in {"tree_pole_pillar", "park_foliage", "garden_flowers"} or has_pole_tree) and subject_group == "HER":
        if shot_scale != "FULL_BODY":
            _activate("her_tree_trunk_peek", 0.88)

    # 8. Garden flowers, crosswalk, rooftop
    if scene_class == "garden_flowers" and subject_group == "HER":
        if shot_scale == "PORTRAIT_CLOSEUP":
            _activate("her_flower_smell_closeup", 0.88)
        elif shot_scale == "FULL_BODY":
            _activate("her_flower_crouch_touch", 0.75)

    if scene_class == "crosswalk_intersection":
        if subject_group == "HER":
            _activate("her_crosswalk_stride", 0.85)
        elif subject_group == "HIM":
            _activate("him_crosswalk_stride", 0.85)
        elif subject_group == "DUO":
            _activate("duo_walking_look_each", 0.85)

    if shot_scale == "FULL_BODY":
        beach_hat_idx = pose_id_to_idx.get("her_beach_hat_breeze")
        if beach_hat_idx is not None and sum(multi_hot) > 1.5:
            multi_hot[beach_hat_idx] = 0.0
            if primary_idx == beach_hat_idx:
                valid = [i for i, flag in enumerate(multi_hot) if flag > 0.5]
                if valid:
                    primary_idx = valid[0]

    if preferred_pose_id is not None and preferred_pose_id in pose_id_to_idx:
        pidx = pose_id_to_idx[preferred_pose_id]
        if taxonomy.poses[pidx]["category"] == subject_group:
            multi_hot[pidx] = 1.0
            primary_idx = pidx

    return multi_hot, primary_idx


def optical_center_crop_224(bgr224: np.ndarray, rel_zoom: float) -> np.ndarray:
    """Optically center-crop a 224x224 frame by `1 / rel_zoom` and resize back to 224x224."""
    if rel_zoom <= 1.02:
        return bgr224
    h, w = bgr224.shape[:2]
    cw = max(32, int(round(w / rel_zoom)))
    ch = max(32, int(round(h / rel_zoom)))
    x0 = max(0, (w - cw) // 2)
    y0 = max(0, (h - ch) // 2)
    cropped = bgr224[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def validate_v15_manifest_quality(records: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
    """Strict data quality audit: zero NULL/NaN values, 80-dim pose_multi_hot, 16-dim ref_anchor_multi_hot."""
    null_or_nan = 0
    invalid_bounds = 0
    expected_poses = len(POSE_CLASSES)
    expected_refs = len(REF_ANCHOR_CLASSES)
    assert expected_poses >= 80, f"Expected >= 80 POSE_CLASSES, got {expected_poses}"
    assert expected_refs == 16, f"Expected 16 REF_ANCHOR_CLASSES, got {expected_refs}"
    for r in records:
        for k in (
            "sample_id",
            "source_image_id",
            "scene_index",
            "shot_scale_index",
            "subject_group_code",
            "pose_multi_hot",
            "primary_pose_index",
            "filter_index",
            "telemetry",
            "camera_reg_target",
            "ref_anchor_multi_hot",
            "metric_ref_target",
        ):
            val = r.get(k)
            if val is None:
                null_or_nan += 1
            elif isinstance(val, list) and any(
                (x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))) for x in val
            ):
                null_or_nan += 1
        if len(r.get("pose_multi_hot", [])) != expected_poses:
            invalid_bounds += 1
        if len(r.get("ref_anchor_multi_hot", [])) != expected_refs:
            invalid_bounds += 1
        if len(r.get("metric_ref_target", [])) != 6:
            invalid_bounds += 1
        if not (0 <= int(r["scene_index"]) < len(SCENE_CLASSES)):
            invalid_bounds += 1
        if not (0 <= int(r["shot_scale_index"]) < len(SHOT_SCALE_CLASSES)):
            invalid_bounds += 1
        if not (0 <= int(r["filter_index"]) < len(FILTER_CLASSES)):
            invalid_bounds += 1
        if not (0 <= int(r["primary_pose_index"]) < expected_poses):
            invalid_bounds += 1
    if null_or_nan > 0 or invalid_bounds > 0:
        raise ValueError(
            f"Data quality failure in {split_name}: null_or_nan={null_or_nan}, invalid_bounds={invalid_bounds}"
        )
    return {"rows": len(records), "null_or_nan": null_or_nan, "invalid_bounds": invalid_bounds}


def _read_raw_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_v15_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_scene_train_samples: int = 950,
    min_pose_train_samples: int = 750,
    seed: int = 202615,
) -> dict[str, Any]:
    """Build zero-leakage v15 dataset across 20 scenes, 80 Pinterest poses, and 16 metric rulers."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.poses) == 80, f"Expected 80 poses in taxonomy, got {len(taxonomy.poses)}"
    pose_id_to_idx = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    train_base = _read_raw_jsonl(manifests_dir / "train_v12_backup.jsonl")
    val_base = _read_raw_jsonl(manifests_dir / "val_v12_backup.jsonl")
    test_base = _read_raw_jsonl(manifests_dir / "test_v12_backup.jsonl")
    assert_no_group_leakage(train_base, val_base, test_base)

    raw_records = _read_raw_jsonl(data_dir / "raw_index.jsonl")
    teacher_cache = json.loads((data_dir / "v10_vision_teacher_cache.json").read_text(encoding="utf-8"))
    raw_by_sid: dict[str, dict[str, Any]] = {}
    teacher_by_sid: dict[str, dict[str, Any]] = {}
    for raw_r, t_m in zip(raw_records, teacher_cache):
        sid = str(raw_r["source_image_id"])
        if sid not in raw_by_sid:
            raw_by_sid[sid] = raw_r
            teacher_by_sid[sid] = t_m

    rng = np.random.default_rng(seed)

    def _upgrade_split_records(records: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        upgraded: list[dict[str, Any]] = []
        for rec in records:
            r = dict(rec)
            sid = str(r["source_image_id"])
            raw_r = raw_by_sid[sid]
            t_m = teacher_by_sid[sid]
            img_path = data_dir / str(r["image_rel_path"])
            bgr224 = cv2.imread(str(img_path))

            new_scene = infer_v13_scene_class(r, raw_r, t_m, bgr224)
            strong_objs: dict[str, float] = {}
            max_scooter_area = 0.0
            for o in t_m.get("objects", []):
                cat = str(o.get("category", ""))
                sc = float(o.get("score", 0.0))
                if sc > strong_objs.get(cat, 0.0):
                    strong_objs[cat] = sc
                if cat in {"motorcycle", "bicycle"} and sc >= 0.44:
                    bx = o.get("box_norm") or [0, 0, 0, 0]
                    ar = max(0.0, float(bx[2]) - float(bx[0])) * max(0.0, float(bx[3]) - float(bx[1]))
                    if ar > max_scooter_area:
                        max_scooter_area = ar

            # Disambiguate parked scooter/bicycle (4-7m) in front of building facade!
            if (
                new_scene in {"wall_facade", "street_walkway"}
                and max_scooter_area >= 0.024
                and not r.get("is_real_human_gt")
                and int(t_m.get("person_count", 0)) == 0
            ):
                new_scene = "vehicle_motorbike_side"

            r["scene_class"] = new_scene
            r["scene_index"] = int(taxonomy.scene_to_index[new_scene])

            repair_empty_scene_v10_zoom_clip_target(r)

            refs16, geom6, has_mref = upgrade_16class_metric_rulers(
                rec=r,
                t_m=t_m,
                scene_class=new_scene,
                subject_group=str(r["subject_group"]),
            )
            r["ref_anchor_multi_hot"] = refs16
            r["metric_ref_target"] = geom6
            r["has_metric_ref"] = has_mref

            body_h_cur = float(r["camera_reg_target"][5])
            zoom_cur = float(r.get("applied_zoom_ratio", 1.0))
            pose_mh, prim_idx = compute_v15_pose_targets(
                taxonomy=taxonomy,
                pose_id_to_idx=pose_id_to_idx,
                scene_class=new_scene,
                subject_group=str(r["subject_group"]),
                shot_scale=str(r["shot_scale"]),
                refs16=refs16,
                strong_objs=strong_objs,
                body_h=body_h_cur,
                zoom_ratio=zoom_cur,
                rng=rng,
            )
            r["pose_multi_hot"] = pose_mh
            r["primary_pose_index"] = prim_idx
            r["filter_index"] = assign_v13_filter_index(
                bgr224=bgr224,
                scene_class=new_scene,
                shot_scale=str(r["shot_scale"]),
                rng=rng,
            )
            if not r.get("is_real_human_gt"):
                pmeta = poses_by_idx[prim_idx]
                ideal_pitch = 0.5 * (
                    float(pmeta["ideal_pitch_range_deg"][0]) + float(pmeta["ideal_pitch_range_deg"][1])
                )
                ideal_zoom = float(
                    np.clip(
                        0.5 * (float(pmeta["ideal_zoom_range"][0]) + float(pmeta["ideal_zoom_range"][1])),
                        0.5,
                        2.8,
                    )
                )
                pitch_deg = float(r.get("applied_pitch_deg", 0.0))
                roll_deg = float(r.get("applied_roll_deg", 0.0))
                zoom_ratio = max(0.25, zoom_cur)
                reg_t = list(r["camera_reg_target"])
                reg_t[0] = round(float(ideal_pitch - pitch_deg), 4)
                reg_t[1] = round(float(-roll_deg), 4)
                reg_t[2] = round(float(math.log2(ideal_zoom / zoom_ratio)), 4)
                r["camera_reg_target"] = reg_t

            upgraded.append(r)
        LOGGER.info("Upgraded %s split (%d rows) to 20 scenes, 80 poses & 16 metric rulers", split_name, len(upgraded))
        return upgraded

    train_rows = _upgrade_split_records(train_base, "train")
    val_rows = _upgrade_split_records(val_base, "val")
    test_rows = _upgrade_split_records(test_base, "test")

    # === Synthesize optically-true zoom & multi-style views STRICTLY inside `train` ===
    train_out_dir = data_dir / "samples" / "train"
    train_out_dir.mkdir(parents=True, exist_ok=True)

    by_scene_train: dict[str, list[dict[str, Any]]] = defaultdict(list)
    car_train_pool: list[dict[str, Any]] = []
    scooter_train_pool: list[dict[str, Any]] = []
    bike_train_pool: list[dict[str, Any]] = []
    chair_table_train_pool: list[dict[str, Any]] = []
    low_stool_train_pool: list[dict[str, Any]] = []
    courtyard_plant_pool: list[dict[str, Any]] = []
    railing_sea_train_pool: list[dict[str, Any]] = []
    stairs_train_pool: list[dict[str, Any]] = []
    tree_pole_train_pool: list[dict[str, Any]] = []
    indoor_mirror_pool: list[dict[str, Any]] = []

    for r in train_rows:
        sc = str(r["scene_class"])
        by_scene_train[sc].append(r)
        refs16 = list(r["ref_anchor_multi_hot"])
        sid = str(r["source_image_id"])
        objs = {str(o["category"]): float(o["score"]) for o in teacher_by_sid[sid].get("objects", [])}
        if refs16[9] > 0.5 or objs.get("car", 0.0) >= 0.35:
            car_train_pool.append(r)
        if refs16[7] > 0.5 or objs.get("motorcycle", 0.0) >= 0.34:
            scooter_train_pool.append(r)
        if refs16[8] > 0.5 or objs.get("bicycle", 0.0) >= 0.32:
            bike_train_pool.append(r)
        if (refs16[10] > 0.5 or objs.get("chair", 0.0) >= 0.28) and (
            refs16[12] > 0.5 or sc in {"cafe_table", "bookstore_workspace"}
        ):
            chair_table_train_pool.append(r)
        if refs16[11] > 0.5 or (
            sc in {"cafe_table", "street_walkway", "doorway_shopfront"} and objs.get("chair", 0.0) >= 0.28
        ):
            low_stool_train_pool.append(r)
        if refs16[15] > 0.5 or (sc in {"garden_flowers", "park_foliage", "cafe_table", "ledge_bench"} and len(objs) >= 2):
            courtyard_plant_pool.append(r)
        if sc in {"waterfront_beach", "railing_balcony"} or (refs16[5] > 0.5 and sc == "rooftop_skyline"):
            railing_sea_train_pool.append(r)
        if sc == "stairs_steps" or refs16[4] > 0.5:
            stairs_train_pool.append(r)
        if sc in {"tree_pole_pillar", "park_foliage"} or refs16[0] > 0.5 or refs16[1] > 0.5:
            tree_pole_train_pool.append(r)
        if sc in {"mirror_elevator_indoor", "indoor_window", "corridor_arch"} and not (
            set(objs) & {"car", "motorcycle", "bicycle", "bus", "truck"}
        ):
            indoor_mirror_pool.append(r)

    synth_counter = 0

    def _clone_styled_train_sample(
        base_rec: dict[str, Any],
        target_scene: str,
        target_group: str,
        target_scale: str,
        preferred_pose_id: str | None = None,
        render_mirror_bezel: bool = False,
        night_neon_tint: bool = False,
    ) -> dict[str, Any] | None:
        nonlocal synth_counter
        src_img_path = data_dir / str(base_rec["image_rel_path"])
        bgr = cv2.imread(str(src_img_path))
        if bgr is None:
            return None

        aug = bgr.copy()
        if render_mirror_bezel:
            aug = synthesize_mirror_bezel_224(aug, rng)

        base_zoom = max(0.60, float(base_rec.get("applied_zoom_ratio", 1.0)))
        old_reg = list(base_rec["camera_reg_target"])
        cx, cy, bh = float(old_reg[3]), float(old_reg[4]), float(old_reg[5])
        foot_y = float(base_rec.get("foot_y_target", min(0.98, cy + 0.5 * bh)))
        contact_xy = list(base_rec.get("contact_xy_target", [cx, foot_y]))
        ref_t = list(base_rec.get("metric_ref_target", [cx, foot_y, 0.25, bh, 0.55, 0.30]))

        # Optically true zoom cropping: pixels & subject height scale together while physical dist_m stays invariant!
        if target_scene == "mirror_elevator_indoor":
            if target_scale == "FULL_BODY":
                rel_zoom = float(rng.uniform(1.0, 1.38))
                aug = optical_center_crop_224(aug, rel_zoom)
                zoom = base_zoom * rel_zoom
                # Pinterest Style 1: standing on real floor in front of mirror bottom edge (`mép gương`)
                mirror_bot_y = min(0.96, 0.5 + (0.85 - 0.5) * rel_zoom)
                foot_y = float(np.clip(mirror_bot_y + rng.uniform(0.015, 0.045), 0.84, 0.968))
                bh = float(np.clip(0.47 * rel_zoom * rng.uniform(0.93, 1.08), 0.40, 0.72))
                cx = float(rng.uniform(0.46, 0.54))
                cy = float(np.clip(foot_y - 0.5 * bh, 0.30, 0.74))
                contact_xy = [cx, foot_y]
            else:
                rel_zoom = float(rng.uniform(1.58, 1.88))
                aug = optical_center_crop_224(aug, rel_zoom)
                zoom = max(1.60, base_zoom * rel_zoom)
                # Pinterest Style 2: waist-up mirror selfie flush at bottom
                foot_y = 0.985
                bh = float(rng.uniform(0.56, 0.72))
                cx = float(rng.uniform(0.45, 0.55))
                cy = float(np.clip(foot_y - 0.5 * bh, 0.48, 0.72))
                contact_xy = [cx, foot_y]
        elif target_scale == "PORTRAIT_CLOSEUP":
            rel_zoom = float(np.clip(rng.uniform(1.62, 2.10) / max(1.0, base_zoom), 1.0, 2.0))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = max(1.65, base_zoom * rel_zoom)
            bh = float(np.clip(max(bh * rel_zoom, rng.uniform(0.62, 0.82)), 0.55, 0.88))
            foot_y = float(rng.uniform(0.94, 0.985))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.42, 0.68))
        elif target_scale == "HALF_BODY":
            rel_zoom = float(np.clip(rng.uniform(1.26, 1.65) / max(1.0, base_zoom), 1.0, 1.75))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = max(1.25, base_zoom * rel_zoom)
            bh = float(np.clip(max(bh * rel_zoom, rng.uniform(0.52, 0.74)), 0.46, 0.84))
            foot_y = float(rng.uniform(0.92, 0.985))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.42, 0.72))
        else:
            rel_zoom = float(rng.uniform(1.0, 1.15))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = float(np.clip(base_zoom * rel_zoom, 0.65, 1.45))
            bh = float(np.clip(bh * rel_zoom, 0.19, 0.80))
            foot_y = float(np.clip(0.5 + (foot_y - 0.5) * rel_zoom, 0.56, 0.97))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.24, 0.78))

        if night_neon_tint:
            f = aug.astype(np.float32)
            f[:, :, 0] = np.clip(f[:, :, 0] * 0.68 + 18.0, 0, 255)
            f[:, :, 1] = np.clip(f[:, :, 1] * 0.46 + 6.0, 0, 255)
            f[:, :, 2] = np.clip(f[:, :, 2] * 0.56 + 14.0, 0, 255)
            aug = f.astype(np.uint8)
        else:
            alpha = float(rng.uniform(0.90, 1.11))
            beta = float(rng.uniform(-10.0, 10.0))
            aug = np.clip(aug.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        flip_h = bool(rng.random() < 0.5)
        if flip_h:
            aug = cv2.flip(aug, 1)
            cx = round(1.0 - cx, 5)
            contact_xy[0] = round(1.0 - float(contact_xy[0]), 5)
            ref_t[0] = round(1.0 - float(ref_t[0]), 5)

        synth_counter += 1
        sid = str(base_rec["source_image_id"])
        sample_id = f"{sid}_v15_{synth_counter:05d}"
        rel_path = f"samples/train/{sample_id}.jpg"
        cv2.imwrite(str(data_dir / rel_path), aug, [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY])

        new_r = dict(base_rec)
        new_r["sample_id"] = sample_id
        new_r["image_rel_path"] = rel_path
        new_r["is_real_human_gt"] = False
        new_r["scene_class"] = target_scene
        new_r["scene_index"] = int(taxonomy.scene_to_index[target_scene])
        new_r["subject_group"] = target_group
        new_r["subject_group_code"] = int(taxonomy.subject_groups[target_group])
        new_r["shot_scale"] = target_scale
        new_r["shot_scale_index"] = int(taxonomy.shot_scales[target_scale]["index"])
        shot_hint = float(taxonomy.shot_scales[target_scale]["hint_code"])

        cx_c, cy_c, bh_c = clamp_anchor_target((cx, cy, bh))
        pitch_deg = float(base_rec.get("applied_pitch_deg", 0.0)) + float(rng.uniform(-2.0, 2.0))
        roll_deg = (
            -float(base_rec.get("applied_roll_deg", 0.0))
            if flip_h
            else float(base_rec.get("applied_roll_deg", 0.0))
        )

        refs16 = list(base_rec["ref_anchor_multi_hot"])
        if target_scene == "mirror_elevator_indoor" or render_mirror_bezel:
            refs16[14] = 1.0
        # Physical distance `ref_t[5]` stays zoom-invariant, while `ref_t[3]` reflects zoomed height!
        ref_t[3] = round(bh_c, 5)
        new_r["ref_anchor_multi_hot"] = refs16
        new_r["has_metric_ref"] = max(float(base_rec.get("has_metric_ref", 0.0)), 1.0 if sum(refs16) > 0.5 else 0.0)

        objs_map = {str(o["category"]): float(o["score"]) for o in teacher_by_sid[sid].get("objects", [])}
        pose_mh, prim_idx = compute_v15_pose_targets(
            taxonomy=taxonomy,
            pose_id_to_idx=pose_id_to_idx,
            scene_class=target_scene,
            subject_group=target_group,
            shot_scale=target_scale,
            refs16=refs16,
            strong_objs=objs_map,
            body_h=bh_c,
            zoom_ratio=zoom,
            rng=rng,
            preferred_pose_id=preferred_pose_id,
        )
        pmeta = poses_by_idx[prim_idx]
        ideal_pitch = 0.5 * (float(pmeta["ideal_pitch_range_deg"][0]) + float(pmeta["ideal_pitch_range_deg"][1]))
        ideal_zoom = float(
            np.clip(
                0.5 * (float(pmeta["ideal_zoom_range"][0]) + float(pmeta["ideal_zoom_range"][1])),
                0.5,
                2.8,
            )
        )
        delta_pitch = round(float(ideal_pitch - pitch_deg), 4)
        delta_roll = round(float(-roll_deg), 4)
        delta_zoom_log2 = round(float(math.log2(ideal_zoom / max(0.25, zoom))), 4)

        new_r["pose_multi_hot"] = pose_mh
        new_r["primary_pose_index"] = prim_idx
        new_r["filter_index"] = assign_v13_filter_index(aug, target_scene, target_scale, rng)
        new_r["applied_pitch_deg"] = round(pitch_deg, 4)
        new_r["applied_roll_deg"] = round(roll_deg, 4)
        new_r["applied_zoom_ratio"] = round(zoom, 4)
        new_r["telemetry"] = build_telemetry(
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            zoom_ratio=zoom,
            subject_group_code=int(new_r["subject_group_code"]),
            shot_scale_hint=shot_hint,
        )
        new_r["camera_reg_target"] = [
            delta_pitch,
            delta_roll,
            delta_zoom_log2,
            round(cx_c, 5),
            round(cy_c, 5),
            round(bh_c, 5),
        ]
        new_r["foot_y_target"] = round(float(np.clip(cy_c + 0.5 * bh_c, 0.52, 0.985)), 5)
        new_r["body_h_target"] = round(bh_c, 5)
        new_r["contact_xy_target"] = [round(float(contact_xy[0]), 5), round(float(contact_xy[1]), 5)]
        new_r["metric_ref_target"] = ref_t
        return new_r

    # Pass A: Top up every scene in `SCENE_CLASSES` (with 1,350 target for mirror & 1,450 for vehicle)
    scene_counts = Counter(str(r["scene_class"]) for r in train_rows)
    added_rows: list[dict[str, Any]] = []
    groups_cycle = ("HER", "HIM", "DUO", "CREW")
    scales_cycle = ("FULL_BODY", "FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP")

    for sc in SCENE_CLASSES:
        target_cnt = (
            max(min_scene_train_samples, 1350)
            if sc == "mirror_elevator_indoor"
            else (max(min_scene_train_samples, 1450) if sc == "vehicle_motorbike_side" else min_scene_train_samples)
        )
        need = max(0, target_cnt - scene_counts[sc])
        if need == 0:
            continue
        pool = list(by_scene_train.get(sc, []))
        if sc == "mirror_elevator_indoor" and len(pool) < 200:
            pool = pool + indoor_mirror_pool
        elif sc == "vehicle_motorbike_side" and scooter_train_pool:
            pool = pool + scooter_train_pool
        if not pool:
            continue
        for k in range(need):
            base_r = pool[int(rng.integers(0, len(pool)))]
            grp = groups_cycle[k % len(groups_cycle)]
            if sc == "mirror_elevator_indoor":
                # 55% Pinterest Style 1 (FULL_BODY standing before mirror edge), 45% Style 2 (HALF_BODY selfie)
                scl = "FULL_BODY" if (k % 20) < 11 else "HALF_BODY"
                bezel = True
            else:
                scl = scales_cycle[k % len(scales_cycle)]
                bezel = False
            neon = sc == "crosswalk_intersection" and (rng.random() < 0.35)
            cloned = _clone_styled_train_sample(
                base_rec=base_r,
                target_scene=sc,
                target_group=grp,
                target_scale=scl,
                render_mirror_bezel=bezel,
                night_neon_tint=neon,
            )
            if cloned is not None:
                added_rows.append(cloned)
                scene_counts[sc] += 1

    # Pass B: Top up ALL 80 poses to >= `min_pose_train_samples`
    pose_counts: Counter[int] = Counter()
    for r in train_rows + added_rows:
        for pi, flag in enumerate(r["pose_multi_hot"]):
            if flag > 0.5:
                pose_counts[int(pi)] += 1

    dedicated_pool_by_pose: dict[str, tuple[list[dict[str, Any]], str]] = {
        "her_car_hood_casual_lean": (car_train_pool, "vehicle_motorbike_side"),
        "her_car_window_portrait": (car_train_pool, "vehicle_motorbike_side"),
        "him_car_hood_casual_lean": (car_train_pool, "vehicle_motorbike_side"),
        "him_car_window_portrait": (car_train_pool, "vehicle_motorbike_side"),
        "duo_car_side_lean": (car_train_pool, "vehicle_motorbike_side"),
        "her_bicycle_basket_stand": (bike_train_pool, "vehicle_motorbike_side"),
        "her_scooter_side_stand_far": (scooter_train_pool or car_train_pool, "vehicle_motorbike_side"),
        "him_scooter_lean_casual": (scooter_train_pool or car_train_pool, "vehicle_motorbike_side"),
        "her_cafe_chair_table_sit": (chair_table_train_pool, "cafe_table"),
        "him_cafe_chair_table_sit": (chair_table_train_pool, "cafe_table"),
        "duo_cafe_table_chat": (chair_table_train_pool, "cafe_table"),
        "him_sidewalk_stool_coffee": (low_stool_train_pool, "cafe_table"),
        "her_sidewalk_stool_coffee": (low_stool_train_pool, "cafe_table"),
        "duo_sidewalk_stool_chat": (low_stool_train_pool, "cafe_table"),
        "her_courtyard_plant_stand": (courtyard_plant_pool, "garden_flowers"),
        "crew_cafe_patio_gather": (courtyard_plant_pool or chair_table_train_pool, "cafe_table"),
        "her_railing_sea_breeze": (railing_sea_train_pool, "waterfront_beach"),
        "her_stairs_walk_up_back": (stairs_train_pool, "stairs_steps"),
        "crew_stairs_sit_tier": (stairs_train_pool, "stairs_steps"),
        "her_tree_trunk_peek": (tree_pole_train_pool, "tree_pole_pillar"),
        "her_mirror_phone_ootd": (indoor_mirror_pool, "mirror_elevator_indoor"),
        "him_mirror_casual_fit": (indoor_mirror_pool, "mirror_elevator_indoor"),
        "duo_mirror_ootd_selfie": (indoor_mirror_pool, "mirror_elevator_indoor"),
        "her_mirror_standing_ootd": (indoor_mirror_pool, "mirror_elevator_indoor"),
        "him_mirror_standing_ootd": (indoor_mirror_pool, "mirror_elevator_indoor"),
        "duo_mirror_standing_ootd": (indoor_mirror_pool, "mirror_elevator_indoor"),
    }

    fixed_scene_poses = {
        "her_car_hood_casual_lean",
        "her_car_window_portrait",
        "him_car_hood_casual_lean",
        "him_car_window_portrait",
        "duo_car_side_lean",
        "her_bicycle_basket_stand",
        "her_scooter_side_stand_far",
        "him_scooter_lean_casual",
        "her_mirror_phone_ootd",
        "him_mirror_casual_fit",
        "duo_mirror_ootd_selfie",
        "her_mirror_standing_ootd",
        "him_mirror_standing_ootd",
        "duo_mirror_standing_ootd",
    }

    for pmeta in taxonomy.poses:
        pidx = int(pmeta["index"])
        pid = str(pmeta["id"])
        need = max(0, min_pose_train_samples - pose_counts[pidx])
        if need == 0:
            continue
        p_cat = str(pmeta["category"])
        p_scale = str(pmeta["shot_scale"])
        compat_scenes = list(pmeta["compatible_scenes"])

        dedicated = dedicated_pool_by_pose.get(pid)
        if dedicated is not None and dedicated[0]:
            pool, primary_scene = dedicated
            use_fixed_scene = pid in fixed_scene_poses
        else:
            primary_scene = compat_scenes[0]
            use_fixed_scene = False
            pool = []
            for cs in compat_scenes:
                pool.extend(by_scene_train.get(cs, []))
            if not pool:
                pool = train_rows

        for k in range(need):
            base_r = pool[int(rng.integers(0, len(pool)))]
            if use_fixed_scene:
                sc_for_sample = primary_scene
            elif dedicated is not None and str(base_r["scene_class"]) in compat_scenes:
                sc_for_sample = str(base_r["scene_class"])
            else:
                sc_for_sample = compat_scenes[k % len(compat_scenes)]
            bezel = sc_for_sample == "mirror_elevator_indoor"
            cloned = _clone_styled_train_sample(
                base_rec=base_r,
                target_scene=sc_for_sample,
                target_group=p_cat,
                target_scale=p_scale,
                preferred_pose_id=pid,
                render_mirror_bezel=bezel,
            )
            if cloned is not None:
                added_rows.append(cloned)
                for pi, flag in enumerate(cloned["pose_multi_hot"]):
                    if flag > 0.5:
                        pose_counts[int(pi)] += 1

    train_final = train_rows + added_rows

    # === Verify 100% Zero Data Leakage & Strict Quality Across All Splits ===
    assert_no_group_leakage(train_final, val_rows, test_rows)
    q_train = validate_v15_manifest_quality(train_final, "train")
    q_val = validate_v15_manifest_quality(val_rows, "val")
    q_test = validate_v15_manifest_quality(test_rows, "test")

    for split_name, rows in (("train", train_final), ("val", val_rows), ("test", test_rows)):
        out_p = manifests_dir / f"{split_name}.jsonl"
        with out_p.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        loaded = load_manifest(out_p)
        assert len(loaded) == len(rows)

    def _split_scene_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnt = Counter(str(r["scene_class"]) for r in rows)
        return {sc: int(cnt.get(sc, 0)) for sc in SCENE_CLASSES}

    def _split_ref_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnt: Counter[str] = Counter()
        for r in rows:
            for ri, flag in enumerate(r["ref_anchor_multi_hot"]):
                if flag > 0.5:
                    cnt[str(REF_ANCHOR_CLASSES[ri])] += 1
        return {rc: int(cnt.get(rc, 0)) for rc in REF_ANCHOR_CLASSES}

    def _split_pose_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        cnt: Counter[str] = Counter()
        for r in rows:
            for pi, flag in enumerate(r["pose_multi_hot"]):
                if flag > 0.5:
                    cnt[str(POSE_CLASSES[pi])] += 1
        ordered = sorted(((str(p), int(cnt.get(str(p), 0))) for p in POSE_CLASSES), key=lambda x: x[1])
        new_8 = {str(POSE_CLASSES[i]): int(cnt.get(str(POSE_CLASSES[i]), 0)) for i in range(72, 80)}
        return {
            "min_pose": ordered[0],
            "max_pose": ordered[-1],
            "bottom_10": ordered[:10],
            "new_8_v15_poses": new_8,
        }

    summary = {
        "version": "v15_depth_mirror_20scenes_80poses_16rulers",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": len(REF_ANCHOR_CLASSES),
        "zero_group_leakage_verified": True,
        "quality_audit": {"train": q_train, "val": q_val, "test": q_test},
        "counts": {
            "train_base": len(train_rows),
            "train_synthesized_multistyle_optically_cropped": len(added_rows),
            "train_total": len(train_final),
            "val_total": len(val_rows),
            "test_total": len(test_rows),
            "test_real_human_gt_untouched": sum(1 for r in test_rows if r.get("is_real_human_gt")),
            "train_with_metric_ref": sum(1 for r in train_final if float(r.get("has_metric_ref", 0.0)) > 0.5),
            "test_with_metric_ref": sum(1 for r in test_rows if float(r.get("has_metric_ref", 0.0)) > 0.5),
        },
        "scene_distribution": {
            "train": _split_scene_counts(train_final),
            "val": _split_scene_counts(val_rows),
            "test": _split_scene_counts(test_rows),
        },
        "ref_ruler_distribution": {
            "train": _split_ref_counts(train_final),
            "test": _split_ref_counts(test_rows),
        },
        "subject_group_distribution_train": dict(Counter(str(r["subject_group"]) for r in train_final)),
        "pose_coverage_train": _split_pose_summary(train_final),
        "pose_coverage_val": _split_pose_summary(val_rows),
        "pose_coverage_test": _split_pose_summary(test_rows),
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifacts_dir / "data_eda_v15_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v15 80-pose 16-ruler dataset summary to %s", summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--min-scene-train-samples", type=int, default=950)
    parser.add_argument("--min-pose-train-samples", type=int, default=750)
    parser.add_argument("--seed", type=int, default=202615)
    args = parser.parse_args()
    summary = build_v15_dataset(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        taxonomy_path=args.taxonomy_path,
        min_scene_train_samples=args.min_scene_train_samples,
        min_pose_train_samples=args.min_pose_train_samples,
        seed=args.seed,
    )
    print(json.dumps(summary["counts"], indent=2))
    print("Train pose min/max:", summary["pose_coverage_train"]["min_pose"], summary["pose_coverage_train"]["max_pose"])
    print("Train new 8 poses:", json.dumps(summary["pose_coverage_train"]["new_8_v15_poses"], indent=2))
    print("Test new 8 poses:", json.dumps(summary["pose_coverage_test"]["new_8_v15_poses"], indent=2))
    print("Train 16-ruler counts:", json.dumps(summary["ref_ruler_distribution"]["train"], indent=2))


if __name__ == "__main__":
    main()
