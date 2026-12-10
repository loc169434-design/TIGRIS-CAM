"""Step 11: Build zero-leakage multi-style balanced dataset (`v14`) across all 20 scenes & 72 poses.

Upgrades `v13` (`60` poses) to `v14` (`72` context-matched poses: `+12` new `HIM` / `HER` / `DUO` / `CREW`
interactive poses indices `60..71`):
1. Starts cleanly from `manifests/{train,val,test}_v12_backup.jsonl` so `val` (`3,045` rows) and
   `test` (`3,033` rows, including `1,482` untouched `is_real_human_gt == True` real-human boxes)
   stay 100% pure with zero synthetic duplicates and zero cross-split `source_image_id` / `dHash` leakage.
2. Contextually maps all 72 poses (`0..71`) in `pose_multi_hot` across `train`, `val`, and `test`
   using physical teacher object boxes, 14-class canonical reference rulers, scene taxonomy,
   subject group (`HER`, `HIM`, `DUO`, `CREW`), and shot scale (`FULL_BODY`, `HALF_BODY`, `PORTRAIT_CLOSEUP`).
3. Synthesizes physically matched multi-style training views (`_v14_*`) STRICTLY inside `train`
   (from `train`-only source images) so all 20 scenes have `>= 650` train samples and all 72 poses
   have `>= 380` positive train samples.
4. Audits zero NULL/NaN values, exact `72`-dim `pose_multi_hot`, and zero cross-split group leakage,
   saving `ml-training/artifacts/data_eda_v14_72poses_summary.json`.
"""

from __future__ import annotations

import argparse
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

import importlib

_v13_mod = importlib.import_module("data_synth.10_build_v13_multistyle_balanced_dataset")
assign_v13_filter_index = _v13_mod.assign_v13_filter_index
infer_v13_scene_class = _v13_mod.infer_v13_scene_class
synthesize_mirror_bezel_224 = _v13_mod.synthesize_mirror_bezel_224

LOGGER = ElapsedLogger("tigris.data_synth.v14")


def compute_v14_pose_targets(
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    scene_class: str,
    subject_group: str,
    shot_scale: str,
    refs: list[float],
    strong_objs: dict[str, float],
    rng: np.random.Generator,
    preferred_pose_id: str | None = None,
) -> tuple[list[float], int]:
    """Context-aware 72-pose multi-label target builder aligning physical props with all 72 poses."""
    multi_hot, primary_idx = compute_pose_targets(
        taxonomy=taxonomy,
        scene_class=scene_class,
        subject_group=subject_group,
        shot_scale=shot_scale,
        rng=rng,
    )

    def _activate(pid: str, make_primary_prob: float = 0.78) -> None:
        nonlocal primary_idx
        idx = pose_id_to_idx.get(pid)
        if idx is None:
            return
        pose_meta = taxonomy.poses[idx]
        if pose_meta["category"] != subject_group:
            return
        multi_hot[idx] = 1.0
        if rng.random() < make_primary_prob:
            primary_idx = idx

    has_pole_tree = len(refs) > 1 and (refs[0] > 0.5 or refs[1] > 0.5)
    has_stairs = len(refs) > 4 and refs[4] > 0.5
    has_railing = len(refs) > 5 and refs[5] > 0.5
    has_scooter = (len(refs) > 7 and refs[7] > 0.5) or strong_objs.get("motorcycle", 0.0) >= 0.35
    has_bike = (len(refs) > 8 and refs[8] > 0.5) or strong_objs.get("bicycle", 0.0) >= 0.35
    has_car = (len(refs) > 9 and refs[9] > 0.5) or strong_objs.get("car", 0.0) >= 0.35
    has_chair = (len(refs) > 10 and refs[10] > 0.5) or strong_objs.get("chair", 0.0) >= 0.30
    has_low_stool = len(refs) > 11 and refs[11] > 0.5
    has_table = (len(refs) > 12 and refs[12] > 0.5) or strong_objs.get("dining table", 0.0) >= 0.30
    has_laptop = strong_objs.get("laptop", 0.0) >= 0.32

    # 1. Vehicle scenes (`HER`, `HIM`, `DUO`)
    if scene_class == "vehicle_motorbike_side" or has_car:
        if subject_group == "HER":
            if has_car:
                if shot_scale == "FULL_BODY":
                    _activate("her_car_hood_casual_lean", 0.88)
                else:
                    _activate("her_car_window_portrait", 0.90)
            elif has_bike and scene_class == "vehicle_motorbike_side":
                _activate("her_bicycle_basket_stand", 0.90)
            elif has_scooter and scene_class == "vehicle_motorbike_side":
                _activate("her_motorbike_hip_lean", 0.88)
        elif subject_group == "HIM":
            if has_car:
                if shot_scale == "FULL_BODY":
                    _activate("him_car_hood_casual_lean", 0.90)
                else:
                    _activate("him_car_window_portrait", 0.92)
            elif scene_class == "vehicle_motorbike_side":
                _activate("him_motorbike_sit_cool", 0.86)
        elif subject_group == "DUO":
            if has_car or scene_class == "vehicle_motorbike_side":
                if shot_scale == "FULL_BODY":
                    _activate("duo_car_side_lean", 0.90)
                else:
                    _activate("duo_back_to_back_cool", 0.80)

    # 2. Cafe chair + table & workspace (`HER`, `HIM`, `DUO`)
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

    # 3. Vietnamese low sidewalk stool (`0.36m`) coffee poses (`HIM` & `HER`)
    if has_low_stool or (
        scene_class in {"cafe_table", "street_walkway", "doorway_shopfront"}
        and has_chair
        and not has_laptop
        and shot_scale == "FULL_BODY"
        and rng.random() < 0.28
    ):
        if subject_group == "HIM" and shot_scale == "FULL_BODY":
            _activate("him_sidewalk_stool_coffee", 0.90 if has_low_stool else 0.60)
        elif subject_group == "HER" and shot_scale == "FULL_BODY":
            _activate("her_sidewalk_stool_coffee", 0.90 if has_low_stool else 0.60)

    # 4. Bookstore / workspace half-body
    if scene_class == "bookstore_workspace" and subject_group == "HIM" and shot_scale != "FULL_BODY":
        if has_laptop and has_table:
            _activate("him_cafe_lean_forward", 0.78)
            _activate("him_cafe_hold_cup", 0.45)
        else:
            _activate("him_bookstore_browse", 0.84)

    # 5. Waterfront / seaside / balcony full-body railing (`her_railing_sea_breeze`)
    if scene_class in {"waterfront_beach", "railing_balcony", "rooftop_skyline"}:
        if subject_group == "HER" and shot_scale == "FULL_BODY" and (
            scene_class in {"waterfront_beach", "railing_balcony"} or has_railing
        ):
            _activate("her_railing_sea_breeze", 0.88)

    # 6. Stairs ascending back-look (`her_stairs_walk_up_back`) & CREW tiered sit (`crew_stairs_sit_tier`)
    if scene_class == "stairs_steps" or has_stairs:
        if subject_group == "HER" and shot_scale == "FULL_BODY":
            _activate("her_stairs_walk_up_back", 0.68)
            _activate("her_stairs_sit_knees", 0.55)
        elif subject_group == "CREW" and shot_scale == "FULL_BODY":
            _activate("crew_stairs_sit_tier", 0.90)

    # 7. Tree trunk / pillar medium shoulder-peek (`her_tree_trunk_peek`)
    if (scene_class in {"tree_pole_pillar", "park_foliage", "garden_flowers"} or has_pole_tree) and subject_group == "HER":
        if shot_scale != "FULL_BODY":
            _activate("her_tree_trunk_peek", 0.88)

    # 8. Indoor full-length mirror OOTD (`HER`, `HIM`, `DUO`)
    if scene_class == "mirror_elevator_indoor":
        if subject_group == "HER":
            _activate("her_mirror_phone_ootd", 0.92)
        elif subject_group == "HIM":
            _activate("him_mirror_casual_fit", 0.92)
        elif subject_group == "DUO":
            _activate("duo_mirror_ootd_selfie", 0.92)

    # 9. Garden flowers, crosswalk, rooftop
    if scene_class == "garden_flowers" and subject_group == "HER":
        if shot_scale == "PORTRAIT_CLOSEUP":
            _activate("her_flower_smell_closeup", 0.88)
        elif shot_scale == "FULL_BODY":
            _activate("her_flower_crouch_touch", 0.82)

    if scene_class == "crosswalk_intersection":
        if subject_group == "HER":
            _activate("her_crosswalk_stride", 0.85)
        elif subject_group == "HIM":
            _activate("him_crosswalk_stride", 0.85)
        elif subject_group == "DUO":
            _activate("duo_walking_look_each", 0.85)

    if scene_class == "rooftop_skyline":
        if subject_group == "HER" and shot_scale != "FULL_BODY":
            _activate("her_rooftop_breeze_arms", 0.85)
        elif subject_group == "HIM":
            _activate("him_rooftop_railing_lean", 0.82)
        elif subject_group == "CREW":
            if shot_scale == "FULL_BODY":
                _activate("crew_four_v_formation", 0.80)
            else:
                _activate("crew_table_toast", 0.82)

    # Never activate waist-cropped HALF_BODY beach hat pose on wide FULL_BODY frames!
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


def validate_v14_manifest_quality(records: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
    """Strict data quality check: zero NULL/NaN values, 72-dim pose_multi_hot, valid index bounds."""
    null_or_nan = 0
    invalid_bounds = 0
    expected_poses = len(POSE_CLASSES)
    assert expected_poses == 72, f"Expected 72 POSE_CLASSES, got {expected_poses}"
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
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_v14_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_scene_train_samples: int = 650,
    min_pose_train_samples: int = 380,
    seed: int = 202614,
) -> dict[str, Any]:
    """Build zero-leakage v14 multi-style balanced dataset across all 20 scenes & 72 poses."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.poses) == 72, f"Expected 72 poses in taxonomy, got {len(taxonomy.poses)}"
    pose_id_to_idx = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    for sp in ("train", "val", "test"):
        bak_p = manifests_dir / f"{sp}_v12_backup.jsonl"
        if not bak_p.is_file():
            shutil.copy2(manifests_dir / f"{sp}.jsonl", bak_p)

    train_base = _read_raw_jsonl(manifests_dir / "train_v12_backup.jsonl")
    val_base = _read_raw_jsonl(manifests_dir / "val_v12_backup.jsonl")
    test_base = _read_raw_jsonl(manifests_dir / "test_v12_backup.jsonl")
    assert_no_group_leakage(train_base, val_base, test_base)

    raw_records = [
        json.loads(line)
        for line in (data_dir / "raw_index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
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
            r["scene_class"] = new_scene
            r["scene_index"] = int(taxonomy.scene_to_index[new_scene])

            strong_objs: dict[str, float] = {}
            for o in t_m.get("objects", []):
                cat = str(o.get("category", ""))
                sc = float(o.get("score", 0.0))
                if sc > strong_objs.get(cat, 0.0):
                    strong_objs[cat] = sc

            refs = list(r.get("ref_anchor_multi_hot") or [0.0] * 14)
            pose_mh, prim_idx = compute_v14_pose_targets(
                taxonomy=taxonomy,
                pose_id_to_idx=pose_id_to_idx,
                scene_class=new_scene,
                subject_group=str(r["subject_group"]),
                shot_scale=str(r["shot_scale"]),
                refs=refs,
                strong_objs=strong_objs,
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
                zoom_ratio = max(0.25, float(r.get("applied_zoom_ratio", 1.0)))
                reg_t = list(r["camera_reg_target"])
                reg_t[0] = round(float(ideal_pitch - pitch_deg), 4)
                reg_t[1] = round(float(-roll_deg), 4)
                reg_t[2] = round(float(math.log2(ideal_zoom / zoom_ratio)), 4)
                r["camera_reg_target"] = reg_t

            upgraded.append(r)
        LOGGER.info("Upgraded %s split (%d rows) to 20 scenes & 72 poses", split_name, len(upgraded))
        return upgraded

    train_rows = _upgrade_split_records(train_base, "train")
    val_rows = _upgrade_split_records(val_base, "val")
    test_rows = _upgrade_split_records(test_base, "test")

    # === Synthesize multi-style balanced views STRICTLY inside `train` (`val` and `test` stay 100% pure!) ===
    train_out_dir = data_dir / "samples" / "train"
    train_out_dir.mkdir(parents=True, exist_ok=True)

    by_scene_train: dict[str, list[dict[str, Any]]] = defaultdict(list)
    car_train_pool: list[dict[str, Any]] = []
    bike_train_pool: list[dict[str, Any]] = []
    chair_table_train_pool: list[dict[str, Any]] = []
    low_stool_train_pool: list[dict[str, Any]] = []
    railing_sea_train_pool: list[dict[str, Any]] = []
    stairs_train_pool: list[dict[str, Any]] = []
    tree_pole_train_pool: list[dict[str, Any]] = []
    indoor_mirror_pool: list[dict[str, Any]] = []

    for r in train_rows:
        sc = str(r["scene_class"])
        by_scene_train[sc].append(r)
        refs = list(r.get("ref_anchor_multi_hot") or [0.0] * 14)
        sid = str(r["source_image_id"])
        objs = {str(o["category"]): float(o["score"]) for o in teacher_by_sid[sid].get("objects", [])}
        if (len(refs) > 9 and refs[9] > 0.5) or objs.get("car", 0.0) >= 0.35:
            car_train_pool.append(r)
        if (len(refs) > 8 and refs[8] > 0.5) or objs.get("bicycle", 0.0) >= 0.32:
            bike_train_pool.append(r)
        if ((len(refs) > 10 and refs[10] > 0.5) or objs.get("chair", 0.0) >= 0.28) and (
            (len(refs) > 12 and refs[12] > 0.5) or sc in {"cafe_table", "bookstore_workspace"}
        ):
            chair_table_train_pool.append(r)
        if (len(refs) > 11 and refs[11] > 0.5) or (
            sc in {"cafe_table", "street_walkway", "doorway_shopfront"} and objs.get("chair", 0.0) >= 0.28
        ):
            low_stool_train_pool.append(r)
        if sc in {"waterfront_beach", "railing_balcony"} or (
            len(refs) > 5 and refs[5] > 0.5 and sc == "rooftop_skyline"
        ):
            railing_sea_train_pool.append(r)
        if sc == "stairs_steps" or (len(refs) > 4 and refs[4] > 0.5):
            stairs_train_pool.append(r)
        if sc in {"tree_pole_pillar", "park_foliage"} or (
            len(refs) > 1 and (refs[0] > 0.5 or refs[1] > 0.5)
        ):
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

        synth_counter += 1
        sid = str(base_rec["source_image_id"])
        sample_id = f"{sid}_v14_{synth_counter:05d}"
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

        old_reg = list(base_rec["camera_reg_target"])
        cx, cy, bh = float(old_reg[3]), float(old_reg[4]), float(old_reg[5])
        foot_y = float(base_rec.get("foot_y_target", min(0.98, cy + 0.5 * bh)))
        contact_xy = list(base_rec.get("contact_xy_target", [cx, foot_y]))
        ref_t = list(base_rec.get("metric_ref_target", [cx, foot_y, 0.25, bh, 0.55, 0.30]))

        if flip_h:
            cx = round(1.0 - cx, 5)
            contact_xy[0] = round(1.0 - float(contact_xy[0]), 5)
            ref_t[0] = round(1.0 - float(ref_t[0]), 5)

        zoom = float(base_rec.get("applied_zoom_ratio", 1.0))
        if target_scale == "PORTRAIT_CLOSEUP":
            zoom = float(rng.uniform(1.65, 2.20))
            bh = float(np.clip(rng.uniform(0.64, 0.84), 0.55, 0.88))
            foot_y = float(rng.uniform(0.94, 0.985))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.42, 0.68))
        elif target_scale == "HALF_BODY":
            zoom = float(rng.uniform(1.26, 1.72))
            bh = float(np.clip(rng.uniform(0.54, 0.76), 0.46, 0.84))
            foot_y = float(rng.uniform(0.92, 0.985))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.42, 0.72))
        else:
            zoom = float(np.clip(zoom * rng.uniform(0.92, 1.12), 0.65, 1.45))
            if bh > 0.82:
                bh = float(rng.uniform(0.46, 0.72))
                cy = float(np.clip(foot_y - 0.5 * bh, 0.28, 0.76))

        cx_c, cy_c, bh_c = clamp_anchor_target((cx, cy, bh))
        pitch_deg = float(base_rec.get("applied_pitch_deg", 0.0)) + float(rng.uniform(-2.0, 2.0))
        roll_deg = (
            -float(base_rec.get("applied_roll_deg", 0.0))
            if flip_h
            else float(base_rec.get("applied_roll_deg", 0.0))
        )

        objs_map = {str(o["category"]): float(o["score"]) for o in teacher_by_sid[sid].get("objects", [])}
        refs = list(base_rec.get("ref_anchor_multi_hot") or [0.0] * 14)
        pose_mh, prim_idx = compute_v14_pose_targets(
            taxonomy=taxonomy,
            pose_id_to_idx=pose_id_to_idx,
            scene_class=target_scene,
            subject_group=target_group,
            shot_scale=target_scale,
            refs=refs,
            strong_objs=objs_map,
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

    # Pass A: Top up every scene in `SCENE_CLASSES` (20 scenes) to >= `min_scene_train_samples`
    scene_counts = Counter(str(r["scene_class"]) for r in train_rows)
    added_rows: list[dict[str, Any]] = []
    groups_cycle = ("HER", "HIM", "DUO", "CREW")
    scales_cycle = ("FULL_BODY", "FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP")

    for sc in SCENE_CLASSES:
        need = max(0, min_scene_train_samples - scene_counts[sc])
        if need == 0:
            continue
        pool = by_scene_train.get(sc, [])
        if sc == "mirror_elevator_indoor" and len(pool) < 120:
            pool = pool + indoor_mirror_pool
        if not pool:
            continue
        for k in range(need):
            base_r = pool[int(rng.integers(0, len(pool)))]
            grp = groups_cycle[k % len(groups_cycle)]
            scl = "HALF_BODY" if sc == "mirror_elevator_indoor" else scales_cycle[k % len(scales_cycle)]
            bezel = sc == "mirror_elevator_indoor" and (rng.random() < 0.72)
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

    # Pass B: Top up every pose in `POSE_CLASSES` (all 72 poses!) to >= `min_pose_train_samples`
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
        "her_cafe_chair_table_sit": (chair_table_train_pool, "cafe_table"),
        "him_cafe_chair_table_sit": (chair_table_train_pool, "cafe_table"),
        "duo_cafe_table_chat": (chair_table_train_pool, "cafe_table"),
        "him_sidewalk_stool_coffee": (low_stool_train_pool, "cafe_table"),
        "her_sidewalk_stool_coffee": (low_stool_train_pool, "cafe_table"),
        "her_railing_sea_breeze": (railing_sea_train_pool, "waterfront_beach"),
        "her_stairs_walk_up_back": (stairs_train_pool, "stairs_steps"),
        "crew_stairs_sit_tier": (stairs_train_pool, "stairs_steps"),
        "her_tree_trunk_peek": (tree_pole_train_pool, "tree_pole_pillar"),
        "her_mirror_phone_ootd": (indoor_mirror_pool, "mirror_elevator_indoor"),
        "him_mirror_casual_fit": (indoor_mirror_pool, "mirror_elevator_indoor"),
        "duo_mirror_ootd_selfie": (indoor_mirror_pool, "mirror_elevator_indoor"),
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
            use_fixed_scene = pid in {
                "her_car_hood_casual_lean",
                "her_car_window_portrait",
                "him_car_hood_casual_lean",
                "him_car_window_portrait",
                "duo_car_side_lean",
                "her_bicycle_basket_stand",
                "her_mirror_phone_ootd",
                "him_mirror_casual_fit",
                "duo_mirror_ootd_selfie",
            }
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
            bezel = sc_for_sample == "mirror_elevator_indoor" and (rng.random() < 0.72)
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
    q_train = validate_v14_manifest_quality(train_final, "train")
    q_val = validate_v14_manifest_quality(val_rows, "val")
    q_test = validate_v14_manifest_quality(test_rows, "test")

    for split_name, rows in (("train", train_final), ("val", val_rows), ("test", test_rows)):
        out_p = manifests_dir / f"{split_name}.jsonl"
        with out_p.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        # Verify strict `train.dataset.load_manifest` schema validation (`72` pose_multi_hot entries)
        loaded = load_manifest(out_p)
        assert len(loaded) == len(rows)

    def _split_scene_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnt = Counter(str(r["scene_class"]) for r in rows)
        return {sc: int(cnt.get(sc, 0)) for sc in SCENE_CLASSES}

    def _split_pose_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        cnt: Counter[str] = Counter()
        for r in rows:
            for pi, flag in enumerate(r["pose_multi_hot"]):
                if flag > 0.5:
                    cnt[str(POSE_CLASSES[pi])] += 1
        ordered = sorted(((str(p), int(cnt.get(str(p), 0))) for p in POSE_CLASSES), key=lambda x: x[1])
        new_12 = {str(POSE_CLASSES[i]): int(cnt.get(str(POSE_CLASSES[i]), 0)) for i in range(60, 72)}
        return {
            "min_pose": ordered[0],
            "max_pose": ordered[-1],
            "bottom_10": ordered[:10],
            "new_12_v14_poses": new_12,
        }

    summary = {
        "version": "v14_multistyle_20scenes_72poses_balanced",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "zero_group_leakage_verified": True,
        "quality_audit": {"train": q_train, "val": q_val, "test": q_test},
        "counts": {
            "train_base": len(train_rows),
            "train_synthesized_multistyle": len(added_rows),
            "train_total": len(train_final),
            "val_total": len(val_rows),
            "test_total": len(test_rows),
            "test_real_human_gt_untouched": sum(1 for r in test_rows if r.get("is_real_human_gt")),
        },
        "scene_distribution": {
            "train": _split_scene_counts(train_final),
            "val": _split_scene_counts(val_rows),
            "test": _split_scene_counts(test_rows),
        },
        "subject_group_distribution_train": dict(Counter(str(r["subject_group"]) for r in train_final)),
        "pose_coverage_train": _split_pose_summary(train_final),
        "pose_coverage_val": _split_pose_summary(val_rows),
        "pose_coverage_test": _split_pose_summary(test_rows),
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifacts_dir / "data_eda_v14_72poses_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v14 72-pose dataset summary to %s", summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--min-scene-train-samples", type=int, default=650)
    parser.add_argument("--min-pose-train-samples", type=int, default=380)
    parser.add_argument("--seed", type=int, default=202614)
    args = parser.parse_args()
    summary = build_v14_dataset(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        taxonomy_path=args.taxonomy_path,
        min_scene_train_samples=args.min_scene_train_samples,
        min_pose_train_samples=args.min_pose_train_samples,
        seed=args.seed,
    )
    print(json.dumps(summary["counts"], indent=2))
    print("Train pose min/max:", summary["pose_coverage_train"]["min_pose"], summary["pose_coverage_train"]["max_pose"])
    print("Train new 12 poses:", json.dumps(summary["pose_coverage_train"]["new_12_v14_poses"], indent=2))
    print("Test new 12 poses:", json.dumps(summary["pose_coverage_test"]["new_12_v14_poses"], indent=2))


if __name__ == "__main__":
    main()
