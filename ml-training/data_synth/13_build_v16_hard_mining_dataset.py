"""Stage 2 v16 Dataset Builder: Hard-Slice Mining, Real-Mirror De-Biasing & Specialist-First 80-Pose Targets.

Addresses the 4 slice bottlenecks diagnosed from `eval_v15_benchmark.json` (`ml-best-practices`):
1. **Specialist-First 80-Pose Target Sharpening**: Suppresses generic open-plaza filler poses
   (`her_standing_hip`, `her_look_back`, `him_hands_pocket`) when a specific physical prop or architectural
   scene (`stairs`, `scooter`, `car`, `bicycle`, `pole/tree`, `doorway`, `crosswalk`, `low_stool`,
   `chair+table`, `mirror`, `railing`, `bookstore`) is present so specialist poses rank in Top-3.
2. **Real-Mirror De-Biasing (`full_length_mirror` & `mirror_elevator_indoor`)**: Eliminates the synthetic
   black-rectangle shortcut by drawing `72%` of `mirror_elevator_indoor` train augmentations directly from
   real mirror/elevator `train` images (`render_mirror_bezel=False`) and `28%` with varied soft-lit bezel tones.
3. **Hard-Confusion Minority Scene & FAR Depth Mining (`train` only)**: Strengthens `tree_pole_pillar`,
   `doorway_shopfront`, `rooftop_skyline`, `mirror_elevator_indoor`, `bookstore_workspace`, and `FAR (5-9m)`
   scale diversity strictly inside `train`, keeping `val` (`3,045`) and `test` (`3,033`, including `1,482`
   untouched `is_real_human_gt` boxes) 100% group-disjoint (`0` shared `source_image_id`s).
"""

from __future__ import annotations

import importlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.paths import ML_TRAINING_ROOT, REPO_ROOT, resolve_ml_dir
from common.timing import ElapsedLogger
from data_synth.core import (
    SAMPLE_JPEG_QUALITY,
    Taxonomy,
    build_telemetry,
    clamp_anchor_target,
    compute_pose_targets,
    load_taxonomy,
)
from models.tigris_director_net import (
    POSE_CLASSES,
    REF_ANCHOR_CLASSES,
    SCENE_CLASSES,
)
from train.dataset import assert_no_group_leakage, load_manifest

DEFAULT_DATA_DIR = resolve_ml_dir("data")
DEFAULT_ARTIFACTS_DIR = ML_TRAINING_ROOT / "artifacts"
DEFAULT_TAXONOMY_PATH = REPO_ROOT / "shared-spec" / "poses" / "taxonomy_v1.json"

_v13_mod = importlib.import_module("data_synth.10_build_v13_multistyle_balanced_dataset")
_v15_mod = importlib.import_module("data_synth.12_build_v15_depth_mirror_dataset")

assign_v13_filter_index = _v13_mod.assign_v13_filter_index
infer_v13_scene_class = _v13_mod.infer_v13_scene_class
optical_center_crop_224 = _v15_mod.optical_center_crop_224
repair_empty_scene_v10_zoom_clip_target = _v15_mod.repair_empty_scene_v10_zoom_clip_target
upgrade_16class_metric_rulers = _v15_mod.upgrade_16class_metric_rulers
validate_v15_manifest_quality = _v15_mod.validate_v15_manifest_quality

LOGGER = ElapsedLogger("tigris.data_synth.v16")

GENERIC_FILLER_POSES: tuple[str, ...] = (
    "her_standing_hip",
    "her_look_back",
    "her_sitting_ledge",
    "him_hands_pocket",
    "him_sitting_steps",
    "him_jacket_over_shoulder",
    "duo_holding_hands",
    "duo_lean_shoulder",
    "crew_three_standing",
)


def synthesize_natural_mirror_frame_224(bgr224: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render a subtle, realistic wall-margin + soft metallic/wooden mirror bezel without harsh black-box artifacts."""
    out = bgr224.copy()
    h, w = out.shape[:2]
    lx = int(round(w * float(rng.uniform(0.16, 0.28))))
    rx = int(round(w * float(rng.uniform(0.72, 0.84))))
    ty = int(round(h * float(rng.uniform(0.03, 0.14))))
    by = int(round(h * float(rng.uniform(0.83, 0.96))))

    # Warm/neutral plaster wall margin from smoothed image mean color
    mean_bgr = out.mean(axis=(0, 1))
    wall_tint = np.clip(mean_bgr * float(rng.uniform(0.88, 1.12)) + np.array([6.0, 12.0, 16.0]), 35, 225).astype(
        np.uint8
    )
    wall = np.full_like(out, wall_tint)
    noise = rng.normal(0.0, 4.5, size=out.shape).astype(np.float32)
    wall = np.clip(wall.astype(np.float32) + noise, 20, 240).astype(np.uint8)

    # Blend wall outside [lx..rx, ty..by] and keep interior crisp mirror reflection
    mask = np.zeros((h, w, 1), dtype=np.float32)
    mask[ty:by, lx:rx, 0] = 1.0
    mask_soft = cv2.GaussianBlur(mask, (5, 5), sigmaX=1.1)[:, :, None]
    composed = (out.astype(np.float32) * mask_soft + wall.astype(np.float32) * (1.0 - mask_soft)).astype(np.uint8)

    # Subtle bronze / brushed-aluminum / oak thin frame (2-3px)
    frame_tones = [
        (58, 72, 92),   # warm walnut
        (82, 96, 114),  # champagne bronze
        (115, 122, 128),  # brushed silver
        (38, 44, 52),   # matte anodized dark
    ]
    f_col = frame_tones[int(rng.integers(0, len(frame_tones)))]
    thick = int(rng.integers(2, 4))
    cv2.rectangle(composed, (lx, ty), (rx, by), f_col, thickness=thick, lineType=cv2.LINE_AA)
    return composed


def compute_v16_pose_targets(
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
    """Specialist-First 80-pose multi-label target builder (`1..3` crisp positives per context)."""
    base_mh, base_prim = compute_pose_targets(
        taxonomy=taxonomy,
        scene_class=scene_class,
        subject_group=subject_group,
        shot_scale=shot_scale,
        rng=rng,
    )
    specialist_ids: list[str] = []

    def _add_spec(pid: str) -> None:
        idx = pose_id_to_idx.get(pid)
        if idx is not None and taxonomy.poses[idx]["category"] == subject_group and pid not in specialist_ids:
            specialist_ids.append(pid)

    has_pole_tree = refs16[0] > 0.5 or refs16[1] > 0.5
    has_door = refs16[2] > 0.5 or scene_class == "doorway_shopfront"
    has_stairs = refs16[4] > 0.5 or scene_class == "stairs_steps"
    has_railing = refs16[5] > 0.5
    has_scooter = refs16[7] > 0.5 or strong_objs.get("motorcycle", 0.0) >= 0.34
    has_bike = refs16[8] > 0.5 or strong_objs.get("bicycle", 0.0) >= 0.34
    has_car = refs16[9] > 0.5 or strong_objs.get("car", 0.0) >= 0.34
    has_chair = refs16[10] > 0.5 or strong_objs.get("chair", 0.0) >= 0.30
    has_low_stool = refs16[11] > 0.5
    has_table = refs16[12] > 0.5 or strong_objs.get("dining table", 0.0) >= 0.30
    has_crosswalk = refs16[13] > 0.5 or scene_class == "crosswalk_intersection"
    has_mirror = refs16[14] > 0.5 or scene_class == "mirror_elevator_indoor"
    has_plant = refs16[15] > 0.5 or strong_objs.get("potted plant", 0.0) >= 0.30
    has_laptop = strong_objs.get("laptop", 0.0) >= 0.32

    # 1. Indoor Mirror (Pinterest 2-Style)
    if has_mirror:
        is_close_selfie = shot_scale != "FULL_BODY" or zoom_ratio >= 1.58
        if subject_group == "HER":
            if is_close_selfie:
                _add_spec("her_mirror_phone_ootd")
                _add_spec("her_portrait_side_glow")
            else:
                _add_spec("her_mirror_standing_ootd")
                _add_spec("her_street_bag_ootd")
        elif subject_group == "HIM":
            if is_close_selfie:
                _add_spec("him_mirror_casual_fit")
                _add_spec("him_portrait_three_quarter")
            else:
                _add_spec("him_mirror_standing_ootd")
                _add_spec("him_mirror_casual_fit")
        elif subject_group == "DUO":
            if is_close_selfie:
                _add_spec("duo_mirror_ootd_selfie")
                _add_spec("duo_portrait_cheek")
            else:
                _add_spec("duo_mirror_standing_ootd")
                _add_spec("duo_mirror_ootd_selfie")

    # 2. Vehicles (Car / Bicycle / Near vs Mid-Far Scooter)
    elif scene_class == "vehicle_motorbike_side" or has_car or has_scooter or (has_bike and shot_scale == "FULL_BODY"):
        if subject_group == "HER":
            if has_car:
                if shot_scale == "FULL_BODY":
                    _add_spec("her_car_hood_casual_lean")
                    _add_spec("her_car_window_portrait")
                else:
                    _add_spec("her_car_window_portrait")
                    _add_spec("her_car_hood_casual_lean")
            elif has_bike:
                _add_spec("her_bicycle_basket_stand")
                _add_spec("her_street_bag_ootd")
            else:
                if shot_scale == "FULL_BODY" and body_h <= 0.48:
                    _add_spec("her_scooter_side_stand_far")
                    _add_spec("her_motorbike_hip_lean")
                else:
                    _add_spec("her_motorbike_hip_lean")
                    _add_spec("her_scooter_side_stand_far")
        elif subject_group == "HIM":
            if has_car:
                if shot_scale == "FULL_BODY":
                    _add_spec("him_car_hood_casual_lean")
                    _add_spec("him_car_window_portrait")
                else:
                    _add_spec("him_car_window_portrait")
                    _add_spec("him_car_hood_casual_lean")
            else:
                if shot_scale == "FULL_BODY" and body_h <= 0.48:
                    _add_spec("him_scooter_lean_casual")
                    _add_spec("him_motorbike_sit_cool")
                else:
                    _add_spec("him_motorbike_sit_cool")
                    _add_spec("him_scooter_lean_casual")
        elif subject_group == "DUO":
            if has_car or shot_scale == "FULL_BODY":
                _add_spec("duo_car_side_lean")
                _add_spec("duo_back_to_back_cool")
            else:
                _add_spec("duo_back_to_back_cool")

    # 3. Stairs
    elif has_stairs:
        if subject_group == "HER" and shot_scale == "FULL_BODY":
            _add_spec("her_stairs_walk_up_back")
            _add_spec("her_stairs_sit_knees")
        elif subject_group == "HIM" and shot_scale == "FULL_BODY":
            _add_spec("him_stairs_elbow_knee")
            _add_spec("him_sitting_steps")
        elif subject_group == "CREW" and shot_scale == "FULL_BODY":
            _add_spec("crew_stairs_sit_tier")
            _add_spec("crew_four_v_formation")

    # 4. Crosswalk
    elif has_crosswalk:
        if subject_group == "HER" and shot_scale == "FULL_BODY":
            _add_spec("her_crosswalk_stride")
            _add_spec("her_low_angle_stride")
        elif subject_group == "HIM" and shot_scale == "FULL_BODY":
            _add_spec("him_crosswalk_stride")
            _add_spec("him_low_angle_stride")
        elif subject_group == "DUO" and shot_scale == "FULL_BODY":
            _add_spec("duo_walking_look_each")
            _add_spec("duo_pov_follow_me")

    # 5. Doorway & Tree/Pole Pillar
    elif has_door:
        if subject_group == "HER":
            _add_spec("her_doorway_peek_lean")
            if shot_scale == "FULL_BODY":
                _add_spec("her_wall_cross_legs")
        elif subject_group == "HIM":
            _add_spec("him_doorway_frame_lean")
            if shot_scale == "FULL_BODY":
                _add_spec("him_wall_depth_lean")
    elif scene_class == "tree_pole_pillar" or (has_pole_tree and scene_class not in {"cafe_table", "indoor_window"}):
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                _add_spec("her_tree_pole_lean")
                _add_spec("her_tree_trunk_peek")
            else:
                _add_spec("her_tree_trunk_peek")
                _add_spec("her_tree_pole_lean")
        elif subject_group == "HIM":
            _add_spec("him_tree_pole_lean")
            _add_spec("him_wall_depth_lean")

    # 6. Sidewalk Low Stool & Cafe Bistro Table / Bookstore Workspace
    elif has_low_stool and shot_scale == "FULL_BODY":
        if subject_group == "HIM":
            _add_spec("him_sidewalk_stool_coffee")
            _add_spec("him_cafe_chair_table_sit")
        elif subject_group == "HER":
            _add_spec("her_sidewalk_stool_coffee")
            _add_spec("her_cafe_chair_table_sit")
        elif subject_group == "DUO":
            _add_spec("duo_sidewalk_stool_chat")
            _add_spec("duo_bench_sit_chat")
    elif scene_class in {"cafe_table", "bookstore_workspace"}:
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                if has_chair and has_table:
                    _add_spec("her_cafe_chair_table_sit")
                if has_plant:
                    _add_spec("her_courtyard_plant_stand")
                _add_spec("her_sidewalk_stool_coffee")
            elif scene_class == "bookstore_workspace":
                _add_spec("her_reading_book_cafe")
                _add_spec("her_cafe_hold_cup")
            else:
                _add_spec("her_cafe_chin_rest")
                _add_spec("her_cafe_hold_cup")
        elif subject_group == "HIM":
            if shot_scale == "FULL_BODY":
                _add_spec("him_cafe_chair_table_sit")
                _add_spec("him_sidewalk_stool_coffee")
            elif scene_class == "bookstore_workspace" and not has_laptop:
                _add_spec("him_bookstore_browse")
                _add_spec("him_cafe_lean_forward")
            else:
                _add_spec("him_cafe_lean_forward")
                _add_spec("him_cafe_hold_cup")
        elif subject_group == "DUO":
            if shot_scale == "FULL_BODY":
                _add_spec("duo_sidewalk_stool_chat")
                _add_spec("duo_bench_sit_chat")
            else:
                _add_spec("duo_cafe_table_chat")
                _add_spec("duo_halfbody_embrace")
        elif subject_group == "CREW":
            if shot_scale == "FULL_BODY":
                _add_spec("crew_cafe_patio_gather")
                _add_spec("crew_table_toast")
            else:
                _add_spec("crew_table_toast")

    # 7. Waterfront / Balcony / Rooftop & Floral Garden / Courtyard Plant
    elif scene_class in {"waterfront_beach", "railing_balcony", "rooftop_skyline"}:
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                if scene_class == "rooftop_skyline":
                    _add_spec("her_rooftop_breeze_arms")
                _add_spec("her_railing_sea_breeze")
            else:
                _add_spec("her_balcony_lean")
                _add_spec("her_beach_hat_breeze")
        elif subject_group == "HIM":
            if shot_scale == "FULL_BODY" and scene_class == "rooftop_skyline":
                _add_spec("him_rooftop_railing_lean")
            else:
                _add_spec("him_railing_look_away")
    elif scene_class in {"garden_flowers", "park_foliage"}:
        if subject_group == "HER":
            if shot_scale == "PORTRAIT_CLOSEUP":
                _add_spec("her_flower_smell_closeup")
            elif shot_scale == "FULL_BODY":
                if scene_class == "garden_flowers":
                    _add_spec("her_flower_crouch_touch")
                _add_spec("her_courtyard_plant_stand")
                if has_pole_tree:
                    _add_spec("her_tree_pole_lean")
        elif subject_group == "CREW" and shot_scale == "FULL_BODY" and has_plant:
            _add_spec("crew_cafe_patio_gather")

    # If specialist poses matched, replace noisy generic filler multi-hot with crisp specialist targets!
    if specialist_ids:
        multi_hot = [0.0] * len(POSE_CLASSES)
        for pid in specialist_ids[:3]:
            multi_hot[pose_id_to_idx[pid]] = 1.0
        primary_idx = pose_id_to_idx[specialist_ids[0]]
    else:
        multi_hot = list(base_mh)
        primary_idx = int(base_prim)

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
            # Keep at most 2 co-occurring positives so preferred_pose_id dominates!
            if sum(multi_hot) >= 3.0 and not specialist_ids:
                for filler in GENERIC_FILLER_POSES:
                    f_idx = pose_id_to_idx.get(filler)
                    if f_idx is not None and f_idx != pidx and multi_hot[f_idx] > 0.5 and sum(multi_hot) > 1.5:
                        multi_hot[f_idx] = 0.0
            multi_hot[pidx] = 1.0
            primary_idx = pidx

    return multi_hot, primary_idx


def _read_raw_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_v16_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_scene_train_samples: int = 1100,
    min_pose_train_samples: int = 800,
    seed: int = 202616,
) -> dict[str, Any]:
    """Build zero-leakage v16 dataset with hard-slice mining, real-mirror de-biasing & specialist pose labels."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.poses) == 80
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
            pose_mh, prim_idx = compute_v16_pose_targets(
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
        LOGGER.info("Upgraded %s split (%d rows) with v16 specialist-first 80-pose & 16-ruler targets", split_name, len(upgraded))
        return upgraded

    train_rows = _upgrade_split_records(train_base, "train")
    val_rows = _upgrade_split_records(val_base, "val")
    test_rows = _upgrade_split_records(test_base, "test")

    # === Hard-Slice Mining & Real-Mirror De-Biased Synthesis STRICTLY inside `train` ===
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
    real_mirror_only_pool: list[dict[str, Any]] = []
    indoor_glass_pool: list[dict[str, Any]] = []

    for r in train_rows:
        sc = str(r["scene_class"])
        by_scene_train[sc].append(r)
        refs16 = list(r["ref_anchor_multi_hot"])
        sid = str(r["source_image_id"])
        objs = {str(o["category"]): float(o["score"]) for o in teacher_by_sid[sid].get("objects", [])}
        if sc == "mirror_elevator_indoor":
            real_mirror_only_pool.append(r)
        elif sc in {"indoor_window", "corridor_arch"} and not (
            set(objs) & {"car", "motorcycle", "bicycle", "bus", "truck"}
        ):
            indoor_glass_pool.append(r)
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

    synth_counter = 0

    def _clone_v16_train_sample(
        base_rec: dict[str, Any],
        target_scene: str,
        target_group: str,
        target_scale: str,
        preferred_pose_id: str | None = None,
        render_natural_mirror_frame: bool = False,
    ) -> dict[str, Any] | None:
        nonlocal synth_counter
        src_img_path = data_dir / str(base_rec["image_rel_path"])
        bgr = cv2.imread(str(src_img_path))
        if bgr is None:
            return None

        aug = bgr.copy()
        if render_natural_mirror_frame:
            aug = synthesize_natural_mirror_frame_224(aug, rng)

        base_zoom = max(0.60, float(base_rec.get("applied_zoom_ratio", 1.0)))
        old_reg = list(base_rec["camera_reg_target"])
        cx, cy, bh = float(old_reg[3]), float(old_reg[4]), float(old_reg[5])
        foot_y = float(base_rec.get("foot_y_target", min(0.98, cy + 0.5 * bh)))
        contact_xy = list(base_rec.get("contact_xy_target", [cx, foot_y]))
        ref_t = list(base_rec.get("metric_ref_target", [cx, foot_y, 0.25, bh, 0.55, 0.30]))

        if target_scene == "mirror_elevator_indoor":
            if target_scale == "FULL_BODY":
                rel_zoom = float(rng.uniform(1.0, 1.32))
                aug = optical_center_crop_224(aug, rel_zoom)
                zoom = base_zoom * rel_zoom
                foot_y = float(rng.uniform(0.85, 0.965))
                bh = float(np.clip((bh if not render_natural_mirror_frame else 0.48) * rel_zoom * rng.uniform(0.92, 1.08), 0.36, 0.74))
                cx = float(rng.uniform(0.45, 0.55))
                cy = float(np.clip(foot_y - 0.5 * bh, 0.28, 0.74))
                contact_xy = [cx, foot_y]
            else:
                rel_zoom = float(rng.uniform(1.52, 1.92))
                aug = optical_center_crop_224(aug, rel_zoom)
                zoom = max(1.60, base_zoom * rel_zoom)
                foot_y = 0.985
                bh = float(rng.uniform(0.58, 0.76))
                cx = float(rng.uniform(0.45, 0.55))
                cy = float(np.clip(foot_y - 0.5 * bh, 0.54, 0.72))
                contact_xy = [cx, 0.985]
        elif target_scale == "HALF_BODY" and str(base_rec["shot_scale"]) == "FULL_BODY":
            rel_zoom = float(rng.uniform(1.30, 1.62))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = max(1.18, base_zoom * rel_zoom)
            bh = float(np.clip(max(bh * rel_zoom, 0.52), 0.52, 0.78))
            foot_y = 0.982
            cy = float(np.clip(foot_y - 0.5 * bh, 0.44, 0.72))
            cx = float(np.clip(0.5 + (cx - 0.5) * rel_zoom, 0.20, 0.80))
            contact_xy = [
                float(np.clip(0.5 + (float(contact_xy[0]) - 0.5) * rel_zoom, 0.08, 0.92)),
                float(np.clip(0.5 + (float(contact_xy[1]) - 0.5) * rel_zoom, 0.12, 0.98)),
            ]
        elif target_scale == "PORTRAIT_CLOSEUP" and str(base_rec["shot_scale"]) != "PORTRAIT_CLOSEUP":
            rel_zoom = float(rng.uniform(1.62, 2.05))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = max(1.65, base_zoom * rel_zoom)
            bh = float(np.clip(max(bh * rel_zoom, 0.64), 0.62, 0.84))
            foot_y = 0.985
            cy = float(np.clip(foot_y - 0.5 * bh, 0.50, 0.72))
            cx = float(np.clip(0.5 + (cx - 0.5) * rel_zoom, 0.24, 0.76))
            contact_xy = [cx, 0.98]
        else:
            rel_zoom = float(rng.uniform(1.0, 1.12))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = base_zoom * rel_zoom
            bh = float(np.clip(bh * rel_zoom, 0.16, 0.90))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.16, 0.84))

        alpha = float(rng.uniform(0.90, 1.12))
        beta = float(rng.uniform(-9.0, 9.0))
        aug = np.clip(aug.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        flip_h = bool(rng.random() < 0.50)
        if flip_h:
            aug = cv2.flip(aug, 1)
            cx = round(1.0 - cx, 5)
            contact_xy[0] = round(1.0 - float(contact_xy[0]), 5)
            ref_t[0] = round(1.0 - float(ref_t[0]), 5)

        synth_counter += 1
        sid = str(base_rec["source_image_id"])
        sample_id = f"{sid}_v16_{synth_counter:05d}"
        rel_path = f"samples/train/{sample_id}.jpg"
        cv2.imwrite(str(data_dir / rel_path), aug, [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY])

        new_r = dict(base_rec)
        new_r["sample_id"] = sample_id
        new_r["image_rel_path"] = rel_path
        new_r["is_real_human_gt"] = False
        new_r["is_v16_synth"] = True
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
        if target_scene == "mirror_elevator_indoor" or render_natural_mirror_frame:
            refs16[14] = 1.0
        ref_t[3] = round(bh_c, 5)
        new_r["ref_anchor_multi_hot"] = refs16
        new_r["has_metric_ref"] = max(float(base_rec.get("has_metric_ref", 0.0)), 1.0 if sum(refs16) > 0.5 else 0.0)

        objs_map = {str(o["category"]): float(o["score"]) for o in teacher_by_sid[sid].get("objects", [])}
        pose_mh, prim_idx = compute_v16_pose_targets(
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
            round(float(ideal_pitch - pitch_deg), 4),
            round(float(-roll_deg), 4),
            round(float(math.log2(ideal_zoom / max(0.25, zoom))), 4),
            round(cx_c, 5),
            round(cy_c, 5),
            round(bh_c, 5),
        ]
        new_r["foot_y_target"] = round(float(np.clip(cy_c + 0.5 * bh_c, 0.52, 0.985)), 5)
        new_r["body_h_target"] = round(bh_c, 5)
        new_r["contact_xy_target"] = [round(float(contact_xy[0]), 5), round(float(contact_xy[1]), 5)]
        new_r["metric_ref_target"] = ref_t
        return new_r

    # Pass A: Hard-confusion scene balancing (with real-mirror de-biasing on `mirror_elevator_indoor`)
    scene_counts = Counter(str(r["scene_class"]) for r in train_rows)
    added_rows: list[dict[str, Any]] = []
    groups_cycle = ("HER", "HIM", "DUO", "CREW")
    scales_cycle = ("FULL_BODY", "FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP")
    hard_minority_scenes = {
        "tree_pole_pillar": 1250,
        "doorway_shopfront": 1250,
        "rooftop_skyline": 1250,
        "mirror_elevator_indoor": 1350,
        "bookstore_workspace": 1250,
        "crosswalk_intersection": 1150,
        "vehicle_motorbike_side": 1450,
    }

    for sc in SCENE_CLASSES:
        target_cnt = max(min_scene_train_samples, hard_minority_scenes.get(sc, min_scene_train_samples))
        need = max(0, target_cnt - scene_counts[sc])
        if need == 0:
            continue
        pool = list(by_scene_train.get(sc, []))
        if not pool and sc == "mirror_elevator_indoor":
            pool = list(indoor_glass_pool)
        if not pool:
            continue
        for k in range(need):
            grp = groups_cycle[k % len(groups_cycle)]
            if sc == "mirror_elevator_indoor":
                scl = "FULL_BODY" if (k % 20) < 11 else "HALF_BODY"
                # 72% real natural mirror images (NO fake frame!), 28% soft natural glass frame
                if real_mirror_only_pool and (rng.random() < 0.72 or not indoor_glass_pool):
                    base_r = real_mirror_only_pool[int(rng.integers(0, len(real_mirror_only_pool)))]
                    use_frame = False
                else:
                    base_r = indoor_glass_pool[int(rng.integers(0, len(indoor_glass_pool)))]
                    use_frame = True
            else:
                base_r = pool[int(rng.integers(0, len(pool)))]
                scl = scales_cycle[k % len(scales_cycle)]
                use_frame = False
            cloned = _clone_v16_train_sample(
                base_rec=base_r,
                target_scene=sc,
                target_group=grp,
                target_scale=scl,
                render_natural_mirror_frame=use_frame,
            )
            if cloned is not None:
                added_rows.append(cloned)
                scene_counts[sc] += 1

    # Pass B: Top up ALL 80 poses to >= `min_pose_train_samples` (`800`)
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
        "her_tree_pole_lean": (tree_pole_train_pool, "tree_pole_pillar"),
        "him_tree_pole_lean": (tree_pole_train_pool, "tree_pole_pillar"),
        "her_doorway_peek_lean": (by_scene_train["doorway_shopfront"], "doorway_shopfront"),
        "him_doorway_frame_lean": (by_scene_train["doorway_shopfront"], "doorway_shopfront"),
        "her_crosswalk_stride": (by_scene_train["crosswalk_intersection"], "crosswalk_intersection"),
        "him_crosswalk_stride": (by_scene_train["crosswalk_intersection"], "crosswalk_intersection"),
        "her_mirror_phone_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "him_mirror_casual_fit": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "duo_mirror_ootd_selfie": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "her_mirror_standing_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "him_mirror_standing_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "duo_mirror_standing_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
    }

    for pmeta in taxonomy.poses:
        pidx = int(pmeta["index"])
        pid = str(pmeta["id"])
        need = max(0, min_pose_train_samples - pose_counts[pidx])
        if need == 0:
            continue
        grp = str(pmeta["category"])
        scl = str(pmeta["shot_scale"])
        compat = list(pmeta["compatible_scenes"])
        if pid in dedicated_pool_by_pose and dedicated_pool_by_pose[pid][0]:
            cand_pool, forced_sc = dedicated_pool_by_pose[pid]
        else:
            forced_sc = ""
            cand_pool = []
            for sc in compat:
                cand_pool.extend(by_scene_train.get(sc, []))
        if not cand_pool:
            continue
        for _ in range(need):
            is_mirror_pose = "mirror" in pid
            if is_mirror_pose and real_mirror_only_pool and rng.random() < 0.72:
                base_r = real_mirror_only_pool[int(rng.integers(0, len(real_mirror_only_pool)))]
                tgt_sc = "mirror_elevator_indoor"
                use_frame = False
            elif is_mirror_pose and indoor_glass_pool:
                base_r = indoor_glass_pool[int(rng.integers(0, len(indoor_glass_pool)))]
                tgt_sc = "mirror_elevator_indoor"
                use_frame = True
            else:
                base_r = cand_pool[int(rng.integers(0, len(cand_pool)))]
                tgt_sc = forced_sc if forced_sc else (
                    str(base_r["scene_class"])
                    if str(base_r["scene_class"]) in compat
                    else compat[int(rng.integers(0, len(compat)))]
                )
                use_frame = False
            cloned = _clone_v16_train_sample(
                base_rec=base_r,
                target_scene=tgt_sc,
                target_group=grp,
                target_scale=scl,
                preferred_pose_id=pid,
                render_natural_mirror_frame=use_frame,
            )
            if cloned is not None:
                added_rows.append(cloned)
                for pi, flag in enumerate(cloned["pose_multi_hot"]):
                    if flag > 0.5:
                        pose_counts[int(pi)] += 1

    final_train = train_rows + added_rows
    assert_no_group_leakage(final_train, val_rows, test_rows)

    q_train = validate_v15_manifest_quality(final_train, "train")
    q_val = validate_v15_manifest_quality(val_rows, "val")
    q_test = validate_v15_manifest_quality(test_rows, "test")

    _write_jsonl(manifests_dir / "train.jsonl", final_train)
    _write_jsonl(manifests_dir / "val.jsonl", val_rows)
    _write_jsonl(manifests_dir / "test.jsonl", test_rows)

    _ = load_manifest(manifests_dir / "train.jsonl")
    _ = load_manifest(manifests_dir / "val.jsonl")
    _ = load_manifest(manifests_dir / "test.jsonl")

    def _pose_dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnts = np.zeros(len(POSE_CLASSES), dtype=np.int64)
        for row in rows:
            cnts += (np.asarray(row["pose_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)
        return {POSE_CLASSES[i]: int(cnts[i]) for i in range(len(POSE_CLASSES))}

    def _ref_dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnts = np.zeros(len(REF_ANCHOR_CLASSES), dtype=np.int64)
        for row in rows:
            cnts += (np.asarray(row["ref_anchor_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)
        return {REF_ANCHOR_CLASSES[i]: int(cnts[i]) for i in range(len(REF_ANCHOR_CLASSES))}

    train_pose_dist = _pose_dist(final_train)
    val_pose_dist = _pose_dist(val_rows)
    test_pose_dist = _pose_dist(test_rows)
    avg_pos_train = float(np.mean([sum(r["pose_multi_hot"]) for r in final_train]))
    avg_pos_test = float(np.mean([sum(r["pose_multi_hot"]) for r in test_rows]))

    eda_summary = {
        "version": "v16_hard_mined_specialist_80poses_16rulers",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": len(REF_ANCHOR_CLASSES),
        "zero_group_leakage_verified": True,
        "quality_audit": {
            "train": q_train,
            "val": q_val,
            "test": q_test,
        },
        "counts": {
            "train_base": len(train_rows),
            "train_synthesized_hard_mined": len(added_rows),
            "train_total": len(final_train),
            "val_total": len(val_rows),
            "test_total": len(test_rows),
            "test_real_human_gt_untouched": sum(1 for r in test_rows if r.get("is_real_human_gt")),
            "avg_pose_positives_train": round(avg_pos_train, 3),
            "avg_pose_positives_test": round(avg_pos_test, 3),
            "real_mirror_train_sources": len(real_mirror_only_pool),
        },
        "scene_distribution_train": {
            sc: sum(1 for r in final_train if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "ref_ruler_distribution": {
            "train": _ref_dist(final_train),
            "val": _ref_dist(val_rows),
            "test": _ref_dist(test_rows),
        },
        "pose_coverage_train": {
            "min_pose": min(train_pose_dist.items(), key=lambda kv: kv[1]),
            "max_pose": max(train_pose_dist.items(), key=lambda kv: kv[1]),
            "bottom_10": sorted(train_pose_dist.items(), key=lambda kv: kv[1])[:10],
        },
        "pose_coverage_val_min": min(val_pose_dist.items(), key=lambda kv: kv[1]),
        "pose_coverage_test_min": min(test_pose_dist.items(), key=lambda kv: kv[1]),
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_summary = artifacts_dir / "data_eda_v16_summary.json"
    out_summary.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v16 dataset summary to %s", out_summary)
    return eda_summary


if __name__ == "__main__":
    summary = build_v16_dataset()
    print(json.dumps(summary["counts"], indent=2))
    print("Train pose min/max:", summary["pose_coverage_train"]["min_pose"], summary["pose_coverage_train"]["max_pose"])
