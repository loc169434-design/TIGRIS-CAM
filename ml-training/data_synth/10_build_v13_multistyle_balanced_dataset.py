"""Step 10: Build zero-leakage multi-style balanced dataset (`v13`) across all 20 scenes & 60 poses.

Addresses all root-cause dataset blind spots diagnosed during `v12` evaluation & emulator error hunting:
1. Activates all 7 previously-zero scene classes (`13..19`: `doorway_shopfront`, `vehicle_motorbike_side`,
   `crosswalk_intersection`, `garden_flowers`, `rooftop_skyline`, `mirror_elevator_indoor`,
   `bookstore_workspace`) across `train`, `val`, and `test` using deterministic physical object,
   reference-ruler, horizon/skyline, and raw-caption evidence — with ZERO cross-split data leakage.
2. Preserves 100% of `splits_v10.json` `source_image_id` & `64-bit dHash` split isolation
   (`min_cross_split_dhash_hamming >= 9`) and NEVER alters `is_real_human_gt == True` ground-truth
   human bounding boxes (`camera_reg_target`, `foot_y_target`, `body_h_target`) on `train`, `val`, or `test`.
3. Synthesizes balanced multi-style views (`_v13_*`) STRICTLY inside `train` (from `train`-only
   inpainted `clean_bgr` source photos) covering under-represented scenes (`tree_pole_pillar`,
   `mirror_elevator_indoor`, `rooftop_skyline`, `bookstore_workspace`, `crosswalk_intersection`,
   `vehicle_motorbike_side`, `garden_flowers`, `doorway_shopfront`), under-represented subject groups
   (`CREW`, `DUO`, `HIM` vehicle/stool/workspace), and rare Pinterest poses so all 20 scenes have
   `>= 600` train samples and all 60 poses have `>= 360` train positive labels.
4. Performs strict missing/NULL/range quality audit and exports `data_eda_v13_multistyle_summary.json`.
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
    OUTPUT_IMAGE_SIZE,
    SAMPLE_JPEG_QUALITY,
    Taxonomy,
    build_telemetry,
    clamp_anchor_target,
    compute_pose_targets,
    inpaint_persons,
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

LOGGER = ElapsedLogger("tigris.data_synth.v13")

AFFORDANCE_TO_INDEX: dict[str, int] = {
    "FREE_STANDING": 0,
    "VERTICAL_LEAN": 1,
    "SIT_PROP": 2,
    "TABLE_INTERACT": 3,
    "CLUTTER_RESCUE": 4,
    "VEHICLE_SIDE": 5,
    "BOOK_WORKSPACE": 6,
    "FLORAL_GARDEN": 7,
}


def _raw_text_blob(raw_rec: dict[str, Any]) -> str:
    parts = [
        str(raw_rec.get("title", "")),
        str(raw_rec.get("query", "")),
        str(raw_rec.get("tags", "")),
        str(raw_rec.get("category_hint", "")),
    ]
    return " ".join(parts).lower()


def _has_any_keyword(blob: str, keywords: tuple[str, ...]) -> bool:
    return any(kw in blob for kw in keywords)


def infer_v13_scene_class(
    rec: dict[str, Any],
    raw_rec: dict[str, Any],
    teacher_meta: dict[str, Any],
    bgr224: np.ndarray | None,
) -> str:
    """Deterministically upgrade legacy 13-class `scene_class` to full 20-class `SCENE_CLASSES`.

    Uses ONLY physical object detections, 14-class canonical reference rulers, horizon/luma geometry,
    and source caption tokens — zero split or target leakage.
    """
    old_scene = str(rec["scene_class"])
    if old_scene in {
        "doorway_shopfront",
        "vehicle_motorbike_side",
        "crosswalk_intersection",
        "garden_flowers",
        "rooftop_skyline",
        "mirror_elevator_indoor",
        "bookstore_workspace",
    }:
        return old_scene

    refs = list(rec.get("ref_anchor_multi_hot") or [0.0] * len(REF_ANCHOR_CLASSES))
    if len(refs) < 14:
        refs = refs + [0.0] * (14 - len(refs))
    ref_geom = list(rec.get("metric_ref_target") or [0.5, 0.85, 0.0, 0.5, 0.5, 0.3])
    obs_size = float(ref_geom[2]) if len(ref_geom) >= 3 else 0.0
    y_hor = float(rec.get("y_horizon_target", 0.45))
    aff = str(rec.get("affordance", "FREE_STANDING"))
    blob = _raw_text_blob(raw_rec)

    objs = teacher_meta.get("objects", [])
    strong_objs: dict[str, float] = {}
    max_area_by_cat: dict[str, float] = defaultdict(float)
    for o in objs:
        cat = str(o.get("category", ""))
        sc = float(o.get("score", 0.0))
        bx = o.get("box_norm", [0.0, 0.0, 0.0, 0.0])
        area = max(0.0, float(bx[2]) - float(bx[0])) * max(0.0, float(bx[3]) - float(bx[1]))
        if sc > strong_objs.get(cat, 0.0):
            strong_objs[cat] = sc
        if sc >= 0.28 and area > max_area_by_cat[cat]:
            max_area_by_cat[cat] = area

    # Compute lightweight optical cues from 224x224 frame if available
    floral_ratio = 0.0
    sky_top_luma = 0.5
    indoor_warm_frame = False
    if bgr224 is not None and bgr224.size > 0:
        hsv = cv2.cvtColor(bgr224, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1].astype(np.float32) / 255.0
        val = hsv[:, :, 2].astype(np.float32) / 255.0
        # Pink / magenta / purple / hydrangea-blue / bright-floral petals
        petal_mask = (sat >= 0.28) & (val >= 0.32) & (
            (hue <= 24) | ((hue >= 102) & (hue <= 179))
        )
        green_mask = (sat >= 0.22) & (val >= 0.22) & (hue >= 32) & (hue <= 90)
        if float(green_mask.mean()) >= 0.12:
            floral_ratio = float(petal_mask.mean())
        sky_top_luma = float(val[: int(bgr224.shape[0] * 0.28), :].mean())
        # Check indoor vertical rectangular mirror-like frame (warm room walls, centered vertical edges)
        gray = cv2.cvtColor(bgr224, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = np.abs(gray[:, 2:] - gray[:, :-2])
        gy = np.abs(gray[2:, :] - gray[:-2, :])
        left_band = float(gx[20:200, 26:78].mean())
        right_band = float(gx[20:200, 144:196].mean())
        mid_smooth = float(gy[120:205, 78:144].mean())
        indoor_warm_frame = (
            left_band >= 0.042
            and right_band >= 0.042
            and abs(left_band - right_band) <= 0.032
            and mid_smooth <= 0.055
            and float(green_mask.mean()) < 0.08
        )

    # 1. `mirror_elevator_indoor` (18)
    if _has_any_keyword(
        blob,
        ("mirror", "elevator", "lift", "reflection", "fitting room", "dressing", "selfie mirror"),
    ) or (
        old_scene in {"indoor_window", "corridor_arch", "wall_facade"}
        and indoor_warm_frame
        and (refs[2] > 0.5 or refs[3] > 0.5)
        and not (set(strong_objs) & {"car", "motorcycle", "bicycle", "bus", "truck", "bench"})
        and aff not in {"SIT_PROP", "VEHICLE_SIDE", "FLORAL_GARDEN"}
    ):
        return "mirror_elevator_indoor"

    # 2. `bookstore_workspace` (19)
    if (
        aff == "BOOK_WORKSPACE"
        or strong_objs.get("book", 0.0) >= 0.34
        or strong_objs.get("laptop", 0.0) >= 0.34
        or _has_any_keyword(blob, ("bookstore", "library", "bookshelf", "laptop", "workspace", "reading book", "study desk"))
    ):
        return "bookstore_workspace"

    # 3. `crosswalk_intersection` (15)
    if refs[13] > 0.5 or _has_any_keyword(
        blob,
        ("crosswalk", "zebra crossing", "pedestrian crossing", "street crossing", "intersection crosswalk"),
    ):
        return "crosswalk_intersection"

    # 4. `vehicle_motorbike_side` (14)
    has_prominent_vehicle = (
        aff == "VEHICLE_SIDE"
        or refs[7] > 0.5
        or refs[8] > 0.5
        or (refs[9] > 0.5 and max_area_by_cat.get("car", 0.0) >= 0.045)
        or max_area_by_cat.get("motorcycle", 0.0) >= 0.035
        or max_area_by_cat.get("bicycle", 0.0) >= 0.035
        or _has_any_keyword(blob, ("vespa", "scooter", "motorbike", "motorcycle", "bicycle", "vintage car", "parked car"))
    )
    if has_prominent_vehicle and old_scene not in {"crosswalk_intersection"}:
        return "vehicle_motorbike_side"

    # 5. `garden_flowers` (16)
    if (
        aff == "FLORAL_GARDEN"
        or _has_any_keyword(
            blob,
            ("flower", "floral", "blossom", "bloom", "lotus", "hydrangea", "bougainvillea", "rose garden", "tulip", "botanical"),
        )
        or (old_scene in {"park_foliage", "open_plaza"} and floral_ratio >= 0.075)
        or (
            old_scene == "park_foliage"
            and (strong_objs.get("potted plant", 0.0) >= 0.44 or strong_objs.get("vase", 0.0) >= 0.40)
        )
    ):
        return "garden_flowers"

    # 6. `rooftop_skyline` (17)
    if _has_any_keyword(
        blob,
        ("rooftop", "skyline", "terrace", "skydeck", "overlook", "city view", "observatory", "highrise view"),
    ) or (
        old_scene in {"railing_balcony", "open_plaza", "night_city"}
        and refs[5] > 0.5
        and y_hor <= 0.49
        and sky_top_luma >= 0.34
        and old_scene != "waterfront_beach"
    ):
        return "rooftop_skyline"

    # 7. `doorway_shopfront` (13)
    if _has_any_keyword(
        blob,
        ("doorway", "wooden door", "shopfront", "storefront", "shop entrance", "cafe door", "arch door", "front door"),
    ) or (
        refs[2] > 0.5
        and obs_size >= 0.36
        and old_scene in {"wall_facade", "street_walkway", "indoor_window"}
    ):
        return "doorway_shopfront"

    return old_scene


def assign_v13_filter_index(
    bgr224: np.ndarray | None,
    scene_class: str,
    shot_scale: str,
    rng: np.random.Generator,
) -> int:
    """Visually grounded 6-LUT target (`0:original, 1:tiger_gold_200, 2:obsidian_noir, 3:portra_velvet, 4:cinestill_800t, 5:fuji_classic_jade`)."""
    if bgr224 is None or bgr224.size == 0:
        return 1
    rgb = cv2.cvtColor(bgr224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    luma = float(np.mean(0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]))
    warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))
    green_excess = float(np.mean(rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2])))
    hsv = cv2.cvtColor(bgr224, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    sat = float(np.mean(hsv[:, :, 1]))
    contrast = float(np.std(rgb))

    # Night neon / dark urban / night crosswalk -> CineStill 800T (4)
    if scene_class == "night_city" or luma < 0.37:
        return 4 if rng.random() < 0.84 else 2
    if scene_class in {"garden_flowers", "park_foliage", "waterfront_beach", "tree_pole_pillar"} or green_excess > 0.04:
        return 5 if rng.random() < 0.68 else 3
    if scene_class in {"mirror_elevator_indoor", "bookstore_workspace"}:
        return 3 if rng.random() < 0.65 else 1
    if scene_class in {"doorway_shopfront", "rooftop_skyline"} or (warmth > 0.035 and luma > 0.42):
        return 1 if rng.random() < 0.72 else 3
    if shot_scale == "PORTRAIT_CLOSEUP" and scene_class in {"cafe_table", "indoor_window"}:
        return 3 if rng.random() < 0.74 else 0
    if contrast > 0.25 and sat < 0.25 and scene_class in {"wall_facade", "corridor_arch", "stairs_steps"}:
        return 2 if rng.random() < 0.72 else 0
    return int(rng.choice([0, 1, 3, 5], p=[0.34, 0.26, 0.24, 0.16]))


def compute_v13_pose_targets(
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
    """Context-aware multi-label pose target builder aligning physical props with Pinterest poses."""
    multi_hot, primary_idx = compute_pose_targets(
        taxonomy=taxonomy,
        scene_class=scene_class,
        subject_group=subject_group,
        shot_scale=shot_scale,
        rng=rng,
    )

    def _activate(pid: str, make_primary_prob: float = 0.75) -> None:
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

    has_car = (len(refs) > 9 and refs[9] > 0.5) or strong_objs.get("car", 0.0) >= 0.35
    has_bike = (len(refs) > 8 and refs[8] > 0.5) or strong_objs.get("bicycle", 0.0) >= 0.35
    has_scooter = (len(refs) > 7 and refs[7] > 0.5) or strong_objs.get("motorcycle", 0.0) >= 0.35
    has_chair = (len(refs) > 10 and refs[10] > 0.5) or strong_objs.get("chair", 0.0) >= 0.30
    has_low_stool = len(refs) > 11 and refs[11] > 0.5
    has_table = (len(refs) > 12 and refs[12] > 0.5) or strong_objs.get("dining table", 0.0) >= 0.30
    has_laptop = strong_objs.get("laptop", 0.0) >= 0.32

    if scene_class == "vehicle_motorbike_side":
        if subject_group == "HER":
            if has_car:
                if shot_scale == "FULL_BODY":
                    _activate("her_car_hood_casual_lean", 0.88)
                else:
                    _activate("her_car_window_portrait", 0.90)
            elif has_bike:
                _activate("her_bicycle_basket_stand", 0.90)
            elif has_scooter:
                _activate("her_motorbike_hip_lean", 0.88)
        elif subject_group == "HIM":
            if has_car:
                _activate("him_wall_depth_lean", 0.55)
                _activate("him_jacket_over_shoulder", 0.55)
                _activate("him_arms_crossed_wall", 0.45 if shot_scale != "FULL_BODY" else 0.20)
            else:
                _activate("him_motorbike_sit_cool", 0.85)
        elif subject_group == "DUO":
            _activate("duo_back_to_back_cool", 0.80)

    if (scene_class in {"cafe_table", "ledge_bench", "doorway_shopfront"}) and subject_group == "HER" and shot_scale == "FULL_BODY":
        if has_chair and has_table:
            _activate("her_cafe_chair_table_sit", 0.88)

    if has_low_stool and subject_group == "HIM" and shot_scale == "FULL_BODY":
        _activate("him_sitting_steps", 0.70)
        _activate("him_stairs_elbow_knee", 0.70)

    if scene_class == "bookstore_workspace" and subject_group == "HIM":
        if has_laptop and has_table:
            _activate("him_cafe_lean_forward", 0.78)
            _activate("him_cafe_hold_cup", 0.45)
        else:
            _activate("him_bookstore_browse", 0.82)

    if scene_class == "mirror_elevator_indoor":
        if subject_group == "HER":
            _activate("her_mirror_phone_ootd", 0.92)
        elif subject_group == "HIM":
            _activate("him_mirror_casual_fit", 0.92)
        elif subject_group == "DUO":
            _activate("duo_halfbody_embrace", 0.85)

    if scene_class == "garden_flowers" and subject_group == "HER":
        if shot_scale == "PORTRAIT_CLOSEUP":
            _activate("her_flower_smell_closeup", 0.88)
        else:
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


def synthesize_mirror_bezel_224(bgr224: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render a realistic indoor full-length floor/elevator mirror frame around a train indoor room."""
    out = bgr224.copy()
    h, w = out.shape[:2]
    mx1 = int(round(w * float(rng.uniform(0.16, 0.27))))
    mx2 = int(round(w * float(rng.uniform(0.73, 0.84))))
    my1 = int(round(h * float(rng.uniform(0.03, 0.10))))
    my2 = int(round(h * float(rng.uniform(0.88, 0.96))))

    # Surrounding matte plaster wall outside mirror frame
    wall_colors = [
        (178, 198, 214),  # warm beige plaster (BGR)
        (195, 205, 212),  # soft cream lobby
        (162, 170, 178),  # elevator brushed stone
        (150, 172, 192),  # warm taupe interior
    ]
    wall_bgr = np.array(wall_colors[int(rng.integers(0, len(wall_colors)))], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vignette = 1.0 - 0.12 * np.abs((xx / w) - 0.5) - 0.08 * (yy / h)
    wall_layer = np.clip(wall_bgr[None, None, :] * vignette[:, :, None], 0, 255).astype(np.uint8)

    # Keep floor strip below my2 natural, replace left/right/top outer bands with wall
    mask_wall = np.zeros((h, w), dtype=bool)
    mask_wall[:, :mx1] = True
    mask_wall[:, mx2:] = True
    mask_wall[:my1, :] = True
    out[mask_wall] = (0.86 * wall_layer[mask_wall] + 0.14 * out[mask_wall]).astype(np.uint8)

    # Subtle glass reflection sheen inside mirror pane
    glass = out[my1:my2, mx1:mx2].astype(np.float32)
    gh, gw = glass.shape[:2]
    if gh > 8 and gw > 8:
        gy_grid, gx_grid = np.mgrid[0:gh, 0:gw].astype(np.float32)
        diag_sheen = np.exp(-(((gx_grid / gw) - 0.35 + 0.28 * (gy_grid / gh)) ** 2) / 0.045)
        glass = np.clip(glass * 1.03 + 11.0 * diag_sheen[:, :, None], 0, 255).astype(np.uint8)
        out[my1:my2, mx1:mx2] = glass

    # Crisp slim dark-bronze / black-metal / walnut mirror bezel (3..5 px)
    bezel_choices = [(34, 42, 52), (26, 28, 30), (45, 68, 96), (72, 80, 88)]
    bezel_color = bezel_choices[int(rng.integers(0, len(bezel_choices)))]
    thickness = int(rng.integers(3, 6))
    cv2.rectangle(out, (mx1, my1), (mx2, my2), bezel_color, thickness=thickness, lineType=cv2.LINE_AA)
    return out


def validate_manifest_quality(records: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
    """Strict data quality check: zero NULL/NaN values and valid index bounds (`ml-best-practices`)."""
    null_or_nan = 0
    invalid_bounds = 0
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
        if not (0 <= int(r["scene_index"]) < len(SCENE_CLASSES)):
            invalid_bounds += 1
        if not (0 <= int(r["shot_scale_index"]) < len(SHOT_SCALE_CLASSES)):
            invalid_bounds += 1
        if not (0 <= int(r["filter_index"]) < len(FILTER_CLASSES)):
            invalid_bounds += 1
        if not (0 <= int(r["primary_pose_index"]) < len(POSE_CLASSES)):
            invalid_bounds += 1
    if null_or_nan > 0 or invalid_bounds > 0:
        raise ValueError(
            f"Data quality failure in {split_name}: null_or_nan={null_or_nan}, invalid_bounds={invalid_bounds}"
        )
    return {"rows": len(records), "null_or_nan": null_or_nan, "invalid_bounds": invalid_bounds}


def build_v13_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_scene_train_samples: int = 650,
    min_pose_train_samples: int = 380,
    seed: int = 202613,
) -> dict[str, Any]:
    """Build zero-leakage v13 multi-style balanced dataset across all 20 scenes & 60 poses."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    pose_id_to_idx = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    # Preserve idempotent backup of original v12 manifests so re-runs always start cleanly
    for sp in ("train", "val", "test"):
        src_p = manifests_dir / f"{sp}.jsonl"
        bak_p = manifests_dir / f"{sp}_v12_backup.jsonl"
        if not bak_p.is_file():
            shutil.copy2(src_p, bak_p)

    train_base = load_manifest(manifests_dir / "train_v12_backup.jsonl")
    val_base = load_manifest(manifests_dir / "val_v12_backup.jsonl")
    test_base = load_manifest(manifests_dir / "test_v12_backup.jsonl")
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
        scene_changes = 0
        for rec in records:
            r = dict(rec)
            sid = str(r["source_image_id"])
            raw_r = raw_by_sid[sid]
            t_m = teacher_by_sid[sid]
            img_path = data_dir / str(r["image_rel_path"])
            bgr224 = cv2.imread(str(img_path))

            new_scene = infer_v13_scene_class(r, raw_r, t_m, bgr224)
            old_scene = str(r["scene_class"])
            if new_scene != old_scene:
                scene_changes += 1
            r["scene_class"] = new_scene
            r["scene_index"] = int(taxonomy.scene_to_index[new_scene])

            strong_objs: dict[str, float] = {}
            for o in t_m.get("objects", []):
                cat = str(o.get("category", ""))
                sc = float(o.get("score", 0.0))
                if sc > strong_objs.get(cat, 0.0):
                    strong_objs[cat] = sc

            refs = list(r.get("ref_anchor_multi_hot") or [0.0] * 14)
            pose_mh, prim_idx = compute_v13_pose_targets(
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
            # Re-align delta_pitch / delta_zoom ONLY on non-real-human-GT records so real-human GT boxes never change!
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

        LOGGER.info(
            "Upgraded %s split (%d rows): %d rows promoted to specific 20-scene taxonomy",
            split_name,
            len(upgraded),
            scene_changes,
        )
        return upgraded

    train_rows = _upgrade_split_records(train_base, "train")
    val_rows = _upgrade_split_records(val_base, "val")
    test_rows = _upgrade_split_records(test_base, "test")

    # === Synthesize multi-style balanced views STRICTLY inside `train` (`val` and `test` stay 100% pure!) ===
    train_out_dir = data_dir / "samples" / "train"
    train_out_dir.mkdir(parents=True, exist_ok=True)

    # Index train base rows by scene_class and physical traits for zero-leakage multi-style view synthesis
    by_scene_train: dict[str, list[dict[str, Any]]] = defaultdict(list)
    car_train_pool: list[dict[str, Any]] = []
    bike_train_pool: list[dict[str, Any]] = []
    chair_table_train_pool: list[dict[str, Any]] = []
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
            (len(refs) > 12 and refs[12] > 0.5) or sc == "cafe_table"
        ):
            chair_table_train_pool.append(r)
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
        # Apply subtle photometrically realistic variation so the ConvNet learns invariant visual structure
        if render_mirror_bezel:
            aug = synthesize_mirror_bezel_224(aug, rng)
        if night_neon_tint:
            f = aug.astype(np.float32)
            # Cool tungsten shadows + neon magenta/cyan highlights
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
        sample_id = f"{sid}_v13_{synth_counter:05d}"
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

        # Adjust shot-scale geometry consistently when synthesizing HALF_BODY / PORTRAIT_CLOSEUP vs FULL_BODY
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
        roll_deg = -float(base_rec.get("applied_roll_deg", 0.0)) if flip_h else float(base_rec.get("applied_roll_deg", 0.0))

        objs_map = {str(o["category"]): float(o["score"]) for o in teacher_by_sid[sid].get("objects", [])}
        refs = list(base_rec.get("ref_anchor_multi_hot") or [0.0] * 14)
        pose_mh, prim_idx = compute_v13_pose_targets(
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

    # Pass A: Top up every scene in `SCENE_CLASSES` to >= `min_scene_train_samples`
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

    # Pass B: Top up every pose in `POSE_CLASSES` (60 poses) to >= `min_pose_train_samples`
    pose_counts = Counter()
    for r in train_rows + added_rows:
        for pi, flag in enumerate(r["pose_multi_hot"]):
            if flag > 0.5:
                pose_counts[int(pi)] += 1

    for pmeta in taxonomy.poses:
        pidx = int(pmeta["index"])
        pid = str(pmeta["id"])
        need = max(0, min_pose_train_samples - pose_counts[pidx])
        if need == 0:
            continue
        p_cat = str(pmeta["category"])
        p_scale = str(pmeta["shot_scale"])
        compat_scenes = list(pmeta["compatible_scenes"])

        # Choose physically matched source pool first!
        if pid in {"her_car_hood_casual_lean", "her_car_window_portrait"} and car_train_pool:
            pool = car_train_pool
            chosen_scene = "vehicle_motorbike_side"
        elif pid == "her_bicycle_basket_stand" and bike_train_pool:
            pool = bike_train_pool
            chosen_scene = "vehicle_motorbike_side"
        elif pid == "her_cafe_chair_table_sit" and chair_table_train_pool:
            pool = chair_table_train_pool
            chosen_scene = "cafe_table"
        elif pid in {"her_mirror_phone_ootd", "him_mirror_casual_fit"} and indoor_mirror_pool:
            pool = indoor_mirror_pool
            chosen_scene = "mirror_elevator_indoor"
        else:
            chosen_scene = compat_scenes[0]
            pool = []
            for cs in compat_scenes:
                pool.extend(by_scene_train.get(cs, []))
            if not pool:
                pool = train_rows

        for k in range(need):
            base_r = pool[int(rng.integers(0, len(pool)))]
            sc_for_sample = chosen_scene if pid in {
                "her_car_hood_casual_lean",
                "her_car_window_portrait",
                "her_bicycle_basket_stand",
                "her_cafe_chair_table_sit",
                "her_mirror_phone_ootd",
                "him_mirror_casual_fit",
            } else compat_scenes[k % len(compat_scenes)]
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

    # === Verify 100% Zero Data Leakage & Data Quality Across All Splits ===
    assert_no_group_leakage(train_final, val_rows, test_rows)
    q_train = validate_manifest_quality(train_final, "train")
    q_val = validate_manifest_quality(val_rows, "val")
    q_test = validate_manifest_quality(test_rows, "test")

    for split_name, rows in (("train", train_final), ("val", val_rows), ("test", test_rows)):
        out_p = manifests_dir / f"{split_name}.jsonl"
        with out_p.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _split_scene_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnt = Counter(str(r["scene_class"]) for r in rows)
        return {sc: int(cnt.get(sc, 0)) for sc in SCENE_CLASSES}

    def _split_pose_min_max(rows: list[dict[str, Any]]) -> dict[str, Any]:
        cnt = Counter()
        for r in rows:
            for pi, flag in enumerate(r["pose_multi_hot"]):
                if flag > 0.5:
                    cnt[str(POSE_CLASSES[pi])] += 1
        ordered = sorted(((str(p), int(cnt.get(str(p), 0))) for p in POSE_CLASSES), key=lambda x: x[1])
        return {
            "min_pose": ordered[0],
            "max_pose": ordered[-1],
            "bottom_10": ordered[:10],
        }

    summary = {
        "version": "v13_multistyle_20scenes_60poses_balanced",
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
        "pose_coverage_train": _split_pose_min_max(train_final),
        "pose_coverage_test": _split_pose_min_max(test_rows),
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifacts_dir / "data_eda_v13_multistyle_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v13 multi-style dataset summary to %s", summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--min-scene-train-samples", type=int, default=650)
    parser.add_argument("--min-pose-train-samples", type=int, default=380)
    parser.add_argument("--seed", type=int, default=202613)
    args = parser.parse_args()
    summary = build_v13_dataset(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        taxonomy_path=args.taxonomy_path,
        min_scene_train_samples=args.min_scene_train_samples,
        min_pose_train_samples=args.min_pose_train_samples,
        seed=args.seed,
    )
    print(json.dumps(summary["counts"], indent=2))
    print("Train scenes:", json.dumps(summary["scene_distribution"]["train"], indent=2))
    print("Test scenes:", json.dumps(summary["scene_distribution"]["test"], indent=2))
    print("Train pose min/max:", summary["pose_coverage_train"]["min_pose"], summary["pose_coverage_train"]["max_pose"])


if __name__ == "__main__":
    main()
