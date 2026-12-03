"""Step 02: Anti-leakage split, person inpainting, 3D homography synthesis, and EDA artifacts."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from common.timing import ElapsedLogger
from data_synth.core import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_TAXONOMY_PATH,
    OUTPUT_IMAGE_SIZE,
    SAMPLE_JPEG_QUALITY,
    Taxonomy,
    assign_filter_index,
    build_telemetry,
    clamp_anchor_target,
    compute_pose_targets,
    inpaint_persons,
    inspect_person_bboxes,
    load_taxonomy,
    warp_and_crop_view,
)

LOGGER = ElapsedLogger("tigris.data_synth.build")


def split_source_records(
    records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split unique source_image_id records into train (80%) / val (10%) / test (10%)."""
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rec in records:
        sid = str(rec["source_image_id"])
        if sid not in seen:
            seen.add(sid)
            deduped.append(rec)

    n = len(deduped)
    if n < 3:
        raise ValueError(f"Need at least 3 unique source images to split train/val/test, got {n}")

    groups = np.array([r["source_image_id"] for r in deduped])
    indices = np.arange(n)

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, temp_idx = next(gss_outer.split(indices, groups=groups))

    temp_groups = groups[temp_idx]
    if len(temp_idx) >= 2:
        gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
        val_rel, test_rel = next(gss_inner.split(np.arange(len(temp_idx)), groups=temp_groups))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
    else:
        val_idx = temp_idx
        test_idx = temp_idx[:0]

    splits = {
        "train": [deduped[i] for i in train_idx],
        "val": [deduped[i] for i in val_idx],
        "test": [deduped[i] for i in test_idx],
    }

    # Verify zero group leakage across splits.
    train_ids = {r["source_image_id"] for r in splits["train"]}
    val_ids = {r["source_image_id"] for r in splits["val"]}
    test_ids = {r["source_image_id"] for r in splits["test"]}
    assert train_ids.isdisjoint(val_ids), "Group leakage between train and val!"
    assert train_ids.isdisjoint(test_ids), "Group leakage between train and test!"
    assert val_ids.isdisjoint(test_ids), "Group leakage between val and test!"
    return splits


def _choose_sun397_subject_group(
    taxonomy: Taxonomy,
    scene_class: str,
    rng: np.random.Generator,
) -> str:
    """Pick a balanced subject_group (preferring groups with compatible poses for scene_class)."""
    target_groups = ["HER", "HIM", "DUO", "CREW"]
    base_probs = np.array([0.28, 0.28, 0.28, 0.16], dtype=np.float64)
    compatible = {
        p["category"] for p in taxonomy.poses if scene_class in p["compatible_scenes"]
    }
    weights = np.array(
        [base_probs[i] * (2.5 if g in compatible else 0.5) for i, g in enumerate(target_groups)],
        dtype=np.float64,
    )
    weights /= np.sum(weights)
    return str(rng.choice(target_groups, p=weights))


def _default_anchor_for_scene(
    taxonomy: Taxonomy,
    scene_class: str,
    subject_group: str,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Select an initial normalized anchor (cx, cy, h) from taxonomy poses."""
    candidates = [
        p
        for p in taxonomy.poses
        if p["category"] == subject_group and scene_class in p["compatible_scenes"]
    ]
    if not candidates:
        candidates = [p for p in taxonomy.poses if p["category"] == subject_group]
    if not candidates:
        candidates = list(taxonomy.poses)
    chosen = candidates[int(rng.integers(0, len(candidates)))]
    anc = chosen["default_anchor"]
    cx = float(np.clip(anc["cx"] + rng.uniform(-0.04, 0.04), 0.20, 0.80))
    cy = float(np.clip(anc["cy"] + rng.uniform(-0.04, 0.04), 0.20, 0.80))
    h = float(np.clip(anc["h"] + rng.uniform(-0.04, 0.04), 0.30, 0.85))
    return cx, cy, h


def _scale_source_anchor(
    anchor0: tuple[float, float, float],
    shot_scale: str,
) -> tuple[float, float, float]:
    """Adjust source-space subject anchor box to match FULL_BODY / HALF_BODY / PORTRAIT_CLOSEUP."""
    cx0, cy0, h0 = anchor0
    if shot_scale == "HALF_BODY":
        return (
            cx0,
            float(np.clip(cy0 - 0.12 * h0, 0.15, 0.85)),
            float(np.clip(0.62 * h0, 0.22, 0.75)),
        )
    if shot_scale == "PORTRAIT_CLOSEUP":
        return (
            cx0,
            float(np.clip(cy0 - 0.24 * h0, 0.12, 0.82)),
            float(np.clip(0.34 * h0, 0.14, 0.48)),
        )
    return anchor0


def _sample_view_params(
    shot_scale: str,
    anchor_norm: tuple[float, float, float],
    view_idx: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, tuple[float, float]]:
    """Sample (pitch_deg, roll_deg, zoom_ratio, crop_center_xy) for one synthetic view."""
    cx0, cy0, h0 = anchor_norm

    if shot_scale == "FULL_BODY":
        if rng.random() < 0.50:
            zoom_ratio = float(rng.uniform(0.50, 0.78))  # 0.5x wide range
        else:
            zoom_ratio = float(rng.uniform(0.84, 1.08))  # 1.0x normal range
        center_xy = (
            float(np.clip(0.50 + rng.uniform(-0.04, 0.04), 0.20, 0.80)),
            float(np.clip(0.50 + rng.uniform(-0.04, 0.04), 0.20, 0.80)),
        )
    elif shot_scale == "HALF_BODY":
        zoom_ratio = float(rng.uniform(1.12, 1.65))
        center_xy = (
            float(np.clip(cx0 + rng.uniform(-0.03, 0.03), 0.18, 0.82)),
            float(np.clip(cy0 - 0.10 * h0 + rng.uniform(-0.03, 0.03), 0.18, 0.82)),
        )
    else:  # PORTRAIT_CLOSEUP
        zoom_ratio = float(rng.uniform(1.65, 2.40))
        center_xy = (
            float(np.clip(cx0 + rng.uniform(-0.03, 0.03), 0.15, 0.85)),
            float(np.clip(cy0 - 0.22 * h0 + rng.uniform(-0.03, 0.03), 0.15, 0.80)),
        )

    # Balance level (|roll| <= 5 deg) ~40% vs tilted (|roll| > 8 deg) ~60%.
    is_level = (view_idx == 0 and rng.random() < 0.55) or (rng.random() < 0.32)
    if is_level:
        pitch_deg = float(rng.uniform(-5.0, 5.0))
        roll_deg = float(rng.uniform(-4.5, 4.5))
    else:
        sign_r = -1.0 if rng.random() < 0.5 else 1.0
        roll_deg = float(sign_r * rng.uniform(8.5, 18.0))
        if rng.random() < 0.75:
            sign_p = -1.0 if rng.random() < 0.5 else 1.0
            pitch_deg = float(sign_p * rng.uniform(7.0, 22.0))
        else:
            pitch_deg = float(rng.uniform(-22.0, 22.0))

    return pitch_deg, roll_deg, zoom_ratio, center_xy


def _draw_contact_sheet(
    sample_rows: list[dict[str, Any]],
    data_dir: Path,
    taxonomy: Taxonomy,
    output_path: Path,
) -> Path:
    """Create a 4x4 visual grid of warped/cropped samples with anchor + skeleton + labels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pick 16 diverse samples spanning scenes, scales, tilt, and both SUN397 and COCO inpainted.
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    seen_scenes: set[str] = set()

    # First pass: up to 8 COCO inpainted across distinct scenes & scales.
    for row in sample_rows:
        if not row["is_inpainted"]:
            continue
        sc = row["scene_class"]
        if sc not in seen_scenes or len(selected) < 6:
            selected.append(row)
            selected_ids.add(row["sample_id"])
            seen_scenes.add(sc)
        if len(selected) >= 8:
            break

    # Second pass: fill remaining scenes and scales (especially HALF_BODY / PORTRAIT_CLOSEUP / tilted).
    for target_scale in ("PORTRAIT_CLOSEUP", "HALF_BODY", "FULL_BODY"):
        for row in sample_rows:
            if len(selected) >= 16:
                break
            if row["sample_id"] in selected_ids or row["shot_scale"] != target_scale:
                continue
            sc = row["scene_class"]
            if sc not in seen_scenes or len(seen_scenes) >= 12:
                selected.append(row)
                selected_ids.add(row["sample_id"])
                seen_scenes.add(sc)
        if len(selected) >= 16:
            break

    for row in sample_rows:
        if len(selected) >= 16:
            break
        if row["sample_id"] not in selected_ids:
            selected.append(row)
            selected_ids.add(row["sample_id"])

    tile_size = 280
    grid = np.zeros((4 * tile_size, 4 * tile_size, 3), dtype=np.uint8)
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    for idx, row in enumerate(selected[:16]):
        img_path = data_dir / row["image_rel_path"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            bgr = np.zeros((OUTPUT_IMAGE_SIZE, OUTPUT_IMAGE_SIZE, 3), dtype=np.uint8)
        tile = cv2.resize(bgr, (tile_size, tile_size), interpolation=cv2.INTER_CUBIC)

        reg = row["camera_reg_target"]
        d_pitch, d_roll, d_zoom_log2, acx, acy, ah = reg
        # Draw target anchor box.
        box_h = int(round(ah * tile_size))
        box_w = int(round(box_h * 0.55))
        x1 = int(np.clip(round(acx * tile_size - 0.5 * box_w), 2, tile_size - 3))
        y1 = int(np.clip(round(acy * tile_size - 0.5 * box_h), 2, tile_size - 3))
        x2 = int(np.clip(round(acx * tile_size + 0.5 * box_w), 2, tile_size - 3))
        y2 = int(np.clip(round(acy * tile_size + 0.5 * box_h), 2, tile_size - 3))
        cv2.rectangle(tile, (x1, y1), (x2, y2), (50, 205, 255), 2)

        # Draw primary pose skeleton inside the tile centered around transformed anchor.
        pose = poses_by_idx[int(row["primary_pose_index"])]
        for subject in pose["skeleton_points"]:
            pts: dict[str, tuple[int, int]] = {}
            for joint, (jx, jy) in subject.items():
                px = int(np.clip(round((acx + (jx - 0.5) * ah) * tile_size), 2, tile_size - 3))
                py = int(np.clip(round((acy + (jy - 0.5) * ah) * tile_size), 2, tile_size - 3))
                pts[joint] = (px, py)
            for j1, j2 in taxonomy.skeleton_connections:
                if j1 in pts and j2 in pts:
                    cv2.line(tile, pts[j1], pts[j2], (255, 255, 255), 1, cv2.LINE_AA)
            for px, py in pts.values():
                cv2.circle(tile, (px, py), 2, (50, 205, 255), -1)

        # Overlay readable header & footer banners.
        overlay = tile.copy()
        cv2.rectangle(overlay, (0, 0), (tile_size, 22), (10, 10, 10), -1)
        cv2.rectangle(overlay, (0, tile_size - 24), (tile_size, tile_size), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.72, tile, 0.28, 0, tile)

        tag = "INP" if row["is_inpainted"] else "SUN"
        top_txt = f"{row['scene_class']} | {row['shot_scale'][:4]} | {row['subject_group']} | {tag}"
        bot_txt = (
            f"dP:{d_pitch:+.0f} dR:{d_roll:+.0f} dZ:{d_zoom_log2:+.2f} "
            f"Z:{row['applied_zoom_ratio']:.2f}x"
        )
        cv2.putText(tile, top_txt[:36], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, bot_txt[:36], (5, tile_size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (80, 220, 255), 1, cv2.LINE_AA)

        r_idx, c_idx = divmod(idx, 4)
        grid[r_idx * tile_size : (r_idx + 1) * tile_size, c_idx * tile_size : (c_idx + 1) * tile_size] = tile

    cv2.imwrite(str(output_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def _compute_dir_size_mb(path: Path) -> float:
    """Return total directory size in megabytes."""
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(float(total_bytes) / (1024.0 * 1024.0), 2)


def build_training_set(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    views_per_source: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Build splits.json, inpainted/warped 224x224 samples, manifests, contact sheet, and EDA JSON."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    taxonomy = load_taxonomy(taxonomy_path)

    raw_index_path = data_dir / "raw_index.jsonl"
    if not raw_index_path.is_file():
        raise FileNotFoundError(f"Missing raw_index.jsonl at {raw_index_path}")

    raw_records = [
        json.loads(line)
        for line in raw_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    LOGGER.info("Loaded %d raw records from %s", len(raw_records), raw_index_path)

    # STRICT ANTI-LEAKAGE: Split on unique source_image_id and write splits.json FIRST!
    splits = split_source_records(raw_records, seed=seed)
    splits_payload = {
        split_name: [r["source_image_id"] for r in recs]
        for split_name, recs in splits.items()
    }
    splits_path = data_dir / "splits.json"
    splits_path.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Wrote splits.json FIRST (train=%d, val=%d, test=%d source images)",
        len(splits_payload["train"]),
        len(splits_payload["val"]),
        len(splits_payload["test"]),
    )

    manifests_dir = data_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    all_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    total_processed = 0
    missing_files = 0
    nan_count = 0
    null_count = 0

    for split_name in ("train", "val", "test"):
        split_dir = data_dir / "samples" / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifests_dir / f"{split_name}.jsonl"

        with manifest_path.open("w", encoding="utf-8") as mf:
            for src_rec in splits[split_name]:
                raw_path = data_dir / src_rec["rel_path"]
                bgr = cv2.imread(str(raw_path))
                if bgr is None:
                    missing_files += 1
                    continue

                h, w = bgr.shape[:2]
                scene_class = str(src_rec["scene_class"])
                scene_index = int(taxonomy.scene_to_index[scene_class])
                source_dataset = str(src_rec["source_dataset"])
                source_image_id = str(src_rec["source_image_id"])

                if src_rec.get("person_bboxes_xyxy"):
                    info = inspect_person_bboxes(src_rec["person_bboxes_xyxy"], width=w, height=h)
                    if info["valid"]:
                        p_count = info["count"]
                        if p_count <= 1:
                            subject_group = "HER" if rng.random() < 0.5 else "HIM"
                        elif p_count == 2:
                            subject_group = "DUO"
                        else:
                            subject_group = "CREW"
                        anchor0 = info["anchor"]
                        clean_bgr = inpaint_persons(bgr, info["bboxes"])
                        is_inpainted = True
                    else:
                        subject_group = _choose_sun397_subject_group(taxonomy, scene_class, rng)
                        anchor0 = _default_anchor_for_scene(taxonomy, scene_class, subject_group, rng)
                        clean_bgr = bgr
                        is_inpainted = False
                else:
                    subject_group = _choose_sun397_subject_group(taxonomy, scene_class, rng)
                    anchor0 = _default_anchor_for_scene(taxonomy, scene_class, subject_group, rng)
                    clean_bgr = bgr
                    is_inpainted = False

                subject_group_code = int(taxonomy.subject_groups[subject_group])
                if subject_group == "CREW":
                    view_scales = ["FULL_BODY", "FULL_BODY", "HALF_BODY"]
                else:
                    view_scales = ["FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP"]

                for view_idx in range(views_per_source):
                    shot_scale = view_scales[view_idx % len(view_scales)]
                    shot_scale_index = int(taxonomy.shot_scales[shot_scale]["index"])
                    shot_scale_hint = float(taxonomy.shot_scales[shot_scale]["hint_code"])

                    scale_anchor0 = _scale_source_anchor(anchor0, shot_scale)
                    pitch_deg, roll_deg, zoom_ratio, center_xy = _sample_view_params(
                        shot_scale=shot_scale,
                        anchor_norm=anchor0,
                        view_idx=view_idx,
                        rng=rng,
                    )
                    sample_bgr, raw_anchor = warp_and_crop_view(
                        image_bgr=clean_bgr,
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                        zoom_ratio=zoom_ratio,
                        center_xy=center_xy,
                        anchor_norm=scale_anchor0,
                        dst_size=OUTPUT_IMAGE_SIZE,
                    )
                    acx, acy, ah = clamp_anchor_target(raw_anchor)

                    pose_multi_hot, primary_pose_index = compute_pose_targets(
                        taxonomy=taxonomy,
                        scene_class=scene_class,
                        subject_group=subject_group,
                        shot_scale=shot_scale,
                        rng=rng,
                    )
                    primary_pose = poses_by_idx[primary_pose_index]
                    ideal_pitch = 0.5 * (
                        float(primary_pose["ideal_pitch_range_deg"][0])
                        + float(primary_pose["ideal_pitch_range_deg"][1])
                    )
                    ideal_zoom = float(
                        np.clip(
                            0.5
                            * (
                                float(primary_pose["ideal_zoom_range"][0])
                                + float(primary_pose["ideal_zoom_range"][1])
                            ),
                            0.5,
                            2.8,
                        )
                    )
                    delta_pitch_deg = round(float(ideal_pitch - pitch_deg), 4)
                    delta_roll_deg = round(float(0.0 - roll_deg), 4)
                    delta_zoom_log2 = round(float(math.log2(ideal_zoom / zoom_ratio)), 4)

                    filter_index = assign_filter_index(sample_bgr, scene_class, shot_scale, rng)
                    telemetry = build_telemetry(
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                        zoom_ratio=zoom_ratio,
                        subject_group_code=subject_group_code,
                        shot_scale_hint=shot_scale_hint,
                    )
                    camera_reg_target = [
                        delta_pitch_deg,
                        delta_roll_deg,
                        delta_zoom_log2,
                        round(acx, 5),
                        round(acy, 5),
                        round(ah, 5),
                    ]

                    sample_id = f"{source_image_id}_v{view_idx}"
                    image_rel_path = f"samples/{split_name}/{sample_id}.jpg"
                    cv2.imwrite(
                        str(data_dir / image_rel_path),
                        sample_bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
                    )

                    row = {
                        "sample_id": sample_id,
                        "source_image_id": source_image_id,
                        "source_dataset": source_dataset,
                        "split": split_name,
                        "image_rel_path": image_rel_path,
                        "scene_index": scene_index,
                        "scene_class": scene_class,
                        "shot_scale_index": shot_scale_index,
                        "shot_scale": shot_scale,
                        "subject_group_code": subject_group_code,
                        "subject_group": subject_group,
                        "pose_multi_hot": pose_multi_hot,
                        "primary_pose_index": primary_pose_index,
                        "filter_index": filter_index,
                        "telemetry": telemetry,
                        "camera_reg_target": camera_reg_target,
                        "is_inpainted": is_inpainted,
                        "applied_pitch_deg": round(pitch_deg, 4),
                        "applied_roll_deg": round(roll_deg, 4),
                        "applied_zoom_ratio": round(zoom_ratio, 4),
                    }

                    # Audit numeric fields for NaNs/nulls.
                    for val in telemetry + camera_reg_target + pose_multi_hot:
                        if val is None:
                            null_count += 1
                        elif not math.isfinite(float(val)):
                            nan_count += 1

                    mf.write(json.dumps(row) + "\n")
                    all_rows[split_name].append(row)
                    total_processed += 1

                    if total_processed % 250 == 0:
                        LOGGER.info(
                            "Synthesized %d samples (current split=%s)",
                            total_processed,
                            split_name,
                        )

    flat_rows = all_rows["train"] + all_rows["val"] + all_rows["test"]
    contact_sheet_path = _draw_contact_sheet(
        sample_rows=all_rows["train"] or flat_rows,
        data_dir=data_dir,
        taxonomy=taxonomy,
        output_path=artifacts_dir / "data_contact_sheet.jpg",
    )

    # Double-check zero group leakage across generated manifests.
    train_src = {r["source_image_id"] for r in all_rows["train"]}
    val_src = {r["source_image_id"] for r in all_rows["val"]}
    test_src = {r["source_image_id"] for r in all_rows["test"]}
    zero_leakage = (
        train_src.isdisjoint(val_src)
        and train_src.isdisjoint(test_src)
        and val_src.isdisjoint(test_src)
    )

    pitches = [r["applied_pitch_deg"] for r in flat_rows]
    rolls = [r["applied_roll_deg"] for r in flat_rows]
    zooms = [r["applied_zoom_ratio"] for r in flat_rows]
    disk_size_mb = _compute_dir_size_mb(data_dir)

    summary = {
        "total_source_images": sum(len(v) for v in splits_payload.values()),
        "total_samples": len(flat_rows),
        "split_source_counts": {k: len(v) for k, v in splits_payload.items()},
        "split_sample_counts": {k: len(v) for k, v in all_rows.items()},
        "source_dataset_counts": dict(Counter(r["source_dataset"] for r in flat_rows)),
        "inpainted_counts": {
            "true": sum(1 for r in flat_rows if r["is_inpainted"]),
            "false": sum(1 for r in flat_rows if not r["is_inpainted"]),
        },
        "scene_class_counts": dict(Counter(r["scene_class"] for r in flat_rows)),
        "shot_scale_counts": dict(Counter(r["shot_scale"] for r in flat_rows)),
        "subject_group_counts": dict(Counter(r["subject_group"] for r in flat_rows)),
        "filter_counts": dict(
            Counter(taxonomy.filters[r["filter_index"]] for r in flat_rows)
        ),
        "primary_pose_counts": dict(
            Counter(poses_by_idx[r["primary_pose_index"]]["id"] for r in flat_rows)
        ),
        "tilt_and_zoom_stats": {
            "level_roll_le_5_count": sum(1 for r in rolls if abs(r) <= 5.0),
            "tilted_roll_gt_8_count": sum(1 for r in rolls if abs(r) > 8.0),
            "pitch_min_deg": round(min(pitches), 2) if pitches else 0.0,
            "pitch_max_deg": round(max(pitches), 2) if pitches else 0.0,
            "roll_min_deg": round(min(rolls), 2) if rolls else 0.0,
            "roll_max_deg": round(max(rolls), 2) if rolls else 0.0,
            "zoom_min": round(min(zooms), 3) if zooms else 0.0,
            "zoom_max": round(max(zooms), 3) if zooms else 0.0,
        },
        "missing_value_audit": {
            "nan_count": nan_count,
            "null_count": null_count,
            "missing_raw_files": missing_files,
        },
        "zero_group_leakage": bool(zero_leakage),
        "disk_size_mb": disk_size_mb,
        "contact_sheet_path": str(contact_sheet_path),
    }

    eda_path = artifacts_dir / "data_eda_summary.json"
    eda_path.parent.mkdir(parents=True, exist_ok=True)
    eda_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Build complete: %d samples | disk=%.1f MB | zero_group_leakage=%s | EDA -> %s",
        len(flat_rows),
        disk_size_mb,
        zero_leakage,
        eda_path,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--views-per-source", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_training_set(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        taxonomy_path=args.taxonomy_path,
        views_per_source=args.views_per_source,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
