"""Unit and end-to-end tests for Stage 2 data_synth pipeline."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from data_synth.core import (
    OUTPUT_IMAGE_SIZE,
    assign_filter_index,
    build_telemetry,
    compute_pose_targets,
    inpaint_persons,
    inspect_person_bboxes,
    load_taxonomy,
    map_coco_objects_to_scene,
    map_sun397_label_to_scene,
    warp_and_crop_view,
)

build_mod = importlib.import_module("data_synth.02_build_training_set")
fetch_mod = importlib.import_module("data_synth.01_fetch_open_scenes")
split_source_records = build_mod.split_source_records
build_training_set = build_mod.build_training_set


def test_scene_mappings_and_pose_targets() -> None:
    taxonomy = load_taxonomy()
    assert len(taxonomy.scene_classes) == 22
    assert len(taxonomy.poses) == 100

    assert map_sun397_label_to_scene("coffee shop", luma=0.65) == "cafe_table"
    assert map_sun397_label_to_scene("mountain", luma=0.65) == "mountain_scenic_view"
    assert map_sun397_label_to_scene("street", luma=0.65) == "street_walkway"
    assert map_sun397_label_to_scene("street", luma=0.18) == "night_city"
    assert map_sun397_label_to_scene("phone booth", luma=0.60) == "tree_pole_pillar"
    assert map_sun397_label_to_scene("anechoic chamber", luma=0.50) is None

    assert map_coco_objects_to_scene([0, 56, 60], luma=0.55) == "cafe_table"
    assert map_coco_objects_to_scene([0, 13], luma=0.55) == "ledge_bench"
    assert map_coco_objects_to_scene([0, 8], luma=0.65) == "waterfront_beach"
    assert map_coco_objects_to_scene([0, 10], luma=0.65) == "tree_pole_pillar"
    assert map_coco_objects_to_scene([0, 2, 9], luma=0.15) == "night_city"

    rng = np.random.default_rng(123)
    for scene in taxonomy.scene_classes:
        for group in taxonomy.subject_groups:
            for scale in taxonomy.shot_scale_names:
                multi_hot, primary_idx = compute_pose_targets(taxonomy, scene, group, scale, rng)
                assert len(multi_hot) == 100
                assert sum(multi_hot) >= 1.0
                assert 0 <= primary_idx < 100
                assert multi_hot[primary_idx] == 1.0


def test_person_bbox_inspection_and_inpainting() -> None:
    img = np.full((240, 320, 3), 180, dtype=np.uint8)
    # Paint a bright red person rectangle in the center.
    cv2.rectangle(img, (120, 40), (200, 210), (0, 0, 255), thickness=-1)

    info = inspect_person_bboxes([[120.0, 40.0, 200.0, 210.0]], width=320, height=240)
    assert info["valid"] is True
    assert info["count"] == 1
    assert info["shot_scale"] == "FULL_BODY"
    assert 0.45 < info["anchor"][0] < 0.55
    assert 0.65 < info["anchor"][2] < 0.75

    # Bottom-cropped wide upper-body box -> PORTRAIT_CLOSEUP / HALF_BODY.
    closeup = inspect_person_bboxes([[90.0, 90.0, 230.0, 238.0]], width=320, height=240)
    assert closeup["shot_scale"] in {"PORTRAIT_CLOSEUP", "HALF_BODY"}

    erased = inpaint_persons(img, info["bboxes"])
    assert erased.shape == img.shape
    # Center of erased person box should now match surrounding gray background (~180), not red (0,0,255).
    center_pixel = erased[125, 160]
    assert int(center_pixel[0]) > 140 and int(center_pixel[1]) > 140


def test_homography_warp_scale_and_anchor_math() -> None:
    src = np.zeros((240, 320, 3), dtype=np.uint8)
    src[:, :] = (90, 140, 190)
    cv2.line(src, (0, 120), (319, 120), (255, 255, 255), 3)

    wide_img, wide_anchor = warp_and_crop_view(
        src, pitch_deg=0.0, roll_deg=0.0, zoom_ratio=0.5, center_xy=(0.5, 0.5), anchor_norm=(0.5, 0.5, 0.6)
    )
    norm_img, norm_anchor = warp_and_crop_view(
        src, pitch_deg=0.0, roll_deg=0.0, zoom_ratio=1.0, center_xy=(0.5, 0.5), anchor_norm=(0.5, 0.5, 0.6)
    )
    zoom_img, zoom_anchor = warp_and_crop_view(
        src, pitch_deg=12.0, roll_deg=-10.0, zoom_ratio=2.0, center_xy=(0.5, 0.5), anchor_norm=(0.5, 0.5, 0.6)
    )

    assert wide_img.shape == (OUTPUT_IMAGE_SIZE, OUTPUT_IMAGE_SIZE, 3)
    assert norm_img.shape == (OUTPUT_IMAGE_SIZE, OUTPUT_IMAGE_SIZE, 3)
    assert zoom_img.shape == (OUTPUT_IMAGE_SIZE, OUTPUT_IMAGE_SIZE, 3)

    # No black corner triangles even at 0.5x wide or tilted 2.0x.
    assert np.min(wide_img) > 30
    assert np.min(zoom_img) > 30

    # Anchor height scales monotonically with zoom ratio.
    assert wide_anchor[2] < norm_anchor[2] < zoom_anchor[2]
    for anc in (wide_anchor, norm_anchor, zoom_anchor):
        assert all(0.05 <= v <= 0.95 for v in anc)

    tel = build_telemetry(pitch_deg=12.0, roll_deg=-10.0, zoom_ratio=2.0, subject_group_code=2, shot_scale_hint=1.0)
    assert len(tel) == 7
    assert math.isclose(tel[0], math.sin(math.radians(12.0)), abs_tol=1e-5)
    assert math.isclose(tel[1], math.cos(math.radians(12.0)), abs_tol=1e-5)
    assert math.isclose(tel[4], 1.0, abs_tol=1e-5)
    assert math.isclose(tel[5], 2.0 / 3.0, abs_tol=1e-5)
    assert tel[6] == 1.0


def test_build_training_set_end_to_end_and_anti_leakage(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    raw_images_dir = data_dir / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    taxonomy = load_taxonomy()
    raw_records = []
    rng = np.random.default_rng(99)

    for idx in range(20):
        is_coco = idx < 8
        source_id = f"coco_{1000 + idx}" if is_coco else f"sun397_train_{idx:04d}"
        scene_class = taxonomy.scene_classes[idx % len(taxonomy.scene_classes)]
        img = rng.integers(50, 220, size=(240, 320, 3), dtype=np.uint8)
        bboxes = []
        if is_coco:
            n_people = (idx % 3) + 1
            for p_i in range(n_people):
                x1 = 40 + p_i * 75
                cv2.rectangle(img, (x1, 35), (x1 + 50, 205), (20, 20, 220), -1)
                bboxes.append([float(x1), 35.0, float(x1 + 50), 205.0])

        rel_path = f"raw_images/{source_id}.jpg"
        cv2.imwrite(str(data_dir / rel_path), img)
        raw_records.append(
            {
                "source_image_id": source_id,
                "source_dataset": "coco" if is_coco else "sun397",
                "rel_path": rel_path,
                "scene_class": scene_class,
                "scene_index": taxonomy.scene_to_index[scene_class],
                "width": 320,
                "height": 240,
                "person_bboxes_xyxy": bboxes,
                "coco_categories": [0, 56] if is_coco else [],
            }
        )

    with (data_dir / "raw_index.jsonl").open("w", encoding="utf-8") as f:
        for rec in raw_records:
            f.write(json.dumps(rec) + "\n")

    summary = build_training_set(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        views_per_source=3,
        seed=42,
    )

    assert summary["total_source_images"] == 20
    assert summary["total_samples"] == 60
    assert summary["zero_group_leakage"] is True
    assert summary["missing_value_audit"] == {"nan_count": 0, "null_count": 0, "missing_raw_files": 0}
    assert (artifacts_dir / "data_contact_sheet.jpg").is_file()
    assert (artifacts_dir / "data_eda_summary.json").is_file()

    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    assert set(splits.keys()) == {"train", "val", "test"}
    train_ids, val_ids, test_ids = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    required_keys = {
        "sample_id",
        "source_image_id",
        "source_dataset",
        "split",
        "image_rel_path",
        "scene_index",
        "scene_class",
        "shot_scale_index",
        "shot_scale",
        "subject_group_code",
        "subject_group",
        "pose_multi_hot",
        "primary_pose_index",
        "filter_index",
        "telemetry",
        "camera_reg_target",
        "is_inpainted",
        "applied_pitch_deg",
        "applied_roll_deg",
        "applied_zoom_ratio",
    }

    for split_name in ("train", "val", "test"):
        manifest_file = data_dir / "manifests" / f"{split_name}.jsonl"
        assert manifest_file.is_file()
        lines = [json.loads(l) for l in manifest_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) > 0
        for row in lines:
            assert required_keys.issubset(row.keys())
            assert row["split"] == split_name
            assert len(row["pose_multi_hot"]) == len(taxonomy.poses)
            assert len(row["telemetry"]) == 7
            assert len(row["camera_reg_target"]) == 6
            assert all(0.0 < v < 1.0 for v in row["camera_reg_target"][3:])
            img_file = data_dir / row["image_rel_path"]
            assert img_file.is_file()
            loaded = cv2.imread(str(img_file))
            assert loaded is not None and loaded.shape == (224, 224, 3)

    # Verify filter assignment helper returns valid index.
    dummy_bgr = np.full((64, 64, 3), 128, dtype=np.uint8)
    f_idx = assign_filter_index(dummy_bgr, "cafe_table", "HALF_BODY", np.random.default_rng(1))
    assert 0 <= f_idx <= 5


def test_fetch_helpers_resize_and_decode() -> None:
    import io
    import pytest
    from PIL import Image as PILImage

    big = np.full((480, 640, 3), 120, dtype=np.uint8)
    resized, scale = fetch_mod._resize_max_side(big, max_side=320)
    assert resized.shape == (240, 320, 3)
    assert math.isclose(scale, 0.5, abs_tol=1e-6)

    small = np.full((180, 240, 3), 120, dtype=np.uint8)
    kept, scale_small = fetch_mod._resize_max_side(small, max_side=320)
    assert kept.shape == (180, 240, 3)
    assert scale_small == 1.0

    buf = io.BytesIO()
    PILImage.new("RGB", (64, 48), color=(10, 80, 200)).save(buf, format="JPEG")
    decoded = fetch_mod._decode_image_bytes_to_bgr({"bytes": buf.getvalue()})
    assert decoded is not None and decoded.shape == (48, 64, 3)
    assert fetch_mod._decode_image_bytes_to_bgr({"bytes": b"invalid"}) is None

    with pytest.raises(ValueError):
        split_source_records([{"source_image_id": "a"}, {"source_image_id": "b"}])


def test_vnasia_integration_locks_existing_splits_and_clamps_anchors(tmp_path: Path) -> None:
    from data_synth.core import ANCHOR_CX_BOUNDS, ANCHOR_CY_BOUNDS, ANCHOR_H_BOUNDS, clamp_anchor_target

    vnasia_mod = importlib.import_module("data_synth.03_fetch_vn_asia_scenes")

    assert clamp_anchor_target((0.02, 0.99, 0.99)) == (
        ANCHOR_CX_BOUNDS[0],
        ANCHOR_CY_BOUNDS[1],
        ANCHOR_H_BOUNDS[1],
    )
    assert clamp_anchor_target((0.95, 0.10, 0.15)) == (
        ANCHOR_CX_BOUNDS[1],
        ANCHOR_CY_BOUNDS[0],
        ANCHOR_H_BOUNDS[0],
    )

    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    raw_images_dir = data_dir / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    taxonomy = load_taxonomy()
    rng = np.random.default_rng(77)

    base_records = []
    for idx in range(12):
        sid = f"sun397_train_{idx:04d}"
        sc = taxonomy.scene_classes[idx % len(taxonomy.scene_classes)]
        img = rng.integers(60, 210, size=(200, 280, 3), dtype=np.uint8)
        rel_path = f"raw_images/{sid}.jpg"
        cv2.imwrite(str(data_dir / rel_path), img)
        base_records.append(
            {
                "source_image_id": sid,
                "source_dataset": "sun397",
                "rel_path": rel_path,
                "scene_class": sc,
                "scene_index": taxonomy.scene_to_index[sc],
                "width": 280,
                "height": 200,
                "person_bboxes_xyxy": [],
                "coco_categories": [],
            }
        )

    with (data_dir / "raw_index.jsonl").open("w", encoding="utf-8") as handle:
        for rec in base_records:
            handle.write(json.dumps(rec) + "\n")

    build_training_set(data_dir=data_dir, artifacts_dir=artifacts_dir, views_per_source=3, seed=42)
    locked_splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))

    # Inject an out-of-bounds anchor into an existing row to verify clamping across base manifests.
    train_manifest = data_dir / "manifests" / "train.jsonl"
    train_rows = [json.loads(line) for line in train_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows[0]["camera_reg_target"][3:] = [0.05, 0.99, 0.85]
    train_manifest.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    # Add synthetic vnasia_commons source images (5 per scene across 2 scenes = 10 sources).
    vnasia_records = []
    for sc in ("cafe_table", "night_city"):
        for idx in range(5):
            sid = f"vnasia_{sc}_{idx:03d}"
            img = rng.integers(30, 180, size=(220, 300, 3), dtype=np.uint8)
            rel_path = f"raw_images/{sid}.jpg"
            cv2.imwrite(str(data_dir / rel_path), img)
            vnasia_records.append(
                {
                    "source_image_id": sid,
                    "source_dataset": "vnasia_commons",
                    "rel_path": rel_path,
                    "scene_class": sc,
                    "scene_index": taxonomy.scene_to_index[sc],
                    "search_query": f"{sc} test",
                    "width": 300,
                    "height": 220,
                    "person_bboxes_xyxy": [],
                    "coco_categories": [],
                }
            )

    summary = vnasia_mod.integrate_vnasia_into_dataset(
        vnasia_records=vnasia_records,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        views_per_source=3,
        seed=42,
    )
    assert summary["zero_group_leakage"] is True
    assert summary["total_source_images"] == 22
    assert summary["total_samples"] == 66
    assert (artifacts_dir / "vnasia_contact_sheet.jpg").is_file()

    updated_splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    for split_name in ("train", "val", "test"):
        assert set(locked_splits[split_name]).issubset(set(updated_splits[split_name]))
        rows = [
            json.loads(line)
            for line in (data_dir / "manifests" / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in rows:
            cx, cy, h = row["camera_reg_target"][3:]
            assert ANCHOR_CX_BOUNDS[0] <= cx <= ANCHOR_CX_BOUNDS[1]
            assert ANCHOR_CY_BOUNDS[0] <= cy <= ANCHOR_CY_BOUNDS[1]
            assert ANCHOR_H_BOUNDS[0] <= h <= ANCHOR_H_BOUNDS[1]
