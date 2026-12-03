"""Unit and end-to-end tests for Step 04 Vietnam geo-filtering and Step 05 local video/photo ingestion."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import cv2
import numpy as np

from data_synth.core import (
    ANCHOR_CX_BOUNDS,
    ANCHOR_CY_BOUNDS,
    ANCHOR_H_BOUNDS,
    compute_dhash_bgr,
    compute_laplacian_sharpness,
    dhash_hamming_distance,
    load_taxonomy,
)
from train.dataset import assert_no_group_leakage, load_splits_manifests

vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
ingest_mod = importlib.import_module("data_synth.05_ingest_local_tiktok_or_photos")


def _render_sharp_pattern_frame(variant: int, width: int = 320, height: int = 240) -> np.ndarray:
    """Create a high-frequency, sharp synthetic BGR frame with distinct spatial layout per variant."""
    frame = np.full((height, width, 3), 40 + (variant * 31) % 120, dtype=np.uint8)
    step = 24 + (variant % 3) * 8
    for y in range(0, height, step):
        for x in range(0, width, step):
            parity = ((x // step) + (y // step) + variant) % 2
            if parity == 0:
                color = (
                    (70 + variant * 53) % 255,
                    (180 - variant * 37) % 255,
                    (220 - variant * 19) % 255,
                )
                cv2.rectangle(frame, (x + 2, y + 2), (x + step - 3, y + step - 3), color, -1)
    # Add diagonal crisp lines oriented differently per variant so 64-bit dHashes differ strongly.
    if variant % 2 == 0:
        cv2.line(frame, (10, 10 + variant * 15), (width - 10, height - 15), (255, 255, 255), 3)
    else:
        cv2.line(frame, (10, height - 10 - variant * 12), (width - 10, 15), (250, 220, 40), 3)
    return frame


def _write_test_mp4(path: Path, frames_bgr: list[np.ndarray], fps: float = 12.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"OpenCV failed to open VideoWriter for {path}"
    for f in frames_bgr:
        writer.write(f)
    writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def test_mp4_keyframe_extraction_blur_and_dhash_dedup(tmp_path: Path) -> None:
    fps = 12.0  # interval_sec=0.75 -> every 9 frames (indices 0, 9, 18, 27, 36)
    sharp_a = _render_sharp_pattern_frame(0)
    sharp_a_dup = sharp_a.copy()
    blurry = cv2.GaussianBlur(np.full((240, 320, 3), 128, dtype=np.uint8), (21, 21), 8.0)
    sharp_b = _render_sharp_pattern_frame(3)
    sharp_c = _render_sharp_pattern_frame(6)

    assert compute_laplacian_sharpness(sharp_a) >= 100.0
    assert compute_laplacian_sharpness(blurry) < 5.0
    assert dhash_hamming_distance(compute_dhash_bgr(sharp_a), compute_dhash_bgr(sharp_b)) > 6

    # Build 45-frame video:
    # - t=0 (frame 0): sharp_a -> KEEP
    # - t=9 (frame 9): sharp_a_dup -> REJECT (dHash Hamming == 0 <= 6)
    # - t=18 (frame 18): blurry -> REJECT (Laplacian < 50.0)
    # - t=27 (frame 27): sharp_b -> KEEP
    # - t=36 (frame 36): sharp_c -> KEEP
    sequence: list[np.ndarray] = []
    key_map = {0: sharp_a, 9: sharp_a_dup, 18: blurry, 27: sharp_b, 36: sharp_c}
    for idx in range(45):
        sequence.append(key_map.get(idx, blurry))

    mp4_path = _write_test_mp4(tmp_path / "tiktok_pose_clip.mp4", sequence, fps=fps)
    extracted = ingest_mod.extract_video_keyframes(
        video_path=mp4_path,
        interval_sec=0.75,
        min_sharpness=50.0,
        min_dhash_hamming=6,
    )

    assert len(extracted) == 3
    frame_indices = [item["frame_index"] for item in extracted]
    assert frame_indices == [0, 27, 36]
    for item in extracted:
        assert item["sharpness"] >= 50.0


def test_skeleton_matching_invariance() -> None:
    taxonomy = load_taxonomy()
    target_pose = next(p for p in taxonomy.poses if p["id"] == "her_cafe_chin_rest")
    template_pts = {k: (float(v[0]), float(v[1])) for k, v in target_pose["skeleton_points"][0].items()}

    multi_hot, primary_idx = ingest_mod.match_skeleton_to_taxonomy_poses(
        normalized_subjects=[template_pts],
        taxonomy=taxonomy,
        subject_group="HER",
        shot_scale="HALF_BODY",
        scene_class="cafe_table",
    )
    assert primary_idx == int(target_pose["index"])
    assert multi_hot[primary_idx] == 1.0

    # Horizontally mirrored skeleton should still match `her_cafe_chin_rest` via mirror invariance.
    mirrored_pts = {}
    for k, (x, y) in template_pts.items():
        mk = (
            k.replace("l_", "r_")
            if k.startswith("l_")
            else (k.replace("r_", "l_") if k.startswith("r_") else k)
        )
        mirrored_pts[mk] = (1.0 - x, y)

    _, mirror_idx = ingest_mod.match_skeleton_to_taxonomy_poses(
        normalized_subjects=[mirrored_pts],
        taxonomy=taxonomy,
        subject_group="HER",
        shot_scale="HALF_BODY",
        scene_class="cafe_table",
    )
    assert mirror_idx == int(target_pose["index"])


def test_local_ingest_video_group_anti_leakage_and_photo_folder(tmp_path: Path) -> None:
    user_media = tmp_path / "user_media"
    data_dir = tmp_path / "data"

    # Create 3 multi-frame TikTok `.mp4` videos + 2 `.jpg`/`.png` reference photos in scene subfolders.
    for v_idx, stem in enumerate(("saigon_cafe_pose", "hanoi_street_walk", "hoian_balcony_chill")):
        frames = []
        for step_k in range(3):
            sharp = _render_sharp_pattern_frame(v_idx * 4 + step_k)
            frames.extend([sharp] * 9)
        _write_test_mp4(user_media / f"{stem}.mp4", frames, fps=12.0)

    cafe_dir = user_media / "cafe_table"
    cafe_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cafe_dir / "caphe_suada.jpg"), _render_sharp_pattern_frame(21))
    cv2.imwrite(str(user_media / "dalat_pine.png"), _render_sharp_pattern_frame(25))

    summary = ingest_mod.ingest_local_media(
        input_dir=user_media,
        data_dir=data_dir,
        checkpoint_path=None,
        interval_sec=0.75,
        min_sharpness=50.0,
        min_dhash_hamming=6,
        views_per_frame=2,
        enable_mediapipe=True,
        enable_scene_model=False,
        device="cpu",
        seed=42,
    )

    assert summary["ingested_videos"] == 3
    assert summary["ingested_images"] == 2
    assert summary["unique_user_sources"] == 5
    assert summary["extracted_frames"] >= 8
    assert summary["synthesized_samples"] == summary["extracted_frames"] * 2
    assert summary["zero_group_leakage"] is True
    assert summary["scene_counts"].get("cafe_table", 0) >= 1

    train_recs, val_recs, test_recs = load_splits_manifests(data_dir)
    assert_no_group_leakage(train_recs, val_recs, test_recs)

    # Verify every multi-frame video maps ALL of its keyframes to ONE single split under `user_<stem>`.
    split_by_source: dict[str, set[str]] = {}
    for rec in train_recs + val_recs + test_recs:
        sid = str(rec["source_image_id"])
        split_by_source.setdefault(sid, set()).add(str(rec["split"]))
        cx, cy, h = rec["camera_reg_target"][3:]
        assert ANCHOR_CX_BOUNDS[0] <= cx <= ANCHOR_CX_BOUNDS[1]
        assert ANCHOR_CY_BOUNDS[0] <= cy <= ANCHOR_CY_BOUNDS[1]
        assert ANCHOR_H_BOUNDS[0] <= h <= ANCHOR_H_BOUNDS[1]

    for stem in ("saigon_cafe_pose", "hanoi_street_walk", "hoian_balcony_chill"):
        expected_id = f"user_{stem}"
        assert expected_id in split_by_source
        assert len(split_by_source[expected_id]) == 1, f"Video {expected_id} leaked across splits!"


def test_vietnam_geo_filter_and_vnasia_purge(tmp_path: Path) -> None:
    assert vn_mod.has_explicit_vietnam_token("Hội An Ancient Town cafe", ["hoian", "vietnam"]) is True
    assert vn_mod.has_explicit_vietnam_token("Vietnam Cafe", ["kansascitymo", "vietnamcafe"]) is False
    assert vn_mod.has_explicit_vietnam_token("Joshua Tree National Park", ["california", "usa"]) is False
    assert vn_mod.has_explicit_vietnam_token("Warm autumn hue on stairs", ["stairs", "hue"]) is False
    assert vn_mod.has_explicit_vietnam_token("Ngo Mon Gate, Hue, Vietnam", ["Imperial City"]) is True

    data_dir = tmp_path / "data"
    (data_dir / "raw_images").mkdir(parents=True, exist_ok=True)
    (data_dir / "samples" / "train").mkdir(parents=True, exist_ok=True)
    (data_dir / "manifests").mkdir(parents=True, exist_ok=True)

    dummy_img = _render_sharp_pattern_frame(1)
    for sid in ("vnasia_park_foliage_000", "vnasia_cafe_table_001"):
        cv2.imwrite(str(data_dir / "raw_images" / f"{sid}.jpg"), dummy_img)
        cv2.imwrite(str(data_dir / "samples" / "train" / f"{sid}_v0.jpg"), cv2.resize(dummy_img, (224, 224)))

    raw_rows = [
        {
            "source_image_id": "vnasia_park_foliage_000",
            "source_dataset": "vnasia_commons",
            "rel_path": "raw_images/vnasia_park_foliage_000.jpg",
            "scene_class": "park_foliage",
            "scene_index": 6,
            "commons_title": "File:Joshua Tree National Park (California, USA).jpg",
            "width": 320,
            "height": 240,
        },
        {
            "source_image_id": "vnasia_cafe_table_001",
            "source_dataset": "vnasia_commons",
            "rel_path": "raw_images/vnasia_cafe_table_001.jpg",
            "scene_class": "cafe_table",
            "scene_index": 0,
            "commons_title": "File:Egg Coffee in Hanoi, Vietnam.jpg",
            "width": 320,
            "height": 240,
        },
    ]
    (data_dir / "raw_index.jsonl").write_text(
        "\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8"
    )
    (data_dir / "splits.json").write_text(
        json.dumps({"train": ["vnasia_park_foliage_000", "vnasia_cafe_table_001"], "val": [], "test": []}),
        encoding="utf-8",
    )
    manifest_rows = [
        {
            "sample_id": f"{sid}_v0",
            "source_image_id": sid,
            "source_dataset": "vnasia_commons",
            "split": "train",
            "image_rel_path": f"samples/train/{sid}_v0.jpg",
            "scene_index": 0,
            "scene_class": "cafe_table",
            "shot_scale_index": 0,
            "shot_scale": "FULL_BODY",
            "subject_group_code": 0,
            "subject_group": "HER",
            "pose_multi_hot": [1.0] + [0.0] * 17,
            "primary_pose_index": 0,
            "filter_index": 0,
            "telemetry": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "camera_reg_target": [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],
            "is_inpainted": False,
            "applied_pitch_deg": 0.0,
            "applied_roll_deg": 0.0,
            "applied_zoom_ratio": 1.0,
        }
        for sid in ("vnasia_park_foliage_000", "vnasia_cafe_table_001")
    ]
    for sp in ("train", "val", "test"):
        rows_for_sp = manifest_rows if sp == "train" else []
        (data_dir / "manifests" / f"{sp}.jsonl").write_text(
            ("\n".join(json.dumps(r) for r in rows_for_sp) + "\n") if rows_for_sp else "",
            encoding="utf-8",
        )

    purge_res = vn_mod.purge_vnasia_false_positives(data_dir=data_dir, fetch_remote_metadata=False)
    assert purge_res["purged_source_count"] == 1
    assert purge_res["kept_vnasia_count"] == 1
    assert purge_res["kept_vnasia_vietnam_count"] == 1
    assert not (data_dir / "raw_images" / "vnasia_park_foliage_000.jpg").exists()
    assert (data_dir / "raw_images" / "vnasia_cafe_table_001.jpg").is_file()


def test_evaluate_v1_v2_v3_with_vietnam_real_slice(tmp_path: Path) -> None:
    import torch
    from eval.evaluate_models import EvalConfig, evaluate_all
    from models.tigris_director_net import TigrisDirectorNet
    from tests.test_train_eval import _build_synthetic_dataset

    data_dir = _build_synthetic_dataset(tmp_path)
    # Mark half of test records as `vietnam_open` and `vnasia_commons` with `is_vietnam_verified=True`.
    test_manifest = data_dir / "manifests" / "test.jsonl"
    rows = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    for idx, r in enumerate(rows):
        if idx % 3 == 0:
            r["source_dataset"] = "vietnam_open"
            r["is_vietnam_verified"] = True
        elif idx % 3 == 1:
            r["source_dataset"] = "vnasia_commons"
            r["is_vietnam_verified"] = True
    test_manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("best_director_v1_baseline.pt", "best_director_v2_baseline.pt", "best_director.pt"):
        m = TigrisDirectorNet(pretrained=False).eval()
        torch.save({"model_state_dict": m.state_dict(), "backbone": m.backbone_name, "epoch": 1, "val_loss": 1.0}, ckpt_dir / fname)

    report = evaluate_all(
        EvalConfig(
            data_dir=data_dir,
            checkpoint=ckpt_dir / "best_director.pt",
            artifacts_dir=tmp_path / "artifacts",
            pretrained_linear_probe=False,
            n_bootstrap=100,
            batch_size=6,
            device="cpu",
            seed=42,
        )
    )
    assert "tigris_director_net_v1" in report["models"]
    assert "tigris_director_net_v2" in report["models"]
    assert "tigris_director_net_v3" in report["models"]
    assert report["vietnam_real_test_slice"] is not None
    assert report["vietnam_real_test_slice"]["count"] == 8
    assert "tigris_director_net_v3" in report["vietnam_real_test_slice"]["models"]

