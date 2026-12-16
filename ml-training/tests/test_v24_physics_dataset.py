"""Unit tests for the v24 physics-calibrated dataset builder helpers."""

from __future__ import annotations

import importlib

import cv2
import numpy as np

from data_synth.core import load_taxonomy
from models.tigris_director_net import POSE_CLASSES

v24 = importlib.import_module("data_synth.24_build_v24_physics_calibrated_dataset")


def _facade_with_sky(h: int = 640, w: int = 480) -> np.ndarray:
    img = np.full((h, w, 3), (60, 140, 200), dtype=np.uint8)  # warm facade (BGR)
    img[: int(0.30 * h)] = (235, 200, 150)  # blue-ish sky
    for x in range(20, w, 60):
        cv2.line(img, (x, int(0.30 * h)), (x, h), (30, 30, 30), 4)  # strong verticals
    return img


def _tile_floor(h: int = 480, w: int = 480) -> np.ndarray:
    img = np.full((h, w, 3), (90, 120, 150), dtype=np.uint8)
    for k in range(0, max(h, w), 40):
        cv2.line(img, (k, 0), (k, h), (60, 80, 100), 2)
        cv2.line(img, (0, k), (w, k), (60, 80, 100), 2)
    return img


def test_upright_score_separates_facade_from_floor_texture() -> None:
    up_f = v24.compute_upright_architecture_score(cv2.resize(_facade_with_sky(), (224, 224)))
    up_t = v24.compute_upright_architecture_score(cv2.resize(_tile_floor(), (224, 224)))
    assert up_f["sky_frac"] > 0.5
    assert up_t["sky_frac"] < 0.02
    assert up_f["upright_score"] > up_t["upright_score"] + 0.4


def test_squash_strip_view_matches_harness_and_preserves_vertical_geometry() -> None:
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[270:, :] = 255  # ground band starting at y = 0.75
    view = v24.squash_strip_view_224(img, 9.0 / 16.0, 1.0, 0.5, False)
    assert view.shape == (224, 224, 3)
    col = view[:, 112, 0].astype(np.float32)
    first_white = int(np.argmax(col > 127))
    assert abs(first_white / 224.0 - 0.75) < 0.02
    zoomed = v24.squash_strip_view_224(img, 3.0 / 4.0, 1.5, 0.5, True)
    assert zoomed.shape == (224, 224, 3)


def test_regime_rows_follow_physics_targets(tmp_path) -> None:
    taxonomy = load_taxonomy()
    pid = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}
    rng = np.random.default_rng(3)
    src_img = _facade_with_sky()
    (tmp_path / "samples").mkdir()
    src = {"source_image_id": "v24_cc_1", "scene_class": "tree_pole_pillar", "title": "Hanoi utility pole", "dhash_hex": "0" * 16}
    far = v24.synthesize_regime_view(
        src=src, bgr_full=src_img, regime="FAR_POLE_FACADE", group="HER", view_tag="00", split_dir="train",
        logical_split="train", source_dataset="v24_test", data_dir=tmp_path, taxonomy=taxonomy, pose_id_to_idx=pid,
        rng=rng, is_eval=True,
    )
    h = far["camera_reg_target"][5]
    foot = far["camera_reg_target"][4] + 0.5 * h
    assert 0.14 <= h <= 0.25 and 0.70 <= foot <= 0.78
    assert far["scene_class"] != "stairs_steps"
    assert (tmp_path / far["image_rel_path"]).is_file()

    neg = v24.synthesize_regime_view(
        src=dict(src, scene_class="open_plaza"), bgr_full=src_img, regime="UPRIGHT_STEEP_NEGATIVE", group="CREW",
        view_tag="01", split_dir="train", logical_split="train", source_dataset="v24_test", data_dir=tmp_path,
        taxonomy=taxonomy, pose_id_to_idx=pid, rng=rng, is_eval=False,
    )
    assert -48.0 <= neg["applied_pitch_deg"] <= -25.0
    assert all(neg["pose_multi_hot"][pid[p]] == 0.0 for p in v24.SHOE_POSE_IDS)
    assert neg["is_ground_surface"] is False

    beach = v24.synthesize_regime_view(
        src=dict(src, scene_class="waterfront_beach"), bgr_full=src_img, regime="WIDE_BEACH", group="DUO",
        view_tag="02", split_dir="train", logical_split="train", source_dataset="v24_test", data_dir=tmp_path,
        taxonomy=taxonomy, pose_id_to_idx=pid, rng=rng, is_eval=True,
    )
    assert beach["primary_pose_index"] == pid["duo_beach_sunset_stroll"]
    assert sum(beach["pose_multi_hot"]) == 1.0
    assert 0.22 <= beach["camera_reg_target"][5] <= 0.31
    assert len(beach["pose_multi_hot"]) == len(POSE_CLASSES)

    ground = v24.synthesize_regime_view(
        src=dict(src, scene_class="open_plaza"), bgr_full=_tile_floor(), regime="GROUND_TEXTURE", group="CREW",
        view_tag="03", split_dir="train", logical_split="train", source_dataset="v24_test", data_dir=tmp_path,
        taxonomy=taxonomy, pose_id_to_idx=pid, rng=rng, is_eval=True,
    )
    assert ground is not None and ground["is_ground_surface"] is True
    assert ground["primary_pose_index"] == pid["crew_ground_shoe_circle"]
    assert ground["applied_pitch_deg"] <= -30.0
