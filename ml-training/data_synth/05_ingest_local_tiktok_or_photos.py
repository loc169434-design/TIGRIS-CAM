"""Step 05: Turnkey local TikTok pose video (.mp4/.mov/.webm) & curated aesthetic photo ingestion CLI.

Drop curated check-in photos or saved TikTok videos into `ml-training/data/user_media/` and run:
    uv run python -m data_synth.05_ingest_local_tiktok_or_photos --input-dir data/user_media --require-person

Features:
- **True Curated Aesthetic Inverse-Warping** (`has_person == True`): treats the human photographer/KOL's
  framing `I_gold` as the aesthetic ground truth (`view_idx == 0` golden anchor + `view_idx >= 1`
  simulated amateur camera tilt/zoom/pan mistakes mapped via exact mathematical inverse back to `I_gold`),
  preserving the real human's pose and golden composition across all views.
- **Strict Anti-Leakage**: groups all keyframes extracted from one video under a single
  `source_image_id = f"user_{video_stem}"` BEFORE train/val/test split assignment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

from common.paths import (
    PORTABLE_V3_NPZ_PATH,
    adapt_state_dict_for_model,
    load_weights_payload,
)
from common.timing import ElapsedLogger
from data_synth.core import (
    DEFAULT_DATA_DIR,
    DEFAULT_TAXONOMY_PATH,
    MAX_RAW_SIDE,
    OUTPUT_IMAGE_SIZE,
    RAW_JPEG_QUALITY,
    REPO_ROOT,
    SAMPLE_JPEG_QUALITY,
    Taxonomy,
    assign_filter_index,
    build_telemetry,
    clamp_anchor_target,
    compute_dhash_bgr,
    compute_laplacian_sharpness,
    compute_mean_luma,
    compute_pose_targets,
    dhash_hamming_distance,
    format_dhash_hex,
    inpaint_persons,
    inspect_person_bboxes,
    load_taxonomy,
    warp_and_crop_view,
)
from models.tigris_director_net import DEFAULT_BACKBONE, SCENE_CLASSES, TigrisDirectorNet
from train.dataset import assert_no_group_leakage
from train.train_mps import (
    BEST_CHECKPOINT_FILENAME,
    DEFAULT_CHECKPOINT_DIR,
    DEVICE_CHOICES,
    resolve_device,
)

_build_mod = importlib.import_module("data_synth.02_build_training_set")
_choose_sun397_subject_group = _build_mod._choose_sun397_subject_group
_default_anchor_for_scene = _build_mod._default_anchor_for_scene
_scale_source_anchor = _build_mod._scale_source_anchor
_sample_view_params = _build_mod._sample_view_params

LOGGER = ElapsedLogger("tigris.data_synth.local_ingest")

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".webm"})
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
DEFAULT_POSE_TASK_PATH = REPO_ROOT / "app" / "src" / "main" / "assets" / "ml" / "pose_landmarker_lite.task"
DEFAULT_USER_MEDIA_DIR = DEFAULT_DATA_DIR / "user_media"

# MediaPipe BlazePose 33-landmark indices mapped to `taxonomy_v1.json` joint names.
MP_JOINT_INDICES: dict[str, int] = {
    "head": 0,
    "l_shoulder": 11,
    "r_shoulder": 12,
    "l_elbow": 13,
    "r_elbow": 14,
    "l_wrist": 15,
    "r_wrist": 16,
    "l_hip": 23,
    "r_hip": 24,
    "l_knee": 25,
    "r_knee": 26,
    "l_ankle": 27,
    "r_ankle": 28,
}


def sanitize_stem(stem: str) -> str:
    """Normalize an arbitrary filename stem into a safe lowercase `a-z0-9_` identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", stem.strip().lower()).strip("_")
    return cleaned[:48] if cleaned else "media"


def _resize_max_side(image_bgr: np.ndarray, max_side: int = MAX_RAW_SIDE) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def extract_video_keyframes(
    video_path: Path,
    interval_sec: float = 0.75,
    min_sharpness: float = 50.0,
    min_dhash_hamming: int = 6,
    max_frames: int = 24,
) -> list[dict[str, Any]]:
    """Extract sharp, perceptually distinct keyframes from a local `.mp4`/`.mov`/`.webm` video.

    - Samples at `interval_sec` intervals (default `0.75s`).
    - Rejects motion-blurred frames with Laplacian variance `< min_sharpness` (`50.0`).
    - Deduplicates static/near-identical frames within the video via 64-bit dHash (`Hamming > 6`).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        LOGGER.warning("Could not open video file: %s", video_path)
        return []

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 1.0 or fps > 240.0:
            fps = 30.0
        step_frames = max(1, int(round(fps * max(0.05, float(interval_sec)))))

        kept_frames: list[dict[str, Any]] = []
        kept_dhashes: list[int] = []
        frame_idx = 0

        while len(kept_frames) < max_frames:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if frame_idx % step_frames != 0:
                frame_idx += 1
                continue

            current_idx = frame_idx
            frame_idx += 1

            h, w = frame_bgr.shape[:2]
            if min(h, w) < 64:
                continue

            sharpness = compute_laplacian_sharpness(frame_bgr)
            if sharpness < min_sharpness:
                continue

            dhash_val = compute_dhash_bgr(frame_bgr)
            if any(dhash_hamming_distance(dhash_val, prev) <= min_dhash_hamming for prev in kept_dhashes):
                continue

            kept_dhashes.append(dhash_val)
            kept_frames.append(
                {
                    "frame_index": current_idx,
                    "timestamp_sec": round(current_idx / fps, 3),
                    "sharpness": round(sharpness, 2),
                    "dhash": dhash_val,
                    "bgr": frame_bgr,
                }
            )
    finally:
        cap.release()

    return kept_frames


def match_skeleton_to_taxonomy_poses(
    normalized_subjects: list[dict[str, tuple[float, float]]],
    taxonomy: Taxonomy,
    subject_group: str,
    shot_scale: str,
    scene_class: str | None = None,
) -> tuple[list[float], int]:
    """Match detected `[0, 1]` anchor-normalized skeleton joints against `taxonomy_v1.json` poses."""
    candidates = [
        p
        for p in taxonomy.poses
        if p["category"] == subject_group and p["shot_scale"] == shot_scale
    ]
    if not candidates:
        candidates = [p for p in taxonomy.poses if p["category"] == subject_group]
    if not candidates:
        candidates = list(taxonomy.poses)

    # Sort detected subjects left-to-right by head/shoulder X so DUO/CREW align with template order.
    ordered_detected = sorted(
        normalized_subjects,
        key=lambda subj: subj.get("head", subj.get("neck", (0.5, 0.5)))[0],
    )

    scored: list[tuple[float, int]] = []
    for pose in candidates:
        template_subjects = pose["skeleton_points"]
        n_pair = min(len(ordered_detected), len(template_subjects))
        if n_pair == 0:
            scored.append((1.0, int(pose["index"])))
            continue

        dists_direct: list[float] = []
        dists_mirror: list[float] = []
        for s_i in range(n_pair):
            det_s = ordered_detected[s_i]
            tpl_s = template_subjects[s_i]
            for j_name, (tx, ty) in tpl_s.items():
                if j_name in det_s:
                    dx, dy = det_s[j_name]
                    dists_direct.append(math.hypot(dx - float(tx), dy - float(ty)))
                mirror_name = (
                    j_name.replace("l_", "r_")
                    if j_name.startswith("l_")
                    else (j_name.replace("r_", "l_") if j_name.startswith("r_") else j_name)
                )
                if mirror_name in det_s:
                    mx, my = det_s[mirror_name]
                    dists_mirror.append(math.hypot((1.0 - mx) - float(tx), my - float(ty)))

        mean_direct = float(np.mean(dists_direct)) if dists_direct else 0.5
        mean_mirror = float(np.mean(dists_mirror)) if dists_mirror else mean_direct
        best_dist = min(mean_direct, mean_mirror)
        # Slight tie-break bonus if compatible with detected scene_class.
        if scene_class is not None and scene_class in pose["compatible_scenes"]:
            best_dist -= 0.025
        scored.append((best_dist, int(pose["index"])))

    scored.sort(key=lambda pair: pair[0])
    primary_idx = scored[0][1]
    best_score = scored[0][0]

    multi_hot = [0.0] * len(taxonomy.poses)
    multi_hot[primary_idx] = 1.0
    for dist_val, p_idx in scored[1:3]:
        if dist_val <= best_score + 0.08:
            multi_hot[p_idx] = 1.0
    if scene_class is not None:
        for pose in candidates:
            if scene_class in pose["compatible_scenes"] and int(pose["index"]) == primary_idx:
                multi_hot[int(pose["index"])] = 1.0

    return multi_hot, primary_idx


def sample_aesthetic_inverse_view_params(
    anchor_gold: tuple[float, float, float],
    view_idx: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, tuple[float, float]]:
    """Sample `(pitch_deg, roll_deg, zoom_ratio, center_xy)` for Curated Aesthetic Inverse-Warping.

    - `view_idx == 0` (**Golden Anchor View**): near-identity framing (`pitch in [-1.5°, +1.5°]`,
      `roll in [-1.2°, +1.2°]`, `zoom in [0.96, 1.04]`, `center_xy ≈ (0.5, 0.5)`), locking in `I_gold`
      as the zero-residual aesthetic optimum.
    - `view_idx >= 1` (**Simulated Amateur Camera Mistakes**): realistic amateur tilt, crooked horizon,
      wrong zoom (`[0.68, 1.42]`), and off-center pan around `I_gold`, paired with exact inverse targets
      (`-pitch_deg`, `-roll_deg`, `-log2(zoom_ratio)`) to steer the user back to `I_gold`.
    """
    _ = anchor_gold
    if view_idx == 0:
        pitch_deg = round(float(rng.uniform(-1.5, 1.5)), 4)
        roll_deg = round(float(rng.uniform(-1.2, 1.2)), 4)
        zoom_ratio = round(float(rng.uniform(0.96, 1.04)), 4)
        center_xy = (
            float(rng.uniform(0.485, 0.515)),
            float(rng.uniform(0.485, 0.515)),
        )
        return pitch_deg, roll_deg, zoom_ratio, center_xy

    # Alternate wide-mistake vs tight-mistake zoom bands across views while staying inside [0.68, 1.42].
    if view_idx % 2 == 1:
        zoom_ratio = round(
            float(rng.uniform(0.68, 0.94) if rng.random() < 0.65 else rng.uniform(1.06, 1.42)),
            4,
        )
    else:
        zoom_ratio = round(
            float(rng.uniform(1.06, 1.42) if rng.random() < 0.65 else rng.uniform(0.68, 0.94)),
            4,
        )

    if rng.random() < 0.70:
        sign_r = -1.0 if rng.random() < 0.5 else 1.0
        roll_deg = round(float(sign_r * rng.uniform(5.0, 15.0)), 4)
    else:
        roll_deg = round(float(rng.uniform(-5.0, 5.0)), 4)

    if rng.random() < 0.70:
        sign_p = -1.0 if rng.random() < 0.5 else 1.0
        pitch_deg = round(float(sign_p * rng.uniform(4.5, 16.0)), 4)
    else:
        pitch_deg = round(float(rng.uniform(-12.0, 12.0)), 4)

    center_xy = (
        float(np.clip(0.50 + rng.uniform(-0.09, 0.09), 0.34, 0.66)),
        float(np.clip(0.50 + rng.uniform(-0.07, 0.07), 0.36, 0.64)),
    )
    return pitch_deg, roll_deg, zoom_ratio, center_xy


def infer_curated_shot_scale(
    warped_anchor_h: float,
    detected_scale: str,
    subject_group: str,
    view_idx: int = 0,
) -> str:
    """Infer target `shot_scale` from warped golden anchor height and detected scale in `I_gold`."""
    if view_idx == 0:
        if subject_group == "CREW" and detected_scale == "PORTRAIT_CLOSEUP":
            return "HALF_BODY"
        return detected_scale

    if detected_scale == "PORTRAIT_CLOSEUP":
        scale = "PORTRAIT_CLOSEUP" if warped_anchor_h >= 0.42 else "HALF_BODY"
    elif detected_scale == "HALF_BODY":
        if warped_anchor_h >= 0.84 and subject_group != "CREW":
            scale = "PORTRAIT_CLOSEUP"
        elif warped_anchor_h < 0.36:
            scale = "FULL_BODY"
        else:
            scale = "HALF_BODY"
    else:  # FULL_BODY
        scale = "HALF_BODY" if warped_anchor_h >= 0.86 else "FULL_BODY"

    if subject_group == "CREW" and scale == "PORTRAIT_CLOSEUP":
        return "HALF_BODY"
    return scale


def _hint_from_zoom_ratio(zoom_ratio: float) -> float:
    """Match Android `DirectorShotScale.hintFromZoomRatio` runtime telemetry encoding."""
    if zoom_ratio < 1.10:
        return 0.0
    if zoom_ratio < 1.65:
        return 0.5
    return 1.0


class PoseAndPersonAnalyzer:
    """MediaPipe Tasks `PoseLandmarker` + taxonomy skeleton matcher (with clean resource lifecycle)."""

    def __init__(
        self,
        pose_task_path: Path = DEFAULT_POSE_TASK_PATH,
        enable_mediapipe: bool = True,
    ) -> None:
        self._landmarker: Any = None
        if enable_mediapipe and pose_task_path.is_file():
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                opts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(pose_task_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_poses=4,
                    min_pose_detection_confidence=0.45,
                    min_pose_presence_confidence=0.45,
                )
                self._landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
            except Exception as exc:
                LOGGER.warning("MediaPipe PoseLandmarker unavailable (%s); falling back to bbox/default", exc)
                self._landmarker = None

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def analyze(
        self,
        image_bgr: np.ndarray,
        taxonomy: Taxonomy,
        scene_class: str,
        rng: np.random.Generator,
        subject_group_override: str | None = None,
    ) -> dict[str, Any]:
        """Detect people/poses, returning `(has_person, bboxes_xyxy, subject_group, shot_scale, anchor, pose_multi_hot, primary_pose_index)`."""
        h, w = image_bgr.shape[:2]
        if self._landmarker is not None:
            try:
                import mediapipe as mp

                rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._landmarker.detect(mp_img)
                pose_list = result.pose_landmarks or []
            except Exception:
                pose_list = []
        else:
            pose_list = []

        valid_subjects: list[dict[str, tuple[float, float]]] = []
        bboxes_xyxy: list[list[float]] = []
        has_lower_body = False
        has_mid_body = False

        for lm_list in pose_list:
            vis_pts: dict[str, tuple[float, float]] = {}
            xs: list[float] = []
            ys: list[float] = []
            for j_name, lm_idx in MP_JOINT_INDICES.items():
                if lm_idx >= len(lm_list):
                    continue
                lm = lm_list[lm_idx]
                vis = float(getattr(lm, "visibility", 1.0) or 0.0)
                lx, ly = float(lm.x), float(lm.y)
                if vis >= 0.42 and -0.08 <= lx <= 1.08 and -0.08 <= ly <= 1.08:
                    cx_clamped = float(np.clip(lx, 0.0, 1.0))
                    cy_clamped = float(np.clip(ly, 0.0, 1.0))
                    vis_pts[j_name] = (cx_clamped, cy_clamped)
                    xs.append(cx_clamped)
                    ys.append(cy_clamped)

            if "l_shoulder" in vis_pts and "r_shoulder" in vis_pts:
                vis_pts["neck"] = (
                    0.5 * (vis_pts["l_shoulder"][0] + vis_pts["r_shoulder"][0]),
                    0.5 * (vis_pts["l_shoulder"][1] + vis_pts["r_shoulder"][1]),
                )

            if len(vis_pts) < 3 or not xs or not ys:
                continue

            span_x = max(0.08, max(xs) - min(xs))
            span_y = max(0.10, max(ys) - min(ys))
            pad_x = 0.28 * span_x + 0.03
            pad_top = 0.22 * span_y + 0.04
            pad_bot = 0.14 * span_y + 0.03

            x1 = float(np.clip(min(xs) - pad_x, 0.0, 1.0)) * w
            y1 = float(np.clip(min(ys) - pad_top, 0.0, 1.0)) * h
            x2 = float(np.clip(max(xs) + pad_x, 0.0, 1.0)) * w
            y2 = float(np.clip(max(ys) + pad_bot, 0.0, 1.0)) * h
            if (x2 - x1) / w < 0.05 or (y2 - y1) / h < 0.08:
                continue

            if any(k in vis_pts and vis_pts[k][1] <= 0.96 for k in ("l_ankle", "r_ankle", "l_knee", "r_knee")):
                has_lower_body = True
            if any(k in vis_pts for k in ("l_hip", "r_hip", "l_elbow", "r_elbow", "l_wrist", "r_wrist")):
                has_mid_body = True

            bboxes_xyxy.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
            valid_subjects.append(vis_pts)

        if valid_subjects and bboxes_xyxy:
            info = inspect_person_bboxes(bboxes_xyxy, width=w, height=h)
            n_people = len(valid_subjects)
            if subject_group_override in taxonomy.subject_groups:
                subject_group = str(subject_group_override)
            elif n_people == 1:
                # Deterministic solo heuristic using shoulder-to-hip ratio if hips visible, else RNG.
                s0 = valid_subjects[0]
                if all(k in s0 for k in ("l_shoulder", "r_shoulder", "l_hip", "r_hip")):
                    sh_w = abs(s0["r_shoulder"][0] - s0["l_shoulder"][0])
                    hip_w = max(1e-3, abs(s0["r_hip"][0] - s0["l_hip"][0]))
                    subject_group = "HIM" if (sh_w / hip_w) >= 1.38 else "HER"
                else:
                    subject_group = "HER" if rng.random() < 0.55 else "HIM"
            elif n_people == 2:
                subject_group = "DUO"
            else:
                subject_group = "CREW"

            if has_lower_body:
                shot_scale = "FULL_BODY"
            elif has_mid_body:
                shot_scale = "HALF_BODY"
            else:
                shot_scale = "PORTRAIT_CLOSEUP"
            if subject_group == "CREW" and shot_scale == "PORTRAIT_CLOSEUP":
                shot_scale = "HALF_BODY"

            ux1 = min(b[0] for b in bboxes_xyxy) / w
            uy1 = min(b[1] for b in bboxes_xyxy) / h
            ux2 = max(b[2] for b in bboxes_xyxy) / w
            uy2 = max(b[3] for b in bboxes_xyxy) / h
            uw = max(1e-3, ux2 - ux1)
            uh = max(1e-3, uy2 - uy1)

            norm_subjects: list[dict[str, tuple[float, float]]] = []
            for subj in valid_subjects:
                norm_subjects.append(
                    {
                        jn: (
                            float(np.clip((jx - ux1) / uw, 0.0, 1.0)),
                            float(np.clip((jy - uy1) / uh, 0.0, 1.0)),
                        )
                        for jn, (jx, jy) in subj.items()
                    }
                )

            pose_multi_hot, primary_pose_index = match_skeleton_to_taxonomy_poses(
                normalized_subjects=norm_subjects,
                taxonomy=taxonomy,
                subject_group=subject_group,
                shot_scale=shot_scale,
                scene_class=scene_class,
            )
            return {
                "has_person": True,
                "bboxes_xyxy": info["bboxes"] if info["valid"] else bboxes_xyxy,
                "subject_group": subject_group,
                "shot_scale": shot_scale,
                "anchor": info["anchor"],
                "pose_multi_hot": pose_multi_hot,
                "primary_pose_index": primary_pose_index,
            }

        # Fallback when no person is present in frame (pure background scene image).
        subject_group = (
            str(subject_group_override)
            if subject_group_override in taxonomy.subject_groups
            else _choose_sun397_subject_group(taxonomy, scene_class, rng)
        )
        anchor = _default_anchor_for_scene(taxonomy, scene_class, subject_group, rng)
        shot_scale = "FULL_BODY"
        pose_multi_hot, primary_pose_index = compute_pose_targets(
            taxonomy=taxonomy,
            scene_class=scene_class,
            subject_group=subject_group,
            shot_scale=shot_scale,
            rng=rng,
        )
        return {
            "has_person": False,
            "bboxes_xyxy": [],
            "subject_group": subject_group,
            "shot_scale": shot_scale,
            "anchor": anchor,
            "pose_multi_hot": pose_multi_hot,
            "primary_pose_index": primary_pose_index,
        }


class AutoSceneClassifier:
    """Predicts `scene_class` on clean background frames via TigrisDirectorNet (`.pt` or portable `.npz`)."""

    def __init__(
        self,
        checkpoint_path: Path | None = DEFAULT_CHECKPOINT_DIR / BEST_CHECKPOINT_FILENAME,
        device: str = "auto",
        enabled: bool = True,
        portable_npz_path: Path = PORTABLE_V3_NPZ_PATH,
    ) -> None:
        self._model: TigrisDirectorNet | None = None
        self._device = resolve_device(device) if enabled else torch.device("cpu")
        resolved_ckpt: Path | None = None
        if enabled and checkpoint_path is not None:
            if checkpoint_path.is_file():
                resolved_ckpt = checkpoint_path
            elif checkpoint_path.name == BEST_CHECKPOINT_FILENAME and portable_npz_path.is_file():
                resolved_ckpt = portable_npz_path

        if resolved_ckpt is not None:
            try:
                state, backbone, _ = load_weights_payload(resolved_ckpt, DEFAULT_BACKBONE)
                net = TigrisDirectorNet(backbone_name=backbone, pretrained=False)
                adapted = adapt_state_dict_for_model(net, state, pad_new_classes_for_eval=True)
                net.load_state_dict(adapted, strict=True)
                self._model = net.to(self._device).eval()
            except Exception as exc:
                LOGGER.warning("Could not load scene weights %s (%s); using visual heuristic", resolved_ckpt, exc)
                self._model = None

    def predict_scene(self, image_bgr: np.ndarray) -> str:
        if self._model is not None:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (OUTPUT_IMAGE_SIZE, OUTPUT_IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
            img_t = torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0).to(self._device)
            tel_t = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self._device)
            with torch.no_grad():
                logits = self._model(img_t, tel_t)["scene_logits"][0].detach().cpu().numpy()
            return str(SCENE_CLASSES[int(np.argmax(logits))])

        # Lightweight deterministic fallback when running without checkpoint weights.
        luma = compute_mean_luma(image_bgr)
        if luma < 0.28:
            return "night_city"
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        green_excess = float(np.mean(rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2])))
        blue_excess = float(np.mean(rgb[:, :, 2] - rgb[:, :, 0]))
        if green_excess > 0.06:
            return "park_foliage"
        if blue_excess > 0.08:
            return "waterfront_beach"
        return "street_walkway"


def assign_leak_free_splits_for_sources(
    new_source_ids: list[str],
    existing_splits: dict[str, list[str]],
    seed: int = 42,
) -> dict[str, str]:
    """Map every `source_image_id` to `train`, `val`, or `test` with strict zero group leakage."""
    already_mapped: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for sid in existing_splits.get(split_name, []):
            already_mapped[str(sid)] = split_name

    assignment: dict[str, str] = {}
    unseen: list[str] = []
    seen_set: set[str] = set()
    for sid in new_source_ids:
        if sid in seen_set:
            continue
        seen_set.add(sid)
        if sid in already_mapped:
            assignment[sid] = already_mapped[sid]
        else:
            unseen.append(sid)

    if not unseen:
        return assignment

    n = len(unseen)
    if n == 1:
        assignment[unseen[0]] = "train"
        return assignment
    if n == 2:
        assignment[unseen[0]] = "train"
        assignment[unseen[1]] = "val"
        return assignment

    groups = np.array(unseen)
    indices = np.arange(n)
    outer_holdout = min(n - 1, max(2, int(round(0.20 * n))))
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=outer_holdout, random_state=seed)
    train_idx, temp_idx = next(gss_outer.split(indices, groups=groups))

    if len(temp_idx) >= 2:
        gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
        val_rel, test_rel = next(gss_inner.split(np.arange(len(temp_idx)), groups=groups[temp_idx]))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
    else:
        val_idx = temp_idx
        test_idx = temp_idx[:0]

    for i in train_idx:
        assignment[unseen[int(i)]] = "train"
    for i in val_idx:
        assignment[unseen[int(i)]] = "val"
    for i in test_idx:
        assignment[unseen[int(i)]] = "test"
    return assignment


def _infer_scene_from_parent_folder(file_path: Path, input_dir: Path, taxonomy: Taxonomy) -> str | None:
    try:
        rel_parts = file_path.relative_to(input_dir).parts[:-1]
    except ValueError:
        rel_parts = ()
    for part in reversed(rel_parts):
        candidate = part.strip().lower()
        if candidate in taxonomy.scene_to_index:
            return candidate
    return None


def resolve_input_dir(raw_input_dir: Path, data_dir: Path) -> Path:
    """Resolve `--input-dir data/user_media` seamlessly against shared `data_dir` if needed."""
    if raw_input_dir.exists():
        return raw_input_dir
    parts = raw_input_dir.parts
    if not raw_input_dir.is_absolute() and len(parts) >= 2 and parts[0] == "data":
        shared_candidate = Path(data_dir).joinpath(*parts[1:])
        if shared_candidate.exists() or Path(data_dir).exists():
            return shared_candidate
    return raw_input_dir


def ingest_local_media(
    input_dir: Path = DEFAULT_USER_MEDIA_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT_DIR / BEST_CHECKPOINT_FILENAME,
    pose_task_path: Path = DEFAULT_POSE_TASK_PATH,
    scene_override: str | None = None,
    subject_group_override: str | None = None,
    interval_sec: float = 0.75,
    min_sharpness: float = 50.0,
    min_dhash_hamming: int = 6,
    max_frames_per_video: int = 24,
    views_per_frame: int = 3,
    require_person: bool = False,
    enable_mediapipe: bool = True,
    enable_scene_model: bool = True,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Ingest local `.mp4`/`.mov`/`.webm` videos and `.jpg`/`.png`/`.webp` photos into `data_dir`."""
    data_dir = Path(data_dir)
    resolved_input = resolve_input_dir(Path(input_dir), data_dir=data_dir)
    resolved_input.mkdir(parents=True, exist_ok=True)

    taxonomy = load_taxonomy(taxonomy_path)
    if scene_override is not None and scene_override not in taxonomy.scene_to_index:
        raise ValueError(
            f"Unknown --scene '{scene_override}'. Valid scenes: {list(taxonomy.scene_classes)}"
        )
    if subject_group_override is not None and subject_group_override not in taxonomy.subject_groups:
        raise ValueError(
            f"Unknown --subject-group '{subject_group_override}'. Valid: {list(taxonomy.subject_groups.keys())}"
        )

    media_files = sorted(
        p
        for p in resolved_input.rglob("*")
        if p.is_file() and p.suffix.lower() in (VIDEO_EXTENSIONS | IMAGE_EXTENSIONS)
    )
    if not media_files:
        LOGGER.info("No videos or images found in %s — nothing to ingest.", resolved_input)
        return {
            "ingested_videos": 0,
            "ingested_images": 0,
            "extracted_frames": 0,
            "skipped_no_person_frames": 0,
            "synthesized_samples": 0,
            "zero_group_leakage": True,
        }

    raw_images_dir = data_dir / "raw_images"
    manifests_dir = data_dir / "manifests"
    raw_images_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    raw_index_path = data_dir / "raw_index.jsonl"
    splits_path = data_dir / "splits.json"

    existing_raw = (
        [
            json.loads(line)
            for line in raw_index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if raw_index_path.is_file()
        else []
    )
    existing_splits: dict[str, list[str]] = (
        json.loads(splits_path.read_text(encoding="utf-8"))
        if splits_path.is_file()
        else {"train": [], "val": [], "test": []}
    )

    rng = np.random.default_rng(seed)
    pose_analyzer = PoseAndPersonAnalyzer(
        pose_task_path=pose_task_path,
        enable_mediapipe=enable_mediapipe,
    )
    scene_classifier = AutoSceneClassifier(
        checkpoint_path=checkpoint_path if scene_override is None else None,
        device=device,
        enabled=(enable_scene_model and scene_override is None),
    )

    staged_frames: list[dict[str, Any]] = []
    ingested_videos = 0
    ingested_images = 0
    skipped_no_person_frames = 0
    used_stems: dict[str, Path] = {}

    try:
        for media_path in media_files:
            ext = media_path.suffix.lower()
            base_stem = sanitize_stem(media_path.stem)
            if base_stem in used_stems and used_stems[base_stem] != media_path:
                short_hash = hashlib.sha1(str(media_path).encode("utf-8")).hexdigest()[:6]
                unique_stem = f"{base_stem}_{short_hash}"
            else:
                unique_stem = base_stem
            used_stems[unique_stem] = media_path

            # Single source_image_id per video or photo file -> strict zero frame leakage!
            source_image_id = f"user_{unique_stem}"
            folder_scene = _infer_scene_from_parent_folder(media_path, resolved_input, taxonomy)
            preliminary_scene = scene_override or folder_scene or "street_walkway"

            if ext in VIDEO_EXTENSIONS:
                keyframes = extract_video_keyframes(
                    video_path=media_path,
                    interval_sec=interval_sec,
                    min_sharpness=min_sharpness,
                    min_dhash_hamming=min_dhash_hamming,
                    max_frames=max_frames_per_video,
                )
                if not keyframes:
                    LOGGER.warning("Video %s yielded 0 sharp distinct keyframes", media_path.name)
                    continue

                kept_for_video = 0
                for kf_pos, kf in enumerate(keyframes):
                    resized = _resize_max_side(kf["bgr"], max_side=MAX_RAW_SIDE)
                    analysis = pose_analyzer.analyze(
                        image_bgr=resized,
                        taxonomy=taxonomy,
                        scene_class=preliminary_scene,
                        rng=rng,
                        subject_group_override=subject_group_override,
                    )
                    if require_person and not analysis["has_person"]:
                        skipped_no_person_frames += 1
                        continue

                    frame_id = f"{source_image_id}_f{kf_pos:03d}"
                    staged_frames.append(
                        {
                            "frame_id": frame_id,
                            "source_image_id": source_image_id,
                            "media_type": "video",
                            "origin_file": media_path.name,
                            "folder_scene": folder_scene,
                            "dhash": int(kf["dhash"]),
                            "sharpness": float(kf["sharpness"]),
                            "bgr": resized,
                            "analysis": analysis,
                        }
                    )
                    kept_for_video += 1

                if kept_for_video > 0:
                    ingested_videos += 1
            else:
                bgr = cv2.imread(str(media_path))
                if bgr is None or min(bgr.shape[:2]) < 64:
                    continue
                sharpness = compute_laplacian_sharpness(bgr)
                if sharpness < min_sharpness * 0.5:
                    continue
                resized = _resize_max_side(bgr, max_side=MAX_RAW_SIDE)
                analysis = pose_analyzer.analyze(
                    image_bgr=resized,
                    taxonomy=taxonomy,
                    scene_class=preliminary_scene,
                    rng=rng,
                    subject_group_override=subject_group_override,
                )
                if require_person and not analysis["has_person"]:
                    skipped_no_person_frames += 1
                    continue

                ingested_images += 1
                staged_frames.append(
                    {
                        "frame_id": source_image_id,
                        "source_image_id": source_image_id,
                        "media_type": "image",
                        "origin_file": media_path.name,
                        "folder_scene": folder_scene,
                        "dhash": compute_dhash_bgr(resized),
                        "sharpness": round(sharpness, 2),
                        "bgr": resized,
                        "analysis": analysis,
                    }
                )

        if not staged_frames:
            LOGGER.info(
                "0 frames retained after filtering (skipped_no_person_frames=%d).",
                skipped_no_person_frames,
            )
            return {
                "ingested_videos": 0,
                "ingested_images": 0,
                "extracted_frames": 0,
                "skipped_no_person_frames": skipped_no_person_frames,
                "synthesized_samples": 0,
                "zero_group_leakage": True,
            }

        # Assign splits strictly at `source_image_id` (video/file) level BEFORE view synthesis!
        new_source_ids = [item["source_image_id"] for item in staged_frames]
        source_to_split = assign_leak_free_splits_for_sources(
            new_source_ids=new_source_ids,
            existing_splits=existing_splits,
            seed=seed,
        )
        ingested_source_set = set(source_to_split.keys())

        # Inpaint foreground person, classify scene, and write raw_images + aesthetic inverse-warped views.
        new_raw_records: list[dict[str, Any]] = []
        new_manifest_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

        for item in staged_frames:
            bgr = item["bgr"]
            analysis = item["analysis"]
            rh, rw = bgr.shape[:2]
            frame_id = str(item["frame_id"])
            source_image_id = str(item["source_image_id"])
            split_name = source_to_split[source_image_id]
            rel_path = f"raw_images/{frame_id}.jpg"
            cv2.imwrite(str(data_dir / rel_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY])

            has_person = bool(analysis["has_person"])
            if has_person and analysis["bboxes_xyxy"]:
                clean_bgr = inpaint_persons(bgr, analysis["bboxes_xyxy"])
                is_inpainted = True
            else:
                clean_bgr = bgr
                is_inpainted = False

            scene_class = (
                scene_override
                or item["folder_scene"]
                or scene_classifier.predict_scene(clean_bgr)
            )
            scene_index = int(taxonomy.scene_to_index[scene_class])

            subject_group = str(analysis["subject_group"])
            subject_group_code = int(taxonomy.subject_groups[subject_group])
            anchor0 = analysis["anchor"]
            detected_scale = str(analysis["shot_scale"])

            new_raw_records.append(
                {
                    "source_image_id": source_image_id,
                    "frame_id": frame_id,
                    "source_dataset": "user_local",
                    "media_type": item["media_type"],
                    "origin_file": item["origin_file"],
                    "rel_path": rel_path,
                    "scene_class": scene_class,
                    "scene_index": scene_index,
                    "sha1": hashlib.sha1(bgr.tobytes()).hexdigest(),
                    "dhash": format_dhash_hex(int(item["dhash"])),
                    "sharpness": float(item["sharpness"]),
                    "width": int(rw),
                    "height": int(rh),
                    "person_bboxes_xyxy": analysis["bboxes_xyxy"],
                    "coco_categories": [],
                    "curated_aesthetic_person": has_person,
                }
            )

            split_sample_dir = data_dir / "samples" / split_name
            split_sample_dir.mkdir(parents=True, exist_ok=True)

            if has_person:
                # TRUE CURATED AESTHETIC INVERSE-WARPING (`I_gold` = real photographer/KOL composition):
                # Preserve the human's pose and golden anchor across ALL views, and set regression targets
                # strictly as the exact mathematical inverse returning from amateur errors back to `I_gold`.
                pose_gold_multi_hot = list(analysis["pose_multi_hot"])
                pose_gold_primary_idx = int(analysis["primary_pose_index"])

                for view_idx in range(views_per_frame):
                    pitch_deg, roll_deg, zoom_ratio, center_xy = sample_aesthetic_inverse_view_params(
                        anchor_gold=anchor0,
                        view_idx=view_idx,
                        rng=rng,
                    )
                    sample_bgr, raw_anchor = warp_and_crop_view(
                        image_bgr=clean_bgr,
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                        zoom_ratio=zoom_ratio,
                        center_xy=center_xy,
                        anchor_norm=anchor0,
                        dst_size=OUTPUT_IMAGE_SIZE,
                    )
                    acx, acy, ah = clamp_anchor_target(raw_anchor)

                    shot_scale = infer_curated_shot_scale(
                        warped_anchor_h=float(raw_anchor[2]),
                        detected_scale=detected_scale,
                        subject_group=subject_group,
                        view_idx=view_idx,
                    )
                    shot_scale_index = int(taxonomy.shot_scales[shot_scale]["index"])
                    shot_scale_hint = _hint_from_zoom_ratio(zoom_ratio)

                    applied_pitch = round(float(pitch_deg), 4)
                    applied_roll = round(float(roll_deg), 4)
                    applied_zoom = round(float(zoom_ratio), 4)

                    delta_pitch_deg = round(0.0 - applied_pitch, 4) + 0.0
                    delta_roll_deg = round(0.0 - applied_roll, 4) + 0.0
                    delta_zoom_log2 = round(-math.log2(applied_zoom), 4) + 0.0

                    filter_index = assign_filter_index(sample_bgr, scene_class, shot_scale, rng)
                    telemetry = build_telemetry(
                        pitch_deg=applied_pitch,
                        roll_deg=applied_roll,
                        zoom_ratio=applied_zoom,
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

                    sample_id = f"{frame_id}_v{view_idx}"
                    image_rel_path = f"samples/{split_name}/{sample_id}.jpg"
                    cv2.imwrite(
                        str(data_dir / image_rel_path),
                        sample_bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
                    )
                    new_manifest_rows[split_name].append(
                        {
                            "sample_id": sample_id,
                            "source_image_id": source_image_id,
                            "source_dataset": "user_local",
                            "split": split_name,
                            "image_rel_path": image_rel_path,
                            "scene_index": scene_index,
                            "scene_class": scene_class,
                            "shot_scale_index": shot_scale_index,
                            "shot_scale": shot_scale,
                            "subject_group_code": subject_group_code,
                            "subject_group": subject_group,
                            "pose_multi_hot": list(pose_gold_multi_hot),
                            "primary_pose_index": pose_gold_primary_idx,
                            "filter_index": filter_index,
                            "telemetry": telemetry,
                            "camera_reg_target": camera_reg_target,
                            "is_inpainted": is_inpainted,
                            "is_curated_aesthetic": True,
                            "applied_pitch_deg": applied_pitch,
                            "applied_roll_deg": applied_roll,
                            "applied_zoom_ratio": applied_zoom,
                        }
                    )
            else:
                # Fallback for pure background scenes without a human model (when `--no-require-person`).
                view_scales = (
                    ["FULL_BODY", "FULL_BODY", "HALF_BODY"]
                    if subject_group == "CREW"
                    else ["FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP"]
                )
                for view_idx in range(views_per_frame):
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

                    sample_id = f"{frame_id}_v{view_idx}"
                    image_rel_path = f"samples/{split_name}/{sample_id}.jpg"
                    cv2.imwrite(
                        str(data_dir / image_rel_path),
                        sample_bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
                    )
                    new_manifest_rows[split_name].append(
                        {
                            "sample_id": sample_id,
                            "source_image_id": source_image_id,
                            "source_dataset": "user_local",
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
                            "is_curated_aesthetic": False,
                            "applied_pitch_deg": round(pitch_deg, 4),
                            "applied_roll_deg": round(roll_deg, 4),
                            "applied_zoom_ratio": round(zoom_ratio, 4),
                        }
                    )

        # Merge raw_index.jsonl, splits.json, and manifests/{train,val,test}.jsonl idempotently.
        kept_raw = [
            r for r in existing_raw if str(r.get("source_image_id")) not in ingested_source_set
        ]
        with raw_index_path.open("w", encoding="utf-8") as handle:
            for rec in kept_raw + new_raw_records:
                handle.write(json.dumps(rec) + "\n")

        updated_splits: dict[str, list[str]] = {}
        for split_name in ("train", "val", "test"):
            prior_ids = [
                str(sid)
                for sid in existing_splits.get(split_name, [])
                if str(sid) not in ingested_source_set
            ]
            added_ids = sorted(
                sid for sid, sp in source_to_split.items() if sp == split_name
            )
            updated_splits[split_name] = prior_ids + added_ids
        splits_path.write_text(json.dumps(updated_splits, indent=2) + "\n", encoding="utf-8")

        all_split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for split_name in ("train", "val", "test"):
            manifest_path = manifests_dir / f"{split_name}.jsonl"
            prior_rows = (
                [
                    json.loads(line)
                    for line in manifest_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                    and str(json.loads(line).get("source_image_id")) not in ingested_source_set
                ]
                if manifest_path.is_file()
                else []
            )
            combined = prior_rows + new_manifest_rows[split_name]
            with manifest_path.open("w", encoding="utf-8") as mf:
                for row in combined:
                    mf.write(json.dumps(row) + "\n")
            all_split_rows[split_name] = combined

        assert_no_group_leakage(
            all_split_rows["train"],
            all_split_rows["val"],
            all_split_rows["test"],
        )

        total_new_samples = sum(len(v) for v in new_manifest_rows.values())
        scene_dist = dict(Counter(r["scene_class"] for r in new_raw_records))
        LOGGER.info(
            "Ingested %d videos + %d images (%d sharp keyframes, skipped_no_person=%d -> %d samples across %s) | scenes=%s | zero_leakage=True",
            ingested_videos,
            ingested_images,
            len(staged_frames),
            skipped_no_person_frames,
            total_new_samples,
            {k: len(v) for k, v in new_manifest_rows.items()},
            scene_dist,
        )
        return {
            "ingested_videos": ingested_videos,
            "ingested_images": ingested_images,
            "unique_user_sources": len(ingested_source_set),
            "extracted_frames": len(staged_frames),
            "skipped_no_person_frames": skipped_no_person_frames,
            "synthesized_samples": total_new_samples,
            "split_sample_counts": {k: len(v) for k, v in new_manifest_rows.items()},
            "source_to_split": source_to_split,
            "scene_counts": scene_dist,
            "zero_group_leakage": True,
        }
    finally:
        pose_analyzer.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_USER_MEDIA_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR / BEST_CHECKPOINT_FILENAME,
    )
    parser.add_argument("--pose-task-path", type=Path, default=DEFAULT_POSE_TASK_PATH)
    parser.add_argument("--scene", type=str, default=None, help="Optional scene_class override")
    parser.add_argument(
        "--subject-group",
        type=str,
        default=None,
        choices=("HER", "HIM", "DUO", "CREW"),
        help="Optional subject_group override",
    )
    parser.add_argument("--interval-sec", type=float, default=0.75)
    parser.add_argument("--min-sharpness", type=float, default=50.0)
    parser.add_argument("--min-dhash-hamming", type=int, default=6)
    parser.add_argument("--max-frames-per-video", type=int, default=24)
    parser.add_argument("--views-per-frame", type=int, default=3)
    parser.add_argument(
        "--require-person",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip frames without a detected human subject (recommended for curated check-in shots).",
    )
    parser.add_argument("--mediapipe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--scene-model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    ingest_local_media(
        input_dir=args.input_dir,
        data_dir=args.data_dir,
        taxonomy_path=args.taxonomy_path,
        checkpoint_path=args.checkpoint,
        pose_task_path=args.pose_task_path,
        scene_override=args.scene,
        subject_group_override=args.subject_group,
        interval_sec=args.interval_sec,
        min_sharpness=args.min_sharpness,
        min_dhash_hamming=args.min_dhash_hamming,
        max_frames_per_video=args.max_frames_per_video,
        views_per_frame=args.views_per_frame,
        require_person=args.require_person,
        enable_mediapipe=args.mediapipe,
        enable_scene_model=args.scene_model,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
