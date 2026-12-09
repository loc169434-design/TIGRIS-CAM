"""Step 09: Anti-leakage 14-Class Canonical Reference-Object Metric Ruler & Horizon dataset builder (`v11`).

Implements Canonical Object Metric Calibration ("Thước đo vật chuẩn ngoài đời thực"):
- Recognizes 14 everyday reference objects with known real-world physical dimensions in meters
  (utility pole base width 0.25m, streetlamp post 0.16m, doorway 2.10m, window 1.25m, stair riser
  0.165m, balcony railing 1.05m, low ledge 0.45m, scooter 1.12m, bicycle 1.00m, car 1.48m, standard
  chair/bench 0.82m, low sidewalk stool 0.36m, cafe/work table 0.73m, crosswalk stripe 0.45m).
- Checks frame-edge clipping so top-clipped poles use horizontal base width while unclipped doors,
  chairs, scooters, railings, and stair risers use vertical physical spans.
- Preserves 100% of `splits_v10.json` zero-leakage dHash clusters and NEVER alters `is_real_human_gt`
  ground-truth human bounding boxes across `train`, `val`, or `test`.
- Fits the Reference+Horizon+Depth calibration regressor STRICTLY on `train` real-human standing
  examples (`Strict Featurization Ordering`) to refine empty-scene (`is_real_human_gt=False`) scale
  and physical camera distance `Z_meters`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from common.timing import ElapsedLogger
from data_synth.core import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATA_DIR,
    OUTPUT_IMAGE_SIZE,
    clamp_anchor_target,
    compute_homography_matrix,
)
from train.dataset import assert_no_group_leakage, load_manifest

LOGGER = ElapsedLogger("tigris.data_synth.v11")

REF_ANCHOR_CLASSES: tuple[str, ...] = (
    "concrete_utility_pole",   # 0: width ~ 0.25m (unclipped horizontal trunk near base)
    "street_lamp_post",        # 1: width ~ 0.16m (thin metal streetlamp / sign post)
    "doorway_entrance",        # 2: height ~ 2.10m (ground-floor doorway lintel-to-threshold)
    "ground_window_shutter",   # 3: height ~ 1.25m (ground-floor shutter / window frame)
    "stair_riser_flight",      # 4: riser pitch ~ 0.165m (10 risers = 1.65m human)
    "balcony_railing_ledge",   # 5: height ~ 1.05m (balcony / waterfront / rooftop railing)
    "low_wall_curb_bench",     # 6: height ~ 0.45m (low masonry seating wall / planter ledge)
    "scooter_motorbike",       # 7: height ~ 1.12m (Vespa / motorbike, saddle ~ 0.77m)
    "bicycle_frame",           # 8: height ~ 1.00m (vintage / street bicycle)
    "car_vehicle",             # 9: height ~ 1.48m (parked sedan / compact SUV)
    "standard_chair_bench",    # 10: height ~ 0.82m (cafe backrest chair / park wooden bench)
    "low_sidewalk_stool",      # 11: height ~ 0.36m (Vietnamese plastic/wooden low sidewalk stool)
    "cafe_work_table",         # 12: height ~ 0.73m (cafe table / desk, or cup 0.13m / laptop 0.32m)
    "crosswalk_stripe_band",   # 13: projected band ~ 0.45m (street zebra crosswalk)
)
REF_CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(REF_ANCHOR_CLASSES)}

HUMAN_HEIGHT_METERS_BY_GROUP: dict[int, float] = {
    0: 1.63,  # HER
    1: 1.72,  # HIM
    2: 1.69,  # DUO
    3: 1.70,  # CREW
}
PORTRAIT_VIEWPORT_ASPECT = 0.68  # Physical W_fov / H_fov on standard portrait smartphone preview
DEFAULT_VERTICAL_FOCAL_NORM = 1.04  # ~50 deg vertical FOV on 1x smartphone lens


def project_box_through_homography(
    box_norm: list[float],
    src_w: int,
    src_h: int,
    dst_size: int,
    homography_3x3: np.ndarray,
) -> tuple[float, float, float, float] | None:
    """Project normalized `[x1, y1, x2, y2]` through `homography_3x3` into post-warp `[0, 1]`."""
    x1, y1, x2, y2 = [float(v) for v in box_norm]
    corners = np.array(
        [
            [x1 * src_w, y1 * src_h],
            [x2 * src_w, y1 * src_h],
            [x2 * src_w, y2 * src_h],
            [x1 * src_w, y2 * src_h],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, homography_3x3.astype(np.float64)).reshape(-1, 2)
    denom = max(1.0, float(dst_size))
    wx1 = float(np.min(warped[:, 0]) / denom)
    wy1 = float(np.min(warped[:, 1]) / denom)
    wx2 = float(np.max(warped[:, 0]) / denom)
    wy2 = float(np.max(warped[:, 1]) / denom)

    cx1 = max(0.0, min(1.0, wx1))
    cy1 = max(0.0, min(1.0, wy1))
    cx2 = max(0.0, min(1.0, wx2))
    cy2 = max(0.0, min(1.0, wy2))
    if (cx2 - cx1) < 0.025 or (cy2 - cy1) < 0.025:
        return None
    return cx1, cy1, cx2, cy2


def scan_architectural_reference_rulers_224(
    bgr224: np.ndarray,
    scene_class: str,
    human_height_m: float,
    person_mask_box: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Pure geometric scanner matching Android `ArchitecturalReferenceScanner` on `224x224` frames.

    Masks out `person_mask_box` if provided so real human silhouettes NEVER leak into architectural
    reference measurements.
    """
    h, w = bgr224.shape[:2]
    rgb = cv2.cvtColor(bgr224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)

    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, 1:-1] = np.abs(luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = np.abs(luma[2:, :] - luma[:-2, :])

    if person_mask_box is not None:
        px1 = int(max(0, math.floor((person_mask_box[0] - 0.03) * w)))
        py1 = int(max(0, math.floor((person_mask_box[1] - 0.02) * h)))
        px2 = int(min(w, math.ceil((person_mask_box[2] + 0.03) * w)))
        py2 = int(min(h, math.ceil((person_mask_box[3] + 0.02) * h)))
        gx[py1:py2, px1:px2] = 0.0
        gy[py1:py2, px1:px2] = 0.0

    # Estimate lower ground boundary y_ground
    r0, r1 = int(h * 0.68), int(h * 0.95)
    c0, c1 = int(w * 0.14), int(w * 0.86)
    horiz_band = np.maximum(0.0, gy[r0:r1, c0:c1] - 0.45 * gx[r0:r1, c0:c1]).mean(axis=1)
    best_ground_row = r0 + int(np.argmax(horiz_band)) if len(horiz_band) > 0 else int(h * 0.88)
    ground_y = float(np.clip(best_ground_row / float(h), 0.72, 0.95))

    rulers: list[dict[str, Any]] = []

    # 1. Stair riser pitch ruler (`stair_riser_flight`, S_real = 0.165m per step)
    s_y0, s_y1 = int(h * 0.36), int(h * 0.93)
    s_x0, s_x1 = int(w * 0.20), int(w * 0.80)
    row_h_energy = np.maximum(0.0, gy[s_y0:s_y1, s_x0:s_x1] - 0.65 * gx[s_y0:s_y1, s_x0:s_x1]).mean(axis=1)
    row_v_energy = gx[s_y0:s_y1, s_x0:s_x1].mean(axis=1)
    if float(row_h_energy.mean()) > float(row_v_energy.mean()) * 0.72:
        peak_rows: list[int] = []
        min_gap = max(4, int(h * 0.022))
        thresh = max(0.026, float(np.percentile(row_h_energy, 70.0)))
        for idx in range(2, len(row_h_energy) - 2):
            v = float(row_h_energy[idx])
            if (
                v >= thresh
                and v >= float(row_h_energy[idx - 1])
                and v >= float(row_h_energy[idx + 1])
                and (not peak_rows or (idx - peak_rows[-1]) >= min_gap)
            ):
                peak_rows.append(s_y0 + idx)
        if len(peak_rows) >= 5:
            gaps = np.diff(np.asarray(peak_rows, dtype=np.float32)) / float(h)
            valid_gaps = gaps[(gaps >= 0.020) & (gaps <= 0.105)]
            if len(valid_gaps) >= 4:
                gap_cv = float(np.std(valid_gaps) / max(1e-4, float(np.mean(valid_gaps))))
                if gap_cv <= 0.42 or scene_class == "stairs_steps":
                    # Perspective: foreground steps near bottom are slightly wider than upper steps
                    lower_gaps = valid_gaps[-min(4, len(valid_gaps)) :]
                    riser_dy = float(np.median(lower_gaps))
                    foot_step_y = float(np.clip(peak_rows[-1] / float(h), 0.68, 0.94))
                    implied_h = float(np.clip(riser_dy * (human_height_m / 0.165), 0.18, 0.92))
                    conf = 0.84 if scene_class == "stairs_steps" else 0.62
                    rulers.append(
                        {
                            "ref_class": "stair_riser_flight",
                            "confidence": conf,
                            "cx": 0.50,
                            "foot_y": foot_step_y,
                            "obs_size": riser_dy,
                            "implied_human_h": implied_h,
                        }
                    )

    # 2. Vertical Pole / Streetlamp horizontal trunk width ruler (`0.25m` concrete pole / `0.16m` post)
    y0, y1 = int(h * 0.10), int(h * 0.93)
    x0, x1 = int(w * 0.06), int(w * 0.94)
    active_v = (gx[y0:y1, :] >= 0.075) & (gx[y0:y1, :] > gy[y0:y1, :] * 1.35)
    col_str = np.maximum(0.0, gx[y0:y1, :] - 0.65 * gy[y0:y1, :]).mean(axis=0)
    col_cont = active_v.mean(axis=0)
    low_cont = active_v[(y1 - y0) // 2 :, :].mean(axis=0)

    wide_half = max(3, int(w * 0.025))
    band_scores = np.zeros(w, dtype=np.float32)
    for x in range(x0 + wide_half, x1 - wide_half):
        eff_c = max(float(col_cont[x - wide_half : x + wide_half + 1].max()), float(low_cont[x - wide_half : x + wide_half + 1].max()) * 0.92)
        band_scores[x] = float(col_str[x - wide_half : x + wide_half + 1].mean()) * 4.4 * (0.38 + 0.62 * eff_c)
    bg_mean = float(band_scores[x0 + wide_half : x1 - wide_half].mean()) if (x1 - x0) > 2 * wide_half else 0.0

    best_px = -1
    best_prom = 0.0
    for x in range(x0 + wide_half, x1 - wide_half):
        prom = float(band_scores[x] - 0.78 * bg_mean)
        if (
            prom > best_prom
            and float(col_cont[x - wide_half : x + wide_half + 1].max()) >= 0.33
            and float(low_cont[x - wide_half : x + wide_half + 1].max()) >= 0.26
        ):
            best_prom = prom
            best_px = x

    pole_score = float(np.clip(best_prom * 2.15, 0.0, 1.0))
    if best_px >= 0 and pole_score >= 0.40:
        max_scan = max(4, int(w * 0.075))
        m0, m1 = int(h * 0.52), int(h * 0.80)
        left_slice = gx[m0:m1, max(2, best_px - max_scan) : best_px + 1].sum(axis=0)
        right_slice = gx[m0:m1, best_px : min(w - 2, best_px + max_scan + 1)].sum(axis=0)
        lx = max(2, best_px - max_scan) + int(np.argmax(left_slice))
        rx = best_px + int(np.argmax(right_slice))
        span_px = rx - lx
        # Verify paired opposite-side edges and neutral/dark trunk chroma (exclude wide tree canopies/walls)
        if 3 <= span_px <= int(w * 0.105):
            pole_w_norm = float(span_px) / float(w)
            trunk_chroma = float(chroma[m0:m1, lx : rx + 1].mean()) if rx >= lx else 0.25
            if trunk_chroma <= 0.26 or scene_class == "tree_pole_pillar":
                is_thin_lamp = pole_w_norm <= 0.036
                ref_cls = "street_lamp_post" if is_thin_lamp else "concrete_utility_pole"
                real_w_m = 0.16 if is_thin_lamp else 0.25
                implied_h = float(
                    np.clip(
                        pole_w_norm * PORTRAIT_VIEWPORT_ASPECT * (human_height_m / real_w_m),
                        0.18,
                        0.90,
                    )
                )
                rulers.append(
                    {
                        "ref_class": ref_cls,
                        "confidence": float(np.clip(pole_score, 0.45, 0.88)),
                        "cx": float(best_px) / float(w),
                        "foot_y": ground_y,
                        "obs_size": pole_w_norm,
                        "implied_human_h": implied_h,
                    }
                )

    # 3. Doorway (`2.10m`) & Ground-floor Window (`1.25m`) rectangular jamb + lintel scanner
    jamb_cols = [
        x
        for x in range(int(w * 0.10), int(w * 0.90))
        if float(col_cont[x]) >= 0.34 and float(col_str[x]) >= 0.042
    ]
    # Cluster nearby columns into distinct vertical jamb lines
    distinct_jambs: list[int] = []
    for x in jamb_cols:
        if not distinct_jambs or (x - distinct_jambs[-1]) >= max(8, int(w * 0.06)):
            distinct_jambs.append(x)
        elif float(col_str[x]) > float(col_str[distinct_jambs[-1]]):
            distinct_jambs[-1] = x

    best_frame: dict[str, Any] | None = None
    for i in range(len(distinct_jambs)):
        for j in range(i + 1, min(len(distinct_jambs), i + 5)):
            jx1, jx2 = distinct_jambs[i], distinct_jambs[j]
            fw_norm = float(jx2 - jx1) / float(w)
            if not (0.11 <= fw_norm <= 0.54):
                continue
            # Look for horizontal lintel connecting jx1..jx2 in upper/mid image (unclipped top > 0.05)
            lintel_y0, lintel_y1 = int(h * 0.06), int(h * 0.56)
            lintel_prof = gy[lintel_y0:lintel_y1, jx1:jx2].mean(axis=1)
            if len(lintel_prof) < 4:
                continue
            l_rel = int(np.argmax(lintel_prof))
            l_strength = float(lintel_prof[l_rel])
            if l_strength < 0.062:
                continue
            top_y = float(lintel_y0 + l_rel) / float(h)
            # Check bottom sill vs ground threshold
            sill_y0, sill_y1 = int(h * 0.54), int(h * 0.94)
            sill_prof = gy[sill_y0:sill_y1, jx1:jx2].mean(axis=1)
            s_rel = int(np.argmax(sill_prof)) if len(sill_prof) > 0 else (sill_y1 - sill_y0)
            bot_y = float(sill_y0 + s_rel) / float(h)
            fh_norm = bot_y - top_y
            if fh_norm < 0.16:
                continue
            aspect_hw = fh_norm / max(0.05, fw_norm * PORTRAIT_VIEWPORT_ASPECT)
            if bot_y >= ground_y - 0.07 and 1.55 <= aspect_hw <= 3.30:
                # Full doorway reaching ground threshold (~2.10m tall)
                cand = {
                    "ref_class": "doorway_entrance",
                    "confidence": float(np.clip(l_strength * 6.8, 0.46, 0.86)),
                    "cx": 0.5 * float(jx1 + jx2) / float(w),
                    "foot_y": bot_y,
                    "obs_size": fh_norm,
                    "implied_human_h": float(np.clip(fh_norm * (human_height_m / 2.10), 0.18, 0.92)),
                }
            elif bot_y < ground_y - 0.07 and 0.85 <= aspect_hw <= 2.35 and fh_norm <= 0.52:
                # Elevated ground-floor window / shutter (~1.25m tall, sill ~0.90m above ground)
                est_ground = float(np.clip(bot_y + fh_norm * (0.90 / 1.25), 0.64, 0.95))
                cand = {
                    "ref_class": "ground_window_shutter",
                    "confidence": float(np.clip(l_strength * 6.2, 0.44, 0.80)),
                    "cx": 0.5 * float(jx1 + jx2) / float(w),
                    "foot_y": est_ground,
                    "obs_size": fh_norm,
                    "implied_human_h": float(np.clip(fh_norm * (human_height_m / 1.25), 0.18, 0.90)),
                }
            else:
                continue
            if best_frame is None or cand["confidence"] > best_frame["confidence"]:
                best_frame = cand
    if best_frame is not None:
        rulers.append(best_frame)

    # 4. Horizontal Balcony Railing (`1.05m`) or Low Seating Wall/Curb (`0.45m`)
    rail_y0, rail_y1 = int(h * 0.38), int(h * 0.78)
    rail_x0, rail_x1 = int(w * 0.14), int(w * 0.86)
    horiz_rows = np.maximum(0.0, gy[rail_y0:rail_y1, rail_x0:rail_x1] - 0.60 * gx[rail_y0:rail_y1, rail_x0:rail_x1]).mean(axis=1)
    if len(horiz_rows) > 6:
        r_idx = int(np.argmax(horiz_rows))
        r_val = float(horiz_rows[r_idx])
        rail_row_abs = rail_y0 + r_idx
        rail_top_y = float(rail_row_abs) / float(h)
        rail_span_h = ground_y - rail_top_y
        # Require continuous horizontal rail across >= 52% of columns + vertical baluster texture below
        row_active_frac = float((gy[rail_row_abs, rail_x0:rail_x1] >= 0.075).mean())
        baluster_below = float(gx[min(h - 2, rail_row_abs + 2) : int(ground_y * h), rail_x0:rail_x1].mean()) if int(ground_y * h) > rail_row_abs + 4 else 0.0
        if r_val >= 0.082 and row_active_frac >= 0.50 and 0.11 <= rail_span_h <= 0.46:
            if (
                rail_span_h >= 0.22
                and (baluster_below >= 0.048 or scene_class in {"railing_balcony", "rooftop_skyline", "waterfront_beach"})
            ):
                rulers.append(
                    {
                        "ref_class": "balcony_railing_ledge",
                        "confidence": 0.82 if scene_class in {"railing_balcony", "rooftop_skyline"} else 0.56,
                        "cx": 0.50,
                        "foot_y": ground_y,
                        "obs_size": rail_span_h,
                        "implied_human_h": float(np.clip(rail_span_h * (human_height_m / 1.05), 0.20, 0.92)),
                    }
                )
            elif 0.11 <= rail_span_h < 0.22 and scene_class in {"ledge_bench", "park_foliage", "garden_flowers"}:
                rulers.append(
                    {
                        "ref_class": "low_wall_curb_bench",
                        "confidence": 0.70,
                        "cx": 0.50,
                        "foot_y": ground_y,
                        "obs_size": rail_span_h,
                        "implied_human_h": float(np.clip(rail_span_h * (human_height_m / 0.45), 0.20, 0.90)),
                    }
                )

    # 5. Street Zebra Crosswalk stripes (`crosswalk_stripe_band`)
    cw_y0, cw_y1 = int(h * 0.66), int(h * 0.93)
    cw_luma = luma[cw_y0:cw_y1, int(w * 0.16) : int(w * 0.84)]
    cw_chroma = chroma[cw_y0:cw_y1, int(w * 0.16) : int(w * 0.84)]
    if float(cw_chroma.mean()) <= 0.095 and float(np.percentile(cw_chroma, 85.0)) <= 0.15:
        bright_ratio = float((cw_luma >= 0.64).mean())
        dark_ratio = float((cw_luma <= 0.38).mean())
        row_trans = np.sum(np.abs(np.diff((cw_luma >= 0.55).astype(np.int8), axis=1)) > 0, axis=1)
        zebra_row_frac = float((row_trans >= 6).mean())
        if bright_ratio >= 0.15 and dark_ratio >= 0.22 and zebra_row_frac >= 0.42:
            band_h = float(np.clip((cw_y1 - cw_y0) / float(h) * 0.36, 0.05, 0.22))
            rulers.append(
                {
                    "ref_class": "crosswalk_stripe_band",
                    "confidence": 0.84 if scene_class == "crosswalk_intersection" else 0.60,
                    "cx": 0.50,
                    "foot_y": float(np.clip(0.5 * (cw_y0 + cw_y1) / float(h), 0.70, 0.92)),
                    "obs_size": band_h,
                    "implied_human_h": float(np.clip(band_h * (human_height_m / 0.45), 0.20, 0.86)),
                }
            )

    return rulers


def extract_object_box_reference_rulers(
    projected_objects: list[dict[str, Any]],
    human_height_m: float,
) -> list[dict[str, Any]]:
    """Convert unclipped FasterRCNN / MediaPipe object boxes into canonical metric human-height rulers."""
    rulers: list[dict[str, Any]] = []
    for obj in projected_objects:
        cat = str(obj["category"])
        sc = float(obj["score"])
        x1, y1, x2, y2 = [float(v) for v in obj["box_norm"]]
        bw = x2 - x1
        bh = y2 - y1
        cx = 0.5 * (x1 + x2)
        top_unclipped = y1 > 0.025
        bot_unclipped = y2 < 0.975
        horiz_unclipped = x1 > 0.025 and x2 < 0.975

        if cat == "motorcycle" and sc >= 0.34 and bw * bh >= 0.020:
            if top_unclipped and bot_unclipped:
                # Adjust for close-angle front-wheel foreshortening when bottom approaches frame edge
                eff_h = bh * 0.84 if (y2 >= 0.92 and bh >= 0.44) else bh
                foot_y = (y1 + 0.82 * bh) if (y2 >= 0.92 and bh >= 0.44) else y2
                rulers.append(
                    {
                        "ref_class": "scooter_motorbike",
                        "confidence": min(0.95, sc),
                        "cx": cx,
                        "foot_y": float(np.clip(foot_y, 0.58, 0.96)),
                        "obs_size": eff_h,
                        "implied_human_h": float(np.clip(eff_h * (human_height_m / 1.12), 0.18, 0.93)),
                    }
                )
        elif cat == "bicycle" and sc >= 0.34 and top_unclipped and bot_unclipped:
            rulers.append(
                {
                    "ref_class": "bicycle_frame",
                    "confidence": min(0.92, sc),
                    "cx": cx,
                    "foot_y": float(np.clip(y2, 0.58, 0.96)),
                    "obs_size": bh,
                    "implied_human_h": float(np.clip(bh * (human_height_m / 1.00), 0.18, 0.93)),
                }
            )
        elif cat == "car" and sc >= 0.38 and top_unclipped and bot_unclipped and bw * bh >= 0.025:
            rulers.append(
                {
                    "ref_class": "car_vehicle",
                    "confidence": min(0.90, sc * 0.92),
                    "cx": cx,
                    "foot_y": float(np.clip(y2, 0.56, 0.96)),
                    "obs_size": bh,
                    "implied_human_h": float(np.clip(bh * (human_height_m / 1.48), 0.18, 0.93)),
                }
            )
        elif cat in {"chair", "bench", "couch"} and sc >= 0.34 and top_unclipped and bot_unclipped and bw < 0.85:
            # Distinguish compact Vietnamese low sidewalk stool (~0.36m) from standard chair/bench (~0.82m)
            is_low_stool = cat == "chair" and bh <= 0.19 and y2 >= 0.78 and (bh / max(0.03, bw)) <= 1.05
            if is_low_stool:
                rulers.append(
                    {
                        "ref_class": "low_sidewalk_stool",
                        "confidence": min(0.84, sc),
                        "cx": cx,
                        "foot_y": float(np.clip(y2, 0.62, 0.96)),
                        "obs_size": bh,
                        "implied_human_h": float(np.clip(bh * (human_height_m / 0.36), 0.22, 0.92)),
                    }
                )
            else:
                rulers.append(
                    {
                        "ref_class": "standard_chair_bench",
                        "confidence": min(0.92, sc),
                        "cx": cx,
                        "foot_y": float(np.clip(y2, 0.58, 0.96)),
                        "obs_size": bh,
                        "implied_human_h": float(np.clip(bh * (human_height_m / 0.82), 0.18, 0.93)),
                    }
                )
        elif cat == "dining table" and sc >= 0.34 and top_unclipped and bot_unclipped and bh >= 0.12:
            rulers.append(
                {
                    "ref_class": "cafe_work_table",
                    "confidence": min(0.86, sc * 0.90),
                    "cx": cx,
                    "foot_y": float(np.clip(y2, 0.60, 0.96)),
                    "obs_size": bh,
                    "implied_human_h": float(np.clip(bh * (human_height_m / 0.73), 0.20, 0.93)),
                }
            )
        elif cat in {"laptop", "book"} and sc >= 0.40 and horiz_unclipped:
            real_w = 0.32 if cat == "laptop" else 0.22
            implied_h = float(np.clip(bw * PORTRAIT_VIEWPORT_ASPECT * (human_height_m / real_w), 0.28, 0.93))
            rulers.append(
                {
                    "ref_class": "cafe_work_table",
                    "confidence": min(0.82, sc * 0.88),
                    "cx": cx,
                    "foot_y": float(np.clip(y2 + 0.22, 0.68, 0.97)),
                    "obs_size": bw,
                    "implied_human_h": implied_h,
                }
            )
        elif cat in {"cup", "wine glass", "bottle"} and sc >= 0.38 and top_unclipped and bot_unclipped:
            real_h = 0.22 if cat == "bottle" else 0.13
            implied_h = float(np.clip(bh * (human_height_m / real_h), 0.28, 0.93))
            rulers.append(
                {
                    "ref_class": "cafe_work_table",
                    "confidence": min(0.78, sc * 0.84),
                    "cx": cx,
                    "foot_y": float(np.clip(y2 + 0.24, 0.68, 0.97)),
                    "obs_size": bh,
                    "implied_human_h": implied_h,
                }
            )
    return rulers


def project_height_via_ground_horizon(
    ref_implied_h: float,
    ref_foot_y: float,
    target_foot_y: float,
    y_horizon: float,
) -> float:
    """Project metric human height from `ref_foot_y` to `target_foot_y` along the ground plane."""
    denom = max(0.07, ref_foot_y - y_horizon)
    numer = max(0.07, target_foot_y - y_horizon)
    ratio = float(np.clip(numer / denom, 0.48, 2.15))
    return float(np.clip(ref_implied_h * ratio, 0.16, 0.94))


def estimate_camera_distance_meters(
    body_h_norm: float,
    human_height_m: float,
    zoom_ratio: float = 1.0,
) -> float:
    """Estimate real physical distance `Z` (meters) from camera to subject given screen fraction `body_h_norm`."""
    eff_focal = DEFAULT_VERTICAL_FOCAL_NORM * max(0.55, float(zoom_ratio))
    z_m = (eff_focal * human_height_m) / max(0.14, float(body_h_norm))
    return float(np.clip(z_m, 1.0, 14.0))


def consensus_reference_summary(
    rulers: list[dict[str, Any]],
    target_foot_y: float,
    y_horizon: float,
    fallback_cx: float,
    fallback_body_h: float,
    human_height_m: float,
    zoom_ratio: float,
) -> tuple[list[int], list[float], float]:
    """Compute 14-class multi-hot vector and 6-D metric ruler target via weighted median consensus."""
    multi_hot = [0] * len(REF_ANCHOR_CLASSES)
    for r in rulers:
        if float(r["confidence"]) >= 0.42:
            idx = REF_CLASS_TO_INDEX.get(str(r["ref_class"]))
            if idx is not None:
                multi_hot[idx] = 1

    strong = sorted([r for r in rulers if float(r["confidence"]) >= 0.44], key=lambda x: float(x["confidence"]), reverse=True)
    if not strong:
        dist_m = estimate_camera_distance_meters(fallback_body_h, human_height_m, zoom_ratio)
        dist_norm = float(np.clip((dist_m - 1.0) / 13.0, 0.0, 1.0))
        y_hor_norm = float(np.clip((y_horizon + 0.15) / 1.00, 0.0, 1.0))
        target6 = [
            round(float(np.clip(fallback_cx, 0.05, 0.95)), 5),
            round(float(np.clip(target_foot_y, 0.50, 0.98)), 5),
            0.0,
            round(float(np.clip(fallback_body_h, 0.15, 0.95)), 5),
            round(y_hor_norm, 5),
            round(dist_norm, 5),
        ]
        return multi_hot, target6, 0.0

    primary = strong[0]
    projected_heights = [
        project_height_via_ground_horizon(
            ref_implied_h=float(r["implied_human_h"]),
            ref_foot_y=float(r["foot_y"]),
            target_foot_y=target_foot_y,
            y_horizon=y_horizon,
        )
        for r in strong[:5]
    ]
    consensus_target_h = float(np.median(np.asarray(projected_heights, dtype=np.float32)))
    # Back-compute consensus implied height at primary reference depth so ground-plane equation holds
    denom = max(0.07, target_foot_y - y_horizon)
    numer = max(0.07, float(primary["foot_y"]) - y_horizon)
    consensus_at_ref_h = float(np.clip(consensus_target_h * np.clip(numer / denom, 0.48, 2.15), 0.15, 0.95))

    dist_m = estimate_camera_distance_meters(consensus_target_h, human_height_m, zoom_ratio)
    dist_norm = float(np.clip((dist_m - 1.0) / 13.0, 0.0, 1.0))
    y_hor_norm = float(np.clip((y_horizon + 0.15) / 1.00, 0.0, 1.0))

    target6 = [
        round(float(np.clip(float(primary["cx"]), 0.05, 0.95)), 5),
        round(float(np.clip(float(primary["foot_y"]), 0.48, 0.98)), 5),
        round(float(np.clip(float(primary["obs_size"]), 0.015, 0.96)), 5),
        round(consensus_at_ref_h, 5),
        round(y_hor_norm, 5),
        round(dist_norm, 5),
    ]
    return multi_hot, target6, 1.0


def build_v11_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Enrich `manifests/{train,val,test}.jsonl` with 14-class Reference-Object Metric Rulers (zero leakage)."""
    manifests_dir = data_dir / "manifests"
    train_recs = load_manifest(manifests_dir / "train.jsonl")
    val_recs = load_manifest(manifests_dir / "val.jsonl")
    test_recs = load_manifest(manifests_dir / "test.jsonl")
    assert_no_group_leakage(train_recs, val_recs, test_recs)

    raw_index_path = data_dir / "raw_index.jsonl"
    cache_path = data_dir / "v10_vision_teacher_cache.json"
    raw_records = [json.loads(line) for line in raw_index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    teacher_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    if len(raw_records) != len(teacher_cache):
        raise RuntimeError(f"raw_index ({len(raw_records)}) != teacher_cache ({len(teacher_cache)})")

    meta_by_sid: dict[str, dict[str, Any]] = {
        str(r["source_image_id"]): m for r, m in zip(raw_records, teacher_cache)
    }

    def _extract_split_features(records: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        ref_counter: Counter[str] = Counter()
        with_ref_count = 0

        for idx, rec in enumerate(records):
            sid = str(rec["source_image_id"])
            meta = meta_by_sid[sid]
            src_w = int(meta["width"])
            src_h = int(meta["height"])
            pitch = float(rec.get("applied_pitch_deg", 0.0))
            roll = float(rec.get("applied_roll_deg", 0.0))
            zoom = float(rec.get("applied_zoom_ratio", 1.0))
            cx0, cy0, h0 = [float(v) for v in meta.get("real_anchor", [0.50, 0.54, 0.60])]
            sample_id = str(rec["sample_id"])
            if sample_id.endswith("_v0"):
                center_xy = (float(np.clip(0.50 + 0.35 * (cx0 - 0.50), 0.24, 0.76)), 0.48)
            elif sample_id.endswith("_v2"):
                center_xy = (
                    float(np.clip(cx0, 0.18, 0.82)),
                    float(np.clip(max(0.02, cy0 - 0.5 * h0) + 0.34 * h0, 0.16, 0.78)),
                )
            else:
                center_xy = (float(np.clip(cx0, 0.20, 0.80)), float(np.clip(cy0, 0.22, 0.78)))

            homography = compute_homography_matrix(
                src_w=src_w,
                src_h=src_h,
                dst_size=OUTPUT_IMAGE_SIZE,
                pitch_deg=pitch,
                roll_deg=roll,
                zoom_ratio=zoom,
                center_xy=center_xy,
            )

            # Project source horizon & FasterRCNN object boxes through exact sample homography
            hor_pt = np.array([[[0.5 * src_w, float(meta["y_horizon"]) * src_h]]], dtype=np.float32)
            warped_hor = cv2.perspectiveTransform(hor_pt, homography.astype(np.float64)).reshape(2)
            y_horizon = float(np.clip(warped_hor[1] / float(OUTPUT_IMAGE_SIZE), -0.10, 0.78))

            proj_objs: list[dict[str, Any]] = []
            for obj in meta["objects"]:
                pbox = project_box_through_homography(
                    obj["box_norm"],
                    src_w=src_w,
                    src_h=src_h,
                    dst_size=OUTPUT_IMAGE_SIZE,
                    homography_3x3=homography,
                )
                if pbox is not None:
                    proj_objs.append({"category": obj["category"], "score": obj["score"], "box_norm": list(pbox)})

            img_path = data_dir / str(rec["image_rel_path"])
            bgr224 = cv2.imread(str(img_path))
            if bgr224 is None:
                bgr224 = np.full((224, 224, 3), 128, dtype=np.uint8)

            group_code = int(rec.get("subject_group_code", 0))
            human_h_m = HUMAN_HEIGHT_METERS_BY_GROUP.get(group_code, 1.65)

            cx_t, cy_t, h_t = [float(v) for v in rec["camera_reg_target"][3:6]]
            foot_y_t = float(rec.get("foot_y_target", min(0.98, cy_t + 0.5 * h_t)))

            # Mask real human region before architectural edge scanning to guarantee ZERO human silhouette leakage!
            person_mask: tuple[float, float, float, float] | None = None
            if rec.get("is_real_human_gt"):
                half_w = 0.22 if group_code <= 1 else 0.34
                person_mask = (
                    max(0.0, cx_t - half_w),
                    max(0.0, cy_t - 0.52 * h_t),
                    min(1.0, cx_t + half_w),
                    min(1.0, cy_t + 0.52 * h_t),
                )

            obj_rulers = extract_object_box_reference_rulers(proj_objs, human_h_m)
            arch_rulers = scan_architectural_reference_rulers_224(
                bgr224,
                scene_class=str(rec["scene_class"]),
                human_height_m=human_h_m,
                person_mask_box=person_mask,
            )
            all_rulers = obj_rulers + arch_rulers
            multi_hot, target6, has_ref = consensus_reference_summary(
                rulers=all_rulers,
                target_foot_y=foot_y_t,
                y_horizon=y_horizon,
                fallback_cx=cx_t,
                fallback_body_h=h_t,
                human_height_m=human_h_m,
                zoom_ratio=zoom,
            )
            if has_ref > 0.5:
                with_ref_count += 1
                for ci, flag in enumerate(multi_hot):
                    if flag:
                        ref_counter[REF_ANCHOR_CLASSES[ci]] += 1

            rec_copy = dict(rec)
            rec_copy["ref_anchor_multi_hot"] = multi_hot
            rec_copy["metric_ref_target"] = target6
            rec_copy["has_metric_ref"] = has_ref
            rec_copy["y_horizon_target"] = round(y_horizon, 5)
            enriched.append(rec_copy)

        LOGGER.info(
            "Split %s: %d/%d samples (%.1f%%) have canonical reference rulers | top=%s",
            split_name,
            with_ref_count,
            len(records),
            100.0 * with_ref_count / max(1, len(records)),
            dict(ref_counter.most_common(6)),
        )
        return enriched

    train_enriched = _extract_split_features(train_recs, "train")
    val_enriched = _extract_split_features(val_recs, "val")
    test_enriched = _extract_split_features(test_recs, "test")

    # Fit Reference-Ruler + Horizon + Depth calibration teacher STRICTLY on `train` real-human standing GT
    # WITH canonical reference rulers (`has_metric_ref > 0.5`), NEVER leaking ground-truth `old_h` into features!
    def _calib_feat(r: dict[str, Any]) -> np.ndarray:
        sid = str(r["source_image_id"])
        d16 = np.asarray(meta_by_sid[sid]["depth_16x16"], dtype=np.float32)
        cx = float(r["camera_reg_target"][3])
        foot_y = float(r.get("foot_y_target", r["camera_reg_target"][4] + 0.5 * r["camera_reg_target"][5]))
        gx_i = int(np.clip(cx * 15.0, 0, 15))
        gy_i = int(np.clip(foot_y * 15.0, 0, 15))
        d_at_foot = float(d16[gy_i, gx_i])
        d_fg_bg = float(d16[12:, :].mean() - d16[:5, :].mean())

        y_hor = float(r["y_horizon_target"])
        ref_t = r["metric_ref_target"]
        ref_proj_h = project_height_via_ground_horizon(
            ref_implied_h=float(ref_t[3]),
            ref_foot_y=float(ref_t[1]),
            target_foot_y=foot_y,
            y_horizon=y_hor,
        )
        zoom = float(r.get("applied_zoom_ratio", 1.0))
        return np.array(
            [
                foot_y,
                max(0.04, foot_y - y_hor),
                d_at_foot * zoom,
                d_fg_bg,
                ref_proj_h,
                float(ref_t[2]),
                math.log2(max(0.5, zoom)),
                float(r.get("subject_group_code", 0)) / 3.0,
            ],
            dtype=np.float32,
        )

    x_tr, y_tr = [], []
    for r in train_enriched:
        if r.get("is_real_human_gt") and int(r["shot_scale_index"]) == 0 and float(r["has_metric_ref"]) > 0.5:
            h_gt = float(r["camera_reg_target"][5])
            if 0.16 <= h_gt <= 0.94:
                x_tr.append(_calib_feat(r))
                y_tr.append(h_gt)

    calib_reg = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=4,
        max_iter=150,
        learning_rate=0.06,
        min_samples_leaf=24,
        l2_regularization=2.5,
        monotonic_cst=[1, 1, 1, 0, 1, 0, 1, 0],
        random_state=202611,
    )
    calib_reg.fit(np.stack(x_tr, axis=0), np.asarray(y_tr, dtype=np.float32))

    # Validate teacher on `val` real-human standing GT with reference rulers (never used in fit!)
    x_va, y_va = [], []
    for r in val_enriched:
        if r.get("is_real_human_gt") and int(r["shot_scale_index"]) == 0 and float(r["has_metric_ref"]) > 0.5:
            h_gt = float(r["camera_reg_target"][5])
            if 0.16 <= h_gt <= 0.94:
                x_va.append(_calib_feat(r))
                y_va.append(h_gt)
    va_pred = np.clip(calib_reg.predict(np.stack(x_va, axis=0)), 0.16, 0.93)
    va_gt = np.asarray(y_va, dtype=np.float32)
    va_rel_err = float(np.mean(np.abs(va_pred - va_gt) / np.maximum(0.16, va_gt)))
    LOGGER.info(
        "Train-only Reference+Horizon Teacher validated on unseen VAL real-human GT (%d samples): rel_err=%.4f",
        len(y_va),
        va_rel_err,
    )

    # Apply reference-ruler teacher ONLY to empty-scene (`is_real_human_gt == False`) records!
    # 100% of `is_real_human_gt == True` records across train/val/test remain untouched!
    def _refine_empty_scenes_only(records: list[dict[str, Any]]) -> int:
        refined_count = 0
        for r in records:
            if r.get("is_real_human_gt"):
                continue
            if int(r["shot_scale_index"]) != 0 or float(r["has_metric_ref"]) < 0.5:
                continue
            feat = _calib_feat(r).reshape(1, -1)
            cal_h = float(np.clip(calib_reg.predict(feat)[0], 0.17, 0.92))
            old_cx, _old_cy, old_h = [float(v) for v in r["camera_reg_target"][3:6]]
            foot_y = float(r.get("foot_y_target", min(0.97, _old_cy + 0.5 * old_h)))
            blended_h = float(np.clip(0.65 * cal_h + 0.35 * old_h, 0.17, 0.92))
            new_cy = float(np.clip(foot_y - 0.5 * blended_h, 0.14, 0.88))
            cx_c, cy_c, h_c = clamp_anchor_target((old_cx, new_cy, blended_h))
            reg_t = list(r["camera_reg_target"])
            reg_t[3], reg_t[4], reg_t[5] = round(cx_c, 5), round(cy_c, 5), round(h_c, 5)
            r["camera_reg_target"] = reg_t
            r["body_h_target"] = round(h_c, 5)

            group_code = int(r.get("subject_group_code", 0))
            human_h_m = HUMAN_HEIGHT_METERS_BY_GROUP.get(group_code, 1.65)
            zoom = float(r.get("applied_zoom_ratio", 1.0))
            dist_m = estimate_camera_distance_meters(h_c, human_h_m, zoom)
            r["metric_ref_target"][5] = round(float(np.clip((dist_m - 1.0) / 13.0, 0.0, 1.0)), 5)
            refined_count += 1
        return refined_count

    tr_ref = _refine_empty_scenes_only(train_enriched)
    va_ref = _refine_empty_scenes_only(val_enriched)
    te_ref = _refine_empty_scenes_only(test_enriched)

    assert_no_group_leakage(train_enriched, val_enriched, test_enriched)

    for split_name, rows in (("train", train_enriched), ("val", val_enriched), ("test", test_enriched)):
        out_path = manifests_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "version": "v11_reference_ruler",
        "ref_anchor_classes": list(REF_ANCHOR_CLASSES),
        "counts": {
            "train": len(train_enriched),
            "val": len(val_enriched),
            "test": len(test_enriched),
            "test_real_human_gt_untouched": sum(1 for r in test_enriched if r.get("is_real_human_gt")),
        },
        "with_reference_ruler_ratio": {
            "train": round(sum(1 for r in train_enriched if r["has_metric_ref"] > 0.5) / len(train_enriched), 4),
            "val": round(sum(1 for r in val_enriched if r["has_metric_ref"] > 0.5) / len(val_enriched), 4),
            "test": round(sum(1 for r in test_enriched if r["has_metric_ref"] > 0.5) / len(test_enriched), 4),
        },
        "empty_scenes_reference_calibrated": {
            "train": tr_ref,
            "val": va_ref,
            "test": te_ref,
        },
        "val_real_human_teacher_rel_err": round(va_rel_err, 4),
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifacts_dir / "data_eda_v11_reference_ruler_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved v11 reference-ruler dataset summary to %s: %s", summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v11 14-class Reference-Object Metric Ruler dataset")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    args = parser.parse_args()
    build_v11_dataset(data_dir=args.data_dir, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
