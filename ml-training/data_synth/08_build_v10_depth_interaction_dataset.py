"""Step 08: Anti-leakage dHash cluster split, MiDaS + FasterRCNN depth/object teachers, and multi-distance v10 dataset synthesis.

Guarantees:
1. Strict zero-leakage grouping: clusters raw images by `source_image_id` AND `64-bit dHash`
   (Hamming distance <= 8) BEFORE splitting into `train` (75%), `val` (12.5%), `test` (12.5%).
2. Verifies minimum cross-split dHash Hamming distance >= 9 across all split pairs.
3. Erases all humans BEFORE running `MiDaS_small` monocular depth so depth features never leak
   human silhouettes.
4. Fits the Depth-to-Human-Scale teacher (`HistGradientBoostingRegressor`) STRICTLY on `train`
   real-human standing examples; preserves 100% real-human ground truth (`is_real_human_gt=True`)
   on all real-human records across `train`, `val`, and `test`.
5. Synthesizes 3 projective camera views per source spanning Far (`h < 0.36`), Mid (`0.36..0.62`),
   and Near (`h > 0.62`) distances plus 8-class physical object affordances and 2D contact points.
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
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)

from common.timing import ElapsedLogger, ensure_ssl_certs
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
    compute_dhash_bgr,
    compute_homography_matrix,
    compute_pose_targets,
    format_dhash_hex,
    inpaint_persons,
    inspect_person_bboxes,
    load_taxonomy,
)

LOGGER = ElapsedLogger("tigris.data_synth.v10")

AFFORDANCE_CLASSES: tuple[str, ...] = (
    "FREE_STANDING",
    "VERTICAL_LEAN",
    "SIT_PROP",
    "TABLE_INTERACT",
    "CLUTTER_RESCUE",
    "VEHICLE_SIDE",
    "BOOK_WORKSPACE",
    "FLORAL_GARDEN",
)
AFFORDANCE_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(AFFORDANCE_CLASSES)}

COCO_IDX_TO_NAME: dict[int, str] = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
    10: "traffic light",
    11: "fire hydrant",
    13: "stop sign",
    14: "parking meter",
    15: "bench",
    33: "suitcase",
    44: "bottle",
    46: "wine glass",
    47: "cup",
    51: "bowl",
    62: "chair",
    63: "couch",
    64: "potted plant",
    67: "dining table",
    73: "laptop",
    84: "book",
    86: "vase",
}

VEHICLE_CATS = {"motorcycle", "bicycle", "car"}
OBSTACLE_CATS = {"motorcycle", "bicycle", "car", "bus", "truck", "suitcase"}
SEAT_CATS = {"bench", "chair", "couch"}
TABLE_CATS = {"dining table"}
DRINK_CATS = {"cup", "wine glass", "bowl", "bottle"}
BOOK_CATS = {"book", "laptop"}
FLORAL_CATS = {"potted plant", "vase"}
VERTICAL_OBJ_CATS = {"traffic light", "fire hydrant", "stop sign", "parking meter"}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_and_split_records_anti_leakage(
    records: list[dict[str, Any]],
    dhashes_u64: np.ndarray,
    max_intra_cluster_hamming: int = 8,
    seed: int = 202610,
) -> tuple[dict[str, list[int]], list[str], int]:
    """Cluster near-duplicate images (`Hamming <= 8`) and split into disjoint train/val/test."""
    n = len(records)
    if n < 8:
        raise ValueError(f"Need at least 8 unique records for anti-leakage v10 split, got {n}")

    uf = _UnionFind(n)
    by_sid: dict[str, int] = {}
    for i, rec in enumerate(records):
        sid = str(rec["source_image_id"])
        if sid in by_sid:
            uf.union(i, by_sid[sid])
        else:
            by_sid[sid] = i

    # Vectorized chunked pairwise 64-bit Hamming distance clustering
    chunk = 512
    u64 = dhashes_u64.astype(np.uint64)
    byte_view = u64.view(np.uint8).reshape(n, 8)
    pop_lut = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)

    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        xor_bytes = np.bitwise_xor(byte_view[i0:i1, None, :], byte_view[None, :, :])
        ham = pop_lut[xor_bytes].sum(axis=2, dtype=np.uint8)
        rows, cols = np.where(ham <= max_intra_cluster_hamming)
        for r_off, c_idx in zip(rows.tolist(), cols.tolist()):
            r_idx = i0 + r_off
            if r_idx < c_idx:
                uf.union(r_idx, c_idx)

    cluster_ids = [f"cluster_{uf.find(i):05d}" for i in range(n)]
    groups = np.asarray(cluster_ids, dtype=object)
    indices = np.arange(n)

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, temp_idx = next(gss_outer.split(indices, groups=groups))

    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(gss_inner.split(np.arange(len(temp_idx)), groups=groups[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    splits = {
        "train": sorted(int(i) for i in train_idx),
        "val": sorted(int(i) for i in val_idx),
        "test": sorted(int(i) for i in test_idx),
    }

    # Verify zero ID overlap AND minimum cross-split dHash Hamming distance > max_intra_cluster_hamming!
    min_cross_hamming = 64
    for name_a, name_b in (("train", "val"), ("train", "test"), ("val", "test")):
        idx_a = np.asarray(splits[name_a], dtype=np.int64)
        idx_b = np.asarray(splits[name_b], dtype=np.int64)
        sids_a = {str(records[i]["source_image_id"]) for i in idx_a}
        sids_b = {str(records[i]["source_image_id"]) for i in idx_b}
        assert sids_a.isdisjoint(sids_b), f"ID leakage between {name_a} and {name_b}!"

        bytes_a = byte_view[idx_a]
        bytes_b = byte_view[idx_b]
        for a0 in range(0, len(bytes_a), 512):
            a1 = min(len(bytes_a), a0 + 512)
            xb = np.bitwise_xor(bytes_a[a0:a1, None, :], bytes_b[None, :, :])
            pair_min = int(pop_lut[xb].sum(axis=2, dtype=np.uint8).min())
            if pair_min < min_cross_hamming:
                min_cross_hamming = pair_min

    if min_cross_hamming <= max_intra_cluster_hamming:
        raise AssertionError(
            f"Near-duplicate dHash leakage across splits: min_cross_hamming={min_cross_hamming}"
        )

    return splits, cluster_ids, min_cross_hamming


def detect_vertical_pole_and_ground(gray_u8: np.ndarray) -> dict[str, float | bool | None]:
    """Fast pure-NumPy vertical pole/trunk + lower ground-line detector matching VerticalPropAnalyzer.kt."""
    h, w = gray_u8.shape[:2]
    if h < 32 or w < 32:
        return {"has_pole": False, "pole_cx": None, "pole_base_y": 0.90, "pole_w": 0.045, "ground_y": 0.90}

    luma = gray_u8.astype(np.float32) / 255.0
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, 1:-1] = np.abs(luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = np.abs(luma[2:, :] - luma[:-2, :])

    # Lower ground line in y = [0.76 .. 0.95]
    y0_g, y1_g = int(h * 0.76), max(int(h * 0.77), int(h * 0.95))
    x0_g, x1_g = int(w * 0.15), int(w * 0.85)
    h_excess = np.maximum(0.0, gy[y0_g:y1_g, x0_g:x1_g] - gx[y0_g:y1_g, x0_g:x1_g])
    row_scores = h_excess.sum(axis=1)
    best_row = y0_g + int(np.argmax(row_scores)) if len(row_scores) > 0 else int(h * 0.90)
    ground_y = float(np.clip(best_row / float(h), 0.82, 0.95))

    y0, y1 = int(h * 0.08), int(h * 0.94)
    x0, x1 = int(w * 0.06), int(w * 0.94)
    vert_ex = np.maximum(0.0, gx[y0:y1, :] - 0.65 * gy[y0:y1, :])
    active = (gx[y0:y1, :] >= 0.075) & (gx[y0:y1, :] > gy[y0:y1, :] * 1.35)
    col_str = vert_ex.mean(axis=0)
    col_cont = active.mean(axis=0)
    low_split = max(1, (y1 - y0) // 2)
    col_low_cont = active[low_split:, :].mean(axis=0)

    wide_half = max(3, int(w * 0.025))
    best_x = -1
    best_peak = 0.0
    band_scores = np.zeros(w, dtype=np.float32)
    band_cont = np.zeros(w, dtype=np.float32)
    band_low = np.zeros(w, dtype=np.float32)
    for x in range(x0 + wide_half, x1 - wide_half):
        avg_w = float(col_str[x - wide_half : x + wide_half + 1].mean())
        cont_w = float(col_cont[x - wide_half : x + wide_half + 1].max())
        low_w = float(col_low_cont[x - wide_half : x + wide_half + 1].max())
        eff_c = max(cont_w, low_w * 0.92)
        band_scores[x] = avg_w * 4.4 * (0.38 + 0.62 * eff_c)
        band_cont[x] = eff_c
        band_low[x] = low_w

    valid_slice = band_scores[x0 + wide_half : x1 - wide_half]
    bg_mean = float(valid_slice.mean()) if len(valid_slice) > 0 else 0.0
    for x in range(x0 + wide_half, x1 - wide_half):
        prom = float(band_scores[x] - 0.78 * bg_mean)
        if prom > best_peak and band_cont[x] >= 0.31 and band_low[x] >= 0.24:
            best_peak = prom
            best_x = x

    norm_score = float(np.clip(best_peak * 2.15, 0.0, 1.0))
    if best_x < 0 or norm_score < 0.36:
        return {"has_pole": False, "pole_cx": None, "pole_base_y": ground_y, "pole_w": 0.045, "ground_y": ground_y}

    max_scan = max(4, int(w * 0.08))
    mid0, mid1 = int(h * 0.50), int(h * 0.78)
    lx = max(2, best_x - max_scan) + int(np.argmax(gx[mid0:mid1, max(2, best_x - max_scan) : best_x + 1].sum(axis=0)))
    rx = best_x + int(np.argmax(gx[mid0:mid1, best_x : min(w - 2, best_x + max_scan + 1)].sum(axis=0)))
    pole_w = float(np.clip(max(3, rx - lx) / float(w), 0.022, 0.14))

    # Trace trunk base downward
    last_row = int(h * 0.85)
    lost = 0
    for y in range(mid0, min(h - 2, int(h * 0.96))):
        act_l = gx[y, lx] >= 0.065 and gx[y, lx] >= gy[y, lx] * 1.05
        act_r = gx[y, rx] >= 0.065 and gx[y, rx] >= gy[y, rx] * 1.05
        if act_l or act_r:
            last_row = y
            lost = 0
        elif y > int(h * 0.76):
            lost += 1
            if lost >= 6:
                break
    pole_base_y = float(np.clip(max(last_row / float(h), ground_y * 0.96), 0.80, 0.95))
    return {
        "has_pole": True,
        "pole_cx": float(np.clip(best_x / float(w), 0.06, 0.94)),
        "pole_base_y": pole_base_y,
        "pole_w": pole_w,
        "ground_y": ground_y,
    }


def extract_vision_teacher_cache(
    records: list[dict[str, Any]],
    data_dir: Path,
    cache_path: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run FasterRCNN + MiDaS_small on clean inpainted backgrounds (cached on disk)."""
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(records):
            LOGGER.info("Loaded cached vision teacher annotations (%d images) from %s", len(cached), cache_path)
            return cached

    LOGGER.info("Loading FasterRCNN-MobileNetV3 + MiDaS_small teachers on %s ...", device)
    det_weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    detector = fasterrcnn_mobilenet_v3_large_320_fpn(weights=det_weights).to(device).eval()

    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).to(device).eval()
    midas_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    midas_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    out_meta: list[dict[str, Any]] = []
    batch_size = 24

    for start in range(0, len(records), batch_size):
        batch_recs = records[start : start + batch_size]
        bgrs: list[np.ndarray] = []
        det_tensors: list[torch.Tensor] = []

        for rec in batch_recs:
            img_path = data_dir / rec["rel_path"]
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                bgr = np.full((240, 320, 3), 128, dtype=np.uint8)
            bgrs.append(bgr)
            rgb_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            det_tensors.append(torch.from_numpy(np.transpose(rgb_f, (2, 0, 1))).to(device))

        with torch.no_grad():
            det_outputs = detector(det_tensors)

        clean_midas_batch: list[torch.Tensor] = []
        interim: list[dict[str, Any]] = []

        for rec, bgr, det_out in zip(batch_recs, bgrs, det_outputs):
            h, w = bgr.shape[:2]
            boxes = det_out["boxes"].detach().cpu().numpy()
            labels = det_out["labels"].detach().cpu().numpy()
            scores = det_out["scores"].detach().cpu().numpy()

            objects: list[dict[str, Any]] = []
            det_person_xyxy: list[list[float]] = []
            for box, lbl, sc in zip(boxes, labels, scores):
                cat = COCO_IDX_TO_NAME.get(int(lbl))
                if cat is None or float(sc) < 0.34:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                if cat == "person":
                    if float(sc) >= 0.56:
                        det_person_xyxy.append([x1, y1, x2, y2])
                    continue
                objects.append(
                    {
                        "category": cat,
                        "score": round(float(sc), 4),
                        "box_norm": [
                            round(max(0.0, min(1.0, x1 / w)), 4),
                            round(max(0.0, min(1.0, y1 / h)), 4),
                            round(max(0.0, min(1.0, x2 / w)), 4),
                            round(max(0.0, min(1.0, y2 / h)), 4),
                        ],
                    }
                )

            raw_persons = list(rec.get("person_bboxes_xyxy") or [])
            # Use raw_index ground-truth person boxes if present; otherwise high-confidence detector boxes
            person_boxes = raw_persons if raw_persons else det_person_xyxy
            p_info = inspect_person_bboxes(person_boxes, width=w, height=h)
            if p_info["valid"]:
                clean_bgr = inpaint_persons(bgr, p_info["bboxes"])
            else:
                clean_bgr = bgr

            gray_clean = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
            pole_info = detect_vertical_pole_and_ground(gray_clean)

            rgb_clean = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            resized_256 = cv2.resize(rgb_clean, (256, 256), interpolation=cv2.INTER_AREA)
            clean_midas_batch.append(torch.from_numpy(np.transpose(resized_256, (2, 0, 1))))

            interim.append(
                {
                    "width": w,
                    "height": h,
                    "objects": objects,
                    "person_info": p_info,
                    "pole_info": pole_info,
                }
            )

        midas_in = (torch.stack(clean_midas_batch, dim=0).to(device) - midas_mean) / midas_std
        with torch.no_grad():
            depth_raw = midas(midas_in)
            depth_16 = F.adaptive_avg_pool2d(depth_raw.unsqueeze(1), (16, 16)).squeeze(1).cpu().numpy()

        for item, d16 in zip(interim, depth_16):
            p05 = float(np.percentile(d16, 5.0))
            p95 = float(np.percentile(d16, 95.0))
            d_norm = np.clip((d16 - p05) / max(1e-3, p95 - p05), 0.0, 1.25)

            # Estimate horizon row from vertical inverse-depth profile:
            # Sky/far wall has flat low inverse-depth; foreground ground plane ramps up linearly toward row 15.
            row_prof = d_norm[:, 2:14].mean(axis=1)
            bg_floor = float(np.min(row_prof[:10]))
            fg_ceil = float(np.max(row_prof[11:]))
            thresh = bg_floor + 0.22 * max(0.08, fg_ceil - bg_floor)
            horizon_row = 7
            for r_i in range(2, 13):
                if float(row_prof[r_i]) >= thresh and float(row_prof[r_i + 1]) >= thresh:
                    horizon_row = r_i
                    break
            y_horizon = float(np.clip((horizon_row + 0.5) / 16.0, 0.16, 0.72))

            out_meta.append(
                {
                    "width": item["width"],
                    "height": item["height"],
                    "objects": item["objects"],
                    "has_real_human": bool(item["person_info"]["valid"]),
                    "person_count": int(item["person_info"]["count"]),
                    "person_bboxes_xyxy": item["person_info"]["bboxes"],
                    "real_anchor": list(item["person_info"]["anchor"]),
                    "real_foot_y": float(item["person_info"].get("foot_y", 0.88)),
                    "real_shot_scale": str(item["person_info"]["shot_scale"]),
                    "pole_info": item["pole_info"],
                    "y_horizon": round(y_horizon, 4),
                    "depth_16x16": np.round(d_norm, 4).tolist(),
                }
            )

        if (start // batch_size) % 25 == 0:
            LOGGER.info("Vision teacher progress: %d / %d raw images", min(len(records), start + batch_size), len(records))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_meta) + "\n", encoding="utf-8")
    LOGGER.info("Saved vision teacher cache to %s", cache_path)
    return out_meta


def _compute_object_metric_human_prior(objects: list[dict[str, Any]]) -> tuple[float, float]:
    """Estimate metric human full-body height implied by real reference objects in the frame."""
    estimates: list[tuple[float, float]] = []
    for obj in objects:
        cat = str(obj["category"])
        sc = float(obj["score"])
        x1, y1, x2, y2 = [float(v) for v in obj["box_norm"]]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw * bh < 0.012:
            continue
        if cat in {"motorcycle", "bicycle"} and 0.12 <= bh <= 0.68:
            # Account for front-wheel foreshortening when bike is angled near bottom edge
            eff_bike_h = bh * (0.86 if y2 >= 0.95 and bh >= 0.48 else 0.95)
            estimates.append((float(np.clip(eff_bike_h * 1.44, 0.22, 0.86)), sc * 1.3))
        elif cat == "car" and 0.12 <= bh <= 0.65 and bw < 0.88:
            estimates.append((float(np.clip(bh * 1.12, 0.20, 0.82)), sc * 1.1))
        elif cat in SEAT_CATS and 0.08 <= bh <= 0.52 and bw < 0.82:
            estimates.append((float(np.clip(bh * 1.88, 0.24, 0.84)), sc))
        elif cat == "dining table" and 0.10 <= bh <= 0.56:
            estimates.append((float(np.clip(bh * 1.92, 0.28, 0.86)), sc * 0.9))
        elif cat in {"fire hydrant", "parking meter"} and 0.06 <= bh <= 0.42:
            mul = 2.25 if cat == "fire hydrant" else 1.35
            estimates.append((float(np.clip(bh * mul, 0.20, 0.78)), sc * 0.8))

    if not estimates:
        return 0.0, 0.0
    w_sum = sum(w for _, w in estimates)
    prior_h = sum(val * w for val, w in estimates) / max(1e-5, w_sum)
    return float(prior_h), 1.0


def build_depth_feature_vector(
    meta: dict[str, Any],
    cx: float,
    foot_y: float,
) -> np.ndarray:
    """Build 9-dim geometric + monocular-depth + object-prior feature vector at `(cx, foot_y)`."""
    d16 = np.asarray(meta["depth_16x16"], dtype=np.float32)
    gx = int(np.clip(round(cx * 15.0), 0, 15))
    gy = int(np.clip(round(foot_y * 15.0), 0, 15))
    x0, x1 = max(0, gx - 1), min(16, gx + 2)
    y0, y1 = max(0, gy - 1), min(16, gy + 2)

    d_at_foot = float(d16[y0:y1, x0:x1].mean())
    d_bottom = float(d16[13:16, 2:14].mean())
    d_mid = float(d16[6:11, 2:14].mean())
    d_top = float(d16[0:4, 2:14].mean())
    d_slope = d_bottom - d_mid
    y_horizon = float(meta["y_horizon"])
    hoiem_span = max(0.04, foot_y - y_horizon)
    obj_prior_h, has_obj = _compute_object_metric_human_prior(meta["objects"])
    aspect = float(meta["width"]) / max(1.0, float(meta["height"]))

    return np.array(
        [
            foot_y,
            hoiem_span,
            d_at_foot,
            d_slope,
            d_mid,
            d_top,
            obj_prior_h,
            has_obj,
            aspect,
        ],
        dtype=np.float32,
    )


def fit_depth_scale_teacher_on_train_only(
    train_indices: list[int],
    val_indices: list[int],
    teacher_meta: list[dict[str, Any]],
) -> tuple[HistGradientBoostingRegressor, dict[str, float]]:
    """Fit monocular depth -> metric human height regressor STRICTLY on `train` real-human standing samples."""
    x_train: list[np.ndarray] = []
    y_train: list[float] = []
    for idx in train_indices:
        m = teacher_meta[idx]
        if not m["has_real_human"] or m["real_shot_scale"] != "FULL_BODY":
            continue
        cx0, _cy0, h0 = [float(v) for v in m["real_anchor"]]
        foot_y0 = float(m["real_foot_y"])
        if 0.56 <= foot_y0 <= 0.975 and 0.16 <= h0 <= 0.93:
            x_train.append(build_depth_feature_vector(m, cx=cx0, foot_y=foot_y0))
            y_train.append(h0)

    x_tr_arr = np.stack(x_train, axis=0)
    y_tr_arr = np.asarray(y_train, dtype=np.float32)

    reg = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=4,
        max_iter=150,
        learning_rate=0.06,
        min_samples_leaf=24,
        l2_regularization=2.5,
        # Monotonic constraints: taller when foot_y is lower (+1), taller when (foot_y - y_horizon) is larger (+1),
        # taller when inverse depth at foot is closer (+1), taller when object metric prior is larger (0 since masked when 0).
        monotonic_cst=[1, 1, 1, 0, 0, 0, 0, 0, 0],
        random_state=42,
    )
    reg.fit(x_tr_arr, y_tr_arr)

    tr_pred = np.clip(reg.predict(x_tr_arr), 0.16, 0.93)
    tr_mae = float(np.mean(np.abs(tr_pred - y_tr_arr)))
    tr_rel = float(np.mean(np.abs(tr_pred - y_tr_arr) / np.maximum(0.16, y_tr_arr)))

    x_val: list[np.ndarray] = []
    y_val: list[float] = []
    for idx in val_indices:
        m = teacher_meta[idx]
        if not m["has_real_human"] or m["real_shot_scale"] != "FULL_BODY":
            continue
        cx0, _cy0, h0 = [float(v) for v in m["real_anchor"]]
        foot_y0 = float(m["real_foot_y"])
        if 0.56 <= foot_y0 <= 0.975 and 0.16 <= h0 <= 0.93:
            x_val.append(build_depth_feature_vector(m, cx=cx0, foot_y=foot_y0))
            y_val.append(h0)

    if x_val:
        val_pred = np.clip(reg.predict(np.stack(x_val, axis=0)), 0.16, 0.93)
        y_val_arr = np.asarray(y_val, dtype=np.float32)
        val_mae = float(np.mean(np.abs(val_pred - y_val_arr)))
        val_rel = float(np.mean(np.abs(val_pred - y_val_arr) / np.maximum(0.16, y_val_arr)))
    else:
        val_mae, val_rel = tr_mae, tr_rel

    stats = {
        "train_standing_human_count": len(y_train),
        "val_standing_human_count": len(y_val),
        "teacher_train_height_mae": round(tr_mae, 4),
        "teacher_val_height_mae": round(val_mae, 4),
        "teacher_train_rel_err": round(tr_rel, 4),
        "teacher_val_rel_err": round(val_rel, 4),
    }
    LOGGER.info("Depth-to-Scale Teacher fit on train ONLY: %s", stats)
    return reg, stats


def _horiz_obstacle_coverage(obstacles: list[list[float]]) -> float:
    if not obstacles:
        return 0.0
    bins = np.zeros(50, dtype=bool)
    for x1, _y1, x2, _y2 in obstacles:
        i0 = int(np.clip(x1 * 50.0, 0, 49))
        i1 = int(np.clip(x2 * 50.0, i0, 49))
        bins[i0 : i1 + 1] = True
    return float(bins.mean())


def resolve_scene_affordance_and_source_target(
    rec: dict[str, Any],
    meta: dict[str, Any],
    depth_teacher: HistGradientBoostingRegressor,
    taxonomy: Taxonomy,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Resolve physical affordance, contact point `(contact_x, contact_y)`, and un-clamped `(cx, foot_y, body_h)`."""
    scene_class = str(rec["scene_class"])
    objects = meta["objects"]
    pole_info = meta["pole_info"]

    obstacles = [o["box_norm"] for o in objects if o["category"] in OBSTACLE_CATS and (o["box_norm"][2] - o["box_norm"][0]) * (o["box_norm"][3] - o["box_norm"][1]) >= 0.015]
    obs_cov = _horiz_obstacle_coverage(obstacles)

    vehicles = sorted(
        [o for o in objects if o["category"] in VEHICLE_CATS and 0.04 <= (o["box_norm"][2] - o["box_norm"][0]) * (o["box_norm"][3] - o["box_norm"][1]) <= 0.62],
        key=lambda o: (o["box_norm"][2] - o["box_norm"][0]) * (o["box_norm"][3] - o["box_norm"][1]) * o["score"],
        reverse=True,
    )
    seats = sorted(
        [o for o in objects if o["category"] in SEAT_CATS and (o["box_norm"][2] - o["box_norm"][0]) < 0.84 and (o["box_norm"][2] - o["box_norm"][0]) * (o["box_norm"][3] - o["box_norm"][1]) >= 0.018],
        key=lambda o: (o["box_norm"][2] - o["box_norm"][0]) * (o["box_norm"][3] - o["box_norm"][1]) * o["score"],
        reverse=True,
    )
    tables = sorted(
        [o for o in objects if o["category"] in TABLE_CATS and (o["box_norm"][2] - o["box_norm"][0]) * (o["box_norm"][3] - o["box_norm"][1]) >= 0.022],
        key=lambda o: (o["box_norm"][2] - o["box_norm"][0]) * (o["box_norm"][3] - o["box_norm"][1]) * o["score"],
        reverse=True,
    )
    drinks = [o for o in objects if o["category"] in DRINK_CATS]
    books = [o for o in objects if o["category"] in BOOK_CATS and o["score"] >= 0.38]
    florals = [o for o in objects if o["category"] in FLORAL_CATS and (o["box_norm"][3] - o["box_norm"][1]) < 0.45]
    vert_objs = [o for o in objects if o["category"] in VERTICAL_OBJ_CATS and (o["box_norm"][3] - o["box_norm"][1]) >= 0.22]

    single_hero_vehicle = len(vehicles) == 1 and len(obstacles) <= 1 and obs_cov <= 0.66

    def _predict_teacher_h(cx_q: float, foot_q: float) -> float:
        feat = build_depth_feature_vector(meta, cx=cx_q, foot_y=foot_q).reshape(1, -1)
        pred = float(depth_teacher.predict(feat)[0])
        # Fuse gently with Hoiem horizon geometry so distant streets/stairs never overshoot
        hoiem_h = 1.12 * max(0.14, foot_q - float(meta["y_horizon"]))
        fused = 0.72 * pred + 0.28 * hoiem_h
        return float(np.clip(fused, 0.18, 0.90))

    # Determine physical affordance & contact surface
    if obs_cov >= 0.48 and not single_hero_vehicle:
        affordance = "CLUTTER_RESCUE"
        contact_xy = (0.50, 0.48)
    elif books or scene_class == "bookstore_workspace":
        affordance = "BOOK_WORKSPACE"
        b_box = books[0]["box_norm"] if books else (tables[0]["box_norm"] if tables else [0.35, 0.62, 0.65, 0.92])
        contact_xy = (0.5 * (b_box[0] + b_box[2]), float(np.clip(0.5 * (b_box[1] + b_box[3]), 0.55, 0.90)))
    elif tables or drinks or scene_class == "cafe_table":
        affordance = "TABLE_INTERACT"
        t_box = tables[0]["box_norm"] if tables else (drinks[0]["box_norm"] if drinks else [0.30, 0.65, 0.70, 0.95])
        contact_xy = (0.5 * (t_box[0] + t_box[2]), float(np.clip(t_box[1] + 0.22 * (t_box[3] - t_box[1]), 0.52, 0.88)))
    elif seats or scene_class == "ledge_bench":
        affordance = "SIT_PROP"
        s_box = seats[0]["box_norm"] if seats else [0.34, 0.58, 0.66, 0.88]
        contact_xy = (0.5 * (s_box[0] + s_box[2]), float(np.clip(s_box[1] + 0.45 * (s_box[3] - s_box[1]), 0.50, 0.86)))
    elif single_hero_vehicle or scene_class == "vehicle_motorbike_side":
        affordance = "VEHICLE_SIDE"
        if vehicles:
            vx1, vy1, vx2, vy2 = vehicles[0]["box_norm"]
            vcx = 0.5 * (vx1 + vx2)
            vw = vx2 - vx1
            vh = vy2 - vy1
            # Saddle contact surface sits near top + 0.30 * vh, slightly toward the standing side of vcx
            stand_left = vcx >= 0.50
            saddle_x = float(np.clip(vcx - 0.10 * vw if stand_left else vcx + 0.10 * vw, 0.16, 0.84))
            saddle_y = float(np.clip(vy1 + 0.30 * vh, 0.38, 0.82))
            contact_xy = (saddle_x, saddle_y)
        else:
            contact_xy = (0.54, 0.58)
    elif bool(pole_info["has_pole"]) or vert_objs or scene_class in {"tree_pole_pillar", "doorway_shopfront"}:
        affordance = "VERTICAL_LEAN"
        if vert_objs:
            vb = vert_objs[0]["box_norm"]
            pcx = 0.5 * (vb[0] + vb[2])
            pbase = float(np.clip(vb[3], 0.78, 0.95))
            pw = max(0.03, vb[2] - vb[0])
        else:
            pcx = float(pole_info["pole_cx"]) if pole_info["pole_cx"] is not None else 0.42
            pbase = float(pole_info["pole_base_y"])
            pw = float(pole_info["pole_w"])
        est_h = _predict_teacher_h(pcx, pbase)
        edge_x = pcx + 0.5 * pw if pcx <= 0.50 else pcx - 0.5 * pw
        contact_xy = (float(np.clip(edge_x, 0.10, 0.90)), float(np.clip(pbase - 0.58 * est_h, 0.24, 0.82)))
    elif florals or scene_class == "garden_flowers":
        affordance = "FLORAL_GARDEN"
        if florals:
            fb = florals[0]["box_norm"]
            contact_xy = (0.5 * (fb[0] + fb[2]), 0.5 * (fb[1] + fb[3]))
        else:
            contact_xy = (0.46, 0.62)
    else:
        affordance = "FREE_STANDING"
        g_y = float(pole_info["ground_y"])
        contact_xy = (0.50, g_y)

    # Case 1: 100% Real-Human Ground Truth available!
    if meta["has_real_human"]:
        p_count = int(meta["person_count"])
        if p_count <= 1:
            subject_group = "HER" if rng.random() < 0.52 else "HIM"
        elif p_count == 2:
            subject_group = "DUO"
        else:
            subject_group = "CREW"
        cx0, cy0, h0 = [float(v) for v in meta["real_anchor"]]
        foot_y0 = float(meta["real_foot_y"])
        if affordance == "FREE_STANDING":
            contact_xy = (cx0, foot_y0)
        return {
            "subject_group": subject_group,
            "anchor0": (cx0, cy0, h0),
            "foot_y0": foot_y0,
            "base_shot_scale": str(meta["real_shot_scale"]),
            "affordance": affordance,
            "contact_xy0": contact_xy,
            "is_real_human_gt": True,
        }

    # Case 2: Empty scene -> calibrate metric human scale using train-only Depth Teacher + Object Contact!
    target_groups = ["HER", "HIM", "DUO", "CREW"]
    probs = np.array([0.34, 0.30, 0.24, 0.12], dtype=np.float64)
    compat = {p["category"] for p in taxonomy.poses if scene_class in p["compatible_scenes"]}
    weights = np.array([probs[i] * (2.2 if g in compat else 0.5) for i, g in enumerate(target_groups)])
    weights /= weights.sum()
    subject_group = str(rng.choice(target_groups, p=weights))

    ground_y = float(pole_info["ground_y"])

    if affordance == "VEHICLE_SIDE" and vehicles:
        vx1, vy1, vx2, vy2 = vehicles[0]["box_norm"]
        vcx = 0.5 * (vx1 + vx2)
        vw = vx2 - vx1
        vh = vy2 - vy1
        foot_y0 = float(np.clip(vy2 - 0.06 * vh, 0.76, 0.96))
        saddle_y = contact_xy[1]
        # Distance from ground to saddle (0.77m) is ~0.49 of standing human height (1.60m)
        saddle_implied_h = float(np.clip((foot_y0 - saddle_y) / 0.49, 0.24, 0.86))
        teacher_h = _predict_teacher_h(contact_xy[0], foot_y0)
        body_h0 = float(np.clip(0.65 * saddle_implied_h + 0.35 * teacher_h, 0.22, 0.86))
        stand_left = vcx >= 0.50
        # Place body center so leaning hip (`~0.19 * body_h * 0.56` from center) docks directly onto `contact_xy[0]`!
        hip_dx = 0.11 * body_h0
        cx0 = float(np.clip(contact_xy[0] - hip_dx if stand_left else contact_xy[0] + hip_dx, 0.16, 0.84))
        base_scale = "FULL_BODY"
    elif affordance == "VERTICAL_LEAN":
        pcx = contact_xy[0]
        foot_y0 = float(pole_info["pole_base_y"])
        body_h0 = _predict_teacher_h(pcx, foot_y0)
        shoulder_dx = 0.09 * body_h0
        cx0 = float(np.clip(pcx + shoulder_dx if pcx <= 0.50 else pcx - shoulder_dx, 0.16, 0.84))
        base_scale = "FULL_BODY"
    elif affordance == "SIT_PROP" and seats:
        sx1, sy1, sx2, sy2 = seats[0]["box_norm"]
        cx0 = float(np.clip(0.5 * (sx1 + sx2), 0.18, 0.82))
        foot_y0 = float(np.clip(sy2, 0.76, 0.96))
        seat_h = sy2 - sy1
        teacher_h = _predict_teacher_h(cx0, foot_y0)
        # Seated full-body height is ~0.82x standing height
        body_h0 = float(np.clip(0.55 * (seat_h * 1.58) + 0.45 * (teacher_h * 0.84), 0.24, 0.80))
        base_scale = "FULL_BODY"
    elif affordance in {"TABLE_INTERACT", "BOOK_WORKSPACE"}:
        cx0 = float(np.clip(contact_xy[0], 0.22, 0.78))
        foot_y0 = float(np.clip(contact_xy[1] + 0.24, 0.82, 0.98))
        teacher_h = _predict_teacher_h(cx0, min(0.94, foot_y0))
        body_h0 = float(np.clip(max(teacher_h * 0.88, 0.44), 0.34, 0.82))
        base_scale = "HALF_BODY" if foot_y0 >= 0.94 else "FULL_BODY"
    else:
        cx0 = float(np.clip(0.50 + rng.uniform(-0.12, 0.12), 0.22, 0.78))
        foot_y0 = float(np.clip(ground_y + rng.uniform(-0.03, 0.03), 0.76, 0.95))
        body_h0 = _predict_teacher_h(cx0, foot_y0)
        if affordance == "FREE_STANDING":
            contact_xy = (cx0, foot_y0)
        base_scale = "FULL_BODY"

    cy0 = float(np.clip(foot_y0 - 0.5 * body_h0, 0.14, 0.88))
    return {
        "subject_group": subject_group,
        "anchor0": (cx0, cy0, body_h0),
        "foot_y0": foot_y0,
        "base_shot_scale": base_scale,
        "affordance": affordance,
        "contact_xy0": contact_xy,
        "is_real_human_gt": False,
    }


def project_view_and_targets(
    clean_bgr: np.ndarray,
    anchor0: tuple[float, float, float],
    contact_xy0: tuple[float, float],
    base_shot_scale: str,
    affordance: str,
    view_idx: int,
    rng: np.random.Generator,
    dst_size: int = OUTPUT_IMAGE_SIZE,
) -> dict[str, Any]:
    """Warp clean background across Far / Mid / Near camera views and project true un-clamped targets."""
    src_h, src_w = clean_bgr.shape[:2]
    cx0, cy0, h0 = anchor0
    top_y0 = max(0.02, cy0 - 0.5 * h0)
    foot_y0 = min(0.99, cy0 + 0.5 * h0)

    if view_idx == 0:
        # Wide / Far-to-Mid view: teaches small human height when camera steps back (`0.54x..0.96x`)
        zoom_ratio = float(rng.uniform(0.54, 0.96))
        center_xy = (
            float(np.clip(0.50 + 0.35 * (cx0 - 0.50) + rng.uniform(-0.05, 0.05), 0.24, 0.76)),
            float(np.clip(0.48 + rng.uniform(-0.05, 0.04), 0.24, 0.72)),
        )
    elif view_idx == 1:
        # Natural Mid / Near-Full-Body / Prop-Interaction framing (`0.96x..1.36x`)
        zoom_ratio = float(rng.uniform(0.96, 1.36))
        center_xy = (
            float(np.clip(cx0 + rng.uniform(-0.05, 0.05), 0.20, 0.80)),
            float(np.clip(cy0 + rng.uniform(-0.04, 0.04), 0.22, 0.78)),
        )
    else:
        # Close / Half-Body / Portrait / Clutter-Rescue framing (`1.38x..2.20x`)
        zoom_ratio = float(rng.uniform(1.80, 2.25) if affordance == "CLUTTER_RESCUE" else rng.uniform(1.36, 2.15))
        # Aim camera at head/upper-torso so lower legs crop naturally below frame bottom
        aim_y = top_y0 + 0.34 * h0
        center_xy = (
            float(np.clip(cx0 + rng.uniform(-0.04, 0.04), 0.18, 0.82)),
            float(np.clip(aim_y + rng.uniform(-0.03, 0.03), 0.16, 0.78)),
        )

    is_level = (view_idx == 1 and rng.random() < 0.60) or (rng.random() < 0.36)
    if is_level:
        pitch_deg = float(rng.uniform(-4.5, 4.5))
        roll_deg = float(rng.uniform(-3.8, 3.8))
    else:
        sign_r = -1.0 if rng.random() < 0.5 else 1.0
        roll_deg = float(sign_r * rng.uniform(6.0, 16.5))
        pitch_deg = float(rng.uniform(-16.0, 16.0))

    homography = compute_homography_matrix(
        src_w=src_w,
        src_h=src_h,
        dst_size=dst_size,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        zoom_ratio=zoom_ratio,
        center_xy=center_xy,
    )
    warped = cv2.warpPerspective(
        clean_bgr,
        homography,
        (dst_size, dst_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    src_mask = np.full((src_h, src_w), 255, dtype=np.uint8)
    valid_mask = cv2.warpPerspective(
        src_mask,
        homography,
        (dst_size, dst_size),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if np.any(valid_mask < 255):
        blurred = cv2.GaussianBlur(warped, (11, 11), sigmaX=4.0)
        alpha = cv2.GaussianBlur(valid_mask.astype(np.float32) / 255.0, (9, 9), sigmaX=2.5)[:, :, None]
        warped = np.clip(warped.astype(np.float32) * alpha + blurred.astype(np.float32) * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)

    def _proj_pt(nx: float, ny: float) -> tuple[float, float]:
        pt = np.array([nx * src_w, ny * src_h, 1.0], dtype=np.float64)
        tp = homography @ pt
        w_div = max(1e-6, float(tp[2]))
        return float(tp[0] / w_div) / dst_size, float(tp[1] / w_div) / dst_size

    tx_top, ty_top = _proj_pt(cx0, top_y0)
    tx_bot, ty_bot = _proj_pt(cx0, foot_y0)
    cx_contact, cy_contact = _proj_pt(contact_xy0[0], contact_xy0[1])

    vis_top = float(np.clip(ty_top, 0.03, 0.80))
    vis_bot = float(np.clip(ty_bot, vis_top + 0.16, 0.985))
    vis_h = float(np.clip(vis_bot - vis_top, 0.16, 0.95))
    vis_cy = 0.5 * (vis_top + vis_bot)
    vis_cx = float(np.clip(0.5 * (tx_top + tx_bot), 0.14, 0.86))

    acx, acy, ah = clamp_anchor_target((vis_cx, vis_cy, vis_h))
    resolved_foot_y = float(np.clip(acy + 0.5 * ah, 0.54, 0.99))

    # Determine true optical shot_scale after homography crop
    if base_shot_scale == "PORTRAIT_CLOSEUP" or ty_bot > 1.34 or (affordance == "CLUTTER_RESCUE" and zoom_ratio >= 1.75):
        shot_scale = "PORTRAIT_CLOSEUP"
    elif base_shot_scale == "HALF_BODY" or ty_bot > 1.04:
        shot_scale = "HALF_BODY"
    else:
        shot_scale = "FULL_BODY"

    if ah < 0.36:
        distance_bucket = "FAR"
    elif ah <= 0.62:
        distance_bucket = "MID"
    else:
        distance_bucket = "NEAR"

    return {
        "warped_bgr": warped,
        "anchor": (acx, acy, ah),
        "foot_y": resolved_foot_y,
        "contact_xy": (
            float(np.clip(cx_contact, 0.06, 0.94)),
            float(np.clip(cy_contact, 0.10, 0.98)),
        ),
        "shot_scale": shot_scale,
        "distance_bucket": distance_bucket,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "zoom_ratio": zoom_ratio,
    }


def build_v10_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    views_per_source: int = 3,
    seed: int = 202610,
) -> dict[str, Any]:
    """Execute full anti-leakage v10 dataset build on MPS/CUDA/CPU."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    taxonomy = load_taxonomy(taxonomy_path)

    raw_index_path = data_dir / "raw_index.jsonl"
    raw_records = [
        json.loads(line)
        for line in raw_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Deduplicate exact source_image_id entries first
    deduped: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    for rec in raw_records:
        sid = str(rec["source_image_id"])
        if sid not in seen_sids and (data_dir / rec["rel_path"]).is_file():
            seen_sids.add(sid)
            deduped.append(rec)
    LOGGER.info("Loaded %d valid unique raw images from %s", len(deduped), raw_index_path)

    # 1. Compute 64-bit perceptual dHash for every image and lock anti-leakage splits FIRST!
    dhashes_list: list[int] = []
    for rec in deduped:
        bgr = cv2.imread(str(data_dir / rec["rel_path"]))
        dhashes_list.append(compute_dhash_bgr(bgr) if bgr is not None else 0)
    dhashes_u64 = np.asarray([h & 0xFFFFFFFFFFFFFFFF for h in dhashes_list], dtype=np.uint64)

    split_indices, cluster_ids, min_cross_hamming = cluster_and_split_records_anti_leakage(
        records=deduped,
        dhashes_u64=dhashes_u64,
        max_intra_cluster_hamming=8,
        seed=seed,
    )

    splits_payload = {
        sp: [str(deduped[i]["source_image_id"]) for i in idxs]
        for sp, idxs in split_indices.items()
    }
    splits_v10_meta = {
        "seed": seed,
        "max_intra_cluster_hamming": 8,
        "verified_min_cross_split_dhash_hamming": min_cross_hamming,
        "split_source_counts": {k: len(v) for k, v in splits_payload.items()},
        "splits": splits_payload,
        "dhashes_by_split": {
            sp: [format_dhash_hex(int(dhashes_u64[i])) for i in idxs]
            for sp, idxs in split_indices.items()
        },
    }
    (data_dir / "splits.json").write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")
    (data_dir / "splits_v10.json").write_text(json.dumps(splits_v10_meta, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Locked anti-leakage splits FIRST: train=%d, val=%d, test=%d | min_cross_split_dhash_hamming=%d (>=9 required)",
        len(splits_payload["train"]),
        len(splits_payload["val"]),
        len(splits_payload["test"]),
        min_cross_hamming,
    )

    # 2. Extract FasterRCNN + MiDaS_small teacher cues on clean inpainted backgrounds
    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else torch.device("cpu"))
    )
    cache_path = data_dir / "v10_vision_teacher_cache.json"
    teacher_meta = extract_vision_teacher_cache(deduped, data_dir=data_dir, cache_path=cache_path, device=device)

    # 3. Fit Depth-to-Scale Teacher STRICTLY on `train` real-human standing records!
    depth_teacher, teacher_stats = fit_depth_scale_teacher_on_train_only(
        train_indices=split_indices["train"],
        val_indices=split_indices["val"],
        teacher_meta=teacher_meta,
    )

    # 4. Synthesize multi-distance samples into train/val/test manifests
    manifests_dir = data_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    all_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    total_samples = 0

    for split_name in ("train", "val", "test"):
        split_dir = data_dir / "samples" / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifests_dir / f"{split_name}.jsonl"

        with manifest_path.open("w", encoding="utf-8") as mf:
            for rec_idx in split_indices[split_name]:
                src_rec = deduped[rec_idx]
                t_meta = teacher_meta[rec_idx]
                bgr = cv2.imread(str(data_dir / src_rec["rel_path"]))
                if bgr is None:
                    continue

                if t_meta["has_real_human"]:
                    clean_bgr = inpaint_persons(bgr, t_meta["person_bboxes_xyxy"])
                else:
                    clean_bgr = bgr

                resolved = resolve_scene_affordance_and_source_target(
                    rec=src_rec,
                    meta=t_meta,
                    depth_teacher=depth_teacher,
                    taxonomy=taxonomy,
                    rng=rng,
                )
                scene_class = str(src_rec["scene_class"])
                scene_index = int(taxonomy.scene_to_index[scene_class])
                subject_group = str(resolved["subject_group"])
                subject_group_code = int(taxonomy.subject_groups[subject_group])
                affordance = str(resolved["affordance"])
                affordance_index = int(AFFORDANCE_TO_INDEX[affordance])
                source_image_id = str(src_rec["source_image_id"])

                for view_idx in range(views_per_source):
                    proj = project_view_and_targets(
                        clean_bgr=clean_bgr,
                        anchor0=resolved["anchor0"],
                        contact_xy0=resolved["contact_xy0"],
                        base_shot_scale=resolved["base_shot_scale"],
                        affordance=affordance,
                        view_idx=view_idx,
                        rng=rng,
                        dst_size=OUTPUT_IMAGE_SIZE,
                    )
                    shot_scale = str(proj["shot_scale"])
                    shot_scale_index = int(taxonomy.shot_scales[shot_scale]["index"])
                    shot_scale_hint = float(taxonomy.shot_scales[shot_scale]["hint_code"])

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
                            0.5 * (float(primary_pose["ideal_zoom_range"][0]) + float(primary_pose["ideal_zoom_range"][1])),
                            0.5,
                            2.8,
                        )
                    )
                    pitch_deg = float(proj["pitch_deg"])
                    roll_deg = float(proj["roll_deg"])
                    zoom_ratio = float(proj["zoom_ratio"])
                    acx, acy, ah = proj["anchor"]
                    cx_c, cy_c = proj["contact_xy"]

                    delta_pitch_deg = round(float(ideal_pitch - pitch_deg), 4)
                    delta_roll_deg = round(float(-roll_deg), 4)
                    delta_zoom_log2 = round(float(math.log2(ideal_zoom / zoom_ratio)), 4)

                    filter_index = assign_filter_index(proj["warped_bgr"], scene_class, shot_scale, rng)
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
                        proj["warped_bgr"],
                        [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
                    )

                    row = {
                        "sample_id": sample_id,
                        "source_image_id": source_image_id,
                        "leakage_cluster_id": cluster_ids[rec_idx],
                        "dhash_hex": format_dhash_hex(int(dhashes_u64[rec_idx])),
                        "source_dataset": str(src_rec["source_dataset"]),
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
                        "foot_y_target": round(float(proj["foot_y"]), 5),
                        "body_h_target": round(float(ah), 5),
                        "affordance_index": affordance_index,
                        "affordance": affordance,
                        "contact_xy_target": [round(cx_c, 5), round(cy_c, 5)],
                        "is_inpainted": bool(t_meta["has_real_human"]),
                        "is_real_human_gt": bool(resolved["is_real_human_gt"]),
                        "distance_bucket": str(proj["distance_bucket"]),
                        "applied_pitch_deg": round(pitch_deg, 4),
                        "applied_roll_deg": round(roll_deg, 4),
                        "applied_zoom_ratio": round(zoom_ratio, 4),
                    }
                    mf.write(json.dumps(row) + "\n")
                    all_rows[split_name].append(row)
                    total_samples += 1

                    if total_samples % 2500 == 0:
                        LOGGER.info("Synthesized %d v10 samples (split=%s)", total_samples, split_name)

    flat = all_rows["train"] + all_rows["val"] + all_rows["test"]
    heights = np.asarray([float(r["body_h_target"]) for r in flat], dtype=np.float32)
    summary = {
        "version": "v10_metric_depth_and_object_contact",
        "total_source_images": len(deduped),
        "total_samples": len(flat),
        "verified_min_cross_split_dhash_hamming": min_cross_hamming,
        "split_source_counts": {k: len(v) for k, v in splits_payload.items()},
        "split_sample_counts": {k: len(v) for k, v in all_rows.items()},
        "real_human_gt_sample_counts": {
            sp: sum(1 for r in rows if r["is_real_human_gt"]) for sp, rows in all_rows.items()
        },
        "distance_bucket_counts": dict(Counter(r["distance_bucket"] for r in flat)),
        "affordance_counts": dict(Counter(r["affordance"] for r in flat)),
        "body_h_quantiles": {
            "min": round(float(np.min(heights)), 4),
            "p10": round(float(np.percentile(heights, 10)), 4),
            "p25": round(float(np.percentile(heights, 25)), 4),
            "p50": round(float(np.percentile(heights, 50)), 4),
            "p75": round(float(np.percentile(heights, 75)), 4),
            "p90": round(float(np.percentile(heights, 90)), 4),
            "max": round(float(np.max(heights)), 4),
        },
        "depth_teacher_stats": teacher_stats,
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    eda_path = artifacts_dir / "data_eda_v10_summary.json"
    eda_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("v10 dataset build complete! Summary -> %s\n%s", eda_path, json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--views-per-source", type=int, default=3)
    parser.add_argument("--seed", type=int, default=202610)
    args = parser.parse_args()
    build_v10_dataset(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        taxonomy_path=args.taxonomy_path,
        views_per_source=args.views_per_source,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
