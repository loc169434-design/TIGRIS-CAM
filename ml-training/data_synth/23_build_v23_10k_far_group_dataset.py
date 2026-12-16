"""Stage 2 v23 Dataset Builder: +1,850+ Brand-New Creative Commons Photos (10,650+ Total Unique CC Milestone)
& Far-Depth Log-Scale + HIM/DUO Group-Balanced + Handheld Roll-Tilt Dataset (22 Scenes x 104 Poses x 16 Rulers).

Targets the 3 exact bottlenecks found in `eval_v22_rl_benchmark.json` while keeping taxonomy locked at
`22` scenes x `104` poses x `16` metric rulers (100% warm-start compatible with `v22`, zero Android changes):

1. **2-Shard & 6-Index Cross-Deduplication + Automatic Wikimedia Commons Top-Up (`>= 1,850` brand-new v23 CC photos)**:
   - Merges:
     * `open_media/v23_shard_far/shard_v23_far_index.jsonl` (wide / far-distance `6m..15m` perspective scenes)
     * `open_media/v23_shard_him_duo/shard_v23_him_duo_index.jsonl` (high-affordance prop, `HIM`, `DUO`, evening/indoor)
   - Cross-deduplicates every candidate across both shards AND against ALL SIX prior indices:
     `raw_index.jsonl`, `v18_scenic_index.jsonl`, `v19_holiday_index.jsonl`,
     `v20_merged_1000plus_index.jsonl`, `v21_merged_1000plus_index.jsonl`, and `v22_merged_2500plus_index.jsonl`
     plus all existing manifests by `source_image_id`, `commons_pageid`, disk `sha1`, and `64-bit dHash >= 8`.
   - Automatically tops up fresh Creative Commons Wikimedia photos into `open_media/v23_topup/images/`
     if net cross-deduplicated count `< 1,860`.
   - Crosses **`10,650+` total unique CC photos on disk** (`> 16,000` total unique sources) and writes
     `data/open_media/v23_merged_2000plus_index.jsonl`.

2. **Zero-Leakage Stratified Partitioning & Optically Consistent Multi-Regime View Synthesis**:
   - Leaves `test.jsonl`, `test_v18_scenic.jsonl`, `test_v19_holiday_beach.jsonl`,
     `test_v20_1000plus_holdout.jsonl`, `test_v21_1000plus_holdout.jsonl`, and `test_v22_hard_holdout.jsonl`
     **100% untouched on disk**.
   - Splits `>= 1,850` new `v23` CC photos strictly by `source_image_id` (`commons_pageid`, `sha1`, `dHash >= 8`):
     * **160 unseen `v23` CC photos** (`320` views explicitly stratified across `FAR` `6m..12m` depth `h_gt in 0.17..0.30`,
       `MID`, `NEAR`, `HIM` & `DUO` & `HER` & `CREW`, handheld tilted `|roll| in 9°..16°`, and steep ground/sky angles)
       -> `manifests/test_v23_10k_holdout.jsonl`.
     * **100 unseen `v23` CC photos** (`200` views stratified across `FAR`, `HIM`/`DUO`, tilted `roll`, and extreme pitch)
       -> appended to `manifests/val.jsonl`.
     * **Remaining `>= 1,590` unseen `v23` CC photos** (`~15,000+` views with **35% dedicated `FAR` distance views
       `h_gt in 0.17..0.31`**, **`1.5x` enriched `HIM` & `DUO` subject-group views**, and **`20%` handheld roll-tilt
       views `roll in [-16°, +16°]`**, plus pose/scene balance top-up so all 104 poses have `>= 1,250` positives)
       -> appended to `manifests/train.jsonl` (`~114,500+` rows).
   - Writes `ml-training/artifacts/data_eda_v23_summary.json` with exhaustive zero-leakage & 10,650+ CC proofs.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.paths import ML_TRAINING_ROOT, REPO_ROOT, resolve_ml_dir
from common.timing import ElapsedLogger, ensure_ssl_certs
from data_synth.core import (
    SAMPLE_JPEG_QUALITY,
    Taxonomy,
    build_telemetry,
    clamp_anchor_target,
    compute_dhash_bgr,
    format_dhash_hex,
    load_taxonomy,
    warp_and_crop_view,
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
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"

_vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
_v15_mod = importlib.import_module("data_synth.12_build_v15_depth_mirror_dataset")
_v16_mod = importlib.import_module("data_synth.13_build_v16_hard_mining_dataset")
_v19_mod = importlib.import_module("data_synth.16_build_v19_holiday_tet_beach_dataset")
_v20_mod = importlib.import_module("data_synth.18_build_v20_1000plus_rl_dataset")
_v22_mod = importlib.import_module("data_synth.22_build_v22_8500cc_deadzone_dataset")

PoliteRateLimiter = _vn_mod.PoliteRateLimiter
_create_http_session = _vn_mod._create_http_session
_request_with_backoff = _vn_mod._request_with_backoff
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

optical_center_crop_224 = _v15_mod.optical_center_crop_224
validate_v15_manifest_quality = _v15_mod.validate_v15_manifest_quality
synthesize_natural_mirror_frame_224 = _v16_mod.synthesize_natural_mirror_frame_224
assign_v19_filter_index = _v19_mod.assign_v19_filter_index
compute_v19_pose_targets = _v19_mod.compute_v19_pose_targets

V20_EXCLUDE_SUBSTRINGS = _v20_mod.V20_EXCLUDE_SUBSTRINGS
_affordance_for_scene = _v20_mod._affordance_for_scene
_crop_and_resize_224 = _v20_mod._crop_and_resize_224
_hamilton_apportion = _v20_mod._hamilton_apportion
_infer_v20_cc_rulers = _v20_mod._infer_v20_cc_rulers
_is_valid_cc_license_str = _v20_mod._is_valid_cc_license_str
_min_cross_array_hamming_u64 = _v20_mod._min_cross_array_hamming_u64
_min_hamming_u64 = _v20_mod._min_hamming_u64
_normalize_scene_class = _v20_mod._normalize_scene_class
_parse_dhash_int = _v20_mod._parse_dhash_int
_parse_pageid = _v20_mod._parse_pageid
_read_raw_jsonl = _v20_mod._read_raw_jsonl
_sync_rulers_with_primary_pose = _v20_mod._sync_rulers_with_primary_pose
_write_jsonl = _v20_mod._write_jsonl
compute_v20_pleasing_anchor_224 = _v20_mod.compute_v20_pleasing_anchor_224

POSE_GROUND_SOLO = _v22_mod.POSE_GROUND_SOLO
POSE_GROUND_DUO = _v22_mod.POSE_GROUND_DUO
POSE_GROUND_CREW = _v22_mod.POSE_GROUND_CREW
POSE_GROUND_HIGH_LOOK = _v22_mod.POSE_GROUND_HIGH_LOOK
POSE_SKY_SOLO = _v22_mod.POSE_SKY_SOLO
_optical_ground_downward_crop_224 = _v22_mod._optical_ground_downward_crop_224
_optical_sky_upward_crop_224 = _v22_mod._optical_sky_upward_crop_224
_select_sky_halfbody_pose_for_scene = _v22_mod._select_sky_halfbody_pose_for_scene
_parse_all_record_dhashes = _v22_mod._parse_all_record_dhashes
_compute_disk_hash_entry = _v22_mod._compute_disk_hash_entry

LOGGER = ElapsedLogger("tigris.data_synth.v23")

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MAX_FALLBACK_BYTES = 3_500_000
MIN_NEW_V23_CC_PHOTOS = 1860
HARD_MIN_NEW_V23_CC_PHOTOS = 1850
TOPUP_TARGET_V23_CC_PHOTOS = 1910
HOLDOUT_TEST_PHOTO_COUNT = 160
VAL_NEW_PHOTO_COUNT = 100
MIN_POSE_POSITIVES_V23 = 1270
MIN_SCENE_TRAIN_ROWS_V23 = 2300
MIN_DHASH_HAMMING = 8

CANONICAL_RULER_M_BY_IDX: tuple[float, ...] = (
    3.20,  # concrete_utility_pole
    2.80,  # street_lamp_post
    2.10,  # doorway_entrance
    1.35,  # ground_window_shutter
    1.45,  # stair_riser_flight
    1.05,  # balcony_railing_ledge
    0.55,  # low_wall_curb_bench
    1.12,  # scooter_motorbike
    1.00,  # bicycle_frame
    1.48,  # car_vehicle
    0.82,  # standard_chair_bench
    0.42,  # low_sidewalk_stool
    0.75,  # cafe_work_table
    1.65,  # crosswalk_stripe_band
    2.25,  # full_length_mirror
    1.60,  # potted_plant_planter
)

SHARD_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "v23_shard_far",
        (
            "open_media/v23_shard_far/shard_v23_far_index.jsonl",
            "open_media/v23_shard_far/shard_far_index.jsonl",
        ),
    ),
    (
        "v23_shard_him_duo",
        (
            "open_media/v23_shard_him_duo/shard_v23_him_duo_index.jsonl",
            "open_media/v23_shard_him_duo/shard_him_duo_index.jsonl",
        ),
    ),
)

V23_TOPUP_QUERIES: dict[str, tuple[str, ...]] = {
    "open_plaza": (
        "grand civic square architecture wide view",
        "museum forecourt pedestrian plaza",
        "fountain square tiled esplanade",
        "cathedral plaza wide courtyard",
    ),
    "waterfront_beach": (
        "wide sandy bay headland coast",
        "long ocean beach distant surf",
        "harbor esplanade wide sea horizon",
        "coastal cove wide shoreline",
    ),
    "mountain_scenic_view": (
        "wide alpine valley overlook panorama",
        "highland tea plantation mountain vista",
        "distant mountain ridge scenic terrace",
    ),
    "festive_holiday_tet": (
        "outdoor Christmas tree town square plaza",
        "Lunar New Year lantern avenue wide",
        "festival temple courtyard decorations",
    ),
    "corridor_arch": (
        "long receding stone colonnade",
        "deep cloister arcade vaulted walkway",
        "covered promenade pillars perspective",
    ),
    "stairs_steps": (
        "grand outdoor stone staircase plaza",
        "long hillside stepped alley",
        "amphitheater stone steps wide",
    ),
    "street_walkway": (
        "receding cobblestone boulevard pedestrian",
        "wide tree lined pedestrian avenue",
        "historic alley vanishing point",
    ),
    "crosswalk_intersection": (
        "wide urban avenue zebra crossing",
        "multi lane city intersection crosswalk",
    ),
    "park_foliage": (
        "wide tree lined park avenue lawn",
        "botanical park vista pathway",
    ),
    "garden_flowers": (
        "formal parterre flower garden path",
        "wide blossom garden promenade",
    ),
    "wall_facade": (
        "long colonial building facade street",
        "heritage shophouse row architecture",
    ),
    "vehicle_motorbike_side": (
        "classic sedan parked city curb",
        "cafe racer motorcycle parked street",
        "vintage scooter parked brick wall",
    ),
    "cafe_table": (
        "specialty coffee bar wooden counter",
        "industrial bistro tables outdoor patio",
        "roastery cafe wooden tables stools",
    ),
    "bookstore_workspace": (
        "library wooden study table bookshelves",
        "coworking wooden desk reading lounge",
    ),
    "rooftop_skyline": (
        "rooftop lounge overlooking skyscrapers",
        "urban observation deck skyline sunset",
    ),
    "railing_balcony": (
        "iron bridge railing river view",
        "stone balcony terrace harbor overlook",
    ),
    "tree_pole_pillar": (
        "cast iron street lamp post sidewalk",
        "architectural stone columns walkway",
    ),
    "doorway_shopfront": (
        "tailor boutique wooden storefront door",
        "gallery timber entrance brick facade",
    ),
    "mirror_elevator_indoor": (
        "modern hotel elevator lobby mirror",
        "boutique dressing mirror interior",
    ),
    "ledge_bench": (
        "stone promenade bench courtyard",
        "museum garden wooden bench ledge",
    ),
    "indoor_window": (
        "industrial loft cafe large window seat",
        "conservatory wooden window daylight",
    ),
    "night_city": (
        "illuminated downtown evening crosswalk",
        "neon night riverside promenade lights",
    ),
}


def _is_v23_row(rec: dict[str, Any]) -> bool:
    ds = str(rec.get("source_dataset", ""))
    sid = str(rec.get("source_image_id", ""))
    return ds.startswith("v23_") or sid.startswith("v23_") or bool(rec.get("is_v23_synth"))


def _is_vn_title_blob(title_blob: str) -> bool:
    low = title_blob.lower()
    if "vietnam" in low:
        return True
    return any(
        vn_kw in low
        for vn_kw in (
            "tet",
            "aodai",
            "ao dai",
            "hoi an",
            "hanoi",
            "saigon",
            "ho chi minh",
            "hue",
            "phu quoc",
            "da nang",
            "nha trang",
            "con dao",
            "mui ne",
            "da lat",
            "sapa",
            "ha giang",
            "mu cang chai",
        )
    )


def _resolve_v23_shard_image_path(rec: dict[str, Any], shard_index_path: Path, data_dir: Path) -> Path | None:
    shard_dir = shard_index_path.parent
    raw_p = str(
        rec.get("image_rel_path")
        or rec.get("rel_path")
        or rec.get("local_path")
        or rec.get("image_path")
        or ""
    ).strip()
    candidates: list[Path] = []
    if raw_p:
        p = Path(raw_p)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.extend(
                [
                    data_dir / p,
                    shard_dir / p,
                    data_dir / "open_media" / p,
                    REPO_ROOT / p,
                    ML_TRAINING_ROOT / p,
                    shard_dir / "images" / p.name,
                    shard_dir / "images_640" / p.name,
                ]
            )
    sid = str(rec.get("source_image_id", "")).strip()
    pid = _parse_pageid(rec)
    for stem in filter(None, [sid, f"v23_cc_{pid}" if pid else ""]):
        for sub in ("images", "images_640", "images_224"):
            for ext in (".jpg", ".jpeg", ".png"):
                candidates.append(shard_dir / sub / f"{stem}{ext}")
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def _collect_baseline_fingerprints_v23(data_dir: Path) -> dict[str, Any]:
    """Load ALL SIX prior indices (`raw`, `v18`, `v19`, `v20`, `v21`, `v22`) + non-v23 manifests & disk hashes."""
    raw_rows = _read_raw_jsonl(data_dir / "raw_index.jsonl")
    if not raw_rows:
        raw_rows = _read_raw_jsonl(data_dir / "open_media" / "raw_index.jsonl")

    v18_rows = _read_raw_jsonl(data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl")
    if not v18_rows:
        v18_rows = _read_raw_jsonl(data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl")

    v19_rows = _read_raw_jsonl(data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl")
    v20_rows = _read_raw_jsonl(data_dir / "open_media" / "v20_merged_1000plus_index.jsonl")
    v21_rows = _read_raw_jsonl(data_dir / "open_media" / "v21_merged_1000plus_index.jsonl")
    v22_rows = _read_raw_jsonl(data_dir / "open_media" / "v22_merged_2500plus_index.jsonl")

    sid_to_img: dict[str, Path] = {}
    sid_to_pageid: dict[str, int] = {}
    sid_to_sha1: dict[str, str] = {}
    sid_to_dhash: dict[str, int] = {}
    sid_to_dataset: dict[str, str] = {}
    extra_dhashes: set[int] = set()

    for r in raw_rows:
        sid = str(r["source_image_id"])
        sid_to_dataset[sid] = str(r.get("source_dataset", "raw"))
        rel = r.get("rel_path") or r.get("image_rel_path")
        if rel:
            sid_to_img[sid] = data_dir / str(rel)
        pid = _parse_pageid(r)
        if pid is not None and not sid.startswith(("coco_", "sun397_")):
            sid_to_pageid[sid] = pid
        if r.get("sha1"):
            sid_to_sha1[sid] = str(r["sha1"])
        dh = _parse_dhash_int(r)
        if dh is not None:
            sid_to_dhash[sid] = dh
        extra_dhashes.update(_parse_all_record_dhashes(r))

    for r in v18_rows + v19_rows + v20_rows + v21_rows + v22_rows:
        sid = str(r["source_image_id"])
        sid_to_dataset[sid] = str(r.get("source_dataset", "cc_prev"))
        rel = r.get("image_rel_path") or r.get("rel_path")
        if rel:
            sid_to_img[sid] = data_dir / str(rel)
        pid = _parse_pageid(r)
        if pid is not None:
            sid_to_pageid[sid] = pid
        if r.get("sha1"):
            sid_to_sha1[sid] = str(r["sha1"])
        dh = _parse_dhash_int(r)
        if dh is not None:
            sid_to_dhash[sid] = dh
        extra_dhashes.update(_parse_all_record_dhashes(r))

    manifests_dir = data_dir / "manifests"
    active_non_v23_sids: set[str] = set()
    for mname in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
        "test_v21_1000plus_holdout.jsonl",
        "test_v22_hard_holdout.jsonl",
    ):
        for r in _read_raw_jsonl(manifests_dir / mname):
            if _is_v23_row(r):
                continue
            sid = str(r["source_image_id"])
            active_non_v23_sids.add(sid)
            dh = _parse_dhash_int(r)
            if dh is not None:
                extra_dhashes.add(dh)
                sid_to_dhash.setdefault(sid, dh)
            pid = _parse_pageid(r)
            if pid is not None and not sid.startswith(("coco_", "sun397_")):
                sid_to_pageid.setdefault(sid, pid)

    disk_tasks = list(sid_to_img.items())
    disk_dhashes: set[int] = set()
    missing_prev_cc_files = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for sid, disk_sha1, disk_dh in pool.map(_compute_disk_hash_entry, disk_tasks):
            if disk_sha1 is None:
                if sid in active_non_v23_sids and not sid.startswith(("coco_", "sun397_")):
                    missing_prev_cc_files += 1
                continue
            sid_to_sha1[sid] = disk_sha1
            if disk_dh is not None:
                sid_to_dhash[sid] = disk_dh
                disk_dhashes.add(disk_dh)

    all_dhashes = set(sid_to_dhash.values()) | extra_dhashes | disk_dhashes

    legacy_pruned_cc = {
        sid
        for sid in (set(sid_to_dataset.keys()) - active_non_v23_sids)
        if sid.startswith(("v18_cc_", "v19_cc_"))
    }
    v10_v17_cc_count = sum(
        1
        for sid, ds in sid_to_dataset.items()
        if ds in {"vietnam_open", "vnasia_commons"} or sid.startswith(("vnopen_", "vnasia_"))
    )

    LOGGER.info(
        "Loaded v23 baseline fingerprints: %d source IDs (raw=%d, v18=%d, v19=%d, v20=%d, v21=%d, v22=%d, pruned=%d), "
        "%d pageids, %d sha1s, %d 64-bit dHashes (missing_prev_cc=%d)",
        len(sid_to_dataset),
        len(raw_rows),
        len(v18_rows),
        len(v19_rows),
        len(v20_rows),
        len(v21_rows),
        len(v22_rows),
        len(legacy_pruned_cc),
        len(set(sid_to_pageid.values())),
        len(set(sid_to_sha1.values())),
        len(all_dhashes),
        missing_prev_cc_files,
    )
    return {
        "raw_count": len(raw_rows),
        "v10_v17_cc_count": v10_v17_cc_count,
        "v18_count": len(v18_rows),
        "v19_count": len(v19_rows),
        "v20_count": len(v20_rows),
        "v21_count": len(v21_rows),
        "v22_count": len(v22_rows),
        "legacy_pruned_cc_count": len(legacy_pruned_cc),
        "missing_prev_cc_files": missing_prev_cc_files,
        "sid_to_pageid": sid_to_pageid,
        "sid_to_sha1": sid_to_sha1,
        "sid_to_dhash": sid_to_dhash,
        "seen_sids": set(sid_to_dataset.keys()) | active_non_v23_sids,
        "seen_pageids": set(sid_to_pageid.values()),
        "seen_sha1s": set(sid_to_sha1.values()),
        "seen_dhashes": all_dhashes,
    }


def _topup_v23_commons_if_needed(
    data_dir: Path,
    accepted: list[dict[str, Any]],
    seen_sids: set[str],
    seen_pageids: set[int],
    seen_sha1s: set[str],
    seen_dhashes_list: list[int],
    target_total: int = TOPUP_TARGET_V23_CC_PHOTOS,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch top-up Creative Commons Wikimedia photos into `v23_topup/images/` whenever `< 1,860`."""
    if len(accepted) >= MIN_NEW_V23_CC_PHOTOS:
        return accepted, 0

    ensure_ssl_certs()
    topup_dir = data_dir / "open_media" / "v23_topup" / "images"
    topup_dir.mkdir(parents=True, exist_ok=True)

    added_topup = 0
    session = _create_http_session()
    limiter = PoliteRateLimiter(min_interval_sec=0.22)
    cand_pageids: set[int] = set(seen_pageids)
    pool_u64 = np.array(seen_dhashes_list, dtype=np.uint64)

    for gsr_offset in (0, 50, 100, 150):
        if len(accepted) >= target_total:
            break
        need_total = max(1, target_total - len(accepted))
        LOGGER.info(
            "v23 cross-dedup count=%d (< %d). Fetching >= %d top-up CC Wikimedia photos (offset=%d) into %s...",
            len(accepted),
            MIN_NEW_V23_CC_PHOTOS,
            need_total,
            gsr_offset,
            topup_dir,
        )
        scene_counts = Counter(str(r["scene_class"]) for r in accepted)
        ordered_scenes = sorted(SCENE_CLASSES, key=lambda sc: (scene_counts[sc], sc))
        candidates: list[dict[str, Any]] = []

        for sc in ordered_scenes:
            if len(candidates) >= need_total * 4:
                break
            for q in V23_TOPUP_QUERIES.get(sc, (sc.replace("_", " "),)):
                if len(candidates) >= need_total * 4:
                    break
                limiter.wait()
                params: dict[str, Any] = {
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": f"{q} filetype:bitmap",
                    "gsrnamespace": 6,
                    "gsrlimit": 50,
                    "prop": "imageinfo|categories",
                    "cllimit": "max",
                    "iiprop": "url|size|mime|extmetadata",
                    "iiurlwidth": 640,
                }
                if gsr_offset > 0:
                    params["gsroffset"] = gsr_offset
                resp = _request_with_backoff(session, COMMONS_API_URL, params=params, timeout=16.0)
                if resp is None:
                    continue
                try:
                    payload = resp.json()
                except ValueError:
                    continue
                pages = payload.get("query", {}).get("pages", {})
                for page_key, page in pages.items():
                    try:
                        pageid = int(page.get("pageid", page_key))
                    except (TypeError, ValueError):
                        continue
                    if pageid <= 0 or pageid in cand_pageids:
                        continue
                    title = str(page.get("title", ""))
                    cats = [
                        str(c.get("title", "")).removeprefix("Category:")
                        for c in (page.get("categories") or [])
                    ]
                    blob = f"{title} " + " ".join(cats)
                    if not is_clean_scene_text(blob):
                        continue
                    low = strip_accents_lower(blob)
                    if any(bad in low for bad in V20_EXCLUDE_SUBSTRINGS):
                        continue
                    infos = page.get("imageinfo") or []
                    if not infos:
                        continue
                    info = infos[0]
                    mime = str(info.get("mime", "")).lower()
                    if mime not in ALLOWED_MIMES:
                        continue
                    orig_w = int(info.get("width", 0) or 0)
                    orig_h = int(info.get("height", 0) or 0)
                    if min(orig_w, orig_h) < 256:
                        continue
                    ext = info.get("extmetadata") or {}
                    lic_short = str((ext.get("LicenseShortName") or {}).get("value", "")).strip()
                    usage_terms = str((ext.get("UsageTerms") or {}).get("value", "")).strip()
                    lic_text = lic_short or usage_terms or "CC"
                    if not _is_valid_cc_license_str(lic_text):
                        continue
                    artist = re.sub(
                        r"<[^>]+>",
                        "",
                        str((ext.get("Artist") or {}).get("value", "Wikimedia Commons")),
                    ).strip()[:120]
                    dl_url = info.get("thumburl") or (
                        info.get("url") if 0 < int(info.get("size", 0) or 0) <= MAX_FALLBACK_BYTES else None
                    )
                    if not dl_url:
                        continue
                    cand_pageids.add(pageid)
                    candidates.append(
                        {
                            "scene_class": sc,
                            "commons_pageid": pageid,
                            "title": title,
                            "categories": cats[:12],
                            "query": q,
                            "license": lic_text,
                            "artist": artist,
                            "download_url": str(dl_url),
                        }
                    )

        def _dl_one(cand: dict[str, Any]) -> tuple[dict[str, Any], bytes] | None:
            dl_sess = _create_http_session()
            r = _request_with_backoff(dl_sess, cand["download_url"], params=None, max_retries=3, timeout=15.0)
            if r is None or not r.content:
                return None
            return cand, r.content

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(_dl_one, c) for c in candidates]
            for fut in as_completed(futures):
                if len(accepted) >= target_total:
                    break
                res = fut.result()
                if res is None:
                    continue
                cand, raw_bytes = res
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None or min(bgr.shape[:2]) < 256:
                    continue
                ih, iw = bgr.shape[:2]
                if max(ih, iw) > 640:
                    scale = 640.0 / float(max(ih, iw))
                    nw, nh = max(256, int(round(iw * scale))), max(256, int(round(ih * scale)))
                    bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    continue
                jpg_bytes = enc.tobytes()
                sha1 = hashlib.sha1(jpg_bytes).hexdigest()
                if sha1 in seen_sha1s:
                    continue
                bgr_dec = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr_dec is None:
                    continue
                dh_raw = compute_dhash_bgr(bgr_dec)
                dh_224 = compute_dhash_bgr(_crop_and_resize_224(bgr_dec))
                if (
                    _min_hamming_u64(dh_raw, pool_u64) < MIN_DHASH_HAMMING
                    or _min_hamming_u64(dh_224, pool_u64) < MIN_DHASH_HAMMING
                ):
                    continue

                pageid = int(cand["commons_pageid"])
                if pageid in seen_pageids:
                    continue
                sid = f"v23_topup_cc_{pageid}"
                if sid in seen_sids:
                    continue
                rel_path = f"open_media/v23_topup/images/{sid}.jpg"
                (data_dir / rel_path).write_bytes(jpg_bytes)

                seen_sids.add(sid)
                seen_pageids.add(pageid)
                seen_sha1s.add(sha1)
                seen_dhashes_list.extend([dh_raw, dh_224])
                pool_u64 = np.array(seen_dhashes_list, dtype=np.uint64)

                accepted.append(
                    {
                        "source_image_id": sid,
                        "source_dataset": "v23_wikimedia_10k_far_group",
                        "shard_origin": "v23_topup",
                        "scene_class": str(cand["scene_class"]),
                        "commons_pageid": pageid,
                        "title": str(cand["title"]),
                        "categories": list(cand["categories"]),
                        "query": str(cand["query"]),
                        "license": str(cand["license"]),
                        "artist": str(cand["artist"]),
                        "width": int(bgr_dec.shape[1]),
                        "height": int(bgr_dec.shape[0]),
                        "sha1": sha1,
                        "dhash_hex": format_dhash_hex(dh_raw),
                        "dhash_224_hex": format_dhash_hex(dh_224),
                        "image_rel_path": rel_path,
                    }
                )
                added_topup += 1

    LOGGER.info("Added %d top-up CC Wikimedia photos (new v23 total=%d)", added_topup, len(accepted))
    return accepted, added_topup


def merge_and_deduplicate_v23_shards(
    data_dir: Path,
    baseline: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cross-deduplicate `v23_shard_far` + `v23_shard_him_duo` against `raw`, `v18`, `v19`, `v20`, `v21`, `v22`."""
    valid_scenes = set(SCENE_CLASSES)
    seen_sids: set[str] = set(baseline["seen_sids"])
    seen_pageids: set[int] = set(baseline["seen_pageids"])
    seen_sha1s: set[str] = set(baseline["seen_sha1s"])
    seen_dhashes_list: list[int] = sorted(baseline["seen_dhashes"])
    pool_u64 = np.array(seen_dhashes_list, dtype=np.uint64)

    shard_raw_rows: list[tuple[str, Path, list[dict[str, Any]]]] = []
    raw_counts_by_shard: dict[str, int] = {}
    for shard_name, rel_candidates in SHARD_SPECS:
        idx_path: Path | None = None
        for rel_c in rel_candidates:
            cand_p = data_dir / rel_c
            if cand_p.is_file():
                idx_path = cand_p
                break
        if idx_path is None:
            raise FileNotFoundError(
                f"Required v23 harvester shard manifest not found for {shard_name}: tried {rel_candidates}"
            )
        rows = _read_raw_jsonl(idx_path)
        rows.sort(
            key=lambda r: (
                str(r.get("scene_class", "")),
                str(_parse_pageid(r) or 0),
                str(r.get("source_image_id", "")),
            )
        )
        raw_counts_by_shard[shard_name] = len(rows)
        shard_raw_rows.append((shard_name, idx_path, rows))

    interleaved: list[tuple[str, Path, dict[str, Any]]] = []
    max_len = max((len(rows) for _, _, rows in shard_raw_rows), default=0)
    for i in range(max_len):
        for shard_name, idx_path, rows in shard_raw_rows:
            if i < len(rows):
                interleaved.append((shard_name, idx_path, rows[i]))

    reject_reasons: Counter[str] = Counter()
    accepted_by_shard: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []

    for shard_name, idx_path, rec in interleaved:
        pageid = _parse_pageid(rec)
        if pageid is None or pageid <= 0:
            reject_reasons["missing_pageid"] += 1
            continue
        if pageid in seen_pageids:
            reject_reasons["duplicate_pageid"] += 1
            continue

        lic_str = str(rec.get("license") or rec.get("license_short") or "CC").strip()
        if not _is_valid_cc_license_str(lic_str):
            reject_reasons["invalid_license"] += 1
            continue

        sc = _normalize_scene_class(str(rec.get("scene_class", "")), valid_scenes)
        if sc is None:
            reject_reasons["unknown_scene_class"] += 1
            continue

        img_path = _resolve_v23_shard_image_path(rec, idx_path, data_dir)
        if img_path is None or not img_path.is_file():
            reject_reasons["missing_image_on_disk"] += 1
            continue

        raw_bytes = img_path.read_bytes()
        if not raw_bytes:
            reject_reasons["empty_image_file"] += 1
            continue
        disk_sha1 = hashlib.sha1(raw_bytes).hexdigest()
        rec_sha1 = str(rec.get("sha1", "")).strip().lower()
        if disk_sha1 in seen_sha1s or (rec_sha1 and rec_sha1 in seen_sha1s):
            reject_reasons["duplicate_sha1"] += 1
            continue

        bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or min(bgr.shape[:2]) < 256:
            reject_reasons["corrupt_or_too_small_image"] += 1
            continue

        dh_raw = compute_dhash_bgr(bgr)
        dh_224 = compute_dhash_bgr(_crop_and_resize_224(bgr))
        check_dhs = {dh_raw, dh_224} | _parse_all_record_dhashes(rec)

        if any(_min_hamming_u64(dh_val, pool_u64) < MIN_DHASH_HAMMING for dh_val in check_dhs):
            reject_reasons["near_duplicate_dhash_lt_8"] += 1
            continue

        raw_sid = str(rec.get("source_image_id", "")).strip()
        sid = raw_sid if (raw_sid.startswith("v23_") and raw_sid not in seen_sids) else f"v23_cc_{pageid}"
        if sid in seen_sids:
            sid = f"v23_{shard_name.removeprefix('v23_')}_{pageid}"
        if sid in seen_sids:
            reject_reasons["duplicate_source_image_id"] += 1
            continue

        rel_to_data = str(img_path.relative_to(data_dir.resolve()))
        cats_raw = rec.get("categories") or rec.get("commons_categories") or []
        if isinstance(cats_raw, str):
            cats_list = [cats_raw]
        else:
            cats_list = [str(c) for c in list(cats_raw)[:12]]

        seen_sids.add(sid)
        seen_pageids.add(pageid)
        seen_sha1s.add(disk_sha1)
        if rec_sha1:
            seen_sha1s.add(rec_sha1)
        seen_dhashes_list.extend(sorted(check_dhs))
        pool_u64 = np.array(seen_dhashes_list, dtype=np.uint64)

        accepted_by_shard[shard_name] += 1
        accepted.append(
            {
                "source_image_id": sid,
                "source_dataset": "v23_wikimedia_10k_far_group",
                "shard_origin": shard_name,
                "scene_class": sc,
                "commons_pageid": pageid,
                "title": str(rec.get("title") or rec.get("commons_title") or ""),
                "categories": cats_list,
                "query": str(rec.get("query") or rec.get("search_query") or ""),
                "license": lic_str,
                "artist": str(rec.get("artist") or "Wikimedia Commons")[:120],
                "width": int(bgr.shape[1]),
                "height": int(bgr.shape[0]),
                "sha1": disk_sha1,
                "dhash_hex": format_dhash_hex(dh_raw),
                "dhash_224_hex": format_dhash_hex(dh_224),
                "image_rel_path": rel_to_data,
            }
        )

    accepted, added_topup = _topup_v23_commons_if_needed(
        data_dir=data_dir,
        accepted=accepted,
        seen_sids=seen_sids,
        seen_pageids=seen_pageids,
        seen_sha1s=seen_sha1s,
        seen_dhashes_list=seen_dhashes_list,
        target_total=TOPUP_TARGET_V23_CC_PHOTOS,
    )
    if added_topup > 0:
        accepted_by_shard["v23_topup"] = added_topup

    if len(accepted) < HARD_MIN_NEW_V23_CC_PHOTOS:
        raise RuntimeError(
            f"Hard requirement failed: expected >= {HARD_MIN_NEW_V23_CC_PHOTOS} unique v23 CC photos, got {len(accepted)}"
        )

    accepted.sort(key=lambda r: (str(r["scene_class"]), int(r["commons_pageid"]), str(r["source_image_id"])))
    merged_index_path = data_dir / "open_media" / "v23_merged_2000plus_index.jsonl"
    _write_jsonl(merged_index_path, accepted)
    LOGGER.info(
        "Saved %d cross-deduplicated unique v23 CC photos to %s (rejected=%s)",
        len(accepted),
        merged_index_path,
        dict(reject_reasons),
    )

    dedup_report = {
        "raw_shard_counts": raw_counts_by_shard,
        "accepted_by_shard": dict(accepted_by_shard),
        "topup_added": added_topup,
        "rejected_by_reason": dict(reject_reasons),
        "total_accepted_unique_v23_cc": len(accepted),
        "by_scene": {sc: sum(1 for r in accepted if r["scene_class"] == sc) for sc in SCENE_CLASSES},
    }
    return accepted, dedup_report


def partition_v23_cc_photos(
    v23_photos: list[dict[str, Any]],
    n_test: int = HOLDOUT_TEST_PHOTO_COUNT,
    n_val: int = VAL_NEW_PHOTO_COUNT,
    seed: int = 202623,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified scene + shard split by `source_image_id`: 160 holdout test, 100 val, >= 1,590 train."""
    rng = np.random.default_rng(seed)
    by_sc_shard: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in v23_photos:
        by_sc_shard[str(rec["scene_class"])][str(rec.get("shard_origin", "v23"))].append(rec)

    shuffled_by_sc: dict[str, list[dict[str, Any]]] = {}
    for sc in SCENE_CLASSES:
        shard_buckets = by_sc_shard.get(sc, {})
        per_shard_lists: list[list[dict[str, Any]]] = []
        for sh_key in sorted(shard_buckets.keys()):
            arr = list(shard_buckets[sh_key])
            perm = rng.permutation(len(arr))
            per_shard_lists.append([arr[int(i)] for i in perm])
        interleaved_sc: list[dict[str, Any]] = []
        max_b = max((len(b) for b in per_shard_lists), default=0)
        for i in range(max_b):
            for b in per_shard_lists:
                if i < len(b):
                    interleaved_sc.append(b[i])
        shuffled_by_sc[sc] = interleaved_sc

    test_alloc = _hamilton_apportion({sc: len(shuffled_by_sc[sc]) for sc in SCENE_CLASSES}, n_test, min_per_nonempty=2)
    rem_after_test = {sc: len(shuffled_by_sc[sc]) - test_alloc[sc] for sc in SCENE_CLASSES}
    val_alloc = _hamilton_apportion(rem_after_test, n_val, min_per_nonempty=1)

    tr_srcs: list[dict[str, Any]] = []
    va_srcs: list[dict[str, Any]] = []
    te_srcs: list[dict[str, Any]] = []

    for sc in SCENE_CLASSES:
        items = shuffled_by_sc[sc]
        kt = test_alloc[sc]
        kv = val_alloc[sc]
        te_srcs.extend(items[:kt])
        va_srcs.extend(items[kt : kt + kv])
        tr_srcs.extend(items[kt + kv :])

    assert len(te_srcs) == n_test, f"Expected {n_test} holdout test photos, got {len(te_srcs)}"
    assert len(va_srcs) == n_val, f"Expected {n_val} val photos, got {len(va_srcs)}"
    assert len(tr_srcs) == len(v23_photos) - n_test - n_val
    assert len(tr_srcs) >= 1590, f"Expected >= 1590 train v23 CC photos, got {len(tr_srcs)}"
    return tr_srcs, va_srcs, te_srcs


def _infer_v23_cc_rulers(
    bgr224: np.ndarray,
    scene_class: str,
    title_blob: str,
    cx_c: float,
    foot_y: float,
    bh_c: float,
    zoom_ratio: float,
) -> tuple[list[float], list[float], float]:
    """Scale-proportional 16-class metric ruler & 6D perspective horizon inference across `1.5m..12m` depth."""
    refs16, geom6, has_mref = _infer_v20_cc_rulers(
        bgr224=bgr224,
        scene_class=scene_class,
        title_blob=title_blob,
        cx_c=cx_c,
        foot_y=foot_y,
        bh_c=bh_c,
        zoom_ratio=zoom_ratio,
    )
    active_idxs = [i for i, v in enumerate(refs16) if v > 0.5]
    if active_idxs:
        ruler_m_vals = [
            2.25 if (i == 15 and scene_class == "festive_holiday_tet") else CANONICAL_RULER_M_BY_IDX[i]
            for i in active_idxs
        ]
        eff_ruler_m = float(sum(ruler_m_vals) / len(ruler_m_vals))
        obs_h = float(np.clip(bh_c * (eff_ruler_m / 1.68), 0.08, 0.95))
    else:
        obs_h = float(np.clip(bh_c * 0.62, 0.08, 0.55))

    dist_m = float(np.clip((1.04 * 1.68 * max(0.55, zoom_ratio)) / max(0.14, bh_c), 1.0, 12.0))
    dist_norm = round(float(np.clip((dist_m - 1.0) / 11.0, 0.01, 0.99)), 5)
    geom6[1] = round(float(np.clip(foot_y, 0.60, 0.98)), 5)
    geom6[2] = round(obs_h, 5)
    geom6[3] = round(bh_c, 5)
    geom6[5] = dist_norm
    return refs16, geom6, has_mref


def _build_scene_valid_group_scales(taxonomy: Taxonomy) -> dict[str, dict[str, set[str]]]:
    """Return `scene -> shot_scale -> set(compatible subject_groups)` for normal poses `0..99`."""
    valid: dict[str, dict[str, set[str]]] = {
        sc: {"FULL_BODY": set(), "HALF_BODY": set(), "PORTRAIT_CLOSEUP": set()} for sc in SCENE_CLASSES
    }
    for p in taxonomy.poses:
        if int(p["index"]) >= 100:
            continue
        grp = str(p["category"])
        scl = str(p["shot_scale"])
        for sc in p["compatible_scenes"]:
            if sc in valid and scl in valid[sc]:
                valid[sc][scl].add(grp)
    return valid


def _pick_compatible_group_and_scale(
    scene_class: str,
    desired_group: str,
    desired_scale: str,
    valid_map: dict[str, dict[str, set[str]]],
) -> tuple[str, str]:
    """Resolve `(group, scale)` guaranteed to have `>= 1` compatible normal pose in `scene_class`."""
    sc_map = valid_map[scene_class]
    if desired_group in sc_map.get(desired_scale, set()):
        return desired_group, desired_scale

    # Keep desired scale if possible, prioritizing HIM / DUO enrichment
    group_fallbacks = {
        "HIM": ("HIM", "DUO", "HER", "CREW"),
        "DUO": ("DUO", "HIM", "HER", "CREW"),
        "HER": ("HER", "DUO", "HIM", "CREW"),
        "CREW": ("CREW", "DUO", "HIM", "HER"),
    }[desired_group]
    for g_cand in group_fallbacks:
        if g_cand in sc_map.get(desired_scale, set()):
            return g_cand, desired_scale

    # Otherwise keep desired group on an available scale
    scale_fallbacks = (
        ("FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP")
        if desired_scale == "FULL_BODY"
        else ("HALF_BODY", "FULL_BODY", "PORTRAIT_CLOSEUP")
    )
    for s_cand in scale_fallbacks:
        if desired_group in sc_map.get(s_cand, set()):
            return desired_group, s_cand

    for s_cand in scale_fallbacks:
        for g_cand in group_fallbacks:
            if g_cand in sc_map.get(s_cand, set()):
                return g_cand, s_cand
    return "HER", "FULL_BODY"


def _build_v23_extreme_pitch_row(
    cc: dict[str, Any],
    bgr_full: np.ndarray,
    split_dir_name: str,
    logical_split: str,
    v_i: int,
    mode: str,
    pose_id: str,
    pitch_deg: float,
    roll_deg: float,
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    poses_by_idx: dict[int, dict[str, Any]],
    rng: np.random.Generator,
    sample_id_override: str | None = None,
    is_v23_synth_flag: bool = False,
) -> dict[str, Any]:
    """Synthesize one calibrated steep-down ground (`[-66, -26]`) or steep-up sky (`[22, 56]`) 224x224 row."""
    sid = str(cc["source_image_id"])
    sc = str(cc["scene_class"])
    title_blob = f"{cc.get('title', '')} {' '.join(cc.get('categories', []))} {cc.get('query', '')}"
    prim_idx = pose_id_to_idx[pose_id]
    pmeta = poses_by_idx[prim_idx]
    grp = str(pmeta["category"])
    scl = str(pmeta["shot_scale"])

    if mode == "STEEP_DOWN_GROUND":
        view_bgr = _optical_ground_downward_crop_224(bgr_full, rng)
        if split_dir_name == "train" and rng.random() < 0.5:
            view_bgr = cv2.flip(view_bgr, 1)
        z = float(rng.uniform(0.70, 1.06))
        if pose_id == POSE_GROUND_DUO:
            cx_nom, cy_nom, bh_nom = float(rng.uniform(0.46, 0.54)), float(rng.uniform(0.53, 0.59)), float(rng.uniform(0.58, 0.65))
        elif pose_id == POSE_GROUND_CREW:
            cx_nom, cy_nom, bh_nom = float(rng.uniform(0.47, 0.53)), float(rng.uniform(0.51, 0.57)), float(rng.uniform(0.64, 0.71))
        elif pose_id == POSE_GROUND_HIGH_LOOK:
            cx_nom, cy_nom, bh_nom = float(rng.uniform(0.44, 0.56)), float(rng.uniform(0.59, 0.64)), float(rng.uniform(0.58, 0.65))
        else:
            cx_nom, cy_nom, bh_nom = float(rng.uniform(0.44, 0.56)), float(rng.uniform(0.55, 0.61)), float(rng.uniform(0.56, 0.64))
        cx_c, cy_c, bh_c = clamp_anchor_target((cx_nom, cy_nom, bh_nom))
        eff_foot_y = float(np.clip(cy_c + 0.5 * bh_c, 0.80, 0.96))
        harmony_score = 0.88
        harmony_reason = "ground_overhead_creative_shoe_shadow"
    else:
        view_bgr = _optical_sky_upward_crop_224(bgr_full, rng)
        if split_dir_name == "train" and rng.random() < 0.5:
            view_bgr = cv2.flip(view_bgr, 1)
        z = float(rng.uniform(1.08, 1.44))
        bh_nom = float(rng.uniform(0.55, 0.61))
        foot_target = float(rng.uniform(0.962, 0.982))
        cy_nom = foot_target - 0.5 * bh_nom
        cx_nom = float(rng.uniform(0.43, 0.57))
        cx_c, cy_c, bh_c = clamp_anchor_target((cx_nom, cy_nom, bh_nom))
        eff_foot_y = float(np.clip(cy_c + 0.5 * bh_c, 0.94, 0.985))
        harmony_score = 0.90
        harmony_reason = "sky_low_angle_bottom_flush_waist_up"

    if abs(roll_deg) > 0.25:
        rot_m = cv2.getRotationMatrix2D((112.0, 112.0), float(-roll_deg), 1.0)
        view_bgr = cv2.warpAffine(
            view_bgr,
            rot_m,
            (224, 224),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    refs16, geom6, has_mref = _infer_v23_cc_rulers(
        bgr224=view_bgr,
        scene_class=sc,
        title_blob=title_blob,
        cx_c=cx_c,
        foot_y=eff_foot_y,
        bh_c=bh_c,
        zoom_ratio=z,
    )

    pose_mh = [0.0] * len(POSE_CLASSES)
    pose_mh[prim_idx] = 1.0
    if mode == "STEEP_DOWN_GROUND" and grp == "HER":
        if pose_id == POSE_GROUND_SOLO and pitch_deg >= -42.0 and POSE_GROUND_HIGH_LOOK in pose_id_to_idx:
            pose_mh[pose_id_to_idx[POSE_GROUND_HIGH_LOOK]] = 1.0
        elif pose_id == POSE_GROUND_HIGH_LOOK and POSE_GROUND_SOLO in pose_id_to_idx:
            pose_mh[pose_id_to_idx[POSE_GROUND_SOLO]] = 1.0
    elif mode == "STEEP_UP_SKY" and grp == "HER" and POSE_SKY_SOLO in pose_id_to_idx:
        pose_mh[pose_id_to_idx[POSE_SKY_SOLO]] = 1.0

    refs16 = _sync_rulers_with_primary_pose(prim_idx, refs16)
    has_mref = 1.0 if sum(refs16) > 0.5 else 0.0

    raw_p_lo = float(pmeta["ideal_pitch_range_deg"][0])
    raw_p_hi = float(pmeta["ideal_pitch_range_deg"][1])
    if mode == "STEEP_DOWN_GROUND" and raw_p_hi > -15.0:
        ideal_pitch = -32.0
    elif mode == "STEEP_UP_SKY" and raw_p_lo < 10.0:
        ideal_pitch = 34.0
    else:
        ideal_pitch = 0.5 * (raw_p_lo + raw_p_hi)
    delta_pitch = float(np.clip(ideal_pitch - pitch_deg, -22.0, 22.0))
    ideal_zoom = float(
        np.clip(0.5 * (float(pmeta["ideal_zoom_range"][0]) + float(pmeta["ideal_zoom_range"][1])), 0.5, 2.8)
    )

    grp_code = int(taxonomy.subject_groups[grp])
    shot_hint = float(taxonomy.shot_scales[scl]["hint_code"])
    aff_idx = _affordance_for_scene(sc, refs16)

    sample_id = sample_id_override or f"{sid}_{split_dir_name}_{v_i:02d}"
    rel_out = f"samples/{split_dir_name}/{sample_id}.jpg"
    cv2.imwrite(
        str(data_dir / rel_out),
        view_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
    )

    row: dict[str, Any] = {
        "sample_id": sample_id,
        "source_image_id": sid,
        "source_dataset": "v23_wikimedia_10k_far_group",
        "shard_origin": str(cc.get("shard_origin", "v23")),
        "v23_view_mode": mode,
        "distance_bucket": "MID" if bh_c <= 0.62 else "NEAR",
        "dhash_hex": str(cc["dhash_hex"]),
        "commons_pageid": int(cc["commons_pageid"]),
        "is_vietnam_verified": _is_vn_title_blob(title_blob),
        "is_real_human_gt": False,
        "split": logical_split,
        "image_rel_path": rel_out,
        "scene_class": sc,
        "scene_index": int(taxonomy.scene_to_index[sc]),
        "shot_scale": scl,
        "shot_scale_index": int(taxonomy.shot_scales[scl]["index"]),
        "subject_group": grp,
        "subject_group_code": grp_code,
        "pose_multi_hot": pose_mh,
        "primary_pose_index": prim_idx,
        "filter_index": assign_v19_filter_index(view_bgr, sc, scl, rng),
        "applied_pitch_deg": round(pitch_deg, 4),
        "applied_roll_deg": round(roll_deg, 4),
        "applied_zoom_ratio": round(z, 4),
        "telemetry": build_telemetry(
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            zoom_ratio=z,
            subject_group_code=grp_code,
            shot_scale_hint=shot_hint,
        ),
        "camera_reg_target": [
            round(delta_pitch, 4),
            round(float(-roll_deg), 4),
            round(float(math.log2(ideal_zoom / max(0.25, z))), 4),
            round(cx_c, 5),
            round(cy_c, 5),
            round(bh_c, 5),
        ],
        "foot_y_target": round(eff_foot_y, 5),
        "body_h_target": round(bh_c, 5),
        "affordance_index": aff_idx,
        "contact_xy_target": [round(cx_c, 5), round(eff_foot_y, 5)],
        "ref_anchor_multi_hot": refs16,
        "metric_ref_target": geom6,
        "has_metric_ref": has_mref,
        "harmony_score_target": harmony_score,
        "harmony_reason": harmony_reason,
    }
    if is_v23_synth_flag:
        row["is_v23_synth"] = True
    return row


def synthesize_v23_cc_views(
    cc_records: list[dict[str, Any]],
    split_dir_name: str,
    views_per_photo: int,
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    poses_by_idx: dict[int, dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Synthesize optically consistent FAR (`6m..12m`), MID, NEAR, 1.5x HIM/DUO, & tilted-roll 224x224 views.

    Guarantees identical optical framing physics across `train`, `val`, and `test_v23_10k_holdout`:
    - ~35% dedicated `FAR` distance views (`h_gt in 0.17..0.30` on eval, `0.17..0.31` on train)
    - `1.5x` enriched `HIM` & `DUO` subject-group views alongside `HER` & `CREW`
    - ~20%+ handheld roll-tilt views (`|roll| in 9°..16°` on eval, `roll in [-16°, +16°]` with >=20% `|roll|>=8.5°` on train)
    - ~10% steep ground (`[-66°, -26°]`) & sky (`[+22°, +56°]`) extreme-pitch views
    """
    out_dir = data_dir / "samples" / split_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logical_split = "test" if split_dir_name.startswith("test") else split_dir_name
    is_train = split_dir_name == "train"
    rows: list[dict[str, Any]] = []

    valid_group_scales = _build_scene_valid_group_scales(taxonomy)
    compat_by_pid: dict[str, set[str]] = {
        str(p["id"]): set(p["compatible_scenes"]) for p in taxonomy.poses
    }
    ground_cycle_poses = [
        p for p in (POSE_GROUND_SOLO, POSE_GROUND_DUO, POSE_GROUND_CREW) if p in pose_id_to_idx
    ]

    # 1.5x enriched HIM (~34%) & DUO (~33%) rotation schedule alongside HER (~22%) & CREW (~11%)
    enriched_group_ring: tuple[str, ...] = (
        "HIM",
        "DUO",
        "HER",
        "HIM",
        "DUO",
        "CREW",
        "HIM",
        "DUO",
        "HER",
    )
    group_cursor = 0
    ground_cursor = 0
    sky_cursor = 0
    tilt_cursor = 0

    for rec_idx, cc in enumerate(cc_records):
        sid = str(cc["source_image_id"])
        sc = str(cc["scene_class"])
        shard_origin = str(cc.get("shard_origin", "v23"))
        is_far_shard = "far" in shard_origin
        src_path = data_dir / str(cc["image_rel_path"])
        bgr_full = cv2.imread(str(src_path))
        if bgr_full is None:
            continue
        title_blob = f"{cc.get('title', '')} {' '.join(cc.get('categories', []))} {cc.get('query', '')}"

        ground_cands = [pid for pid in ground_cycle_poses if sc in compat_by_pid.get(pid, set())]
        sky_pose_103_ok = POSE_SKY_SOLO in pose_id_to_idx and sc in compat_by_pid.get(POSE_SKY_SOLO, set())

        # Build per-photo view regime plan: list of (regime_tag, desired_group, desired_scale, is_tilted)
        planned_normal: list[tuple[str, str, str, bool]] = []
        planned_extreme: list[tuple[str, str, float, float]] = []

        if is_train and views_per_photo >= 8:
            # 1 extreme-pitch view on ~85% of compatible photos (~10% of total views), rest FAR/MID/NEAR
            if rec_idx % 6 != 5:
                if (rec_idx % 2 == 0) and ground_cands:
                    p_g = ground_cands[ground_cursor % len(ground_cands)]
                    ground_cursor += 1
                    r_ext = (
                        float(rng.choice([-1.0, 1.0]) * rng.uniform(8.8, 14.5))
                        if (ground_cursor % 5 == 0)
                        else float(rng.uniform(-3.5, 3.5))
                    )
                    planned_extreme.append(("STEEP_DOWN_GROUND", p_g, float(rng.uniform(-66.0, -26.0)), r_ext))
                elif sky_pose_103_ok:
                    if sky_cursor % 5 in (3, 4):
                        alt_grp = ("DUO", "HIM", "CREW")[(sky_cursor // 5) % 3]
                        alt_sky = _select_sky_halfbody_pose_for_scene(sc, alt_grp, taxonomy, pose_id_to_idx)
                        chosen_sky = alt_sky if alt_sky is not None else POSE_SKY_SOLO
                    else:
                        chosen_sky = POSE_SKY_SOLO
                    sky_cursor += 1
                    r_ext = (
                        float(rng.choice([-1.0, 1.0]) * rng.uniform(8.8, 14.5))
                        if (sky_cursor % 5 == 0)
                        else float(rng.uniform(-3.5, 3.5))
                    )
                    planned_extreme.append(("STEEP_UP_SKY", chosen_sky, float(rng.uniform(22.0, 56.0)), r_ext))

            n_norm = max(1, views_per_photo - len(planned_extreme))
            # Allocate ~38% FAR views (4 on far_shard, 3 on him_duo_shard -> ~39% FAR across new real views, >=35% total!)
            n_far = min(n_norm - 1, 4 if is_far_shard else 3)
            n_rem = n_norm - n_far
            n_near = max(1, n_rem // 3)
            n_mid = max(1, n_rem - n_near)

            regime_seq = ["FAR"] * n_far + ["MID"] * n_mid + ["NEAR"] * n_near
            for slot_i, reg_tag in enumerate(regime_seq[:n_norm]):
                des_grp = enriched_group_ring[group_cursor % len(enriched_group_ring)]
                group_cursor += 1
                if reg_tag == "FAR":
                    des_scl = "FULL_BODY"
                elif reg_tag == "MID":
                    des_scl = "FULL_BODY" if (slot_i % 4 != 3) else "HALF_BODY"
                else:
                    des_scl = "PORTRAIT_CLOSEUP" if (slot_i % 3 == 2) else "HALF_BODY"
                tilt_cursor += 1
                is_tilt = (tilt_cursor % 5 == 0) or (tilt_cursor % 17 == 0)  # ~25% tilted |roll| in [8.5, 16]
                planned_normal.append((reg_tag, des_grp, des_scl, is_tilt))
        else:
            # Evaluation stratification (val=100x2=200 views, test_v23=160x2=320 views):
            # View 0: Far/Mid/Near stratified by shard & rec_idx
            # View 1: Alternates FAR/MID/NEAR/EXTREME so holdout explicitly covers FAR (~35%), MID, NEAR,
            # HIM/DUO/HER/CREW, tilted |roll| in 9°..16° (~22%), and steep ground/sky (~11%)!
            for slot_i in range(views_per_photo):
                want_ext = (slot_i == 1) and (rec_idx % 9 in (3, 7))
                if want_ext and (ground_cands or sky_pose_103_ok):
                    if (rec_idx % 9 == 3) and ground_cands:
                        p_g = ground_cands[ground_cursor % len(ground_cands)]
                        ground_cursor += 1
                        planned_extreme.append(
                            ("STEEP_DOWN_GROUND", p_g, float(rng.uniform(-64.0, -27.0)), float(rng.uniform(-2.5, 2.5)))
                        )
                        continue
                    if sky_pose_103_ok:
                        if sky_cursor % 4 == 3:
                            alt_grp = ("DUO", "HIM")[(sky_cursor // 4) % 2]
                            alt_sky = _select_sky_halfbody_pose_for_scene(sc, alt_grp, taxonomy, pose_id_to_idx)
                            chosen_sky = alt_sky if alt_sky is not None else POSE_SKY_SOLO
                        else:
                            chosen_sky = POSE_SKY_SOLO
                        sky_cursor += 1
                        planned_extreme.append(
                            ("STEEP_UP_SKY", chosen_sky, float(rng.uniform(23.0, 54.0)), float(rng.uniform(-2.5, 2.5)))
                        )
                        continue

                if is_far_shard:
                    reg_tag = (
                        "FAR"
                        if (slot_i == 0 or (slot_i == 1 and rec_idx % 4 == 0))
                        else ("MID" if (rec_idx % 2 == 0) else "NEAR")
                    )
                else:
                    reg_tag = (
                        "FAR"
                        if (slot_i == 1 and rec_idx % 4 == 0)
                        else ("MID" if (slot_i == 0) else ("NEAR" if (rec_idx % 2 == 0) else "MID"))
                    )

                des_grp = enriched_group_ring[group_cursor % len(enriched_group_ring)]
                group_cursor += 1
                if reg_tag == "FAR":
                    des_scl = "FULL_BODY"
                elif reg_tag == "MID":
                    des_scl = "FULL_BODY"
                else:
                    des_scl = "PORTRAIT_CLOSEUP" if (rec_idx % 4 == 3) else "HALF_BODY"

                tilt_cursor += 1
                is_tilt = (tilt_cursor % 9 in (0, 4))  # ~22% handheld tilted |roll| in [9°, 16°]
                planned_normal.append((reg_tag, des_grp, des_scl, is_tilt))

        v_counter = 0
        for reg_tag, des_grp, des_scl, is_tilt in planned_normal:
            grp, scl = _pick_compatible_group_and_scale(sc, des_grp, des_scl, valid_group_scales)
            # Keep distance regime consistent with resolved shot_scale
            if scl in {"HALF_BODY", "PORTRAIT_CLOSEUP"} and reg_tag == "FAR":
                reg_tag = "NEAR"

            pitch_deg = float(rng.uniform(-5.5, 5.5) if is_train else rng.uniform(-3.8, 3.8))
            if is_tilt:
                roll_sign = -1.0 if ((rec_idx + v_counter) % 2 == 0) else 1.0
                roll_mag = float(rng.uniform(8.6, 16.0) if is_train else rng.uniform(9.2, 15.8))
                roll_deg = roll_sign * roll_mag
            else:
                roll_deg = float(rng.uniform(-3.4, 3.4) if is_train else rng.uniform(-2.4, 2.4))

            if reg_tag == "FAR":
                # 6m..12m physical distance (`h_gt in 0.17..0.30` on eval, `0.17..0.31` on train)
                bh = float(rng.uniform(0.172, 0.308) if is_train else rng.uniform(0.175, 0.298))
                foot_y = float(rng.uniform(0.74, 0.87))
                if is_far_shard:
                    # Authentic wide-angle 6m..15m photograph: full wide vista without artificial step-back shrinking
                    warp_zoom = float(rng.uniform(0.92, 1.03))
                    z = float(rng.uniform(0.76, 1.02))
                else:
                    # Mid-range prop photo stepped back consistently across train, val, AND holdout!
                    warp_zoom = float(np.clip(bh / 0.38, 0.62, 0.80))
                    z = float(rng.uniform(0.68, 0.86))
                dist_bucket = "FAR"
            elif scl == "PORTRAIT_CLOSEUP":
                bh = float(rng.uniform(0.65, 0.78))
                foot_y = 0.978
                warp_zoom = float(rng.uniform(1.88, 2.15) if is_far_shard else rng.uniform(1.46, 1.70))
                z = float(rng.uniform(1.62, 1.88))
                dist_bucket = "NEAR"
            elif scl == "HALF_BODY":
                bh = float(rng.uniform(0.63, 0.71) if reg_tag == "NEAR" else rng.uniform(0.54, 0.68))
                foot_y = 0.974
                warp_zoom = float(rng.uniform(1.62, 1.88) if is_far_shard else rng.uniform(1.24, 1.42))
                z = float(rng.uniform(1.24, 1.48))
                dist_bucket = "NEAR" if bh > 0.62 else "MID"
            else:
                # MID FULL_BODY (`2.8m..4.8m`, `h_gt in 0.43..0.59`)
                bh = float(rng.uniform(0.43, 0.59))
                foot_y = float(rng.uniform(0.86, 0.95))
                warp_zoom = float(rng.uniform(1.42, 1.68) if is_far_shard else rng.uniform(0.98, 1.10))
                z = float(rng.uniform(0.92, 1.10))
                dist_bucket = "MID"

            center_x = float(rng.uniform(0.46, 0.54)) if is_train else 0.50
            center_y = 0.52 if reg_tag == "FAR" else 0.50
            nom_cy = float(np.clip(foot_y - 0.5 * bh, max(0.18, 0.5 * bh + 0.03), 0.84))
            view_bgr, _ = warp_and_crop_view(
                image_bgr=bgr_full,
                pitch_deg=pitch_deg * 0.35,
                roll_deg=roll_deg,
                zoom_ratio=warp_zoom,
                center_xy=(center_x, center_y),
                anchor_norm=(0.50, nom_cy, bh),
                dst_size=224,
            )
            if is_train and v_counter >= 2 and (v_counter % 2 == 1) and abs(roll_deg) < 4.0:
                view_bgr = cv2.flip(view_bgr, 1)

            base_cx = 0.50 if grp == "CREW" else (0.35 if ((rec_idx + v_counter) % 2 == 0) else 0.65)
            pleasing_cx, harmony_score, harmony_reason = compute_v20_pleasing_anchor_224(
                bgr224=view_bgr,
                scene_class=sc,
                base_cx=base_cx,
                foot_y=foot_y,
                body_h=bh,
            )
            if grp == "CREW":
                pleasing_cx = float(np.clip(0.5 * pleasing_cx + 0.25, 0.44, 0.56))

            min_cy = max(0.18, 0.5 * bh + 0.03)
            cy = float(np.clip(foot_y - 0.5 * bh, min_cy, 0.84))
            cx_c, cy_c, bh_c = clamp_anchor_target((pleasing_cx, cy, bh))
            eff_foot_y = float(np.clip(cy_c + 0.5 * bh_c, 0.62, 0.98))

            refs16, geom6, has_mref = _infer_v23_cc_rulers(
                bgr224=view_bgr,
                scene_class=sc,
                title_blob=title_blob,
                cx_c=cx_c,
                foot_y=eff_foot_y,
                bh_c=bh_c,
                zoom_ratio=z,
            )

            pose_mh, prim_idx = compute_v19_pose_targets(
                taxonomy=taxonomy,
                pose_id_to_idx=pose_id_to_idx,
                scene_class=sc,
                subject_group=grp,
                shot_scale=scl,
                refs16=refs16,
                strong_objs={},
                obj_areas={},
                body_h=bh_c,
                zoom_ratio=z,
                rng=rng,
                title_hint=title_blob,
            )
            if len(pose_mh) < len(POSE_CLASSES):
                pose_mh = list(pose_mh) + [0.0] * (len(POSE_CLASSES) - len(pose_mh))
            for ext_idx in range(100, len(POSE_CLASSES)):
                pose_mh[ext_idx] = 0.0

            # Guarantee primary_pose_index and active pose_multi_hot are 100% scene+group+scale compatible
            compat_normal_cands = [
                int(p["index"])
                for p in taxonomy.poses
                if int(p["index"]) < 100
                and p["category"] == grp
                and p["shot_scale"] == scl
                and sc in p["compatible_scenes"]
            ]
            if compat_normal_cands and (prim_idx >= 100 or prim_idx not in compat_normal_cands):
                prim_idx = int(compat_normal_cands[int(rng.integers(0, len(compat_normal_cands)))])
            if compat_normal_cands:
                # Filter out any cross-scene fallback positives so RL pose_compat is crystal clean
                compat_set = set(compat_normal_cands)
                pose_mh = [1.0 if (i in compat_set and pose_mh[i] > 0.5) else 0.0 for i in range(len(POSE_CLASSES))]
                pose_mh[prim_idx] = 1.0

            refs16 = _sync_rulers_with_primary_pose(prim_idx, refs16)
            has_mref = 1.0 if sum(refs16) > 0.5 else 0.0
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
            grp_code = int(taxonomy.subject_groups[grp])
            shot_hint = float(taxonomy.shot_scales[scl]["hint_code"])
            aff_idx = _affordance_for_scene(sc, refs16)

            sample_id = f"{sid}_{split_dir_name}_{v_counter:02d}"
            rel_out = f"samples/{split_dir_name}/{sample_id}.jpg"
            cv2.imwrite(
                str(data_dir / rel_out),
                view_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
            )

            view_mode = "FAR_WIDE" if dist_bucket == "FAR" else ("TILTED_ROLL" if abs(roll_deg) > 8.0 else "NORMAL")
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_image_id": sid,
                    "source_dataset": "v23_wikimedia_10k_far_group",
                    "shard_origin": shard_origin,
                    "v23_view_mode": view_mode,
                    "distance_bucket": "FAR" if bh_c < 0.36 else ("MID" if bh_c <= 0.62 else "NEAR"),
                    "dhash_hex": str(cc["dhash_hex"]),
                    "commons_pageid": int(cc["commons_pageid"]),
                    "is_vietnam_verified": _is_vn_title_blob(title_blob),
                    "is_real_human_gt": False,
                    "split": logical_split,
                    "image_rel_path": rel_out,
                    "scene_class": sc,
                    "scene_index": int(taxonomy.scene_to_index[sc]),
                    "shot_scale": scl,
                    "shot_scale_index": int(taxonomy.shot_scales[scl]["index"]),
                    "subject_group": grp,
                    "subject_group_code": grp_code,
                    "pose_multi_hot": pose_mh,
                    "primary_pose_index": prim_idx,
                    "filter_index": assign_v19_filter_index(view_bgr, sc, scl, rng),
                    "applied_pitch_deg": round(pitch_deg, 4),
                    "applied_roll_deg": round(roll_deg, 4),
                    "applied_zoom_ratio": round(z, 4),
                    "telemetry": build_telemetry(
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                        zoom_ratio=z,
                        subject_group_code=grp_code,
                        shot_scale_hint=shot_hint,
                    ),
                    "camera_reg_target": [
                        round(float(np.clip(ideal_pitch - pitch_deg, -22.0, 22.0)), 4),
                        round(float(-roll_deg), 4),
                        round(float(math.log2(ideal_zoom / max(0.25, z))), 4),
                        round(cx_c, 5),
                        round(cy_c, 5),
                        round(bh_c, 5),
                    ],
                    "foot_y_target": round(eff_foot_y, 5),
                    "body_h_target": round(bh_c, 5),
                    "affordance_index": aff_idx,
                    "contact_xy_target": [round(cx_c, 5), round(eff_foot_y, 5)],
                    "ref_anchor_multi_hot": refs16,
                    "metric_ref_target": geom6,
                    "has_metric_ref": has_mref,
                    "harmony_score_target": harmony_score,
                    "harmony_reason": harmony_reason,
                }
            )
            v_counter += 1

        for ext_mode, ext_pose_id, ext_pitch, ext_roll in planned_extreme:
            rows.append(
                _build_v23_extreme_pitch_row(
                    cc=cc,
                    bgr_full=bgr_full,
                    split_dir_name=split_dir_name,
                    logical_split=logical_split,
                    v_i=v_counter,
                    mode=ext_mode,
                    pose_id=ext_pose_id,
                    pitch_deg=ext_pitch,
                    roll_deg=ext_roll,
                    data_dir=data_dir,
                    taxonomy=taxonomy,
                    pose_id_to_idx=pose_id_to_idx,
                    poses_by_idx=poses_by_idx,
                    rng=rng,
                )
            )
            v_counter += 1

    return rows


def _topup_v23_train_poses_and_scenes(
    train_rows: list[dict[str, Any]],
    v23_train_cc_by_sid: dict[str, dict[str, Any]],
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    poses_by_idx: dict[int, dict[str, Any]],
    min_pose_positives: int,
    min_scene_rows: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Top up any training scene `< min_scene_rows` or pose `< min_pose_positives` strictly from train sources."""
    by_scene_v23: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_scene_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        sc = str(r["scene_class"])
        by_scene_all[sc].append(r)
        if str(r.get("source_dataset", "")) == "v23_wikimedia_10k_far_group" and str(
            r.get("v23_view_mode", "")
        ) in {"NORMAL", "FAR_WIDE", "TILTED_ROLL"}:
            by_scene_v23[sc].append(r)

    valid_group_scales = _build_scene_valid_group_scales(taxonomy)
    synth_idx = 0
    added: list[dict[str, Any]] = []
    extreme_ground_ids = {POSE_GROUND_SOLO, POSE_GROUND_DUO, POSE_GROUND_CREW}

    def _clone_train_row(
        base_rec: dict[str, Any],
        target_scene: str,
        target_group: str,
        target_scale: str,
        preferred_pose_id: str | None = None,
    ) -> dict[str, Any] | None:
        nonlocal synth_idx
        sid = str(base_rec["source_image_id"])

        if preferred_pose_id in extreme_ground_ids or preferred_pose_id == POSE_SKY_SOLO:
            cc_src = v23_train_cc_by_sid.get(sid)
            src_img_path = (
                data_dir / str(cc_src["image_rel_path"])
                if cc_src is not None
                else data_dir / str(base_rec["image_rel_path"])
            )
            bgr_src = cv2.imread(str(src_img_path))
            if bgr_src is None:
                return None
            synth_idx += 1
            sample_id = f"{sid}_v23bal_{synth_idx:05d}"
            cc_like = (
                dict(cc_src, scene_class=target_scene)
                if cc_src is not None
                else {
                    "source_image_id": sid,
                    "scene_class": target_scene,
                    "shard_origin": "v23_balance",
                    "dhash_hex": str(base_rec.get("dhash_hex", "0000000000000000")),
                    "commons_pageid": int(base_rec.get("commons_pageid", 0) or 0),
                    "title": "",
                    "categories": [],
                    "query": "",
                }
            )
            mode = "STEEP_DOWN_GROUND" if preferred_pose_id in extreme_ground_ids else "STEEP_UP_SKY"
            p_deg = float(rng.uniform(-66.0, -26.0)) if mode == "STEEP_DOWN_GROUND" else float(rng.uniform(22.0, 56.0))
            r_deg = float(rng.uniform(-3.5, 3.5))
            return _build_v23_extreme_pitch_row(
                cc=cc_like,
                bgr_full=bgr_src,
                split_dir_name="train",
                logical_split="train",
                v_i=synth_idx,
                mode=mode,
                pose_id=str(preferred_pose_id),
                pitch_deg=p_deg,
                roll_deg=r_deg,
                data_dir=data_dir,
                taxonomy=taxonomy,
                pose_id_to_idx=pose_id_to_idx,
                poses_by_idx=poses_by_idx,
                rng=rng,
                sample_id_override=sample_id,
                is_v23_synth_flag=True,
            )

        src_img = data_dir / str(base_rec["image_rel_path"])
        bgr = cv2.imread(str(src_img))
        if bgr is None:
            return None
        aug = bgr.copy()
        is_mirror = preferred_pose_id is not None and "mirror" in preferred_pose_id
        if is_mirror and str(base_rec["scene_class"]) != "mirror_elevator_indoor":
            aug = synthesize_natural_mirror_frame_224(aug, rng)

        base_zoom = max(0.60, float(base_rec.get("applied_zoom_ratio", 1.0)))
        old_reg = list(base_rec["camera_reg_target"])
        cx, cy, bh = float(old_reg[3]), float(old_reg[4]), float(old_reg[5])
        foot_y = float(base_rec.get("foot_y_target", min(0.975, cy + 0.5 * bh)))
        ref_t = list(base_rec.get("metric_ref_target", [cx, foot_y, 0.26, bh, 0.52, 0.30]))

        if target_scale == "HALF_BODY":
            rel_z = float(rng.uniform(1.18, 1.40))
            aug = optical_center_crop_224(aug, min(1.34, rel_z))
            zoom = max(1.15, base_zoom * rel_z)
            bh = float(rng.uniform(0.55, 0.69))
            foot_y = 0.974
        elif target_scale == "PORTRAIT_CLOSEUP":
            rel_z = float(rng.uniform(1.46, 1.76))
            aug = optical_center_crop_224(aug, min(1.52, rel_z))
            zoom = max(1.60, base_zoom * rel_z)
            bh = float(rng.uniform(0.65, 0.78))
            foot_y = 0.978
        else:
            zoom = float(np.clip(base_zoom * rng.uniform(0.92, 1.08), 0.72, 1.20))
            if bh > 0.72:
                bh = float(rng.uniform(0.44, 0.58))
            foot_y = float(np.clip(foot_y, 0.74, 0.95))

        if rng.random() < 0.5:
            aug = cv2.flip(aug, 1)
            cx = 1.0 - cx
            ref_t[0] = 1.0 - float(ref_t[0])

        synth_idx += 1
        use_tilt = (synth_idx % 5 == 0)
        if use_tilt:
            roll_deg = float(rng.choice([-1.0, 1.0]) * rng.uniform(8.8, 15.5))
            rot_m = cv2.getRotationMatrix2D((112.0, 112.0), float(-roll_deg), 1.0)
            aug = cv2.warpAffine(
                aug,
                rot_m,
                (224, 224),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        else:
            roll_deg = float(rng.uniform(-3.4, 3.4))

        base_pref = 0.50 if target_group == "CREW" else (0.35 if (synth_idx % 2 == 0) else 0.65)
        cx, harmony_score, harmony_reason = compute_v20_pleasing_anchor_224(
            bgr224=aug,
            scene_class=target_scene,
            base_cx=base_pref,
            foot_y=foot_y,
            body_h=bh,
        )
        if target_group == "CREW":
            cx = float(np.clip(0.5 * cx + 0.25, 0.44, 0.56))

        min_cy = max(0.18, 0.5 * bh + 0.03)
        cy = float(np.clip(foot_y - 0.5 * bh, min_cy, 0.84))
        cx_c, cy_c, bh_c = clamp_anchor_target((cx, cy, bh))
        eff_foot_y = float(np.clip(cy_c + 0.5 * bh_c, 0.64, 0.98))

        refs16 = list(base_rec.get("ref_anchor_multi_hot") or [0.0] * len(REF_ANCHOR_CLASSES))
        if is_mirror:
            refs16[14] = 1.0

        pose_mh, prim_idx = compute_v19_pose_targets(
            taxonomy=taxonomy,
            pose_id_to_idx=pose_id_to_idx,
            scene_class=target_scene,
            subject_group=target_group,
            shot_scale=target_scale,
            refs16=refs16,
            strong_objs={},
            obj_areas={},
            body_h=bh_c,
            zoom_ratio=zoom,
            rng=rng,
            preferred_pose_id=preferred_pose_id,
        )
        if len(pose_mh) < len(POSE_CLASSES):
            pose_mh = list(pose_mh) + [0.0] * (len(POSE_CLASSES) - len(pose_mh))
        for ext_idx in range(100, len(POSE_CLASSES)):
            if prim_idx != ext_idx:
                pose_mh[ext_idx] = 0.0
        if preferred_pose_id is not None and preferred_pose_id in pose_id_to_idx:
            pref_i = pose_id_to_idx[preferred_pose_id]
            pose_mh[pref_i] = 1.0
            prim_idx = pref_i

        refs16 = _sync_rulers_with_primary_pose(prim_idx, refs16)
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
        pitch_deg = float(rng.uniform(-5.5, 5.5))
        grp_code = int(taxonomy.subject_groups[target_group])
        shot_hint = float(taxonomy.shot_scales[target_scale]["hint_code"])

        sample_id = f"{sid}_v23bal_{synth_idx:05d}"
        rel_out = f"samples/train/{sample_id}.jpg"
        cv2.imwrite(
            str(data_dir / rel_out),
            aug,
            [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
        )

        ref_t[0] = round(float(np.clip(ref_t[0], 0.05, 0.95)), 5)
        ref_t[1] = round(eff_foot_y, 5)
        ref_t[3] = round(bh_c, 5)

        out = dict(base_rec)
        out.update(
            {
                "sample_id": sample_id,
                "is_v23_synth": True,
                "is_real_human_gt": False,
                "split": "train",
                "image_rel_path": rel_out,
                "scene_class": target_scene,
                "scene_index": int(taxonomy.scene_to_index[target_scene]),
                "shot_scale": target_scale,
                "shot_scale_index": int(taxonomy.shot_scales[target_scale]["index"]),
                "subject_group": target_group,
                "subject_group_code": grp_code,
                "pose_multi_hot": pose_mh,
                "primary_pose_index": prim_idx,
                "filter_index": assign_v19_filter_index(aug, target_scene, target_scale, rng),
                "applied_pitch_deg": round(pitch_deg, 4),
                "applied_roll_deg": round(roll_deg, 4),
                "applied_zoom_ratio": round(zoom, 4),
                "telemetry": build_telemetry(
                    pitch_deg=pitch_deg,
                    roll_deg=roll_deg,
                    zoom_ratio=zoom,
                    subject_group_code=grp_code,
                    shot_scale_hint=shot_hint,
                ),
                "camera_reg_target": [
                    round(float(np.clip(ideal_pitch - pitch_deg, -22.0, 22.0)), 4),
                    round(float(-roll_deg), 4),
                    round(float(math.log2(ideal_zoom / max(0.25, zoom))), 4),
                    round(cx_c, 5),
                    round(cy_c, 5),
                    round(bh_c, 5),
                ],
                "foot_y_target": round(eff_foot_y, 5),
                "body_h_target": round(bh_c, 5),
                "contact_xy_target": [round(cx_c, 5), round(eff_foot_y, 5)],
                "ref_anchor_multi_hot": refs16,
                "metric_ref_target": [round(float(v), 5) for v in ref_t],
                "harmony_score_target": harmony_score,
                "harmony_reason": harmony_reason,
            }
        )
        return out

    scene_counts = Counter(str(r["scene_class"]) for r in train_rows)
    for sc_name in SCENE_CLASSES:
        need_sc = max(0, min_scene_rows - scene_counts[sc_name])
        pool = by_scene_v23.get(sc_name) or by_scene_all.get(sc_name) or []
        if not pool or need_sc == 0:
            continue
        for k in range(need_sc):
            base_r = pool[int(rng.integers(0, len(pool)))]
            des_g = ("HIM", "DUO", "HER", "CREW")[k % 4]
            des_s = "HALF_BODY" if (k % 3 == 1) else "FULL_BODY"
            grp, scl = _pick_compatible_group_and_scale(sc_name, des_g, des_s, valid_group_scales)
            cloned = _clone_train_row(base_r, sc_name, grp, scl)
            if cloned is not None:
                added.append(cloned)

    pose_counts = np.zeros(len(POSE_CLASSES), dtype=np.int64)
    for r in train_rows + added:
        pose_counts += (np.asarray(r["pose_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)

    for pmeta in taxonomy.poses:
        pidx = int(pmeta["index"])
        pid = str(pmeta["id"])
        need = max(0, min_pose_positives - int(pose_counts[pidx]))
        if need == 0:
            continue
        grp = str(pmeta["category"])
        scl = str(pmeta["shot_scale"])
        compat = list(pmeta["compatible_scenes"])
        v23_cand_pool: list[dict[str, Any]] = []
        all_cand_pool: list[dict[str, Any]] = []
        for sc in compat:
            v23_cand_pool.extend(by_scene_v23.get(sc, []))
            all_cand_pool.extend(by_scene_all.get(sc, []))
        cand_pool = v23_cand_pool if v23_cand_pool else all_cand_pool
        if not cand_pool:
            continue
        for _ in range(need):
            base_r = cand_pool[int(rng.integers(0, len(cand_pool)))]
            tgt_sc = (
                str(base_r["scene_class"])
                if str(base_r["scene_class"]) in compat
                else compat[int(rng.integers(0, len(compat)))]
            )
            cloned = _clone_train_row(base_r, tgt_sc, grp, scl, preferred_pose_id=pid)
            if cloned is not None:
                added.append(cloned)
                for pi, flag in enumerate(cloned["pose_multi_hot"]):
                    if flag > 0.5:
                        pose_counts[int(pi)] += 1

    return added


def _verify_all_splits_zero_leakage_v23(
    splits: dict[str, list[dict[str, Any]]],
    sid_to_pageid: dict[str, int],
    sid_to_sha1: dict[str, str],
    sid_to_dhash: dict[str, int],
    data_dir: Path,
) -> dict[str, Any]:
    """Exhaustively assert zero `source_image_id`, `commons_pageid`, `sha1`, and `dHash < 8` leakage across all splits."""
    primary_names = ("train", "val", "test", "test_v20", "test_v21", "test_v22", "test_v23")
    sids_by_split: dict[str, set[str]] = {}
    pageids_by_split: dict[str, set[int]] = {}
    sha1s_by_split: dict[str, set[str]] = {}
    dhash_arr_by_split: dict[str, np.ndarray] = {}
    missing_files_by_split: dict[str, int] = {}

    for name, rows in splits.items():
        sids = {str(r["source_image_id"]) for r in rows}
        sids_by_split[name] = sids
        pageids_by_split[name] = {sid_to_pageid[s] for s in sids if s in sid_to_pageid}
        sha1s_by_split[name] = {sid_to_sha1[s] for s in sids if s in sid_to_sha1}
        dhs: set[int] = set()
        for s in sids:
            if s in sid_to_dhash:
                dhs.add(sid_to_dhash[s])
        for r in rows:
            dh = _parse_dhash_int(r)
            if dh is not None:
                dhs.add(dh)
        dhash_arr_by_split[name] = np.array(sorted(dhs), dtype=np.uint64)
        missing_cnt = sum(1 for r in rows if not (data_dir / str(r["image_rel_path"])).is_file())
        if missing_cnt > 0:
            raise FileNotFoundError(f"Split '{name}' has {missing_cnt} missing sample JPEG files on disk!")
        missing_files_by_split[name] = missing_cnt

    for hold_name in ("test", "test_v20", "test_v21", "test_v22", "test_v23"):
        assert_no_group_leakage(splits["train"], splits["val"], splits[hold_name])

    sid_overlaps: dict[str, int] = {}
    pageid_overlaps: dict[str, int] = {}
    sha1_overlaps: dict[str, int] = {}
    min_dhash_by_pair: dict[str, int] = {}
    total_lt8_pairs = 0

    for i in range(len(primary_names)):
        for j in range(i + 1, len(primary_names)):
            na, nb = primary_names[i], primary_names[j]
            key = f"{na}_{nb}"
            sid_ov = len(sids_by_split[na] & sids_by_split[nb])
            pid_ov = len(pageids_by_split[na] & pageids_by_split[nb])
            sha_ov = len(sha1s_by_split[na] & sha1s_by_split[nb])
            min_dh, lt8 = _min_cross_array_hamming_u64(dhash_arr_by_split[na], dhash_arr_by_split[nb])

            sid_overlaps[key] = sid_ov
            pageid_overlaps[key] = pid_ov
            sha1_overlaps[key] = sha_ov
            min_dhash_by_pair[key] = min_dh
            total_lt8_pairs += lt8

            if sid_ov > 0:
                raise ValueError(f"source_image_id leakage detected between {na} and {nb}: {sid_ov}")
            if pid_ov > 0:
                raise ValueError(f"commons_pageid leakage detected between {na} and {nb}: {pid_ov}")
            if sha_ov > 0:
                raise ValueError(f"sha1 leakage detected between {na} and {nb}: {sha_ov}")
            if min_dh < MIN_DHASH_HAMMING or lt8 > 0:
                raise ValueError(
                    f"dHash < {MIN_DHASH_HAMMING} near-duplicate detected between {na} and {nb}: "
                    f"min_dhash={min_dh}, pairs_lt_8={lt8}"
                )

    for legacy_test in ("test_v18", "test_v19"):
        if legacy_test in splits and splits[legacy_test]:
            key = f"{legacy_test}_test_v23"
            sid_ov = len(sids_by_split[legacy_test] & sids_by_split["test_v23"])
            min_dh, _ = _min_cross_array_hamming_u64(
                dhash_arr_by_split[legacy_test],
                dhash_arr_by_split["test_v23"],
            )
            sid_overlaps[key] = sid_ov
            min_dhash_by_pair[key] = min_dh
            if sid_ov > 0 or min_dh < MIN_DHASH_HAMMING:
                raise ValueError(f"Leakage between {legacy_test} and test_v23: sid_ov={sid_ov}, min_dhash={min_dh}")

    global_min_dhash = min(min_dhash_by_pair.values())
    return {
        "train_val_intersection": 0,
        "train_test_intersection": 0,
        "train_test_v20_intersection": 0,
        "train_test_v21_intersection": 0,
        "train_test_v22_intersection": 0,
        "train_test_v23_intersection": 0,
        "test_v22_test_v23_intersection": 0,
        "source_image_id_overlaps": sid_overlaps,
        "commons_pageid_overlaps": pageid_overlaps,
        "sha1_overlaps": sha1_overlaps,
        "min_cross_split_dhash_hamming": min_dhash_by_pair,
        "global_min_cross_split_dhash": global_min_dhash,
        "cross_split_pairs_dhash_lt_8": total_lt8_pairs,
        "missing_sample_files_by_split": missing_files_by_split,
    }


def _count_real_photo_rows(rows: list[dict[str, Any]]) -> int:
    real_cnt = 0
    for r in rows:
        sid = str(r.get("sample_id", ""))
        if any(tok in sid for tok in ("_v15_", "_v20bal_", "_v21bal_", "_v22bal_", "_v23bal_")):
            continue
        if any(
            bool(r.get(f, False))
            for f in (
                "is_v16_synth",
                "is_v17_synth",
                "is_v18_synth",
                "is_v19_synth",
                "is_v20_synth",
                "is_v21_synth",
                "is_v22_synth",
                "is_v23_synth",
            )
        ):
            continue
        real_cnt += 1
    return real_cnt


def _summarize_v23_regimes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    far_le_032 = sum(1 for r in rows if float(r["camera_reg_target"][5]) <= 0.32)
    far_bucket = sum(1 for r in rows if float(r["camera_reg_target"][5]) < 0.36)
    mid_bucket = sum(1 for r in rows if 0.36 <= float(r["camera_reg_target"][5]) <= 0.62)
    near_bucket = sum(1 for r in rows if float(r["camera_reg_target"][5]) > 0.62)
    tilted_gt_8 = sum(1 for r in rows if abs(float(r.get("applied_roll_deg", 0.0))) > 8.0)
    steep_down = sum(1 for r in rows if float(r.get("applied_pitch_deg", 0.0)) <= -24.0)
    steep_up = sum(1 for r in rows if float(r.get("applied_pitch_deg", 0.0)) >= 20.0)
    by_group = Counter(str(r.get("subject_group", "HER")) for r in rows)
    return {
        "total_views": len(rows),
        "far_depth_h_le_032": far_le_032,
        "far_depth_fraction": round(far_le_032 / n, 4),
        "distance_buckets": {
            "FAR": far_bucket,
            "MID": mid_bucket,
            "NEAR": near_bucket,
        },
        "tilted_abs_roll_gt_8": tilted_gt_8,
        "tilted_roll_fraction": round(tilted_gt_8 / n, 4),
        "pitch_regimes": {
            "normal_pitch": len(rows) - steep_down - steep_up,
            "steep_down_ground_le_neg24": steep_down,
            "steep_up_sky_ge_pos20": steep_up,
        },
        "subject_groups": {g: int(by_group.get(g, 0)) for g in ("HER", "HIM", "DUO", "CREW")},
    }


def build_v23_10k_far_group_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_pose_positives: int = MIN_POSE_POSITIVES_V23,
    seed: int = 202623,
) -> dict[str, Any]:
    """Build and verify the v23 10,650+ CC Far-Depth Log-Scale & HIM/DUO Group-Balanced RL dataset."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.scene_to_index) == 22, f"Expected 22 scenes, got {len(taxonomy.scene_to_index)}"
    assert len(taxonomy.poses) == 104, f"Expected 104 poses in taxonomy_v1.json, got {len(taxonomy.poses)}"
    assert len(POSE_CLASSES) == 104, f"Expected 104 POSE_CLASSES in tigris_director_net.py, got {len(POSE_CLASSES)}"
    pose_id_to_idx = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    # 1. Collect all pre-v23 baseline fingerprints across raw, v18, v19, v20, v21, v22 & existing manifests
    baseline = _collect_baseline_fingerprints_v23(data_dir)
    sid_to_pageid: dict[str, int] = dict(baseline["sid_to_pageid"])
    sid_to_sha1: dict[str, str] = dict(baseline["sid_to_sha1"])
    sid_to_dhash: dict[str, int] = dict(baseline["sid_to_dhash"])

    # 2. Load train/val (stripping any prior v23 rows for idempotency) and read untouched holdout manifests
    train_base = [r for r in _read_raw_jsonl(manifests_dir / "train.jsonl") if not _is_v23_row(r)]
    val_base = [r for r in _read_raw_jsonl(manifests_dir / "val.jsonl") if not _is_v23_row(r)]
    test_rows = _read_raw_jsonl(manifests_dir / "test.jsonl")
    test_v18_rows = _read_raw_jsonl(manifests_dir / "test_v18_scenic.jsonl")
    test_v19_rows = _read_raw_jsonl(manifests_dir / "test_v19_holiday_beach.jsonl")
    test_v20_rows = _read_raw_jsonl(manifests_dir / "test_v20_1000plus_holdout.jsonl")
    test_v21_rows = _read_raw_jsonl(manifests_dir / "test_v21_1000plus_holdout.jsonl")
    test_v22_rows = _read_raw_jsonl(manifests_dir / "test_v22_hard_holdout.jsonl")

    # 3. Cross-deduplicate v23_shard_far + v23_shard_him_duo against all 6 prior indices (+ auto top-up if < 1,860)
    v23_merged_unique, dedup_report = merge_and_deduplicate_v23_shards(
        data_dir=data_dir,
        baseline=baseline,
    )
    for rec in v23_merged_unique:
        sid = str(rec["source_image_id"])
        sid_to_pageid[sid] = int(rec["commons_pageid"])
        sid_to_sha1[sid] = str(rec["sha1"])
        sid_to_dhash[sid] = int(str(rec["dhash_hex"]), 16)

    missing_v23_source_files = sum(
        1 for rec in v23_merged_unique if not (data_dir / str(rec["image_rel_path"])).is_file()
    )
    assert missing_v23_source_files == 0, f"Found {missing_v23_source_files} missing v23 source CC files!"

    # 4. Stratified zero-leakage split: 160 unseen test_v23_10k_holdout, 100 unseen val, >= 1,590 unseen train
    v23_tr_srcs, v23_va_srcs, v23_te_srcs = partition_v23_cc_photos(
        v23_photos=v23_merged_unique,
        n_test=HOLDOUT_TEST_PHOTO_COUNT,
        n_val=VAL_NEW_PHOTO_COUNT,
        seed=seed,
    )
    v23_train_cc_by_sid = {str(r["source_image_id"]): r for r in v23_tr_srcs}

    rng = np.random.default_rng(seed)
    train_views_per_photo = max(8, min(10, int(math.ceil(15400.0 / max(1, len(v23_tr_srcs))))))
    LOGGER.info(
        "Synthesizing v23 FAR/HIM/DUO/tilted-roll views: train=%d photos x %d views, val=%d x 2, test_v23=%d x 2",
        len(v23_tr_srcs),
        train_views_per_photo,
        len(v23_va_srcs),
        len(v23_te_srcs),
    )

    v23_train_cc_rows = synthesize_v23_cc_views(
        cc_records=v23_tr_srcs,
        split_dir_name="train",
        views_per_photo=train_views_per_photo,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        rng=rng,
    )
    v23_val_rows = synthesize_v23_cc_views(
        cc_records=v23_va_srcs,
        split_dir_name="val",
        views_per_photo=2,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        rng=rng,
    )
    v23_test_rows = synthesize_v23_cc_views(
        cc_records=v23_te_srcs,
        split_dir_name="test_v23_10k_holdout",
        views_per_photo=2,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        rng=rng,
    )

    merged_train_pre_topup = train_base + v23_train_cc_rows
    pose_balance_rows = _topup_v23_train_poses_and_scenes(
        train_rows=merged_train_pre_topup,
        v23_train_cc_by_sid=v23_train_cc_by_sid,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        min_pose_positives=min_pose_positives,
        min_scene_rows=MIN_SCENE_TRAIN_ROWS_V23,
        rng=rng,
    )

    final_train = merged_train_pre_topup + pose_balance_rows
    final_val = val_base + v23_val_rows

    # 5. Exhaustive zero-leakage & 104-pose schema quality verification BEFORE writing train/val/test_v23
    leakage_audit = _verify_all_splits_zero_leakage_v23(
        splits={
            "train": final_train,
            "val": final_val,
            "test": test_rows,
            "test_v20": test_v20_rows,
            "test_v21": test_v21_rows,
            "test_v22": test_v22_rows,
            "test_v23": v23_test_rows,
            "test_v18": test_v18_rows,
            "test_v19": test_v19_rows,
        },
        sid_to_pageid=sid_to_pageid,
        sid_to_sha1=sid_to_sha1,
        sid_to_dhash=sid_to_dhash,
        data_dir=data_dir,
    )

    q_train = validate_v15_manifest_quality(final_train, "train")
    q_val = validate_v15_manifest_quality(final_val, "val")
    q_test = validate_v15_manifest_quality(test_rows, "test")
    q_test_v20 = validate_v15_manifest_quality(test_v20_rows, "test_v20_1000plus_holdout") if test_v20_rows else {}
    q_test_v21 = validate_v15_manifest_quality(test_v21_rows, "test_v21_1000plus_holdout") if test_v21_rows else {}
    q_test_v22 = validate_v15_manifest_quality(test_v22_rows, "test_v22_hard_holdout") if test_v22_rows else {}
    q_test_v23 = validate_v15_manifest_quality(v23_test_rows, "test_v23_10k_holdout")

    # Write ONLY train.jsonl, val.jsonl, and test_v23_10k_holdout.jsonl (leaving test..test_v22 100% untouched!)
    _write_jsonl(manifests_dir / "train.jsonl", final_train)
    _write_jsonl(manifests_dir / "val.jsonl", final_val)
    _write_jsonl(manifests_dir / "test_v23_10k_holdout.jsonl", v23_test_rows)

    for mfile in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
        "test_v21_1000plus_holdout.jsonl",
        "test_v22_hard_holdout.jsonl",
        "test_v23_10k_holdout.jsonl",
    ):
        mpath = manifests_dir / mfile
        if mpath.is_file():
            _ = load_manifest(mpath)

    train_pose_cnts = np.zeros(len(POSE_CLASSES), dtype=np.int64)
    for r in final_train:
        train_pose_cnts += (np.asarray(r["pose_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)
    train_pose_dist = {POSE_CLASSES[i]: int(train_pose_cnts[i]) for i in range(len(POSE_CLASSES))}
    min_pose_pair = min(train_pose_dist.items(), key=lambda kv: kv[1])
    max_pose_pair = max(train_pose_dist.items(), key=lambda kv: kv[1])
    assert min_pose_pair[1] >= 1250, f"Expected all 104 poses >= 1250 positives, got min={min_pose_pair}"

    total_cc_all_versions = (
        int(baseline["v10_v17_cc_count"])
        + int(baseline["v18_count"])
        + int(baseline["v19_count"])
        - int(baseline["legacy_pruned_cc_count"])
        + int(baseline["v20_count"])
        + int(baseline["v21_count"])
        + int(baseline["v22_count"])
        + len(v23_merged_unique)
    )
    assert total_cc_all_versions >= 10650, (
        f"Expected >= 10650 total unique CC photos across all versions, got {total_cc_all_versions}"
    )
    total_unique_sources_all = (
        int(baseline["raw_count"])
        + int(baseline["v18_count"])
        + int(baseline["v19_count"])
        - int(baseline["legacy_pruned_cc_count"])
        + int(baseline["v20_count"])
        + int(baseline["v21_count"])
        + int(baseline["v22_count"])
        + len(v23_merged_unique)
    )
    assert total_unique_sources_all > 16000, (
        f"Expected > 16000 total unique source photos across all datasets, got {total_unique_sources_all}"
    )
    real_train_rows = _count_real_photo_rows(final_train)

    eda_summary: dict[str, Any] = {
        "version": "v23_10650plus_cc_far_logscale_him_duo_grpo_dpo_rl_22scenes_104poses_16rulers",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": len(REF_ANCHOR_CLASSES),
        "v23_new_unique_cc_photos": len(v23_merged_unique),
        "total_unique_cc_photos_all_versions": total_cc_all_versions,
        "total_unique_source_photos_all_datasets": total_unique_sources_all,
        "missing_cc_source_files_on_disk": int(baseline["missing_prev_cc_files"]) + missing_v23_source_files,
        "unique_cc_breakdown_by_version": {
            "v10_v17_openverse_wikimedia_cc": int(baseline["v10_v17_cc_count"]),
            "v18_pinterest_scenic_cc": int(baseline["v18_count"]),
            "v19_holiday_tet_beach_cc": int(baseline["v19_count"]),
            "legacy_cross_split_cc_duplicates_removed": int(baseline["legacy_pruned_cc_count"]),
            "v20_new_1000plus_cc": int(baseline["v20_count"]),
            "v21_new_1000plus_cc": int(baseline["v21_count"]),
            "v22_new_2400plus_cc": int(baseline["v22_count"]),
            "v23_new_1850plus_cc": len(v23_merged_unique),
        },
        "zero_group_leakage_verified": True,
        "zero_leakage_audit": leakage_audit,
        "v23_shard_dedup_report": dedup_report,
        "v23_split_partition": {
            "unique_cc_photos": {
                "train": len(v23_tr_srcs),
                "val": len(v23_va_srcs),
                "test_v23_10k_holdout": len(v23_te_srcs),
            },
            "synthesized_views": {
                "train_new_real_cc_views": len(v23_train_cc_rows),
                "train_pose_scene_balance_views": len(pose_balance_rows),
                "val_new_views": len(v23_val_rows),
                "test_v23_10k_holdout_views": len(v23_test_rows),
            },
            "regime_breakdown": {
                "train_v23_new_real_views": _summarize_v23_regimes(v23_train_cc_rows),
                "train_v23_all_added_views": _summarize_v23_regimes(v23_train_cc_rows + pose_balance_rows),
                "val_v23_new_views": _summarize_v23_regimes(v23_val_rows),
                "test_v23_10k_holdout": _summarize_v23_regimes(v23_test_rows),
            },
        },
        "quality_audit": {
            "train": q_train,
            "val": q_val,
            "test": q_test,
            "test_v20_1000plus_holdout": q_test_v20,
            "test_v21_1000plus_holdout": q_test_v21,
            "test_v22_hard_holdout": q_test_v22,
            "test_v23_10k_holdout": q_test_v23,
        },
        "counts": {
            "train_v22_base": len(train_base),
            "train_v23_new_real_cc_views": len(v23_train_cc_rows),
            "train_v23_pose_balance_views": len(pose_balance_rows),
            "train_total": len(final_train),
            "train_real_photograph_rows": real_train_rows,
            "val_total": len(final_val),
            "test_longitudinal_total": len(test_rows),
            "test_v18_scenic_total": len(test_v18_rows),
            "test_v19_holiday_beach_total": len(test_v19_rows),
            "test_v20_1000plus_holdout_total": len(test_v20_rows),
            "test_v21_1000plus_holdout_total": len(test_v21_rows),
            "test_v22_hard_holdout_total": len(test_v22_rows),
            "test_v23_10k_holdout_total": len(v23_test_rows),
            "test_real_human_gt_untouched": sum(1 for r in test_rows if r.get("is_real_human_gt")),
        },
        "scene_distribution_v23_unique_cc": dedup_report["by_scene"],
        "scene_distribution_train": {
            sc: sum(1 for r in final_train if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "scene_distribution_val": {
            sc: sum(1 for r in final_val if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "scene_distribution_test_v23_10k_holdout": {
            sc: sum(1 for r in v23_test_rows if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "pose_positive_counts_train": train_pose_dist,
        "pose_coverage_train": {
            "min_pose": list(min_pose_pair),
            "max_pose": list(max_pose_pair),
            "all_104_poses_ge_1250": bool(min_pose_pair[1] >= 1250),
        },
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_summary = artifacts_dir / "data_eda_v23_summary.json"
    out_summary.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v23 10,650+ CC Far-Depth & HIM/DUO RL dataset summary to %s", out_summary)
    return eda_summary


if __name__ == "__main__":
    summary = build_v23_10k_far_group_dataset()
    print(
        json.dumps(
            {
                "v23_new_unique_cc_photos": summary["v23_new_unique_cc_photos"],
                "total_unique_cc_photos_all_versions": summary["total_unique_cc_photos_all_versions"],
                "total_unique_source_photos_all_datasets": summary["total_unique_source_photos_all_datasets"],
                "counts": summary["counts"],
                "pose_coverage_train": summary["pose_coverage_train"],
                "regime_breakdown_test_v23": summary["v23_split_partition"]["regime_breakdown"]["test_v23_10k_holdout"],
                "global_min_cross_split_dhash": summary["zero_leakage_audit"]["global_min_cross_split_dhash"],
            },
            indent=2,
        )
    )
