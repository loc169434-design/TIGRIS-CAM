"""Stage 2 v21 Dataset Builder: +1,050+ Brand-New Creative Commons Photos (+2,500+ across v20+v21, 5,820+ Total CC)
& Curriculum GRPO RL-Aligned 22-Scene / 100-Pose / 16-Ruler Dataset.

Implements cross-shard & cross-version deduplication, automatic Wikimedia Commons top-up, and zero-leakage
stratified partitioning for TigrisDirectorNet v21:

1. **Cross-Shard & 4-Index Deduplication + Optional Wikimedia Commons Top-Up (`>= 1,050` brand-new v21 CC photos)**:
   - Merges `open_media/v21_shard_a/shard_v21_a_index.jsonl` and `open_media/v21_shard_b/shard_v21_b_index.jsonl`.
   - Deduplicates every candidate across both shards AND against ALL FOUR prior indices:
     * `raw_index.jsonl`
     * `open_media/v18_pinterest_scenic/v18_scenic_index.jsonl`
     * `open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
     * `open_media/v20_merged_1000plus_index.jsonl`
     plus all existing manifests by `source_image_id`, `commons_pageid`, disk `sha1`, and `64-bit dHash`
     (Hamming distance `< 8` rejected on both 640px source JPEGs and 224x224 optical crops).
   - Automatically tops up fresh Creative Commons Wikimedia photographs into `open_media/v21_topup/images/`
     whenever cross-deduplication yields `< 1,050` unique new CC photos.
   - Saves the unified master index to `data/open_media/v21_merged_1000plus_index.jsonl`.

2. **Zero-Leakage Stratified Group Split (`source_image_id`, `commons_pageid`, `sha1`, `dHash >= 8`)**:
   - **120 unseen v21 CC photos** (`240` views across all 22 scenes) -> `manifests/test_v21_1000plus_holdout.jsonl`.
   - **80 unseen v21 CC photos** (`160` views across all 22 scenes) -> appended to `manifests/val.jsonl`.
   - **Remaining >= 850 unseen v21 CC photos** (~6,900+ multi-scale / group / telemetry real-photo views)
     -> appended to `manifests/train.jsonl` (~77,800+ rows total, ~35,500+ authentic real-photo rows).
   - Leaves `test.jsonl`, `test_v18_scenic.jsonl`, `test_v19_holiday_beach.jsonl`, and
     `test_v20_1000plus_holdout.jsonl` 100% untouched on disk.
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
_v17_mod = importlib.import_module("data_synth.14_build_v17_core_mastery_dataset")
_v18_mod = importlib.import_module("data_synth.15_build_v18_pinterest_scenic_dataset")
_v19_mod = importlib.import_module("data_synth.16_build_v19_holiday_tet_beach_dataset")
_v20_mod = importlib.import_module("data_synth.18_build_v20_1000plus_rl_dataset")

PoliteRateLimiter = _vn_mod.PoliteRateLimiter
_create_http_session = _vn_mod._create_http_session
_request_with_backoff = _vn_mod._request_with_backoff
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

optical_center_crop_224 = _v15_mod.optical_center_crop_224
validate_v15_manifest_quality = _v15_mod.validate_v15_manifest_quality
synthesize_natural_mirror_frame_224 = _v16_mod.synthesize_natural_mirror_frame_224
optical_step_back_224 = _v17_mod.optical_step_back_224
compute_pinterest_pleasing_anchor_224 = _v18_mod.compute_pinterest_pleasing_anchor_224
assign_v19_filter_index = _v19_mod.assign_v19_filter_index
compute_v19_pose_targets = _v19_mod.compute_v19_pose_targets

V20_EXCLUDE_SUBSTRINGS = _v20_mod.V20_EXCLUDE_SUBSTRINGS
V20_TRAIN_VIEW_SPECS = _v20_mod.V20_TRAIN_VIEW_SPECS
DEFAULT_V20_VIEW_SPECS = _v20_mod.DEFAULT_V20_VIEW_SPECS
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

LOGGER = ElapsedLogger("tigris.data_synth.v21")

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MAX_FALLBACK_BYTES = 3_200_000
MIN_NEW_V21_CC_PHOTOS = 1050
TOPUP_TARGET_V21_CC_PHOTOS = 1085
HOLDOUT_TEST_PHOTO_COUNT = 120
VAL_NEW_PHOTO_COUNT = 80
MIN_POSE_POSITIVES_V21 = 1050
MIN_SCENE_TRAIN_ROWS_V21 = 1750
MIN_DHASH_HAMMING = 8

SHARD_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "v21_shard_a",
        (
            "open_media/v21_shard_a/shard_v21_a_index.jsonl",
            "open_media/v21_shard_a/shard_a_index.jsonl",
        ),
    ),
    (
        "v21_shard_b",
        (
            "open_media/v21_shard_b/shard_v21_b_index.jsonl",
            "open_media/v21_shard_b/shard_b_index.jsonl",
        ),
    ),
)

V21_TOPUP_QUERIES: dict[str, tuple[str, ...]] = {
    "festive_holiday_tet": (
        "Tet flower street Nguyen Hue",
        "yellow apricot blossom pot Vietnam",
        "peach blossom market Tet Vietnam",
        "Lunar New Year temple lanterns",
        "Vienna Christmas market lights",
        "Strasbourg Christmas tree decorations",
        "holiday wreath warm cafe lights",
        "red paper lanterns pagoda courtyard",
    ),
    "waterfront_beach": (
        "Mediterranean sandy cove beach",
        "tropical lagoon palm beach",
        "wooden pier sunset ocean",
        "coastal boardwalk sea horizon",
        "golden hour waves sandy shore",
        "Phu Quoc beach palm trees",
    ),
    "night_city": (
        "rainy night street neon reflections",
        "Kyoto Pontocho lantern alley night",
        "Taipei night street lights",
        "Hoi An river lanterns evening",
        "illuminated pedestrian bridge night",
        "evening street cafe fairy lights",
    ),
    "mountain_scenic_view": (
        "Mu Cang Chai rice terraces",
        "Sapa valley mountain mist",
        "Swiss Alps wooden overlook trail",
        "highland tea plantation hills",
        "pine ridge mountain viewpoint",
    ),
    "garden_flowers": (
        "cherry blossom park walkway",
        "rose pergola garden path",
        "cosmos flower meadow garden",
        "lotus pond wooden pavilion",
        "tulip botanical garden path",
    ),
    "park_foliage": (
        "Arashiyama bamboo grove path",
        "autumn maple park pathway",
        "banyan tree park footpath",
        "shaded botanical lawn trees",
    ),
    "cafe_table": (
        "Parisian bistro rattan chairs sidewalk",
        "espresso bar wooden table chairs",
        "courtyard tea house wooden table",
        "patio coffee shop plants table",
        "specialty coffee wooden counter seating",
    ),
    "indoor_window": (
        "heritage wooden shutter window daylight",
        "bay window seat cushions sunlight",
        "conservatory glass window plants",
        "cafe window table morning light",
    ),
    "mirror_elevator_indoor": (
        "boutique dressing room mirror",
        "hotel elevator lobby metallic doors",
        "ornate wall mirror hallway interior",
        "modern apartment full length mirror",
    ),
    "bookstore_workspace": (
        "wooden study desk library lamps",
        "used bookshop wooden aisles",
        "architectural studio wooden desk",
        "university reading room wooden tables",
    ),
    "doorway_shopfront": (
        "bakery storefront wooden door",
        "florist shopfront entrance flowers",
        "colonial shophouse wooden doorway",
        "arched timber doorway courtyard",
    ),
    "vehicle_motorbike_side": (
        "Honda Super Cub parked street",
        "vintage Vespa parked cobblestone",
        "bicycle front basket street facade",
        "parked classic car urban curb",
    ),
    "tree_pole_pillar": (
        "cast iron streetlamp tree sidewalk",
        "stone arcade column walkway",
        "plane tree trunk city boulevard",
        "brick colonnade pillar courtyard",
    ),
    "stairs_steps": (
        "stone temple staircase steps",
        "museum grand outdoor steps",
        "terraced garden stone steps",
        "heritage porch steps railing",
    ),
    "ledge_bench": (
        "wrought iron bench park path",
        "stone seawall promenade ledge",
        "courtyard wooden bench garden",
    ),
    "corridor_arch": (
        "brick cloister arched corridor",
        "covered veranda wooden columns",
        "colonial arcade arched walkway",
    ),
    "wall_facade": (
        "ivy covered brick wall street",
        "ochre stucco heritage facade",
        "minimalist concrete architectural wall",
    ),
    "railing_balcony": (
        "wrought iron balcony overlook",
        "riverfront stone balustrade",
        "wooden deck railing ocean view",
    ),
    "rooftop_skyline": (
        "rooftop terrace skyline sunset",
        "skydeck observation terrace city",
        "rooftop lounge city lights",
    ),
    "street_walkway": (
        "cobblestone pedestrian lane old town",
        "tree lined boulevard sidewalk",
        "lantern street pedestrian walkway",
    ),
    "crosswalk_intersection": (
        "avenue pedestrian crossing city",
        "urban street corner zebra crossing",
    ),
    "open_plaza": (
        "cathedral forecourt stone square",
        "museum plaza tiled courtyard",
    ),
}


def _is_v21_row(rec: dict[str, Any]) -> bool:
    ds = str(rec.get("source_dataset", ""))
    sid = str(rec.get("source_image_id", ""))
    return (
        ds.startswith("v21_")
        or sid.startswith("v21_")
        or bool(rec.get("is_v21_synth"))
    )


def _parse_all_record_dhashes(rec: dict[str, Any]) -> set[int]:
    out: set[int] = set()
    for k in ("dhash_hex", "dhash_224_hex", "dhash"):
        raw = rec.get(k)
        if raw is None:
            continue
        s = str(raw).strip().lower().removeprefix("0x")
        if s:
            try:
                out.add(int(s, 16) & 0xFFFFFFFFFFFFFFFF)
            except ValueError:
                continue
    return out


def _compute_disk_hash_entry(args: tuple[str, Path]) -> tuple[str, str | None, int | None]:
    sid, path = args
    if not path.is_file():
        return sid, None, None
    raw_bytes = path.read_bytes()
    sha1 = hashlib.sha1(raw_bytes).hexdigest()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return sid, sha1, None
    dh = compute_dhash_bgr(bgr)
    return sid, sha1, dh


def _resolve_v21_shard_image_path(rec: dict[str, Any], shard_index_path: Path, data_dir: Path) -> Path | None:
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
    for stem in filter(None, [sid, f"v21_cc_{pid}" if pid else ""]):
        for sub in ("images", "images_640", "images_224"):
            for ext in (".jpg", ".jpeg", ".png"):
                candidates.append(shard_dir / sub / f"{stem}{ext}")
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def _collect_baseline_fingerprints_v21(data_dir: Path) -> dict[str, Any]:
    """Load ALL FOUR prior indices (`raw`, `v18`, `v19`, `v20`) + existing non-v21 manifests & disk hashes."""
    raw_rows = _read_raw_jsonl(data_dir / "raw_index.jsonl")
    if not raw_rows:
        raw_rows = _read_raw_jsonl(data_dir / "open_media" / "raw_index.jsonl")

    v18_rows = _read_raw_jsonl(data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl")
    if not v18_rows:
        v18_rows = _read_raw_jsonl(data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl")

    v19_rows = _read_raw_jsonl(data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl")
    v20_rows = _read_raw_jsonl(data_dir / "open_media" / "v20_merged_1000plus_index.jsonl")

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

    for r in v18_rows + v19_rows + v20_rows:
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
    active_non_v21_sids: set[str] = set()
    for mname in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
    ):
        for r in _read_raw_jsonl(manifests_dir / mname):
            if _is_v21_row(r):
                continue
            sid = str(r["source_image_id"])
            active_non_v21_sids.add(sid)
            dh = _parse_dhash_int(r)
            if dh is not None:
                extra_dhashes.add(dh)
                sid_to_dhash.setdefault(sid, dh)
            pid = _parse_pageid(r)
            if pid is not None and not sid.startswith(("coco_", "sun397_")):
                sid_to_pageid.setdefault(sid, pid)

    disk_tasks = list(sid_to_img.items())
    disk_dhashes: set[int] = set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for sid, disk_sha1, disk_dh in pool.map(_compute_disk_hash_entry, disk_tasks):
            if disk_sha1:
                sid_to_sha1[sid] = disk_sha1
            if disk_dh is not None:
                sid_to_dhash[sid] = disk_dh
                disk_dhashes.add(disk_dh)

    all_dhashes = set(sid_to_dhash.values()) | extra_dhashes | disk_dhashes

    # Active pre-v21 unique CC & total source counts matching data_eda_v20_summary.json (4,770 CC / 10,172 total)
    legacy_pruned_cc = {
        sid
        for sid in (set(sid_to_dataset.keys()) - active_non_v21_sids)
        if sid.startswith(("v18_cc_", "v19_cc_"))
    }
    v10_v17_cc_count = sum(
        1
        for sid, ds in sid_to_dataset.items()
        if ds in {"vietnam_open", "vnasia_commons"} or sid.startswith(("vnopen_", "vnasia_"))
    )

    LOGGER.info(
        "Loaded v21 baseline fingerprints: %d source IDs (raw=%d, v18=%d, v19=%d, v20=%d, pruned_legacy=%d), "
        "%d pageids, %d sha1s, %d 64-bit dHashes",
        len(sid_to_dataset),
        len(raw_rows),
        len(v18_rows),
        len(v19_rows),
        len(v20_rows),
        len(legacy_pruned_cc),
        len(set(sid_to_pageid.values())),
        len(set(sid_to_sha1.values())),
        len(all_dhashes),
    )
    return {
        "raw_count": len(raw_rows),
        "v10_v17_cc_count": v10_v17_cc_count,
        "v18_count": len(v18_rows),
        "v19_count": len(v19_rows),
        "v20_count": len(v20_rows),
        "legacy_pruned_cc_count": len(legacy_pruned_cc),
        "sid_to_pageid": sid_to_pageid,
        "sid_to_sha1": sid_to_sha1,
        "sid_to_dhash": sid_to_dhash,
        "seen_sids": set(sid_to_dataset.keys()) | active_non_v21_sids,
        "seen_pageids": set(sid_to_pageid.values()),
        "seen_sha1s": set(sid_to_sha1.values()),
        "seen_dhashes": all_dhashes,
    }


def _topup_v21_commons_if_needed(
    data_dir: Path,
    accepted: list[dict[str, Any]],
    seen_sids: set[str],
    seen_pageids: set[int],
    seen_sha1s: set[str],
    seen_dhashes_list: list[int],
    target_total: int = TOPUP_TARGET_V21_CC_PHOTOS,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch top-up Creative Commons Wikimedia photos into `v21_topup/images/` whenever `< 1,050`."""
    if len(accepted) >= MIN_NEW_V21_CC_PHOTOS:
        return accepted, 0

    ensure_ssl_certs()
    topup_dir = data_dir / "open_media" / "v21_topup" / "images"
    topup_dir.mkdir(parents=True, exist_ok=True)

    added_topup = 0
    session = _create_http_session()
    limiter = PoliteRateLimiter(min_interval_sec=0.22)
    cand_pageids: set[int] = set(seen_pageids)
    pool_u64 = np.array(seen_dhashes_list, dtype=np.uint64)

    for gsr_offset in (0, 50, 100):
        if len(accepted) >= target_total:
            break
        need_total = max(1, target_total - len(accepted))
        LOGGER.info(
            "v21 cross-dedup count=%d (< %d). Fetching >= %d top-up CC Wikimedia photos (offset=%d) into %s...",
            len(accepted),
            MIN_NEW_V21_CC_PHOTOS,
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
            for q in V21_TOPUP_QUERIES.get(sc, (sc.replace("_", " "),)):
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
                sid = f"v21_topup_cc_{pageid}"
                if sid in seen_sids:
                    continue
                rel_path = f"open_media/v21_topup/images/{sid}.jpg"
                (data_dir / rel_path).write_bytes(jpg_bytes)

                seen_sids.add(sid)
                seen_pageids.add(pageid)
                seen_sha1s.add(sha1)
                seen_dhashes_list.extend([dh_raw, dh_224])
                pool_u64 = np.array(seen_dhashes_list, dtype=np.uint64)

                accepted.append(
                    {
                        "source_image_id": sid,
                        "source_dataset": "v21_wikimedia_1000plus",
                        "shard_origin": "v21_topup",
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

    LOGGER.info("Added %d top-up CC Wikimedia photos (new v21 total=%d)", added_topup, len(accepted))
    return accepted, added_topup


def merge_and_deduplicate_v21_shards(
    data_dir: Path,
    baseline: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cross-deduplicate `v21_shard_a` + `v21_shard_b` against `raw`, `v18`, `v19`, `v20` and each other."""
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
                f"Required v21 harvester shard manifest not found for {shard_name}: tried {rel_candidates}"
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

        img_path = _resolve_v21_shard_image_path(rec, idx_path, data_dir)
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
        sid = raw_sid if (raw_sid.startswith("v21_") and raw_sid not in seen_sids) else f"v21_cc_{pageid}"
        if sid in seen_sids:
            sid = f"v21_{shard_name.removeprefix('v21_')}_{pageid}"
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
                "source_dataset": "v21_wikimedia_1000plus",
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

    accepted, added_topup = _topup_v21_commons_if_needed(
        data_dir=data_dir,
        accepted=accepted,
        seen_sids=seen_sids,
        seen_pageids=seen_pageids,
        seen_sha1s=seen_sha1s,
        seen_dhashes_list=seen_dhashes_list,
        target_total=TOPUP_TARGET_V21_CC_PHOTOS,
    )
    if added_topup > 0:
        accepted_by_shard["v21_topup"] = added_topup

    if len(accepted) < MIN_NEW_V21_CC_PHOTOS:
        raise RuntimeError(
            f"Hard requirement failed: expected >= {MIN_NEW_V21_CC_PHOTOS} unique v21 CC photos, got {len(accepted)}"
        )

    accepted.sort(key=lambda r: (str(r["scene_class"]), int(r["commons_pageid"]), str(r["source_image_id"])))
    merged_index_path = data_dir / "open_media" / "v21_merged_1000plus_index.jsonl"
    _write_jsonl(merged_index_path, accepted)
    LOGGER.info(
        "Saved %d cross-deduplicated unique v21 CC photos to %s (rejected=%s)",
        len(accepted),
        merged_index_path,
        dict(reject_reasons),
    )

    dedup_report = {
        "raw_shard_counts": raw_counts_by_shard,
        "accepted_by_shard": dict(accepted_by_shard),
        "topup_added": added_topup,
        "rejected_by_reason": dict(reject_reasons),
        "total_accepted_unique_v21_cc": len(accepted),
        "by_scene": {sc: sum(1 for r in accepted if r["scene_class"] == sc) for sc in SCENE_CLASSES},
    }
    return accepted, dedup_report


def partition_v21_cc_photos(
    v21_photos: list[dict[str, Any]],
    n_test: int = HOLDOUT_TEST_PHOTO_COUNT,
    n_val: int = VAL_NEW_PHOTO_COUNT,
    seed: int = 202621,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified split by `source_image_id`: 120 holdout test, 80 val, >= 850 train across all 22 scenes."""
    rng = np.random.default_rng(seed)
    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in v21_photos:
        by_sc[str(rec["scene_class"])].append(rec)

    shuffled_by_sc: dict[str, list[dict[str, Any]]] = {}
    for sc in SCENE_CLASSES:
        items = list(by_sc.get(sc, []))
        if items:
            perm = rng.permutation(len(items))
            shuffled_by_sc[sc] = [items[int(i)] for i in perm]
        else:
            shuffled_by_sc[sc] = []

    test_alloc = _hamilton_apportion({sc: len(shuffled_by_sc[sc]) for sc in SCENE_CLASSES}, n_test, min_per_nonempty=1)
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
    assert len(tr_srcs) == len(v21_photos) - n_test - n_val
    assert len(tr_srcs) >= 850, f"Expected >= 850 train v21 CC photos, got {len(tr_srcs)}"
    return tr_srcs, va_srcs, te_srcs


def synthesize_v21_cc_views(
    cc_records: list[dict[str, Any]],
    split_dir_name: str,
    views_per_photo: int,
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    poses_by_idx: dict[int, dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Synthesize multi-scale, multi-group, RL-calibrated 224x224 views from unique v21 CC photos."""
    out_dir = data_dir / "samples" / split_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logical_split = "test" if split_dir_name.startswith("test") else split_dir_name
    rows: list[dict[str, Any]] = []

    for rec_idx, cc in enumerate(cc_records):
        sid = str(cc["source_image_id"])
        sc = str(cc["scene_class"])
        src_path = data_dir / str(cc["image_rel_path"])
        bgr_full = cv2.imread(str(src_path))
        if bgr_full is None:
            continue
        bgr_base224 = _crop_and_resize_224(bgr_full)
        title_blob = f"{cc.get('title', '')} {' '.join(cc.get('categories', []))} {cc.get('query', '')}"
        specs_pool = V20_TRAIN_VIEW_SPECS.get(sc, DEFAULT_V20_VIEW_SPECS)

        if views_per_photo <= 2:
            offset = (rec_idx * 2) % min(4, len(specs_pool))
            active_specs = [specs_pool[(offset + j) % len(specs_pool)] for j in range(views_per_photo)]
        else:
            active_specs = [specs_pool[j % len(specs_pool)] for j in range(views_per_photo)]

        for v_i, (grp, scl, nom_zoom, is_far_step) in enumerate(active_specs):
            view_bgr = bgr_base224.copy()
            if split_dir_name == "train" and v_i >= 2 and (v_i % 2 == 1):
                view_bgr = cv2.flip(view_bgr, 1)

            if scl == "HALF_BODY":
                z = float(nom_zoom * rng.uniform(0.95, 1.08))
                view_bgr = optical_center_crop_224(view_bgr, min(1.34, z))
                bh = float(rng.uniform(0.54, 0.70))
                foot_y = 0.974
            elif scl == "PORTRAIT_CLOSEUP":
                z = float(nom_zoom * rng.uniform(0.96, 1.07))
                view_bgr = optical_center_crop_224(view_bgr, min(1.52, z))
                bh = float(rng.uniform(0.64, 0.78))
                foot_y = 0.978
            elif is_far_step:
                scale_out = float(rng.uniform(0.76, 0.90))
                if split_dir_name == "train":
                    view_bgr = optical_step_back_224(view_bgr, scale_out)
                z = float(nom_zoom * rng.uniform(0.92, 1.04))
                bh = float(rng.uniform(0.25, 0.37))
                foot_y = float(rng.uniform(0.80, 0.91))
            else:
                z = float(rng.uniform(0.90, 1.08))
                bh = float(rng.uniform(0.45, 0.61))
                foot_y = float(rng.uniform(0.86, 0.95))

            base_cx = 0.50 if grp == "CREW" else (0.35 if ((rec_idx + v_i) % 2 == 0) else 0.65)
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
            cy = float(np.clip(foot_y - 0.5 * bh, min_cy, 0.82))
            cx_c, cy_c, bh_c = clamp_anchor_target((pleasing_cx, cy, bh))
            eff_foot_y = float(np.clip(cy_c + 0.5 * bh_c, 0.66, 0.98))

            refs16, geom6, has_mref = _infer_v20_cc_rulers(
                bgr224=view_bgr,
                scene_class=sc,
                title_blob=title_blob,
                cx_c=cx_c,
                foot_y=eff_foot_y,
                bh_c=bh_c,
                zoom_ratio=z,
            )

            sample_id = f"{sid}_{split_dir_name}_{v_i:02d}"
            rel_out = f"samples/{split_dir_name}/{sample_id}.jpg"
            cv2.imwrite(
                str(data_dir / rel_out),
                view_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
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
            pitch_deg = float(rng.uniform(-5.5, 5.5) if split_dir_name == "train" else rng.uniform(-3.5, 3.5))
            roll_deg = float(rng.uniform(-3.5, 3.5) if split_dir_name == "train" else rng.uniform(-2.5, 2.5))
            grp_code = int(taxonomy.subject_groups[grp])
            shot_hint = float(taxonomy.shot_scales[scl]["hint_code"])
            aff_idx = _affordance_for_scene(sc, refs16)

            rows.append(
                {
                    "sample_id": sample_id,
                    "source_image_id": sid,
                    "source_dataset": "v21_wikimedia_1000plus",
                    "dhash_hex": str(cc["dhash_hex"]),
                    "commons_pageid": int(cc["commons_pageid"]),
                    "is_vietnam_verified": "vietnam" in title_blob.lower()
                    or any(
                        vn_kw in title_blob.lower()
                        for vn_kw in (
                            "tet",
                            "aodai",
                            "ao dai",
                            "hoi an",
                            "hanoi",
                            "saigon",
                            "ho chi minh",
                            "phu quoc",
                            "da nang",
                            "nha trang",
                            "mui ne",
                            "da lat",
                            "sapa",
                            "ha giang",
                            "mu cang chai",
                        )
                    ),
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
                        round(float(ideal_pitch - pitch_deg), 4),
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
    return rows


def _topup_v21_train_poses_and_scenes(
    train_rows: list[dict[str, Any]],
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    poses_by_idx: dict[int, dict[str, Any]],
    min_pose_positives: int,
    min_scene_rows: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Top up any training scene `< min_scene_rows` or pose `< min_pose_positives` strictly from train sources."""
    by_scene_v21: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_scene_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        sc = str(r["scene_class"])
        by_scene_all[sc].append(r)
        if str(r.get("source_dataset", "")) == "v21_wikimedia_1000plus":
            by_scene_v21[sc].append(r)

    synth_idx = 0
    added: list[dict[str, Any]] = []

    def _clone_train_row(
        base_rec: dict[str, Any],
        target_scene: str,
        target_group: str,
        target_scale: str,
        preferred_pose_id: str | None = None,
    ) -> dict[str, Any] | None:
        nonlocal synth_idx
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
            rel_z = float(rng.uniform(1.18, 1.42))
            aug = optical_center_crop_224(aug, min(1.34, rel_z))
            zoom = max(1.12, base_zoom * rel_z)
            bh = float(rng.uniform(0.54, 0.70))
            foot_y = 0.974
        elif target_scale == "PORTRAIT_CLOSEUP":
            rel_z = float(rng.uniform(1.46, 1.78))
            aug = optical_center_crop_224(aug, min(1.52, rel_z))
            zoom = max(1.60, base_zoom * rel_z)
            bh = float(rng.uniform(0.64, 0.78))
            foot_y = 0.978
        else:
            zoom = float(np.clip(base_zoom * rng.uniform(0.92, 1.08), 0.75, 1.22))
            if bh > 0.74 or bh < 0.22:
                bh = float(rng.uniform(0.44, 0.60))
            foot_y = float(np.clip(foot_y, 0.78, 0.95))

        if rng.random() < 0.5:
            aug = cv2.flip(aug, 1)
            cx = 1.0 - cx
            ref_t[0] = 1.0 - float(ref_t[0])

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
        cy = float(np.clip(foot_y - 0.5 * bh, min_cy, 0.82))
        cx_c, cy_c, bh_c = clamp_anchor_target((cx, cy, bh))
        eff_foot_y = float(np.clip(cy_c + 0.5 * bh_c, 0.66, 0.98))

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
        roll_deg = float(rng.uniform(-3.5, 3.5))
        grp_code = int(taxonomy.subject_groups[target_group])
        shot_hint = float(taxonomy.shot_scales[target_scale]["hint_code"])

        synth_idx += 1
        sid = str(base_rec["source_image_id"])
        sample_id = f"{sid}_v21bal_{synth_idx:05d}"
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
                "is_v21_synth": True,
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
                    round(float(ideal_pitch - pitch_deg), 4),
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
        pool = by_scene_v21.get(sc_name) or by_scene_all.get(sc_name) or []
        if not pool or need_sc == 0:
            continue
        for k in range(need_sc):
            base_r = pool[int(rng.integers(0, len(pool)))]
            grp = ("HER", "DUO", "HIM", "CREW")[k % 4]
            scl = "HALF_BODY" if (k % 3 == 1) else "FULL_BODY"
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
        v21_cand_pool: list[dict[str, Any]] = []
        all_cand_pool: list[dict[str, Any]] = []
        for sc in compat:
            v21_cand_pool.extend(by_scene_v21.get(sc, []))
            all_cand_pool.extend(by_scene_all.get(sc, []))
        cand_pool = v21_cand_pool if v21_cand_pool else all_cand_pool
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


def _verify_all_splits_zero_leakage_v21(
    splits: dict[str, list[dict[str, Any]]],
    sid_to_pageid: dict[str, int],
    sid_to_sha1: dict[str, str],
    sid_to_dhash: dict[str, int],
    data_dir: Path,
) -> dict[str, Any]:
    """Exhaustively assert zero `source_image_id`, `commons_pageid`, `sha1`, and `dHash < 8` leakage across all splits."""
    primary_names = ("train", "val", "test", "test_v20", "test_v21")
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

    assert_no_group_leakage(splits["train"], splits["val"], splits["test"])
    assert_no_group_leakage(splits["train"], splits["val"], splits["test_v20"])
    assert_no_group_leakage(splits["train"], splits["val"], splits["test_v21"])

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
            key = f"{legacy_test}_test_v21"
            sid_ov = len(sids_by_split[legacy_test] & sids_by_split["test_v21"])
            min_dh, _ = _min_cross_array_hamming_u64(
                dhash_arr_by_split[legacy_test],
                dhash_arr_by_split["test_v21"],
            )
            sid_overlaps[key] = sid_ov
            min_dhash_by_pair[key] = min_dh
            if sid_ov > 0 or min_dh < MIN_DHASH_HAMMING:
                raise ValueError(f"Leakage between {legacy_test} and test_v21: sid_ov={sid_ov}, min_dhash={min_dh}")

    global_min_dhash = min(min_dhash_by_pair.values())
    return {
        "train_val_intersection": 0,
        "train_test_intersection": 0,
        "train_test_v20_intersection": 0,
        "train_test_v21_intersection": 0,
        "test_v20_test_v21_intersection": 0,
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
        if "_v15_" in sid or "_v20bal_" in sid or "_v21bal_" in sid:
            continue
        if any(
            bool(r.get(f, False))
            for f in ("is_v16_synth", "is_v17_synth", "is_v18_synth", "is_v19_synth", "is_v20_synth", "is_v21_synth")
        ):
            continue
        real_cnt += 1
    return real_cnt


def build_v21_1000plus_rl_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_pose_positives: int = MIN_POSE_POSITIVES_V21,
    seed: int = 202621,
) -> dict[str, Any]:
    """Build and verify the v21 +1,050+ new CC photo Curriculum GRPO RL dataset across 22 scenes and 100 poses."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.scene_to_index) == 22, f"Expected 22 scenes, got {len(taxonomy.scene_to_index)}"
    assert len(taxonomy.poses) == 100, f"Expected 100 poses, got {len(taxonomy.poses)}"
    pose_id_to_idx = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    # 1. Collect all pre-v21 baseline fingerprints (raw_index + v18 + v19 + v20 + existing manifests)
    baseline = _collect_baseline_fingerprints_v21(data_dir)
    sid_to_pageid: dict[str, int] = dict(baseline["sid_to_pageid"])
    sid_to_sha1: dict[str, str] = dict(baseline["sid_to_sha1"])
    sid_to_dhash: dict[str, int] = dict(baseline["sid_to_dhash"])

    # 2. Load existing v20 train & val (stripping any prior v21 rows for idempotency) & read-only holdout tests
    train_base = [r for r in _read_raw_jsonl(manifests_dir / "train.jsonl") if not _is_v21_row(r)]
    val_base = [r for r in _read_raw_jsonl(manifests_dir / "val.jsonl") if not _is_v21_row(r)]
    test_rows = _read_raw_jsonl(manifests_dir / "test.jsonl")
    test_v18_rows = _read_raw_jsonl(manifests_dir / "test_v18_scenic.jsonl")
    test_v19_rows = _read_raw_jsonl(manifests_dir / "test_v19_holiday_beach.jsonl")
    test_v20_rows = _read_raw_jsonl(manifests_dir / "test_v20_1000plus_holdout.jsonl")

    # 3. Cross-deduplicate v21_shard_a + v21_shard_b against raw/v18/v19/v20 (+ automatic top-up if < 1,050)
    v21_merged_unique, dedup_report = merge_and_deduplicate_v21_shards(
        data_dir=data_dir,
        baseline=baseline,
    )
    for rec in v21_merged_unique:
        sid = str(rec["source_image_id"])
        sid_to_pageid[sid] = int(rec["commons_pageid"])
        sid_to_sha1[sid] = str(rec["sha1"])
        sid_to_dhash[sid] = int(str(rec["dhash_hex"]), 16)

    # 4. Stratified split: 120 unseen holdout test, 80 unseen val, >= 850 unseen train
    v21_tr_srcs, v21_va_srcs, v21_te_srcs = partition_v21_cc_photos(
        v21_photos=v21_merged_unique,
        n_test=HOLDOUT_TEST_PHOTO_COUNT,
        n_val=VAL_NEW_PHOTO_COUNT,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    train_views_per_photo = max(7, min(9, int(math.ceil(6900.0 / max(1, len(v21_tr_srcs))))))
    LOGGER.info(
        "Synthesizing v21 real-photo views: train=%d photos x %d views, val=%d x 2, test_v21=%d x 2",
        len(v21_tr_srcs),
        train_views_per_photo,
        len(v21_va_srcs),
        len(v21_te_srcs),
    )

    v21_train_cc_rows = synthesize_v21_cc_views(
        cc_records=v21_tr_srcs,
        split_dir_name="train",
        views_per_photo=train_views_per_photo,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        rng=rng,
    )
    v21_val_rows = synthesize_v21_cc_views(
        cc_records=v21_va_srcs,
        split_dir_name="val",
        views_per_photo=2,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        rng=rng,
    )
    v21_test_rows = synthesize_v21_cc_views(
        cc_records=v21_te_srcs,
        split_dir_name="test_v21_1000plus_holdout",
        views_per_photo=2,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        rng=rng,
    )

    merged_train_pre_topup = train_base + v21_train_cc_rows
    pose_balance_rows = _topup_v21_train_poses_and_scenes(
        train_rows=merged_train_pre_topup,
        data_dir=data_dir,
        taxonomy=taxonomy,
        pose_id_to_idx=pose_id_to_idx,
        poses_by_idx=poses_by_idx,
        min_pose_positives=min_pose_positives,
        min_scene_rows=MIN_SCENE_TRAIN_ROWS_V21,
        rng=rng,
    )

    final_train = merged_train_pre_topup + pose_balance_rows
    final_val = val_base + v21_val_rows

    # 5. Exhaustive zero-leakage & schema quality verification BEFORE writing manifests
    leakage_audit = _verify_all_splits_zero_leakage_v21(
        splits={
            "train": final_train,
            "val": final_val,
            "test": test_rows,
            "test_v20": test_v20_rows,
            "test_v21": v21_test_rows,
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
    q_test_v18 = validate_v15_manifest_quality(test_v18_rows, "test_v18_scenic") if test_v18_rows else {}
    q_test_v19 = validate_v15_manifest_quality(test_v19_rows, "test_v19_holiday_beach") if test_v19_rows else {}
    q_test_v20 = validate_v15_manifest_quality(test_v20_rows, "test_v20_1000plus_holdout") if test_v20_rows else {}
    q_test_v21 = validate_v15_manifest_quality(v21_test_rows, "test_v21_1000plus_holdout")

    # Write ONLY owned manifests (keep test.jsonl, test_v18, test_v19, test_v20 100% untouched!)
    _write_jsonl(manifests_dir / "train.jsonl", final_train)
    _write_jsonl(manifests_dir / "val.jsonl", final_val)
    _write_jsonl(manifests_dir / "test_v21_1000plus_holdout.jsonl", v21_test_rows)

    for mfile in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
        "test_v21_1000plus_holdout.jsonl",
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
    assert min_pose_pair[1] >= 1000, f"Expected all 100 poses >= 1000 positives, got min={min_pose_pair}"

    v20_plus_v21_cc = int(baseline["v20_count"]) + len(v21_merged_unique)
    total_cc_all_versions = (
        int(baseline["v10_v17_cc_count"])
        + int(baseline["v18_count"])
        + int(baseline["v19_count"])
        - int(baseline["legacy_pruned_cc_count"])
        + int(baseline["v20_count"])
        + len(v21_merged_unique)
    )
    total_unique_sources_all = (
        int(baseline["raw_count"])
        + int(baseline["v18_count"])
        + int(baseline["v19_count"])
        - int(baseline["legacy_pruned_cc_count"])
        + int(baseline["v20_count"])
        + len(v21_merged_unique)
    )
    real_train_rows = _count_real_photo_rows(final_train)

    eda_summary: dict[str, Any] = {
        "version": "v21_1000plus_cc_curriculum_grpo_rl_22scenes_100poses_16rulers",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": len(REF_ANCHOR_CLASSES),
        "v21_new_unique_cc_photos": len(v21_merged_unique),
        "v20_plus_v21_added_unique_cc_photos": v20_plus_v21_cc,
        "total_unique_cc_photos_all_versions": total_cc_all_versions,
        "total_unique_source_photos_all_datasets": total_unique_sources_all,
        "unique_cc_breakdown_by_version": {
            "v10_v17_openverse_wikimedia_cc": int(baseline["v10_v17_cc_count"]),
            "v18_pinterest_scenic_cc": int(baseline["v18_count"]),
            "v19_holiday_tet_beach_cc": int(baseline["v19_count"]),
            "legacy_cross_split_cc_duplicates_removed": int(baseline["legacy_pruned_cc_count"]),
            "v20_new_1000plus_cc": int(baseline["v20_count"]),
            "v21_new_1000plus_cc": len(v21_merged_unique),
        },
        "zero_group_leakage_verified": True,
        "zero_leakage_audit": leakage_audit,
        "v21_shard_dedup_report": dedup_report,
        "v21_split_partition": {
            "unique_cc_photos": {
                "train": len(v21_tr_srcs),
                "val": len(v21_va_srcs),
                "test_v21_1000plus_holdout": len(v21_te_srcs),
            },
            "synthesized_views": {
                "train_new_real_cc_views": len(v21_train_cc_rows),
                "train_pose_scene_balance_views": len(pose_balance_rows),
                "val_new_views": len(v21_val_rows),
                "test_v21_1000plus_holdout_views": len(v21_test_rows),
            },
        },
        "quality_audit": {
            "train": q_train,
            "val": q_val,
            "test": q_test,
            "test_v18_scenic": q_test_v18,
            "test_v19_holiday_beach": q_test_v19,
            "test_v20_1000plus_holdout": q_test_v20,
            "test_v21_1000plus_holdout": q_test_v21,
        },
        "counts": {
            "train_v20_base": len(train_base),
            "train_v21_new_real_cc_views": len(v21_train_cc_rows),
            "train_v21_pose_balance_views": len(pose_balance_rows),
            "train_total": len(final_train),
            "train_real_photograph_rows": real_train_rows,
            "val_total": len(final_val),
            "test_longitudinal_total": len(test_rows),
            "test_v18_scenic_total": len(test_v18_rows),
            "test_v19_holiday_beach_total": len(test_v19_rows),
            "test_v20_1000plus_holdout_total": len(test_v20_rows),
            "test_v21_1000plus_holdout_total": len(v21_test_rows),
            "test_real_human_gt_untouched": sum(1 for r in test_rows if r.get("is_real_human_gt")),
        },
        "scene_distribution_v21_unique_cc": dedup_report["by_scene"],
        "scene_distribution_train": {
            sc: sum(1 for r in final_train if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "scene_distribution_val": {
            sc: sum(1 for r in final_val if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "scene_distribution_test_v21_holdout": {
            sc: sum(1 for r in v21_test_rows if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "pose_positive_counts_train": train_pose_dist,
        "pose_coverage_train": {
            "min_pose": list(min_pose_pair),
            "max_pose": list(max_pose_pair),
            "all_100_poses_ge_1000": bool(min_pose_pair[1] >= 1000),
        },
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_summary = artifacts_dir / "data_eda_v21_summary.json"
    out_summary.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v21 1000+ CC Curriculum GRPO RL dataset summary to %s", out_summary)
    return eda_summary


if __name__ == "__main__":
    summary = build_v21_1000plus_rl_dataset()
    print(
        json.dumps(
            {
                "v21_new_unique_cc_photos": summary["v21_new_unique_cc_photos"],
                "v20_plus_v21_added_unique_cc_photos": summary["v20_plus_v21_added_unique_cc_photos"],
                "total_unique_cc_photos_all_versions": summary["total_unique_cc_photos_all_versions"],
                "counts": summary["counts"],
                "pose_coverage_train": summary["pose_coverage_train"],
                "global_min_cross_split_dhash": summary["zero_leakage_audit"]["global_min_cross_split_dhash"],
            },
            indent=2,
        )
    )
