"""Stage 2 v24 Dataset Builder: Physics-Calibrated 5-Bug Supervision on top of the 11,044-CC corpus.

Targets the 5 real-world supervision & physics flaws the user flagged on `Pixel_10` with `v23`
(taxonomy locked at `22` scenes x `104` poses x `16` metric rulers -> 100% warm-start compatible):

1. **Far 8m..14m shophouse / utility-pole scale** (`tree_pole_pillar`, `wall_facade`, `doorway_shopfront`,
   `street_walkway`): wide eye-level views get calibrated `h_gt in 0.14..0.25` with `foot_y in 0.70..0.78`
   (sidewalk curb), eye-level horizon `y_hor = foot_y - 0.92 * h`, and scene labels that NEVER use `stairs_steps`
   for rolling-shutter facades.
2. **Wide sunset beach shoreline** (`waterfront_beach`): `h_gt in 0.22..0.31`, `cx in 0.62..0.74` (mirrored on flip),
   `foot_y in 0.78..0.85`, horizon `<= 0.36`, single-positive `duo_beach_sunset_stroll` (DUO) /
   `her_beach_wave_walk_back` (HER) even under synthetic golden-hour glare.
3. **Cafe table + side chair** (`him_cafe_chair_table_sit` / `her_cafe_chair_table_sit`, `h_gt in 0.48..0.58`),
   close-up tabletop elbow-rest (`HALF_BODY`, `h_gt in 0.40..0.54`), and carved wooden courtyard armchair + tea
   table (`her_aodai_wooden_chair_tea`, `h_gt in 0.44..0.54`).
4. **Strict visual ground-only gate for shoe poses `100..102`**: hard-negative pairs (upright plaza / facade /
   statue image + simulated `pitch_deg in -48..-25` -> normal standing pose, shoe poses strictly `0`) vs real
   top-down pavement / tile / grass / sand textures (-> shoe poses). Legacy steep-down rows whose crop still shows
   sky are relabeled as upright hard negatives.
5. **Harness-consistent optics**: the Android debug harness squashes the full portrait frame into `224x224`
   (no center crop), so every v24 view is rendered as a 9:16 / 3:4 vertical strip squashed to `224x224`
   with normalized vertical labels preserved exactly.

Data flow (zero leakage by `source_image_id`, `commons_pageid`, `sha1`, and `64-bit dHash >= 8`):
- Harvests brand-new Creative Commons Wikimedia photos per bug category into `open_media/v24_physics/images/`
  (cross-deduplicated against ALL prior indices + ALL manifests, including v23).
- New photos -> `test_v24_physics_5bugs_holdout.jsonl` (`>= 132` photos x 2 views `>= 264` rows), `val.jsonl`
  (+36 photos x 2 views), and `train.jsonl` (remaining photos x 12 views).
- Existing *train-split* sources additionally get v24 regime views (never val/test sources).
- `test.jsonl`, `test_v18..test_v23` remain 100% untouched on disk.
- Writes `ml-training/artifacts/data_eda_v24_summary.json`.
"""

from __future__ import annotations

import argparse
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
    compute_dhash_bgr,
    format_dhash_hex,
    load_taxonomy,
)
from models.tigris_director_net import POSE_CLASSES, REF_ANCHOR_CLASSES, SCENE_CLASSES
from train.dataset import assert_no_group_leakage, load_manifest

DEFAULT_DATA_DIR = resolve_ml_dir("data")
DEFAULT_ARTIFACTS_DIR = ML_TRAINING_ROOT / "artifacts"
DEFAULT_TAXONOMY_PATH = REPO_ROOT / "shared-spec" / "poses" / "taxonomy_v1.json"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"

_vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
_v15_mod = importlib.import_module("data_synth.12_build_v15_depth_mirror_dataset")
_v19_mod = importlib.import_module("data_synth.16_build_v19_holiday_tet_beach_dataset")
_v20_mod = importlib.import_module("data_synth.18_build_v20_1000plus_rl_dataset")
_v23_mod = importlib.import_module("data_synth.23_build_v23_10k_far_group_dataset")

PoliteRateLimiter = _vn_mod.PoliteRateLimiter
_create_http_session = _vn_mod._create_http_session
_request_with_backoff = _vn_mod._request_with_backoff
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower
validate_v15_manifest_quality = _v15_mod.validate_v15_manifest_quality
assign_v19_filter_index = _v19_mod.assign_v19_filter_index

V20_EXCLUDE_SUBSTRINGS = _v20_mod.V20_EXCLUDE_SUBSTRINGS
_affordance_for_scene = _v20_mod._affordance_for_scene
_crop_and_resize_224 = _v20_mod._crop_and_resize_224
_is_valid_cc_license_str = _v20_mod._is_valid_cc_license_str
_min_cross_array_hamming_u64 = _v20_mod._min_cross_array_hamming_u64
_min_hamming_u64 = _v20_mod._min_hamming_u64
_parse_dhash_int = _v20_mod._parse_dhash_int
_parse_pageid = _v20_mod._parse_pageid
_read_raw_jsonl = _v20_mod._read_raw_jsonl
_sync_rulers_with_primary_pose = _v20_mod._sync_rulers_with_primary_pose
_write_jsonl = _v20_mod._write_jsonl
_collect_baseline_fingerprints_v23 = _v23_mod._collect_baseline_fingerprints_v23
_parse_all_record_dhashes = _v23_mod._parse_all_record_dhashes

LOGGER = ElapsedLogger("tigris.data_synth.v24")

V24_SOURCE_DATASET = "v24_wikimedia_physics_5bugs"
V24_TRAIN_REGIME_DATASET = "v24_train_source_physics_views"
V24_IMAGES_REL_DIR = "open_media/v24_physics/images"
V24_INDEX_REL_PATH = "open_media/v24_physics/v24_physics_index.jsonl"
V24_HOLDOUT_MANIFEST = "test_v24_physics_5bugs_holdout.jsonl"
MIN_DHASH_HAMMING = 8
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MAX_FALLBACK_BYTES = 3_500_000
MIN_HOLDOUT_ROWS = 240
BASE_CC_CORPUS = 11044

SHOE_POSE_IDS: tuple[str, ...] = (
    "her_ground_shoe_shadow_step",
    "duo_ground_sneakers_touch",
    "crew_ground_shoe_circle",
)
UPRIGHT_ARCH_SCENES: frozenset[str] = frozenset(
    {"open_plaza", "wall_facade", "tree_pole_pillar", "doorway_shopfront", "corridor_arch", "street_walkway"}
)

# Category -> scene + Wikimedia queries + harvest target + holdout/val photo counts
CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "far_pole_facade": {
        "scene": "wall_facade",
        "target": 120,
        "n_test": 26,
        "n_val": 6,
        "queries": (
            "Hanoi old quarter street houses",
            "Hanoi French colonial shophouse street",
            "Hanoi street utility pole wires",
            "Vietnam street electric pole wires houses",
            "Hoi An old town street houses",
            "Saigon shophouses street",
            "Hai Phong colonial buildings street",
            "shophouse facade street sidewalk",
            "colonial shophouse row street",
            "rolling shutter shopfront street",
            "Penang shophouses street",
            "Malacca shophouse street",
            "Ipoh old town shophouses",
            "Bangkok old shophouses street",
            "Nam Dinh street houses",
            "tube houses Vietnam street",
            "Hanoi street",
            "Hue city street houses",
            "Can Tho street houses",
            "Da Lat street houses",
            "Ho Chi Minh City street sidewalk",
            "old houses street sidewalk",
            "terraced houses street",
            "row houses sidewalk",
            "colonial architecture street facade",
            "street lamp post sidewalk building",
            "telephone pole street houses",
            "Chinatown shophouses",
            "Singapore shophouses",
            "Kuala Lumpur shophouses",
            "Yangon street buildings",
            "Phnom Penh street buildings",
            "Vientiane street buildings",
        ),
    },
    "wide_beach": {
        "scene": "waterfront_beach",
        "target": 95,
        "n_test": 22,
        "n_val": 6,
        "queries": (
            "sunset beach shoreline waves",
            "beach at sunset sand waves",
            "golden hour beach shoreline",
            "Phu Quoc beach sunset",
            "Nha Trang beach shoreline",
            "Mui Ne beach",
            "My Khe beach Da Nang",
            "Con Dao beach",
            "tropical beach shoreline wide",
            "sandy beach waves evening",
            "Bali beach sunset",
            "Quy Nhon beach",
        ),
    },
    "cafe_chair_table": {
        "scene": "cafe_table",
        "target": 95,
        "n_test": 22,
        "n_val": 6,
        "queries": (
            "cafe interior table chairs",
            "coffee shop interior wooden table",
            "bistro chairs cafe interior",
            "coffee shop table window",
            "Thonet chair cafe",
            "specialty coffee shop interior",
            "cafe wooden floor tables",
            "coffee house interior seating",
            "Hanoi cafe interior",
            "Saigon coffee shop interior",
            "restaurant interior wooden tables chairs",
            "cafe table chair",
            "coffeehouse interior",
            "bistro interior",
            "tea room interior tables",
            "empty cafe interior",
            "cafe terrace tables chairs",
        ),
    },
    "wooden_armchair_tea": {
        "scene": "festive_holiday_tet",
        "target": 75,
        "n_test": 18,
        "n_val": 6,
        "queries": (
            "Vietnamese ancient house interior",
            "Hoi An old house interior",
            "Tan Ky old house",
            "Phung Hung ancient house",
            "carved wooden armchair",
            "Chinese rosewood armchair",
            "traditional Vietnamese furniture",
            "wooden chairs tea table traditional house",
            "Ming style armchair",
            "Duong Lam ancient house interior",
            "Hue garden house interior",
            "Vietnamese communal house interior",
        ),
    },
    "upright_plaza_statue": {
        "scene": "open_plaza",
        "target": 85,
        "n_test": 22,
        "n_val": 6,
        "queries": (
            "piazza fountain statue",
            "town square statue monument",
            "fountain plaza sculpture",
            "city square fountain",
            "plaza monument statue square",
            "Rome piazza fountain",
            "Paris place fontaine",
            "Madrid plaza fuente",
            "Hanoi square monument",
            "cathedral square plaza",
        ),
    },
    "ground_texture": {
        "scene": "open_plaza",
        "target": 95,
        "n_test": 22,
        "n_val": 6,
        "queries": (
            "paving stones texture",
            "pavement tiles texture",
            "cobblestones texture",
            "floor tiles pattern",
            "encaustic cement tiles",
            "terrazzo floor",
            "brick pavement texture",
            "granite paving",
            "lawn grass texture",
            "beach sand texture",
            "stone floor texture",
            "mosaic floor tiles",
            "sidewalk pavement texture",
        ),
    },
}

GROUND_SCENE_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("grass", "lawn", "meadow", "moss"), "park_foliage"),
    (("sand", "beach"), "waterfront_beach"),
    (("cobble", "brick", "sidewalk", "pavement", "asphalt", "street"), "street_walkway"),
)

POLE_KEYWORDS: tuple[str, ...] = ("pole", "wire", "cable", "electric", "utility", "lamp post", "lamppost")
DOOR_KEYWORDS: tuple[str, ...] = ("door", "shopfront", "storefront", "shutter", "shop front")
CHAIR_KEYWORDS: tuple[str, ...] = ("chair", "armchair", "furniture", "tea", "interior", "ancient house", "old house")


# ---------------------------------------------------------------------------------------------------------------------
# Visual helpers
# ---------------------------------------------------------------------------------------------------------------------
def compute_upright_architecture_score(bgr224: np.ndarray) -> dict[str, float]:
    """Return `sky_frac` (top 35% bright-desaturated / blue pixels) and `vert_ratio` (|gx| / |gy| energy).

    Real top-down floor textures have `sky_frac ~ 0` and near-isotropic gradients, while upright plazas, statues and
    facades expose sky and/or long vertical structures.
    """
    img = bgr224 if bgr224.shape[:2] == (224, 224) else cv2.resize(bgr224, (224, 224), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    top = hsv[: int(0.35 * 224)]
    hue = top[:, :, 0].astype(np.float32)
    sat = top[:, :, 1].astype(np.float32) / 255.0
    val = top[:, :, 2].astype(np.float32) / 255.0
    sky = ((val > 0.74) & (sat < 0.20)) | ((hue >= 90.0) & (hue <= 130.0) & (sat > 0.22) & (val > 0.45))
    sky_frac = float(np.mean(sky))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    vert_ratio = float(np.mean(gx) / max(1e-6, float(np.mean(gy))))
    score = 0.65 * float(np.clip(sky_frac / 0.12, 0.0, 1.0)) + 0.35 * float(np.clip((vert_ratio - 1.05) / 0.6, 0.0, 1.0))
    return {"sky_frac": round(sky_frac, 5), "vert_ratio": round(vert_ratio, 5), "upright_score": round(score, 5)}


def squash_strip_view_224(
    bgr: np.ndarray,
    aspect_w_over_h: float,
    zoom: float,
    x_frac: float,
    flip: bool,
) -> np.ndarray:
    """Emulate the Android debug harness: take a portrait strip (9:16 / 3:4), center-zoom, squash into 224x224.

    Vertical normalized coordinates (`foot_y`, `h`) are preserved exactly; horizontal coordinates are preserved
    within the strip (mirrored when `flip`).
    """
    ih, iw = bgr.shape[:2]
    if iw / float(ih) > aspect_w_over_h:
        sh = ih
        sw = max(16, int(round(ih * aspect_w_over_h)))
    else:
        sw = iw
        sh = max(16, int(round(iw / aspect_w_over_h)))
    x0 = int(round((iw - sw) * float(np.clip(x_frac, 0.0, 1.0))))
    y0 = max(0, (ih - sh) // 2)
    strip = bgr[y0 : y0 + sh, x0 : x0 + sw]
    z = max(1.0, float(zoom))
    if z > 1.001:
        cw = max(16, int(round(strip.shape[1] / z)))
        ch = max(16, int(round(strip.shape[0] / z)))
        cx0 = (strip.shape[1] - cw) // 2
        cy0 = (strip.shape[0] - ch) // 2
        strip = strip[cy0 : cy0 + ch, cx0 : cx0 + cw]
    out = cv2.resize(strip, (224, 224), interpolation=cv2.INTER_AREA)
    if flip:
        out = cv2.flip(out, 1)
    return out


def apply_golden_glare(bgr224: np.ndarray, rng: np.random.Generator, y_hor: float) -> np.ndarray:
    """Golden-hour warm tint + radial sun flare near the horizon (beach glare robustness)."""
    img = bgr224.astype(np.float32)
    warm = np.array([0.86, 0.98, 1.10], dtype=np.float32)  # BGR gains
    img = img * warm.reshape(1, 1, 3)
    yy, xx = np.mgrid[0:224, 0:224].astype(np.float32) / 224.0
    sx = float(rng.uniform(0.25, 0.75))
    sy = float(np.clip(y_hor - rng.uniform(0.0, 0.08), 0.12, 0.40))
    flare = np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / float(rng.uniform(0.02, 0.06)))
    strength = float(rng.uniform(70.0, 140.0))
    img = img + strength * flare[:, :, None] * np.array([0.55, 0.85, 1.0], dtype=np.float32).reshape(1, 1, 3)
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def estimate_horizon_y(bgr224: np.ndarray, lo: float, hi: float, default: float) -> float:
    """Estimate horizon row via strongest vertical luminance gradient within `[lo, hi]`."""
    gray = cv2.cvtColor(bgr224, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    rows = gray.mean(axis=1)
    grad = np.abs(rows[4:] - rows[:-4])
    a, b = int(224 * lo), int(224 * hi)
    if b - a < 3:
        return default
    peak = a + int(np.argmax(grad[a:b])) + 2
    return float(np.clip(peak / 224.0, lo, hi))


# ---------------------------------------------------------------------------------------------------------------------
# Harvest
# ---------------------------------------------------------------------------------------------------------------------
def _collect_baseline_fingerprints_v24(data_dir: Path) -> dict[str, Any]:
    """v23 baseline (raw, v18..v22 indices + non-v23 manifests) + v23 merged index + ALL manifest rows."""
    base = _collect_baseline_fingerprints_v23(data_dir)
    sid_to_pageid: dict[str, int] = dict(base["sid_to_pageid"])
    sid_to_sha1: dict[str, str] = dict(base["sid_to_sha1"])
    sid_to_dhash: dict[str, int] = dict(base["sid_to_dhash"])
    seen_dhashes: set[int] = set(base["seen_dhashes"])
    seen_sids: set[str] = set(base["seen_sids"])

    v23_rows = _read_raw_jsonl(data_dir / "open_media" / "v23_merged_2000plus_index.jsonl")
    for r in v23_rows:
        sid = str(r["source_image_id"])
        seen_sids.add(sid)
        pid = _parse_pageid(r)
        if pid is not None:
            sid_to_pageid[sid] = pid
        if r.get("sha1"):
            sid_to_sha1[sid] = str(r["sha1"])
        dh = _parse_dhash_int(r)
        if dh is not None:
            sid_to_dhash[sid] = dh
        seen_dhashes.update(_parse_all_record_dhashes(r))

    manifests_dir = data_dir / "manifests"
    for mpath in sorted(manifests_dir.glob("*.jsonl")):
        if "backup" in mpath.name:
            continue
        for r in _read_raw_jsonl(mpath):
            if str(r.get("source_dataset", "")).startswith("v24"):
                continue
            sid = str(r["source_image_id"])
            seen_sids.add(sid)
            dh = _parse_dhash_int(r)
            if dh is not None:
                seen_dhashes.add(dh)
                sid_to_dhash.setdefault(sid, dh)
            pid = _parse_pageid(r)
            if pid is not None and not sid.startswith(("coco_", "sun397_")):
                sid_to_pageid.setdefault(sid, pid)

    seen_dhashes |= set(sid_to_dhash.values())
    base.update(
        {
            "v23_count": len(v23_rows),
            "sid_to_pageid": sid_to_pageid,
            "sid_to_sha1": sid_to_sha1,
            "sid_to_dhash": sid_to_dhash,
            "seen_sids": seen_sids,
            "seen_pageids": set(sid_to_pageid.values()),
            "seen_sha1s": set(sid_to_sha1.values()),
            "seen_dhashes": seen_dhashes,
        }
    )
    LOGGER.info(
        "v24 baseline: %d sids, %d pageids, %d sha1s, %d dHashes (v23_index=%d)",
        len(seen_sids),
        len(base["seen_pageids"]),
        len(base["seen_sha1s"]),
        len(seen_dhashes),
        len(v23_rows),
    )
    return base


def _search_commons_candidates(
    session: Any,
    limiter: Any,
    category: str,
    spec: dict[str, Any],
    cand_pageids: set[int],
    max_candidates: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for gsr_offset in (0, 50, 100):
        for q in spec["queries"]:
            if len(out) >= max_candidates:
                return out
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
            for page_key, page in (payload.get("query", {}).get("pages", {}) or {}).items():
                try:
                    pageid = int(page.get("pageid", page_key))
                except (TypeError, ValueError):
                    continue
                if pageid <= 0 or pageid in cand_pageids:
                    continue
                title = str(page.get("title", ""))
                cats = [str(c.get("title", "")).removeprefix("Category:") for c in (page.get("categories") or [])]
                blob = f"{title} " + " ".join(cats)
                if not is_clean_scene_text(blob):
                    continue
                low = strip_accents_lower(blob)
                if any(bad in low for bad in V20_EXCLUDE_SUBSTRINGS):
                    continue
                if category != "ground_texture" and any(bad in low for bad in ("texture", "macro", "close-up")):
                    continue
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                if str(info.get("mime", "")).lower() not in ALLOWED_MIMES:
                    continue
                if min(int(info.get("width", 0) or 0), int(info.get("height", 0) or 0)) < 300:
                    continue
                ext = info.get("extmetadata") or {}
                lic_short = str((ext.get("LicenseShortName") or {}).get("value", "")).strip()
                usage_terms = str((ext.get("UsageTerms") or {}).get("value", "")).strip()
                lic_text = lic_short or usage_terms or "CC"
                if not _is_valid_cc_license_str(lic_text):
                    continue
                artist = re.sub(
                    r"<[^>]+>", "", str((ext.get("Artist") or {}).get("value", "Wikimedia Commons"))
                ).strip()[:120]
                dl_url = info.get("thumburl") or (
                    info.get("url") if 0 < int(info.get("size", 0) or 0) <= MAX_FALLBACK_BYTES else None
                )
                if not dl_url:
                    continue
                cand_pageids.add(pageid)
                out.append(
                    {
                        "category": category,
                        "commons_pageid": pageid,
                        "title": title,
                        "categories": cats[:12],
                        "query": q,
                        "license": lic_text,
                        "artist": artist,
                        "download_url": str(dl_url),
                    }
                )
    return out


def _resolve_v24_scene(category: str, title_blob: str) -> str:
    low = title_blob.lower()
    if category == "far_pole_facade":
        if any(k in low for k in POLE_KEYWORDS):
            return "tree_pole_pillar"
        if any(k in low for k in DOOR_KEYWORDS):
            return "doorway_shopfront"
        return "wall_facade"
    if category == "ground_texture":
        for kws, sc in GROUND_SCENE_KEYWORDS:
            if any(k in low for k in kws):
                return sc
        return "open_plaza"
    return str(CATEGORY_SPECS[category]["scene"])


def harvest_v24_physics_cc_photos(
    data_dir: Path,
    baseline: dict[str, Any],
    force: bool = False,
    allow_download: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Harvest brand-new CC Wikimedia photos per bug category with full cross-dedup; cache to the v24 index."""
    index_path = data_dir / V24_INDEX_REL_PATH
    img_dir = data_dir / V24_IMAGES_REL_DIR
    img_dir.mkdir(parents=True, exist_ok=True)

    seen_pageids: set[int] = set(baseline["seen_pageids"])
    seen_sha1s: set[str] = set(baseline["seen_sha1s"])
    seen_sids: set[str] = set(baseline["seen_sids"])
    pool_list: list[int] = sorted(baseline["seen_dhashes"])
    pool_u64 = np.array(pool_list, dtype=np.uint64)

    accepted: list[dict[str, Any]] = []
    reject: Counter[str] = Counter()
    cached = [] if force else _read_raw_jsonl(index_path)
    for rec in cached:
        pid = int(rec["commons_pageid"])
        p = data_dir / str(rec["image_rel_path"])
        if not p.is_file():
            reject["cached_missing_file"] += 1
            continue
        if pid in seen_pageids or str(rec["sha1"]) in seen_sha1s:
            reject["cached_now_duplicate"] += 1
            continue
        dhs = _parse_all_record_dhashes(rec)
        if any(_min_hamming_u64(d, pool_u64) < MIN_DHASH_HAMMING for d in dhs):
            reject["cached_now_near_duplicate"] += 1
            continue
        accepted.append(rec)
        seen_pageids.add(pid)
        seen_sha1s.add(str(rec["sha1"]))
        seen_sids.add(str(rec["source_image_id"]))
        pool_list.extend(sorted(dhs))
        pool_u64 = np.array(pool_list, dtype=np.uint64)

    by_cat = Counter(str(r["category"]) for r in accepted)
    need_any = allow_download and any(by_cat[c] < int(s["target"]) for c, s in CATEGORY_SPECS.items())
    if need_any:
        ensure_ssl_certs()
        session = _create_http_session()
        limiter = PoliteRateLimiter(min_interval_sec=0.22)
        cand_pageids: set[int] = set(seen_pageids)

        def _dl_one(cand: dict[str, Any]) -> tuple[dict[str, Any], bytes] | None:
            dl_sess = _create_http_session()
            r = _request_with_backoff(dl_sess, cand["download_url"], params=None, max_retries=3, timeout=15.0)
            if r is None or not r.content:
                return None
            return cand, r.content

        for cat, spec in CATEGORY_SPECS.items():
            need = int(spec["target"]) - by_cat[cat]
            if need <= 0:
                continue
            cands = _search_commons_candidates(session, limiter, cat, spec, cand_pageids, max_candidates=need * 4)
            LOGGER.info("[%s] need=%d -> %d Commons candidates", cat, need, len(cands))
            added = 0
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(_dl_one, c) for c in cands]
                for fut in as_completed(futures):
                    if added >= need:
                        continue
                    res = fut.result()
                    if res is None:
                        reject["download_failed"] += 1
                        continue
                    cand, raw_bytes = res
                    bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None or min(bgr.shape[:2]) < 256:
                        reject["corrupt_or_small"] += 1
                        continue
                    ih, iw = bgr.shape[:2]
                    if max(ih, iw) > 640:
                        sc = 640.0 / float(max(ih, iw))
                        bgr = cv2.resize(
                            bgr, (max(256, int(round(iw * sc))), max(256, int(round(ih * sc)))), interpolation=cv2.INTER_AREA
                        )
                    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        continue
                    jpg = enc.tobytes()
                    sha1 = hashlib.sha1(jpg).hexdigest()
                    pageid = int(cand["commons_pageid"])
                    if sha1 in seen_sha1s or pageid in seen_pageids:
                        reject["duplicate_sha1_or_pageid"] += 1
                        continue
                    dec = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    dh_raw = compute_dhash_bgr(dec)
                    dh_224 = compute_dhash_bgr(_crop_and_resize_224(dec))
                    if (
                        _min_hamming_u64(dh_raw, pool_u64) < MIN_DHASH_HAMMING
                        or _min_hamming_u64(dh_224, pool_u64) < MIN_DHASH_HAMMING
                    ):
                        reject["near_duplicate_dhash_lt_8"] += 1
                        continue
                    sid = f"v24_cc_{pageid}"
                    if sid in seen_sids:
                        reject["duplicate_sid"] += 1
                        continue
                    rel = f"{V24_IMAGES_REL_DIR}/{sid}.jpg"
                    (data_dir / rel).write_bytes(jpg)
                    blob = f"{cand['title']} {' '.join(cand['categories'])} {cand['query']}"
                    rec = {
                        "source_image_id": sid,
                        "source_dataset": V24_SOURCE_DATASET,
                        "category": cat,
                        "scene_class": _resolve_v24_scene(cat, blob),
                        "commons_pageid": pageid,
                        "title": str(cand["title"]),
                        "categories": list(cand["categories"]),
                        "query": str(cand["query"]),
                        "license": str(cand["license"]),
                        "artist": str(cand["artist"]),
                        "width": int(dec.shape[1]),
                        "height": int(dec.shape[0]),
                        "sha1": sha1,
                        "dhash_hex": format_dhash_hex(dh_raw),
                        "dhash_224_hex": format_dhash_hex(dh_224),
                        "image_rel_path": rel,
                    }
                    if cat == "ground_texture":
                        up = compute_upright_architecture_score(_crop_and_resize_224(dec))
                        if up["sky_frac"] > 0.04:
                            (data_dir / rel).unlink(missing_ok=True)
                            reject["ground_texture_has_sky"] += 1
                            continue
                        rec["upright_metrics"] = up
                    accepted.append(rec)
                    seen_sids.add(sid)
                    seen_pageids.add(pageid)
                    seen_sha1s.add(sha1)
                    pool_list.extend([dh_raw, dh_224])
                    pool_u64 = np.array(pool_list, dtype=np.uint64)
                    added += 1
            by_cat[cat] += added
            LOGGER.info("[%s] accepted %d new CC photos (total=%d)", cat, added, by_cat[cat])
            accepted.sort(key=lambda r: (str(r["category"]), int(r["commons_pageid"])))
            _write_jsonl(index_path, accepted)

    accepted.sort(key=lambda r: (str(r["category"]), int(r["commons_pageid"])))
    _write_jsonl(index_path, accepted)
    report = {
        "accepted_by_category": dict(Counter(str(r["category"]) for r in accepted)),
        "accepted_by_scene": dict(Counter(str(r["scene_class"]) for r in accepted)),
        "rejected_by_reason": dict(reject),
        "total_new_v24_cc": len(accepted),
    }
    LOGGER.info("v24 harvest report: %s", report)
    return accepted, report


# ---------------------------------------------------------------------------------------------------------------------
# Regime view synthesis
# ---------------------------------------------------------------------------------------------------------------------
def _compat_poses(taxonomy: Taxonomy, scene: str, group: str, scale: str) -> list[int]:
    return [
        int(p["index"])
        for p in taxonomy.poses
        if int(p["index"]) < 100 and p["category"] == group and p["shot_scale"] == scale and scene in p["compatible_scenes"]
    ]


def _pick_pose_targets(
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    scene: str,
    group: str,
    scale: str,
    preferred: tuple[str, ...],
    single_positive: bool,
    rng: np.random.Generator,
) -> tuple[list[float], int]:
    compat = _compat_poses(taxonomy, scene, group, scale)
    pref_idx = [
        pose_id_to_idx[p]
        for p in preferred
        if p in pose_id_to_idx
        and taxonomy.poses[pose_id_to_idx[p]]["category"] == group
        and (scene in taxonomy.poses[pose_id_to_idx[p]]["compatible_scenes"] or pose_id_to_idx[p] >= 100)
    ]
    mh = [0.0] * len(POSE_CLASSES)
    if pref_idx:
        prim = pref_idx[0]
        if single_positive:
            mh[prim] = 1.0
        else:
            for i in pref_idx[:3]:
                mh[i] = 1.0
        return mh, prim
    if not compat:
        compat = [int(p["index"]) for p in taxonomy.poses if int(p["index"]) < 100 and p["category"] == group and p["shot_scale"] == scale]
    prim = int(compat[int(rng.integers(0, len(compat)))])
    mh[prim] = 1.0
    if not single_positive:
        for i in compat[:3]:
            mh[i] = 1.0
    return mh, prim


def _build_row(
    *,
    view_bgr: np.ndarray,
    data_dir: Path,
    split_dir: str,
    logical_split: str,
    sample_id: str,
    src: dict[str, Any],
    source_dataset: str,
    regime: str,
    scene: str,
    group: str,
    scale: str,
    pose_mh: list[float],
    prim_idx: int,
    refs16: list[float],
    cx: float,
    foot_y: float,
    h: float,
    y_hor: float,
    pitch_deg: float,
    roll_deg: float,
    zoom: float,
    is_ground: bool,
    taxonomy: Taxonomy,
    rng: np.random.Generator,
    harmony_reason: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    h = float(np.clip(h, 0.14, 0.95))
    foot_y = float(np.clip(foot_y, 0.30, 0.995))
    cy = float(np.clip(foot_y - 0.5 * h, 0.08, 0.92))
    cx = float(np.clip(cx, 0.12, 0.88))
    pmeta = taxonomy.poses[prim_idx]
    raw_lo, raw_hi = float(pmeta["ideal_pitch_range_deg"][0]), float(pmeta["ideal_pitch_range_deg"][1])
    ideal_pitch = -32.0 if (is_ground and raw_hi > -15.0) else 0.5 * (raw_lo + raw_hi)
    ideal_zoom = float(np.clip(0.5 * (float(pmeta["ideal_zoom_range"][0]) + float(pmeta["ideal_zoom_range"][1])), 0.5, 2.8))
    grp_code = int(taxonomy.subject_groups[group])
    shot_hint = float(taxonomy.shot_scales[scale]["hint_code"])
    refs16 = _sync_rulers_with_primary_pose(prim_idx, list(refs16))
    has_mref = 1.0 if sum(refs16) > 0.5 else 0.0
    active = [i for i, v in enumerate(refs16) if v > 0.5]
    ruler_m = float(np.mean([_v23_mod.CANONICAL_RULER_M_BY_IDX[i] for i in active])) if active else 1.0
    obs_h = float(np.clip(h * ruler_m / 1.63, 0.06, 0.95)) if active else 0.26
    dist_m = float(np.clip((1.04 * 1.68 * max(0.55, zoom)) / max(0.14, h), 1.0, 12.0))
    geom6 = [
        round(float(np.clip(cx + (0.08 if cx < 0.5 else -0.08), 0.05, 0.95)), 5),
        round(float(np.clip(foot_y, 0.45, 0.98)), 5),
        round(obs_h, 5),
        round(h, 5),
        round(float(np.clip(y_hor + 0.15, 0.05, 0.92)), 5),
        round(float(np.clip((dist_m - 1.0) / 11.0, 0.01, 0.99)), 5),
    ]
    rel_out = f"samples/{split_dir}/{sample_id}.jpg"
    (data_dir / "samples" / split_dir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(data_dir / rel_out), view_bgr, [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY])
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "source_image_id": str(src["source_image_id"]),
        "source_dataset": source_dataset,
        "v24_regime": regime,
        "distance_bucket": "FAR" if h < 0.36 else ("MID" if h <= 0.62 else "NEAR"),
        "dhash_hex": str(src.get("dhash_hex", "0000000000000000")),
        "commons_pageid": int(src.get("commons_pageid", 0) or 0),
        "is_vietnam_verified": bool(_v23_mod._is_vn_title_blob(str(src.get("title", "")))),
        "is_real_human_gt": False,
        "is_ground_surface": bool(is_ground),
        "split": logical_split,
        "image_rel_path": rel_out,
        "scene_class": scene,
        "scene_index": int(taxonomy.scene_to_index[scene]),
        "shot_scale": scale,
        "shot_scale_index": int(taxonomy.shot_scales[scale]["index"]),
        "subject_group": group,
        "subject_group_code": grp_code,
        "pose_multi_hot": pose_mh,
        "primary_pose_index": int(prim_idx),
        "filter_index": assign_v19_filter_index(view_bgr, scene, scale, rng),
        "applied_pitch_deg": round(float(pitch_deg), 4),
        "applied_roll_deg": round(float(roll_deg), 4),
        "applied_zoom_ratio": round(float(zoom), 4),
        "telemetry": build_telemetry(
            pitch_deg=pitch_deg, roll_deg=roll_deg, zoom_ratio=zoom, subject_group_code=grp_code, shot_scale_hint=shot_hint
        ),
        "camera_reg_target": [
            round(float(np.clip(ideal_pitch - pitch_deg, -22.0, 22.0)), 4),
            round(float(-roll_deg), 4),
            round(float(math.log2(ideal_zoom / max(0.25, zoom))), 4),
            round(cx, 5),
            round(cy, 5),
            round(h, 5),
        ],
        "foot_y_target": round(foot_y, 5),
        "body_h_target": round(h, 5),
        "affordance_index": int(_affordance_for_scene(scene, refs16)),
        "contact_xy_target": [round(cx, 5), round(float(np.clip(foot_y, 0.10, 0.98)), 5)],
        "ref_anchor_multi_hot": refs16,
        "metric_ref_target": geom6,
        "has_metric_ref": has_mref,
        "harmony_score_target": 0.86,
        "harmony_reason": harmony_reason,
    }
    if extra:
        row.update(extra)
    return row


def _refs(*names: str) -> list[float]:
    r = [0.0] * len(REF_ANCHOR_CLASSES)
    for n in names:
        r[REF_ANCHOR_CLASSES.index(n)] = 1.0
    return r


def synthesize_regime_view(
    *,
    src: dict[str, Any],
    bgr_full: np.ndarray,
    regime: str,
    group: str,
    view_tag: str,
    split_dir: str,
    logical_split: str,
    source_dataset: str,
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    rng: np.random.Generator,
    is_eval: bool,
) -> dict[str, Any] | None:
    """Render one physics-calibrated harness-consistent view for a v24 bug regime."""
    title_blob = f"{src.get('title', '')} {' '.join(src.get('categories', []) or [])} {src.get('query', '')}"
    sid = str(src["source_image_id"])
    aspect = 9.0 / 16.0 if rng.random() < 0.6 else 3.0 / 4.0
    x_frac = 0.5 if is_eval else float(rng.uniform(0.2, 0.8))
    flip = (not is_eval) and bool(rng.random() < 0.5)
    roll = float(rng.uniform(-2.0, 2.0) if is_eval else rng.uniform(-3.5, 3.5))
    pitch = float(rng.uniform(-3.0, 3.0) if is_eval else rng.uniform(-5.0, 5.0))
    sample_id = f"{sid}_{split_dir}_v24_{view_tag}"
    extra: dict[str, Any] = {}

    if regime == "FAR_POLE_FACADE":
        scene = str(src.get("scene_class", "wall_facade"))
        if scene not in {"tree_pole_pillar", "wall_facade", "doorway_shopfront", "street_walkway"}:
            scene = _resolve_v24_scene("far_pole_facade", title_blob)
        zoom = 1.0 if (is_eval or rng.random() < 0.7) else float(rng.uniform(1.0, 1.12))
        view = squash_strip_view_224(bgr_full, aspect, zoom, x_frac, flip)
        h = float(rng.uniform(0.15, 0.24) if is_eval else rng.uniform(0.14, 0.25)) * zoom
        foot = float(rng.uniform(0.71, 0.77) if is_eval else rng.uniform(0.70, 0.78))
        foot = 0.5 + (foot - 0.5) * zoom
        cx = float(rng.uniform(0.32, 0.68))
        y_hor = foot - 0.92 * h
        preferred = {
            "tree_pole_pillar": {"HER": ("her_tree_pole_lean", "her_standing_hip"), "HIM": ("him_tree_pole_lean", "him_hands_pocket")},
            "doorway_shopfront": {"HER": ("her_street_bag_ootd", "her_standing_hip"), "HIM": ("him_hands_pocket", "him_doorway_frame_lean")},
        }.get(scene, {"HER": ("her_standing_hip", "her_street_bag_ootd"), "HIM": ("him_hands_pocket", "him_jacket_over_shoulder")})
        pref = preferred.get(group, {"DUO": ("duo_holding_hands", "duo_walking_look_each"), "CREW": ("crew_three_standing", "crew_four_v_formation")}.get(group, ()))
        mh, prim = _pick_pose_targets(taxonomy, pose_id_to_idx, scene, group, "FULL_BODY", pref, False, rng)
        if scene == "tree_pole_pillar":
            refs = _refs("concrete_utility_pole", "ground_window_shutter")
        else:
            refs = _refs("doorway_entrance", "ground_window_shutter")
        return _build_row(
            view_bgr=view, data_dir=data_dir, split_dir=split_dir, logical_split=logical_split, sample_id=sample_id,
            src=src, source_dataset=source_dataset, regime=regime, scene=scene, group=group, scale="FULL_BODY",
            pose_mh=mh, prim_idx=prim, refs16=refs, cx=cx, foot_y=foot, h=h, y_hor=y_hor, pitch_deg=pitch,
            roll_deg=roll, zoom=zoom, is_ground=False, taxonomy=taxonomy, rng=rng,
            harmony_reason="far_8m_14m_sidewalk_curb_calibrated",
        )

    if regime == "WIDE_BEACH":
        scene = "waterfront_beach"
        zoom = 1.0
        view = squash_strip_view_224(bgr_full, aspect, zoom, x_frac, False)
        y_hor = estimate_horizon_y(view, 0.20, 0.40, 0.31)
        y_hor = float(min(y_hor, 0.36))
        glare = bool(rng.random() < (0.5 if is_eval else 0.55))
        if glare:
            view = apply_golden_glare(view, rng, y_hor)
            extra["v24_golden_glare"] = True
        h = float(rng.uniform(0.23, 0.30) if is_eval else rng.uniform(0.22, 0.31))
        foot = float(rng.uniform(0.79, 0.84) if is_eval else rng.uniform(0.78, 0.85))
        cx = float(rng.uniform(0.62, 0.74))
        if flip:
            view = cv2.flip(view, 1)
            cx = 1.0 - cx
        pref = {
            "DUO": ("duo_beach_sunset_stroll",),
            "HER": ("her_beach_wave_walk_back",),
            "HIM": ("him_hands_pocket",),
            "CREW": ("crew_four_v_formation",),
        }[group]
        mh, prim = _pick_pose_targets(taxonomy, pose_id_to_idx, scene, group, "FULL_BODY", pref, True, rng)
        return _build_row(
            view_bgr=view, data_dir=data_dir, split_dir=split_dir, logical_split=logical_split, sample_id=sample_id,
            src=src, source_dataset=source_dataset, regime=regime, scene=scene, group=group, scale="FULL_BODY",
            pose_mh=mh, prim_idx=prim, refs16=[0.0] * len(REF_ANCHOR_CLASSES), cx=cx, foot_y=foot, h=h, y_hor=y_hor,
            pitch_deg=pitch, roll_deg=roll, zoom=zoom, is_ground=False, taxonomy=taxonomy, rng=rng,
            harmony_reason="wide_beach_shoreline_sand_scale", extra=extra,
        )

    if regime in {"CAFE_CHAIR_TABLE", "TABLE_ELBOW_REST"}:
        scene = str(src.get("scene_class", "cafe_table"))
        if scene not in {"cafe_table", "bookstore_workspace", "indoor_window"}:
            scene = "cafe_table"
        if regime == "CAFE_CHAIR_TABLE":
            zoom = 1.0 if is_eval else float(rng.uniform(1.0, 1.25))
            view = squash_strip_view_224(bgr_full, aspect, zoom, x_frac, False)
            h = float(rng.uniform(0.49, 0.57) if is_eval else rng.uniform(0.48, 0.58))
            foot = float(rng.uniform(0.87, 0.94))
            cx = float(rng.uniform(0.56, 0.70))
            scale = "FULL_BODY"
            pref = {"HIM": ("him_cafe_chair_table_sit",), "HER": ("her_cafe_chair_table_sit",)}.get(group, ())
        else:
            zoom = float(rng.uniform(1.35, 1.65))
            view = squash_strip_view_224(bgr_full, aspect, zoom, x_frac, False)
            h = float(rng.uniform(0.41, 0.53) if is_eval else rng.uniform(0.40, 0.54))
            foot = float(rng.uniform(0.95, 0.985))
            cx = float(rng.uniform(0.40, 0.62))
            scale = "HALF_BODY"
            pref = {
                "HIM": ("him_cafe_lean_forward",),
                "HER": ("her_cafe_chin_rest",),
                "DUO": ("duo_cafe_table_chat",),
            }.get(group, ())
        if flip:
            view = cv2.flip(view, 1)
            cx = 1.0 - cx
        mh, prim = _pick_pose_targets(taxonomy, pose_id_to_idx, scene, group, scale, pref, True, rng)
        extra["table_mode"] = regime
        return _build_row(
            view_bgr=view, data_dir=data_dir, split_dir=split_dir, logical_split=logical_split, sample_id=sample_id,
            src=src, source_dataset=source_dataset, regime=regime, scene=scene, group=group, scale=scale,
            pose_mh=mh, prim_idx=prim, refs16=_refs("standard_chair_bench", "cafe_work_table"), cx=cx, foot_y=foot,
            h=h, y_hor=float(foot - 0.80 * h), pitch_deg=pitch - 2.0, roll_deg=roll, zoom=zoom, is_ground=False,
            taxonomy=taxonomy, rng=rng, harmony_reason="chair_matched_seated_scale", extra=extra,
        )

    if regime == "WOODEN_ARMCHAIR_TEA":
        scene = "festive_holiday_tet" if str(src.get("scene_class", "")) in {"festive_holiday_tet", ""} else str(src["scene_class"])
        if scene not in {"festive_holiday_tet", "cafe_table", "indoor_window"}:
            scene = "festive_holiday_tet"
        zoom = 1.0 if is_eval else float(rng.uniform(1.0, 1.22))
        view = squash_strip_view_224(bgr_full, aspect, zoom, x_frac, False)
        h = float(rng.uniform(0.45, 0.53) if is_eval else rng.uniform(0.44, 0.54))
        foot = float(rng.uniform(0.84, 0.93))
        cx = float(rng.uniform(0.40, 0.62))
        if flip:
            view = cv2.flip(view, 1)
            cx = 1.0 - cx
        if group == "HER":
            pref: tuple[str, ...] = ("her_aodai_wooden_chair_tea",)
        else:
            pref = ("him_cafe_chair_table_sit",) if scene in {"cafe_table", "indoor_window"} else ("him_tet_courtyard_stand",)
        mh, prim = _pick_pose_targets(taxonomy, pose_id_to_idx, scene, group, "FULL_BODY", pref, True, rng)
        refs = _refs("standard_chair_bench", "cafe_work_table")
        if scene == "festive_holiday_tet":
            refs[REF_ANCHOR_CLASSES.index("potted_plant_planter")] = 1.0
        return _build_row(
            view_bgr=view, data_dir=data_dir, split_dir=split_dir, logical_split=logical_split, sample_id=sample_id,
            src=src, source_dataset=source_dataset, regime=regime, scene=scene, group=group, scale="FULL_BODY",
            pose_mh=mh, prim_idx=prim, refs16=refs, cx=cx, foot_y=foot, h=h, y_hor=float(foot - 0.85 * h),
            pitch_deg=pitch - 2.0, roll_deg=roll, zoom=zoom, is_ground=False, taxonomy=taxonomy, rng=rng,
            harmony_reason="wooden_armchair_tea_seated_scale",
        )

    if regime in {"UPRIGHT_STEEP_NEGATIVE", "UPRIGHT_LEVEL"}:
        scene = str(src.get("scene_class", "open_plaza"))
        if scene not in UPRIGHT_ARCH_SCENES:
            scene = "open_plaza"
        zoom = 1.0
        view = squash_strip_view_224(bgr_full, aspect, zoom, x_frac, flip)
        up = compute_upright_architecture_score(view)
        h = float(rng.uniform(0.30, 0.46))
        foot = float(rng.uniform(0.84, 0.93))
        cx = 0.50 if group == "CREW" else float(rng.uniform(0.35, 0.65))
        steep = regime == "UPRIGHT_STEEP_NEGATIVE"
        pitch_s = float(rng.uniform(-48.0, -25.0)) if steep else pitch
        pref = {
            "HER": ("her_standing_hip", "her_street_bag_ootd"),
            "HIM": ("him_hands_pocket", "him_jacket_over_shoulder"),
            "DUO": ("duo_holding_hands", "duo_walking_look_each"),
            "CREW": ("crew_three_standing", "crew_four_v_formation"),
        }[group]
        mh, prim = _pick_pose_targets(taxonomy, pose_id_to_idx, scene, group, "FULL_BODY", pref, False, rng)
        for shoe in SHOE_POSE_IDS:
            mh[pose_id_to_idx[shoe]] = 0.0
        extra.update({"v24_upright_metrics": up, "v24_shoe_hard_negative": bool(steep)})
        return _build_row(
            view_bgr=view, data_dir=data_dir, split_dir=split_dir, logical_split=logical_split, sample_id=sample_id,
            src=src, source_dataset=source_dataset, regime=regime, scene=scene, group=group, scale="FULL_BODY",
            pose_mh=mh, prim_idx=prim, refs16=[0.0] * len(REF_ANCHOR_CLASSES), cx=cx, foot_y=foot, h=h,
            y_hor=float(foot - 0.92 * h), pitch_deg=pitch_s, roll_deg=roll, zoom=zoom, is_ground=False,
            taxonomy=taxonomy, rng=rng, harmony_reason="upright_plaza_standing_no_shoes", extra=extra,
        )

    if regime in {"GROUND_TEXTURE", "GROUND_BOTTOM_CROP"}:
        if regime == "GROUND_TEXTURE":
            view = squash_strip_view_224(bgr_full, aspect if rng.random() < 0.5 else 1.0, 1.0, x_frac, flip)
        else:
            ih, iw = bgr_full.shape[:2]
            y0 = int(round(ih * float(rng.uniform(0.62, 0.72))))
            sub = bgr_full[y0:, :]
            sw = min(iw, max(32, sub.shape[0]))
            x0 = int(round((iw - sw) * float(rng.uniform(0.3, 0.7))))
            view = cv2.resize(sub[:, x0 : x0 + sw], (224, 224), interpolation=cv2.INTER_AREA)
            if flip:
                view = cv2.flip(view, 1)
        up = compute_upright_architecture_score(view)
        if up["sky_frac"] > 0.04 or up["upright_score"] > 0.45:
            return None
        scene = str(src.get("scene_class", "open_plaza"))
        pose_by_group = {"HER": "her_ground_shoe_shadow_step", "DUO": "duo_ground_sneakers_touch", "CREW": "crew_ground_shoe_circle"}
        pid = pose_by_group[group]
        if scene not in taxonomy.poses[pose_id_to_idx[pid]]["compatible_scenes"]:
            scene = "open_plaza" if group != "DUO" else "street_walkway"
        pitch_g = float(rng.uniform(-62.0, -30.0) if not is_eval else rng.uniform(-56.0, -36.0))
        prim = pose_id_to_idx[pid]
        mh = [0.0] * len(POSE_CLASSES)
        mh[prim] = 1.0
        if group == "HER" and pitch_g >= -42.0:
            mh[pose_id_to_idx["her_high_angle_look_up"]] = 1.0
        bh = {"HER": rng.uniform(0.56, 0.64), "DUO": rng.uniform(0.58, 0.65), "CREW": rng.uniform(0.64, 0.71)}[group]
        cy = {"HER": rng.uniform(0.55, 0.61), "DUO": rng.uniform(0.53, 0.59), "CREW": rng.uniform(0.51, 0.57)}[group]
        bh = float(bh)
        foot = float(np.clip(float(cy) + 0.5 * bh, 0.80, 0.96))
        extra.update({"v24_upright_metrics": up})
        return _build_row(
            view_bgr=view, data_dir=data_dir, split_dir=split_dir, logical_split=logical_split, sample_id=sample_id,
            src=src, source_dataset=source_dataset, regime=regime, scene=scene, group=group, scale="FULL_BODY",
            pose_mh=mh, prim_idx=prim, refs16=[0.0] * len(REF_ANCHOR_CLASSES), cx=float(rng.uniform(0.44, 0.56)),
            foot_y=foot, h=bh, y_hor=0.05, pitch_deg=pitch_g, roll_deg=roll, zoom=float(rng.uniform(0.8, 1.05)),
            is_ground=True, taxonomy=taxonomy, rng=rng, harmony_reason="top_down_real_ground_texture_shoes",
            extra=extra,
        )
    raise ValueError(f"Unknown v24 regime: {regime}")


CATEGORY_REGIMES: dict[str, tuple[tuple[str, str], ...]] = {
    # (regime, group) cycles; eval uses first 2 entries, train cycles all entries.
    "far_pole_facade": (
        ("FAR_POLE_FACADE", "HER"), ("FAR_POLE_FACADE", "HIM"), ("FAR_POLE_FACADE", "DUO"),
        ("FAR_POLE_FACADE", "HER"), ("FAR_POLE_FACADE", "CREW"), ("FAR_POLE_FACADE", "HIM"),
    ),
    "wide_beach": (
        ("WIDE_BEACH", "DUO"), ("WIDE_BEACH", "HER"), ("WIDE_BEACH", "DUO"), ("WIDE_BEACH", "HER"),
        ("WIDE_BEACH", "HIM"), ("WIDE_BEACH", "CREW"),
    ),
    "cafe_chair_table": (
        ("CAFE_CHAIR_TABLE", "HIM"), ("CAFE_CHAIR_TABLE", "HER"), ("TABLE_ELBOW_REST", "HIM"),
        ("CAFE_CHAIR_TABLE", "HIM"), ("TABLE_ELBOW_REST", "HER"), ("CAFE_CHAIR_TABLE", "HER"), ("TABLE_ELBOW_REST", "DUO"),
    ),
    "wooden_armchair_tea": (
        ("WOODEN_ARMCHAIR_TEA", "HER"), ("WOODEN_ARMCHAIR_TEA", "HER"), ("WOODEN_ARMCHAIR_TEA", "HIM"),
    ),
    "upright_plaza_statue": (
        ("UPRIGHT_STEEP_NEGATIVE", "CREW"), ("UPRIGHT_STEEP_NEGATIVE", "HER"), ("UPRIGHT_STEEP_NEGATIVE", "DUO"),
        ("UPRIGHT_LEVEL", "CREW"), ("UPRIGHT_STEEP_NEGATIVE", "HIM"), ("UPRIGHT_LEVEL", "HER"),
    ),
    "ground_texture": (
        ("GROUND_TEXTURE", "CREW"), ("GROUND_TEXTURE", "DUO"), ("GROUND_TEXTURE", "HER"),
    ),
}


def synthesize_category_views(
    photos: list[dict[str, Any]],
    views_per_photo: int,
    split_dir: str,
    logical_split: str,
    source_dataset: str,
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    rng: np.random.Generator,
    is_eval: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p_i, src in enumerate(photos):
        bgr = cv2.imread(str(data_dir / str(src["image_rel_path"])))
        if bgr is None:
            continue
        cycle = CATEGORY_REGIMES[str(src["category"])]
        made = 0
        attempts = 0
        while made < views_per_photo and attempts < views_per_photo * 3:
            regime, group = cycle[(p_i + attempts) % len(cycle)] if not is_eval else cycle[attempts % len(cycle)]
            row = synthesize_regime_view(
                src=src, bgr_full=bgr, regime=regime, group=group, view_tag=f"{made:02d}", split_dir=split_dir,
                logical_split=logical_split, source_dataset=source_dataset, data_dir=data_dir, taxonomy=taxonomy,
                pose_id_to_idx=pose_id_to_idx, rng=rng, is_eval=is_eval,
            )
            attempts += 1
            if row is None:
                continue
            row["v24_category"] = str(src["category"])
            rows.append(row)
            made += 1
    return rows


def partition_v24_photos(
    photos: list[dict[str, Any]], seed: int = 202624
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    tr: list[dict[str, Any]] = []
    va: list[dict[str, Any]] = []
    te: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in photos:
        by_cat[str(p["category"])].append(p)
    for cat, spec in CATEGORY_SPECS.items():
        items = by_cat.get(cat, [])
        perm = [items[int(i)] for i in rng.permutation(len(items))]
        n_te = min(int(spec["n_test"]), max(0, len(perm) - 4))
        n_va = min(int(spec["n_val"]), max(0, len(perm) - n_te - 2))
        te.extend(perm[:n_te])
        va.extend(perm[n_te : n_te + n_va])
        tr.extend(perm[n_te + n_va :])
    return tr, va, te


# ---------------------------------------------------------------------------------------------------------------------
# Existing-train-source regime views & label refinement
# ---------------------------------------------------------------------------------------------------------------------
def _build_sid_source_map(data_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    idx_files = [data_dir / "raw_index.jsonl"] + sorted((data_dir / "open_media").rglob("*index*.jsonl"))
    for f in idx_files:
        if V24_INDEX_REL_PATH in f.as_posix():
            continue
        for r in _read_raw_jsonl(f):
            sid = str(r.get("source_image_id", ""))
            rel = r.get("image_rel_path") or r.get("rel_path") or ""
            if not sid or not rel or sid in out:
                continue
            p = data_dir / str(rel)
            if not p.is_file():
                p = f.parent / "images" / Path(str(rel)).name
                if not p.is_file():
                    continue
            out[sid] = {
                "source_image_id": sid,
                "abs_path": str(p),
                "title": str(r.get("title", "")),
                "categories": list(r.get("categories") or [])[:12] if not isinstance(r.get("categories"), str) else [],
                "query": str(r.get("query") or r.get("search_query") or ""),
                "dhash_hex": str(r.get("dhash_hex") or "0000000000000000"),
                "commons_pageid": int(_parse_pageid(r) or 0),
            }
    return out


def synthesize_existing_train_regime_views(
    train_rows: list[dict[str, Any]],
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    rng: np.random.Generator,
    caps: dict[str, int],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Add v24 regime views from EXISTING train-split sources only (zero leakage by construction)."""
    sid_map = _build_sid_source_map(data_dir)
    scene_by_sid: dict[str, str] = {}
    for r in train_rows:
        if str(r.get("source_dataset", "")).startswith("v24"):
            continue
        scene_by_sid.setdefault(str(r["source_image_id"]), str(r["scene_class"]))
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sid, sc in scene_by_sid.items():
        meta = sid_map.get(sid)
        if meta is None:
            continue
        blob = f"{meta['title']} {' '.join(meta['categories'])} {meta['query']}".lower()
        src = dict(meta, scene_class=sc)
        if sc in {"tree_pole_pillar", "wall_facade", "doorway_shopfront", "street_walkway"}:
            pools["far_pole_facade"].append(src)
        if sc == "waterfront_beach" and not any(k in blob for k in ("pier", "railing", "harbor", "harbour", "port")):
            pools["wide_beach"].append(src)
        if sc in {"cafe_table", "bookstore_workspace"}:
            pools["cafe_chair_table"].append(src)
        if sc in {"festive_holiday_tet", "cafe_table", "indoor_window"} and any(k in blob for k in CHAIR_KEYWORDS):
            pools["wooden_armchair_tea"].append(src)
        if sc in {"open_plaza", "wall_facade", "tree_pole_pillar", "corridor_arch"}:
            pools["upright_plaza_statue"].append(src)
        if sc in {"open_plaza", "street_walkway", "park_foliage", "waterfront_beach", "crosswalk_intersection"}:
            pools["ground_bottom"].append(src)

    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for cat, cap in caps.items():
        pool = pools.get(cat, [])
        if not pool:
            counts[cat] = 0
            continue
        perm = [pool[int(i)] for i in rng.permutation(len(pool))][:cap]
        made = 0
        for p_i, src in enumerate(perm):
            bgr = cv2.imread(str(src["abs_path"]))
            if bgr is None or min(bgr.shape[:2]) < 120:
                continue
            if cat == "ground_bottom":
                plan = [("GROUND_BOTTOM_CROP", ("CREW", "DUO", "HER")[p_i % 3])]
            else:
                cyc = CATEGORY_REGIMES[cat]
                plan = [cyc[(2 * p_i) % len(cyc)], cyc[(2 * p_i + 1) % len(cyc)]]
            for v_i, (regime, group) in enumerate(plan):
                row = synthesize_regime_view(
                    src=src, bgr_full=bgr, regime=regime, group=group, view_tag=f"tr{v_i}", split_dir="train",
                    logical_split="train", source_dataset=V24_TRAIN_REGIME_DATASET, data_dir=data_dir,
                    taxonomy=taxonomy, pose_id_to_idx=pose_id_to_idx, rng=rng, is_eval=False,
                )
                if row is None:
                    continue
                row["v24_category"] = cat
                rows.append(row)
                made += 1
        counts[cat] = made
    return rows, counts


def refine_existing_train_labels(
    train_rows: list[dict[str, Any]],
    data_dir: Path,
    pose_id_to_idx: dict[str, int],
    taxonomy: Taxonomy,
) -> dict[str, int]:
    """In-place label refinement on legacy train rows (never val/test).

    - Beach DUO/HER FULL_BODY rows gain `duo_beach_sunset_stroll` / `her_beach_wave_walk_back` positives.
    - Cafe-table HIM/HER FULL_BODY rows with a chair ruler gain the chair+table sit pose positive.
    - Legacy steep-down shoe-pose rows whose crop exposes sky / upright structure are relabeled as upright hard
      negatives (normal standing pose, shoe poses `100..102` strictly 0).
    """
    stats: Counter[str] = Counter()
    i_stroll = pose_id_to_idx["duo_beach_sunset_stroll"]
    i_wave = pose_id_to_idx["her_beach_wave_walk_back"]
    i_him_sit = pose_id_to_idx["him_cafe_chair_table_sit"]
    i_her_sit = pose_id_to_idx["her_cafe_chair_table_sit"]
    shoe_idx = [pose_id_to_idx[p] for p in SHOE_POSE_IDS]
    i_high_look = pose_id_to_idx["her_high_angle_look_up"]
    chair_ruler = REF_ANCHOR_CLASSES.index("standard_chair_bench")
    balcony_ruler = REF_ANCHOR_CLASSES.index("balcony_railing_ledge")
    standing = {
        "HER": pose_id_to_idx["her_standing_hip"],
        "HIM": pose_id_to_idx["him_hands_pocket"],
        "DUO": pose_id_to_idx["duo_holding_hands"],
        "CREW": pose_id_to_idx["crew_three_standing"],
    }
    for r in train_rows:
        if str(r.get("source_dataset", "")).startswith("v24"):
            continue
        sc = str(r.get("scene_class", ""))
        grp = str(r.get("subject_group", ""))
        scl = str(r.get("shot_scale", ""))
        mh = r["pose_multi_hot"]
        pitch = float(r.get("applied_pitch_deg", 0.0))
        if sc == "waterfront_beach" and scl == "FULL_BODY" and pitch > -24.0:
            if grp == "DUO" and mh[i_stroll] < 0.5:
                mh[i_stroll] = 1.0
                stats["beach_duo_stroll_added"] += 1
            elif grp == "HER" and mh[i_wave] < 0.5 and float(r["ref_anchor_multi_hot"][balcony_ruler]) < 0.5:
                mh[i_wave] = 1.0
                stats["beach_her_wave_added"] += 1
        if sc == "cafe_table" and scl == "FULL_BODY" and float(r["ref_anchor_multi_hot"][chair_ruler]) > 0.5:
            if grp == "HIM" and mh[i_him_sit] < 0.5:
                mh[i_him_sit] = 1.0
                stats["cafe_him_sit_added"] += 1
            elif grp == "HER" and mh[i_her_sit] < 0.5:
                mh[i_her_sit] = 1.0
                stats["cafe_her_sit_added"] += 1
        if pitch <= -24.0 and any(mh[i] > 0.5 for i in shoe_idx):
            stats["legacy_steep_shoe_rows"] += 1
            img = cv2.imread(str(data_dir / str(r["image_rel_path"])))
            if img is None:
                continue
            up = compute_upright_architecture_score(img)
            if up["sky_frac"] >= 0.06 or up["upright_score"] >= 0.55:
                for i in shoe_idx:
                    mh[i] = 0.0
                mh[i_high_look] = 0.0
                tgt_grp = grp if grp in standing else "HER"
                new_scene = sc if sc in UPRIGHT_ARCH_SCENES else "open_plaza"
                prim = standing[tgt_grp]
                if new_scene not in taxonomy.poses[prim]["compatible_scenes"]:
                    new_scene = "open_plaza" if tgt_grp != "HER" else "street_walkway"
                mh[prim] = 1.0
                r["primary_pose_index"] = prim
                r["scene_class"] = new_scene
                r["scene_index"] = int(taxonomy.scene_to_index[new_scene])
                r["shot_scale"] = "FULL_BODY"
                r["shot_scale_index"] = int(taxonomy.shot_scales["FULL_BODY"]["index"])
                reg = list(r["camera_reg_target"])
                reg[0] = round(float(np.clip(0.0 - pitch, -22.0, 22.0)), 4)
                h = float(np.clip(reg[5] * 0.62, 0.28, 0.46))
                foot = float(np.clip(reg[4] + 0.5 * reg[5], 0.84, 0.94))
                reg[5] = round(h, 5)
                reg[4] = round(foot - 0.5 * h, 5)
                r["camera_reg_target"] = reg
                r["foot_y_target"] = round(foot, 5)
                r["body_h_target"] = round(h, 5)
                r["contact_xy_target"] = [reg[3], round(foot, 5)]
                mrt = list(r.get("metric_ref_target", [reg[3], foot, 0.26, h, 0.55, 0.3]))
                mrt[1], mrt[3] = round(foot, 5), round(h, 5)
                r["metric_ref_target"] = mrt
                r["is_ground_surface"] = False
                r["v24_relabeled_upright_negative"] = True
                stats["legacy_steep_shoe_relabeled_upright_negative"] += 1
            else:
                r["is_ground_surface"] = True
    return dict(stats)


# ---------------------------------------------------------------------------------------------------------------------
# Leakage verification
# ---------------------------------------------------------------------------------------------------------------------
def verify_all_splits_zero_leakage_v24(
    splits: dict[str, list[dict[str, Any]]],
    sid_to_pageid: dict[str, int],
    sid_to_sha1: dict[str, str],
    sid_to_dhash: dict[str, int],
    data_dir: Path,
) -> dict[str, Any]:
    primary = ("train", "val", "test", "test_v20", "test_v21", "test_v22", "test_v23", "test_v24")
    sids: dict[str, set[str]] = {}
    pids: dict[str, set[int]] = {}
    shas: dict[str, set[str]] = {}
    dhs: dict[str, np.ndarray] = {}
    for name, rows in splits.items():
        s = {str(r["source_image_id"]) for r in rows}
        sids[name] = s
        pids[name] = {sid_to_pageid[x] for x in s if x in sid_to_pageid}
        shas[name] = {sid_to_sha1[x] for x in s if x in sid_to_sha1}
        dset = {sid_to_dhash[x] for x in s if x in sid_to_dhash}
        for r in rows:
            d = _parse_dhash_int(r)
            if d is not None:
                dset.add(d)
        dhs[name] = np.array(sorted(dset), dtype=np.uint64)
        missing = sum(1 for r in rows if not (data_dir / str(r["image_rel_path"])).is_file())
        if missing:
            raise FileNotFoundError(f"Split '{name}' has {missing} missing sample JPEGs")
    for hold in ("test", "test_v20", "test_v21", "test_v22", "test_v23", "test_v24"):
        assert_no_group_leakage(splits["train"], splits["val"], splits[hold])
    sid_ov: dict[str, int] = {}
    pid_ov: dict[str, int] = {}
    sha_ov: dict[str, int] = {}
    min_dh: dict[str, int] = {}
    lt8_total = 0
    names = [n for n in primary if n in splits] + [n for n in ("test_v18", "test_v19") if n in splits]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a in ("test_v18", "test_v19") and b in ("test_v18", "test_v19"):
                continue
            if (a in ("test_v18", "test_v19") or b in ("test_v18", "test_v19")) and "test_v24" not in (a, b):
                continue
            key = f"{a}_{b}"
            sid_ov[key] = len(sids[a] & sids[b])
            pid_ov[key] = len(pids[a] & pids[b])
            sha_ov[key] = len(shas[a] & shas[b])
            md, lt8 = _min_cross_array_hamming_u64(dhs[a], dhs[b])
            min_dh[key] = int(md)
            lt8_total += int(lt8)
            if sid_ov[key] or pid_ov[key] or sha_ov[key]:
                raise ValueError(f"Leakage between {a} and {b}: sid={sid_ov[key]} pageid={pid_ov[key]} sha1={sha_ov[key]}")
            if md < MIN_DHASH_HAMMING or lt8 > 0:
                raise ValueError(f"dHash < 8 near-duplicate between {a} and {b}: min={md}, pairs={lt8}")
    return {
        "zero_group_leakage_verified": True,
        "source_image_id_overlaps": sid_ov,
        "commons_pageid_overlaps": pid_ov,
        "sha1_overlaps": sha_ov,
        "min_cross_split_dhash_hamming": min_dh,
        "global_min_cross_split_dhash": int(min(min_dh.values())) if min_dh else 64,
        "cross_split_pairs_dhash_lt_8": lt8_total,
        "total_cross_split_source_overlap": int(sum(sid_ov.values()) + sum(pid_ov.values()) + sum(sha_ov.values())),
    }


def _summarize_v24_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"total_rows": len(rows)}
    by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_reg[str(r.get("v24_regime", "LEGACY"))].append(r)
    for reg, rs in sorted(by_reg.items()):
        hs = np.array([float(r["camera_reg_target"][5]) for r in rs])
        foots = np.array([float(r["camera_reg_target"][4]) + 0.5 * float(r["camera_reg_target"][5]) for r in rs])
        out[reg] = {
            "rows": len(rs),
            "h_min": round(float(hs.min()), 4),
            "h_max": round(float(hs.max()), 4),
            "h_mean": round(float(hs.mean()), 4),
            "foot_y_min": round(float(foots.min()), 4),
            "foot_y_max": round(float(foots.max()), 4),
            "groups": dict(Counter(str(r["subject_group"]) for r in rs)),
            "scenes": dict(Counter(str(r["scene_class"]) for r in rs)),
            "primary_poses": dict(Counter(POSE_CLASSES[int(r["primary_pose_index"])] for r in rs).most_common(6)),
            "ground_surface_rows": int(sum(1 for r in rs if r.get("is_ground_surface"))),
        }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------------------------------------------------
def build_v24_physics_calibrated_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    seed: int = 202624,
    harvest_only: bool = False,
    train_views_per_photo: int = 12,
    allow_download: bool = True,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.poses) == 104 and len(POSE_CLASSES) == 104 and len(SCENE_CLASSES) == 22
    pose_id_to_idx = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}

    baseline = _collect_baseline_fingerprints_v24(data_dir)
    v24_photos, harvest_report = harvest_v24_physics_cc_photos(data_dir, baseline, allow_download=allow_download)
    if harvest_only:
        return {"harvest_report": harvest_report}

    tr_ph, va_ph, te_ph = partition_v24_photos(v24_photos, seed=seed)
    sid_to_pageid = dict(baseline["sid_to_pageid"])
    sid_to_sha1 = dict(baseline["sid_to_sha1"])
    sid_to_dhash = dict(baseline["sid_to_dhash"])
    for p in v24_photos:
        sid = str(p["source_image_id"])
        sid_to_pageid[sid] = int(p["commons_pageid"])
        sid_to_sha1[sid] = str(p["sha1"])
        sid_to_dhash[sid] = int(str(p["dhash_hex"]), 16)

    train_base = [r for r in _read_raw_jsonl(manifests_dir / "train.jsonl") if not str(r.get("source_dataset", "")).startswith("v24")]
    val_base = [r for r in _read_raw_jsonl(manifests_dir / "val.jsonl") if not str(r.get("source_dataset", "")).startswith("v24")]
    test_rows = _read_raw_jsonl(manifests_dir / "test.jsonl")
    holdouts = {
        "test_v18": _read_raw_jsonl(manifests_dir / "test_v18_scenic.jsonl"),
        "test_v19": _read_raw_jsonl(manifests_dir / "test_v19_holiday_beach.jsonl"),
        "test_v20": _read_raw_jsonl(manifests_dir / "test_v20_1000plus_holdout.jsonl"),
        "test_v21": _read_raw_jsonl(manifests_dir / "test_v21_1000plus_holdout.jsonl"),
        "test_v22": _read_raw_jsonl(manifests_dir / "test_v22_hard_holdout.jsonl"),
        "test_v23": _read_raw_jsonl(manifests_dir / "test_v23_10k_holdout.jsonl"),
    }

    rng = np.random.default_rng(seed)
    test_v24_rows = synthesize_category_views(
        te_ph, 2, "test_v24_physics_5bugs_holdout", "test", V24_SOURCE_DATASET, data_dir, taxonomy, pose_id_to_idx, rng, True
    )
    val_v24_rows = synthesize_category_views(
        va_ph, 2, "val", "val", V24_SOURCE_DATASET, data_dir, taxonomy, pose_id_to_idx, rng, True
    )
    train_v24_new_rows = synthesize_category_views(
        [p for p in tr_ph if p["category"] != "ground_texture"], train_views_per_photo, "train", "train",
        V24_SOURCE_DATASET, data_dir, taxonomy, pose_id_to_idx, rng, False
    ) + synthesize_category_views(
        [p for p in tr_ph if p["category"] == "ground_texture"], 2 * train_views_per_photo, "train", "train",
        V24_SOURCE_DATASET, data_dir, taxonomy, pose_id_to_idx, rng, False
    )
    if len(test_v24_rows) < MIN_HOLDOUT_ROWS:
        raise RuntimeError(f"test_v24 holdout has only {len(test_v24_rows)} rows (< {MIN_HOLDOUT_ROWS})")

    relabel_stats = refine_existing_train_labels(train_base, data_dir, pose_id_to_idx, taxonomy)
    # Legacy shoe-positive rows that survived the upright filter were visually audited as mostly non-ground (cafe
    # interiors, flowers, people on beaches). v24 drops them and relies on clean real top-down ground textures.
    n_before = len(train_base)
    train_base = [
        r
        for r in train_base
        if not (r.get("is_ground_surface") and not str(r.get("source_dataset", "")).startswith("v24"))
    ]
    relabel_stats["legacy_unverified_shoe_rows_dropped"] = n_before - len(train_base)
    existing_views, existing_counts = synthesize_existing_train_regime_views(
        train_base,
        data_dir,
        taxonomy,
        pose_id_to_idx,
        rng,
        caps={
            "far_pole_facade": 950,
            "wide_beach": 650,
            "cafe_chair_table": 650,
            "wooden_armchair_tea": 320,
            "upright_plaza_statue": 900,
            "ground_bottom": 0,
        },
    )

    final_train = train_base + train_v24_new_rows + existing_views
    final_val = val_base + val_v24_rows

    leakage = verify_all_splits_zero_leakage_v24(
        splits={"train": final_train, "val": final_val, "test": test_rows, **holdouts, "test_v24": test_v24_rows},
        sid_to_pageid=sid_to_pageid,
        sid_to_sha1=sid_to_sha1,
        sid_to_dhash=sid_to_dhash,
        data_dir=data_dir,
    )
    q_train = validate_v15_manifest_quality(final_train, "train")
    q_val = validate_v15_manifest_quality(final_val, "val")
    q_test_v24 = validate_v15_manifest_quality(test_v24_rows, "test_v24_physics_5bugs_holdout")

    _write_jsonl(manifests_dir / "train.jsonl", final_train)
    _write_jsonl(manifests_dir / "val.jsonl", final_val)
    _write_jsonl(manifests_dir / V24_HOLDOUT_MANIFEST, test_v24_rows)
    for mfile in ("train.jsonl", "val.jsonl", V24_HOLDOUT_MANIFEST):
        _ = load_manifest(manifests_dir / mfile)

    pose_cnts = np.zeros(len(POSE_CLASSES), dtype=np.int64)
    for r in final_train:
        pose_cnts += (np.asarray(r["pose_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)

    total_cc = BASE_CC_CORPUS + len(v24_photos)
    eda: dict[str, Any] = {
        "version": "v24_physics_calibrated_5bugs_22scenes_104poses_16rulers",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": len(REF_ANCHOR_CLASSES),
        "base_cc_corpus_v23": BASE_CC_CORPUS,
        "v24_new_unique_cc_photos": len(v24_photos),
        "total_unique_cc_photos_all_versions": total_cc,
        "v24_harvest_report": harvest_report,
        "v24_photo_partition": {
            "train": len(tr_ph),
            "val": len(va_ph),
            "test_v24_physics_5bugs_holdout": len(te_ph),
            "test_by_category": dict(Counter(str(p["category"]) for p in te_ph)),
        },
        "zero_leakage_audit": leakage,
        "legacy_train_label_refinement": relabel_stats,
        "existing_train_source_regime_views": existing_counts,
        "quality_audit": {"train": q_train, "val": q_val, "test_v24_physics_5bugs_holdout": q_test_v24},
        "counts": {
            "train_v23_base": len(train_base),
            "train_v24_new_cc_views": len(train_v24_new_rows),
            "train_v24_existing_source_regime_views": len(existing_views),
            "train_total": len(final_train),
            "val_total": len(final_val),
            "val_v24_new_views": len(val_v24_rows),
            "test_longitudinal_total": len(test_rows),
            **{f"{k}_total": len(v) for k, v in holdouts.items()},
            "test_v24_physics_5bugs_holdout_total": len(test_v24_rows),
        },
        "regime_breakdown": {
            "test_v24_physics_5bugs_holdout": _summarize_v24_rows(test_v24_rows),
            "val_v24_new_views": _summarize_v24_rows(val_v24_rows),
            "train_v24_new_cc_views": _summarize_v24_rows(train_v24_new_rows),
            "train_v24_existing_source_views": _summarize_v24_rows(existing_views),
        },
        "physics_calibration_targets": {
            "FAR_POLE_FACADE": {"h_gt": [0.14, 0.25], "foot_y": [0.70, 0.78], "scenes": ["tree_pole_pillar", "wall_facade", "doorway_shopfront", "street_walkway"], "never_scene": "stairs_steps"},
            "WIDE_BEACH": {"h_gt": [0.22, 0.31], "cx": [0.62, 0.74], "foot_y": [0.78, 0.85], "y_horizon_max": 0.36, "top_pose": {"DUO": "duo_beach_sunset_stroll", "HER": "her_beach_wave_walk_back"}},
            "CAFE_CHAIR_TABLE": {"h_gt": [0.48, 0.58], "top_pose": {"HIM": "him_cafe_chair_table_sit", "HER": "her_cafe_chair_table_sit"}},
            "TABLE_ELBOW_REST": {"h_gt": [0.40, 0.54]},
            "WOODEN_ARMCHAIR_TEA": {"h_gt": [0.44, 0.54], "top_pose": {"HER": "her_aodai_wooden_chair_tea"}},
            "UPRIGHT_STEEP_NEGATIVE": {"pitch_deg": [-48.0, -25.0], "shoe_poses_100_102": 0},
            "GROUND_TEXTURE": {"pitch_deg": [-62.0, -30.0], "shoe_poses_100_102": 1},
        },
        "pose_positive_counts_train_min": [POSE_CLASSES[int(np.argmin(pose_cnts))], int(pose_cnts.min())],
        "pose_positive_counts_train_selected": {
            p: int(pose_cnts[pose_id_to_idx[p]])
            for p in (
                "him_cafe_chair_table_sit",
                "her_cafe_chair_table_sit",
                "her_aodai_wooden_chair_tea",
                "duo_beach_sunset_stroll",
                "her_beach_wave_walk_back",
                *SHOE_POSE_IDS,
            )
        },
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "data_eda_v24_summary.json").write_text(json.dumps(eda, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v24 physics-calibrated dataset summary to %s", artifacts_dir / "data_eda_v24_summary.json")
    return eda


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harvest-only", action="store_true")
    parser.add_argument("--train-views-per-photo", type=int, default=12)
    parser.add_argument("--no-download", action="store_true", help="Reuse cached v24 index without new web harvesting")
    args = parser.parse_args()
    summary = build_v24_physics_calibrated_dataset(
        harvest_only=args.harvest_only,
        train_views_per_photo=args.train_views_per_photo,
        allow_download=not args.no_download,
    )
    print(json.dumps({k: summary[k] for k in summary if k in ("harvest_report", "v24_new_unique_cc_photos", "total_unique_cc_photos_all_versions", "counts", "v24_photo_partition", "legacy_train_label_refinement")}, indent=2))
