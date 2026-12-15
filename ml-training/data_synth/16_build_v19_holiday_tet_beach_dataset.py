"""Stage 2 v19 Dataset Builder: Noel, Ao Dai Tet, Night Bokeh & Day/Sunset Beach Mastery (22 Scenes, 100 Poses).

Implements the data & supervision pipeline for TigrisDirectorNet v19:
1. **Authentic CC Wikimedia Commons Fetcher (`v19_wikimedia_holiday_beach`)**:
   - Crawls ~210 Creative Commons photographs across:
     * `festive_holiday_tet` (Christmas trees, warm holiday cafe/market lights, Vietnam Tet flower markets,
       peach/apricot/kumquat blossoms, Hoi An & Lunar New Year red lanterns, temple courtyard Tet decor),
     * `night_city` (glowing evening walkways, fairy-light trees, lantern streets, neon/amber night bokeh),
     * `waterfront_beach` (Phu Quoc / Da Nang / Nha Trang / Mui Ne sunny beaches & golden sunset shorelines).
   - Deduplicates by `commons_pageid`, `sha1`, and `64-bit dHash >= 8` against ALL `raw_index.jsonl` AND
     `v18_scenic_index.jsonl` photos so zero near-duplicates ever cross splits.
   - Splits new CC `source_image_id`s strictly by group (`70% -> train`, `15% -> val`, `15% -> test_v19_holiday_beach.jsonl`),
     while preserving both `test.jsonl` (`3,033` longitudinal rows, `1,482` untouched `is_real_human_gt`) and
     `test_v18_scenic.jsonl` (`72` unseen scenic CC rows).
2. **22-Scene & 100-Pose Scale-Strict Specialist Target Builder**:
   - Preserves 100% of `v18` scenic/floral/cafe/mirror/ruler mastery while teaching `festive_holiday_tet`
     (`scene_index=21`) and the 12 new Noel, Ao Dai Tet, Family Reunion & Beach poses (`88..99`).
"""

from __future__ import annotations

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
    dhash_hamming_distance,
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

PoliteRateLimiter = _vn_mod.PoliteRateLimiter
_create_http_session = _vn_mod._create_http_session
_decode_and_validate_photo = _vn_mod._decode_and_validate_photo
_request_with_backoff = _vn_mod._request_with_backoff
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

optical_center_crop_224 = _v15_mod.optical_center_crop_224
repair_empty_scene_v10_zoom_clip_target = _v15_mod.repair_empty_scene_v10_zoom_clip_target
upgrade_16class_metric_rulers = _v15_mod.upgrade_16class_metric_rulers
validate_v15_manifest_quality = _v15_mod.validate_v15_manifest_quality
synthesize_natural_mirror_frame_224 = _v16_mod.synthesize_natural_mirror_frame_224
GENERIC_FILLER_POSES = _v16_mod.GENERIC_FILLER_POSES
optical_step_back_224 = _v17_mod.optical_step_back_224

compute_pinterest_pleasing_anchor_224 = _v18_mod.compute_pinterest_pleasing_anchor_224
compute_v18_pose_targets = _v18_mod.compute_v18_pose_targets
fetch_v18_pinterest_scenic_commons = _v18_mod.fetch_v18_pinterest_scenic_commons
infer_v18_scene_class = _v18_mod.infer_v18_scene_class
assign_v18_filter_index = _v18_mod.assign_v18_filter_index

LOGGER = ElapsedLogger("tigris.data_synth.v19")

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MAX_FALLBACK_BYTES = 2_800_000

LEGACY_FESTIVE_PROMOTE_RE = re.compile(
    r"\b("
    r"christmas tree|christmas lights|christmas market|xmas tree|lunar new year|"
    r"tet holiday|tet flower|chinese new year|red lantern|red lanterns|"
    r"peach blossom|apricot blossom|kumquat"
    r")\b"
)

V19_EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "map",
    "diagram",
    "chart",
    "logo",
    "icon",
    "stamp",
    "coin",
    "banknote",
    "flag",
    "coat of arms",
    "document",
    "newspaper",
    "poster",
    "cartoon",
    "drawing",
    "illustration",
    "painting",
    "statue closeup",
    "grave",
    "cemetery",
    "hospital",
    "military",
    "weapon",
    "dish",
    "soup",
    "noodle",
    "plate of",
)

V19_COMMONS_QUERIES: dict[str, tuple[str, ...]] = {
    "festive_holiday_tet": (
        "Christmas tree lights",
        "decorated Christmas tree",
        "Christmas tree indoor",
        "Christmas market night",
        "Christmas street lights",
        "Christmas decorations tree",
        "Tet Vietnam flowers",
        "Tet flower market",
        "Lunar New Year lanterns",
        "Hoi An lanterns",
        "Vietnam red lanterns",
        "peach blossom Vietnam",
        "apricot blossom Vietnam",
        "kumquat tree Tet",
        "Lunar New Year decorations",
        "Chinese New Year lanterns",
    ),
    "night_city": (
        "Hoi An night",
        "Saigon night street",
        "Hanoi night street",
        "night street lights Asia",
        "city lights bokeh night",
        "fairy lights night street",
        "lantern street night",
        "evening promenade lights",
        "urban night sidewalk lights",
        "neon street night Asia",
    ),
    "waterfront_beach": (
        '"Phu Quoc" beach',
        '"Da Nang" beach',
        '"Nha Trang" beach',
        '"Mui Ne" beach',
        "Vietnam sandy beach",
        "tropical beach shoreline",
        "ocean waves sandy beach",
        "sunset beach ocean",
        "golden sunset beach",
        "sunny tropical coast",
    ),
}

V19_TARGET_PER_SCENE: dict[str, int] = {
    "festive_holiday_tet": 90,
    "night_city": 60,
    "waterfront_beach": 60,
}


def _is_v19_clean_meta(title: str, cats: list[str], scene_class: str) -> bool:
    blob = f"{title} " + " ".join(cats)
    if not is_clean_scene_text(blob):
        return False
    low = strip_accents_lower(blob)
    if any(sub in low for sub in V19_EXTRA_EXCLUDE_SUBSTRINGS):
        return False
    if scene_class == "waterfront_beach" and any(
        bad in low for bad in ("snow", "ice", "indoor", "bedroom", "bathroom", "kitchen", "christmas")
    ):
        return False
    return True


def _passes_v19_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    luma = float(val.mean())

    if scene_class == "night_city":
        # Night bokeh scenes can be darker (`luma >= 0.10`), must have bright glowing highlights (`p98 >= 0.55`)
        p98 = float(np.percentile(val, 98))
        return 0.09 <= luma <= 0.62 and p98 >= 0.52 and float(sat.mean()) >= 0.06

    if scene_class == "festive_holiday_tet":
        # Festive scenes have warm reds/golds/greens or glowing holiday lights (`luma in [0.12, 0.88]`)
        p95 = float(np.percentile(val, 95))
        warm_or_green = (
            ((hue <= 32) & (sat >= 0.22) & (val >= 0.25))
            | ((hue >= 160) & (sat >= 0.22) & (val >= 0.25))
            | ((hue >= 34) & (hue <= 90) & (sat >= 0.20) & (val >= 0.20))
        )
        return 0.12 <= luma <= 0.88 and p95 >= 0.48 and float(warm_or_green.mean()) >= 0.10

    if scene_class == "waterfront_beach":
        # Beach day or golden sunset: open bright sky/water/sand (`luma in [0.24, 0.92]`)
        return 0.24 <= luma <= 0.92 and float(sat.mean()) >= 0.05

    return 0.20 <= luma <= 0.90


def fetch_v19_holiday_beach_commons(
    data_dir: Path,
    existing_dhashes: list[int],
    existing_pageids: set[int],
    existing_sha1s: set[str],
) -> list[dict[str, Any]]:
    """Fetch & cache ~210 authentic CC Wikimedia Commons photos for v19 Noel, Tet, Night & Beach domains."""
    ensure_ssl_certs()
    cache_dir = data_dir / "open_media" / "v19_holiday_tet_beach"
    img_dir = cache_dir / "images_224"
    index_path = cache_dir / "v19_holiday_index.jsonl"
    img_dir.mkdir(parents=True, exist_ok=True)

    valid_cached: list[dict[str, Any]] = []
    if index_path.is_file():
        cached = [
            json.loads(line)
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        valid_cached = [
            r for r in cached if (data_dir / str(r["image_rel_path"])).is_file()
        ]
        if len(valid_cached) >= 165:
            LOGGER.info(
                "Loaded %d cached v19 Wikimedia Commons CC holiday/beach photos from %s",
                len(valid_cached),
                index_path,
            )
            return valid_cached

    session = _create_http_session()
    limiter = PoliteRateLimiter(min_interval_sec=0.20)
    seen_pageids: set[int] = set(existing_pageids) | {int(r["commons_pageid"]) for r in valid_cached}
    seen_sha1: set[str] = set(existing_sha1s) | {str(r["sha1"]) for r in valid_cached}
    all_dhashes: list[int] = list(existing_dhashes) + [
        int(str(r["dhash_hex"]), 16) for r in valid_cached if r.get("dhash_hex")
    ]
    cached_counts = Counter(str(r["scene_class"]) for r in valid_cached)

    raw_candidates_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for scene_class, queries in V19_COMMONS_QUERIES.items():
        target_cnt = V19_TARGET_PER_SCENE[scene_class]
        need_cnt = max(0, target_cnt - cached_counts[scene_class])
        if need_cnt == 0:
            continue
        for q in queries:
            if len(raw_candidates_by_scene[scene_class]) >= int(need_cnt * 3.0):
                break
            limiter.wait()
            params = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"{q} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": 30,
                "prop": "imageinfo|categories",
                "cllimit": "max",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 480,
            }
            resp = _request_with_backoff(session, COMMONS_API_URL, params=params, timeout=15.0)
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
                if pageid in seen_pageids:
                    continue
                title = str(page.get("title", ""))
                cats = [
                    str(c.get("title", "")).removeprefix("Category:")
                    for c in (page.get("categories") or [])
                ]
                if not _is_v19_clean_meta(title, cats, scene_class):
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
                if min(orig_w, orig_h) < 220:
                    continue
                ext = info.get("extmetadata") or {}
                lic_short = str((ext.get("LicenseShortName") or {}).get("value", "CC")).strip()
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
                seen_pageids.add(pageid)
                raw_candidates_by_scene[scene_class].append(
                    {
                        "scene_class": scene_class,
                        "commons_pageid": pageid,
                        "title": title,
                        "categories": cats[:12],
                        "query": q,
                        "license": lic_short,
                        "artist": artist,
                        "download_url": str(dl_url),
                    }
                )

    def _download_one(cand: dict[str, Any]) -> tuple[dict[str, Any], bytes] | None:
        dl_sess = _create_http_session()
        r = _request_with_backoff(dl_sess, cand["download_url"], params=None, max_retries=3, timeout=14.0)
        if r is None or not r.content:
            return None
        return cand, r.content

    accepted_records: list[dict[str, Any]] = list(valid_cached)
    for scene_class, cands in raw_candidates_by_scene.items():
        target_cnt = V19_TARGET_PER_SCENE[scene_class]
        kept_scene = cached_counts[scene_class]
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(_download_one, c) for c in cands]
            for fut in as_completed(futures):
                if kept_scene >= target_cnt:
                    break
                res = fut.result()
                if res is None:
                    continue
                cand, raw_bytes = res
                check_sc = (
                    "night_city"
                    if scene_class in {"night_city", "festive_holiday_tet"}
                    else scene_class
                )
                decoded = _decode_and_validate_photo(raw_bytes, check_sc)
                if decoded is None:
                    continue
                bgr, sha1 = decoded
                if sha1 in seen_sha1:
                    continue
                if not _passes_v19_optical_gate(bgr, scene_class):
                    continue
                dhash_val = compute_dhash_bgr(bgr)
                if any(dhash_hamming_distance(dhash_val, old_h) < 8 for old_h in all_dhashes):
                    continue
                seen_sha1.add(sha1)
                all_dhashes.append(dhash_val)

                ih, iw = bgr.shape[:2]
                if iw > ih * 1.28:
                    crop_w = int(round(ih * 1.12))
                    x0 = max(0, (iw - crop_w) // 2)
                    bgr = bgr[:, x0 : x0 + crop_w]
                bgr224 = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)

                sid = f"v19_cc_{cand['commons_pageid']}"
                rel_path = f"open_media/v19_holiday_tet_beach/images_224/{sid}.jpg"
                cv2.imwrite(
                    str(data_dir / rel_path),
                    bgr224,
                    [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
                )
                accepted_records.append(
                    {
                        "source_image_id": sid,
                        "source_dataset": "v19_wikimedia_holiday_beach",
                        "scene_class": scene_class,
                        "commons_pageid": int(cand["commons_pageid"]),
                        "title": cand["title"],
                        "categories": cand["categories"],
                        "query": cand["query"],
                        "license": cand["license"],
                        "artist": cand["artist"],
                        "sha1": sha1,
                        "dhash_hex": format_dhash_hex(dhash_val),
                        "image_rel_path": rel_path,
                    }
                )
                kept_scene += 1
        LOGGER.info(
            "Fetched %d/%d authentic CC Wikimedia photos for scene '%s'",
            kept_scene,
            target_cnt,
            scene_class,
        )

    accepted_records.sort(key=lambda r: (str(r["scene_class"]), str(r["source_image_id"])))
    if accepted_records:
        with index_path.open("w", encoding="utf-8") as handle:
            for rec in accepted_records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return accepted_records


def infer_v19_scene_class(
    rec: dict[str, Any],
    raw_rec: dict[str, Any],
    teacher_meta: dict[str, Any],
    bgr224: np.ndarray | None,
) -> str:
    """Upgrade 21-scene `infer_v18_scene_class` to 22 scenes (`+ festive_holiday_tet`)."""
    cur = str(rec.get("scene_class", ""))
    if cur in {"mountain_scenic_view", "festive_holiday_tet"}:
        return cur
    base_sc = infer_v18_scene_class(rec, raw_rec, teacher_meta, bgr224)
    blob = " ".join(
        str(raw_rec.get(k, ""))
        for k in ("title", "commons_title", "query", "tags", "category_hint", "commons_categories")
    ).lower()
    if LEGACY_FESTIVE_PROMOTE_RE.search(blob):
        return "festive_holiday_tet"
    return base_sc


def assign_v19_filter_index(
    bgr224: np.ndarray | None,
    scene_class: str,
    shot_scale: str,
    rng: np.random.Generator,
) -> int:
    """Assign optimal core 6-filter target index for v19 festive, night & beach scenes."""
    if scene_class == "festive_holiday_tet":
        if bgr224 is not None and float(bgr224.mean()) < 95.0:
            return 4  # cinestill_800t for glowing nighttime Christmas tree / lanterns
        return 1 if rng.random() < 0.60 else 3  # tiger_gold_200 or portra_velvet for Tet daylight
    if scene_class == "night_city":
        return 4  # cinestill_800t
    if scene_class == "waterfront_beach":
        if bgr224 is not None:
            b_mean, _, r_mean = float(bgr224[:, :, 0].mean()), float(bgr224[:, :, 1].mean()), float(bgr224[:, :, 2].mean())
            if r_mean > b_mean * 1.15:
                return 1  # tiger_gold_200 for golden sunset beach
        return 3 if shot_scale != "FULL_BODY" else 5  # portra_velvet or fuji_classic_jade
    return assign_v18_filter_index(bgr224, scene_class, shot_scale, rng)


def compute_v19_pose_targets(
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    scene_class: str,
    subject_group: str,
    shot_scale: str,
    refs16: list[float],
    strong_objs: dict[str, float],
    obj_areas: dict[str, float],
    body_h: float,
    zoom_ratio: float,
    rng: np.random.Generator,
    preferred_pose_id: str | None = None,
    title_hint: str = "",
) -> tuple[list[float], int]:
    """Scale-strict 100-pose specialist router covering Noel, Ao Dai Tet, Night Bokeh & Beach."""
    specialist_ids: list[str] = []
    low_hint = title_hint.lower()
    is_xmas_hint = any(k in low_hint for k in ("christmas", "xmas", "noel", "pine"))
    has_chair = refs16[10] > 0.5 or strong_objs.get("chair", 0.0) >= 0.30

    def _add(pid: str, allow_cross_scale: bool = False) -> None:
        idx = pose_id_to_idx.get(pid)
        if idx is None or pid in specialist_ids:
            return
        p = taxonomy.poses[idx]
        if p["category"] != subject_group:
            return
        if not allow_cross_scale and p["shot_scale"] != shot_scale:
            return
        specialist_ids.append(pid)

    # 1. Festive Holiday Noel & Tet (`festive_holiday_tet`)
    if scene_class == "festive_holiday_tet":
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                if has_chair:
                    _add("her_aodai_wooden_chair_tea")
                    _add("her_aodai_blossom_branch")
                elif is_xmas_hint:
                    _add("her_xmas_tree_glow_stand")
                    _add("her_aodai_blossom_branch")
                    _add("her_floral_branch_gentle_touch")
                else:
                    _add("her_aodai_blossom_branch")
                    _add("her_aodai_graceful_walk")
                    _add("her_xmas_tree_glow_stand")
            elif shot_scale == "HALF_BODY":
                _add("her_holiday_cafe_warm_cup")
                _add("her_cafe_hold_cup")
                _add("her_bouquet_sun_shield_smile")
            else:
                _add("her_portrait_side_glow")
                _add("her_holiday_cafe_warm_cup", allow_cross_scale=True)
        elif subject_group == "HIM":
            if shot_scale == "FULL_BODY":
                _add("him_tet_courtyard_stand")
                _add("him_doorway_frame_lean")
            elif shot_scale == "HALF_BODY":
                _add("him_cafe_hold_cup")
                _add("him_tet_courtyard_stand", allow_cross_scale=True)
            else:
                _add("him_portrait_three_quarter")
        elif subject_group == "DUO":
            if shot_scale == "FULL_BODY":
                if is_xmas_hint:
                    _add("duo_xmas_lights_close")
                    _add("duo_tet_aodai_stroll")
                else:
                    _add("duo_tet_aodai_stroll")
                    _add("duo_xmas_lights_close")
                    _add("duo_holding_hands")
            elif shot_scale == "HALF_BODY":
                _add("duo_halfbody_embrace")
            else:
                _add("duo_portrait_cheek")
        elif subject_group == "CREW":
            if shot_scale == "FULL_BODY":
                _add("crew_tet_family_reunion")
                _add("crew_three_standing")
            else:
                _add("crew_holiday_party_toast")
                _add("crew_table_toast")

    # 2. Night City / Fairy Lights (`night_city`)
    elif scene_class == "night_city":
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                _add("her_xmas_tree_glow_stand")
                _add("her_street_bag_ootd")
                _add("her_look_back")
            elif shot_scale == "HALF_BODY":
                _add("her_holiday_cafe_warm_cup")
                _add("her_cafe_chin_rest")
        elif subject_group == "DUO" and shot_scale == "FULL_BODY":
            _add("duo_xmas_lights_close")
            _add("duo_walking_look_each")
        elif subject_group == "CREW" and shot_scale == "HALF_BODY":
            _add("crew_holiday_party_toast")
            _add("crew_table_toast")

    # 3. Waterfront & Tropical/Sunset Beach (`waterfront_beach`)
    elif scene_class == "waterfront_beach":
        if subject_group == "HER" and shot_scale == "FULL_BODY":
            if refs16[5] > 0.5:
                _add("her_railing_sea_breeze")
                _add("her_beach_wave_walk_back")
                _add("her_beach_hat_breeze")
            else:
                _add("her_beach_wave_walk_back")
                _add("her_beach_hat_breeze")
                _add("her_railing_sea_breeze")
        elif subject_group == "DUO" and shot_scale == "FULL_BODY":
            _add("duo_beach_sunset_stroll")
            _add("duo_holding_hands")
            _add("duo_pov_follow_me")

    if specialist_ids:
        multi_hot = [0.0] * len(POSE_CLASSES)
        for pid in specialist_ids[:3]:
            multi_hot[pose_id_to_idx[pid]] = 1.0
        primary_idx = pose_id_to_idx[specialist_ids[0]]
    else:
        multi_hot, primary_idx = compute_v18_pose_targets(
            taxonomy=taxonomy,
            pose_id_to_idx=pose_id_to_idx,
            scene_class=scene_class,
            subject_group=subject_group,
            shot_scale=shot_scale,
            refs16=refs16,
            strong_objs=strong_objs,
            obj_areas=obj_areas,
            body_h=body_h,
            zoom_ratio=zoom_ratio,
            rng=rng,
            preferred_pose_id=None,
        )
        if len(multi_hot) < len(POSE_CLASSES):
            multi_hot = list(multi_hot) + [0.0] * (len(POSE_CLASSES) - len(multi_hot))

    if preferred_pose_id is not None and preferred_pose_id in pose_id_to_idx:
        pidx = pose_id_to_idx[preferred_pose_id]
        if taxonomy.poses[pidx]["category"] == subject_group:
            if sum(multi_hot) >= 3.0 and not specialist_ids:
                for filler in GENERIC_FILLER_POSES:
                    f_idx = pose_id_to_idx.get(filler)
                    if f_idx is not None and f_idx != pidx and multi_hot[f_idx] > 0.5 and sum(multi_hot) > 1.5:
                        multi_hot[f_idx] = 0.0
            multi_hot[pidx] = 1.0
            primary_idx = pidx

    return multi_hot, primary_idx


def _infer_v19_cc_rulers(bgr224: np.ndarray, scene_class: str, title_blob: str) -> tuple[list[float], list[float], float]:
    refs16 = [0.0] * len(REF_ANCHOR_CLASSES)
    low = title_blob.lower()
    if scene_class == "festive_holiday_tet" or any(
        k in low for k in ("tree", "blossom", "kumquat", "peach", "apricot", "plant", "pot", "flower")
    ):
        refs16[15] = 1.0  # potted_plant_planter / festive display tree
    if any(k in low for k in ("door", "gate", "temple", "pagoda", "shop")):
        refs16[2] = 1.0  # doorway_entrance
    if any(k in low for k in ("lamp", "lantern", "street light")):
        refs16[1] = 1.0  # street_lamp_post
    if any(k in low for k in ("chair", "bench", "tea")):
        refs16[10] = 1.0  # standard_chair_bench
    if any(k in low for k in ("table", "cafe")):
        refs16[12] = 1.0  # cafe_work_table
    if any(k in low for k in ("railing", "pier", "promenade")):
        refs16[5] = 1.0  # balcony_railing_ledge

    gray = cv2.cvtColor(bgr224, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    row_means = gray.mean(axis=1)
    grad_y = np.abs(row_means[4:] - row_means[:-4])
    band_start, band_end = int(224 * 0.22), int(224 * 0.56)
    peak_row = band_start + int(np.argmax(grad_y[band_start:band_end]))
    y_hor_raw = float(np.clip(peak_row / 224.0, 0.26, 0.54))
    y_hor_enc = round(float(np.clip(y_hor_raw + 0.15, 0.05, 0.95)), 5)

    has_mref = 1.0 if sum(refs16) > 0.5 else 0.0
    obs_h = 0.42 if scene_class == "festive_holiday_tet" else 0.25
    geom6 = [0.50, 0.88, obs_h, 0.54, y_hor_enc, 0.25]
    return refs16, geom6, has_mref


def _synthesize_cc_views(
    cc_records: list[dict[str, Any]],
    split_name: str,
    source_dataset_tag: str,
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    poses_by_idx: dict[int, dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    out_dir = data_dir / "samples" / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    view_specs_by_scene: dict[str, tuple[tuple[str, str, float], ...]] = {
        "festive_holiday_tet": (
            ("HER", "FULL_BODY", 1.0),
            ("HER", "HALF_BODY", 1.35),
            ("DUO", "FULL_BODY", 1.0),
            ("CREW", "FULL_BODY", 0.96),
            ("HIM", "FULL_BODY", 1.0),
        ),
        "night_city": (
            ("HER", "FULL_BODY", 1.0),
            ("DUO", "FULL_BODY", 1.0),
            ("HER", "HALF_BODY", 1.35),
            ("CREW", "HALF_BODY", 1.15),
        ),
        "waterfront_beach": (
            ("HER", "FULL_BODY", 1.0),
            ("DUO", "FULL_BODY", 1.0),
            ("HER", "HALF_BODY", 1.35),
        ),
        "mountain_scenic_view": (
            ("HER", "FULL_BODY", 1.0),
            ("HER", "HALF_BODY", 1.35),
            ("DUO", "FULL_BODY", 1.0),
            ("HIM", "FULL_BODY", 0.92),
        ),
        "garden_flowers": (
            ("HER", "FULL_BODY", 1.0),
            ("HER", "HALF_BODY", 1.38),
            ("HER", "PORTRAIT_CLOSEUP", 1.70),
        ),
        "cafe_table": (
            ("HER", "FULL_BODY", 1.0),
            ("HER", "HALF_BODY", 1.36),
            ("DUO", "FULL_BODY", 1.0),
        ),
        "railing_balcony": (
            ("HER", "FULL_BODY", 1.0),
            ("HER", "HALF_BODY", 1.35),
            ("DUO", "FULL_BODY", 1.0),
        ),
        "indoor_window": (
            ("HER", "HALF_BODY", 1.32),
            ("HER", "FULL_BODY", 1.0),
            ("HER", "PORTRAIT_CLOSEUP", 1.68),
        ),
    }

    for rec_idx, cc in enumerate(cc_records):
        sid = str(cc["source_image_id"])
        sc = str(cc["scene_class"])
        bgr = cv2.imread(str(data_dir / str(cc["image_rel_path"])))
        if bgr is None:
            continue
        title_blob = f"{cc.get('title', '')} {' '.join(cc.get('categories', []))} {cc.get('query', '')}"
        refs16, base_geom6, has_mref = _infer_v19_cc_rulers(bgr, sc, title_blob)
        specs = view_specs_by_scene.get(sc, (("HER", "FULL_BODY", 1.0), ("HER", "HALF_BODY", 1.35)))
        active_specs = specs if split_name == "train" else specs[:2]

        for v_i, (grp, scl, nom_zoom) in enumerate(active_specs):
            view_bgr = bgr.copy()
            if scl == "HALF_BODY":
                z = float(nom_zoom * rng.uniform(0.95, 1.08))
                view_bgr = optical_center_crop_224(view_bgr, min(1.32, z))
                bh = float(rng.uniform(0.54, 0.72))
                foot_y = 0.982
            elif scl == "PORTRAIT_CLOSEUP":
                z = float(nom_zoom * rng.uniform(0.96, 1.08))
                view_bgr = optical_center_crop_224(view_bgr, min(1.52, z))
                bh = float(rng.uniform(0.64, 0.80))
                foot_y = 0.985
            else:
                is_far_vista = (
                    sc in {"mountain_scenic_view", "railing_balcony", "waterfront_beach"}
                    and ((rec_idx + v_i) % 2 == 0)
                )
                z = float(rng.uniform(0.90, 1.08))
                bh = float(rng.uniform(0.26, 0.38) if is_far_vista else rng.uniform(0.46, 0.62))
                foot_y = float(rng.uniform(0.83, 0.93) if is_far_vista else rng.uniform(0.88, 0.95))

            base_cx = 0.50 if grp == "CREW" else (0.36 if ((rec_idx + v_i) % 2 == 0) else 0.64)
            pleasing_cx, harmony_score, harmony_reason = compute_pinterest_pleasing_anchor_224(
                bgr224=view_bgr,
                scene_class=sc,
                base_cx=base_cx,
                foot_y=foot_y,
                body_h=bh,
            )
            if grp == "CREW":
                # Keep 4-person family/friend groups safely centered with anti-distortion edge margin
                pleasing_cx = float(np.clip(0.5 * pleasing_cx + 0.25, 0.44, 0.56))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.18, 0.82))
            cx_c, cy_c, bh_c = clamp_anchor_target((pleasing_cx, cy, bh))

            sample_id = f"{sid}_{split_name}_{v_i:02d}"
            rel_out = f"samples/{split_name}/{sample_id}.jpg"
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
            pitch_deg = float(rng.uniform(-4.5, 4.5))
            roll_deg = float(rng.uniform(-3.0, 3.0))
            grp_code = int(taxonomy.subject_groups[grp])
            shot_hint = float(taxonomy.shot_scales[scl]["hint_code"])

            geom6 = list(base_geom6)
            geom6[0] = round(cx_c, 5)
            geom6[1] = round(foot_y, 5)
            geom6[3] = round(bh_c, 5)
            dist_m = float(np.clip((1.04 * 1.66 * max(0.55, z)) / max(0.14, bh_c), 1.0, 12.0))
            geom6[5] = round(float(np.clip((dist_m - 1.0) / 11.0, 0.01, 0.99)), 5)

            aff_idx = (
                7
                if sc in {"garden_flowers", "festive_holiday_tet"}
                else (2 if refs16[10] > 0.5 else 0)
            )
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_image_id": sid,
                    "source_dataset": source_dataset_tag,
                    "is_vietnam_verified": "vietnam" in title_blob.lower()
                    or any(
                        vn_kw in title_blob.lower()
                        for vn_kw in (
                            "tet",
                            "hoi an",
                            "hanoi",
                            "saigon",
                            "phu quoc",
                            "da nang",
                            "nha trang",
                            "mui ne",
                            "da lat",
                            "sapa",
                        )
                    ),
                    "is_real_human_gt": False,
                    "split": "test" if split_name.startswith("test") else split_name,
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
                    "foot_y_target": round(float(np.clip(cy_c + 0.5 * bh_c, 0.52, 0.985)), 5),
                    "body_h_target": round(bh_c, 5),
                    "affordance_index": aff_idx,
                    "contact_xy_target": [round(cx_c, 5), round(foot_y, 5)],
                    "ref_anchor_multi_hot": refs16,
                    "metric_ref_target": geom6,
                    "has_metric_ref": has_mref,
                    "harmony_score_target": harmony_score,
                    "harmony_reason": harmony_reason,
                }
            )
    return rows


def _read_raw_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _split_cc_by_scene(
    cc_photos: list[dict[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in cc_photos:
        by_sc[str(item["scene_class"])].append(item)
    tr, va, te = [], [], []
    for sc_key in sorted(by_sc.keys()):
        items = list(by_sc[sc_key])
        perm = rng.permutation(len(items))
        shuffled = [items[int(i)] for i in perm]
        n_total = len(shuffled)
        n_test = max(2, int(round(n_total * 0.15))) if n_total >= 8 else max(1, n_total // 5)
        n_val = max(2, int(round(n_total * 0.15))) if n_total >= 8 else max(1, n_total // 5)
        te.extend(shuffled[:n_test])
        va.extend(shuffled[n_test : n_test + n_val])
        tr.extend(shuffled[n_test + n_val :])
    return tr, va, te


def build_v19_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_pose_train_samples: int = 880,
    seed: int = 202619,
) -> dict[str, Any]:
    """Build zero-leakage v19 dataset (22 scenes, 100 poses) with real CC Noel, Tet, Night & Beach photos."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.scene_to_index) == 22, f"Expected 22 scenes, got {len(taxonomy.scene_to_index)}"
    assert len(taxonomy.poses) == 100, f"Expected 100 poses, got {len(taxonomy.poses)}"
    pose_id_to_idx = {str(p["id"]): int(p["index"]) for p in taxonomy.poses}
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    train_base = _read_raw_jsonl(manifests_dir / "train_v12_backup.jsonl")
    val_base = _read_raw_jsonl(manifests_dir / "val_v12_backup.jsonl")
    test_base = _read_raw_jsonl(manifests_dir / "test_v12_backup.jsonl")
    assert_no_group_leakage(train_base, val_base, test_base)

    raw_records = _read_raw_jsonl(data_dir / "raw_index.jsonl")
    teacher_cache = json.loads((data_dir / "v10_vision_teacher_cache.json").read_text(encoding="utf-8"))
    raw_by_sid: dict[str, dict[str, Any]] = {}
    teacher_by_sid: dict[str, dict[str, Any]] = {}
    existing_dhashes: list[int] = []
    existing_pageids: set[int] = set()
    existing_sha1s: set[str] = set()
    for raw_r, t_m in zip(raw_records, teacher_cache):
        sid = str(raw_r["source_image_id"])
        if sid not in raw_by_sid:
            raw_by_sid[sid] = raw_r
            teacher_by_sid[sid] = t_m
            dh_hex = str(raw_r.get("dhash_hex", "")).strip()
            if dh_hex:
                try:
                    existing_dhashes.append(int(dh_hex, 16))
                except ValueError:
                    pass
            if raw_r.get("sha1"):
                existing_sha1s.add(str(raw_r["sha1"]))

    # 1. Load cached v18 scenic CC photos with exact v18 deterministic group split (seed=202618)
    cc_v18_photos = fetch_v18_pinterest_scenic_commons(
        data_dir=data_dir,
        existing_dhashes=existing_dhashes,
        seed=202618,
    )
    for r18 in cc_v18_photos:
        if r18.get("dhash_hex"):
            existing_dhashes.append(int(str(r18["dhash_hex"]), 16))
        if r18.get("commons_pageid"):
            existing_pageids.add(int(r18["commons_pageid"]))
        if r18.get("sha1"):
            existing_sha1s.add(str(r18["sha1"]))

    v18_tr_srcs, v18_va_srcs, v18_te_srcs = _split_cc_by_scene(cc_v18_photos, seed=202618)

    # 2. Fetch ~210 brand-new v19 CC photos (Noel, Tet, Night Bokeh & Beach) strictly disjoint from raw + v18!
    cc_v19_photos = fetch_v19_holiday_beach_commons(
        data_dir=data_dir,
        existing_dhashes=existing_dhashes,
        existing_pageids=existing_pageids,
        existing_sha1s=existing_sha1s,
    )
    v19_tr_srcs, v19_va_srcs, v19_te_srcs = _split_cc_by_scene(cc_v19_photos, seed=seed)

    rng = np.random.default_rng(seed)

    cc_v18_train_rows = _synthesize_cc_views(
        v18_tr_srcs, "train", "v18_wikimedia_scenic", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )
    cc_v18_val_rows = _synthesize_cc_views(
        v18_va_srcs, "val", "v18_wikimedia_scenic", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )
    cc_v18_test_rows = _synthesize_cc_views(
        v18_te_srcs, "test_v18_scenic", "v18_wikimedia_scenic", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )

    cc_v19_train_rows = _synthesize_cc_views(
        v19_tr_srcs, "train", "v19_wikimedia_holiday_beach", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )
    cc_v19_val_rows = _synthesize_cc_views(
        v19_va_srcs, "val", "v19_wikimedia_holiday_beach", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )
    cc_v19_test_rows = _synthesize_cc_views(
        v19_te_srcs, "test_v19_holiday_beach", "v19_wikimedia_holiday_beach", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )

    def _extract_objs_and_areas(t_m: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
        strong_objs: dict[str, float] = {}
        obj_areas: dict[str, float] = {}
        for o in t_m.get("objects", []):
            cat = str(o.get("category", ""))
            sc_val = float(o.get("score", 0.0))
            bx = o.get("box_norm") or [0, 0, 0, 0]
            ar = max(0.0, float(bx[2]) - float(bx[0])) * max(0.0, float(bx[3]) - float(bx[1]))
            if sc_val > strong_objs.get(cat, 0.0):
                strong_objs[cat] = sc_val
            if sc_val >= 0.32 and ar > obj_areas.get(cat, 0.0):
                obj_areas[cat] = ar
        return strong_objs, obj_areas

    def _upgrade_base_split(rows_in: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        upgraded: list[dict[str, Any]] = []
        for rec in rows_in:
            r = dict(rec)
            repair_empty_scene_v10_zoom_clip_target(r)
            sid = str(r["source_image_id"])
            raw_r = raw_by_sid.get(sid, {})
            t_meta = teacher_by_sid.get(sid, {})
            img_p = data_dir / str(r["image_rel_path"])
            bgr224 = cv2.imread(str(img_p)) if img_p.is_file() else None

            new_sc = infer_v19_scene_class(r, raw_r, t_meta, bgr224)
            strong_objs, obj_areas = _extract_objs_and_areas(t_meta)
            max_scooter_area = max(obj_areas.get("motorcycle", 0.0), obj_areas.get("bicycle", 0.0))
            if (
                new_sc in {"wall_facade", "street_walkway"}
                and max_scooter_area >= 0.024
                and max(strong_objs.get("motorcycle", 0.0), strong_objs.get("bicycle", 0.0)) >= 0.42
                and not r.get("is_real_human_gt")
                and int(t_meta.get("person_count", 0)) == 0
            ):
                new_sc = "vehicle_motorbike_side"

            r["scene_class"] = new_sc
            r["scene_index"] = int(taxonomy.scene_to_index[new_sc])

            ruler_sc = (
                "park_foliage"
                if new_sc == "mountain_scenic_view"
                else ("garden_flowers" if new_sc == "festive_holiday_tet" else new_sc)
            )
            refs16, geom6, has_mref = upgrade_16class_metric_rulers(
                rec=r,
                t_m=t_meta,
                scene_class=ruler_sc,
                subject_group=str(r["subject_group"]),
            )
            r["ref_anchor_multi_hot"] = refs16
            r["metric_ref_target"] = geom6
            r["has_metric_ref"] = has_mref

            bh_cur = float(r["camera_reg_target"][5])
            zoom_cur = float(r.get("applied_zoom_ratio", 1.0))

            r["filter_index"] = assign_v19_filter_index(bgr224, new_sc, str(r["shot_scale"]), rng)
            pose_mh, prim_idx = compute_v19_pose_targets(
                taxonomy=taxonomy,
                pose_id_to_idx=pose_id_to_idx,
                scene_class=new_sc,
                subject_group=str(r["subject_group"]),
                shot_scale=str(r["shot_scale"]),
                refs16=refs16,
                strong_objs=strong_objs,
                obj_areas=obj_areas,
                body_h=bh_cur,
                zoom_ratio=zoom_cur,
                rng=rng,
            )
            r["pose_multi_hot"] = pose_mh
            r["primary_pose_index"] = prim_idx

            if not r.get("is_real_human_gt"):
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
                pitch_deg = float(r.get("applied_pitch_deg", 0.0))
                roll_deg = float(r.get("applied_roll_deg", 0.0))
                reg_t = list(r["camera_reg_target"])
                reg_t[0] = round(float(ideal_pitch - pitch_deg), 4)
                reg_t[1] = round(float(-roll_deg), 4)
                reg_t[2] = round(float(math.log2(ideal_zoom / max(0.25, zoom_cur))), 4)
                r["camera_reg_target"] = reg_t

            upgraded.append(r)
        LOGGER.info("Upgraded %s base split (%d rows) to v19 22-scene / 100-pose targets", split_name, len(upgraded))
        return upgraded

    train_rows = _upgrade_base_split(train_base, "train") + cc_v18_train_rows + cc_v19_train_rows
    val_rows_core = _upgrade_base_split(val_base, "val")
    val_rows = val_rows_core + cc_v18_val_rows + cc_v19_val_rows
    test_rows = _upgrade_base_split(test_base, "test")

    # === Balanced 100-Pose & 22-Scene Training Synthesis STRICTLY inside `train` ===
    train_out_dir = data_dir / "samples" / "train"
    train_out_dir.mkdir(parents=True, exist_ok=True)

    by_scene_train: dict[str, list[dict[str, Any]]] = defaultdict(list)
    car_pool, scooter_pool, bike_pool = [], [], []
    chair_table_pool, low_stool_pool, plant_pool = [], [], []
    festive_pool, night_pool, beach_pool = [], [], []
    mountain_pool, floral_pool, cafe_window_pool = [], [], []
    stairs_pool, tree_pole_pool, doorway_pool, mirror_pool, glass_pool = [], [], [], [], []
    far_real_human_pool = []

    for r in train_rows:
        sc = str(r["scene_class"])
        by_scene_train[sc].append(r)
        refs16 = list(r["ref_anchor_multi_hot"])
        sid = str(r["source_image_id"])
        objs, areas = _extract_objs_and_areas(teacher_by_sid.get(sid, {}))
        bh_val = float(r["camera_reg_target"][5])
        ds_tag = str(r.get("source_dataset", ""))

        if r.get("is_real_human_gt") and bh_val <= 0.36 and str(r["shot_scale"]) == "FULL_BODY":
            far_real_human_pool.append(r)
        if sc == "festive_holiday_tet":
            festive_pool.append(r)
            if ds_tag == "v19_wikimedia_holiday_beach":
                festive_pool.append(r)
        if sc == "night_city":
            night_pool.append(r)
            if ds_tag == "v19_wikimedia_holiday_beach":
                night_pool.append(r)
        if sc == "waterfront_beach":
            beach_pool.append(r)
            if ds_tag == "v19_wikimedia_holiday_beach":
                beach_pool.append(r)
        if sc == "mountain_scenic_view":
            mountain_pool.append(r)
        if sc == "garden_flowers":
            floral_pool.append(r)
        if sc == "indoor_window":
            cafe_window_pool.append(r)
        if sc == "mirror_elevator_indoor":
            mirror_pool.append(r)
        elif sc in {"indoor_window", "corridor_arch"} and not (set(objs) & {"car", "motorcycle", "bicycle"}):
            glass_pool.append(r)
        if refs16[9] > 0.5 and (sc == "vehicle_motorbike_side" or areas.get("car", 0.0) >= 0.08):
            car_pool.append(r)
        if refs16[7] > 0.5 or objs.get("motorcycle", 0.0) >= 0.36:
            scooter_pool.append(r)
        if refs16[8] > 0.5 or objs.get("bicycle", 0.0) >= 0.32:
            bike_pool.append(r)
        if refs16[10] > 0.5 or objs.get("chair", 0.0) >= 0.28:
            chair_table_pool.append(r)
        if refs16[11] > 0.5:
            low_stool_pool.append(r)
        if refs16[15] > 0.5:
            plant_pool.append(r)
        if sc == "stairs_steps" or refs16[4] > 0.5:
            stairs_pool.append(r)
        if sc == "tree_pole_pillar" or refs16[0] > 0.5 or refs16[1] > 0.5:
            tree_pole_pool.append(r)
        if sc == "doorway_shopfront":
            doorway_pool.append(r)

    synth_counter = 0

    def _clone_v19_sample(
        base_rec: dict[str, Any],
        target_scene: str,
        target_group: str,
        target_scale: str,
        preferred_pose_id: str | None = None,
        render_mirror_frame: bool = False,
        force_far_step_back: bool = False,
        apply_harmony_anchor: bool = False,
    ) -> dict[str, Any] | None:
        nonlocal synth_counter
        src_img_path = data_dir / str(base_rec["image_rel_path"])
        bgr = cv2.imread(str(src_img_path))
        if bgr is None:
            return None

        aug = bgr.copy()
        if render_mirror_frame:
            aug = synthesize_natural_mirror_frame_224(aug, rng)

        base_zoom = max(0.60, float(base_rec.get("applied_zoom_ratio", 1.0)))
        old_reg = list(base_rec["camera_reg_target"])
        cx, cy, bh = float(old_reg[3]), float(old_reg[4]), float(old_reg[5])
        foot_y = float(base_rec.get("foot_y_target", min(0.98, cy + 0.5 * bh)))
        contact_xy = list(base_rec.get("contact_xy_target", [cx, foot_y]))
        ref_t = list(base_rec.get("metric_ref_target", [cx, foot_y, 0.25, bh, 0.55, 0.30]))
        preserve_real_gt = False

        if force_far_step_back and target_scale == "FULL_BODY":
            scale_out = (
                float(np.clip(rng.uniform(0.20, 0.32) / max(0.35, bh), 0.66, 0.86))
                if bh > 0.34
                else float(rng.uniform(0.84, 0.98))
            )
            aug = optical_step_back_224(aug, scale_out)
            zoom = max(0.55, base_zoom * scale_out)
            nh = max(64, min(224, int(round(224 * scale_out))))
            pad_top_norm = max(0.0, float(int(round((224 - nh) * 0.62))) / 224.0)
            bh = float(np.clip(bh * scale_out, 0.16, 0.35))
            foot_y = float(np.clip(pad_top_norm + foot_y * scale_out, 0.58, 0.94))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.22, 0.82))
            cx = float(np.clip(0.5 + (cx - 0.5) * scale_out, 0.22, 0.78))
            contact_xy = [
                float(np.clip(0.5 + (float(contact_xy[0]) - 0.5) * scale_out, 0.12, 0.88)),
                float(np.clip(pad_top_norm + float(contact_xy[1]) * scale_out, 0.20, 0.95)),
            ]
            preserve_real_gt = bool(base_rec.get("is_real_human_gt"))
        elif target_scale == "HALF_BODY":
            rel_z = float(rng.uniform(1.18, 1.48))
            aug = optical_center_crop_224(aug, min(1.36, rel_z))
            zoom = max(1.12, base_zoom * rel_z)
            bh = float(rng.uniform(0.54, 0.74))
            foot_y = 0.982
            cy = float(np.clip(foot_y - 0.5 * bh, 0.24, 0.76))
        elif target_scale == "PORTRAIT_CLOSEUP":
            rel_z = float(rng.uniform(1.48, 1.85))
            aug = optical_center_crop_224(aug, min(1.56, rel_z))
            zoom = max(1.60, base_zoom * rel_z)
            bh = float(rng.uniform(0.64, 0.82))
            foot_y = 0.985
            cy = float(np.clip(foot_y - 0.5 * bh, 0.24, 0.76))
        else:
            zoom = float(np.clip(base_zoom * rng.uniform(0.92, 1.08), 0.75, 1.25))
            if bh > 0.78 or bh < 0.20:
                bh = float(rng.uniform(0.42, 0.64))
            foot_y = float(np.clip(foot_y, 0.76, 0.95))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.22, 0.78))

        if rng.random() < 0.5:
            aug = cv2.flip(aug, 1)
            cx = 1.0 - cx
            contact_xy[0] = 1.0 - float(contact_xy[0])
            ref_t[0] = 1.0 - float(ref_t[0])

        if apply_harmony_anchor:
            base_pref = 0.50 if target_group == "CREW" else (0.35 if (synth_counter % 2 == 0) else 0.65)
            cx, _, _ = compute_pinterest_pleasing_anchor_224(
                bgr224=aug,
                scene_class=target_scene,
                base_cx=base_pref,
                foot_y=foot_y,
                body_h=bh,
            )
            if target_group == "CREW":
                cx = float(np.clip(0.5 * cx + 0.25, 0.44, 0.56))

        cx_c, cy_c, bh_c = clamp_anchor_target((cx, cy, bh))
        refs16 = list(base_rec["ref_anchor_multi_hot"])
        sid = str(base_rec["source_image_id"])
        objs, areas = _extract_objs_and_areas(teacher_by_sid.get(sid, {}))

        pose_mh, prim_idx = compute_v19_pose_targets(
            taxonomy=taxonomy,
            pose_id_to_idx=pose_id_to_idx,
            scene_class=target_scene,
            subject_group=target_group,
            shot_scale=target_scale,
            refs16=refs16,
            strong_objs=objs,
            obj_areas=areas,
            body_h=bh_c,
            zoom_ratio=zoom,
            rng=rng,
            preferred_pose_id=preferred_pose_id,
        )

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

        synth_counter += 1
        sample_id = f"{sid}_v19_{synth_counter:05d}"
        rel_out = f"samples/train/{sample_id}.jpg"
        cv2.imwrite(
            str(data_dir / rel_out),
            aug,
            [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
        )

        ref_t[0] = round(float(np.clip(ref_t[0], 0.05, 0.95)), 5)
        ref_t[1] = round(float(np.clip(foot_y, 0.48, 0.98)), 5)
        ref_t[3] = round(bh_c, 5)

        out_row = dict(base_rec)
        out_row.update(
            {
                "sample_id": sample_id,
                "is_v19_synth": True,
                "is_real_human_gt": preserve_real_gt,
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
                "foot_y_target": round(float(np.clip(cy_c + 0.5 * bh_c, 0.52, 0.985)), 5),
                "body_h_target": round(bh_c, 5),
                "contact_xy_target": [
                    round(float(np.clip(contact_xy[0], 0.05, 0.95)), 5),
                    round(float(np.clip(contact_xy[1], 0.15, 0.98)), 5),
                ],
                "metric_ref_target": [round(float(v), 5) for v in ref_t],
            }
        )
        return out_row

    added_rows: list[dict[str, Any]] = []

    # Step A: Reinforce FAR real-human depth calibration (`2,200` FAR clones)
    if far_real_human_pool:
        for _ in range(2200):
            base_r = far_real_human_pool[int(rng.integers(0, len(far_real_human_pool)))]
            cloned = _clone_v19_sample(
                base_rec=base_r,
                target_scene=str(base_r["scene_class"]),
                target_group=str(base_r["subject_group"]),
                target_scale="FULL_BODY",
                force_far_step_back=True,
            )
            if cloned is not None:
                added_rows.append(cloned)

    # Step B: Ensure every single one of the 22 scenes has >= 1,350 train rows
    scene_counts = Counter(str(r["scene_class"]) for r in (train_rows + added_rows))
    for sc_name in SCENE_CLASSES:
        need_sc = max(0, 1350 - scene_counts[sc_name])
        pool = by_scene_train.get(sc_name, [])
        if not pool or need_sc == 0:
            continue
        for k in range(need_sc):
            base_r = pool[int(rng.integers(0, len(pool)))]
            grp = ("HER", "DUO", "HIM", "CREW")[k % 4]
            scl = "HALF_BODY" if (k % 3 == 1) else "FULL_BODY"
            cloned = _clone_v19_sample(
                base_rec=base_r,
                target_scene=sc_name,
                target_group=grp,
                target_scale=scl,
                render_mirror_frame=(sc_name == "mirror_elevator_indoor" and rng.random() < 0.25),
                apply_harmony_anchor=(sc_name in {"festive_holiday_tet", "mountain_scenic_view", "waterfront_beach"}),
            )
            if cloned is not None:
                added_rows.append(cloned)

    # Step C: Ensure all 100 poses have >= 880 positives (`>= 1,150` for v18 & v19 specialist poses!)
    pose_counts = np.zeros(len(POSE_CLASSES), dtype=np.int64)
    for r in train_rows + added_rows:
        pose_counts += (np.asarray(r["pose_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)

    dedicated_pool_by_pose: dict[str, tuple[list[dict[str, Any]], str]] = {
        # 12 New v19 Noel, Ao Dai Tet, Family & Beach poses (`88..99`)
        "her_xmas_tree_glow_stand": (festive_pool + night_pool[:80], "festive_holiday_tet"),
        "her_holiday_cafe_warm_cup": (festive_pool + chair_table_pool[:80], "festive_holiday_tet"),
        "duo_xmas_lights_close": (festive_pool + night_pool, "festive_holiday_tet"),
        "crew_holiday_party_toast": (festive_pool + night_pool, "festive_holiday_tet"),
        "her_aodai_blossom_branch": (festive_pool + floral_pool, "festive_holiday_tet"),
        "her_aodai_graceful_walk": (festive_pool + doorway_pool[:80], "festive_holiday_tet"),
        "her_aodai_wooden_chair_tea": (festive_pool + chair_table_pool, "festive_holiday_tet"),
        "him_tet_courtyard_stand": (festive_pool + doorway_pool, "festive_holiday_tet"),
        "duo_tet_aodai_stroll": (festive_pool + floral_pool[:60], "festive_holiday_tet"),
        "crew_tet_family_reunion": (festive_pool + by_scene_train["open_plaza"][:80], "festive_holiday_tet"),
        "her_beach_wave_walk_back": (beach_pool, "waterfront_beach"),
        "duo_beach_sunset_stroll": (beach_pool, "waterfront_beach"),
        # 8 v18 Pinterest scenic/floral/cafe poses (`80..87`)
        "her_cafe_terrace_mountain_gaze": (mountain_pool, "mountain_scenic_view"),
        "her_mountain_railing_back_look": (mountain_pool, "mountain_scenic_view"),
        "her_cafe_garden_chair_chill": (chair_table_pool, "cafe_table"),
        "her_cafe_window_cup_daydream": (cafe_window_pool, "indoor_window"),
        "her_floral_branch_gentle_touch": (floral_pool, "garden_flowers"),
        "her_bouquet_sun_shield_smile": (floral_pool, "garden_flowers"),
        "her_hillside_meadow_dress_breeze": (mountain_pool, "mountain_scenic_view"),
        "duo_mountain_cafe_balcony_chill": (mountain_pool, "mountain_scenic_view"),
        # Core v14-v17 specialist poses
        "her_car_hood_casual_lean": (car_pool, "vehicle_motorbike_side"),
        "her_car_window_portrait": (car_pool, "vehicle_motorbike_side"),
        "him_car_hood_casual_lean": (car_pool, "vehicle_motorbike_side"),
        "him_car_window_portrait": (car_pool, "vehicle_motorbike_side"),
        "duo_car_side_lean": (car_pool, "vehicle_motorbike_side"),
        "her_bicycle_basket_stand": (bike_pool, "vehicle_motorbike_side"),
        "her_scooter_side_stand_far": (scooter_pool, "vehicle_motorbike_side"),
        "him_scooter_lean_casual": (scooter_pool, "vehicle_motorbike_side"),
        "her_sidewalk_stool_coffee": (low_stool_pool or chair_table_pool, "cafe_table"),
        "him_sidewalk_stool_coffee": (low_stool_pool or chair_table_pool, "cafe_table"),
        "duo_sidewalk_stool_chat": (low_stool_pool or chair_table_pool, "cafe_table"),
        "her_stairs_walk_up_back": (stairs_pool, "stairs_steps"),
        "her_stairs_sit_knees": (stairs_pool, "stairs_steps"),
        "him_stairs_elbow_knee": (stairs_pool, "stairs_steps"),
        "crew_stairs_sit_tier": (stairs_pool, "stairs_steps"),
        "her_tree_trunk_peek": (tree_pole_pool, "tree_pole_pillar"),
        "her_tree_pole_lean": (tree_pole_pool, "tree_pole_pillar"),
        "him_tree_pole_lean": (tree_pole_pool, "tree_pole_pillar"),
        "her_doorway_peek_lean": (doorway_pool, "doorway_shopfront"),
        "him_doorway_frame_lean": (doorway_pool, "doorway_shopfront"),
        "her_mirror_phone_ootd": (mirror_pool or glass_pool, "mirror_elevator_indoor"),
        "him_mirror_casual_fit": (mirror_pool or glass_pool, "mirror_elevator_indoor"),
        "duo_mirror_ootd_selfie": (mirror_pool or glass_pool, "mirror_elevator_indoor"),
        "her_mirror_standing_ootd": (mirror_pool or glass_pool, "mirror_elevator_indoor"),
        "him_mirror_standing_ootd": (mirror_pool or glass_pool, "mirror_elevator_indoor"),
        "duo_mirror_standing_ootd": (mirror_pool or glass_pool, "mirror_elevator_indoor"),
    }

    priority_poses = set(POSE_CLASSES[80:])
    for pmeta in taxonomy.poses:
        pidx = int(pmeta["index"])
        pid = str(pmeta["id"])
        target_min = 1150 if pid in priority_poses else min_pose_train_samples
        need = max(0, target_min - int(pose_counts[pidx]))
        if need == 0:
            continue
        grp = str(pmeta["category"])
        scl = str(pmeta["shot_scale"])
        compat = list(pmeta["compatible_scenes"])
        if pid in dedicated_pool_by_pose and dedicated_pool_by_pose[pid][0]:
            cand_pool, forced_sc = dedicated_pool_by_pose[pid]
        else:
            forced_sc = ""
            cand_pool = []
            for sc in compat:
                cand_pool.extend(by_scene_train.get(sc, []))
        if not cand_pool:
            continue

        for k in range(need):
            is_mirror = "mirror" in pid
            base_r = cand_pool[int(rng.integers(0, len(cand_pool)))]
            if pid in priority_poses and len(compat) > 1 and (k % 3 == 2):
                tgt_sc = str(base_r["scene_class"]) if str(base_r["scene_class"]) in compat else compat[k % len(compat)]
            else:
                tgt_sc = (
                    forced_sc
                    if forced_sc
                    else (
                        str(base_r["scene_class"])
                        if str(base_r["scene_class"]) in compat
                        else compat[int(rng.integers(0, len(compat)))]
                    )
                )
            force_far = (
                pid in {"her_scooter_side_stand_far", "him_scooter_lean_casual"}
                or (
                    pid
                    in {
                        "her_mountain_railing_back_look",
                        "her_hillside_meadow_dress_breeze",
                        "her_beach_wave_walk_back",
                        "duo_beach_sunset_stroll",
                    }
                    and k % 2 == 0
                )
                or (scl == "FULL_BODY" and k % 5 == 0 and not is_mirror)
            )
            cloned = _clone_v19_sample(
                base_rec=base_r,
                target_scene=tgt_sc,
                target_group=grp,
                target_scale=scl,
                preferred_pose_id=pid,
                render_mirror_frame=(is_mirror and str(base_r["scene_class"]) != "mirror_elevator_indoor"),
                force_far_step_back=force_far,
                apply_harmony_anchor=(pid in priority_poses),
            )
            if cloned is not None:
                added_rows.append(cloned)
                for pi, flag in enumerate(cloned["pose_multi_hot"]):
                    if flag > 0.5:
                        pose_counts[int(pi)] += 1

    final_train = train_rows + added_rows

    # Strict zero-leakage verification across ALL 5 manifests!
    assert_no_group_leakage(final_train, val_rows, test_rows)
    if cc_v18_test_rows:
        assert_no_group_leakage(final_train, val_rows, cc_v18_test_rows)
    if cc_v19_test_rows:
        assert_no_group_leakage(final_train, val_rows, cc_v19_test_rows)
        all_other_test_ids = {str(r["source_image_id"]) for r in test_rows} | {
            str(r["source_image_id"]) for r in cc_v18_test_rows
        }
        v19_test_ids = {str(r["source_image_id"]) for r in cc_v19_test_rows}
        assert not (all_other_test_ids & v19_test_ids), "Overlap between v19 test holdout and earlier test splits!"

    q_train = validate_v15_manifest_quality(final_train, "train")
    q_val = validate_v15_manifest_quality(val_rows, "val")
    q_test = validate_v15_manifest_quality(test_rows, "test")
    q_test_v18 = validate_v15_manifest_quality(cc_v18_test_rows, "test_v18_scenic") if cc_v18_test_rows else {}
    q_test_v19 = validate_v15_manifest_quality(cc_v19_test_rows, "test_v19_holiday_beach") if cc_v19_test_rows else {}

    _write_jsonl(manifests_dir / "train.jsonl", final_train)
    _write_jsonl(manifests_dir / "val.jsonl", val_rows)
    _write_jsonl(manifests_dir / "test.jsonl", test_rows)
    if cc_v18_test_rows:
        _write_jsonl(manifests_dir / "test_v18_scenic.jsonl", cc_v18_test_rows)
    if cc_v19_val_rows:
        _write_jsonl(manifests_dir / "val_v19_holiday_beach.jsonl", cc_v19_val_rows)
    if cc_v19_test_rows:
        _write_jsonl(manifests_dir / "test_v19_holiday_beach.jsonl", cc_v19_test_rows)

    _ = load_manifest(manifests_dir / "train.jsonl")
    _ = load_manifest(manifests_dir / "val.jsonl")
    _ = load_manifest(manifests_dir / "test.jsonl")
    if cc_v19_test_rows:
        _ = load_manifest(manifests_dir / "test_v19_holiday_beach.jsonl")

    train_pose_cnts = np.zeros(len(POSE_CLASSES), dtype=np.int64)
    for r in final_train:
        train_pose_cnts += (np.asarray(r["pose_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)
    train_pose_dist = {POSE_CLASSES[i]: int(train_pose_cnts[i]) for i in range(len(POSE_CLASSES))}

    eda_summary = {
        "version": "v19_holiday_tet_beach_22scenes_100poses_16rulers",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": len(REF_ANCHOR_CLASSES),
        "zero_group_leakage_verified": True,
        "wikimedia_cc_v19_crawl": {
            "unique_cc_photos_fetched": len(cc_v19_photos),
            "by_scene": dict(Counter(str(r["scene_class"]) for r in cc_v19_photos)),
            "split_unique_photos": {
                "train": len(v19_tr_srcs),
                "val": len(v19_va_srcs),
                "test_v19_holiday_beach": len(v19_te_srcs),
            },
            "split_manifest_rows": {
                "train": len(cc_v19_train_rows),
                "val": len(cc_v19_val_rows),
                "test_v19_holiday_beach": len(cc_v19_test_rows),
            },
        },
        "quality_audit": {
            "train": q_train,
            "val": q_val,
            "test": q_test,
            "test_v18_scenic": q_test_v18,
            "test_v19_holiday_beach": q_test_v19,
        },
        "counts": {
            "train_base_plus_cc": len(train_rows),
            "train_synthesized_v19": len(added_rows),
            "train_total": len(final_train),
            "val_total": len(val_rows),
            "test_longitudinal_total": len(test_rows),
            "test_v18_scenic_total": len(cc_v18_test_rows),
            "test_v19_holiday_beach_total": len(cc_v19_test_rows),
            "test_real_human_gt_untouched": sum(1 for r in test_rows if r.get("is_real_human_gt")),
        },
        "scene_distribution_train": {
            sc: sum(1 for r in final_train if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "v19_new_12_poses_train_counts": {
            pid: train_pose_dist[pid] for pid in POSE_CLASSES[88:]
        },
        "pose_coverage_train": {
            "min_pose": min(train_pose_dist.items(), key=lambda kv: kv[1]),
            "max_pose": max(train_pose_dist.items(), key=lambda kv: kv[1]),
        },
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_summary = artifacts_dir / "data_eda_v19_summary.json"
    out_summary.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v19 dataset summary to %s", out_summary)
    return eda_summary


if __name__ == "__main__":
    summary = build_v19_dataset()
    print(json.dumps(summary["wikimedia_cc_v19_crawl"], indent=2))
    print(json.dumps(summary["counts"], indent=2))
    print("v19 new 12 poses:", json.dumps(summary["v19_new_12_poses_train_counts"], indent=2))
    print("Train pose min/max:", summary["pose_coverage_train"]["min_pose"], summary["pose_coverage_train"]["max_pose"])
