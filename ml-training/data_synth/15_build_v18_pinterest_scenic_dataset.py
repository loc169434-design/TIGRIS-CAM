"""Stage 2 v18 Dataset Builder: Pinterest Female/Couple View-Cafe, Floral & Mountain Aesthetic Harmony (21 Scenes, 88 Poses).

Implements the data & supervision side of TigrisDirectorNet v18:
1. **Authentic CC Wikimedia Commons Fetcher (`v18_wikimedia_scenic`)**:
   - Crawls ~260-320 Creative Commons photographs across:
     * `mountain_scenic_view` (Đà Lạt pine hills/valleys, Sapa/Fansipan/Hà Giang/Mộc Châu/Tam Đảo/Ba Vì overlooks, Asian misty mountain ridges & hillside meadows),
     * `garden_flowers` (Hội An/Đà Lạt bougainvillea `hoa giấy`, hydrangea `cẩm tú cầu`, botanical flower pathways & floral courtyards),
     * Aesthetic view cafes (`cafe_table`, `railing_balcony`, `indoor_window`: wooden terrace cafes, sunlit wooden cafe windows with plants, rattan garden cafe patios, mountain-view balconies).
   - Deduplicates by `commons_pageid`, `sha1`, and `64-bit dHash` (`hamming >= 8`) against all existing `raw_index.jsonl` photos so zero near-duplicates ever cross splits.
   - Splits new CC `source_image_id`s strictly by group (`70% -> train`, `15% -> val` + `val_v18_scenic.jsonl`, `15% -> test_v18_scenic.jsonl`), while keeping `test.jsonl` (`3,033` rows, `1,482` untouched `is_real_human_gt`) intact for longitudinal `v14..v18` benchmarking.
2. **Mathematical Pinterest "Thuận Mắt" (`compute_pinterest_pleasing_anchor_224`) Spatial Supervision**:
   - Evaluates Rule-of-Thirds (`1/3` subject placement preserving `2/3` mountain/cafe view breathing room), head-halo dark-branch/pole clutter avoidance, floral 3-layer framing pockets, and solid terrace/floor footing on empty-scene samples.
3. **21-Scene & 88-Pose Scale-Strict Specialist Target Builder**:
   - Preserves 100% of `v17` core mastery (mirror, stairs, bookstore, rooftop, crosswalk, doorway, pole, bicycle, far/near scooter, car, low stool) while teaching `mountain_scenic_view` (`scene_index=20`) and the 8 new Pinterest poses (`80..87`).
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
_v13_mod = importlib.import_module("data_synth.10_build_v13_multistyle_balanced_dataset")
_v15_mod = importlib.import_module("data_synth.12_build_v15_depth_mirror_dataset")
_v16_mod = importlib.import_module("data_synth.13_build_v16_hard_mining_dataset")
_v17_mod = importlib.import_module("data_synth.14_build_v17_core_mastery_dataset")

PoliteRateLimiter = _vn_mod.PoliteRateLimiter
_create_http_session = _vn_mod._create_http_session
_decode_and_validate_photo = _vn_mod._decode_and_validate_photo
_request_with_backoff = _vn_mod._request_with_backoff
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

assign_v13_filter_index = _v13_mod.assign_v13_filter_index
infer_v13_scene_class = _v13_mod.infer_v13_scene_class
optical_center_crop_224 = _v15_mod.optical_center_crop_224
repair_empty_scene_v10_zoom_clip_target = _v15_mod.repair_empty_scene_v10_zoom_clip_target
upgrade_16class_metric_rulers = _v15_mod.upgrade_16class_metric_rulers
validate_v15_manifest_quality = _v15_mod.validate_v15_manifest_quality
synthesize_natural_mirror_frame_224 = _v16_mod.synthesize_natural_mirror_frame_224
GENERIC_FILLER_POSES = _v16_mod.GENERIC_FILLER_POSES
optical_step_back_224 = _v17_mod.optical_step_back_224
compute_v17_pose_targets = _v17_mod.compute_v17_pose_targets

LOGGER = ElapsedLogger("tigris.data_synth.v18")

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MAX_FALLBACK_BYTES = 2_800_000

# Strictly word-bounded mountain/valley regex for upgrading legacy `park_foliage` / `open_plaza` / `railing_balcony`
LEGACY_MOUNTAIN_PROMOTE_RE = re.compile(
    r"\b("
    r"sapa|sa pa|fansipan|ha giang|hagiang|tam dao|ba vi|moc chau|ta xua|langbiang|"
    r"mountain valley|mountain view|mountain pass|mountain ridge|mountain peak|"
    r"hillside|pine hill|rice terrace|terraced hill|valley view|misty mountain"
    r")\b"
)
LEGACY_MOUNTAIN_EXCLUDE_RE = re.compile(
    r"\b("
    r"highlands coffee|daniel hills|beach|beaches|ocean|sea|street|alley|interior|"
    r"library|night|neon|crosswalk|scooter|vespa|bedroom|bathroom|mirror|elevator|"
    r"bridge|stair|stairs|temple|pagoda|cave"
    r")\b"
)

# Authentic Creative Commons Wikimedia queries for Pinterest Female View-Cafe, Floral & Mountain Domains
V18_COMMONS_SCENIC_QUERIES: dict[str, tuple[str, ...]] = {
    "mountain_scenic_view": (
        '"Da Lat" pine Vietnam',
        '"Da Lat" hill Vietnam',
        '"Da Lat" valley',
        "Langbiang mountain",
        "Sapa valley Vietnam",
        "Sapa mountain terrace",
        "Fansipan mountain",
        '"Ha Giang" mountain',
        '"Tam Dao" Vietnam',
        '"Moc Chau" tea hill',
        '"Ba Vi" mountain',
        "mountain meadow hillside",
        "misty mountain ridge Asia",
        "pine forest hillside",
    ),
    "garden_flowers": (
        "bougainvillea Vietnam",
        "bougainvillea wall",
        "bougainvillea garden",
        "hydrangea garden",
        '"Da Lat" flowers',
        "flower garden pathway",
        "rose garden arch",
        "botanical garden flowers Asia",
        "cherry blossom pathway",
        "blooming garden courtyard",
    ),
    "cafe_table": (
        "garden cafe",
        "outdoor cafe terrace",
        "coffee shop patio",
        "cafe courtyard plants",
        '"Da Lat" cafe',
        '"Hoi An" cafe',
        "Hanoi coffee shop",
        "wooden cafe tables outdoor",
        "rattan chair patio",
    ),
    "railing_balcony": (
        "balcony mountain view",
        "wooden terrace view",
        "terrace railing overlook",
        "wooden deck mountain",
        "balcony valley view",
        "wooden railing overlook",
        "rooftop terrace plants",
    ),
    "indoor_window": (
        "cafe window",
        "coffee shop window",
        "wooden window sunlight",
        "window potted plant",
        "tea house window",
        "wooden window interior",
        "window table coffee",
    ),
}

V18_SCENIC_TARGET_PER_SCENE: dict[str, int] = {
    "mountain_scenic_view": 80,
    "garden_flowers": 60,
    "cafe_table": 36,
    "railing_balcony": 32,
    "indoor_window": 32,
}

V18_EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "herbarium",
    "close-up of a flower",
    "pollen",
    "stamen",
    "pistil",
    "caterpillar",
    "butterfly on",
    "bee on",
    "wasp",
    "coffee bean",
    "coffee cup macro",
    "espresso machine",
    "latte art",
    "menu",
    "signboard",
    "logo",
    "map of",
    "aerial view",
    "drone",
    "panorama",
    "cemetery",
    "construction",
    "landslide",
    "flood",
    "bus",
    "truck",
)


def compute_pinterest_pleasing_anchor_224(
    bgr224: np.ndarray | None,
    scene_class: str,
    base_cx: float = 0.50,
    foot_y: float = 0.88,
    body_h: float = 0.52,
) -> tuple[float, float, str]:
    """Analyze 224x224 scene physics to find the Pinterest 'Thuận Mắt' horizontal anchor `cx`.

    Enforces the 4 spatial laws of Pinterest aesthetic harmony:
    1. **1/3 Subject & 2/3 Scenic View Breathing Room**: On `mountain_scenic_view`, `railing_balcony`,
       `rooftop_skyline`, and `waterfront_beach`, if the center background holds an open mountain peak,
       valley vista, or horizon opening, shift `cx` onto the pleasing `1/3` (`~0.35` or `~0.65`) so
       `2/3` of the scenic view stays unobstructed.
    2. **Head-Halo Branch/Post Clutter Rescue**: Measure high-frequency dark edge intrusion inside the
       subject's head-and-neck halo (`[cx ± 0.085, head_y..neck_y]`). Avoid placing the head directly
       under tangled dark branches, posts, or hanging clutter when a cleaner `1/3` pocket exists.
    3. **Botanical 3-Layer Framing Pocket**: On `garden_flowers`, `park_foliage`, and `cafe_table`,
       prefer positions where vibrant petals/foliage frame the adjacent side/corner while the face
       backdrop remains clean and luminous.
    4. **Solid Ground/Terrace Support**: Verify ground/floor texture continuity near `(cx, foot_y)`
       so the subject stands on solid deck, pathway, or meadow rather than cliff drop-off or sky.

    Returns `(pleasing_cx, harmony_score_0_to_1, reason_tag)`.
    """
    if bgr224 is None or bgr224.size == 0 or bgr224.shape[0] < 64 or bgr224.shape[1] < 64:
        return float(np.clip(base_cx, 0.22, 0.78)), 0.75, "fallback_default"

    h, w = bgr224.shape[:2]
    hsv = cv2.cvtColor(bgr224, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    gray = cv2.cvtColor(bgr224, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)  # typical range [0.0, ~1.2]

    # Sky / mountain mist / distant ridge mask in upper 52% of frame
    sky_mist_mask = ((val >= 0.52) & (sat <= 0.42)) | ((hue >= 88) & (hue <= 132) & (val >= 0.36))
    # Floral petal mask (bougainvillea magenta/pink/red, hydrangea blue/purple, warm blossoms)
    petal_mask = (sat >= 0.28) & (val >= 0.34) & ((hue <= 25) | (hue >= 104))
    foliage_mask = (sat >= 0.20) & (val >= 0.20) & (hue >= 30) & (hue <= 92)

    head_top_y = float(np.clip(foot_y - body_h, 0.04, 0.72))
    neck_bot_y = float(np.clip(head_top_y + max(0.11, 0.24 * body_h), head_top_y + 0.08, 0.84))

    # Measure center scenic vista openness (upper-middle third)
    vy0, vy1 = int(h * 0.06), int(h * 0.48)
    vx0, vx1 = int(w * 0.33), int(w * 0.67)
    center_sky_mist = float(sky_mist_mask[vy0:vy1, vx0:vx1].mean())
    center_smooth = float(np.clip(1.0 - grad[vy0:vy1, vx0:vx1].mean() * 2.2, 0.0, 1.0))
    center_vista_openness = 0.55 * center_sky_mist + 0.45 * center_smooth

    is_scenic_vista_scene = scene_class in {
        "mountain_scenic_view",
        "railing_balcony",
        "rooftop_skyline",
        "waterfront_beach",
    }
    is_floral_or_cafe_scene = scene_class in {
        "garden_flowers",
        "park_foliage",
        "cafe_table",
        "indoor_window",
    }

    candidates = [
        ("left_third", 0.35),
        ("center", 0.50),
        ("right_third", 0.65),
        ("base", float(np.clip(base_cx, 0.26, 0.74))),
    ]

    def _score_candidate(tag: str, cx_cand: float) -> tuple[float, float, str]:
        hx0 = max(0, int(round((cx_cand - 0.085) * w)))
        hx1 = min(w, max(hx0 + 4, int(round((cx_cand + 0.085) * w))))
        hy0 = max(0, int(round(head_top_y * h)))
        hy1 = min(h, max(hy0 + 4, int(round(neck_bot_y * h))))

        halo_grad = float(grad[hy0:hy1, hx0:hx1].mean())
        halo_val = val[hy0:hy1, hx0:hx1]
        halo_med_val = float(np.median(halo_val))
        # Dark branch / pole intrusion cutting through a brighter backdrop
        dark_branch_intrusion = float(
            ((halo_val < max(0.26, halo_med_val - 0.16)) & (grad[hy0:hy1, hx0:hx1] > 0.24)).mean()
        )
        clutter_penalty = 0.65 * min(1.0, halo_grad * 1.85) + 1.35 * min(1.0, dark_branch_intrusion * 3.2)

        # Ground/terrace footing support near `(cx_cand, foot_y)` (don't stand on open sky/water drop-off!)
        fy0 = max(0, int(round(max(0.50, foot_y - 0.08) * h)))
        fy1 = min(h, max(fy0 + 4, int(round(min(0.99, foot_y + 0.05) * h))))
        fx0 = max(0, int(round((cx_cand - 0.09) * w)))
        fx1 = min(w, max(fx0 + 4, int(round((cx_cand + 0.09) * w))))
        foot_sky_ratio = float(sky_mist_mask[fy0:fy1, fx0:fx1].mean())
        foot_support_bonus = 0.24 * (1.0 - foot_sky_ratio)

        # Law 1: Scenic 1/3 placement preserving 2/3 mountain/valley/balcony view
        thirds_dist = min(abs(cx_cand - 0.35), abs(cx_cand - 0.65))
        center_block_dist = abs(cx_cand - 0.50)
        scenic_bonus = 0.0
        reason = tag
        if is_scenic_vista_scene and center_vista_openness >= 0.34:
            if center_block_dist < 0.09:
                scenic_bonus -= 0.30 * center_vista_openness
                reason = "center_blocks_vista"
            else:
                # Reward clean 1/3 placement whose OPPOSITE 2/3 holds open mountain/valley vista!
                opp_x0, opp_x1 = (int(w * 0.42), w) if cx_cand < 0.50 else (0, int(w * 0.58))
                opp_open = 0.55 * float(sky_mist_mask[vy0:vy1, opp_x0:opp_x1].mean()) + 0.45 * float(
                    np.clip(1.0 - grad[vy0:vy1, opp_x0:opp_x1].mean() * 2.1, 0.0, 1.0)
                )
                scenic_bonus += 0.32 * opp_open - 0.35 * thirds_dist
                reason = "thirds_preserves_2_3_vista"

        # Law 2 & 3: Floral/Cafe framing pocket (flowers on periphery, clean face halo)
        floral_bonus = 0.0
        if is_floral_or_cafe_scene:
            opp_x0, opp_x1 = (int(w * 0.45), w) if cx_cand < 0.50 else (0, int(w * 0.55))
            by0, by1 = int(h * 0.08), int(h * 0.74)
            periph_floral = float(petal_mask[by0:by1, opp_x0:opp_x1].mean()) + 0.35 * float(
                foliage_mask[by0:by1, opp_x0:opp_x1].mean()
            )
            floral_bonus += 0.26 * min(1.0, periph_floral * 3.0) - 0.20 * thirds_dist
            if clutter_penalty < 0.28 and periph_floral > 0.04:
                reason = "floral_clean_halo_pocket"

        # Gentle anchor continuity preference toward base_cx unless harmony clearly improves
        continuity_bonus = -0.14 * abs(cx_cand - base_cx)

        raw_score = 0.72 - 0.48 * clutter_penalty + foot_support_bonus + scenic_bonus + floral_bonus + continuity_bonus
        return raw_score, clutter_penalty, reason

    scored = [(_score_candidate(tag, c_x), tag, c_x) for tag, c_x in candidates]
    scored.sort(key=lambda item: item[0][0], reverse=True)
    (best_raw, best_clutter, best_reason), best_tag, best_cx = scored[0]
    harmony_01 = float(np.clip(0.50 + 0.55 * (best_raw - 0.42), 0.35, 0.99))
    if best_clutter < 0.22 and best_tag in {"left_third", "right_third"} and best_reason == best_tag:
        best_reason = "clean_rule_of_thirds"
    return round(float(best_cx), 4), round(harmony_01, 4), best_reason


def _is_v18_clean_scenic_meta(title: str, cats: list[str], scene_class: str) -> bool:
    blob = f"{title} " + " ".join(cats)
    if not is_clean_scene_text(blob):
        return False
    low = strip_accents_lower(blob)
    if any(sub in low for sub in V18_EXTRA_EXCLUDE_SUBSTRINGS):
        return False
    if scene_class == "mountain_scenic_view" and any(
        bad in low for bad in ("beach", "ocean", "coral", "bedroom", "bathroom", "kitchen", "plate", "soup")
    ):
        return False
    return True


def _passes_v18_optical_scene_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Reject macro closeups, pitch-dark frames, or off-topic thumbnails using fast HSV/luma checks."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    luma = float(val.mean())
    if not (0.22 <= luma <= 0.90):
        return False
    if float(sat.mean()) < 0.055:
        return False

    h = bgr.shape[0]
    if scene_class == "mountain_scenic_view":
        # Upper 48% must show sky, mist, mountain blue/green, or warm sunrise/sunset — not dark indoor ceiling
        top_val = float(val[: int(h * 0.48), :].mean())
        green_blue_mist = (
            ((hue >= 30) & (hue <= 135) & (val >= 0.22))
            | ((val >= 0.55) & (sat <= 0.40))
        )
        return top_val >= 0.34 and float(green_blue_mist.mean()) >= 0.22
    if scene_class == "garden_flowers":
        botanical = ((hue >= 28) & (hue <= 95) & (sat >= 0.18)) | (
            (sat >= 0.26) & (val >= 0.30) & ((hue <= 26) | (hue >= 102))
        )
        return float(botanical.mean()) >= 0.16
    return True


def fetch_v18_pinterest_scenic_commons(
    data_dir: Path,
    existing_dhashes: list[int],
    seed: int = 202618,
) -> list[dict[str, Any]]:
    """Fetch & cache ~260-320 authentic CC Wikimedia Commons photos for v18 scenic/floral/cafe domains."""
    ensure_ssl_certs()
    cache_dir = data_dir / "open_media" / "v18_pinterest_scenic"
    img_dir = cache_dir / "images_224"
    index_path = cache_dir / "v18_scenic_index.jsonl"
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
        if len(valid_cached) >= 180:
            LOGGER.info(
                "Loaded %d cached v18 Wikimedia Commons CC scenic photos from %s",
                len(valid_cached),
                index_path,
            )
            return valid_cached

    session = _create_http_session()
    limiter = PoliteRateLimiter(min_interval_sec=0.22)
    seen_pageids: set[int] = {int(r["commons_pageid"]) for r in valid_cached}
    seen_sha1: set[str] = {str(r["sha1"]) for r in valid_cached}
    all_dhashes: list[int] = list(existing_dhashes) + [
        int(str(r["dhash_hex"]), 16) for r in valid_cached if r.get("dhash_hex")
    ]
    cached_counts = Counter(str(r["scene_class"]) for r in valid_cached)

    raw_candidates_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for scene_class, queries in V18_COMMONS_SCENIC_QUERIES.items():
        target_cnt = V18_SCENIC_TARGET_PER_SCENE[scene_class]
        need_cnt = max(0, target_cnt - cached_counts[scene_class])
        if need_cnt == 0:
            continue
        for q in queries:
            if len(raw_candidates_by_scene[scene_class]) >= int(need_cnt * 2.8):
                break
            limiter.wait()
            params = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"{q} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": 28,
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
                if not _is_v18_clean_scenic_meta(title, cats, scene_class):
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
                artist = re.sub(r"<[^>]+>", "", str((ext.get("Artist") or {}).get("value", "Wikimedia Commons"))).strip()[:120]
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
        target_cnt = V18_SCENIC_TARGET_PER_SCENE[scene_class]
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
                check_sc = "park_foliage" if scene_class == "mountain_scenic_view" else scene_class
                decoded = _decode_and_validate_photo(raw_bytes, check_sc)
                if decoded is None:
                    continue
                bgr, sha1 = decoded
                if sha1 in seen_sha1:
                    continue
                if not _passes_v18_optical_scene_gate(bgr, scene_class):
                    continue
                dhash_val = compute_dhash_bgr(bgr)
                if any(dhash_hamming_distance(dhash_val, old_h) < 8 for old_h in all_dhashes):
                    continue
                seen_sha1.add(sha1)
                all_dhashes.append(dhash_val)

                # Center-crop gently toward portrait/square framing & resize to 224x224
                ih, iw = bgr.shape[:2]
                if iw > ih * 1.28:
                    crop_w = int(round(ih * 1.12))
                    x0 = max(0, (iw - crop_w) // 2)
                    bgr = bgr[:, x0 : x0 + crop_w]
                bgr224 = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)

                sid = f"v18_cc_{cand['commons_pageid']}"
                rel_path = f"open_media/v18_pinterest_scenic/images_224/{sid}.jpg"
                cv2.imwrite(
                    str(data_dir / rel_path),
                    bgr224,
                    [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
                )
                accepted_records.append(
                    {
                        "source_image_id": sid,
                        "source_dataset": "v18_wikimedia_scenic",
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

    # Sort deterministically by source_image_id before saving & splitting
    accepted_records.sort(key=lambda r: (str(r["scene_class"]), str(r["source_image_id"])))
    if accepted_records:
        with index_path.open("w", encoding="utf-8") as handle:
            for rec in accepted_records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return accepted_records


def infer_v18_scene_class(
    rec: dict[str, Any],
    raw_rec: dict[str, Any],
    teacher_meta: dict[str, Any],
    bgr224: np.ndarray | None,
) -> str:
    """Upgrade 20-scene `infer_v13_scene_class` to 21 scenes (`+ mountain_scenic_view`)."""
    if str(rec.get("scene_class")) == "mountain_scenic_view":
        return "mountain_scenic_view"
    base_sc = infer_v13_scene_class(rec, raw_rec, teacher_meta, bgr224)
    if base_sc in {"park_foliage", "open_plaza", "railing_balcony"}:
        blob = " ".join(
            str(raw_rec.get(k, ""))
            for k in (
                "title",
                "commons_title",
                "query",
                "tags",
                "category_hint",
                "sun397_category",
                "commons_categories",
            )
        ).lower()
        sun_cat = str(raw_rec.get("sun397_category", "")).lower()
        if sun_cat in {"/c/cliff", "/m/mountain", "/m/mountain_path", "/m/mountain_snowy", "/v/valley"}:
            return "mountain_scenic_view"
        if LEGACY_MOUNTAIN_PROMOTE_RE.search(blob) and not LEGACY_MOUNTAIN_EXCLUDE_RE.search(blob):
            return "mountain_scenic_view"
    return base_sc


def assign_v18_filter_index(
    bgr224: np.ndarray | None,
    scene_class: str,
    shot_scale: str,
    rng: np.random.Generator,
) -> int:
    """6-LUT color harmony assignment with misty mountain (`fuji_classic_jade`) & sunlit floral cafe (`portra_velvet`/`tiger_gold_200`)."""
    if scene_class == "mountain_scenic_view":
        if bgr224 is not None and bgr224.size > 0:
            rgb = cv2.cvtColor(bgr224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))
            if warmth > 0.045:
                return 1 if rng.random() < 0.65 else 3  # Golden sunset mountain terrace
        return 5 if rng.random() < 0.74 else 3  # Misty Fuji Classic Jade / Portra Velvet
    if scene_class == "garden_flowers":
        if bgr224 is not None and bgr224.size > 0:
            rgb = cv2.cvtColor(bgr224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))
            if warmth > 0.03:
                return 3 if rng.random() < 0.62 else 1  # Soft skin & petal Portra Velvet / Tiger Gold
        return 5 if rng.random() < 0.55 else 3
    return int(assign_v13_filter_index(bgr224, scene_class, shot_scale, rng))


def compute_v18_pose_targets(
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
) -> tuple[list[float], int]:
    """Scale-strict 88-pose target builder adding the 8 Pinterest View-Cafe, Floral & Mountain poses (`80..87`)."""
    specialist_ids: list[str] = []

    def _add(pid: str, allow_cross_scale: bool = False) -> None:
        idx = pose_id_to_idx.get(pid)
        if idx is None:
            return
        pmeta = taxonomy.poses[idx]
        if pmeta["category"] != subject_group:
            return
        if not allow_cross_scale and pmeta["shot_scale"] != shot_scale:
            return
        if pid not in specialist_ids:
            specialist_ids.append(pid)

    has_pole_tree = refs16[0] > 0.5 or refs16[1] > 0.5
    has_railing = refs16[5] > 0.5
    has_bench = refs16[6] > 0.5 or strong_objs.get("bench", 0.0) >= 0.28
    has_chair = refs16[10] > 0.5 or strong_objs.get("chair", 0.0) >= 0.28
    has_low_stool = refs16[11] > 0.5
    has_table = refs16[12] > 0.5 or strong_objs.get("dining table", 0.0) >= 0.28
    has_mirror = refs16[14] > 0.5 or scene_class == "mirror_elevator_indoor"
    has_potted_plant = refs16[15] > 0.5 or strong_objs.get("potted plant", 0.0) >= 0.30

    # 1. NEW 21st Scene: `mountain_scenic_view` (Đà Lạt / Sapa / Valley / Hillside Overlook)
    if scene_class == "mountain_scenic_view" and not has_mirror:
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                if has_railing or has_table or has_chair:
                    _add("her_mountain_railing_back_look")
                    if has_chair:
                        _add("her_cafe_garden_chair_chill")
                    _add("her_hillside_meadow_dress_breeze")
                else:
                    _add("her_hillside_meadow_dress_breeze")
                    _add("her_mountain_railing_back_look")
                _add("her_railing_sea_breeze")
            elif shot_scale == "HALF_BODY":
                _add("her_cafe_terrace_mountain_gaze")
                _add("her_bouquet_sun_shield_smile")
            else:
                _add("her_cafe_terrace_mountain_gaze", allow_cross_scale=True)
                _add("her_portrait_side_glow")
        elif subject_group == "DUO":
            if shot_scale == "FULL_BODY":
                _add("duo_mountain_cafe_balcony_chill")
                _add("duo_pov_follow_me")
                _add("duo_lean_shoulder")
            else:
                _add("duo_halfbody_embrace", allow_cross_scale=True)
                _add("duo_portrait_cheek")
        elif subject_group == "HIM":
            if shot_scale == "FULL_BODY":
                _add("him_rooftop_railing_lean")
                _add("him_look_horizon")
            else:
                _add("him_railing_look_away", allow_cross_scale=True)
                _add("him_cafe_hold_cup", allow_cross_scale=True)
        elif subject_group == "CREW":
            _add("crew_four_v_formation", allow_cross_scale=True)
            _add("crew_jump_sync", allow_cross_scale=True)

    # 2. Floral & Botanical Scenes (`garden_flowers`, `park_foliage`) — rich female floral poses!
    elif scene_class in {"garden_flowers", "park_foliage"} and not has_mirror:
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                if scene_class == "garden_flowers":
                    _add("her_floral_branch_gentle_touch")
                    if has_chair or has_bench:
                        _add("her_cafe_garden_chair_chill")
                    _add("her_flower_crouch_touch")
                    if has_potted_plant:
                        _add("her_courtyard_plant_stand")
                else:
                    if has_chair or has_bench:
                        _add("her_cafe_garden_chair_chill")
                    _add("her_hillside_meadow_dress_breeze")
                    _add("her_floral_branch_gentle_touch")
                    if has_pole_tree:
                        _add("her_tree_pole_lean")
            elif shot_scale == "HALF_BODY":
                _add("her_bouquet_sun_shield_smile")
                _add("her_flower_smell_closeup", allow_cross_scale=True)
            else:
                _add("her_flower_smell_closeup")
                _add("her_bouquet_sun_shield_smile", allow_cross_scale=True)

    # 3. Aesthetic Cafe Table / Patio (`cafe_table`, when not a sidewalk low-stool-only shot)
    elif scene_class == "cafe_table" and not has_low_stool and not has_mirror:
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                if has_potted_plant or not has_table:
                    _add("her_cafe_garden_chair_chill")
                    _add("her_cafe_chair_table_sit")
                else:
                    _add("her_cafe_chair_table_sit")
                    _add("her_cafe_garden_chair_chill")
                if has_potted_plant:
                    _add("her_courtyard_plant_stand")
            elif shot_scale == "HALF_BODY":
                if has_railing:
                    _add("her_cafe_terrace_mountain_gaze")
                _add("her_cafe_window_cup_daydream")
                _add("her_cafe_hold_cup")
                _add("her_cafe_chin_rest", allow_cross_scale=True)
            else:
                _add("her_cafe_chin_rest")
                _add("her_cafe_window_cup_daydream", allow_cross_scale=True)
        elif subject_group == "DUO" and shot_scale == "FULL_BODY" and has_railing:
            _add("duo_mountain_cafe_balcony_chill")
            _add("duo_bench_sit_chat")

    # 4. Sunlit Cafe / Room Window (`indoor_window`)
    elif scene_class == "indoor_window" and not has_mirror:
        if subject_group == "HER":
            if shot_scale == "HALF_BODY":
                _add("her_cafe_window_cup_daydream")
                _add("her_window_daydream")
                _add("her_cafe_hold_cup")
            elif shot_scale == "PORTRAIT_CLOSEUP":
                _add("her_portrait_side_glow")
                _add("her_cafe_window_cup_daydream", allow_cross_scale=True)
            elif shot_scale == "FULL_BODY" and (has_chair or has_table):
                _add("her_cafe_garden_chair_chill")
                _add("her_cafe_chair_table_sit")

    # 5. Scenic Balcony / Terrace Overlook (`railing_balcony`)
    elif scene_class == "railing_balcony" and not has_mirror:
        if subject_group == "HER":
            if shot_scale == "FULL_BODY":
                _add("her_mountain_railing_back_look")
                _add("her_railing_sea_breeze")
                _add("her_balcony_lean")
            elif shot_scale == "HALF_BODY":
                _add("her_cafe_terrace_mountain_gaze")
                _add("her_window_daydream")
        elif subject_group == "DUO" and shot_scale == "FULL_BODY":
            _add("duo_mountain_cafe_balcony_chill")
            _add("duo_lean_shoulder")

    if specialist_ids:
        multi_hot = [0.0] * len(POSE_CLASSES)
        for pid in specialist_ids[:3]:
            multi_hot[pose_id_to_idx[pid]] = 1.0
        primary_idx = pose_id_to_idx[specialist_ids[0]]
    else:
        multi_hot, primary_idx = compute_v17_pose_targets(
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


def _infer_cc_scenic_rulers(bgr224: np.ndarray, scene_class: str, title_blob: str) -> tuple[list[float], list[float], float]:
    """Infer lightweight 16-class canonical metric rulers & horizon for newly fetched CC scenic photos."""
    refs16 = [0.0] * len(REF_ANCHOR_CLASSES)
    low = title_blob.lower()
    if scene_class == "railing_balcony" or any(k in low for k in ("railing", "balcony", "terrace", "deck", "fence")):
        refs16[5] = 1.0  # railing_balustrade
    if scene_class == "indoor_window" or "window" in low:
        refs16[3] = 1.0  # window_sill_frame
    if scene_class == "cafe_table" or any(k in low for k in ("chair", "rattan", "patio", "cafe", "coffee")):
        refs16[10] = 1.0  # cafe_chair_seat
        if any(k in low for k in ("table", "cafe", "coffee", "terrace")):
            refs16[12] = 1.0  # cafe_table_top
    if scene_class == "garden_flowers" or any(k in low for k in ("plant", "pot", "garden", "courtyard", "bougainvillea")):
        refs16[15] = 1.0  # potted_planter
    if any(k in low for k in ("pine", "tree", "forest", "trunk")):
        refs16[1] = 1.0  # tree_trunk_canopy
    if "bench" in low:
        refs16[6] = 1.0  # park_bench

    # Estimate horizon normalized y (`y_hor in [0.26, 0.56]`) from vertical luminance transition
    gray = cv2.cvtColor(bgr224, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    row_means = gray.mean(axis=1)
    grad_y = np.abs(row_means[4:] - row_means[:-4])
    band_start, band_end = int(224 * 0.22), int(224 * 0.56)
    peak_row = band_start + int(np.argmax(grad_y[band_start:band_end]))
    y_hor_raw = float(np.clip(peak_row / 224.0, 0.26, 0.54))
    y_hor_enc = round(float(np.clip(y_hor_raw + 0.15, 0.05, 0.95)), 5)

    has_mref = 1.0 if sum(refs16) > 0.5 else 0.0
    obs_h = 0.28 if refs16[5] > 0.5 else (0.22 if refs16[10] > 0.5 else 0.24)
    geom6 = [0.50, 0.86, obs_h, 0.50, y_hor_enc, 0.26]
    return refs16, geom6, has_mref


def _synthesize_cc_scenic_views(
    cc_records: list[dict[str, Any]],
    split_name: str,
    data_dir: Path,
    taxonomy: Taxonomy,
    pose_id_to_idx: dict[str, int],
    poses_by_idx: dict[int, dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build multi-view manifest rows from authentic CC Wikimedia scenic photos for `split_name`."""
    out_dir = data_dir / "samples" / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # Emphasize HER & DUO (female & couple view-cafe/floral/mountain use cases) while keeping HIM/CREW coverage
    view_specs_by_scene: dict[str, tuple[tuple[str, str, float], ...]] = {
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
        refs16, base_geom6, has_mref = _infer_cc_scenic_rulers(bgr, sc, title_blob)
        specs = view_specs_by_scene.get(sc, (("HER", "FULL_BODY", 1.0), ("HER", "HALF_BODY", 1.35)))
        # Keep val/test lean (2-3 views per unique source image) and train slightly richer (3-4 views)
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
                # Mix FAR scenic mountain/garden shots (bh ~ 0.25..0.36) and MID shots (bh ~ 0.42..0.58)
                is_far_vista = (sc in {"mountain_scenic_view", "railing_balcony", "garden_flowers"}) and (
                    (rec_idx + v_i) % 2 == 0
                )
                z = float(rng.uniform(0.88, 1.08))
                bh = float(rng.uniform(0.24, 0.36) if is_far_vista else rng.uniform(0.42, 0.58))
                foot_y = float(rng.uniform(0.82, 0.93) if is_far_vista else rng.uniform(0.87, 0.95))

            pleasing_cx, harmony_score, harmony_reason = compute_pinterest_pleasing_anchor_224(
                bgr224=view_bgr,
                scene_class=sc,
                base_cx=0.35 if ((rec_idx + v_i) % 2 == 0) else 0.65,
                foot_y=foot_y,
                body_h=bh,
            )
            cy = float(np.clip(foot_y - 0.5 * bh, 0.18, 0.82))
            cx_c, cy_c, bh_c = clamp_anchor_target((pleasing_cx, cy, bh))

            sample_id = f"{sid}_{split_name}_{v_i:02d}"
            rel_out = f"samples/{split_name}/{sample_id}.jpg"
            cv2.imwrite(
                str(data_dir / rel_out),
                view_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
            )

            pose_mh, prim_idx = compute_v18_pose_targets(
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

            aff_idx = 7 if sc == "garden_flowers" else (2 if refs16[10] > 0.5 else 0)
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_image_id": sid,
                    "source_dataset": "v18_wikimedia_scenic",
                    "is_vietnam_verified": "vietnam" in title_blob.lower()
                    or any(
                        vn_kw in title_blob.lower()
                        for vn_kw in ("da lat", "dalat", "sapa", "hoi an", "hanoi", "ha giang", "moc chau", "tam dao", "ba vi")
                    ),
                    "is_real_human_gt": False,
                    "split": split_name if split_name != "test_v18_scenic" else "test",
                    "image_rel_path": rel_out,
                    "scene_class": sc,
                    "scene_index": int(taxonomy.scene_to_index[sc]),
                    "shot_scale": scl,
                    "shot_scale_index": int(taxonomy.shot_scales[scl]["index"]),
                    "subject_group": grp,
                    "subject_group_code": grp_code,
                    "pose_multi_hot": pose_mh,
                    "primary_pose_index": prim_idx,
                    "filter_index": assign_v18_filter_index(view_bgr, sc, scl, rng),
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


def build_v18_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    min_scene_train_samples: int = 1250,
    min_pose_train_samples: int = 880,
    seed: int = 202618,
) -> dict[str, Any]:
    """Build zero-leakage v18 dataset (21 scenes, 88 poses) with real CC Wikimedia scenic photos & Pinterest harmony supervision."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    manifests_dir = data_dir / "manifests"
    taxonomy = load_taxonomy(taxonomy_path)
    assert len(taxonomy.scene_to_index) >= 21, f"Expected >= 21 scenes, got {len(taxonomy.scene_to_index)}"
    assert len(taxonomy.poses) >= 88, f"Expected >= 88 poses, got {len(taxonomy.poses)}"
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

    rng = np.random.default_rng(seed)

    # 1. Fetch authentic CC Wikimedia Commons photos for mountain/floral/view-cafe domains (zero dHash overlap!)
    cc_scenic_photos = fetch_v18_pinterest_scenic_commons(
        data_dir=data_dir,
        existing_dhashes=existing_dhashes,
        seed=seed,
    )

    # Stratified group split of brand-new CC source_image_ids: 70% train, 15% val, 15% test_v18_scenic
    cc_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in cc_scenic_photos:
        cc_by_scene[str(item["scene_class"])].append(item)

    cc_train_srcs: list[dict[str, Any]] = []
    cc_val_srcs: list[dict[str, Any]] = []
    cc_test_srcs: list[dict[str, Any]] = []
    for sc_key in sorted(cc_by_scene.keys()):
        items = list(cc_by_scene[sc_key])
        perm = rng.permutation(len(items))
        shuffled = [items[int(i)] for i in perm]
        n_total = len(shuffled)
        n_test = max(2, int(round(n_total * 0.15))) if n_total >= 8 else max(1, n_total // 5)
        n_val = max(2, int(round(n_total * 0.15))) if n_total >= 8 else max(1, n_total // 5)
        cc_test_srcs.extend(shuffled[:n_test])
        cc_val_srcs.extend(shuffled[n_test : n_test + n_val])
        cc_train_srcs.extend(shuffled[n_test + n_val :])

    cc_train_rows = _synthesize_cc_scenic_views(
        cc_train_srcs, "train", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )
    cc_val_rows = _synthesize_cc_scenic_views(
        cc_val_srcs, "val", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )
    cc_test_scenic_rows = _synthesize_cc_scenic_views(
        cc_test_srcs, "test_v18_scenic", data_dir, taxonomy, pose_id_to_idx, poses_by_idx, rng
    )
    LOGGER.info(
        "Synthesized CC Wikimedia scenic rows -> train=%d (from %d photos), val=%d (from %d photos), test_v18_scenic=%d (from %d photos)",
        len(cc_train_rows),
        len(cc_train_srcs),
        len(cc_val_rows),
        len(cc_val_srcs),
        len(cc_test_scenic_rows),
        len(cc_test_srcs),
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

    harmony_reanchored_count = 0

    def _upgrade_split_records(records: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        nonlocal harmony_reanchored_count
        upgraded: list[dict[str, Any]] = []
        for rec in records:
            r = dict(rec)
            sid = str(r["source_image_id"])
            raw_r = raw_by_sid[sid]
            t_m = teacher_by_sid[sid]
            img_path = data_dir / str(r["image_rel_path"])
            bgr224 = cv2.imread(str(img_path))

            new_scene = infer_v18_scene_class(r, raw_r, t_m, bgr224)
            strong_objs, obj_areas = _extract_objs_and_areas(t_m)
            max_scooter_area = max(obj_areas.get("motorcycle", 0.0), obj_areas.get("bicycle", 0.0))

            if (
                new_scene in {"wall_facade", "street_walkway"}
                and max_scooter_area >= 0.024
                and max(strong_objs.get("motorcycle", 0.0), strong_objs.get("bicycle", 0.0)) >= 0.42
                and not r.get("is_real_human_gt")
                and int(t_m.get("person_count", 0)) == 0
            ):
                new_scene = "vehicle_motorbike_side"

            r["scene_class"] = new_scene
            r["scene_index"] = int(taxonomy.scene_to_index[new_scene])

            repair_empty_scene_v10_zoom_clip_target(r)

            refs16, geom6, has_mref = upgrade_16class_metric_rulers(
                rec=r,
                t_m=t_m,
                scene_class="park_foliage" if new_scene == "mountain_scenic_view" else new_scene,
                subject_group=str(r["subject_group"]),
            )
            r["ref_anchor_multi_hot"] = refs16
            r["metric_ref_target"] = geom6
            r["has_metric_ref"] = has_mref

            # Apply Pinterest 'Thuận Mắt' anchor optimization ONLY to empty-scene scenic/floral/cafe rows
            # (NEVER touch `is_real_human_gt == True` ground-truth human bounding boxes!)
            if (
                not r.get("is_real_human_gt")
                and int(t_m.get("person_count", 0)) == 0
                and new_scene in {"mountain_scenic_view", "garden_flowers", "railing_balcony", "rooftop_skyline"}
                and sum(refs16) < 0.5  # don't override explicit physical prop docking!
            ):
                reg_cur = list(r["camera_reg_target"])
                old_cx, old_cy, old_bh = float(reg_cur[3]), float(reg_cur[4]), float(reg_cur[5])
                foot_cur = float(r.get("foot_y_target", min(0.98, old_cy + 0.5 * old_bh)))
                pleasing_cx, h_score, h_reason = compute_pinterest_pleasing_anchor_224(
                    bgr224=bgr224,
                    scene_class=new_scene,
                    base_cx=old_cx,
                    foot_y=foot_cur,
                    body_h=old_bh,
                )
                if abs(pleasing_cx - old_cx) >= 0.04:
                    reg_cur[3] = round(pleasing_cx, 5)
                    r["camera_reg_target"] = reg_cur
                    r["contact_xy_target"] = [round(pleasing_cx, 5), round(foot_cur, 5)]
                    harmony_reanchored_count += 1
                r["harmony_score_target"] = h_score
                r["harmony_reason"] = h_reason

            body_h_cur = float(r["camera_reg_target"][5])
            zoom_cur = float(r.get("applied_zoom_ratio", 1.0))
            pose_mh, prim_idx = compute_v18_pose_targets(
                taxonomy=taxonomy,
                pose_id_to_idx=pose_id_to_idx,
                scene_class=new_scene,
                subject_group=str(r["subject_group"]),
                shot_scale=str(r["shot_scale"]),
                refs16=refs16,
                strong_objs=strong_objs,
                obj_areas=obj_areas,
                body_h=body_h_cur,
                zoom_ratio=zoom_cur,
                rng=rng,
            )
            r["pose_multi_hot"] = pose_mh
            r["primary_pose_index"] = prim_idx
            r["filter_index"] = assign_v18_filter_index(
                bgr224=bgr224,
                scene_class=new_scene,
                shot_scale=str(r["shot_scale"]),
                rng=rng,
            )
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
                zoom_ratio = max(0.25, zoom_cur)
                reg_t = list(r["camera_reg_target"])
                reg_t[0] = round(float(ideal_pitch - pitch_deg), 4)
                reg_t[1] = round(float(-roll_deg), 4)
                reg_t[2] = round(float(math.log2(ideal_zoom / zoom_ratio)), 4)
                r["camera_reg_target"] = reg_t

            upgraded.append(r)
        LOGGER.info(
            "Upgraded %s split (%d rows) with v18 21-scene / 88-pose targets",
            split_name,
            len(upgraded),
        )
        return upgraded

    train_rows = _upgrade_split_records(train_base, "train") + cc_train_rows
    val_rows_core = _upgrade_split_records(val_base, "val")
    val_rows = val_rows_core + cc_val_rows
    test_rows = _upgrade_split_records(test_base, "test")

    # === Hard-Slice, Scenic/Floral/View-Cafe & FAR-Depth Synthesis STRICTLY inside `train` ===
    train_out_dir = data_dir / "samples" / "train"
    train_out_dir.mkdir(parents=True, exist_ok=True)

    by_scene_train: dict[str, list[dict[str, Any]]] = defaultdict(list)
    car_train_pool: list[dict[str, Any]] = []
    scooter_train_pool: list[dict[str, Any]] = []
    bike_train_pool: list[dict[str, Any]] = []
    chair_table_train_pool: list[dict[str, Any]] = []
    garden_chair_cafe_pool: list[dict[str, Any]] = []
    low_stool_train_pool: list[dict[str, Any]] = []
    courtyard_plant_pool: list[dict[str, Any]] = []
    floral_branch_pool: list[dict[str, Any]] = []
    mountain_scenic_pool: list[dict[str, Any]] = []
    mountain_terrace_pool: list[dict[str, Any]] = []
    cafe_window_pool: list[dict[str, Any]] = []
    railing_sea_train_pool: list[dict[str, Any]] = []
    stairs_train_pool: list[dict[str, Any]] = []
    tree_pole_train_pool: list[dict[str, Any]] = []
    bookstore_train_pool: list[dict[str, Any]] = []
    rooftop_train_pool: list[dict[str, Any]] = []
    doorway_train_pool: list[dict[str, Any]] = []
    real_mirror_only_pool: list[dict[str, Any]] = []
    indoor_glass_pool: list[dict[str, Any]] = []
    far_real_human_pool: list[dict[str, Any]] = []

    for r in train_rows:
        sc = str(r["scene_class"])
        by_scene_train[sc].append(r)
        refs16 = list(r["ref_anchor_multi_hot"])
        sid = str(r["source_image_id"])
        t_meta = teacher_by_sid.get(sid, {})
        objs, areas = _extract_objs_and_areas(t_meta)
        bh_val = float(r["camera_reg_target"][5])
        is_cc_v18 = str(r.get("source_dataset")) == "v18_wikimedia_scenic"

        if r.get("is_real_human_gt") and bh_val <= 0.36 and str(r["shot_scale"]) == "FULL_BODY":
            far_real_human_pool.append(r)
        if sc == "mountain_scenic_view":
            mountain_scenic_pool.append(r)
            if refs16[5] > 0.5 or is_cc_v18:
                mountain_terrace_pool.append(r)
        if sc == "garden_flowers":
            floral_branch_pool.append(r)
            if is_cc_v18:
                # Double-weight authentic CC Wikimedia floral photos in sampling pool
                floral_branch_pool.append(r)
        if sc == "indoor_window":
            cafe_window_pool.append(r)
            if is_cc_v18:
                cafe_window_pool.append(r)
        if sc in {"cafe_table", "garden_flowers"} and (refs16[10] > 0.5 or refs16[15] > 0.5 or is_cc_v18):
            garden_chair_cafe_pool.append(r)
        if sc == "railing_balcony" and is_cc_v18:
            mountain_terrace_pool.append(r)

        if sc == "mirror_elevator_indoor":
            real_mirror_only_pool.append(r)
        elif sc in {"indoor_window", "corridor_arch"} and not (
            set(objs) & {"car", "motorcycle", "bicycle", "bus", "truck"}
        ):
            indoor_glass_pool.append(r)
        if refs16[9] > 0.5 and (sc == "vehicle_motorbike_side" or areas.get("car", 0.0) >= 0.08):
            car_train_pool.append(r)
        if refs16[7] > 0.5 or (objs.get("motorcycle", 0.0) >= 0.36 and areas.get("motorcycle", 0.0) >= 0.035):
            scooter_train_pool.append(r)
        if refs16[8] > 0.5 or objs.get("bicycle", 0.0) >= 0.32:
            bike_train_pool.append(r)
        if (refs16[10] > 0.5 or objs.get("chair", 0.0) >= 0.28) and (
            refs16[12] > 0.5 or sc in {"cafe_table", "bookstore_workspace"}
        ):
            chair_table_train_pool.append(r)
        if refs16[11] > 0.5 or (
            sc in {"cafe_table", "street_walkway", "doorway_shopfront"} and objs.get("chair", 0.0) >= 0.28
        ):
            low_stool_train_pool.append(r)
        if refs16[15] > 0.5:
            courtyard_plant_pool.append(r)
        if sc in {"waterfront_beach", "railing_balcony"} or (refs16[5] > 0.5 and sc == "rooftop_skyline"):
            railing_sea_train_pool.append(r)
        if sc == "stairs_steps" or refs16[4] > 0.5:
            stairs_train_pool.append(r)
        if sc == "tree_pole_pillar" or refs16[0] > 0.5 or refs16[1] > 0.5:
            tree_pole_train_pool.append(r)
        if sc == "bookstore_workspace":
            bookstore_train_pool.append(r)
        if sc == "rooftop_skyline":
            rooftop_train_pool.append(r)
        if sc == "doorway_shopfront":
            doorway_train_pool.append(r)

    synth_counter = 0

    def _clone_v18_train_sample(
        base_rec: dict[str, Any],
        target_scene: str,
        target_group: str,
        target_scale: str,
        preferred_pose_id: str | None = None,
        render_natural_mirror_frame: bool = False,
        force_far_step_back: bool = False,
        apply_pinterest_harmony_anchor: bool = False,
    ) -> dict[str, Any] | None:
        nonlocal synth_counter
        src_img_path = data_dir / str(base_rec["image_rel_path"])
        bgr = cv2.imread(str(src_img_path))
        if bgr is None:
            return None

        aug = bgr.copy()
        if render_natural_mirror_frame:
            aug = synthesize_natural_mirror_frame_224(aug, rng)

        base_zoom = max(0.60, float(base_rec.get("applied_zoom_ratio", 1.0)))
        old_reg = list(base_rec["camera_reg_target"])
        cx, cy, bh = float(old_reg[3]), float(old_reg[4]), float(old_reg[5])
        foot_y = float(base_rec.get("foot_y_target", min(0.98, cy + 0.5 * bh)))
        contact_xy = list(base_rec.get("contact_xy_target", [cx, foot_y]))
        ref_t = list(base_rec.get("metric_ref_target", [cx, foot_y, 0.25, bh, 0.55, 0.30]))
        preserve_real_gt_flag = False

        if force_far_step_back and target_scale == "FULL_BODY":
            if bh > 0.34:
                scale_out = float(np.clip(rng.uniform(0.20, 0.32) / max(0.35, bh), 0.66, 0.86))
            else:
                scale_out = float(rng.uniform(0.84, 0.98))
            aug = optical_step_back_224(aug, scale_out)
            zoom = max(0.55, base_zoom * scale_out)
            h_px = 224
            nh = max(64, min(h_px, int(round(h_px * scale_out))))
            pad_top_norm = max(0.0, float(int(round((h_px - nh) * 0.62))) / float(h_px))
            bh = float(np.clip(bh * scale_out, 0.16, 0.35))
            foot_y = float(np.clip(pad_top_norm + foot_y * scale_out, 0.58, 0.94))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.22, 0.82))
            cx = float(np.clip(0.5 + (cx - 0.5) * scale_out, 0.22, 0.78))
            contact_xy = [
                float(np.clip(0.5 + (float(contact_xy[0]) - 0.5) * scale_out, 0.12, 0.88)),
                float(np.clip(pad_top_norm + float(contact_xy[1]) * scale_out, 0.20, 0.95)),
            ]
            ref_t[0] = float(np.clip(0.5 + (float(ref_t[0]) - 0.5) * scale_out, 0.08, 0.92))
            ref_t[1] = float(np.clip(pad_top_norm + float(ref_t[1]) * scale_out, 0.48, 0.95))
            ref_t[2] = float(np.clip(float(ref_t[2]) * scale_out, 0.01, 0.90))
            preserve_real_gt_flag = bool(base_rec.get("is_real_human_gt"))
        elif target_scene == "mirror_elevator_indoor":
            if target_scale == "FULL_BODY":
                rel_zoom = float(rng.uniform(1.0, 1.28))
                aug = optical_center_crop_224(aug, rel_zoom)
                zoom = base_zoom * rel_zoom
                foot_y = float(rng.uniform(0.85, 0.965))
                bh = float(
                    np.clip(
                        (bh if not render_natural_mirror_frame else 0.48) * rel_zoom * rng.uniform(0.92, 1.06),
                        0.36,
                        0.72,
                    )
                )
                cx = float(rng.uniform(0.45, 0.55))
                cy = float(np.clip(foot_y - 0.5 * bh, 0.28, 0.74))
                contact_xy = [cx, foot_y]
            else:
                rel_zoom = float(rng.uniform(1.54, 1.90))
                aug = optical_center_crop_224(aug, rel_zoom)
                zoom = max(1.60, base_zoom * rel_zoom)
                foot_y = 0.985
                bh = float(rng.uniform(0.58, 0.76))
                cx = float(rng.uniform(0.45, 0.55))
                cy = float(np.clip(foot_y - 0.5 * bh, 0.54, 0.72))
                contact_xy = [cx, 0.985]
        elif target_scale == "HALF_BODY" and str(base_rec["shot_scale"]) == "FULL_BODY":
            rel_zoom = float(rng.uniform(1.30, 1.58))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = max(1.18, base_zoom * rel_zoom)
            bh = float(np.clip(max(bh * rel_zoom, 0.52), 0.52, 0.78))
            foot_y = 0.982
            cy = float(np.clip(foot_y - 0.5 * bh, 0.44, 0.72))
            cx = float(np.clip(0.5 + (cx - 0.5) * rel_zoom, 0.20, 0.80))
            contact_xy = [
                float(np.clip(0.5 + (float(contact_xy[0]) - 0.5) * rel_zoom, 0.08, 0.92)),
                float(np.clip(0.5 + (float(contact_xy[1]) - 0.5) * rel_zoom, 0.12, 0.98)),
            ]
        elif target_scale == "PORTRAIT_CLOSEUP" and str(base_rec["shot_scale"]) != "PORTRAIT_CLOSEUP":
            rel_zoom = float(rng.uniform(1.60, 1.98))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = max(1.65, base_zoom * rel_zoom)
            bh = float(np.clip(max(bh * rel_zoom, 0.64), 0.62, 0.84))
            foot_y = 0.985
            cy = float(np.clip(foot_y - 0.5 * bh, 0.50, 0.72))
            cx = float(np.clip(0.5 + (cx - 0.5) * rel_zoom, 0.24, 0.76))
            contact_xy = [cx, 0.98]
        else:
            rel_zoom = float(rng.uniform(1.0, 1.10))
            aug = optical_center_crop_224(aug, rel_zoom)
            zoom = base_zoom * rel_zoom
            bh = float(np.clip(bh * rel_zoom, 0.16, 0.90))
            cy = float(np.clip(foot_y - 0.5 * bh, 0.16, 0.84))
            preserve_real_gt_flag = bool(base_rec.get("is_real_human_gt"))

        alpha = float(rng.uniform(0.91, 1.11))
        beta = float(rng.uniform(-8.0, 8.0))
        aug = np.clip(aug.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        flip_h = bool(rng.random() < 0.50)
        if flip_h:
            aug = cv2.flip(aug, 1)
            cx = round(1.0 - cx, 5)
            contact_xy[0] = round(1.0 - float(contact_xy[0]), 5)
            ref_t[0] = round(1.0 - float(ref_t[0]), 5)

        if apply_pinterest_harmony_anchor and not preserve_real_gt_flag:
            pleasing_cx, h_score, h_reason = compute_pinterest_pleasing_anchor_224(
                bgr224=aug,
                scene_class=target_scene,
                base_cx=cx,
                foot_y=foot_y,
                body_h=bh,
            )
            cx = pleasing_cx
            contact_xy[0] = pleasing_cx
        else:
            h_score = float(base_rec.get("harmony_score_target", 0.80))
            h_reason = str(base_rec.get("harmony_reason", "preserved"))

        synth_counter += 1
        sid = str(base_rec["source_image_id"])
        sample_id = f"{sid}_v18_{synth_counter:05d}"
        rel_path = f"samples/train/{sample_id}.jpg"
        cv2.imwrite(str(data_dir / rel_path), aug, [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY])

        new_r = dict(base_rec)
        new_r["sample_id"] = sample_id
        new_r["image_rel_path"] = rel_path
        new_r["is_real_human_gt"] = preserve_real_gt_flag
        new_r["is_v16_synth"] = True
        new_r["is_v17_synth"] = True
        new_r["is_v18_synth"] = True
        new_r["scene_class"] = target_scene
        new_r["scene_index"] = int(taxonomy.scene_to_index[target_scene])
        new_r["subject_group"] = target_group
        new_r["subject_group_code"] = int(taxonomy.subject_groups[target_group])
        new_r["shot_scale"] = target_scale
        new_r["shot_scale_index"] = int(taxonomy.shot_scales[target_scale]["index"])
        shot_hint = float(taxonomy.shot_scales[target_scale]["hint_code"])

        cx_c, cy_c, bh_c = clamp_anchor_target((cx, cy, bh))
        pitch_deg = float(base_rec.get("applied_pitch_deg", 0.0)) + float(rng.uniform(-1.8, 1.8))
        roll_deg = (
            -float(base_rec.get("applied_roll_deg", 0.0))
            if flip_h
            else float(base_rec.get("applied_roll_deg", 0.0))
        )

        refs16 = list(base_rec["ref_anchor_multi_hot"])
        if target_scene == "mirror_elevator_indoor" or render_natural_mirror_frame:
            refs16[14] = 1.0
        ref_t[3] = round(float(np.clip((bh_c - 0.15) / 0.80, 0.0, 1.0)), 5)
        dist_m = float(np.clip((1.04 * 1.66 * max(0.55, zoom)) / max(0.14, bh_c), 1.0, 12.0))
        ref_t[5] = round(float(np.clip((dist_m - 1.0) / 11.0, 0.01, 0.99)), 5)
        new_r["ref_anchor_multi_hot"] = refs16
        new_r["has_metric_ref"] = max(float(base_rec.get("has_metric_ref", 0.0)), 1.0 if sum(refs16) > 0.5 else 0.0)

        objs_map, areas_map = _extract_objs_and_areas(teacher_by_sid.get(sid, {}))
        pose_mh, prim_idx = compute_v18_pose_targets(
            taxonomy=taxonomy,
            pose_id_to_idx=pose_id_to_idx,
            scene_class=target_scene,
            subject_group=target_group,
            shot_scale=target_scale,
            refs16=refs16,
            strong_objs=objs_map,
            obj_areas=areas_map,
            body_h=bh_c,
            zoom_ratio=zoom,
            rng=rng,
            preferred_pose_id=preferred_pose_id,
        )
        pmeta = poses_by_idx[prim_idx]
        ideal_pitch = 0.5 * (float(pmeta["ideal_pitch_range_deg"][0]) + float(pmeta["ideal_pitch_range_deg"][1]))
        ideal_zoom = float(
            np.clip(
                0.5 * (float(pmeta["ideal_zoom_range"][0]) + float(pmeta["ideal_zoom_range"][1])),
                0.5,
                2.8,
            )
        )
        new_r["pose_multi_hot"] = pose_mh
        new_r["primary_pose_index"] = prim_idx
        new_r["filter_index"] = assign_v18_filter_index(aug, target_scene, target_scale, rng)
        new_r["applied_pitch_deg"] = round(pitch_deg, 4)
        new_r["applied_roll_deg"] = round(roll_deg, 4)
        new_r["applied_zoom_ratio"] = round(zoom, 4)
        new_r["telemetry"] = build_telemetry(
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            zoom_ratio=zoom,
            subject_group_code=int(new_r["subject_group_code"]),
            shot_scale_hint=shot_hint,
        )
        new_r["camera_reg_target"] = [
            round(float(ideal_pitch - pitch_deg), 4),
            round(float(-roll_deg), 4),
            round(float(math.log2(ideal_zoom / max(0.25, zoom))), 4),
            round(cx_c, 5),
            round(cy_c, 5),
            round(bh_c, 5),
        ]
        new_r["foot_y_target"] = round(float(np.clip(cy_c + 0.5 * bh_c, 0.52, 0.985)), 5)
        new_r["body_h_target"] = round(bh_c, 5)
        new_r["contact_xy_target"] = [round(float(contact_xy[0]), 5), round(float(contact_xy[1]), 5)]
        new_r["metric_ref_target"] = ref_t
        new_r["harmony_score_target"] = h_score
        new_r["harmony_reason"] = h_reason
        return new_r

    # Pass A: Balance all 21 Scenes (with extra focus on `mountain_scenic_view`, `garden_flowers`, `cafe_table`, `railing_balcony`, `indoor_window`, plus core v17 hard scenes!)
    scene_counts = Counter(str(r["scene_class"]) for r in train_rows)
    added_rows: list[dict[str, Any]] = []
    groups_cycle = ("HER", "HIM", "DUO", "CREW")
    female_scenic_groups = ("HER", "HER", "DUO", "HIM", "HER", "CREW")
    scales_cycle = ("FULL_BODY", "FULL_BODY", "FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP")
    hard_minority_scenes = {
        "mountain_scenic_view": 1750,
        "garden_flowers": 1750,
        "cafe_table": 1750,
        "railing_balcony": 1650,
        "indoor_window": 1650,
        "stairs_steps": 1450,
        "bookstore_workspace": 1550,
        "rooftop_skyline": 1450,
        "tree_pole_pillar": 1450,
        "doorway_shopfront": 1450,
        "mirror_elevator_indoor": 1450,
        "crosswalk_intersection": 1300,
        "vehicle_motorbike_side": 1550,
        "corridor_arch": 1300,
    }

    for sc in SCENE_CLASSES:
        target_cnt = max(min_scene_train_samples, hard_minority_scenes.get(sc, min_scene_train_samples))
        need = max(0, target_cnt - scene_counts[sc])
        if need == 0:
            continue
        pool = list(by_scene_train.get(sc, []))
        if not pool and sc == "mirror_elevator_indoor":
            pool = list(indoor_glass_pool)
        if not pool and sc == "mountain_scenic_view":
            pool = list(by_scene_train.get("park_foliage", []))
        if not pool:
            continue
        is_scenic_focus = sc in {
            "mountain_scenic_view",
            "garden_flowers",
            "cafe_table",
            "railing_balcony",
            "indoor_window",
        }
        for k in range(need):
            grp = (
                female_scenic_groups[k % len(female_scenic_groups)]
                if is_scenic_focus
                else groups_cycle[k % len(groups_cycle)]
            )
            if sc == "mirror_elevator_indoor":
                scl = "FULL_BODY" if (k % 20) < 12 else "HALF_BODY"
                if real_mirror_only_pool and (rng.random() < 0.75 or not indoor_glass_pool):
                    base_r = real_mirror_only_pool[int(rng.integers(0, len(real_mirror_only_pool)))]
                    use_frame = False
                else:
                    base_r = indoor_glass_pool[int(rng.integers(0, len(indoor_glass_pool)))]
                    use_frame = True
                far_step = False
            elif sc in {"bookstore_workspace", "indoor_window"}:
                base_r = pool[int(rng.integers(0, len(pool)))]
                scl = "HALF_BODY" if (k % 5) < 3 else ("FULL_BODY" if (k % 5) == 3 else "PORTRAIT_CLOSEUP")
                use_frame = False
                far_step = False
            else:
                base_r = pool[int(rng.integers(0, len(pool)))]
                scl = scales_cycle[k % len(scales_cycle)]
                use_frame = False
                far_step = (scl == "FULL_BODY") and (k % 3 == 0)
            cloned = _clone_v18_train_sample(
                base_rec=base_r,
                target_scene=sc,
                target_group=grp,
                target_scale=scl,
                render_natural_mirror_frame=use_frame,
                force_far_step_back=far_step,
                apply_pinterest_harmony_anchor=is_scenic_focus,
            )
            if cloned is not None:
                added_rows.append(cloned)
                scene_counts[sc] += 1

    # Pass B: Dedicated FAR (`5-9m`, `bh in [0.16, 0.34]`) & Bicycle Ruler Mining (preserving v17 scale mastery!)
    far_candidates = (
        far_real_human_pool
        + mountain_scenic_pool
        + floral_branch_pool
        + tree_pole_train_pool
        + scooter_train_pool
        + bike_train_pool
        + stairs_train_pool
    )
    if far_candidates:
        for k in range(1500):
            base_r = far_candidates[int(rng.integers(0, len(far_candidates)))]
            sc = str(base_r["scene_class"])
            grp = str(base_r["subject_group"]) if base_r.get("is_real_human_gt") else groups_cycle[k % 4]
            cloned = _clone_v18_train_sample(
                base_rec=base_r,
                target_scene=sc,
                target_group=grp,
                target_scale="FULL_BODY",
                force_far_step_back=True,
                apply_pinterest_harmony_anchor=sc in {"mountain_scenic_view", "garden_flowers", "railing_balcony"},
            )
            if cloned is not None:
                added_rows.append(cloned)

    if bike_train_pool:
        for k in range(420):
            base_r = bike_train_pool[int(rng.integers(0, len(bike_train_pool)))]
            grp = "HER" if (k % 3) < 2 else "HIM"
            pref = "her_bicycle_basket_stand" if grp == "HER" else "him_scooter_lean_casual"
            cloned = _clone_v18_train_sample(
                base_rec=base_r,
                target_scene="vehicle_motorbike_side",
                target_group=grp,
                target_scale="FULL_BODY",
                preferred_pose_id=pref,
                force_far_step_back=(k % 3 == 0),
            )
            if cloned is not None:
                cloned["ref_anchor_multi_hot"][8] = 1.0
                added_rows.append(cloned)

    # Pass C: Top up ALL 88 poses to >= `min_pose_train_samples` (`880`), strictly matching `shot_scale`!
    pose_counts: Counter[int] = Counter()
    for r in train_rows + added_rows:
        for pi, flag in enumerate(r["pose_multi_hot"]):
            if flag > 0.5:
                pose_counts[int(pi)] += 1

    dedicated_pool_by_pose: dict[str, tuple[list[dict[str, Any]], str]] = {
        # 8 New v18 Pinterest Female/Couple View-Cafe, Floral & Mountain Poses (`80..87`)
        "her_cafe_terrace_mountain_gaze": (
            mountain_terrace_pool or mountain_scenic_pool or railing_sea_train_pool,
            "mountain_scenic_view",
        ),
        "her_mountain_railing_back_look": (
            mountain_terrace_pool or mountain_scenic_pool or railing_sea_train_pool,
            "mountain_scenic_view",
        ),
        "her_cafe_garden_chair_chill": (
            garden_chair_cafe_pool or chair_table_train_pool,
            "cafe_table",
        ),
        "her_cafe_window_cup_daydream": (
            cafe_window_pool or chair_table_train_pool,
            "indoor_window",
        ),
        "her_floral_branch_gentle_touch": (
            floral_branch_pool or courtyard_plant_pool,
            "garden_flowers",
        ),
        "her_bouquet_sun_shield_smile": (
            floral_branch_pool or mountain_scenic_pool,
            "garden_flowers",
        ),
        "her_hillside_meadow_dress_breeze": (
            mountain_scenic_pool or floral_branch_pool,
            "mountain_scenic_view",
        ),
        "duo_mountain_cafe_balcony_chill": (
            mountain_terrace_pool or mountain_scenic_pool or railing_sea_train_pool,
            "mountain_scenic_view",
        ),
        # Core v14-v17 specialist poses preserved
        "her_flower_crouch_touch": (floral_branch_pool or courtyard_plant_pool, "garden_flowers"),
        "her_flower_smell_closeup": (floral_branch_pool or courtyard_plant_pool, "garden_flowers"),
        "her_window_daydream": (cafe_window_pool or indoor_glass_pool, "indoor_window"),
        "her_cafe_hold_cup": (chair_table_train_pool or cafe_window_pool, "cafe_table"),
        "her_car_hood_casual_lean": (car_train_pool, "vehicle_motorbike_side"),
        "her_car_window_portrait": (car_train_pool, "vehicle_motorbike_side"),
        "him_car_hood_casual_lean": (car_train_pool, "vehicle_motorbike_side"),
        "him_car_window_portrait": (car_train_pool, "vehicle_motorbike_side"),
        "duo_car_side_lean": (car_train_pool, "vehicle_motorbike_side"),
        "her_bicycle_basket_stand": (bike_train_pool, "vehicle_motorbike_side"),
        "her_scooter_side_stand_far": (scooter_train_pool or car_train_pool, "vehicle_motorbike_side"),
        "him_scooter_lean_casual": (scooter_train_pool or car_train_pool, "vehicle_motorbike_side"),
        "her_motorbike_hip_lean": (scooter_train_pool, "vehicle_motorbike_side"),
        "him_motorbike_sit_cool": (scooter_train_pool, "vehicle_motorbike_side"),
        "her_cafe_chair_table_sit": (chair_table_train_pool, "cafe_table"),
        "him_cafe_chair_table_sit": (chair_table_train_pool, "cafe_table"),
        "duo_cafe_table_chat": (chair_table_train_pool, "cafe_table"),
        "him_sidewalk_stool_coffee": (low_stool_train_pool, "cafe_table"),
        "her_sidewalk_stool_coffee": (low_stool_train_pool, "cafe_table"),
        "duo_sidewalk_stool_chat": (low_stool_train_pool, "cafe_table"),
        "her_courtyard_plant_stand": (courtyard_plant_pool, "garden_flowers"),
        "crew_cafe_patio_gather": (courtyard_plant_pool or chair_table_train_pool, "cafe_table"),
        "her_railing_sea_breeze": (railing_sea_train_pool, "waterfront_beach"),
        "her_rooftop_breeze_arms": (rooftop_train_pool or railing_sea_train_pool, "rooftop_skyline"),
        "him_rooftop_railing_lean": (rooftop_train_pool or railing_sea_train_pool, "rooftop_skyline"),
        "her_reading_book_cafe": (bookstore_train_pool or chair_table_train_pool, "bookstore_workspace"),
        "him_bookstore_browse": (bookstore_train_pool or chair_table_train_pool, "bookstore_workspace"),
        "her_stairs_walk_up_back": (stairs_train_pool, "stairs_steps"),
        "her_stairs_sit_knees": (stairs_train_pool, "stairs_steps"),
        "him_stairs_elbow_knee": (stairs_train_pool, "stairs_steps"),
        "crew_stairs_sit_tier": (stairs_train_pool, "stairs_steps"),
        "her_tree_trunk_peek": (tree_pole_train_pool, "tree_pole_pillar"),
        "her_tree_pole_lean": (tree_pole_train_pool, "tree_pole_pillar"),
        "him_tree_pole_lean": (tree_pole_train_pool, "tree_pole_pillar"),
        "her_doorway_peek_lean": (doorway_train_pool, "doorway_shopfront"),
        "him_doorway_frame_lean": (doorway_train_pool, "doorway_shopfront"),
        "her_crosswalk_stride": (by_scene_train["crosswalk_intersection"], "crosswalk_intersection"),
        "him_crosswalk_stride": (by_scene_train["crosswalk_intersection"], "crosswalk_intersection"),
        "her_mirror_phone_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "him_mirror_casual_fit": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "duo_mirror_ootd_selfie": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "her_mirror_standing_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "him_mirror_standing_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
        "duo_mirror_standing_ootd": (real_mirror_only_pool or indoor_glass_pool, "mirror_elevator_indoor"),
    }

    far_specialist_poses = {
        "her_scooter_side_stand_far",
        "him_scooter_lean_casual",
        "her_mountain_railing_back_look",
        "her_hillside_meadow_dress_breeze",
        "duo_mountain_cafe_balcony_chill",
    }
    v18_new_poses = {
        "her_cafe_terrace_mountain_gaze",
        "her_mountain_railing_back_look",
        "her_cafe_garden_chair_chill",
        "her_cafe_window_cup_daydream",
        "her_floral_branch_gentle_touch",
        "her_bouquet_sun_shield_smile",
        "her_hillside_meadow_dress_breeze",
        "duo_mountain_cafe_balcony_chill",
    }

    for pmeta in taxonomy.poses:
        pidx = int(pmeta["index"])
        pid = str(pmeta["id"])
        pose_target_min = max(min_pose_train_samples, 1150 if pid in v18_new_poses else min_pose_train_samples)
        need = max(0, pose_target_min - pose_counts[pidx])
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
            is_mirror_pose = "mirror" in pid
            if is_mirror_pose and real_mirror_only_pool and rng.random() < 0.75:
                base_r = real_mirror_only_pool[int(rng.integers(0, len(real_mirror_only_pool)))]
                tgt_sc = "mirror_elevator_indoor"
                use_frame = False
            elif is_mirror_pose and indoor_glass_pool:
                base_r = indoor_glass_pool[int(rng.integers(0, len(indoor_glass_pool)))]
                tgt_sc = "mirror_elevator_indoor"
                use_frame = True
            else:
                base_r = cand_pool[int(rng.integers(0, len(cand_pool)))]
                if pid in v18_new_poses and len(compat) > 1 and (k % 3 == 2):
                    # Expose v18 poses across all their compatible scenes (`cafe_table`, `railing_balcony`, `mountain_scenic_view`, etc.)
                    tgt_sc = (
                        str(base_r["scene_class"])
                        if str(base_r["scene_class"]) in compat
                        else compat[k % len(compat)]
                    )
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
                use_frame = False
            force_far = (
                (pid in {"her_scooter_side_stand_far", "him_scooter_lean_casual"})
                or (pid in far_specialist_poses and k % 2 == 0)
                or (scl == "FULL_BODY" and k % 5 == 0 and not is_mirror_pose)
            )
            cloned = _clone_v18_train_sample(
                base_rec=base_r,
                target_scene=tgt_sc,
                target_group=grp,
                target_scale=scl,
                preferred_pose_id=pid,
                render_natural_mirror_frame=use_frame,
                force_far_step_back=force_far,
                apply_pinterest_harmony_anchor=(pid in v18_new_poses),
            )
            if cloned is not None:
                added_rows.append(cloned)
                for pi, flag in enumerate(cloned["pose_multi_hot"]):
                    if flag > 0.5:
                        pose_counts[int(pi)] += 1

    final_train = train_rows + added_rows

    # Strictly verify zero source_image_id leakage across ALL 4 manifests!
    assert_no_group_leakage(final_train, val_rows, test_rows)
    if cc_test_scenic_rows:
        assert_no_group_leakage(final_train, val_rows, cc_test_scenic_rows)
        test_ids = {str(r["source_image_id"]) for r in test_rows}
        scenic_test_ids = {str(r["source_image_id"]) for r in cc_test_scenic_rows}
        assert not (test_ids & scenic_test_ids), "Overlap between test.jsonl and test_v18_scenic.jsonl!"

    q_train = validate_v15_manifest_quality(final_train, "train")
    q_val = validate_v15_manifest_quality(val_rows, "val")
    q_test = validate_v15_manifest_quality(test_rows, "test")
    q_test_scenic = (
        validate_v15_manifest_quality(cc_test_scenic_rows, "test_v18_scenic")
        if cc_test_scenic_rows
        else {"status": "empty"}
    )

    _write_jsonl(manifests_dir / "train.jsonl", final_train)
    _write_jsonl(manifests_dir / "val.jsonl", val_rows)
    _write_jsonl(manifests_dir / "test.jsonl", test_rows)
    if cc_val_rows:
        _write_jsonl(manifests_dir / "val_v18_scenic.jsonl", cc_val_rows)
    if cc_test_scenic_rows:
        _write_jsonl(manifests_dir / "test_v18_scenic.jsonl", cc_test_scenic_rows)

    _ = load_manifest(manifests_dir / "train.jsonl")
    _ = load_manifest(manifests_dir / "val.jsonl")
    _ = load_manifest(manifests_dir / "test.jsonl")
    if cc_test_scenic_rows:
        _ = load_manifest(manifests_dir / "test_v18_scenic.jsonl")

    def _pose_dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnts = np.zeros(len(POSE_CLASSES), dtype=np.int64)
        for row in rows:
            cnts += (np.asarray(row["pose_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)
        return {POSE_CLASSES[i]: int(cnts[i]) for i in range(len(POSE_CLASSES))}

    def _ref_dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        cnts = np.zeros(len(REF_ANCHOR_CLASSES), dtype=np.int64)
        for row in rows:
            cnts += (np.asarray(row["ref_anchor_multi_hot"], dtype=np.float32) > 0.5).astype(np.int64)
        return {REF_ANCHOR_CLASSES[i]: int(cnts[i]) for i in range(len(REF_ANCHOR_CLASSES))}

    train_pose_dist = _pose_dist(final_train)
    far_train_cnt = sum(1 for r in final_train if float(r["camera_reg_target"][5]) < 0.35)
    mid_train_cnt = sum(1 for r in final_train if 0.35 <= float(r["camera_reg_target"][5]) <= 0.55)
    near_train_cnt = sum(1 for r in final_train if float(r["camera_reg_target"][5]) > 0.55)

    eda_summary = {
        "version": "v18_pinterest_scenic_harmony_21scenes_88poses_16rulers",
        "num_scenes": len(SCENE_CLASSES),
        "num_poses": len(POSE_CLASSES),
        "num_ref_rulers": len(REF_ANCHOR_CLASSES),
        "zero_group_leakage_verified": True,
        "wikimedia_cc_scenic_crawl": {
            "unique_cc_photos_fetched": len(cc_scenic_photos),
            "by_scene": dict(Counter(str(r["scene_class"]) for r in cc_scenic_photos)),
            "split_unique_photos": {
                "train": len(cc_train_srcs),
                "val": len(cc_val_srcs),
                "test_v18_scenic": len(cc_test_srcs),
            },
            "split_manifest_rows": {
                "train": len(cc_train_rows),
                "val": len(cc_val_rows),
                "test_v18_scenic": len(cc_test_scenic_rows),
            },
        },
        "pinterest_harmony_supervision": {
            "empty_scene_rows_reanchored_to_thirds": harmony_reanchored_count,
        },
        "quality_audit": {
            "train": q_train,
            "val": q_val,
            "test": q_test,
            "test_v18_scenic": q_test_scenic,
        },
        "counts": {
            "train_base_plus_cc": len(train_rows),
            "train_synthesized_v18": len(added_rows),
            "train_total": len(final_train),
            "train_depth_buckets": {
                "FAR_lt_035": far_train_cnt,
                "MID_035_055": mid_train_cnt,
                "NEAR_gt_055": near_train_cnt,
            },
            "val_core": len(val_rows_core),
            "val_total": len(val_rows),
            "test_longitudinal_total": len(test_rows),
            "test_v18_scenic_total": len(cc_test_scenic_rows),
            "test_real_human_gt_untouched": sum(1 for r in test_rows if r.get("is_real_human_gt")),
            "avg_pose_positives_train": round(float(np.mean([sum(r["pose_multi_hot"]) for r in final_train])), 3),
            "avg_pose_positives_test": round(float(np.mean([sum(r["pose_multi_hot"]) for r in test_rows])), 3),
        },
        "scene_distribution_train": {
            sc: sum(1 for r in final_train if r["scene_class"] == sc) for sc in SCENE_CLASSES
        },
        "ref_ruler_distribution_train": _ref_dist(final_train),
        "v18_new_8_poses_train_counts": {
            pid: train_pose_dist[pid] for pid in POSE_CLASSES[80:]
        },
        "pose_coverage_train": {
            "min_pose": min(train_pose_dist.items(), key=lambda kv: kv[1]),
            "max_pose": max(train_pose_dist.items(), key=lambda kv: kv[1]),
            "bottom_10": sorted(train_pose_dist.items(), key=lambda kv: kv[1])[:10],
        },
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_summary = artifacts_dir / "data_eda_v18_summary.json"
    out_summary.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Saved v18 dataset summary to %s", out_summary)
    return eda_summary


if __name__ == "__main__":
    summary = build_v18_dataset()
    print(json.dumps(summary["wikimedia_cc_scenic_crawl"], indent=2))
    print(json.dumps(summary["counts"], indent=2))
    print("v18 new 8 poses:", json.dumps(summary["v18_new_8_poses_train_counts"], indent=2))
    print("Train pose min/max:", summary["pose_coverage_train"]["min_pose"], summary["pose_coverage_train"]["max_pose"])
