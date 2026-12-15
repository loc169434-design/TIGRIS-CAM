"""Step 06: Fetch open-license (CC) pose/portrait photos from Openverse and optional CC tutorials from YouTube.

Tải dữ liệu ảnh có người tạo dáng theo giấy phép mở Creative Commons (Openverse API) và tùy chọn
video hướng dẫn chụp ảnh/tạo dáng giấy phép Creative Commons trên YouTube (`yt-dlp`), kèm bộ lọc
chất lượng bố cục MediaPipe ("4 NÊN - 4 TRÁNH") và xuất bảng ghi công `attribution.jsonl` / CSV.

Usage:
    uv run --no-sync python -m data_synth.06_fetch_open_license_media --per-scene-target 40
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import subprocess
import urllib.parse
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.paths import ML_TRAINING_ROOT, REPO_ROOT
from common.timing import ElapsedLogger
from data_synth.core import (
    DEFAULT_DATA_DIR,
    DEFAULT_TAXONOMY_PATH,
    Taxonomy,
    compute_dhash_bgr,
    dhash_hamming_distance,
    load_taxonomy,
)

vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")

PoliteRateLimiter = vn_mod.PoliteRateLimiter
_create_http_session = vn_mod._create_http_session
_decode_and_validate_photo = vn_mod._decode_and_validate_photo
_request_with_backoff = vn_mod._request_with_backoff
is_clean_scene_text = vn_mod.is_clean_scene_text
strip_accents_lower = vn_mod.strip_accents_lower

LOGGER = ElapsedLogger("tigris.data_synth.open_license")

OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
DEFAULT_OPEN_MEDIA_DIR = DEFAULT_DATA_DIR / "open_media"
DEFAULT_V4_ARTIFACTS_DIR = ML_TRAINING_ROOT / "artifacts" / "v4_windows"
DEFAULT_POSE_TASK_PATH = (
    REPO_ROOT / "app" / "src" / "main" / "assets" / "ml" / "pose_landmarker_lite.task"
)
DEFAULT_LICENSES = "cc0,pdm,by,by-sa"
MIN_PERSON_HEIGHT_RATIO = 0.30
MAX_PERSON_HEIGHT_RATIO = 0.90

# MediaPipe BlazePose landmark indices used for visibility & bounding box checks.
_MP_SHOULDER_INDICES: tuple[int, int] = (11, 12)
_MP_HIP_INDICES: tuple[int, int] = (23, 24)
_MP_BODY_INDICES: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

# 12 TIGRIS scene classes -> expanded Openverse queries (~10/scene) prioritizing scarce pose scenes.
PEOPLE_SCENE_QUERIES: dict[str, tuple[str, ...]] = {
    "cafe_table": (
        "portrait woman cafe vietnam",
        "woman drinking coffee cafe asia",
        "couple coffee shop vietnam",
        "portrait cafe saigon hanoi",
        "person sitting cafe table coffee",
        "asian woman portrait cafe table",
        "man portrait coffee shop",
        "friends group cafe table",
        "woman sitting coffee shop portrait",
        "cafe portrait vietnam coffee",
    ),
    "stairs_steps": (
        "woman sitting stairs portrait",
        "portrait stairs hoi an vietnam",
        "person walking steps temple asia",
        "girl sitting steps outdoor portrait",
        "couple stairs portrait outdoor",
        "asian woman portrait stairs",
        "man portrait sitting stairs",
        "friends group stairs steps",
        "woman standing staircase portrait",
        "portrait steps architecture outdoor",
    ),
    "ledge_bench": (
        "woman sitting bench park vietnam",
        "person sitting park bench portrait",
        "couple sitting bench garden",
        "man sitting wooden bench outdoor",
        "portrait sitting bench asia",
        "asian woman portrait park bench",
        "couple photo park bench",
        "friends group sitting bench",
        "woman sitting stone bench outdoor",
        "man portrait park bench",
    ),
    "railing_balcony": (
        "woman leaning railing balcony portrait",
        "portrait balcony vietnam",
        "person bridge railing view asia",
        "woman balcony view portrait",
        "couple leaning railing bridge",
        "asian woman portrait balcony railing",
        "man portrait leaning railing",
        "couple photo balcony terrace",
        "woman leaning handrail bridge",
        "friends group balcony overlook",
    ),
    "street_walkway": (
        "street portrait hanoi vietnam",
        "ao dai street hoi an",
        "woman walking street saigon",
        "street portrait woman asia",
        "man walking city street portrait",
        "asian woman portrait street",
        "couple photo street walk",
        "friends group walking street",
        "man portrait urban street",
        "street fashion portrait asia",
    ),
    "wall_facade": (
        "portrait yellow wall hoi an",
        "woman standing wall facade portrait",
        "ao dai wall hoi an",
        "street style portrait wall",
        "man standing building facade",
        "asian woman portrait wall facade",
        "couple photo brick wall",
        "man portrait building wall",
        "friends group street wall",
        "woman standing wooden door wall",
    ),
    "park_foliage": (
        "portrait woman park trees vietnam",
        "woman garden foliage portrait asia",
        "couple park trees outdoor",
        "portrait forest dalat pine",
        "person standing green park",
        "asian woman portrait park garden",
        "man portrait park trees",
        "friends group park outdoor",
        "couple photo garden trees",
        "woman portrait botanical garden",
    ),
    "waterfront_beach": (
        "portrait woman beach vietnam",
        "woman beach nha trang phu quoc",
        "couple beach sunset portrait",
        "person walking riverfront asia",
        "woman standing lake bridge vietnam",
        "asian woman portrait beach",
        "man portrait ocean beach",
        "friends group beach sea",
        "couple photo riverfront pier",
        "woman portrait sea coast",
    ),
    "indoor_window": (
        "window light portrait woman",
        "woman looking out window portrait",
        "indoor window portrait vietnam",
        "man standing by window portrait",
        "girl cafe window natural light",
        "asian woman portrait window light",
        "couple photo indoor window",
        "man portrait natural light window",
        "woman sitting by window indoor",
        "natural light portrait glass window",
    ),
    "corridor_arch": (
        "portrait woman corridor arch",
        "woman walking temple gate vietnam",
        "person standing archway corridor",
        "ao dai pagoda gate vietnam",
        "portrait hallway architecture",
        "asian woman portrait archway corridor",
        "couple photo archway corridor",
        "man portrait corridor hallway",
        "friends group colonnade arch",
        "woman standing temple archway",
    ),
    "night_city": (
        "night portrait street neon asia",
        "woman night lantern hoi an",
        "night street portrait saigon",
        "couple night city lights",
        "portrait evening street lights",
        "asian woman portrait night street",
        "man portrait night city",
        "friends group night street",
        "woman portrait neon lights night",
        "couple photo night lantern street",
    ),
    "open_plaza": (
        "portrait walking street saigon hanoi",
        "group friends outdoor plaza",
        "woman standing courtyard square vietnam",
        "couple walking city square",
        "friends standing together outdoor",
        "asian woman portrait city plaza",
        "man portrait city square",
        "couple photo public plaza",
        "friends group city square",
        "portrait courtyard plaza asia",
    ),
    "tree_pole_pillar": (
        "portrait leaning against tree",
        "woman leaning tree trunk portrait",
        "man leaning tree outdoor portrait",
        "street portrait leaning pole",
        "portrait lamp post street",
        "man standing beside street pole",
        "woman standing tree trunk park",
        "portrait leaning pillar column",
        "asian portrait tree trunk outdoor",
        "couple leaning tree trunk park",
        "street fashion utility pole",
        "full body portrait tree trunk",
    ),
    "doorway_shopfront": (
        "woman standing cafe doorway portrait",
        "portrait wooden door shopfront",
        "street style cafe entrance door",
        "man leaning doorway frame outdoor",
        "asian woman shopfront doorway",
        "couple standing cafe doorway",
        "portrait boutique entrance door",
        "woman peeking wooden door cafe",
        "man standing shopfront doorway",
        "vintage cafe doorway street portrait",
    ),
    "vehicle_motorbike_side": (
        "woman posing vintage scooter street",
        "portrait leaning car window street",
        "woman vintage bicycle flower shop",
        "man sitting motorbike street portrait",
        "editorial car photoshoot street style",
        "woman leaning vintage car door",
        "portrait Vespa scooter sidewalk vietnam",
        "couple standing beside vintage car",
        "woman bicycle flower basket street",
        "man leaning classic car fender",
    ),
    "crosswalk_intersection": (
        "woman walking crosswalk city street",
        "street fashion pedestrian crossing",
        "man walking zebra crossing urban",
        "couple walking crosswalk street",
        "friends crossing city intersection",
        "asian woman street crosswalk ootd",
        "portrait walking pedestrian crossing",
        "man street style intersection walk",
        "group friends walking zebra crossing",
        "urban street crosswalk fashion photo",
    ),
    "garden_flowers": (
        "woman flower garden portrait outdoor",
        "portrait bougainvillea flowers street",
        "girl smelling flowers garden",
        "couple flower park portrait",
        "asian woman botanical flowers",
        "woman crouching flower bed garden",
        "portrait spring blossoms park",
        "man standing flower garden outdoor",
        "friends flower garden portrait",
        "woman holding bouquet flower shop",
    ),
    "rooftop_skyline": (
        "woman rooftop skyline sunset portrait",
        "couple rooftop terrace city view",
        "man standing rooftop railing skyline",
        "friends rooftop sunset city",
        "portrait golden hour rooftop",
        "asian woman rooftop city overlook",
        "man leaning rooftop terrace evening",
        "couple sunset skyline balcony",
        "rooftop fashion portrait urban",
        "woman arms wide rooftop breeze",
    ),
    "mirror_elevator_indoor": (
        "woman mirror selfie outfit indoor",
        "man mirror outfit portrait",
        "couple mirror photo indoor",
        "street style mirror ootd",
        "elevator mirror fashion portrait",
        "asian woman mirror phone outfit",
        "man casual fit mirror selfie",
        "friends elevator mirror photo",
        "full length mirror outfit check",
        "cafe mirror reflection portrait",
    ),
    "bookstore_workspace": (
        "woman reading book cafe library",
        "man browsing bookstore shelves",
        "portrait laptop workspace coffee shop",
        "student reading library desk",
        "aesthetic bookstore portrait",
        "asian woman bookshop reading",
        "man working laptop cafe table",
        "couple bookstore shelves portrait",
        "cozy study desk coffee laptop",
        "woman holding open book library",
    ),
    "mountain_scenic_view": (
        "woman mountain view terrace portrait",
        "couple mountain overlook balcony",
        "asian woman hillside meadow dress",
        "portrait mountain valley da lat vietnam",
        "woman wooden railing mountain mist",
        "portrait sapa mountain terrace vietnam",
        "couple coffee terrace mountain view",
        "woman looking mountain landscape back",
        "hillside wildflower portrait woman",
        "mountain cafe balcony portrait asia",
    ),
    "festive_holiday_tet": (
        "ao dai tet vietnam portrait",
        "tet flower market vietnam",
        "christmas tree portrait woman",
        "couple christmas lights portrait",
        "vietnam lunar new year lanterns",
        "peach blossom tet portrait",
        "apricot blossom tet vietnam",
        "family portrait tet vietnam",
        "christmas cafe decor portrait",
        "hoi an red lanterns portrait",
    ),
}

YOUTUBE_CC_QUERIES: tuple[str, ...] = (
    "posing tutorial photography",
    "how to pose for photos",
    "portrait photography composition tutorial",
    "street portrait photography tips",
    "couple posing ideas",
    "group photo poses",
    "cách tạo dáng chụp ảnh",
    "hướng dẫn chụp ảnh đẹp bằng điện thoại",
)

_BOT_BLOCK_MARKERS: tuple[str, ...] = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you’re not a bot",
    "confirm you are not a bot",
    "use --cookies-from-browser",
    "http error 429",
    "too many requests",
)


def parse_allowed_licenses(licenses_csv: str) -> set[str]:
    """Parse comma-separated Openverse license codes into a normalized lowercase set."""
    return {tok.strip().lower() for tok in licenses_csv.split(",") if tok.strip()}


def filter_openverse_item(
    item: dict[str, Any],
    allowed_licenses: set[str],
) -> dict[str, Any] | None:
    """Validate Openverse API item license, maturity flag, thumbnail URL, and text cleanliness."""
    if bool(item.get("mature", False)):
        return None
    lic = str(item.get("license", "") or "").strip().lower()
    if not lic or (allowed_licenses and lic not in allowed_licenses):
        return None

    ov_id = str(item.get("id", "") or "").strip()
    thumb_url = str(item.get("thumbnail", "") or "").strip()
    if not ov_id or not thumb_url:
        return None

    title = str(item.get("title", "") or "")
    raw_tags = item.get("tags") or []
    tags = [str(t.get("name", "")) for t in raw_tags if isinstance(t, dict) and t.get("name")]
    combined_text = f"{title} " + " ".join(tags)
    if not is_clean_scene_text(combined_text):
        return None

    return {
        "id": ov_id,
        "title": title,
        "creator": str(item.get("creator", "") or ""),
        "license": lic,
        "license_version": str(item.get("license_version", "") or ""),
        "license_url": str(item.get("license_url", "") or ""),
        "foreign_landing_url": str(item.get("foreign_landing_url", "") or ""),
        "download_url": thumb_url,
        "tags": tags[:16],
    }


def filter_person_bboxes_by_height(
    bboxes_xyxy: list[list[float]],
    image_height: int,
    min_ratio: float = MIN_PERSON_HEIGHT_RATIO,
    max_ratio: float = MAX_PERSON_HEIGHT_RATIO,
) -> dict[str, Any]:
    """Pure check enforcing '4 NÊN - 4 TRÁNH' person framing scale (`min_ratio <= max_h/H <= max_ratio`)."""
    if image_height <= 0 or not bboxes_xyxy:
        return {"passed": False, "max_height_ratio": 0.0, "reason": "no_person"}

    ratios: list[float] = []
    for bb in bboxes_xyxy:
        y1 = max(0.0, min(float(image_height), float(bb[1])))
        y2 = max(0.0, min(float(image_height), float(bb[3])))
        if y2 > y1:
            ratios.append((y2 - y1) / float(image_height))

    if not ratios:
        return {"passed": False, "max_height_ratio": 0.0, "reason": "empty_bbox"}

    max_ratio_found = max(ratios)
    if max_ratio_found < min_ratio:
        return {
            "passed": False,
            "max_height_ratio": round(max_ratio_found, 4),
            "reason": "person_too_small",
        }
    if max_ratio_found > max_ratio:
        return {
            "passed": False,
            "max_height_ratio": round(max_ratio_found, 4),
            "reason": "closeup_selfie_too_large",
        }
    return {
        "passed": True,
        "max_height_ratio": round(max_ratio_found, 4),
        "reason": "ok",
    }


def evaluate_pose_landmarks_for_curation(
    pose_landmarks: list[Any],
    image_width: int,
    image_height: int,
    min_vis: float = 0.40,
    min_ratio: float = MIN_PERSON_HEIGHT_RATIO,
    max_ratio: float = MAX_PERSON_HEIGHT_RATIO,
) -> dict[str, Any]:
    """Check MediaPipe pose landmarks for visible shoulders + hips and valid framing height ratio."""
    if image_width <= 0 or image_height <= 0 or not pose_landmarks:
        return {"passed": False, "bboxes_xyxy": [], "max_height_ratio": 0.0, "reason": "no_pose"}

    qualified_bboxes: list[list[float]] = []
    for lm_list in pose_landmarks:
        vis_pts: dict[int, tuple[float, float]] = {}
        for idx in _MP_BODY_INDICES:
            if idx >= len(lm_list):
                continue
            lm = lm_list[idx]
            vis = float(getattr(lm, "visibility", 1.0) or 0.0)
            lx, ly = float(lm.x), float(lm.y)
            if vis >= min_vis and -0.05 <= lx <= 1.05 and -0.05 <= ly <= 1.05:
                vis_pts[idx] = (float(np.clip(lx, 0.0, 1.0)), float(np.clip(ly, 0.0, 1.0)))

        has_shoulder = any(idx in vis_pts for idx in _MP_SHOULDER_INDICES)
        has_hip = any(idx in vis_pts for idx in _MP_HIP_INDICES)
        if not (has_shoulder and has_hip) or len(vis_pts) < 4:
            continue

        xs = [pt[0] for pt in vis_pts.values()]
        ys = [pt[1] for pt in vis_pts.values()]
        span_x = max(0.08, max(xs) - min(xs))
        span_y = max(0.10, max(ys) - min(ys))
        pad_x = 0.25 * span_x + 0.02
        pad_top = 0.20 * span_y + 0.03
        pad_bot = 0.12 * span_y + 0.02

        x1 = float(np.clip(min(xs) - pad_x, 0.0, 1.0)) * image_width
        y1 = float(np.clip(min(ys) - pad_top, 0.0, 1.0)) * image_height
        x2 = float(np.clip(max(xs) + pad_x, 0.0, 1.0)) * image_width
        y2 = float(np.clip(max(ys) + pad_bot, 0.0, 1.0)) * image_height
        if (x2 - x1) > 0.0 and (y2 - y1) > 0.0:
            qualified_bboxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])

    if not qualified_bboxes:
        return {
            "passed": False,
            "bboxes_xyxy": [],
            "max_height_ratio": 0.0,
            "reason": "missing_shoulders_or_hips",
        }

    scale_check = filter_person_bboxes_by_height(
        qualified_bboxes,
        image_height=image_height,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
    )
    return {
        "passed": scale_check["passed"],
        "bboxes_xyxy": qualified_bboxes,
        "max_height_ratio": scale_check["max_height_ratio"],
        "reason": scale_check["reason"],
    }


class PoseCurationFilter:
    """MediaPipe PoseLandmarker wrapper filtering images with clear upper/lower torso and proper scale."""

    def __init__(self, pose_task_path: Path = DEFAULT_POSE_TASK_PATH) -> None:
        self._landmarker: Any = None
        if not pose_task_path.is_file():
            raise FileNotFoundError(f"Missing MediaPipe pose task model: {pose_task_path}")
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

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def inspect(self, image_bgr: np.ndarray) -> dict[str, Any]:
        import mediapipe as mp

        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)
        pose_list = result.pose_landmarks or []
        return evaluate_pose_landmarks_for_curation(pose_list, image_width=w, image_height=h)


def search_openverse_people_candidates(
    session: Any,
    rate_limiter: Any,
    query: str,
    allowed_licenses: set[str],
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[dict[str, Any]], int]:
    """Query Openverse `/v1/images/` with explicit license filter and return clean candidates."""
    rate_limiter.wait()
    params = {
        "q": query,
        "license": ",".join(sorted(allowed_licenses)) if allowed_licenses else DEFAULT_LICENSES,
        "page_size": min(20, max(1, page_size)),
        "page": max(1, page),
        "mature": "false",
    }
    resp = _request_with_backoff(session, OPENVERSE_API_URL, params=params, max_retries=4, timeout=15.0)
    if resp is None:
        return [], 0
    try:
        payload = resp.json()
    except ValueError:
        return [], 0

    page_count = int(payload.get("page_count", 0) or 0)
    results = payload.get("results") or []
    candidates: list[dict[str, Any]] = []
    for item in results:
        parsed = filter_openverse_item(item, allowed_licenses=allowed_licenses)
        if parsed is not None:
            parsed["query"] = query
            candidates.append(parsed)
    return candidates, page_count


def _safe_id(raw_id: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in raw_id.strip())
    return cleaned[:48] or "item"


def fetch_openverse_people_photos(
    out_dir: Path,
    taxonomy: Taxonomy,
    pose_filter: PoseCurationFilter,
    *,
    per_scene_target: int = 40,
    max_openverse_searches: int = 120,
    allowed_licenses: set[str] | None = None,
    session: Any | None = None,
    rate_limiter: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fetch CC-licensed human portrait/pose photos across all 12 scenes and save qualified shots."""
    licenses = allowed_licenses if allowed_licenses is not None else parse_allowed_licenses(DEFAULT_LICENSES)
    photos_root = out_dir / "photos"
    photos_root.mkdir(parents=True, exist_ok=True)

    http_session = session or _create_http_session(pool_size=6)
    limiter = rate_limiter or PoliteRateLimiter(min_interval_sec=1.6)

    seen_ids: set[str] = set()
    seen_sha1: set[str] = set()
    seen_dhashes: list[int] = []
    attributions: list[dict[str, Any]] = []
    scene_counts: dict[str, int] = {sc: 0 for sc in taxonomy.scene_classes}
    search_calls = 0

    # Pre-seed dedup state if `photos/<scene_class>/ov_*.jpg` already exists.
    for sc in taxonomy.scene_classes:
        sc_dir = photos_root / sc
        if sc_dir.is_dir():
            for existing in sorted(sc_dir.glob("ov_*.jpg")):
                ov_id = existing.stem.removeprefix("ov_")
                seen_ids.add(ov_id)
                raw = existing.read_bytes()
                seen_sha1.add(hashlib.sha1(raw).hexdigest())
                bgr = cv2.imread(str(existing))
                if bgr is not None:
                    seen_dhashes.append(compute_dhash_bgr(bgr))
                scene_counts[sc] += 1

    n_scenes = len(taxonomy.scene_classes)
    for sc_idx, scene_class in enumerate(taxonomy.scene_classes):
        if scene_counts[scene_class] >= per_scene_target:
            continue
        if search_calls >= max_openverse_searches:
            break

        queries = PEOPLE_SCENE_QUERIES.get(scene_class, ())
        remaining_scenes = max(1, n_scenes - sc_idx)
        scene_search_budget = max(2, (max_openverse_searches - search_calls) // remaining_scenes)
        scene_searches = 0

        for query in queries:
            for page in (1, 2, 3):
                if (
                    scene_counts[scene_class] >= per_scene_target
                    or search_calls >= max_openverse_searches
                    or scene_searches >= scene_search_budget
                ):
                    break

                candidates, page_count = search_openverse_people_candidates(
                    session=http_session,
                    rate_limiter=limiter,
                    query=query,
                    allowed_licenses=licenses,
                    page=page,
                    page_size=20,
                )
                search_calls += 1
                scene_searches += 1

                for cand in candidates:
                    if scene_counts[scene_class] >= per_scene_target:
                        break
                    ov_id = cand["id"]
                    if ov_id in seen_ids:
                        continue

                    img_resp = _request_with_backoff(
                        http_session, cand["download_url"], max_retries=3, timeout=15.0
                    )
                    if img_resp is None:
                        continue
                    validated = _decode_and_validate_photo(img_resp.content, scene_class=scene_class)
                    if validated is None:
                        continue
                    bgr, raw_sha1 = validated
                    if raw_sha1 in seen_sha1:
                        continue

                    dhash_val = compute_dhash_bgr(bgr)
                    if any(dhash_hamming_distance(dhash_val, prev) <= 6 for prev in seen_dhashes):
                        continue

                    pose_check = pose_filter.inspect(bgr)
                    if not pose_check["passed"]:
                        continue

                    seen_ids.add(ov_id)
                    seen_sha1.add(raw_sha1)
                    seen_dhashes.append(dhash_val)

                    scene_dir = photos_root / scene_class
                    scene_dir.mkdir(parents=True, exist_ok=True)
                    filename = f"ov_{_safe_id(ov_id)}.jpg"
                    out_path = scene_dir / filename
                    cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

                    rel_file = f"photos/{scene_class}/{filename}"
                    attributions.append(
                        {
                            "file": rel_file,
                            "source": "openverse",
                            "id": ov_id,
                            "title": cand["title"],
                            "creator": cand["creator"],
                            "license": cand["license"],
                            "license_version": cand["license_version"],
                            "license_url": cand["license_url"],
                            "foreign_landing_url": cand["foreign_landing_url"],
                            "scene_class": scene_class,
                            "query": query,
                        }
                    )
                    scene_counts[scene_class] += 1

                if page >= page_count:
                    break

        LOGGER.info(
            "Openverse scene '%s': %d/%d curated people photos (searches_used=%d/%d)",
            scene_class,
            scene_counts[scene_class],
            per_scene_target,
            search_calls,
            max_openverse_searches,
        )

    return attributions, scene_counts


def verify_youtube_info_license(info_json_path: Path) -> dict[str, Any] | None:
    """Verify `.info.json` license contains 'Creative Commons'; delete unverified video files."""
    try:
        info = json.loads(info_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    vid_id = str(info.get("id", "") or info_json_path.stem.removeprefix("yt_"))
    lic = str(info.get("license", "") or "")
    stem = info_json_path.name.removesuffix(".info.json")
    parent = info_json_path.parent
    video_candidates = [
        p
        for p in parent.glob(f"{stem}.*")
        if p.is_file() and not p.name.endswith(".info.json") and not p.name.endswith(".part")
    ]

    if "creative commons" not in lic.lower():
        for vp in video_candidates:
            vp.unlink(missing_ok=True)
        info_json_path.unlink(missing_ok=True)
        return None

    if not video_candidates:
        return None

    chosen_video = video_candidates[0]
    return {
        "file": f"videos/_auto/{chosen_video.name}",
        "source": "youtube",
        "id": vid_id,
        "title": str(info.get("title", "") or ""),
        "uploader": str(info.get("uploader", "") or info.get("channel", "") or ""),
        "license": lic,
        "webpage_url": str(info.get("webpage_url", "") or ""),
    }


def fetch_youtube_cc_videos(
    out_dir: Path,
    *,
    max_per_query: int = 3,
    max_duration: int = 480,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch Creative Commons photography/posing tutorial videos via `uv tool run yt-dlp`."""
    videos_dir = out_dir / "videos" / "_auto"
    videos_dir.mkdir(parents=True, exist_ok=True)

    status: dict[str, Any] = {
        "enabled": True,
        "bot_blocked": False,
        "error": "",
        "downloaded_count": 0,
    }

    for query in YOUTUBE_CC_QUERIES:
        encoded = urllib.parse.quote_plus(query)
        search_url = f"https://www.youtube.com/results?search_query={encoded}&sp=EgIwAQ%253D%253D"
        cmd = [
            "uv",
            "tool",
            "run",
            "yt-dlp",
            "--no-warnings",
            "--ignore-errors",
            "--playlist-end",
            str(max_per_query * 3),
            "--max-downloads",
            str(max_per_query),
            "--match-filter",
            f"license~='(?i)creative commons' & duration<={int(max_duration)}",
            "-f",
            "bv*[height<=720][ext=mp4]/b[height<=720]/bv*/b",
            "--write-info-json",
            "-o",
            str(videos_dir / "yt_%(id)s.%(ext)s"),
            search_url,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except Exception as exc:
            LOGGER.warning("YouTube CC fetch unavailable (%s); skipping remaining YouTube queries.", exc)
            status["error"] = str(exc)
            break

        combined_output = f"{proc.stdout}\n{proc.stderr}".lower()
        if any(marker in combined_output for marker in _BOT_BLOCK_MARKERS):
            LOGGER.warning("YouTube anti-bot/rate-limit prompt encountered; skipping YouTube cleanly.")
            status["bot_blocked"] = True
            status["error"] = "YouTube anti-bot or rate-limit challenge encountered"
            break

        # yt-dlp returns 101 when `--max-downloads` cap is reached cleanly, or 1 if one playlist item lacked format.
        if proc.returncode not in (0, 101):
            LOGGER.warning(
                "yt-dlp exited with code %d on query '%s'; continuing with verified downloads.",
                proc.returncode,
                query,
            )
            status["error"] = f"yt-dlp exit code {proc.returncode}"

    attributions: list[dict[str, Any]] = []
    for info_path in sorted(videos_dir.glob("*.info.json")):
        entry = verify_youtube_info_license(info_path)
        if entry is not None:
            attributions.append(entry)

    status["downloaded_count"] = len(attributions)
    return attributions, status


def write_attribution_outputs(
    out_dir: Path,
    records: list[dict[str, Any]],
    csv_output_path: Path,
) -> tuple[Path, Path]:
    """Merge attribution records into `attribution.jsonl` and export `open_media_attribution.csv`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "attribution.jsonl"

    existing: list[dict[str, Any]] = []
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.append(json.loads(line))

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in existing + records:
        key = (str(rec.get("source", "")), str(rec.get("id", "")))
        by_key[key] = rec

    merged = list(by_key.values())
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in merged:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    csv_output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source",
        "id",
        "scene_class",
        "file",
        "title",
        "creator_or_uploader",
        "license",
        "license_version",
        "license_url",
        "source_url",
        "query",
    ]
    with csv_output_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for rec in merged:
            writer.writerow(
                {
                    "source": rec.get("source", ""),
                    "id": rec.get("id", ""),
                    "scene_class": rec.get("scene_class", ""),
                    "file": rec.get("file", ""),
                    "title": rec.get("title", ""),
                    "creator_or_uploader": rec.get("creator") or rec.get("uploader", ""),
                    "license": rec.get("license", ""),
                    "license_version": rec.get("license_version", ""),
                    "license_url": rec.get("license_url", ""),
                    "source_url": rec.get("foreign_landing_url") or rec.get("webpage_url", ""),
                    "query": rec.get("query", ""),
                }
            )
    return jsonl_path, csv_output_path


def render_open_media_contact_sheet(
    out_dir: Path,
    taxonomy: Taxonomy,
    output_path: Path,
) -> Path:
    """Render a 6x4 contact sheet (2 tiles per scene) of curated Openverse people photos."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    photos_dir = out_dir / "photos"

    selected: list[tuple[str, Path]] = []
    for sc in taxonomy.scene_classes:
        sc_dir = photos_dir / sc
        imgs = sorted(sc_dir.glob("*.jpg")) if sc_dir.is_dir() else []
        for p in imgs[:2]:
            selected.append((sc, p))

    n_cols, n_rows = 6, 4
    tile_w, tile_h = 260, 210
    grid = np.zeros((n_rows * tile_h, n_cols * tile_w, 3), dtype=np.uint8)

    for idx, (sc, img_path) in enumerate(selected[: n_rows * n_cols]):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            bgr = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        ih, iw = bgr.shape[:2]
        scale = max(tile_w / float(iw), tile_h / float(ih))
        rw, rh = max(tile_w, int(round(iw * scale))), max(tile_h, int(round(ih * scale)))
        resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_CUBIC)
        x0 = (rw - tile_w) // 2
        y0 = (rh - tile_h) // 2
        tile = resized[y0 : y0 + tile_h, x0 : x0 + tile_w].copy()

        overlay = tile.copy()
        cv2.rectangle(overlay, (0, 0), (tile_w, 24), (12, 12, 12), -1)
        cv2.rectangle(overlay, (0, tile_h - 22), (tile_w, tile_h), (12, 12, 12), -1)
        cv2.addWeighted(overlay, 0.75, tile, 0.25, 0, tile)

        cv2.putText(
            tile, sc[:28], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 225, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            tile,
            strip_accents_lower(img_path.stem)[:34],
            (6, tile_h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        r_idx, c_idx = divmod(idx, n_cols)
        grid[r_idx * tile_h : (r_idx + 1) * tile_h, c_idx * tile_w : (c_idx + 1) * tile_w] = tile

    cv2.imwrite(str(output_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OPEN_MEDIA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_V4_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--pose-task-path", type=Path, default=DEFAULT_POSE_TASK_PATH)
    parser.add_argument("--per-scene-target", type=int, default=40)
    parser.add_argument("--max-openverse-searches", type=int, default=120)
    parser.add_argument("--licenses", type=str, default=DEFAULT_LICENSES)
    parser.add_argument("--youtube", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--youtube-max-per-query", type=int, default=3)
    parser.add_argument("--youtube-max-duration", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    taxonomy = load_taxonomy(args.taxonomy_path)
    allowed_licenses = parse_allowed_licenses(args.licenses)

    pose_filter = PoseCurationFilter(pose_task_path=args.pose_task_path)
    try:
        ov_attributions, scene_counts = fetch_openverse_people_photos(
            out_dir=args.out_dir,
            taxonomy=taxonomy,
            pose_filter=pose_filter,
            per_scene_target=args.per_scene_target,
            max_openverse_searches=args.max_openverse_searches,
            allowed_licenses=allowed_licenses,
        )
    finally:
        pose_filter.close()

    yt_attributions: list[dict[str, Any]] = []
    yt_status: dict[str, Any] = {"enabled": False, "bot_blocked": False, "downloaded_count": 0}
    if args.youtube:
        yt_attributions, yt_status = fetch_youtube_cc_videos(
            out_dir=args.out_dir,
            max_per_query=args.youtube_max_per_query,
            max_duration=args.youtube_max_duration,
        )

    all_attributions = ov_attributions + yt_attributions
    jsonl_path, csv_path = write_attribution_outputs(
        out_dir=args.out_dir,
        records=all_attributions,
        csv_output_path=args.artifacts_dir / "open_media_attribution.csv",
    )
    sheet_path = render_open_media_contact_sheet(
        out_dir=args.out_dir,
        taxonomy=taxonomy,
        output_path=args.artifacts_dir / "open_media_contact_sheet.jpg",
    )

    total_photos = sum(scene_counts.values())
    LOGGER.info(
        "Open-license media fetch complete -> Openverse photos=%d (new=%d) | YouTube CC=%d "
        "(bot_blocked=%s) | per_scene=%s | csv=%s | sheet=%s | jsonl=%s",
        total_photos,
        len(ov_attributions),
        len(yt_attributions),
        yt_status.get("bot_blocked", False),
        dict(Counter(scene_counts)),
        csv_path,
        sheet_path,
        jsonl_path,
    )


if __name__ == "__main__":
    main()
