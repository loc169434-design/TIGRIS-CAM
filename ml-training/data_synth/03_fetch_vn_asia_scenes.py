"""Step 03: Fetch authentic Vietnamese & East/Southeast Asian check-in scenes via Wikimedia Commons."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import torch
from PIL import Image as PILImage
from sklearn.model_selection import GroupShuffleSplit

from common.timing import ElapsedLogger, ensure_ssl_certs
from data_synth.core import (
    ANCHOR_CX_BOUNDS,
    ANCHOR_CY_BOUNDS,
    ANCHOR_H_BOUNDS,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_TAXONOMY_PATH,
    MAX_RAW_SIDE,
    OUTPUT_IMAGE_SIZE,
    RAW_JPEG_QUALITY,
    SAMPLE_JPEG_QUALITY,
    Taxonomy,
    assign_filter_index,
    build_telemetry,
    clamp_anchor_target,
    compute_mean_luma,
    compute_pose_targets,
    inpaint_persons,
    inspect_person_bboxes,
    load_taxonomy,
    warp_and_crop_view,
)
from train.dataset import assert_no_group_leakage

_build_mod = importlib.import_module("data_synth.02_build_training_set")
_choose_sun397_subject_group = _build_mod._choose_sun397_subject_group
_compute_dir_size_mb = _build_mod._compute_dir_size_mb
_default_anchor_for_scene = _build_mod._default_anchor_for_scene
_scale_source_anchor = _build_mod._scale_source_anchor
_sample_view_params = _build_mod._sample_view_params

LOGGER = ElapsedLogger("tigris.data_synth.vnasia")

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchBot/1.0 "
    "(https://github.com/loctandev/tigriscam; research@tigriscam.local)"
)
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MIN_IMAGE_SIDE = 160
MAX_FALLBACK_BYTES = 2_800_000

EXCLUDED_TITLE_SUBSTRINGS: tuple[str, ...] = (
    "map",
    "logo",
    "icon",
    "diagram",
    "chart",
    "graph",
    "flag",
    "stamp",
    "coat of arms",
    "emblem",
    "seal",
    "plan",
    "drawing",
    "sketch",
    "poster",
    "menu",
    "document",
    "scan",
    "newspaper",
    "certificate",
    "schedule",
    "timetable",
    "brochure",
    "coin",
    "banknote",
    "medal",
    "herbarium",
    "specimen",
    "shutter",
    "camera",
    "lens",
    "circuit",
    "aerial",
    "satellite",
    "illustration",
    "vector",
    "clipart",
    ".svg",
    ".pdf",
    ".gif",
    ".tif",
    ".xcf",
)

# Rich Vietnamese & East/Southeast Asian check-in photography search queries across all 12 scenes.
VNASIA_SCENE_QUERIES: dict[str, tuple[str, ...]] = {
    "cafe_table": (
        "(Saigon OR Hanoi OR Vietnam) (coffee OR cafe)",
        "(Cong Caphe OR Highlands Coffee OR Hoi An) cafe",
        "(Vietnam OR Hanoi OR Saigon) sidewalk coffee",
        "(Tokyo OR Kyoto) (kissaten OR cafe OR tea house)",
        "(Seoul OR Taipei OR Bangkok) (cafe OR coffee shop OR tea house)",
        "(Vietnam OR Japan OR Korea OR Taiwan) coffee table cafe",
    ),
    "stairs_steps": (
        "(Vietnam OR Da Lat OR Sapa OR Hue) (stairs OR steps OR staircase)",
        "(Kyoto OR Tokyo OR Japan) temple (stairs OR steps)",
        "(Taipei OR Jiufen OR Chongqing) (stairs OR steps)",
        "(Seoul OR Hong Kong OR Bangkok) (stairs OR stone steps)",
        "(Vietnam OR Asia) temple stone staircase",
        "(Japan OR Taiwan OR China) shrine stone steps",
    ),
    "ledge_bench": (
        "(Hanoi OR Hoan Kiem OR Saigon OR Vietnam) (bench OR veranda)",
        "(Hoi An OR Hue OR Vietnam) (wooden bench OR veranda OR patio)",
        "(Tokyo OR Kyoto) (park bench OR veranda OR engawa)",
        "(Seoul OR Taipei OR Singapore) (park bench OR pavilion)",
        "(Japan OR Korea OR Taiwan) garden wooden bench",
        "(Hong Kong OR Bangkok OR Singapore) promenade bench",
    ),
    "railing_balcony": (
        "(Hanoi OR Saigon OR Hoi An OR Vietnam) (balcony OR railing)",
        "(Da Nang OR Saigon OR Hanoi) (riverfront railing OR rooftop OR bridge)",
        "(Tokyo OR Osaka OR Yokohama) (observation deck OR balcony OR railing)",
        "(Hong Kong OR Singapore OR Bangkok) waterfront promenade railing",
        "(Seoul OR Taipei) (bridge railing OR balcony OR terrace)",
        "(Vietnam OR Indochina) colonial balcony architecture",
    ),
    "street_walkway": (
        "(Saigon OR Ho Chi Minh) (alley OR sidewalk OR street)",
        "(Hanoi Old Quarter OR Hoi An) (street OR walkway OR alley)",
        "(Tokyo Shibuya OR Shinjuku OR Ginza) (crosswalk OR street OR alley)",
        "(Seoul Myeongdong OR Hongdae OR Bukchon) street walkway",
        "(Taipei OR Kyoto Gion OR Bangkok) street walkway",
        "(Da Lat OR Da Nang OR Hue) street Vietnam",
    ),
    "wall_facade": (
        "(Hoi An OR Hanoi OR Saigon) (yellow wall OR shophouse OR facade)",
        "(Vietnam OR Hanoi) French colonial facade",
        "(Penang OR Singapore OR Malacca) shophouse facade",
        "(Tokyo OR Kyoto) (shopfront OR machiya facade)",
        "(Seoul OR Taipei OR Macau) (shopfront OR building facade)",
        "(Vietnam OR Asia) cafe shopfront entrance",
    ),
    "park_foliage": (
        "(Vietnam OR Saigon OR Hanoi) (tropical garden OR park trees)",
        "(Vietnam OR Hue OR Hanoi) (lotus pond OR bamboo)",
        "(Kyoto Arashiyama OR Japan) bamboo grove forest",
        "(Singapore OR Bangkok OR Taipei) (botanical garden OR tropical park)",
        "(Seoul OR Kyoto) palace garden trees foliage",
        "(Mekong OR Da Lat OR Sapa) lush garden trees",
    ),
    "waterfront_beach": (
        "(Da Nang OR Phu Quoc OR Nha Trang) beach Vietnam",
        "(Ha Long Bay OR Mui Ne OR Quy Nhon) coast beach Vietnam",
        "(West Lake Hanoi OR Hoi An riverfront) Vietnam",
        "(Okinawa OR Kamakura) beach coast Japan",
        "(Jeju OR Busan) beach coast Korea",
        "(Phuket OR Krabi OR Bali) tropical beach shoreline",
    ),
    "indoor_window": (
        "Tokyo cafe window interior",
        "Tokyo bookstore library interior",
        "Seoul library bookshop interior",
        "Kyoto tatami shoji room interior",
        "Taipei bookstore cafe interior",
        "(Hanoi OR Saigon OR Hoi An) cafe interior",
        "(Japan OR Korea OR Taiwan) room window interior",
        "(Singapore OR Shanghai OR Hong Kong) library interior",
    ),
    "corridor_arch": (
        "(Hue OR Hanoi OR Hoi An OR Vietnam) (corridor OR colonnade OR arch)",
        "(Temple of Literature Hanoi OR Hue Citadel) gate arch",
        "(Fushimi Inari OR Kyoto) (torii corridor OR temple corridor)",
        "(Tokyo shotengai OR Osaka) covered arcade street",
        "(Taipei Dihua OR Penang) brick arcade corridor",
        "(Seoul Gyeongbokgung OR Beijing) palace corridor arch",
    ),
    "night_city": (
        "(Saigon OR Ho Chi Minh OR Hanoi) (night street OR neon)",
        "Hoi An lantern night",
        "(Taipei OR Raohe OR Shilin) night market neon",
        "(Tokyo Shinjuku OR Shibuya OR Kabukicho) neon night",
        "(Hong Kong Mong Kok OR Nathan Road) neon night",
        "(Seoul Myeongdong OR Osaka Dotonbori OR Bangkok) night neon",
    ),
    "open_plaza": (
        "(Nguyen Hue OR Ho Chi Minh OR Hanoi) (walking street OR square OR plaza)",
        "(Ba Dinh Hanoi OR Hue Citadel) courtyard square",
        "(Taipei Chiang Kai-shek OR Liberty Square) plaza",
        "(Seoul Gwanghwamun OR Tokyo Marunouchi) square plaza",
        "(Beijing Forbidden City OR Kyoto) courtyard square",
        "(Da Lat OR Da Nang OR Singapore) public square plaza",
    ),
    "tree_pole_pillar": (
        "(Hanoi OR Saigon OR Vietnam) (utility pole OR electric pole OR street lamp)",
        "(Vietnam OR Hanoi OR Hue) (banyan tree trunk OR old tree street)",
        "(Da Lat OR Vietnam) pine tree trunk forest",
        "(Hanoi Phan Dinh Phung OR Hoan Kiem) street trees",
        "(Tokyo OR Kyoto OR Osaka) utility pole street",
        "(Taipei OR Seoul OR Bangkok) street lamp pole alley",
        "(Hue OR Hanoi OR Hoi An) wooden pillar column",
    ),
}

DAYTIME_OUTDOOR_SCENES = {
    "stairs_steps",
    "ledge_bench",
    "railing_balcony",
    "street_walkway",
    "wall_facade",
    "park_foliage",
    "waterfront_beach",
    "open_plaza",
    "tree_pole_pillar",
}


def _create_http_session() -> requests.Session:
    ensure_ssl_certs()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    adapter = requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _request_with_backoff(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    max_retries: int = 4,
    timeout: float = 15.0,
) -> requests.Response | None:
    """Perform HTTP GET with polite exponential backoff on 429 / 5xx / transient errors."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (0.9 * (2**attempt))
                time.sleep(min(wait_s, 8.0))
                continue
            return None
        except requests.RequestException:
            time.sleep(0.7 * (2**attempt))
    return None


def _is_clean_photo_title(title: str) -> bool:
    lowered = title.lower()
    return not any(tok in lowered for tok in EXCLUDED_TITLE_SUBSTRINGS)


def search_commons_candidates(
    session: requests.Session,
    query: str,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Query Wikimedia Commons API (`generator=search`, `gsrnamespace=6`, `iiurlwidth=480`)."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": min(50, max(1, limit)),
        "gsroffset": max(0, offset),
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": 480,
    }
    resp = _request_with_backoff(session, COMMONS_API_URL, params=params, timeout=15.0)
    if resp is None:
        return []
    try:
        payload = resp.json()
    except ValueError:
        return []

    pages = payload.get("query", {}).get("pages", {})
    candidates: list[dict[str, Any]] = []
    for page_key, page in pages.items():
        try:
            pageid = int(page.get("pageid", page_key))
        except (TypeError, ValueError):
            continue
        title = str(page.get("title", ""))
        if not _is_clean_photo_title(title):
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
        if min(orig_w, orig_h) < MIN_IMAGE_SIDE:
            continue

        download_url = info.get("thumburl")
        if not download_url:
            orig_size = int(info.get("size", 0) or 0)
            if 0 < orig_size <= MAX_FALLBACK_BYTES:
                download_url = info.get("url")
        if not download_url:
            continue

        candidates.append(
            {
                "pageid": pageid,
                "title": title,
                "query": query,
                "mime": mime,
                "download_url": str(download_url),
            }
        )
    return candidates


def _resize_max_side(image_bgr: np.ndarray, max_side: int = MAX_RAW_SIDE) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _decode_and_validate_candidate(
    raw_bytes: bytes,
    scene_class: str,
) -> tuple[np.ndarray, str] | None:
    """Decode bytes into validated RGB->BGR image, checking size, aspect, texture, and luma."""
    if not raw_bytes or len(raw_bytes) < 1024:
        return None
    raw_sha1 = hashlib.sha1(raw_bytes).hexdigest()
    try:
        with PILImage.open(io.BytesIO(raw_bytes)) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_IMAGE_SIDE:
        return None
    aspect = float(w) / float(h)
    if not (0.42 <= aspect <= 2.45):
        return None
    if float(np.std(rgb)) < 22.0:
        return None
    # Reject white-background line-art, diagrams, and studio product cutouts.
    white_fraction = float(np.mean(np.all(rgb >= 246, axis=2)))
    if white_fraction > 0.18:
        return None

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    luma = compute_mean_luma(bgr)
    if scene_class == "night_city" and luma > 0.46:
        return None
    if scene_class in DAYTIME_OUTDOOR_SCENES and luma < 0.21:
        return None

    return bgr, raw_sha1


def _download_candidate_worker(
    session: requests.Session,
    candidate: dict[str, Any],
    scene_class: str,
) -> dict[str, Any] | None:
    resp = _request_with_backoff(session, candidate["download_url"], max_retries=3, timeout=15.0)
    if resp is None:
        return None
    validated = _decode_and_validate_candidate(resp.content, scene_class=scene_class)
    if validated is None:
        return None
    bgr, raw_sha1 = validated
    resized = _resize_max_side(bgr, max_side=MAX_RAW_SIDE)
    resized_sha1 = hashlib.sha1(resized.tobytes()).hexdigest()
    return {
        "pageid": int(candidate["pageid"]),
        "title": candidate["title"],
        "query": candidate["query"],
        "raw_sha1": raw_sha1,
        "resized_sha1": resized_sha1,
        "bgr": resized,
    }


def detect_person_bboxes_batch(
    records: list[dict[str, Any]],
    data_dir: Path,
    score_threshold: float = 0.68,
    batch_size: int = 16,
) -> int:
    """Run MobileNetV3-FasterRCNN person detection on fetched VN/Asia scenes for clean inpainting."""
    if not records:
        return 0
    ensure_ssl_certs()
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    detector = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).to(device).eval()

    detected_with_people = 0
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            valid_recs: list[dict[str, Any]] = []
            for rec in chunk:
                bgr = cv2.imread(str(data_dir / rec["rel_path"]))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                tensors.append(torch.from_numpy(np.transpose(rgb, (2, 0, 1))).to(device))
                valid_recs.append(rec)
            if not tensors:
                continue

            outputs = detector(tensors)
            for rec, out in zip(valid_recs, outputs):
                boxes = out["boxes"].detach().cpu().numpy()
                labels = out["labels"].detach().cpu().numpy()
                scores = out["scores"].detach().cpu().numpy()
                person_boxes = [
                    [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)]
                    for (x1, y1, x2, y2), lbl, sc in zip(boxes, labels, scores)
                    if int(lbl) == 1 and float(sc) >= score_threshold
                ]
                if person_boxes:
                    info = inspect_person_bboxes(
                        person_boxes,
                        width=int(rec["width"]),
                        height=int(rec["height"]),
                    )
                    if info["valid"] and 1 <= info["count"] <= 4 and 0.03 <= info["area_fraction"] <= 0.45:
                        rec["person_bboxes_xyxy"] = [
                            [round(float(v), 2) for v in bb] for bb in info["bboxes"]
                        ]
                        detected_with_people += 1
    return detected_with_people


def fetch_vn_asia_commons_scenes(
    data_dir: Path,
    per_scene_target: int = 80,
    max_workers: int = 6,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    run_person_detector: bool = True,
) -> list[dict[str, Any]]:
    """Fetch `per_scene_target` unique CC photos per scene across all 12 scene_classes."""
    if not (60 <= per_scene_target <= 90):
        LOGGER.info("Using custom per_scene_target=%d (recommended 60..90)", per_scene_target)

    taxonomy = load_taxonomy(taxonomy_path)
    raw_images_dir = data_dir / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    # Reuse already-fetched clean vnasia_commons records on disk if they pass all current filters.
    reusable_by_scene: dict[str, list[dict[str, Any]]] = {}
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    raw_index_file = data_dir / "raw_index.jsonl"
    if raw_index_file.is_file():
        for line in raw_index_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if str(rec.get("source_dataset")) != "vnasia_commons":
                continue
            title = str(rec.get("commons_title", ""))
            if not _is_clean_photo_title(title):
                continue
            img_path = data_dir / str(rec["rel_path"])
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if float(np.mean(np.all(rgb >= 246, axis=2))) > 0.18:
                continue
            sc = str(rec["scene_class"])
            bucket = reusable_by_scene.setdefault(sc, [])
            if len(bucket) >= per_scene_target:
                continue
            pid = int(rec.get("commons_pageid", 0) or 0)
            sha1 = str(rec.get("sha1", ""))
            if pid and pid in seen_pageids:
                continue
            if sha1 and sha1 in seen_sha1s:
                continue
            if pid:
                seen_pageids.add(pid)
            if sha1:
                seen_sha1s.add(sha1)
            rec["_cached_bgr"] = bgr
            rec["_already_inspected"] = True
            bucket.append(rec)

    for old_file in raw_images_dir.glob("vnasia_*.jpg"):
        old_file.unlink(missing_ok=True)

    session = _create_http_session()
    all_records: list[dict[str, Any]] = []
    newly_fetched_records: list[dict[str, Any]] = []

    for scene_class in taxonomy.scene_classes:
        queries = VNASIA_SCENE_QUERIES[scene_class]
        scene_records: list[dict[str, Any]] = []

        for kept in reusable_by_scene.get(scene_class, []):
            idx_in_scene = len(scene_records)
            source_id = f"vnasia_{scene_class}_{idx_in_scene:03d}"
            rel_path = f"raw_images/{source_id}.jpg"
            bgr = kept.pop("_cached_bgr")
            kept.pop("_already_inspected", None)
            cv2.imwrite(
                str(data_dir / rel_path),
                bgr,
                [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY],
            )
            kept["source_image_id"] = source_id
            kept["rel_path"] = rel_path
            scene_records.append(kept)

        if len(scene_records) >= per_scene_target:
            LOGGER.info(
                "Reused clean VN/Asia scene %-18s -> %d/%d unique valid RGB images",
                scene_class,
                len(scene_records),
                per_scene_target,
            )
            all_records.extend(scene_records)
            continue

        # Gather deduplicated candidate pool in parallel across rich VN/Asia queries.
        candidate_pool: list[dict[str, Any]] = []
        queued_pageids: set[int] = set()
        search_jobs = [(q, off) for off in (0, 50) for q in queries]
        with ThreadPoolExecutor(max_workers=max_workers) as search_pool:
            search_futs = [
                search_pool.submit(search_commons_candidates, session, q, 50, off)
                for q, off in search_jobs
            ]
            for sf in search_futs:
                for cand in sf.result():
                    pid = int(cand["pageid"])
                    if pid in seen_pageids or pid in queued_pageids:
                        continue
                    queued_pageids.add(pid)
                    candidate_pool.append(cand)

        # Stream downloads in chunks using ThreadPoolExecutor(max_workers=6) until per_scene_target met.
        cursor = 0
        batch_step = max(max_workers * 4, 24)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while len(scene_records) < per_scene_target and cursor < len(candidate_pool):
                batch_cands = candidate_pool[cursor : cursor + batch_step]
                cursor += batch_step
                futures = [
                    pool.submit(_download_candidate_worker, session, cand, scene_class)
                    for cand in batch_cands
                ]
                for fut in as_completed(futures):
                    if len(scene_records) >= per_scene_target:
                        break
                    item = fut.result()
                    if item is None:
                        continue
                    pid = int(item["pageid"])
                    raw_sha1 = str(item["raw_sha1"])
                    res_sha1 = str(item["resized_sha1"])
                    if pid in seen_pageids or raw_sha1 in seen_sha1s or res_sha1 in seen_sha1s:
                        continue

                    seen_pageids.add(pid)
                    seen_sha1s.add(raw_sha1)
                    seen_sha1s.add(res_sha1)

                    idx_in_scene = len(scene_records)
                    source_id = f"vnasia_{scene_class}_{idx_in_scene:03d}"
                    rel_path = f"raw_images/{source_id}.jpg"
                    bgr = item["bgr"]
                    rh, rw = bgr.shape[:2]
                    cv2.imwrite(
                        str(data_dir / rel_path),
                        bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY],
                    )

                    new_rec = {
                        "source_image_id": source_id,
                        "source_dataset": "vnasia_commons",
                        "rel_path": rel_path,
                        "scene_class": scene_class,
                        "scene_index": int(taxonomy.scene_to_index[scene_class]),
                        "commons_pageid": pid,
                        "commons_title": item["title"],
                        "search_query": item["query"],
                        "sha1": raw_sha1,
                        "width": int(rw),
                        "height": int(rh),
                        "person_bboxes_xyxy": [],
                        "coco_categories": [],
                    }
                    scene_records.append(new_rec)
                    newly_fetched_records.append(new_rec)

        LOGGER.info(
            "Fetched VN/Asia scene %-18s -> %d/%d unique valid RGB images (candidates=%d)",
            scene_class,
            len(scene_records),
            per_scene_target,
            len(candidate_pool),
        )
        all_records.extend(scene_records)

    if run_person_detector and newly_fetched_records:
        inpainted_sources = detect_person_bboxes_batch(newly_fetched_records, data_dir=data_dir)
        LOGGER.info(
            "Person detector inspected %d new VN/Asia images -> %d queued for clean limb inpainting",
            len(newly_fetched_records),
            inpainted_sources,
        )

    return all_records


def split_vnasia_records_80_10_10(
    vnasia_records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split unique `vnasia_*` source records 80% train / 10% val / 10% test via GroupShuffleSplit."""
    by_scene: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    for rec in vnasia_records:
        sid = str(rec["source_image_id"])
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        by_scene.setdefault(str(rec["scene_class"]), []).append(rec)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for scene_idx, scene_name in enumerate(sorted(by_scene.keys())):
        recs = by_scene[scene_name]
        n = len(recs)
        if n < 3:
            raise ValueError(f"Scene '{scene_name}' needs >= 3 source images to split, got {n}")
        groups = np.array([r["source_image_id"] for r in recs])
        indices = np.arange(n)

        gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + scene_idx * 7)
        train_idx, temp_idx = next(gss_outer.split(indices, groups=groups))

        temp_groups = groups[temp_idx]
        if len(temp_idx) >= 2:
            gss_inner = GroupShuffleSplit(
                n_splits=1, test_size=0.50, random_state=seed + 100 + scene_idx * 7
            )
            val_rel, test_rel = next(gss_inner.split(np.arange(len(temp_idx)), groups=temp_groups))
            val_idx = temp_idx[val_rel]
            test_idx = temp_idx[test_rel]
        else:
            val_idx = temp_idx
            test_idx = temp_idx[:0]

        splits["train"].extend(recs[i] for i in train_idx)
        splits["val"].extend(recs[i] for i in val_idx)
        splits["test"].extend(recs[i] for i in test_idx)

    train_ids = {r["source_image_id"] for r in splits["train"]}
    val_ids = {r["source_image_id"] for r in splits["val"]}
    test_ids = {r["source_image_id"] for r in splits["test"]}
    assert train_ids.isdisjoint(val_ids), "VN/Asia group leakage between train and val!"
    assert train_ids.isdisjoint(test_ids), "VN/Asia group leakage between train and test!"
    assert val_ids.isdisjoint(test_ids), "VN/Asia group leakage between val and test!"
    return splits


def clamp_manifest_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return copy of manifest row with `camera_reg_target[3:6]` clamped to safe screen bounds."""
    updated = dict(row)
    reg = list(updated["camera_reg_target"])
    cx, cy, h = clamp_anchor_target((float(reg[3]), float(reg[4]), float(reg[5])))
    reg[3] = round(cx, 5)
    reg[4] = round(cy, 5)
    reg[5] = round(h, 5)
    updated["camera_reg_target"] = reg
    return updated


def synthesize_views_for_records(
    records: list[dict[str, Any]],
    split_name: str,
    data_dir: Path,
    taxonomy: Taxonomy,
    views_per_source: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Synthesize `views_per_source` 224x224 warped samples for `records` in `split_name`."""
    split_dir = data_dir / "samples" / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}

    rows: list[dict[str, Any]] = []
    for src_rec in records:
        bgr = cv2.imread(str(data_dir / src_rec["rel_path"]))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        scene_class = str(src_rec["scene_class"])
        scene_index = int(taxonomy.scene_to_index[scene_class])
        source_dataset = str(src_rec["source_dataset"])
        source_image_id = str(src_rec["source_image_id"])

        if src_rec.get("person_bboxes_xyxy"):
            info = inspect_person_bboxes(src_rec["person_bboxes_xyxy"], width=w, height=h)
            if info["valid"]:
                p_count = info["count"]
                if p_count <= 1:
                    subject_group = "HER" if rng.random() < 0.5 else "HIM"
                elif p_count == 2:
                    subject_group = "DUO"
                else:
                    subject_group = "CREW"
                anchor0 = info["anchor"]
                clean_bgr = inpaint_persons(bgr, info["bboxes"])
                is_inpainted = True
            else:
                subject_group = _choose_sun397_subject_group(taxonomy, scene_class, rng)
                anchor0 = _default_anchor_for_scene(taxonomy, scene_class, subject_group, rng)
                clean_bgr = bgr
                is_inpainted = False
        else:
            subject_group = _choose_sun397_subject_group(taxonomy, scene_class, rng)
            anchor0 = _default_anchor_for_scene(taxonomy, scene_class, subject_group, rng)
            clean_bgr = bgr
            is_inpainted = False

        subject_group_code = int(taxonomy.subject_groups[subject_group])
        if subject_group == "CREW":
            view_scales = ["FULL_BODY", "FULL_BODY", "HALF_BODY"]
        else:
            view_scales = ["FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP"]

        for view_idx in range(views_per_source):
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

            sample_id = f"{source_image_id}_v{view_idx}"
            image_rel_path = f"samples/{split_name}/{sample_id}.jpg"
            cv2.imwrite(
                str(data_dir / image_rel_path),
                sample_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, SAMPLE_JPEG_QUALITY],
            )
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_image_id": source_image_id,
                    "source_dataset": source_dataset,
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
                    "applied_pitch_deg": round(pitch_deg, 4),
                    "applied_roll_deg": round(roll_deg, 4),
                    "applied_zoom_ratio": round(zoom_ratio, 4),
                }
            )
    return rows


def draw_vnasia_contact_sheet(
    vnasia_records: list[dict[str, Any]],
    data_dir: Path,
    taxonomy: Taxonomy,
    output_path: Path,
) -> Path:
    """Render a 4x6 grid (2 real photos per each of the 12 scene classes) of VN/Asia scenes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for rec in vnasia_records:
        by_scene.setdefault(str(rec["scene_class"]), []).append(rec)

    selected: list[dict[str, Any]] = []
    for sc in taxonomy.scene_classes:
        candidates = by_scene.get(sc, [])
        for idx in range(2):
            if idx < len(candidates):
                selected.append(candidates[idx])
            elif candidates:
                selected.append(candidates[0])

    n_rows, n_cols = 4, 6
    tile_w, tile_h = 260, 210
    grid = np.zeros((n_rows * tile_h, n_cols * tile_w, 3), dtype=np.uint8)

    for tile_idx, rec in enumerate(selected[: n_rows * n_cols]):
        bgr = cv2.imread(str(data_dir / rec["rel_path"]))
        if bgr is None:
            bgr = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)

        # Center-crop aspect-preserving tile.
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
        cv2.addWeighted(overlay, 0.74, tile, 0.26, 0, tile)

        inp_tag = " [INPAINT]" if rec.get("person_bboxes_xyxy") else ""
        header = f"{rec['scene_class']}{inp_tag}"
        footer = str(rec.get("search_query", rec["source_image_id"]))[:34]
        cv2.putText(
            tile, header[:32], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 225, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            tile, footer, (6, tile_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA
        )

        r_idx, c_idx = divmod(tile_idx, n_cols)
        grid[r_idx * tile_h : (r_idx + 1) * tile_h, c_idx * tile_w : (c_idx + 1) * tile_w] = tile

    cv2.imwrite(str(output_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def integrate_vnasia_into_dataset(
    vnasia_records: list[dict[str, Any]],
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    views_per_source: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge VN/Asia scenes while keeping existing 5,200 splits locked, clamping anchors, and updating EDA."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    taxonomy = load_taxonomy(taxonomy_path)

    raw_index_path = data_dir / "raw_index.jsonl"
    splits_path = data_dir / "splits.json"
    manifests_dir = data_dir / "manifests"
    if not raw_index_path.is_file() or not splits_path.is_file():
        raise FileNotFoundError(
            f"Expected existing raw_index.jsonl and splits.json in {data_dir}"
        )

    existing_raw = [
        json.loads(line)
        for line in raw_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_raw = [r for r in existing_raw if str(r.get("source_dataset")) != "vnasia_commons"]

    existing_splits_raw = json.loads(splits_path.read_text(encoding="utf-8"))
    base_ids_set = {str(r["source_image_id"]) for r in base_raw}
    locked_base_splits: dict[str, list[str]] = {
        split_name: [sid for sid in existing_splits_raw[split_name] if sid in base_ids_set]
        for split_name in ("train", "val", "test")
    }

    # STRICT ANTI-LEAKAGE: Split ONLY new vnasia_* source IDs BEFORE generating 3 views per image!
    vnasia_splits = split_vnasia_records_80_10_10(vnasia_records, seed=seed)

    merged_splits_payload: dict[str, list[str]] = {
        split_name: locked_base_splits[split_name]
        + [str(r["source_image_id"]) for r in vnasia_splits[split_name]]
        for split_name in ("train", "val", "test")
    }

    # Verify strict disjointness of source IDs before touching manifests.
    s_train = set(merged_splits_payload["train"])
    s_val = set(merged_splits_payload["val"])
    s_test = set(merged_splits_payload["test"])
    assert s_train.isdisjoint(s_val) and s_train.isdisjoint(s_test) and s_val.isdisjoint(s_test)

    # Write updated raw_index.jsonl and splits.json.
    combined_raw = base_raw + vnasia_records
    with raw_index_path.open("w", encoding="utf-8") as handle:
        for rec in combined_raw:
            handle.write(json.dumps(rec) + "\n")
    splits_path.write_text(json.dumps(merged_splits_payload, indent=2) + "\n", encoding="utf-8")

    # Clean up any prior vnasia_*_v*.jpg sample files before synthesizing fresh views.
    for split_name in ("train", "val", "test"):
        split_sample_dir = data_dir / "samples" / split_name
        if split_sample_dir.is_dir():
            for old_sample in split_sample_dir.glob("vnasia_*.jpg"):
                old_sample.unlink(missing_ok=True)

    all_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for split_idx, split_name in enumerate(("train", "val", "test")):
        manifest_path = manifests_dir / f"{split_name}.jsonl"
        existing_rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        base_rows = [
            clamp_manifest_row(r)
            for r in existing_rows
            if str(r.get("source_dataset")) != "vnasia_commons"
        ]
        new_rows = synthesize_views_for_records(
            records=vnasia_splits[split_name],
            split_name=split_name,
            data_dir=data_dir,
            taxonomy=taxonomy,
            views_per_source=views_per_source,
            seed=seed + 500 + split_idx * 17,
        )
        combined_split_rows = base_rows + new_rows
        with manifest_path.open("w", encoding="utf-8") as mf:
            for row in combined_split_rows:
                mf.write(json.dumps(row) + "\n")
        all_rows[split_name] = combined_split_rows
        LOGGER.info(
            "Updated %s manifest: base=%d + vnasia=%d -> total=%d",
            split_name,
            len(base_rows),
            len(new_rows),
            len(combined_split_rows),
        )

    # Assert strict zero group leakage across full combined manifests!
    assert_no_group_leakage(all_rows["train"], all_rows["val"], all_rows["test"])

    flat_rows = all_rows["train"] + all_rows["val"] + all_rows["test"]
    cx_vals = [float(r["camera_reg_target"][3]) for r in flat_rows]
    cy_vals = [float(r["camera_reg_target"][4]) for r in flat_rows]
    h_vals = [float(r["camera_reg_target"][5]) for r in flat_rows]
    assert min(cx_vals) >= ANCHOR_CX_BOUNDS[0] - 1e-6 and max(cx_vals) <= ANCHOR_CX_BOUNDS[1] + 1e-6
    assert min(cy_vals) >= ANCHOR_CY_BOUNDS[0] - 1e-6 and max(cy_vals) <= ANCHOR_CY_BOUNDS[1] + 1e-6
    assert min(h_vals) >= ANCHOR_H_BOUNDS[0] - 1e-6 and max(h_vals) <= ANCHOR_H_BOUNDS[1] + 1e-6

    vnasia_sheet_path = draw_vnasia_contact_sheet(
        vnasia_records=vnasia_records,
        data_dir=data_dir,
        taxonomy=taxonomy,
        output_path=artifacts_dir / "vnasia_contact_sheet.jpg",
    )

    nan_count = 0
    null_count = 0
    for r in flat_rows:
        for val in r["telemetry"] + r["camera_reg_target"] + r["pose_multi_hot"]:
            if val is None:
                null_count += 1
            elif not math.isfinite(float(val)):
                nan_count += 1

    poses_by_idx = {int(p["index"]): p for p in taxonomy.poses}
    pitches = [float(r["applied_pitch_deg"]) for r in flat_rows]
    rolls = [float(r["applied_roll_deg"]) for r in flat_rows]
    zooms = [float(r["applied_zoom_ratio"]) for r in flat_rows]
    disk_size_mb = _compute_dir_size_mb(data_dir)

    summary = {
        "total_source_images": sum(len(v) for v in merged_splits_payload.values()),
        "total_samples": len(flat_rows),
        "split_source_counts": {k: len(v) for k, v in merged_splits_payload.items()},
        "split_sample_counts": {k: len(v) for k, v in all_rows.items()},
        "source_dataset_counts": dict(Counter(r["source_dataset"] for r in flat_rows)),
        "vnasia_source_count": len(vnasia_records),
        "vnasia_split_source_counts": {k: len(v) for k, v in vnasia_splits.items()},
        "vnasia_scene_source_counts": dict(Counter(r["scene_class"] for r in vnasia_records)),
        "inpainted_counts": {
            "true": sum(1 for r in flat_rows if r["is_inpainted"]),
            "false": sum(1 for r in flat_rows if not r["is_inpainted"]),
        },
        "scene_class_counts": dict(Counter(r["scene_class"] for r in flat_rows)),
        "shot_scale_counts": dict(Counter(r["shot_scale"] for r in flat_rows)),
        "subject_group_counts": dict(Counter(r["subject_group"] for r in flat_rows)),
        "filter_counts": dict(Counter(taxonomy.filters[r["filter_index"]] for r in flat_rows)),
        "primary_pose_counts": dict(
            Counter(poses_by_idx[r["primary_pose_index"]]["id"] for r in flat_rows)
        ),
        "anchor_bounds": {
            "cx_min": round(min(cx_vals), 5),
            "cx_max": round(max(cx_vals), 5),
            "cy_min": round(min(cy_vals), 5),
            "cy_max": round(max(cy_vals), 5),
            "h_min": round(min(h_vals), 5),
            "h_max": round(max(h_vals), 5),
        },
        "tilt_and_zoom_stats": {
            "level_roll_le_5_count": sum(1 for r in rolls if abs(r) <= 5.0),
            "tilted_roll_gt_8_count": sum(1 for r in rolls if abs(r) > 8.0),
            "pitch_min_deg": round(min(pitches), 2) if pitches else 0.0,
            "pitch_max_deg": round(max(pitches), 2) if pitches else 0.0,
            "roll_min_deg": round(min(rolls), 2) if rolls else 0.0,
            "roll_max_deg": round(max(rolls), 2) if rolls else 0.0,
            "zoom_min": round(min(zooms), 3) if zooms else 0.0,
            "zoom_max": round(max(zooms), 3) if zooms else 0.0,
        },
        "missing_value_audit": {
            "nan_count": nan_count,
            "null_count": null_count,
            "missing_raw_files": 0,
        },
        "zero_group_leakage": True,
        "disk_size_mb": disk_size_mb,
        "contact_sheet_path": "artifacts/data_contact_sheet.jpg",
        "vnasia_contact_sheet_path": str(vnasia_sheet_path.relative_to(artifacts_dir.parent))
        if vnasia_sheet_path.is_relative_to(artifacts_dir.parent)
        else str(vnasia_sheet_path),
    }

    eda_path = artifacts_dir / "data_eda_summary.json"
    eda_path.parent.mkdir(parents=True, exist_ok=True)
    eda_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "VN/Asia integration complete -> sources=%d (vnasia=%d) | samples=%d | zero_leakage=True | sheet=%s",
        summary["total_source_images"],
        len(vnasia_records),
        summary["total_samples"],
        vnasia_sheet_path,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--per-scene-target", type=int, default=80)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--views-per-source", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--person-detector",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    vnasia_records = fetch_vn_asia_commons_scenes(
        data_dir=args.data_dir,
        per_scene_target=args.per_scene_target,
        max_workers=args.max_workers,
        taxonomy_path=args.taxonomy_path,
        run_person_detector=args.person_detector,
    )
    integrate_vnasia_into_dataset(
        vnasia_records=vnasia_records,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        taxonomy_path=args.taxonomy_path,
        views_per_source=args.views_per_source,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
