"""Step 07: Upgrade manifests to 13-scene/20-pose taxonomy and crawl `tree_pole_pillar` scenes.

1. Upgrades existing `raw_index.jsonl` and `manifests/{train,val,test}.jsonl` from 12 scenes / 18 poses
   to 13 scenes / 20 poses without breaking locked `splits.json`, re-routing existing vertical roadside
   pole/tree/pillar records (`COCO` `{10, 11, 12, 14}`, `SUN397` `phone booth`, and verified VN/Asia
   pole/trunk/pillar titles) to `tree_pole_pillar` (`scene_index = 12`).
2. Crawls fresh real-world Vietnamese & Asian `tree_pole_pillar` street utility poles, lamp posts,
   tree trunks, and architectural pillars from Wikimedia Commons + Openverse CC, runs person inpainting,
   assigns leak-free `80/10/10` splits, and appends 3 homography views per source image.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from common.timing import ElapsedLogger, ensure_ssl_certs
from data_synth.core import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_TAXONOMY_PATH,
    MAX_RAW_SIDE,
    RAW_JPEG_QUALITY,
    Taxonomy,
    compute_dhash_bgr,
    compute_mean_luma,
    compute_pose_targets,
    format_dhash_hex,
    load_taxonomy,
)
from train.dataset import assert_no_group_leakage

_vnasia_mod = importlib.import_module("data_synth.03_fetch_vn_asia_scenes")
_vnopen_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")

PoliteRateLimiter = _vnopen_mod.PoliteRateLimiter
_create_http_session = _vnopen_mod._create_http_session
_decode_and_validate_photo = _vnopen_mod._decode_and_validate_photo
_request_with_backoff = _vnopen_mod._request_with_backoff
detect_person_bboxes_batch = _vnasia_mod.detect_person_bboxes_batch
is_clean_scene_text = _vnopen_mod.is_clean_scene_text
strip_accents_lower = _vnopen_mod.strip_accents_lower
synthesize_views_for_records = _vnasia_mod.synthesize_views_for_records

LOGGER = ElapsedLogger("tigris.data_synth.tree_pole_v6")

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
TREE_POLE_SCENE = "tree_pole_pillar"

TREE_POLE_TITLE_REGEX = re.compile(
    r"\b("
    r"utility pole|electric pole|telephone pole|power pole|street pole|"
    r"lamp post|lamppost|streetlight|street light|street lamp|lantern pole|"
    r"tree trunk|banyan tree|pine tree|old tree|sidewalk tree|street tree|"
    r"wooden pillar|stone pillar|temple pillar|colonnade|column"
    r")\b"
)

COMMONS_TREE_POLE_QUERIES: tuple[tuple[str, str], ...] = (
    ("Hanoi utility pole", "vietnam_open"),
    ("Saigon utility pole", "vietnam_open"),
    ("Vietnam electric pole street", "vietnam_open"),
    ("Hanoi electric wires street", "vietnam_open"),
    ("Saigon electric wires street", "vietnam_open"),
    ("Vietnam street lamp", "vietnam_open"),
    ("Hanoi tree trunk", "vietnam_open"),
    ("Vietnam banyan tree", "vietnam_open"),
    ('"Da Lat" pine tree', "vietnam_open"),
    ("Hanoi sidewalk tree", "vietnam_open"),
    ("Saigon street tree", "vietnam_open"),
    ("Hue pillar column Vietnam", "vietnam_open"),
    ("Hanoi temple pillar", "vietnam_open"),
    ("Tokyo utility pole street", "vnasia_commons"),
    ("Kyoto utility pole alley", "vnasia_commons"),
    ("Taipei street pole alley", "vnasia_commons"),
    ("Seoul street lamp alley", "vnasia_commons"),
    ("Bangkok utility pole street", "vnasia_commons"),
    ("Japan pine tree trunk", "vnasia_commons"),
)

OPENVERSE_TREE_POLE_QUERIES: tuple[str, ...] = (
    "vietnam utility pole street",
    "hanoi electric wires street",
    "saigon street wires",
    "vietnam tree trunk park",
    "da lat pine trees",
    "hanoi street trees",
    "vietnam temple pillar",
    "tokyo utility pole alley",
    "street lamp post asia",
    "park tree trunk walkway",
)


def _should_reclassify_to_tree_pole(raw_rec: dict[str, Any]) -> bool:
    ds = str(raw_rec.get("source_dataset", ""))
    if ds == "sun397":
        return str(raw_rec.get("sun397_label", "")) in {
            "phone booth",
            "lighthouse",
            "tower",
            "water tower",
            "wind_mill",
            "obelisk",
        }
    if ds == "coco":
        cats = {int(c) for c in (raw_rec.get("coco_categories") or [])}
        return bool(cats & {10, 11, 12, 14}) and str(raw_rec.get("scene_class")) != "night_city"
    text_parts = [
        str(raw_rec.get("title", "")),
        str(raw_rec.get("commons_title", "")),
        " ".join(str(t) for t in (raw_rec.get("tags") or [])),
        " ".join(str(t) for t in (raw_rec.get("commons_categories") or [])),
    ]
    lowered = strip_accents_lower(" ".join(text_parts))
    return bool(TREE_POLE_TITLE_REGEX.search(lowered))


def upgrade_existing_manifests_to_taxonomy(
    data_dir: Path,
    taxonomy: Taxonomy,
    seed: int = 42,
) -> dict[str, int]:
    """Upgrade existing `raw_index.jsonl` and `manifests/*.jsonl` in-place to match `taxonomy`."""
    raw_index_path = data_dir / "raw_index.jsonl"
    manifests_dir = data_dir / "manifests"

    raw_rows = [
        json.loads(line)
        for line in raw_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    reclassified_sources: set[str] = set()
    for rec in raw_rows:
        if str(rec.get("scene_class")) != TREE_POLE_SCENE and _should_reclassify_to_tree_pole(rec):
            rec["scene_class"] = TREE_POLE_SCENE
            rec["scene_index"] = int(taxonomy.scene_to_index[TREE_POLE_SCENE])
            reclassified_sources.add(str(rec["source_image_id"]))
        else:
            sc = str(rec["scene_class"])
            rec["scene_index"] = int(taxonomy.scene_to_index[sc])

    with raw_index_path.open("w", encoding="utf-8") as handle:
        for rec in raw_rows:
            handle.write(json.dumps(rec) + "\n")

    rng = np.random.default_rng(seed)
    n_poses = len(taxonomy.poses)
    updated_counts: dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        manifest_path = manifests_dir / f"{split_name}.jsonl"
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in rows:
            sid = str(row["source_image_id"])
            if sid in reclassified_sources:
                row["scene_class"] = TREE_POLE_SCENE
                row["scene_index"] = int(taxonomy.scene_to_index[TREE_POLE_SCENE])

            scene_class = str(row["scene_class"])
            row["scene_index"] = int(taxonomy.scene_to_index[scene_class])
            subject_group = str(
                row.get("subject_group")
                or taxonomy.index_to_subject_group.get(int(row["subject_group_code"]), "HER")
            )
            shot_scale = str(
                row.get("shot_scale")
                or taxonomy.shot_scale_names[int(row["shot_scale_index"])]
            )

            old_mh = list(row.get("pose_multi_hot") or [])
            if sid in reclassified_sources or len(old_mh) != n_poses:
                mh, primary_idx = compute_pose_targets(
                    taxonomy=taxonomy,
                    scene_class=scene_class,
                    subject_group=subject_group,
                    shot_scale=shot_scale,
                    rng=rng,
                )
                # Preserve existing primary_pose_index if not reclassified and still valid
                if sid not in reclassified_sources and 0 <= int(row.get("primary_pose_index", -1)) < len(old_mh):
                    prev_primary = int(row["primary_pose_index"])
                    mh[prev_primary] = 1.0
                    # Only switch primary to new tree/pole lean poses on compatible scenes part of the time
                    if scene_class in {"park_foliage", "street_walkway"} and shot_scale == "FULL_BODY":
                        if subject_group == "HER":
                            mh[18] = 1.0
                        elif subject_group == "HIM":
                            mh[19] = 1.0
                        primary_idx = prev_primary
                    else:
                        primary_idx = prev_primary
                row["pose_multi_hot"] = mh
                row["primary_pose_index"] = int(primary_idx)

        with manifest_path.open("w", encoding="utf-8") as mf:
            for row in rows:
                mf.write(json.dumps(row) + "\n")
        updated_counts[split_name] = len(rows)

    LOGGER.info(
        "Upgraded manifests to %d scenes / %d poses (reclassified %d existing source images to %s)",
        len(taxonomy.scene_classes),
        n_poses,
        len(reclassified_sources),
        TREE_POLE_SCENE,
    )
    return {"reclassified_sources": len(reclassified_sources), **updated_counts}


def crawl_tree_pole_sources(
    data_dir: Path,
    taxonomy: Taxonomy,
    target_new_sources: int = 180,
) -> list[dict[str, Any]]:
    """Crawl fresh Wikimedia Commons & Openverse CC `tree_pole_pillar` raw images."""
    ensure_ssl_certs()
    session = _create_http_session()
    ov_limiter = PoliteRateLimiter(min_interval_sec=1.65)
    commons_limiter = PoliteRateLimiter(min_interval_sec=0.35)

    raw_images_dir = data_dir / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)
    raw_index_path = data_dir / "raw_index.jsonl"

    existing_rows = [
        json.loads(line)
        for line in raw_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_sha1: set[str] = {str(r.get("sha1", "")) for r in existing_rows if r.get("sha1")}
    seen_keys: set[str] = {str(r.get("unique_key", "")) for r in existing_rows if r.get("unique_key")}
    seen_pageids: set[int] = {
        int(r["commons_pageid"]) for r in existing_rows if r.get("commons_pageid") is not None
    }

    collected: list[dict[str, Any]] = []
    scene_idx = int(taxonomy.scene_to_index[TREE_POLE_SCENE])

    import cv2

    # 1. Wikimedia Commons search queries
    for query, ds_tag in COMMONS_TREE_POLE_QUERIES:
        if len(collected) >= target_new_sources:
            break
        commons_limiter.wait()
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": "6",
            "gsrlimit": "35",
            "prop": "imageinfo|categories",
            "iiprop": "url|mime|size|sha1",
            "iiurlwidth": "640",
            "cllimit": "20",
        }
        resp = _request_with_backoff(session, COMMONS_API_URL, params=params, timeout=20.0)
        if resp is None or resp.status_code != 200:
            continue
        pages = ((resp.json().get("query") or {}).get("pages") or {}).values()
        for page in pages:
            if len(collected) >= target_new_sources:
                break
            pageid = int(page.get("pageid", 0) or 0)
            if pageid <= 0 or pageid in seen_pageids:
                continue
            title = str(page.get("title", "") or "")
            cats = [
                str(c.get("title", "")).replace("Category:", "")
                for c in (page.get("categories") or [])
                if isinstance(c, dict)
            ]
            combined_text = f"{title} " + " ".join(cats)
            if not is_clean_scene_text(combined_text):
                continue
            info_list = page.get("imageinfo") or []
            if not info_list:
                continue
            info = info_list[0]
            sha1 = str(info.get("sha1", "") or "")
            if sha1 and sha1 in seen_sha1:
                continue
            img_url = str(info.get("thumburl") or info.get("url") or "")
            if not img_url:
                continue

            img_resp = _request_with_backoff(session, img_url, timeout=20.0)
            if img_resp is None or img_resp.status_code != 200:
                continue
            decoded = _decode_and_validate_photo(img_resp.content, TREE_POLE_SCENE)
            if decoded is None:
                continue
            bgr, raw_sha1 = decoded
            luma = compute_mean_luma(bgr)
            if luma < 0.18 or luma > 0.92:
                continue

            h, w = bgr.shape[:2]
            if max(h, w) > MAX_RAW_SIDE:
                scale = float(MAX_RAW_SIDE) / float(max(h, w))
                bgr = cv2.resize(
                    bgr,
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            h, w = bgr.shape[:2]
            digest = sha1 or raw_sha1
            seen_sha1.add(digest)
            seen_pageids.add(pageid)

            idx_num = len(collected)
            prefix = "vnopen" if ds_tag == "vietnam_open" else "vnasia"
            source_id = f"{prefix}_tree_pole_pillar_{idx_num:03d}"
            rel_path = f"raw_images/{source_id}.jpg"
            cv2.imwrite(
                str(data_dir / rel_path),
                bgr,
                [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY],
            )
            is_vn = ds_tag == "vietnam_open"
            collected.append(
                {
                    "source_image_id": source_id,
                    "source_dataset": ds_tag,
                    "origin": "commons_v6_tree_pole",
                    "unique_key": f"commons:{pageid}",
                    "rel_path": rel_path,
                    "scene_class": TREE_POLE_SCENE,
                    "scene_index": scene_idx,
                    "title": title,
                    "tags": cats[:10],
                    "search_query": query,
                    "sha1": digest,
                    "dhash": format_dhash_hex(compute_dhash_bgr(bgr)),
                    "is_vietnam_verified": is_vn,
                    "is_asia_verified": True,
                    "width": w,
                    "height": h,
                    "person_bboxes_xyxy": [],
                    "coco_categories": [],
                    "commons_pageid": pageid,
                }
            )

    # 2. Openverse CC search queries if more needed
    for ov_query in OPENVERSE_TREE_POLE_QUERIES:
        if len(collected) >= target_new_sources:
            break
        for page_num in (1, 2):
            if len(collected) >= target_new_sources:
                break
            ov_limiter.wait()
            params = {
                "q": ov_query,
                "license": "cc0,pdm,by,by-sa",
                "page_size": "20",
                "page": str(page_num),
            }
            resp = _request_with_backoff(session, OPENVERSE_API_URL, params=params, timeout=20.0)
            if resp is None or resp.status_code != 200:
                break
            results = resp.json().get("results") or []
            if not results:
                break
            for item in results:
                if len(collected) >= target_new_sources:
                    break
                if bool(item.get("mature", False)):
                    continue
                ov_id = str(item.get("id", "") or "").strip()
                ukey = f"openverse:{ov_id}"
                if not ov_id or ukey in seen_keys:
                    continue
                thumb_url = str(item.get("thumbnail") or "").strip()
                title = str(item.get("title") or "")
                tags = [
                    str(t.get("name", ""))
                    for t in (item.get("tags") or [])
                    if isinstance(t, dict) and t.get("name")
                ]
                if not thumb_url or not is_clean_scene_text(f"{title} {' '.join(tags)}"):
                    continue
                img_resp = _request_with_backoff(session, thumb_url, timeout=20.0)
                if img_resp is None or img_resp.status_code != 200:
                    continue
                digest = hashlib.sha1(img_resp.content).hexdigest()
                if digest in seen_sha1:
                    continue
                decoded_ov = _decode_and_validate_photo(img_resp.content, TREE_POLE_SCENE)
                if decoded_ov is None:
                    continue
                bgr, _ = decoded_ov
                h, w = bgr.shape[:2]
                if max(h, w) > MAX_RAW_SIDE:
                    scale = float(MAX_RAW_SIDE) / float(max(h, w))
                    bgr = cv2.resize(
                        bgr,
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                h, w = bgr.shape[:2]
                seen_sha1.add(digest)
                seen_keys.add(ukey)

                idx_num = len(collected)
                is_vn = "vietnam" in ov_query or "hanoi" in ov_query or "saigon" in ov_query or "da lat" in ov_query or "hoi an" in ov_query
                ds_tag = "vietnam_open" if is_vn else "vnasia_commons"
                prefix = "vnopen" if is_vn else "vnasia"
                source_id = f"{prefix}_tree_pole_ov_{idx_num:03d}"
                rel_path = f"raw_images/{source_id}.jpg"
                cv2.imwrite(
                    str(data_dir / rel_path),
                    bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY],
                )
                collected.append(
                    {
                        "source_image_id": source_id,
                        "source_dataset": ds_tag,
                        "origin": "openverse_v6_tree_pole",
                        "unique_key": ukey,
                        "rel_path": rel_path,
                        "scene_class": TREE_POLE_SCENE,
                        "scene_index": scene_idx,
                        "title": title,
                        "tags": tags[:10],
                        "search_query": ov_query,
                        "sha1": digest,
                        "dhash": format_dhash_hex(compute_dhash_bgr(bgr)),
                        "is_vietnam_verified": is_vn,
                        "is_asia_verified": True,
                        "width": w,
                        "height": h,
                        "person_bboxes_xyxy": [],
                        "coco_categories": [],
                    }
                )

    if collected:
        LOGGER.info("Running person bbox detector on %d newly crawled tree_pole_pillar images...", len(collected))
        detect_person_bboxes_batch(collected, data_dir=data_dir)

    LOGGER.info("Crawled %d fresh tree_pole_pillar source images", len(collected))
    return collected


def append_new_records_leak_free(
    new_records: list[dict[str, Any]],
    data_dir: Path,
    taxonomy: Taxonomy,
    views_per_source: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Split `new_records` 80/10/10 by `source_image_id`, synthesize views, and append without touching locked splits."""
    if not new_records:
        return {"added_sources": 0, "added_views": 0}

    raw_index_path = data_dir / "raw_index.jsonl"
    splits_path = data_dir / "splits.json"
    manifests_dir = data_dir / "manifests"

    n = len(new_records)
    groups = np.array([str(r["source_image_id"]) for r in new_records])
    indices = np.arange(n)

    if n >= 10:
        gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        tr_i, tmp_i = next(gss_outer.split(indices, groups=groups))
        gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
        va_rel, te_rel = next(gss_inner.split(np.arange(len(tmp_i)), groups=groups[tmp_i]))
        split_recs = {
            "train": [new_records[i] for i in tr_i],
            "val": [new_records[i] for i in tmp_i[va_rel]],
            "test": [new_records[i] for i in tmp_i[te_rel]],
        }
    else:
        split_recs = {"train": list(new_records), "val": [], "test": []}

    with raw_index_path.open("a", encoding="utf-8") as handle:
        for rec in new_records:
            handle.write(json.dumps(rec) + "\n")

    splits_payload = json.loads(splits_path.read_text(encoding="utf-8"))
    for sp in ("train", "val", "test"):
        existing_set = set(splits_payload[sp])
        for r in split_recs[sp]:
            sid = str(r["source_image_id"])
            if sid not in existing_set:
                splits_payload[sp].append(sid)
    splits_path.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")

    all_rows: dict[str, list[dict[str, Any]]] = {}
    added_views = 0
    for sp_idx, sp in enumerate(("train", "val", "test")):
        manifest_path = manifests_dir / f"{sp}.jsonl"
        existing_rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        synth_rows = (
            synthesize_views_for_records(
                records=split_recs[sp],
                split_name=sp,
                data_dir=data_dir,
                taxonomy=taxonomy,
                views_per_source=views_per_source,
                seed=seed + 1200 + sp_idx * 31,
            )
            if split_recs[sp]
            else []
        )
        for sr, src in zip(synth_rows, [r for r in split_recs[sp] for _ in range(views_per_source)]):
            sr["is_vietnam_verified"] = bool(src.get("is_vietnam_verified", False))
        combined = existing_rows + synth_rows
        with manifest_path.open("w", encoding="utf-8") as mf:
            for row in combined:
                mf.write(json.dumps(row) + "\n")
        all_rows[sp] = combined
        added_views += len(synth_rows)

    assert_no_group_leakage(all_rows["train"], all_rows["val"], all_rows["test"])
    scene_counts = Counter(
        str(r["scene_class"]) for sp in ("train", "val", "test") for r in all_rows[sp]
    )
    LOGGER.info(
        "Appended %d new sources (%d views). Total tree_pole_pillar views across splits: %d",
        len(new_records),
        added_views,
        scene_counts[TREE_POLE_SCENE],
    )
    return {
        "added_sources": len(new_records),
        "added_views": added_views,
        "tree_pole_total_views": scene_counts[TREE_POLE_SCENE],
        "split_counts": {k: len(v) for k, v in all_rows.items()},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR / "v6_mac")
    parser.add_argument("--target-new-sources", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    taxonomy = load_taxonomy(DEFAULT_TAXONOMY_PATH)
    upgrade_stats = upgrade_existing_manifests_to_taxonomy(
        data_dir=args.data_dir,
        taxonomy=taxonomy,
        seed=args.seed,
    )
    crawled = crawl_tree_pole_sources(
        data_dir=args.data_dir,
        taxonomy=taxonomy,
        target_new_sources=args.target_new_sources,
    )
    append_stats = append_new_records_leak_free(
        new_records=crawled,
        data_dir=args.data_dir,
        taxonomy=taxonomy,
        seed=args.seed,
    )
    report_path = args.artifacts_dir / "tree_pole_expansion_report.json"
    report_path.write_text(
        json.dumps({"upgrade": upgrade_stats, "crawl": append_stats}, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Saved expansion report to %s", report_path)


if __name__ == "__main__":
    main()
