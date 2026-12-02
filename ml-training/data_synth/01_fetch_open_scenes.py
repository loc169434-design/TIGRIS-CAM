"""Step 01: Stream curated SUN397 scenes and COCO person images into data/raw_images/."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image as PILImage

from common.timing import ElapsedLogger, ensure_ssl_certs
from data_synth.core import (
    DEFAULT_DATA_DIR,
    DEFAULT_TAXONOMY_PATH,
    MAX_RAW_SIDE,
    RAW_JPEG_QUALITY,
    SUN397_LABEL_TO_SCENE,
    compute_mean_luma,
    inspect_person_bboxes,
    load_taxonomy,
    map_coco_objects_to_scene,
    map_sun397_label_to_scene,
)

LOGGER = ElapsedLogger("tigris.data_synth.fetch")


def _decode_image_bytes_to_bgr(image_field: Any) -> np.ndarray | None:
    """Decode HF Image(decode=False) dict or PIL Image into an OpenCV BGR array."""
    try:
        if isinstance(image_field, dict) and image_field.get("bytes") is not None:
            pil_img = PILImage.open(io.BytesIO(image_field["bytes"]))
        elif isinstance(image_field, PILImage.Image):
            pil_img = image_field
        else:
            return None
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            return None
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _resize_max_side(image_bgr: np.ndarray, max_side: int = MAX_RAW_SIDE) -> tuple[np.ndarray, float]:
    """Resize BGR image so max(width, height) <= max_side, returning (resized, scale)."""
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr, 1.0
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _green_fraction(image_bgr: np.ndarray) -> float:
    """Estimate foliage/green dominance in [0, 1]."""
    b, g, r = cv2.split(image_bgr.astype(np.float32) / 255.0)
    green_mask = (g > r + 0.04) & (g > b + 0.04) & (g > 0.22)
    return float(np.mean(green_mask))


def fetch_sun397_scenes(
    data_dir: Path,
    target_count: int = 3200,
    max_per_sun_label: int = 75,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stream tanganke/sun397 over HTTPS and save up to target_count curated scenes."""
    ensure_ssl_certs()
    from datasets import Image as HFImage
    from datasets import load_dataset

    taxonomy = load_taxonomy(taxonomy_path)
    raw_images_dir = data_dir / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    # Target ~balanced quota across the 12 scene classes (~270 each for 3200 total).
    num_scenes = len(taxonomy.scene_classes)
    per_scene_cap = max(1, int(np.ceil(target_count / float(num_scenes))) + 15)

    # Resolve SUN397 ClassLabel names once so we can pass Parquet row-group filters.
    probe_ds = load_dataset("tanganke/sun397", split="train", streaming=True)
    label_names: list[str] = list(probe_ds.features["label"].names)
    target_label_ids = sorted(
        idx for idx, name in enumerate(label_names) if name in SUN397_LABEL_TO_SCENE
    )

    LOGGER.info(
        "Streaming tanganke/sun397 with parquet filter (%d/%d classes, target=%d, per_scene_cap=%d)...",
        len(target_label_ids),
        len(label_names),
        target_count,
        per_scene_cap,
    )

    records: list[dict[str, Any]] = []
    scene_counts: Counter[str] = Counter()
    sun_label_counts: Counter[str] = Counter()
    rng = np.random.default_rng(seed)

    for split_name in ("train", "test"):
        if len(records) >= target_count:
            break
        ds = load_dataset(
            "tanganke/sun397",
            split=split_name,
            streaming=True,
            filters=[("label", "in", target_label_ids)],
        )
        ds = ds.cast_column("image", HFImage(decode=False))

        # Stream one shard at a time in shuffled shard order so all 12 scenes fill evenly.
        n_shards = max(1, getattr(ds, "num_shards", 1))
        shard_order = rng.permutation(n_shards).tolist()
        for shard_pos, shard_idx in enumerate(shard_order):
            if len(records) >= target_count:
                break
            shard_ds = ds.shard(num_shards=n_shards, index=int(shard_idx))
            for row in shard_ds:
                if len(records) >= target_count:
                    break
                label_idx = int(row["label"])
                label_name = label_names[label_idx]
                mapped_base = SUN397_LABEL_TO_SCENE.get(label_name)
                if mapped_base is None:
                    continue
                if sun_label_counts[label_name] >= max_per_sun_label:
                    continue

                bgr = _decode_image_bytes_to_bgr(row["image"])
                if bgr is None:
                    continue
                h0, w0 = bgr.shape[:2]
                if min(h0, w0) < 96:
                    continue

                luma = compute_mean_luma(bgr)
                scene_class = map_sun397_label_to_scene(label_name, luma=luma)
                if scene_class is None:
                    continue
                if scene_counts[scene_class] >= per_scene_cap:
                    continue

                resized, _ = _resize_max_side(bgr, MAX_RAW_SIDE)
                rh, rw = resized.shape[:2]
                source_id = f"sun397_{split_name}_{len(records):06d}"
                rel_path = f"raw_images/{source_id}.jpg"
                out_path = data_dir / rel_path
                cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY])

                scene_counts[scene_class] += 1
                sun_label_counts[label_name] += 1
                records.append(
                    {
                        "source_image_id": source_id,
                        "source_dataset": "sun397",
                        "rel_path": rel_path,
                        "scene_class": scene_class,
                        "scene_index": int(taxonomy.scene_to_index[scene_class]),
                        "sun397_label": label_name,
                        "width": int(rw),
                        "height": int(rh),
                        "person_bboxes_xyxy": [],
                        "coco_categories": [],
                    }
                )
                if len(records) % 250 == 0:
                    LOGGER.info(
                        "SUN397 progress: %d/%d fetched (split=%s shard=%d/%d, active_scenes=%d)",
                        len(records),
                        target_count,
                        split_name,
                        shard_pos + 1,
                        n_shards,
                        len(scene_counts),
                    )

    LOGGER.info("Finished SUN397 fetch: %d images across %d scene classes", len(records), len(scene_counts))
    return records


def fetch_coco_person_scenes(
    data_dir: Path,
    target_count: int = 2000,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stream detection-datasets/coco over HTTPS for 1-4 person scenes with scene cues."""
    ensure_ssl_certs()
    from datasets import Image as HFImage
    from datasets import load_dataset

    taxonomy = load_taxonomy(taxonomy_path)
    raw_images_dir = data_dir / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Streaming detection-datasets/coco (target=%d)...", target_count)

    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    scene_counts: Counter[str] = Counter()

    for split_name in ("train", "val"):
        if len(records) >= target_count:
            break
        ds = load_dataset("detection-datasets/coco", split=split_name, streaming=True)
        ds = ds.cast_column("image", HFImage(decode=False))
        ds = ds.shuffle(seed=seed, buffer_size=64)

        for row_idx, row in enumerate(ds):
            if len(records) >= target_count:
                break
            image_id = int(row["image_id"])
            if image_id in seen_ids:
                continue

            objs = row["objects"]
            categories = [int(c) for c in objs["category"]]
            bboxes = objs["bbox"]
            person_bboxes_raw = [bb for cat, bb in zip(categories, bboxes) if cat == 0]
            if not (1 <= len(person_bboxes_raw) <= 6):
                continue

            w0 = int(row["width"])
            h0 = int(row["height"])
            info = inspect_person_bboxes(person_bboxes_raw, width=w0, height=h0)
            if not info["valid"] or not (1 <= info["count"] <= 4):
                continue
            if not (0.03 <= info["area_fraction"] <= 0.55):
                continue

            bgr = _decode_image_bytes_to_bgr(row["image"])
            if bgr is None:
                continue
            actual_h, actual_w = bgr.shape[:2]
            if min(actual_h, actual_w) < 120:
                continue

            luma = compute_mean_luma(bgr)
            green_frac = _green_fraction(bgr)
            scene_class = map_coco_objects_to_scene(
                categories=categories,
                luma=luma,
                green_fraction=green_frac,
            )

            resized, scale = _resize_max_side(bgr, MAX_RAW_SIDE)
            rh, rw = resized.shape[:2]
            sx = float(rw) / float(actual_w)
            sy = float(rh) / float(actual_h)
            scaled_bboxes = [
                [
                    round(float(bb[0]) * sx, 2),
                    round(float(bb[1]) * sy, 2),
                    round(float(bb[2]) * sx, 2),
                    round(float(bb[3]) * sy, 2),
                ]
                for bb in info["bboxes"]
            ]

            source_id = f"coco_{image_id}"
            rel_path = f"raw_images/{source_id}.jpg"
            cv2.imwrite(str(data_dir / rel_path), resized, [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY])

            seen_ids.add(image_id)
            scene_counts[scene_class] += 1
            records.append(
                {
                    "source_image_id": source_id,
                    "source_dataset": "coco",
                    "rel_path": rel_path,
                    "scene_class": scene_class,
                    "scene_index": int(taxonomy.scene_to_index[scene_class]),
                    "width": int(rw),
                    "height": int(rh),
                    "person_bboxes_xyxy": scaled_bboxes,
                    "coco_categories": sorted(set(categories)),
                }
            )
            if len(records) % 250 == 0:
                LOGGER.info(
                    "COCO progress: %d/%d fetched (scanned=%d, scenes=%d)",
                    len(records),
                    target_count,
                    row_idx + 1,
                    len(scene_counts),
                )

    LOGGER.info("Finished COCO fetch: %d images across %d scene classes", len(records), len(scene_counts))
    return records


def run_fetch(
    data_dir: Path = DEFAULT_DATA_DIR,
    sun_target: int = 3200,
    coco_target: int = 2000,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    seed: int = 42,
) -> Path:
    """Fetch SUN397 + COCO scenes and write data/raw_index.jsonl."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    sun_records = fetch_sun397_scenes(
        data_dir=data_dir,
        target_count=sun_target,
        taxonomy_path=taxonomy_path,
        seed=seed,
    )
    coco_records = fetch_coco_person_scenes(
        data_dir=data_dir,
        target_count=coco_target,
        taxonomy_path=taxonomy_path,
        seed=seed,
    )

    all_records = sun_records + coco_records
    index_path = data_dir / "raw_index.jsonl"
    with index_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")

    LOGGER.info(
        "Wrote %d raw records (SUN397=%d, COCO=%d) to %s",
        len(all_records),
        len(sun_records),
        len(coco_records),
        index_path,
    )
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--sun-target", type=int, default=3200)
    parser.add_argument("--coco-target", type=int, default=2000)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_fetch(
        data_dir=args.data_dir,
        sun_target=args.sun_target,
        coco_target=args.coco_target,
        taxonomy_path=args.taxonomy_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
