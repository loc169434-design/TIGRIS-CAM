"""Stage 2 v20 Shard C Harvester: Diverse Urban Props, Architectural & Mountain/Floral Scenic Commons Photos.

Harvests and caches 460+ (minimum >= 420) unique Creative Commons / Public Domain 640px photographs
from Wikimedia Commons (`iiurlwidth=640`, `generator=search`, `gsrnamespace=6`, `gsrlimit=50`,
polite `User-Agent`, max 3 download threads with exponential backoff on 429/503 and CirrusSearch busy errors)
into `ml-training/data/open_media/v20_shard_urban_scenic/`:
  - `images/v20_cc_<commons_pageid>.jpg` (`min(width, height) >= 256`, `max(width, height) <= 640`)
  - `shard_urban_scenic_index.jsonl`

Covers 13 real-world prop & scenic classes across 3 balanced buckets (~155-165+ each):
  1. Scenic & Botanical (`mountain_scenic_view`, `garden_flowers`, `park_foliage`)
  2. Urban Street & Props (`vehicle_motorbike_side`, `street_walkway`, `crosswalk_intersection`,
     `tree_pole_pillar`, `wall_facade`)
  3. Architectural & Indoor Check-in (`ledge_bench`, `stairs_steps`, `mirror_elevator_indoor`,
     `bookstore_workspace`, `open_plaza`)

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming distance < 8
rejected) against all existing repository indices (`raw_index.jsonl` including on-disk `raw_images/`,
`v18_scenic_index.jsonl`, `v19_holiday_index.jsonl`, `attribution.jsonl`) and within this shard.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image as PILImage

from common.timing import ElapsedLogger, ensure_ssl_certs
from data_synth.core import (
    DEFAULT_DATA_DIR,
    compute_dhash_bgr,
    compute_mean_luma,
    dhash_hamming_distance,
    format_dhash_hex,
)
from models.tigris_director_net import SCENE_CLASSES

_vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

LOGGER = ElapsedLogger("tigris.data_synth.v20_shard_urban_scenic")

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchBot/2.0 "
    "(https://github.com/loctandev/tigriscam; urban-scenic-harvester@tigriscam.local) "
    "python-requests"
)

MAX_DOWNLOAD_THREADS = 3
THUMB_TARGET_MAX_SIDE = 640
MIN_DECODED_SIDE = 256
JPEG_SAVE_QUALITY = 92
MAX_FALLBACK_ORIGINAL_BYTES = 3_200_000
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

SHARD_REL_DIR = "open_media/v20_shard_urban_scenic"
SHARD_INDEX_FILENAME = "shard_urban_scenic_index.jsonl"
SOURCE_DATASET_TAG = "v20_wikimedia_urban_scenic"

# Balanced targets across the 3 mandated buckets (total target = 492 >= 420 floor; >= 160 per bucket)
URBAN_SCENIC_TARGETS: dict[str, int] = {
    # Bucket 1: Mountain, Floral & Park (~164 target)
    "mountain_scenic_view": 60,
    "garden_flowers": 54,
    "park_foliage": 50,
    # Bucket 2: Vehicles, Sidewalk, Crosswalk, Poles & Heritage Facades (~164 target)
    "vehicle_motorbike_side": 38,
    "street_walkway": 34,
    "crosswalk_intersection": 30,
    "tree_pole_pillar": 30,
    "wall_facade": 32,
    # Bucket 3: Benches, Stairs, Mirrors, Bookstores & Plazas (~164 target)
    "ledge_bench": 34,
    "stairs_steps": 34,
    "mirror_elevator_indoor": 30,
    "bookstore_workspace": 32,
    "open_plaza": 34,
}

# Rich, orthogonal Wikimedia Commons photographic search queries per scene_class.
URBAN_SCENIC_QUERIES: dict[str, tuple[str, ...]] = {
    "mountain_scenic_view": (
        '"Da Lat" pine hill Vietnam',
        '"Da Lat" valley landscape',
        "Sapa rice terrace mountain Vietnam",
        "Sapa misty valley",
        '"Ha Giang" mountain pass Vietnam',
        '"Moc Chau" tea hill',
        '"Tam Dao" mountain Vietnam',
        "mountain cafe terrace view",
        "wooden balcony mountain overlook",
        "misty mountain ridge Asia",
        "alpine meadow mountain ridge",
        "pine forest mountain hillside",
        "tea plantation hillside mountain",
        "valley overlook wooden deck",
        "mountain viewpoint terrace railing",
        "Taiwan high mountain valley mist",
    ),
    "garden_flowers": (
        "bougainvillea garden courtyard",
        "bougainvillea flowers wall street",
        "hydrangea garden pathway",
        "hydrangea park blooming",
        "botanical garden flower path",
        '"Da Lat" flower garden',
        "rose garden archway walkway",
        "flower garden footpath trees",
        "cherry blossom park pathway",
        "azalea garden walkway",
        "tulip garden park pathway",
        "lavender field garden path",
        "floral courtyard potted flowers",
        "plum blossom garden walkway",
        "camellia flower garden path",
    ),
    "park_foliage": (
        "park tree avenue footpath",
        "shaded park walkway trees",
        "botanical garden tree pathway",
        "Hanoi park lake trees",
        "Saigon green park trees",
        "bamboo forest footpath",
        "urban park green promenade",
        "lush garden footpath foliage",
        "pine grove park trail",
        "banyan tree park courtyard",
        "ginkgo tree avenue walkway",
        "maple trees park footpath",
        "city park lawn trees pathway",
        "tropical botanical park trees",
    ),
    "vehicle_motorbike_side": (
        "parked scooter sidewalk Vietnam",
        "scooter parked street Hanoi",
        "Vespa scooter parked sidewalk",
        "motorbikes parked sidewalk Saigon",
        "parked scooter cafe shopfront",
        "scooter parked street Taipei",
        "vintage sedan parked street curb",
        "classic car parked city street",
        "retro car parked brick wall",
        "parked motorcycle alley Asia",
        "scooter parked yellow wall",
        "city bicycle parked shopfront",
        "moped scooter parked curb",
        "vintage car parked tree street",
        "parked scooters street Asia",
    ),
    "street_walkway": (
        "Hanoi Old Quarter street sidewalk",
        '"Hoi An" ancient street daytime',
        "Saigon sidewalk street trees",
        "Kyoto traditional street alley",
        "Taipei neighborhood street sidewalk",
        "tree lined city sidewalk cafes",
        "pedestrian alley shopfronts Asia",
        "cobblestone pedestrian street buildings",
        "brick sidewalk urban neighborhood",
        "quiet street walkway trees shops",
        "Seoul neighborhood alley sidewalk",
        "Bangkok street sidewalk trees",
        "colonial street sidewalk Vietnam",
        "paved pedestrian lane town",
    ),
    "crosswalk_intersection": (
        "zebra crossing city street",
        "pedestrian crosswalk urban street",
        "Tokyo crosswalk street intersection",
        "Seoul pedestrian crossing street",
        "Taipei street intersection crosswalk",
        "city intersection pedestrian crossing",
        "urban avenue zebra crosswalk",
        "crosswalk traffic signal street corner",
        "Saigon street intersection daytime",
        "pedestrian crossing downtown buildings",
        "street corner crosswalk trees",
        "Hong Kong street crosswalk daytime",
        "Osaka street intersection crosswalk",
        "city street zebra crossing buildings",
    ),
    "tree_pole_pillar": (
        "street lamp post sidewalk trees",
        "iron lamppost park walkway",
        "utility pole street alley Japan",
        "Hanoi sidewalk tree trunk",
        "stone colonnade pillars walkway",
        "covered arcade columns sidewalk",
        "wooden pillars corridor temple",
        "concrete pillars covered walkway",
        "vintage streetlight brick sidewalk",
        "tree trunk curb city street",
        "veranda columns courtyard walkway",
        "street pole wires alley Asia",
        "park lamp post tree avenue",
        "classical portico columns steps",
    ),
    "wall_facade": (
        '"Hoi An" yellow wall',
        "Hanoi colonial yellow building",
        "heritage shophouse facade Penang",
        "vintage shophouse facade Singapore",
        "colonial villa facade Vietnam",
        "weathered stucco wall window",
        "brick building facade wooden door",
        "pastel building facade street",
        "ivy covered brick wall sidewalk",
        "terracotta facade arched windows",
        "old town colorful facade window",
        "courtyard yellow wall wooden window",
        "traditional shophouse wall Asia",
        "painted plaster wall wooden window",
    ),
    "ledge_bench": (
        "wooden park bench shaded path",
        "park bench under trees",
        "stone bench garden courtyard",
        "iron park bench botanical garden",
        "lakeside park bench walkway",
        "wooden bench courtyard plants",
        "promenade bench city park",
        "garden bench flower border",
        "pavilion wooden bench park",
        "plaza stone ledge bench",
        "park bench autumn trees",
        "courtyard seating wooden bench",
        "empty park bench green lawn",
        "brick patio wooden bench",
    ),
    "stairs_steps": (
        "outdoor stone staircase garden",
        "stone steps park hillside",
        "temple stone stairway trees",
        "architectural outdoor stairs concrete",
        "alleyway stone steps street",
        "courtyard stone steps railing",
        "wide plaza stone steps",
        "brick garden steps handrail",
        "historic outdoor stone staircase",
        "hillside pedestrian steps town",
        "terrace stone stairs plants",
        "park stairway handrail trees",
        "entrance stone steps building",
        "old stone stairway alley",
    ),
    "mirror_elevator_indoor": (
        "elevator interior cabin doors",
        "modern elevator interior mirror",
        "passenger elevator interior",
        "hotel elevator lobby doors",
        "full length mirror room interior",
        "dressing mirror boutique interior",
        "dance studio mirror wall",
        "fitness studio mirror wall",
        "hair salon mirror stations interior",
        "fitting room mirror interior",
        "hallway mirror console interior",
        "wardrobe mirror bedroom interior",
        "mirrored corridor hotel lobby",
        "standing mirror interior studio",
        "barbershop mirror chairs interior",
        "elevator hall corridor modern",
    ),
    "bookstore_workspace": (
        "independent bookstore interior shelves",
        "bookshop wooden bookshelves aisle",
        "bookstore reading table chairs",
        "secondhand bookshop shelves",
        "library wooden reading table",
        "modern library study desk",
        "book cafe interior shelves",
        "wooden study desk bookshelf",
        "cozy reading corner armchair books",
        "coworking space wooden desk",
        "home office desk bookshelf window",
        "public library bookshelves aisle",
        "university library reading room tables",
        "wooden writing table books lamp",
    ),
    "open_plaza": (
        "pedestrian town square architecture",
        "public plaza paved square",
        "courtyard plaza historic buildings",
        "civic square fountain buildings",
        "museum forecourt public plaza",
        "cobblestone town square daytime",
        "Hanoi square courtyard daytime",
        "Saigon pedestrian walking plaza",
        "university campus open courtyard",
        "cultural center open plaza",
        "paved esplanade public square",
        "city hall plaza pedestrian",
        "temple courtyard paved square",
        "arches public square courtyard",
    ),
}

EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "herbarium",
    "close-up of a flower",
    "pollen",
    "stamen",
    "pistil",
    "microscope",
    "micrograph",
    "x-ray",
    "radiograph",
    "screenshot",
    "book cover",
    "title page",
    "page from",
    "scanned page",
    "manuscript",
    "calligraphy",
    "sheet music",
    "floor plan",
    "blueprint",
    "elevation drawing",
    "cross section",
    "3d render",
    "blender",
    "minecraft",
    "second life",
    "accident",
    "crash",
    "wreck",
    "flood",
    "earthquake",
    "landslide",
    "protest",
    "riot",
    "police car",
    "ambulance",
    "fire engine",
    "garbage truck",
    "dump truck",
    "excavator",
    "bulldozer",
    # Keep orthogonal from sibling festive & night/beach shards to maximize v20 cross-shard uniqueness
    "christmas tree",
    "lunar new year",
    "sandy beach ocean",
)


class PoliteRateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, min_interval_sec: float) -> None:
        self.min_interval_sec = float(min_interval_sec)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_s = self._next_allowed - now
                self._next_allowed += self.min_interval_sec
            else:
                sleep_s = 0.0
                self._next_allowed = now + self.min_interval_sec
        if sleep_s > 0.0:
            time.sleep(sleep_s)


def _create_session(pool_size: int = 4) -> requests.Session:
    ensure_ssl_certs()
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/json,image/jpeg,image/png,image/webp,*/*;q=0.8",
        }
    )
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _request_with_exponential_backoff(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    limiter: PoliteRateLimiter | None = None,
    max_retries: int = 5,
    timeout: float = 18.0,
    expect_json: bool = False,
) -> requests.Response | dict[str, Any] | None:
    """Polite HTTP GET with exponential backoff + jitter on 429/503/5xx AND MediaWiki CirrusSearch busy errors."""
    for attempt in range(max_retries):
        if limiter is not None:
            limiter.wait()
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                if not expect_json:
                    return resp
                try:
                    payload = resp.json()
                except ValueError:
                    return None
                err = payload.get("error")
                if isinstance(err, dict):
                    code = str(err.get("code", "")).lower()
                    if any(
                        transient in code
                        for transient in ("too-busy", "maxlag", "ratelimited", "backend-error", "timeout", "dbquery")
                    ):
                        wait_s = min(16.0, (1.4 * (2**attempt)) + random.uniform(0.15, 0.75))
                        time.sleep(wait_s)
                        continue
                    return None
                return payload

            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after and retry_after.strip().isdigit():
                    base_wait = float(retry_after.strip())
                else:
                    base_wait = 1.4 * (2**attempt)
                time.sleep(min(20.0, base_wait + random.uniform(0.15, 0.75)))
                continue
            return None
        except requests.RequestException:
            time.sleep(min(15.0, (1.1 * (2**attempt)) + random.uniform(0.1, 0.5)))
    return None


def is_valid_cc_or_pd_license(extmetadata: dict[str, Any]) -> tuple[bool, str, str]:
    """Verify authentic Creative Commons (CC0 / CC BY / CC BY-SA) or Public Domain license."""
    non_free = str((extmetadata.get("NonFree") or {}).get("value", "")).strip().lower()
    if non_free in {"true", "1", "yes"}:
        return False, "", ""

    lic_short = str((extmetadata.get("LicenseShortName") or {}).get("value", "")).strip()
    usage_terms = str((extmetadata.get("UsageTerms") or {}).get("value", "")).strip()
    lic_url = str((extmetadata.get("LicenseUrl") or {}).get("value", "")).strip()

    combined = f"{lic_short} {usage_terms} {lic_url}".lower()
    if not lic_short and not usage_terms:
        return False, "", ""

    # Reject non-commercial, no-derivatives, copyrighted non-free, or fair-use
    if any(
        bad in combined
        for bad in ("by-nc", "by-nd", "nc-sa", "nc-nd", "noncommercial", "non-commercial", "no derivatives", "fair use", "all rights reserved")
    ):
        return False, "", ""

    low_short = lic_short.lower()
    is_cc = (
        low_short.startswith("cc ")
        or low_short.startswith("cc-")
        or low_short in {"cc0", "cc-zero"}
        or "creative commons" in usage_terms.lower()
    )
    is_pd = (
        "public domain" in combined
        or low_short == "pd"
        or low_short.startswith("pd-")
    )
    if not (is_cc or is_pd):
        return False, "", ""

    clean_label = lic_short if lic_short else usage_terms[:48]
    return True, clean_label, lic_url


def is_clean_urban_scenic_metadata(title: str, categories: list[str], scene_class: str) -> bool:
    """Filter out maps, scans, diagrams, macro specimens, and off-topic files."""
    blob = f"{title} " + " ".join(categories)
    if scene_class == "mirror_elevator_indoor":
        # Allow clean modern hotel vanity/wardrobe mirrors while still applying core text cleanliness
        scrubbed_blob = re.sub(r"\bbathroom\b", "interior", blob, flags=re.IGNORECASE)
        if not is_clean_scene_text(scrubbed_blob):
            return False
    else:
        if not is_clean_scene_text(blob):
            return False

    low = strip_accents_lower(blob)
    if any(sub in low for sub in EXTRA_EXCLUDE_SUBSTRINGS):
        return False

    # Reject portrait busts / headshots of politicians or celebrities when harvesting scene environments
    if any(
        bad in low
        for bad in (
            "official portrait",
            "headshot",
            "mugshot",
            "press conference",
            "passport",
            "autograph",
            "coat of arms",
            " postage ",
        )
    ):
        return False

    if scene_class == "mountain_scenic_view" and any(
        bad in low for bad in ("coral", "underwater", "subway", "elevator", "supermarket", "kitchen")
    ):
        return False
    if scene_class == "bookstore_workspace" and any(
        bad in low for bad in ("scanned book", "wikimedia book", "djvu", "pdf", "gravestone")
    ):
        return False
    return True


def passes_urban_scenic_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Ensure natural photographic dynamic range, color fidelity, and scene-consistent optics."""
    h, w = bgr.shape[:2]
    if min(h, w) < MIN_DECODED_SIDE:
        return False
    aspect = float(w) / float(h)
    if not (0.42 <= aspect <= 2.40):
        return False

    if float(np.std(bgr)) < 21.0:
        return False

    # Reject white-background isolated product cutouts or line-art scans
    white_frac = float(np.mean(np.all(bgr >= 246, axis=2)))
    if white_frac > 0.18:
        return False
    black_frac = float(np.mean(np.all(bgr <= 6, axis=2)))
    if black_frac > 0.35:
        return False

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    mean_sat = float(sat.mean())
    luma = compute_mean_luma(bgr)

    # Indoor architectural / stainless elevator / stone stairs can have subtler saturation than gardens
    min_sat = (
        0.032
        if scene_class in {"mirror_elevator_indoor", "stairs_steps", "crosswalk_intersection", "open_plaza"}
        else 0.048
    )
    if mean_sat < min_sat:
        return False

    if not (0.15 <= luma <= 0.90):
        return False

    if scene_class == "mountain_scenic_view":
        if luma < 0.21:
            return False
        top_val = float(val[: int(h * 0.48), :].mean())
        green_blue_mist = ((hue >= 26) & (hue <= 138) & (val >= 0.20)) | ((val >= 0.52) & (sat <= 0.44))
        return top_val >= 0.30 and float(green_blue_mist.mean()) >= 0.20

    if scene_class == "garden_flowers":
        if luma < 0.20:
            return False
        botanical = ((hue >= 25) & (hue <= 96) & (sat >= 0.16)) | (
            (sat >= 0.24) & (val >= 0.28) & ((hue <= 26) | (hue >= 100))
        )
        return float(botanical.mean()) >= 0.14

    if scene_class == "park_foliage":
        if luma < 0.19:
            return False
        foliage_or_earth = (hue >= 18) & (hue <= 98) & (sat >= 0.14) & (val >= 0.16)
        return float(foliage_or_earth.mean()) >= 0.14

    return True


def load_existing_dedup_state(
    data_dir: Path,
) -> tuple[set[int], set[str], list[int]]:
    """Load `commons_pageid`, `sha1`, and 64-bit `dHash` across ALL prior TIGRIS indices & raw images."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes: list[int] = []
    seen_dhash_set: set[int] = set()

    def _add_dhash(val: int) -> None:
        val64 = int(val) & 0xFFFFFFFFFFFFFFFF
        if val64 not in seen_dhash_set:
            seen_dhash_set.add(val64)
            seen_dhashes.append(val64)

    candidate_jsonl_paths = [
        data_dir / "raw_index.jsonl",
        data_dir / "open_media" / "raw_index.jsonl",
        data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl",
        data_dir / "open_media" / "attribution.jsonl",
    ]

    loaded_files = 0
    computed_disk_hashes = 0
    for jpath in candidate_jsonl_paths:
        if not jpath.is_file():
            continue
        loaded_files += 1
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec.get("commons_pageid")
            if pid is not None:
                try:
                    pid_int = int(pid)
                    if pid_int > 0:
                        seen_pageids.add(pid_int)
                except (TypeError, ValueError):
                    pass

            sha1_str = str(rec.get("sha1") or "").strip().lower()
            if sha1_str:
                seen_sha1s.add(sha1_str)

            dh_str = str(rec.get("dhash_hex") or rec.get("dhash") or "").strip()
            has_dh = False
            if dh_str:
                try:
                    _add_dhash(int(dh_str, 16))
                    has_dh = True
                except ValueError:
                    pass

            # Compute on-disk dHash & SHA1 for legacy raw_index / attribution photos lacking stored hashes
            if not has_dh or not sha1_str:
                rel = rec.get("image_rel_path") or rec.get("rel_path")
                if rel:
                    disk_p = data_dir / str(rel)
                elif rec.get("file"):
                    disk_p = data_dir / "open_media" / str(rec["file"])
                else:
                    disk_p = None
                if disk_p is not None and disk_p.is_file():
                    if not sha1_str:
                        seen_sha1s.add(hashlib.sha1(disk_p.read_bytes()).hexdigest())
                    if not has_dh:
                        img = cv2.imread(str(disk_p))
                        if img is not None:
                            _add_dhash(compute_dhash_bgr(img))
                            computed_disk_hashes += 1

    LOGGER.info(
        "Loaded prior dedup state from %d index files: %d pageids, %d sha1s, %d 64-bit dHashes (%d computed from disk)",
        loaded_files,
        len(seen_pageids),
        len(seen_sha1s),
        len(seen_dhashes),
        computed_disk_hashes,
    )
    return seen_pageids, seen_sha1s, seen_dhashes


def _is_dhash_near_duplicate(cand_dhash: int, existing_dhashes: list[int], min_hamming: int = 8) -> bool:
    """Return True if `cand_dhash` has Hamming distance `< min_hamming` to any existing 64-bit dHash."""
    c64 = int(cand_dhash) & 0xFFFFFFFFFFFFFFFF
    for old_h in existing_dhashes:
        if ((c64 ^ old_h) & 0xFFFFFFFFFFFFFFFF).bit_count() < min_hamming:
            return True
    return False


def _prepare_640_jpeg_bytes(raw_bytes: bytes) -> tuple[bytes, np.ndarray, str] | None:
    """Decode candidate bytes, enforce `min_side >= 256` & `max_side <= 640`, and return final JPEG bytes + BGR."""
    if not raw_bytes or len(raw_bytes) < 2000:
        return None
    raw_sha1 = hashlib.sha1(raw_bytes).hexdigest()
    try:
        with PILImage.open(io.BytesIO(raw_bytes)) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if max(h, w) > THUMB_TARGET_MAX_SIDE:
        scale = float(THUMB_TARGET_MAX_SIDE) / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

    if min(h, w) < MIN_DECODED_SIDE:
        return None

    # Keep exact Wikimedia JPEG bytes if already a <=640px JPEG; otherwise encode clean JPEG at quality 92
    is_jpeg_magic = len(raw_bytes) > 3 and raw_bytes[:3] == b"\xff\xd8\xff"
    if is_jpeg_magic and max(rgb.shape[:2]) <= THUMB_TARGET_MAX_SIDE:
        final_bytes = raw_bytes
    else:
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_SAVE_QUALITY])
        if not ok:
            return None
        final_bytes = enc.tobytes()

    # Verify OpenCV cleanly decodes the exact JPEG bytes that will live on disk
    arr = np.frombuffer(final_bytes, dtype=np.uint8)
    decoded_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded_bgr is None:
        return None
    dh, dw = decoded_bgr.shape[:2]
    if min(dh, dw) < MIN_DECODED_SIDE or max(dh, dw) > THUMB_TARGET_MAX_SIDE:
        return None

    return final_bytes, decoded_bgr, raw_sha1


def search_commons_candidates_for_query(
    session: requests.Session,
    api_limiter: PoliteRateLimiter,
    query: str,
    scene_class: str,
    seen_pageids: set[int],
    gsroffset: int = 0,
) -> tuple[list[dict[str, Any]], int | None]:
    """Query Wikimedia Commons (`generator=search`, `gsrnamespace=6`, `gsrlimit=50`, `iiurlwidth=640`)."""
    params: dict[str, Any] = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo|categories",
        "cllimit": "max",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": THUMB_TARGET_MAX_SIDE,
    }
    if gsroffset > 0:
        params["gsroffset"] = int(gsroffset)

    payload = _request_with_exponential_backoff(
        session=session,
        url=COMMONS_API_URL,
        params=params,
        limiter=api_limiter,
        max_retries=5,
        timeout=18.0,
        expect_json=True,
    )
    if not isinstance(payload, dict):
        return [], None

    next_offset: int | None = None
    cont = payload.get("continue")
    if isinstance(cont, dict) and "gsroffset" in cont:
        try:
            next_offset = int(cont["gsroffset"])
        except (TypeError, ValueError):
            next_offset = None

    pages = payload.get("query", {}).get("pages", {})
    candidates: list[dict[str, Any]] = []
    for page_key, page in pages.items():
        try:
            pageid = int(page.get("pageid", page_key))
        except (TypeError, ValueError):
            continue
        if pageid <= 0 or pageid in seen_pageids:
            continue

        title = str(page.get("title", ""))
        cats = [
            str(c.get("title", "")).removeprefix("Category:")
            for c in (page.get("categories") or [])
        ]
        if not is_clean_urban_scenic_metadata(title, cats, scene_class):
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
        if min(orig_w, orig_h) < 280:
            continue
        orig_aspect = float(orig_w) / float(max(1, orig_h))
        # Guarantee scaled 640px thumbnail keeps min(width, height) >= 256 (256 / 640 = 0.40)
        if not (0.43 <= orig_aspect <= 2.32):
            continue

        thumb_w = int(info.get("thumbwidth", 0) or 0)
        thumb_h = int(info.get("thumbheight", 0) or 0)
        if thumb_w > 0 and thumb_h > 0 and min(thumb_w, thumb_h) < MIN_DECODED_SIDE:
            continue

        ext = info.get("extmetadata") or {}
        lic_ok, lic_label, lic_url = is_valid_cc_or_pd_license(ext)
        if not lic_ok:
            continue

        artist_raw = str((ext.get("Artist") or {}).get("value", "Wikimedia Commons"))
        artist = re.sub(r"<[^>]+>", "", artist_raw).strip()
        artist = re.sub(r"\s+", " ", artist)[:120] or "Wikimedia Commons"

        dl_url = info.get("thumburl") or (
            info.get("url")
            if 0 < int(info.get("size", 0) or 0) <= MAX_FALLBACK_ORIGINAL_BYTES
            else None
        )
        if not dl_url:
            continue

        candidates.append(
            {
                "scene_class": scene_class,
                "commons_pageid": pageid,
                "title": title,
                "categories": cats[:16],
                "query": query,
                "license": lic_label,
                "license_url": lic_url,
                "artist": artist,
                "download_url": str(dl_url),
            }
        )
    return candidates, next_offset


def _write_shard_index(index_path: Path, records: list[dict[str, Any]]) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (str(r["scene_class"]), str(r["source_image_id"])))
    tmp_path = index_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for rec in ordered:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(index_path)


def verify_shard_integrity(
    data_dir: Path,
    records: list[dict[str, Any]],
    prior_pageids: set[int],
    prior_sha1s: set[str],
    prior_dhashes: list[int],
    min_required: int = 420,
) -> dict[str, Any]:
    """Audit every cached JPEG on disk and verify zero overlap / zero near-duplicates."""
    assert len(records) >= min_required, f"Expected >= {min_required} records, got {len(records)}"

    seen_sids: set[str] = set()
    shard_pids: set[int] = set()
    shard_sha1s: set[str] = set()
    shard_dhashes: list[int] = []
    valid_scenes = set(SCENE_CLASSES)

    for rec in records:
        sid = str(rec["source_image_id"])
        sc = str(rec["scene_class"])
        pid = int(rec["commons_pageid"])
        sha1 = str(rec["sha1"]).lower()
        dhash_val = int(str(rec["dhash_hex"]), 16)
        rel_path = str(rec["image_rel_path"])
        img_path = data_dir / rel_path

        assert sc in valid_scenes, f"Invalid scene_class {sc}"
        assert sid not in seen_sids, f"Duplicate source_image_id {sid}"
        assert pid not in prior_pageids and pid not in shard_pids, f"Duplicate commons_pageid {pid}"
        assert sha1 not in prior_sha1s and sha1 not in shard_sha1s, f"Duplicate sha1 {sha1}"
        assert not _is_dhash_near_duplicate(dhash_val, prior_dhashes, 8), f"Prior dHash collision for {sid}"
        assert not _is_dhash_near_duplicate(dhash_val, shard_dhashes, 8), f"Intra-shard dHash collision for {sid}"

        assert img_path.is_file(), f"Missing JPEG on disk: {img_path}"
        disk_bytes = img_path.read_bytes()
        assert hashlib.sha1(disk_bytes).hexdigest() == sha1, f"Disk SHA1 mismatch for {img_path}"
        bgr = cv2.imread(str(img_path))
        assert bgr is not None, f"Failed to decode JPEG: {img_path}"
        h, w = bgr.shape[:2]
        assert min(h, w) >= MIN_DECODED_SIDE, f"Image too small ({w}x{h}) for {img_path}"
        assert max(h, w) <= THUMB_TARGET_MAX_SIDE, f"Image exceeds 640px ({w}x{h}) for {img_path}"

        seen_sids.add(sid)
        shard_pids.add(pid)
        shard_sha1s.add(sha1)
        shard_dhashes.append(dhash_val)

    by_scene = dict(sorted(Counter(str(r["scene_class"]) for r in records).items()))
    return {
        "total_unique_cc_photos": len(records),
        "by_scene": by_scene,
        "bucket_counts": {
            "mountain_floral_park": sum(
                by_scene.get(k, 0) for k in ("mountain_scenic_view", "garden_flowers", "park_foliage")
            ),
            "vehicles_street_crosswalk_poles_walls": sum(
                by_scene.get(k, 0)
                for k in (
                    "vehicle_motorbike_side",
                    "street_walkway",
                    "crosswalk_intersection",
                    "tree_pole_pillar",
                    "wall_facade",
                )
            ),
            "bench_stairs_mirror_bookstore_plaza": sum(
                by_scene.get(k, 0)
                for k in (
                    "ledge_bench",
                    "stairs_steps",
                    "mirror_elevator_indoor",
                    "bookstore_workspace",
                    "open_plaza",
                )
            ),
        },
    }


def harvest_v20_urban_scenic(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_total_target: int = 420,
) -> dict[str, Any]:
    """Harvest and cache >= 420 unique CC 640px Wikimedia Commons photos for v20 urban & scenic classes."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    for sc in URBAN_SCENIC_TARGETS:
        if sc not in SCENE_CLASSES:
            raise ValueError(f"Unknown scene_class '{sc}' not in SCENE_CLASSES")

    shard_dir = data_dir / SHARD_REL_DIR
    img_dir = shard_dir / "images"
    index_path = shard_dir / SHARD_INDEX_FILENAME
    img_dir.mkdir(parents=True, exist_ok=True)

    prior_pageids, prior_sha1s, prior_dhashes = load_existing_dedup_state(data_dir)

    seen_pageids: set[int] = set(prior_pageids)
    seen_sha1s: set[str] = set(prior_sha1s)
    all_dhashes: list[int] = list(prior_dhashes)

    accepted_records: list[dict[str, Any]] = []
    if index_path.is_file():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img_p = data_dir / str(rec.get("image_rel_path", ""))
            if not img_p.is_file():
                continue
            bgr = cv2.imread(str(img_p))
            if bgr is None or min(bgr.shape[:2]) < MIN_DECODED_SIDE:
                continue
            pid = int(rec["commons_pageid"])
            sha1 = str(rec["sha1"]).lower()
            dh = int(str(rec["dhash_hex"]), 16)
            if pid in seen_pageids or sha1 in seen_sha1s or _is_dhash_near_duplicate(dh, all_dhashes, 8):
                continue
            seen_pageids.add(pid)
            seen_sha1s.add(sha1)
            all_dhashes.append(dh)
            accepted_records.append(rec)
        if accepted_records:
            LOGGER.info("Resumed %d verified cached records from %s", len(accepted_records), index_path)

    counts_by_scene = Counter(str(r["scene_class"]) for r in accepted_records)
    api_session = _create_session(pool_size=4)
    api_limiter = PoliteRateLimiter(min_interval_sec=0.42)
    dl_limiter = PoliteRateLimiter(min_interval_sec=0.14)
    thread_local = threading.local()

    def _get_worker_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = _create_session(pool_size=4)
            thread_local.session = sess
        return sess

    def _download_and_prepare(cand: dict[str, Any]) -> tuple[dict[str, Any], bytes, np.ndarray, str] | None:
        sess = _get_worker_session()
        resp = _request_with_exponential_backoff(
            session=sess,
            url=str(cand["download_url"]),
            params=None,
            limiter=dl_limiter,
            max_retries=4,
            timeout=16.0,
            expect_json=False,
        )
        if not isinstance(resp, requests.Response) or not resp.content:
            return None
        prepared = _prepare_640_jpeg_bytes(resp.content)
        if prepared is None:
            return None
        final_bytes, decoded_bgr, raw_sha1 = prepared
        if not passes_urban_scenic_optical_gate(decoded_bgr, str(cand["scene_class"])):
            return None
        return cand, final_bytes, decoded_bgr, raw_sha1

    queried_pageids: set[int] = set(seen_pageids)

    for scene_class, target_cnt in URBAN_SCENIC_TARGETS.items():
        if counts_by_scene[scene_class] >= target_cnt:
            LOGGER.info(
                "Scene '%s' already at target (%d/%d)",
                scene_class,
                counts_by_scene[scene_class],
                target_cnt,
            )
            continue

        queries = URBAN_SCENIC_QUERIES[scene_class]
        # Pass 0: first page (gsroffset=0) across queries; Pass 1: second page (gsroffset=50) if still needed
        for page_pass in (0, 1):
            if counts_by_scene[scene_class] >= target_cnt:
                break
            for q in queries:
                need_now = target_cnt - counts_by_scene[scene_class]
                if need_now <= 0:
                    break

                offset = 50 if page_pass == 1 else 0
                batch_cands, next_off = search_commons_candidates_for_query(
                    session=api_session,
                    api_limiter=api_limiter,
                    query=q,
                    scene_class=scene_class,
                    seen_pageids=queried_pageids,
                    gsroffset=offset,
                )
                if not batch_cands:
                    continue

                for c in batch_cands:
                    queried_pageids.add(int(c["commons_pageid"]))

                # Cap download fanout per query to what we plausibly need (polite bandwidth usage)
                max_to_try = min(len(batch_cands), max(12, int(need_now * 2.4)))
                cands_to_try = batch_cands[:max_to_try]

                with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_THREADS) as pool:
                    futures = [pool.submit(_download_and_prepare, c) for c in cands_to_try]
                    for fut in as_completed(futures):
                        if counts_by_scene[scene_class] >= target_cnt:
                            break
                        res = fut.result()
                        if res is None:
                            continue
                        cand, final_bytes, decoded_bgr, raw_sha1 = res
                        pid = int(cand["commons_pageid"])
                        if pid in seen_pageids:
                            continue

                        disk_sha1 = hashlib.sha1(final_bytes).hexdigest()
                        if disk_sha1 in seen_sha1s or raw_sha1 in seen_sha1s:
                            continue

                        dhash_val = compute_dhash_bgr(decoded_bgr)
                        if _is_dhash_near_duplicate(dhash_val, all_dhashes, min_hamming=8):
                            continue

                        sid = f"v20_cc_{pid}"
                        rel_path = f"{SHARD_REL_DIR}/images/{sid}.jpg"
                        out_path = data_dir / rel_path
                        out_path.write_bytes(final_bytes)

                        # Final on-disk decode verification
                        verify_bgr = cv2.imread(str(out_path))
                        if verify_bgr is None or min(verify_bgr.shape[:2]) < MIN_DECODED_SIDE:
                            out_path.unlink(missing_ok=True)
                            continue
                        vh, vw = verify_bgr.shape[:2]
                        disk_dhash = compute_dhash_bgr(verify_bgr)
                        if disk_dhash != dhash_val and _is_dhash_near_duplicate(disk_dhash, all_dhashes, min_hamming=8):
                            out_path.unlink(missing_ok=True)
                            continue

                        seen_pageids.add(pid)
                        seen_sha1s.add(disk_sha1)
                        seen_sha1s.add(raw_sha1)
                        all_dhashes.append(disk_dhash)

                        accepted_records.append(
                            {
                                "source_image_id": sid,
                                "source_dataset": SOURCE_DATASET_TAG,
                                "scene_class": scene_class,
                                "commons_pageid": pid,
                                "title": str(cand["title"]),
                                "categories": list(cand["categories"]),
                                "query": str(cand["query"]),
                                "license": str(cand["license"]),
                                "license_url": str(cand["license_url"]),
                                "artist": str(cand["artist"]),
                                "width": int(vw),
                                "height": int(vh),
                                "sha1": disk_sha1,
                                "dhash_hex": format_dhash_hex(disk_dhash),
                                "image_rel_path": rel_path,
                            }
                        )
                        counts_by_scene[scene_class] += 1

                if page_pass == 0 and next_off is None:
                    continue

        _write_shard_index(index_path, accepted_records)
        LOGGER.info(
            "Scene '%s' harvested %d/%d unique CC 640px photos (running shard total=%d)",
            scene_class,
            counts_by_scene[scene_class],
            target_cnt,
            len(accepted_records),
        )

    _write_shard_index(index_path, accepted_records)
    audit = verify_shard_integrity(
        data_dir=data_dir,
        records=accepted_records,
        prior_pageids=prior_pageids,
        prior_sha1s=prior_sha1s,
        prior_dhashes=prior_dhashes,
        min_required=min_total_target,
    )
    LOGGER.info(
        "Verified %d unique CC photos at %s | buckets=%s",
        audit["total_unique_cc_photos"],
        index_path,
        audit["bucket_counts"],
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest v20 urban & scenic Creative Commons Wikimedia shard.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--min-target", type=int, default=420)
    args = parser.parse_args()
    audit = harvest_v20_urban_scenic(data_dir=args.data_dir, min_total_target=args.min_target)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
