"""Stage 1a v20 Shard Harvester: Festive Holiday/Noel/Tet, Heritage Doorways/Arches & Cozy Cafe Windows/Tables.

Harvests and caches >= 450 (strictly >= 420) unique Creative Commons photographs (`iiurlwidth=640` JPEGs)
from Wikimedia Commons into `ml-training/data/open_media/v20_shard_festive/`:
  - `images/v20_cc_<commons_pageid>.jpg` (verified `min(width, height) >= 256`, `max(width, height) <= 640`)
  - `shard_festive_index.jsonl` (matching v18/v19 CC index schema)

Deduplicates every candidate by `commons_pageid`, `sha1`, AND 64-bit `dHash` (Hamming distance `< 8` rejected)
against:
  - `ml-training/data/raw_index.jsonl` (including computing dHash/SHA-1 from `raw_images/` where missing)
  - `ml-training/data/open_media/v18_pinterest_scenic/v18_scenic_index.jsonl` (and `v18_scenic/` alias)
  - `ml-training/data/open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
  - `ml-training/data/open_media/attribution.jsonl`
  - all previously accepted images in `v20_shard_festive`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image as PILImage

from common.paths import resolve_ml_dir
from common.timing import ElapsedLogger, ensure_ssl_certs
from data_synth.core import (
    compute_dhash_bgr,
    dhash_hamming_distance,
    format_dhash_hex,
)
from models.tigris_director_net import SCENE_CLASSES

_vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
PoliteRateLimiter = _vn_mod.PoliteRateLimiter
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

LOGGER = ElapsedLogger("tigris.data_synth.v20_shard_festive")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchHarvester/20.0 "
    "(https://github.com/loctandev/tigriscam; research@tigriscam.local) python-requests"
)

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MAX_FALLBACK_BYTES = 3_500_000
TARGET_MAX_SIDE = 640
MIN_SAVED_SIDE = 256
SAVED_JPEG_QUALITY = 92
MAX_DOWNLOAD_THREADS = 3

EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "map",
    "diagram",
    "chart",
    "graph",
    "logo",
    "icon",
    "stamp",
    "coin",
    "banknote",
    "flag",
    "coat of arms",
    "emblem",
    "document",
    "newspaper",
    "poster",
    "menu",
    "brochure",
    "cartoon",
    "drawing",
    "sketch",
    "illustration",
    "vector",
    "clipart",
    "painting",
    "watercolor",
    "engraving",
    "lithograph",
    "woodcut",
    "herbarium",
    "specimen",
    "microscope",
    "statue closeup",
    "grave",
    "cemetery",
    "tombstone",
    "funeral",
    "hospital",
    "military",
    "soldier",
    "weapon",
    "war ",
    "bowl of",
    "noodle",
    "soup",
    "plate of",
    "fried rice",
    "raw meat",
    "bathroom",
    "toilet",
    "restroom",
    "aerial view",
    "satellite",
    "drone view",
    "panorama",
    ".svg",
    ".pdf",
    ".gif",
    ".tif",
    ".xcf",
)

# Target counts per scene_class (total = 470, comfortably above the >= 420 requirement)
V20_FESTIVE_TARGETS: dict[str, int] = {
    "festive_holiday_tet": 290,
    "doorway_shopfront": 50,
    "corridor_arch": 42,
    "indoor_window": 44,
    "cafe_table": 44,
}

# Diverse, sub-domain-rich Wikimedia Commons search queries (`gsrnamespace=6`, `gsrlimit=50`)
V20_FESTIVE_QUERIES: dict[str, tuple[str, ...]] = {
    "festive_holiday_tet": (
        # Vietnamese Tet Lunar New Year, blossoms, Ao Dai, courtyards, family & tea rooms
        "Tet Vietnam flowers",
        "Tet flower market Vietnam",
        "Nguyen Hue flower street",
        "Tet holiday Vietnam",
        "Tet decorations Vietnam",
        "Ao dai Tet Vietnam",
        "Ao dai Vietnam temple",
        "Ao dai Hoi An",
        "Ao dai Hanoi",
        "Ao dai portrait Vietnam",
        "peach blossom Tet Vietnam",
        "hoa dao Tet",
        "peach blossom branch flower",
        "Ochna integerrima Vietnam",
        "yellow apricot blossom Vietnam",
        "hoa mai Tet",
        "kumquat tree Tet",
        "kumquat pot Lunar New Year",
        "Tet calligraphy Vietnam",
        "Hoi An red lanterns",
        "Vietnam temple red lanterns",
        "Chinatown Lunar New Year lanterns",
        "Lunar New Year courtyard lanterns",
        "Lunar New Year flower market",
        "Lunar New Year decorations Asia",
        "Lunar New Year family celebration",
        "Chinese New Year red lanterns temple",
        "Spring Festival lanterns courtyard",
        "Chinese New Year flower market",
        "Lunar New Year plum blossom",
        "traditional tea room wooden Asia",
        "Vietnamese tea set wooden",
        # Christmas trees, cafe/market lights, ornaments, gift displays
        "decorated Christmas tree lights",
        "Christmas tree indoor living room",
        "Christmas tree lobby hotel",
        "Christmas tree cafe",
        "Christmas tree ornaments lights",
        "Christmas gift boxes tree",
        "Christmas display shop",
        "Christmas market stall lights",
        "Christmas market wooden huts",
        "Christmas wreath garland lights",
        "Christmas decorations indoor warm",
        "Christmas lights courtyard tree",
        "Christmas tree mall Atrium",
        "Christmas holiday lights bokeh",
        "Christmas fireplace stockings tree",
        "festive holiday decorations lights",
        "New Year tree lights",
        "Christmas ornaments bauble tree",
    ),
    "doorway_shopfront": (
        "Hoi An wooden door",
        "Hoi An shopfront",
        "Hanoi Old Quarter shopfront",
        "Vietnam wooden doorway",
        "heritage shophouse doorway Asia",
        "cafe entrance doorway",
        "coffee shop storefront wooden",
        "bakery shopfront window",
        "bookstore shopfront entrance",
        "traditional wooden gate temple Vietnam",
        "wooden door courtyard Asia",
        "festive storefront Christmas",
        "flower shop storefront",
        "boutique storefront wooden door",
        "old wooden doorway architecture",
        "wooden entrance door building",
        "shop entrance door street",
        "restaurant storefront entrance",
        "bistro entrance doorway",
        "patisserie shopfront",
        "tea shop entrance Asia",
        "temple wooden door red",
        "courtyard wooden gate",
        "shophouse entrance facade",
        "colonial wooden door",
        "vintage shopfront display",
        "wooden double doors entrance",
        "Christmas shop window display",
        "lantern doorway entrance",
        "wooden porch doorway",
    ),
    "corridor_arch": (
        "Hue Citadel archway",
        "Vietnam temple gate arch",
        "temple courtyard archway Asia",
        "brick archway courtyard",
        "stone archway corridor",
        "covered wooden corridor temple",
        "colonnade archway courtyard",
        "pagoda gate arch Vietnam",
        "cloister corridor arches",
        "veranda corridor wooden pillars",
        "lantern corridor temple",
        "historic arcade corridor",
        "archway garden courtyard",
    ),
    "indoor_window": (
        "cafe window table",
        "coffee shop window seat",
        "wooden window sunlight room",
        "tea house wooden window",
        "cozy window armchair",
        "indoor window potted plants",
        "sunlit cafe interior window",
        "wooden shutter window interior",
        "restaurant window table daylight",
        "vintage wooden window cafe",
        "reading corner window chair",
        "bamboo curtain window tea room",
        "warm cafe window light",
    ),
    "cafe_table": (
        "wooden cafe table chairs",
        "cozy coffee shop table",
        "traditional wooden tea table chairs",
        "coffee cup pastry wooden table cafe",
        "tea pot cups wooden table",
        "indoor coffee shop wooden armchairs",
        "garden cafe wooden table",
        "latte cup cafe table chair",
        "festive hot chocolate cafe table",
        "Vietnamese coffee cafe table",
        "Hanoi cafe table chairs",
        "Saigon coffee shop interior",
        "bakery cafe wooden tables",
        "tea house table interior Asia",
        "coffee shop interior tables",
        "cafe tables armchairs indoor",
        "espresso cafe wooden table",
        "cappuccino wooden table cafe",
        "bistro tables chairs indoor",
        "coffeehouse interior wooden",
        "matcha tea table cafe",
        "wooden armchair tea table",
        "patio cafe table chairs",
        "terrace coffee shop tables",
        "roastery coffee shop interior",
        "afternoon tea table cafe",
        "warm lights coffee shop interior",
    ),
}


def _create_http_session(pool_size: int = 6) -> requests.Session:
    ensure_ssl_certs()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _request_with_backoff(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    max_retries: int = 5,
    timeout: float = 18.0,
) -> requests.Response | None:
    """Polite HTTP GET with exponential backoff and Retry-After handling on 429 / 503 / 5xx."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait_s = float(retry_after)
                    except ValueError:
                        wait_s = 1.6 * (2**attempt)
                else:
                    wait_s = 1.6 * (2**attempt)
                time.sleep(min(max(wait_s, 1.0), 20.0))
                continue
            return None
        except requests.RequestException:
            time.sleep(min(1.2 * (2**attempt), 15.0))
    return None


def _is_valid_cc_license(ext: dict[str, Any]) -> tuple[bool, str]:
    """Verify strict open Creative Commons (`CC BY`, `CC BY-SA`, `CC0`) or `Public domain` license."""
    non_free = str((ext.get("NonFree") or {}).get("value", "")).strip().lower()
    if non_free in {"true", "1", "yes"}:
        return False, ""

    lic_short = str((ext.get("LicenseShortName") or {}).get("value", "")).strip()
    usage_terms = str((ext.get("UsageTerms") or {}).get("value", "")).strip()
    lic_code = str((ext.get("License") or {}).get("value", "")).strip()

    combined = f"{lic_short} {usage_terms} {lic_code}".lower()
    if any(bad in combined for bad in ("non-free", "fair use", "all rights reserved", "by-nc", "by-nd")):
        return False, ""

    low_short = lic_short.lower()
    is_cc_or_pd = (
        low_short.startswith("cc ")
        or low_short.startswith("cc-")
        or low_short.startswith("cc0")
        or "public domain" in low_short
        or low_short.startswith("pd")
        or "creative commons attribution" in usage_terms.lower()
        or "public domain" in usage_terms.lower()
    )
    if not is_cc_or_pd:
        return False, ""

    clean_label = lic_short if lic_short else (usage_terms[:48] or "CC")
    return True, clean_label


def _is_clean_candidate_meta(title: str, cats: list[str], scene_class: str) -> bool:
    blob = f"{title} " + " ".join(cats)
    if not is_clean_scene_text(blob):
        return False
    low = strip_accents_lower(blob)
    if any(sub in low for sub in EXTRA_EXCLUDE_SUBSTRINGS):
        return False
    if scene_class in {"indoor_window", "cafe_table"} and any(
        bad in low for bad in ("aircraft", "train window", "bus window", "car window", "cockpit", "operating room")
    ):
        return False
    if scene_class in {"doorway_shopfront", "corridor_arch"} and any(
        bad in low for bad in ("prison", "jail", "bunker", "ruins of war", "demolition")
    ):
        return False
    return True


def _resize_to_max_side(bgr: np.ndarray, max_side: int = TARGET_MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _passes_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Validate RGB color photo richness, exposure, and domain-consistent color cues."""
    h, w = bgr.shape[:2]
    if min(h, w) < MIN_SAVED_SIDE:
        return False
    aspect = float(w) / float(h)
    if not (0.44 <= aspect <= 2.35):
        return False

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if float(np.std(rgb)) < 20.0:
        return False
    # Reject white-background isolated product cutouts / scanned pages
    if float(np.mean(np.all(rgb >= 246, axis=2))) > 0.18:
        return False

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    mean_sat = float(sat.mean())
    if mean_sat < 0.048:
        return False

    luma = float(val.mean())
    p95 = float(np.percentile(val, 95))

    if scene_class == "festive_holiday_tet":
        # Supports warm nighttime Christmas trees/lanterns as well as bright Tet blossoms/courtyards
        if not (0.10 <= luma <= 0.90 and p95 >= 0.44):
            return False
        festive_chroma = (
            # Warm reds, oranges, golds, yellow hoa mai, warm wood/amber bokeh
            ((hue <= 36) & (sat >= 0.18) & (val >= 0.22))
            # Pink/magenta peach blossoms (hoa dao) & crimson red lanterns
            | ((hue >= 142) & (sat >= 0.15) & (val >= 0.24))
            # Evergreen pine Christmas trees & kumquat foliage
            | ((hue >= 35) & (hue <= 92) & (sat >= 0.18) & (val >= 0.18))
        )
        return float(festive_chroma.mean()) >= 0.075

    # Doorways, arches, cozy indoor windows, and wooden cafe tables
    return 0.15 <= luma <= 0.90 and p95 >= 0.42


def _parse_hex_dhash(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val & 0xFFFFFFFFFFFFFFFF
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s, 16) & 0xFFFFFFFFFFFFFFFF
    except ValueError:
        return None


def load_exclusion_sets(
    data_dir: Path,
) -> tuple[set[int], set[str], list[int]]:
    """Load all existing `commons_pageid`, `sha1`, and 64-bit `dHash` values across raw_index, v18, v19, and attribution."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes_set: set[int] = set()

    index_candidates = [
        data_dir / "raw_index.jsonl",
        data_dir / "open_media" / "raw_index.jsonl",
        data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl",
        data_dir / "open_media" / "attribution.jsonl",
    ]

    files_to_hash: list[Path] = []

    for idx_path in index_candidates:
        if not idx_path.is_file():
            continue
        for line in idx_path.read_text(encoding="utf-8").splitlines():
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

            sha1 = str(rec.get("sha1", "") or "").strip().lower()
            if sha1:
                seen_sha1s.add(sha1)

            dh = _parse_hex_dhash(rec.get("dhash_hex"))
            if dh is None:
                dh = _parse_hex_dhash(rec.get("dhash"))
            if dh is not None:
                seen_dhashes_set.add(dh)

            # Queue on-disk image for direct SHA-1 + dHash computation if missing or from v18/v19/open_media
            rel = rec.get("image_rel_path") or rec.get("rel_path")
            if rel:
                img_p = data_dir / str(rel)
                if (dh is None or not sha1 or "open_media" in str(rel)) and img_p.is_file():
                    files_to_hash.append(img_p)
            elif rec.get("file"):
                img_p = data_dir / "open_media" / str(rec["file"])
                if img_p.is_file():
                    files_to_hash.append(img_p)

    # Deduplicate file paths and compute on-disk SHA-1 + 64-bit dHash locally
    unique_files = list(dict.fromkeys(files_to_hash))

    def _hash_disk_image(p: Path) -> tuple[str | None, int | None]:
        try:
            raw = p.read_bytes()
            f_sha1 = hashlib.sha1(raw).hexdigest()
            bgr = cv2.imread(str(p))
            if bgr is None:
                return f_sha1, None
            return f_sha1, compute_dhash_bgr(bgr)
        except Exception:
            return None, None

    if unique_files:
        with ThreadPoolExecutor(max_workers=6) as local_pool:
            for f_sha1, f_dh in local_pool.map(_hash_disk_image, unique_files):
                if f_sha1:
                    seen_sha1s.add(f_sha1)
                if f_dh is not None:
                    seen_dhashes_set.add(f_dh)

    LOGGER.info(
        "Loaded deduplication baseline: %d pageids, %d sha1s, %d 64-bit dHashes (scanned %d disk images)",
        len(seen_pageids),
        len(seen_sha1s),
        len(seen_dhashes_set),
        len(unique_files),
    )
    return seen_pageids, seen_sha1s, list(seen_dhashes_set)


def _search_commons_query(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    query: str,
    scene_class: str,
    seen_pageids: set[int],
    gsroffset: int = 0,
) -> list[dict[str, Any]]:
    """Run one page of Wikimedia Commons `generator=search` (`gsrnamespace=6`, `gsrlimit=50`, `iiurlwidth=640`)."""
    found: list[dict[str, Any]] = []
    limiter.wait()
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
        "iiurlwidth": 640,
    }
    if gsroffset > 0:
        params["gsroffset"] = gsroffset

    resp = _request_with_backoff(session, COMMONS_API_URL, params=params, timeout=18.0)
    if resp is None:
        return found
    try:
        payload = resp.json()
    except ValueError:
        return found

    pages = payload.get("query", {}).get("pages", {})
    if not pages:
        return found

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
        if not _is_clean_candidate_meta(title, cats, scene_class):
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
        if not (0.44 <= orig_aspect <= 2.30):
            continue

        ext = info.get("extmetadata") or {}
        is_cc, lic_label = _is_valid_cc_license(ext)
        if not is_cc:
            continue

        artist_raw = str((ext.get("Artist") or {}).get("value", "Wikimedia Commons"))
        artist = re.sub(r"<[^>]+>", "", artist_raw).strip()
        artist = re.sub(r"\s+", " ", artist)[:120] or "Wikimedia Commons"

        thumb_w = int(info.get("thumbwidth", 0) or 0)
        thumb_h = int(info.get("thumbheight", 0) or 0)
        if thumb_w > 0 and thumb_h > 0 and min(thumb_w, thumb_h) < MIN_SAVED_SIDE:
            continue

        dl_url = info.get("thumburl") or (
            info.get("url")
            if 0 < int(info.get("size", 0) or 0) <= MAX_FALLBACK_BYTES
            else None
        )
        if not dl_url:
            continue

        seen_pageids.add(pageid)
        found.append(
            {
                "scene_class": scene_class,
                "commons_pageid": pageid,
                "title": title,
                "categories": cats[:12],
                "query": query,
                "license": lic_label,
                "artist": artist,
                "download_url": str(dl_url),
            }
        )

    return found


def _write_shard_index(index_path: Path, records: list[dict[str, Any]]) -> None:
    ordered = sorted(records, key=lambda r: (str(r["scene_class"]), str(r["source_image_id"])))
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = index_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for rec in ordered:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(index_path)


def harvest_v20_festive_shard(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_total_required: int = 420,
) -> list[dict[str, Any]]:
    """Harvest & verify >= 420 (target ~470) unique 640px CC photos for `v20_shard_festive`."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    for sc in V20_FESTIVE_TARGETS:
        assert sc in SCENE_CLASSES, f"Unknown scene_class: {sc}"

    shard_dir = data_dir / "open_media" / "v20_shard_festive"
    img_dir = shard_dir / "images"
    index_path = shard_dir / "shard_festive_index.jsonl"
    img_dir.mkdir(parents=True, exist_ok=True)

    seen_pageids, seen_sha1s, all_dhashes = load_exclusion_sets(data_dir)

    accepted_records: list[dict[str, Any]] = []
    if index_path.is_file():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img_p = data_dir / str(rec.get("image_rel_path", ""))
            pid = int(rec.get("commons_pageid", 0) or 0)
            if not img_p.is_file() or pid <= 0 or pid in seen_pageids:
                continue
            bgr_disk = cv2.imread(str(img_p))
            if bgr_disk is None or min(bgr_disk.shape[:2]) < MIN_SAVED_SIDE:
                img_p.unlink(missing_ok=True)
                continue
            disk_sha1 = hashlib.sha1(img_p.read_bytes()).hexdigest()
            disk_dh = compute_dhash_bgr(bgr_disk)
            if disk_sha1 in seen_sha1s or any(
                dhash_hamming_distance(disk_dh, old_h) < 8 for old_h in all_dhashes
            ):
                img_p.unlink(missing_ok=True)
                continue
            seen_pageids.add(pid)
            seen_sha1s.add(disk_sha1)
            if rec.get("sha1"):
                seen_sha1s.add(str(rec["sha1"]))
            all_dhashes.append(disk_dh)
            rec["sha1"] = disk_sha1
            rec["dhash_hex"] = format_dhash_hex(disk_dh)
            rec["height"], rec["width"] = int(bgr_disk.shape[0]), int(bgr_disk.shape[1])
            accepted_records.append(rec)

        if accepted_records:
            LOGGER.info("Resumed %d verified cached records from %s", len(accepted_records), index_path)

    counts_by_scene = Counter(str(r["scene_class"]) for r in accepted_records)
    api_session = _create_http_session(pool_size=6)
    api_limiter = PoliteRateLimiter(min_interval_sec=0.18)
    dl_limiter = PoliteRateLimiter(min_interval_sec=0.20)
    thread_local = threading.local()

    def _get_worker_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = _create_http_session(pool_size=4)
            thread_local.session = sess
        return sess

    def _download_candidate(cand: dict[str, Any]) -> tuple[dict[str, Any], bytes] | None:
        dl_limiter.wait()
        sess = _get_worker_session()
        resp = _request_with_backoff(
            sess,
            cand["download_url"],
            params=None,
            max_retries=4,
            timeout=18.0,
        )
        if resp is None or not resp.content or len(resp.content) < 2000:
            return None
        return cand, resp.content

    for scene_class, target_cnt in V20_FESTIVE_TARGETS.items():
        if counts_by_scene[scene_class] >= target_cnt:
            continue

        queries = V20_FESTIVE_QUERIES[scene_class]
        q_cursor = 0

        # Sweep query list across pagination offsets 0, 50, 100 until scene target is reached
        for gsroffset in (0, 50, 100):
            if counts_by_scene[scene_class] >= target_cnt:
                break
            q_cursor = 0

            while counts_by_scene[scene_class] < target_cnt and q_cursor < len(queries):
                need_now = target_cnt - counts_by_scene[scene_class]
                batch_cands: list[dict[str, Any]] = []

                while q_cursor < len(queries) and len(batch_cands) < max(36, int(need_now * 2.0)):
                    q = queries[q_cursor]
                    q_cursor += 1
                    found = _search_commons_query(
                        session=api_session,
                        limiter=api_limiter,
                        query=q,
                        scene_class=scene_class,
                        seen_pageids=seen_pageids,
                        gsroffset=gsroffset,
                    )
                    batch_cands.extend(found)

                if not batch_cands:
                    break

                with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_THREADS) as pool:
                    futures = [pool.submit(_download_candidate, c) for c in batch_cands]
                    for fut in as_completed(futures):
                        if counts_by_scene[scene_class] >= target_cnt:
                            break
                        res = fut.result()
                        if res is None:
                            continue
                        cand, raw_bytes = res
                        raw_sha1 = hashlib.sha1(raw_bytes).hexdigest()
                        if raw_sha1 in seen_sha1s:
                            continue

                        try:
                            with PILImage.open(io.BytesIO(raw_bytes)) as pil_img:
                                rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
                        except Exception:
                            continue

                        if rgb.ndim != 3 or rgb.shape[2] != 3:
                            continue
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        bgr = _resize_to_max_side(bgr, max_side=TARGET_MAX_SIDE)
                        if not _passes_optical_gate(bgr, scene_class):
                            continue

                        raw_dh = compute_dhash_bgr(bgr)
                        if any(dhash_hamming_distance(raw_dh, old_h) < 8 for old_h in all_dhashes):
                            continue

                        sid = f"v20_cc_{cand['commons_pageid']}"
                        rel_path = f"open_media/v20_shard_festive/images/{sid}.jpg"
                        out_path = data_dir / rel_path
                        ok_write = cv2.imwrite(
                            str(out_path),
                            bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, SAVED_JPEG_QUALITY],
                        )
                        if not ok_write or not out_path.is_file():
                            out_path.unlink(missing_ok=True)
                            continue

                        # Verify clean JPEG decode on disk (`min(width, height) >= 256`) and exact saved hashes
                        saved_bgr = cv2.imread(str(out_path))
                        if saved_bgr is None:
                            out_path.unlink(missing_ok=True)
                            continue
                        sh, sw = saved_bgr.shape[:2]
                        if min(sh, sw) < MIN_SAVED_SIDE:
                            out_path.unlink(missing_ok=True)
                            continue

                        saved_sha1 = hashlib.sha1(out_path.read_bytes()).hexdigest()
                        saved_dh = compute_dhash_bgr(saved_bgr)
                        if saved_sha1 in seen_sha1s or any(
                            dhash_hamming_distance(saved_dh, old_h) < 8 for old_h in all_dhashes
                        ):
                            out_path.unlink(missing_ok=True)
                            continue

                        seen_sha1s.add(raw_sha1)
                        seen_sha1s.add(saved_sha1)
                        all_dhashes.append(saved_dh)
                        if saved_dh != raw_dh:
                            all_dhashes.append(raw_dh)

                        accepted_records.append(
                            {
                                "source_image_id": sid,
                                "source_dataset": "v20_wikimedia_festive",
                                "scene_class": scene_class,
                                "commons_pageid": int(cand["commons_pageid"]),
                                "title": cand["title"],
                                "categories": cand["categories"],
                                "query": cand["query"],
                                "license": cand["license"],
                                "artist": cand["artist"],
                                "sha1": saved_sha1,
                                "dhash_hex": format_dhash_hex(saved_dh),
                                "width": int(sw),
                                "height": int(sh),
                                "image_rel_path": rel_path,
                            }
                        )
                        counts_by_scene[scene_class] += 1

                _write_shard_index(index_path, accepted_records)
                LOGGER.info(
                    "Progress [%s]: %d/%d accepted (total shard=%d)",
                    scene_class,
                    counts_by_scene[scene_class],
                    target_cnt,
                    len(accepted_records),
                )

            q_cursor = 0  # reset for deeper pagination pass if still below target

    _write_shard_index(index_path, accepted_records)
    verify_shard_integrity(data_dir=data_dir, index_path=index_path, min_total_required=min_total_required)
    return sorted(accepted_records, key=lambda r: (str(r["scene_class"]), str(r["source_image_id"])))


def verify_shard_integrity(
    data_dir: Path,
    index_path: Path,
    min_total_required: int = 420,
) -> dict[str, Any]:
    """Audit every record in `shard_festive_index.jsonl` for disk decode, resolution, and zero duplicate leakage."""
    base_pageids, base_sha1s, base_dhashes = load_exclusion_sets(data_dir)
    records = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) >= min_total_required, (
        f"Expected >= {min_total_required} unique CC photos, got {len(records)}"
    )

    shard_pageids: set[int] = set()
    shard_sha1s: set[str] = set()
    shard_dhashes: list[int] = []
    min_hamming_vs_base = 64
    min_hamming_internal = 64

    for rec in records:
        pid = int(rec["commons_pageid"])
        sha1 = str(rec["sha1"])
        dh = int(str(rec["dhash_hex"]), 16)
        sc = str(rec["scene_class"])
        assert sc in SCENE_CLASSES, f"Invalid scene_class {sc}"
        assert pid not in base_pageids, f"commons_pageid {pid} collides with baseline!"
        assert pid not in shard_pageids, f"Duplicate commons_pageid {pid} inside shard!"
        assert sha1 not in base_sha1s, f"sha1 {sha1} collides with baseline!"
        assert sha1 not in shard_sha1s, f"Duplicate sha1 {sha1} inside shard!"

        img_p = data_dir / str(rec["image_rel_path"])
        assert img_p.is_file(), f"Missing image on disk: {img_p}"
        bgr = cv2.imread(str(img_p))
        assert bgr is not None, f"Corrupt JPEG failed cv2.imread: {img_p}"
        h, w = bgr.shape[:2]
        assert min(h, w) >= MIN_SAVED_SIDE, f"Image too small ({w}x{h}) at {img_p}"
        disk_sha1 = hashlib.sha1(img_p.read_bytes()).hexdigest()
        assert disk_sha1 == sha1, f"SHA-1 mismatch for {img_p}: {disk_sha1} != {sha1}"
        disk_dh = compute_dhash_bgr(bgr)
        assert disk_dh == dh, f"dHash mismatch for {img_p}: {format_dhash_hex(disk_dh)} != {rec['dhash_hex']}"

        if base_dhashes:
            d_base = min(dhash_hamming_distance(dh, bh) for bh in base_dhashes)
            assert d_base >= 8, f"dHash Hamming distance {d_base} < 8 against baseline for {img_p}!"
            min_hamming_vs_base = min(min_hamming_vs_base, d_base)
        if shard_dhashes:
            d_int = min(dhash_hamming_distance(dh, sh) for sh in shard_dhashes)
            assert d_int >= 8, f"dHash Hamming distance {d_int} < 8 within shard for {img_p}!"
            min_hamming_internal = min(min_hamming_internal, d_int)

        shard_pageids.add(pid)
        shard_sha1s.add(sha1)
        shard_dhashes.append(dh)

    # Remove any orphan files in images/ not referenced in shard_festive_index.jsonl
    referenced_names = {Path(str(r["image_rel_path"])).name for r in records}
    img_dir = index_path.parent / "images"
    for f in img_dir.glob("*.jpg"):
        if f.name not in referenced_names:
            f.unlink(missing_ok=True)

    summary = {
        "total_verified": len(records),
        "by_scene": dict(Counter(str(r["scene_class"]) for r in records)),
        "min_dhash_hamming_vs_baseline": min_hamming_vs_base,
        "min_dhash_hamming_internal": min_hamming_internal,
    }
    LOGGER.info("Verified shard_festive_index.jsonl integrity: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest v20 festive/doorway/window/cafe Wikimedia CC shard.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--min-total", type=int, default=420)
    args = parser.parse_args()

    records = harvest_v20_festive_shard(data_dir=args.data_dir, min_total_required=args.min_total)
    by_sc = dict(Counter(str(r["scene_class"]) for r in records))
    print(
        json.dumps(
            {
                "shard": "v20_shard_festive",
                "total_unique_cc_photos": len(records),
                "by_scene_class": by_sc,
                "index_path": str(args.data_dir / "open_media" / "v20_shard_festive" / "shard_festive_index.jsonl"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
