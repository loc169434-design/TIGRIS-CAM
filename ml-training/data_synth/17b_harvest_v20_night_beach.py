"""Stage 2 v20 Shard B Harvester: Night City Bokeh, Tropical/Sunset Beaches & Twilight Rooftop/Railings.

Harvests and caches >= 420 (target ~480) brand-new, verified Creative Commons photographs (`640px`
thumbnails via Wikimedia Commons `generator=search`, `gsrnamespace=6`, `gsrlimit=50`, `iiurlwidth=640`,
polite `User-Agent`, max 3 download threads with exponential backoff on 429/503) into:
  - `ml-training/data/open_media/v20_shard_night_beach/images/`
  - `ml-training/data/open_media/v20_shard_night_beach/shard_night_beach_index.jsonl`

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming distance
`< 8` rejected) against all existing datasets (`raw_index.jsonl`, `open_media/attribution.jsonl`,
`v18_pinterest_scenic/v18_scenic_index.jsonl`, `v19_holiday_tet_beach/v19_holiday_index.jsonl`) and all
previously accepted records in this shard.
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
from collections import Counter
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
    compute_mean_luma,
    dhash_hamming_distance,
    format_dhash_hex,
)

_vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
PoliteRateLimiter = _vn_mod.PoliteRateLimiter
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

LOGGER = ElapsedLogger("tigris.data_synth.v20_shard_night_beach")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchBot/2.0 "
    "(https://github.com/loctandev/tigriscam; research@tigriscam.local) "
    "python-requests/2.31"
)

SHARD_DIR_NAME = "v20_shard_night_beach"
SHARD_MANIFEST_NAME = "shard_night_beach_index.jsonl"
SOURCE_DATASET_TAG = "v20_wikimedia_night_beach"

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MIN_DECODED_SIDE = 256
THUMB_WIDTH = 640
MAX_SAVED_SIDE = 960
MAX_FALLBACK_BYTES = 2_800_000
MAX_DOWNLOAD_WORKERS = 3
SHARD_JPEG_QUALITY = 92

TARGET_PER_SCENE: dict[str, int] = {
    "night_city": 205,
    "waterfront_beach": 205,
    "rooftop_skyline": 45,
    "railing_balcony": 45,
}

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
    "signboard closeup",
    "cartoon",
    "drawing",
    "sketch",
    "illustration",
    "painting",
    "watercolor",
    "engraving",
    "lithograph",
    "postcard",
    "statue closeup",
    "sculpture closeup",
    "grave",
    "cemetery",
    "tomb",
    "funeral",
    "hospital",
    "military",
    "soldier",
    "weapon",
    "accident",
    "disaster",
    "flood",
    "typhoon damage",
    "tsunami",
    "trash",
    "garbage",
    "pollution",
    "dish",
    "soup",
    "noodle",
    "plate of",
    "bowl of",
    "herbarium",
    "specimen",
    "microscope",
    "satellite",
    "aerial map",
    "floor plan",
    "blueprint",
    "screenshot",
    ".svg",
    ".pdf",
    ".gif",
    ".tif",
    ".xcf",
)

# Keep night_city disjoint from harvester-festive (Christmas/Tet trees & indoor holiday setups)
NIGHT_FESTIVE_OVERLAP_SUBSTRINGS: tuple[str, ...] = (
    "christmas tree",
    "xmas tree",
    "nativity",
    "santa claus",
    "tet flower",
    "kumquat",
    "peach blossom",
    "apricot blossom",
    "ao dai",
)

BEACH_BAD_SUBSTRINGS: tuple[str, ...] = (
    "snow",
    "ice",
    "glacier",
    "winter",
    "indoor",
    "bedroom",
    "bathroom",
    "kitchen",
    "christmas",
    "aquarium",
    "underwater",
    "coral macro",
    "fish market",
    "dead fish",
    "shell specimen",
    "crab macro",
)

ROOFTOP_RAILING_BAD_SUBSTRINGS: tuple[str, ...] = (
    "construction site",
    "scaffolding",
    "solar panel",
    "hvac",
    "roof tile repair",
    "gutter",
    "chimney repair",
    "bedroom",
    "bathroom",
    "kitchen",
)

V20_NIGHT_BEACH_QUERIES: dict[str, tuple[str, ...]] = {
    "night_city": (
        '"Ho Chi Minh City" night street',
        "Saigon street night lights",
        '"Nguyen Hue" night Saigon',
        '"Bui Vien" street night',
        "Hanoi street night lights",
        '"Hanoi Old Quarter" night',
        '"Hoan Kiem" night lights',
        '"Hoi An" night street lanterns',
        '"Hoi An" river night lanterns',
        '"Da Nang" night street',
        '"Nha Trang" night street',
        "Hue night street Vietnam",
        "Tokyo neon street night",
        "Shinjuku neon night street",
        "Shibuya street lights night",
        "Osaka Dotonbori night street",
        "Kyoto alley lantern night",
        "Pontocho alley night Kyoto",
        "Taipei night market street",
        "Raohe night market street",
        "Jiufen lantern street night",
        "Kaohsiung night market street",
        "Seoul night street neon",
        "Myeongdong night street",
        "Hongdae street night lights",
        "Hong Kong neon street night",
        "Mong Kok neon night",
        "Temple Street night market Hong Kong",
        "Bangkok night market street",
        "Yaowarat Chinatown Bangkok night",
        "Singapore Marina promenade night",
        "Clarke Quay night lights",
        "Kuala Lumpur night street lights",
        "Bukit Bintang night street",
        "Penang George Town street night",
        "fairy lights walkway night",
        "string lights street night",
        "illuminated pedestrian street night",
        "evening promenade lights bokeh",
        "city sidewalk lights night",
        "lantern street night Asia",
        "night market stalls lights Asia",
        "neon signs alley night",
        "illuminated avenue trees night",
        "urban night crosswalk lights",
    ),
    "waterfront_beach": (
        '"Phu Quoc" beach Vietnam',
        '"Sao Beach" Phu Quoc',
        '"Long Beach" Phu Quoc sunset',
        '"Da Nang" My Khe beach',
        '"Da Nang" sandy beach ocean',
        '"Nha Trang" beach shoreline',
        '"Nha Trang" bay beach palm',
        '"Mui Ne" sandy beach',
        '"Quy Nhon" beach Vietnam',
        '"Con Dao" beach Vietnam',
        '"Vung Tau" beach coast',
        '"Cat Ba" beach bay',
        '"Cam Ranh" beach Vietnam',
        '"An Bang" beach Hoi An',
        '"Lang Co" beach Vietnam',
        '"Phu Yen" beach coast Vietnam',
        "Okinawa tropical beach sand",
        "Ishigaki beach Okinawa",
        "Miyakojima sandy beach",
        "Kerama beach Okinawa",
        "Jeju sandy beach ocean",
        "Haeundae beach Busan",
        "Phuket sandy beach palm",
        "Krabi beach shoreline Thailand",
        "Koh Samui palm beach",
        "Koh Phi Phi beach bay",
        "Bali sunset beach ocean",
        "Nusa Dua sandy beach Bali",
        "Lombok tropical beach",
        "Boracay white beach sunset",
        "Palawan tropical beach lagoon",
        "El Nido beach shoreline",
        "Langkawi Cenang beach",
        "Perhentian tropical beach",
        "Maldives sandy beach palm",
        "Hawaii Waikiki sunset beach",
        "Maui sandy beach waves",
        "sunny tropical sandy beach palm",
        "golden hour sunset beach waves",
        "ocean waves sandy shoreline sunset",
        "coastal wooden boardwalk beach",
        "seaside promenade railing ocean",
        "tropical palm beach turquoise water",
        "sunset beach silhouette shoreline",
        "sandy beach wooden pier ocean",
    ),
    "rooftop_skyline": (
        "rooftop terrace skyline",
        "rooftop bar night",
        "rooftop deck city",
        "sunset city overlook",
        "rooftop patio skyline",
        "observation deck sunset",
        "observation deck twilight",
        "city skyline terrace",
        "twilight city overlook",
        "rooftop lounge evening",
        "Tokyo observation deck",
        "Bangkok rooftop bar",
        "Singapore rooftop skyline",
        "Victoria Peak sunset",
        "Taipei skyline sunset",
        "Seoul skyline sunset",
        "skyline terrace dusk",
        "evening rooftop view",
        "city overlook sunset",
        "urban rooftop terrace",
    ),
    "railing_balcony": (
        "waterfront railing",
        "harbor promenade",
        "riverfront promenade",
        "seaside railing",
        "boardwalk railing",
        "pier railing",
        "harbor boardwalk",
        "marina boardwalk",
        "riverwalk evening",
        "sea view balcony",
        "ocean view terrace",
        "sunset promenade",
        "harbor sunset walk",
        "river promenade lights",
        "Victoria Harbour promenade",
        "Marina Bay promenade",
        "Yokohama boardwalk",
        "balcony sea sunset",
        "coastal promenade railing",
        "waterfront balustrade",
        "riverfront walkway evening",
        "harbor overlook railing",
        "seaside boardwalk sunset",
        "wooden terrace ocean",
    ),
}


def _create_polite_session(pool_size: int = 6) -> requests.Session:
    ensure_ssl_certs()
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/json,image/jpeg,image/png,image/webp,*/*;q=0.8",
        }
    )
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _get_with_exponential_backoff(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    limiter: PoliteRateLimiter | None = None,
    max_retries: int = 5,
    timeout: float = 18.0,
) -> requests.Response | None:
    """Polite HTTP GET with exponential backoff on 429 / 503 / 5xx and Retry-After support."""
    for attempt in range(max_retries):
        if limiter is not None:
            limiter.wait()
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After", "").strip()
                if retry_after.isdigit():
                    wait_s = float(retry_after) + 0.5
                else:
                    wait_s = 1.5 * (2**attempt)
                time.sleep(min(wait_s, 20.0))
                continue
            return None
        except requests.RequestException:
            time.sleep(min(1.2 * (2**attempt), 15.0))
    return None


def _extract_verified_cc_license(ext: dict[str, Any]) -> tuple[str, str] | None:
    """Verify explicit Creative Commons license metadata from Wikimedia `extmetadata`."""
    non_free = str((ext.get("NonFree") or {}).get("value", "")).strip().lower()
    if non_free in {"true", "1", "yes"}:
        return None

    lic_short = str((ext.get("LicenseShortName") or {}).get("value", "")).strip()
    lic_url = str((ext.get("LicenseUrl") or {}).get("value", "")).strip()
    usage_terms = str((ext.get("UsageTerms") or {}).get("value", "")).strip()

    low_short = lic_short.lower()
    low_url = lic_url.lower()
    low_terms = usage_terms.lower()

    if any(
        bad in f"{low_short} {low_terms}"
        for bad in ("fair use", "non-free", "all rights reserved", "copyrighted free use")
    ):
        return None

    is_cc = (
        low_short.startswith(("cc by", "cc-by", "cc0", "cc-zero", "creative commons"))
        or "creativecommons.org/" in low_url
        or "creative commons" in low_terms
    )
    if not is_cc:
        return None

    clean_short = lic_short if lic_short else "CC BY-SA"
    return clean_short, lic_url


def _is_clean_candidate_meta(title: str, cats: list[str], scene_class: str) -> bool:
    blob = f"{title} " + " ".join(cats)
    if not is_clean_scene_text(blob):
        return False
    low = strip_accents_lower(blob)
    if any(sub in low for sub in EXTRA_EXCLUDE_SUBSTRINGS):
        return False
    if scene_class == "night_city" and any(sub in low for sub in NIGHT_FESTIVE_OVERLAP_SUBSTRINGS):
        return False
    if scene_class == "waterfront_beach" and any(sub in low for sub in BEACH_BAD_SUBSTRINGS):
        return False
    if scene_class in {"rooftop_skyline", "railing_balcony"} and any(
        sub in low for sub in ROOFTOP_RAILING_BAD_SUBSTRINGS
    ):
        return False
    return True


def _passes_v20_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Verify scene-consistent lighting, color richness, and absence of blank/macro artifacts."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    luma = compute_mean_luma(bgr)
    mean_sat = float(sat.mean())

    if mean_sat < 0.055:
        return False

    if scene_class == "night_city":
        p98 = float(np.percentile(val, 98))
        top_luma = float(val[: max(1, bgr.shape[0] // 3), :].mean())
        # Authentic night/evening bokeh: overall dark-to-twilight luma with bright point highlights
        return 0.075 <= luma <= 0.54 and top_luma <= 0.62 and p98 >= 0.50 and mean_sat >= 0.065

    if scene_class == "waterfront_beach":
        if not (0.20 <= luma <= 0.92):
            return False
        # Require open sky/ocean blue-cyan OR warm golden-hour sunset/sand tones
        blue_cyan = (hue >= 82) & (hue <= 135) & (val >= 0.25)
        warm_sand_sunset = ((hue <= 30) | (hue >= 165)) & (sat >= 0.14) & (val >= 0.28)
        return float((blue_cyan | warm_sand_sunset).mean()) >= 0.14

    if scene_class in {"rooftop_skyline", "railing_balcony"}:
        p96 = float(np.percentile(val, 96))
        return 0.10 <= luma <= 0.90 and p96 >= 0.44

    return 0.18 <= luma <= 0.90


def _compute_crop224_dhash(bgr: np.ndarray) -> int:
    """Compute 64-bit dHash on the standard v18/v19 center-cropped 224x224 framing as well."""
    ih, iw = bgr.shape[:2]
    cropped = bgr
    if iw > ih * 1.28:
        crop_w = int(round(ih * 1.12))
        x0 = max(0, (iw - crop_w) // 2)
        cropped = bgr[:, x0 : x0 + crop_w]
    bgr224 = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)
    return compute_dhash_bgr(bgr224)


def _decode_prepare_640_jpeg(
    raw_bytes: bytes,
    scene_class: str,
) -> tuple[bytes, np.ndarray, str, str] | None:
    """Decode candidate bytes, enforce `min(w, h) >= 256` & optical gates, and return 640px JPEG payload.

    Returns `(jpeg_bytes_to_save, decoded_bgr, raw_sha1, saved_sha1)` or `None` if rejected.
    """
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
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_DECODED_SIDE:
        return None

    aspect = float(w) / float(h)
    if not (0.44 <= aspect <= 2.38):
        return None
    if float(np.std(rgb)) < 22.0:
        return None
    # Reject white-background cutouts / diagrams
    if float(np.mean(np.all(rgb >= 246, axis=2))) > 0.15:
        return None

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Preserve native Wikimedia 640px JPEG bytes directly when already valid JPEG <= MAX_SAVED_SIDE
    is_native_jpeg = len(raw_bytes) >= 3 and raw_bytes[:3] == b"\xff\xd8\xff"
    if is_native_jpeg and max(h, w) <= MAX_SAVED_SIDE and min(h, w) >= MIN_DECODED_SIDE:
        cv_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if cv_bgr is None or min(cv_bgr.shape[:2]) < MIN_DECODED_SIDE:
            return None
        if not _passes_v20_optical_gate(cv_bgr, scene_class):
            return None
        return raw_bytes, cv_bgr, raw_sha1, raw_sha1

    # Otherwise resize longest side to THUMB_WIDTH (640px), re-verify min side >= 256, and encode clean JPEG
    longest = max(h, w)
    if longest > THUMB_WIDTH:
        scale = float(THUMB_WIDTH) / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if min(bgr.shape[:2]) < MIN_DECODED_SIDE:
        return None
    if not _passes_v20_optical_gate(bgr, scene_class):
        return None

    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, SHARD_JPEG_QUALITY])
    if not ok:
        return None
    jpeg_bytes = enc.tobytes()
    cv_bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if cv_bgr is None or min(cv_bgr.shape[:2]) < MIN_DECODED_SIDE:
        return None
    saved_sha1 = hashlib.sha1(jpeg_bytes).hexdigest()
    return jpeg_bytes, cv_bgr, raw_sha1, saved_sha1


def load_existing_dedup_state(
    data_dir: Path,
) -> tuple[set[int], set[str], list[int]]:
    """Load all existing `commons_pageid`, `sha1`, and `64-bit dHash` fingerprints across prior datasets."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes_set: set[int] = set()

    index_candidates = (
        data_dir / "raw_index.jsonl",
        data_dir / "open_media" / "raw_index.jsonl",
        data_dir / "open_media" / "attribution.jsonl",
        data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl",
    )

    image_paths_to_hash: list[Path] = []
    seen_paths: set[Path] = set()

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

            for sid_field in ("source_image_id", "unique_key"):
                sval = str(rec.get(sid_field, ""))
                m = re.search(r"(?:cc_|commons:)(\d{4,})$", sval)
                if m:
                    seen_pageids.add(int(m.group(1)))

            sha1_val = str(rec.get("sha1", "")).strip().lower()
            if sha1_val:
                seen_sha1s.add(sha1_val)

            for dh_field in ("dhash_hex", "dhash"):
                dh_str = str(rec.get(dh_field, "")).strip()
                if dh_str:
                    try:
                        seen_dhashes_set.add(int(dh_str, 16))
                    except ValueError:
                        pass

            for rel_key in ("rel_path", "image_rel_path", "file"):
                rel_val = str(rec.get(rel_key, "")).strip()
                if not rel_val:
                    continue
                cand_p = (
                    (data_dir / "open_media" / rel_val)
                    if rel_key == "file"
                    else (data_dir / rel_val)
                )
                if cand_p not in seen_paths and cand_p.is_file():
                    seen_paths.add(cand_p)
                    image_paths_to_hash.append(cand_p)

    def _hash_disk_image(p: Path) -> tuple[str, int, int] | None:
        try:
            raw = p.read_bytes()
        except OSError:
            return None
        f_sha1 = hashlib.sha1(raw).hexdigest()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        return f_sha1, compute_dhash_bgr(img), _compute_crop224_dhash(img)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_hash_disk_image, image_paths_to_hash):
            if res is None:
                continue
            f_sha1, dh_full, dh_224 = res
            seen_sha1s.add(f_sha1)
            seen_dhashes_set.add(dh_full)
            seen_dhashes_set.add(dh_224)

    LOGGER.info(
        "Loaded existing dedup fingerprints across raw + open_media + v18 + v19: "
        "%d pageids, %d sha1s, %d dHashes (%d disk images hashed)",
        len(seen_pageids),
        len(seen_sha1s),
        len(seen_dhashes_set),
        len(image_paths_to_hash),
    )
    return seen_pageids, seen_sha1s, list(seen_dhashes_set)


def _search_commons_query(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    scene_class: str,
    query: str,
    gsroffset: int,
    seen_pageids: set[int],
) -> tuple[list[dict[str, Any]], int | None]:
    """Run one Wikimedia Commons `generator=search` call (`gsrnamespace=6`, `gsrlimit=50`, `iiurlwidth=640`)."""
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
        "iiurlwidth": THUMB_WIDTH,
    }
    if gsroffset > 0:
        params["gsroffset"] = gsroffset

    resp = _get_with_exponential_backoff(
        session,
        COMMONS_API_URL,
        params=params,
        limiter=limiter,
        max_retries=5,
        timeout=18.0,
    )
    if resp is None:
        return [], None
    try:
        payload = resp.json()
    except ValueError:
        return [], None

    next_offset_raw = (payload.get("continue") or {}).get("gsroffset")
    next_offset = int(next_offset_raw) if isinstance(next_offset_raw, int) else None

    pages = (payload.get("query") or {}).get("pages") or {}
    cands: list[dict[str, Any]] = []
    for page_key, page in pages.items():
        try:
            pageid = int(page.get("pageid", page_key))
        except (TypeError, ValueError):
            continue
        if pageid <= 0 or pageid in seen_pageids:
            continue

        title = str(page.get("title", "")).strip()
        cats = [
            str(c.get("title", "")).removeprefix("Category:").strip()
            for c in (page.get("categories") or [])
            if c.get("title")
        ]
        if not _is_clean_candidate_meta(title, cats, scene_class):
            continue

        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime", "")).lower().strip()
        if mime not in ALLOWED_MIMES:
            continue

        orig_w = int(info.get("width", 0) or 0)
        orig_h = int(info.get("height", 0) or 0)
        if min(orig_w, orig_h) < MIN_DECODED_SIDE:
            continue

        thumb_w = int(info.get("thumbwidth", 0) or 0)
        thumb_h = int(info.get("thumbheight", 0) or 0)
        if thumb_w > 0 and thumb_h > 0 and min(thumb_w, thumb_h) < MIN_DECODED_SIDE:
            continue

        ext = info.get("extmetadata") or {}
        cc_lic = _extract_verified_cc_license(ext)
        if cc_lic is None:
            continue
        lic_short, lic_url = cc_lic

        artist_raw = str((ext.get("Artist") or {}).get("value", "Wikimedia Commons"))
        artist = re.sub(r"<[^>]+>", "", artist_raw).strip()
        artist = re.sub(r"\s+", " ", artist)[:120] or "Wikimedia Commons"

        dl_url = info.get("thumburl") or (
            info.get("url")
            if 0 < int(info.get("size", 0) or 0) <= MAX_FALLBACK_BYTES
            else None
        )
        if not dl_url:
            continue

        cands.append(
            {
                "scene_class": scene_class,
                "commons_pageid": pageid,
                "title": title,
                "categories": cats[:14],
                "query": query,
                "license": lic_short,
                "license_url": lic_url,
                "artist": artist,
                "download_url": str(dl_url),
            }
        )
    return cands, next_offset


def harvest_v20_night_beach_shard(
    data_dir: Path = DEFAULT_DATA_DIR,
    target_per_scene: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Harvest & verify >= 420 unique Creative Commons 640px photos for v20 shard B (`night_beach`)."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    targets = dict(target_per_scene or TARGET_PER_SCENE)

    shard_dir = data_dir / "open_media" / SHARD_DIR_NAME
    img_dir = shard_dir / "images"
    index_path = shard_dir / SHARD_MANIFEST_NAME
    img_dir.mkdir(parents=True, exist_ok=True)

    existing_pageids, existing_sha1s, existing_dhashes = load_existing_dedup_state(data_dir)

    seen_pageids: set[int] = set(existing_pageids)
    seen_sha1s: set[str] = set(existing_sha1s)
    existing_dhash_list: list[int] = list(existing_dhashes)
    shard_dhashes_640: list[int] = []
    shard_dhashes_224: list[int] = []

    accepted_records: list[dict[str, Any]] = []
    kept_by_scene: Counter[str] = Counter()

    # Resume cleanly from any already-verified cached records in our own shard
    if index_path.is_file():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img_p = data_dir / str(rec.get("image_rel_path", ""))
            if not img_p.is_file():
                continue
            raw_b = img_p.read_bytes()
            bgr = cv2.imdecode(np.frombuffer(raw_b, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or min(bgr.shape[:2]) < MIN_DECODED_SIDE:
                continue
            pid = int(rec["commons_pageid"])
            f_sha1 = hashlib.sha1(raw_b).hexdigest()
            dh640 = compute_dhash_bgr(bgr)
            dh224 = _compute_crop224_dhash(bgr)
            if pid in seen_pageids or f_sha1 in seen_sha1s:
                continue
            if any(dhash_hamming_distance(dh640, old_h) < 8 for old_h in existing_dhash_list):
                continue
            if any(dhash_hamming_distance(dh640, sh_h) < 8 for sh_h in shard_dhashes_640):
                continue
            if any(dhash_hamming_distance(dh224, old_h) < 8 for old_h in existing_dhash_list):
                continue
            if any(dhash_hamming_distance(dh224, sh_h) < 8 for sh_h in shard_dhashes_224):
                continue

            seen_pageids.add(pid)
            seen_sha1s.add(f_sha1)
            shard_dhashes_640.append(dh640)
            shard_dhashes_224.append(dh224)
            rec["sha1"] = f_sha1
            rec["dhash_hex"] = format_dhash_hex(dh640)
            rec["width"] = int(bgr.shape[1])
            rec["height"] = int(bgr.shape[0])
            accepted_records.append(rec)
            kept_by_scene[str(rec["scene_class"])] += 1

        if accepted_records:
            LOGGER.info(
                "Resumed %d valid cached records from %s (%s)",
                len(accepted_records),
                index_path,
                dict(kept_by_scene),
            )

    api_session = _create_polite_session(pool_size=4)
    api_limiter = PoliteRateLimiter(min_interval_sec=0.22)
    dl_limiter = PoliteRateLimiter(min_interval_sec=0.14)
    thread_local = threading.local()

    def _get_worker_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = _create_polite_session(pool_size=4)
            thread_local.session = sess
        return sess

    def _download_and_prepare(
        cand: dict[str, Any],
    ) -> tuple[dict[str, Any], bytes, np.ndarray, str, str] | None:
        sess = _get_worker_session()
        resp = _get_with_exponential_backoff(
            sess,
            cand["download_url"],
            params=None,
            limiter=dl_limiter,
            max_retries=4,
            timeout=18.0,
        )
        if resp is None or not resp.content:
            return None
        prepared = _decode_prepare_640_jpeg(resp.content, str(cand["scene_class"]))
        if prepared is None:
            return None
        jpeg_bytes, cv_bgr, raw_sha1, saved_sha1 = prepared
        return cand, jpeg_bytes, cv_bgr, raw_sha1, saved_sha1

    def _flush_manifest() -> None:
        sorted_recs = sorted(
            accepted_records,
            key=lambda r: (str(r["scene_class"]), int(r["commons_pageid"])),
        )
        with index_path.open("w", encoding="utf-8") as handle:
            for r in sorted_recs:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    for scene_class, target_cnt in targets.items():
        if kept_by_scene[scene_class] >= target_cnt:
            continue

        queries = V20_NIGHT_BEACH_QUERIES[scene_class]
        queried_candidate_pids: set[int] = set()

        # Pass 0: gsroffset=0 across all queries; Pass 1: gsroffset=50 if more candidates needed
        for page_pass in (0, 1):
            if kept_by_scene[scene_class] >= target_cnt:
                break
            offset = page_pass * 50

            for q in queries:
                if kept_by_scene[scene_class] >= target_cnt:
                    break

                batch_cands, _ = _search_commons_query(
                    session=api_session,
                    limiter=api_limiter,
                    scene_class=scene_class,
                    query=q,
                    gsroffset=offset,
                    seen_pageids=seen_pageids | queried_candidate_pids,
                )
                if not batch_cands:
                    continue

                fresh_cands: list[dict[str, Any]] = []
                for c in batch_cands:
                    pid = int(c["commons_pageid"])
                    if pid not in seen_pageids and pid not in queried_candidate_pids:
                        queried_candidate_pids.add(pid)
                        fresh_cands.append(c)

                if not fresh_cands:
                    continue

                # Cap batch size to avoid unnecessary downloads once close to target
                still_need = target_cnt - kept_by_scene[scene_class]
                submit_cands = fresh_cands[: max(12, int(still_need * 2.2))]

                with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS) as pool:
                    futures = [pool.submit(_download_and_prepare, c) for c in submit_cands]
                    for fut in as_completed(futures):
                        if kept_by_scene[scene_class] >= target_cnt:
                            break
                        res = fut.result()
                        if res is None:
                            continue
                        cand, jpeg_bytes, cv_bgr, raw_sha1, saved_sha1 = res
                        pid = int(cand["commons_pageid"])
                        if pid in seen_pageids:
                            continue
                        if raw_sha1 in seen_sha1s or saved_sha1 in seen_sha1s:
                            continue

                        dh640 = compute_dhash_bgr(cv_bgr)
                        if any(
                            dhash_hamming_distance(dh640, old_h) < 8
                            for old_h in existing_dhash_list
                        ):
                            continue
                        if any(
                            dhash_hamming_distance(dh640, sh_h) < 8
                            for sh_h in shard_dhashes_640
                        ):
                            continue

                        dh224 = _compute_crop224_dhash(cv_bgr)
                        if any(
                            dhash_hamming_distance(dh224, old_h) < 8
                            for old_h in existing_dhash_list
                        ):
                            continue
                        if any(
                            dhash_hamming_distance(dh224, sh_h) < 8
                            for sh_h in shard_dhashes_224
                        ):
                            continue

                        sid = f"v20_cc_{pid}"
                        rel_path = f"open_media/{SHARD_DIR_NAME}/images/{sid}.jpg"
                        out_file = data_dir / rel_path
                        out_file.write_bytes(jpeg_bytes)

                        # Verify clean decode from disk & min(width, height) >= 256
                        disk_bgr = cv2.imread(str(out_file))
                        if disk_bgr is None or min(disk_bgr.shape[:2]) < MIN_DECODED_SIDE:
                            out_file.unlink(missing_ok=True)
                            continue
                        disk_dh = compute_dhash_bgr(disk_bgr)
                        if any(
                            dhash_hamming_distance(disk_dh, old_h) < 8
                            for old_h in existing_dhash_list
                        ) or any(
                            dhash_hamming_distance(disk_dh, sh_h) < 8
                            for sh_h in shard_dhashes_640
                        ):
                            out_file.unlink(missing_ok=True)
                            continue

                        seen_pageids.add(pid)
                        seen_sha1s.add(raw_sha1)
                        seen_sha1s.add(saved_sha1)
                        shard_dhashes_640.append(disk_dh)
                        shard_dhashes_224.append(dh224)

                        ih, iw = disk_bgr.shape[:2]
                        accepted_records.append(
                            {
                                "source_image_id": sid,
                                "source_dataset": SOURCE_DATASET_TAG,
                                "shard": SHARD_DIR_NAME,
                                "scene_class": scene_class,
                                "commons_pageid": pid,
                                "title": cand["title"],
                                "categories": cand["categories"],
                                "query": cand["query"],
                                "license": cand["license"],
                                "license_url": cand["license_url"],
                                "artist": cand["artist"],
                                "width": int(iw),
                                "height": int(ih),
                                "sha1": saved_sha1,
                                "dhash_hex": format_dhash_hex(disk_dh),
                                "image_rel_path": rel_path,
                            }
                        )
                        kept_by_scene[scene_class] += 1

                if kept_by_scene[scene_class] % 25 == 0 or kept_by_scene[scene_class] >= target_cnt:
                    _flush_manifest()
                    LOGGER.info(
                        "Progress [%s]: %d/%d accepted (total shard=%d)",
                        scene_class,
                        kept_by_scene[scene_class],
                        target_cnt,
                        len(accepted_records),
                    )

        _flush_manifest()
        LOGGER.info(
            "Completed scene '%s': %d/%d unique CC 640px photos cached",
            scene_class,
            kept_by_scene[scene_class],
            target_cnt,
        )

    accepted_records.sort(key=lambda r: (str(r["scene_class"]), int(r["commons_pageid"])))
    _flush_manifest()
    return accepted_records


def verify_shard_night_beach(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Audit `shard_night_beach_index.jsonl` on disk against all deduplication and resolution gates."""
    data_dir = Path(data_dir)
    index_path = data_dir / "open_media" / SHARD_DIR_NAME / SHARD_MANIFEST_NAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing shard manifest: {index_path}")

    existing_pageids, existing_sha1s, existing_dhashes = load_existing_dedup_state(data_dir)
    records = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    seen_pids: set[int] = set()
    seen_sids: set[str] = set()
    seen_sha1: set[str] = set()
    seen_dh: list[int] = []
    min_cross_hamming = 64
    min_internal_hamming = 64
    scene_counts: Counter[str] = Counter()

    for idx, rec in enumerate(records):
        sid = str(rec["source_image_id"])
        pid = int(rec["commons_pageid"])
        sha1 = str(rec["sha1"])
        dh = int(str(rec["dhash_hex"]), 16)
        sc = str(rec["scene_class"])
        lic = str(rec.get("license", ""))
        img_path = data_dir / str(rec["image_rel_path"])

        assert img_path.is_file(), f"Missing image file on disk: {img_path}"
        raw_bytes = img_path.read_bytes()
        disk_sha1 = hashlib.sha1(raw_bytes).hexdigest()
        assert disk_sha1 == sha1, f"SHA-1 mismatch on {sid}: {disk_sha1} != {sha1}"

        bgr = cv2.imread(str(img_path))
        assert bgr is not None, f"Failed to decode JPEG: {img_path}"
        ih, iw = bgr.shape[:2]
        assert min(ih, iw) >= MIN_DECODED_SIDE, f"Image too small ({iw}x{ih}) on {sid}"

        disk_dh = compute_dhash_bgr(bgr)
        assert disk_dh == dh, f"dHash mismatch on {sid}"
        assert lic, f"Empty license on {sid}"

        assert sid not in seen_sids, f"Duplicate source_image_id {sid}"
        assert pid not in seen_pids, f"Duplicate internal commons_pageid {pid}"
        assert sha1 not in seen_sha1, f"Duplicate internal sha1 {sha1}"
        assert pid not in existing_pageids, f"commons_pageid {pid} collides with prior dataset!"
        assert sha1 not in existing_sha1s, f"sha1 {sha1} collides with prior dataset!"

        for old_h in existing_dhashes:
            dist = dhash_hamming_distance(dh, old_h)
            if dist < min_cross_hamming:
                min_cross_hamming = dist
            assert dist >= 8, f"Cross-dataset dHash collision (dist={dist}) on {sid} (row {idx})"

        for prev_h in seen_dh:
            dist = dhash_hamming_distance(dh, prev_h)
            if dist < min_internal_hamming:
                min_internal_hamming = dist
            assert dist >= 8, f"Internal shard dHash collision (dist={dist}) on {sid} (row {idx})"

        seen_sids.add(sid)
        seen_pids.add(pid)
        seen_sha1.add(sha1)
        seen_dh.append(dh)
        scene_counts[sc] += 1

    total = len(records)
    assert total >= 420, f"Expected >= 420 unique CC photos, got {total}"
    assert scene_counts["night_city"] >= 180, f"Expected >= 180 night_city, got {scene_counts['night_city']}"
    assert (
        scene_counts["waterfront_beach"] >= 180
    ), f"Expected >= 180 waterfront_beach, got {scene_counts['waterfront_beach']}"
    assert (
        scene_counts["rooftop_skyline"] + scene_counts["railing_balcony"] >= 60
    ), "Expected >= 60 combined rooftop_skyline + railing_balcony"

    summary = {
        "shard": SHARD_DIR_NAME,
        "manifest_path": str(index_path),
        "total_verified_unique_cc_photos": total,
        "by_scene_class": dict(scene_counts),
        "min_cross_dataset_dhash_hamming": min_cross_hamming,
        "min_internal_dhash_hamming": min_internal_hamming,
    }
    LOGGER.info("Verified shard integrity: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest v20 shard B (night_city, waterfront_beach, rooftop/railing).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if not args.verify_only:
        harvest_v20_night_beach_shard(data_dir=args.data_dir)
    summary = verify_shard_night_beach(data_dir=args.data_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
