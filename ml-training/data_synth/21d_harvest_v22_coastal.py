"""Stage 1d v22 Coastal/Mountain/Botanical Shard Harvester: Holiday Travel, Beaches, Mountains & Gardens.

Harvests and caches >= 625 (target ~680) brand-new, verified Creative Commons photographs (`640px`
thumbnails via Wikimedia Commons `generator=search`, `gsrnamespace=6`, `gsrlimit=50`, `iiurlwidth=640`,
polite `User-Agent`, max 3 download threads with jittered exponential backoff on 429/503) into:
  - `ml-training/data/open_media/v22_shard_coastal/images/v22_cc_<commons_pageid>.jpg`
  - `ml-training/data/open_media/v22_shard_coastal/shard_v22_coastal_index.jsonl`

Covers the 6 holiday travel, coastal, alpine, botanical, and scenic classes assigned to `harvester-v22-coastal`:
  1. `waterfront_beach` (~190+, target 204): sandy ocean surf (eye-level & high-angle), tropical island bays
     (Phu Quoc / Nha Trang / Con Dao / Phuket / Okinawa / Bali), rocky headlands, wooden piers,
     sunset reflections on wet sand, seaside palm promenades.
  2. `mountain_scenic_view` (~170+, target 184): Da Lat pine hills, Sapa cloud valleys, mountain wooden
     cafe decks, scenic ridge trails, misty lake/mountain vistas.
  3. `garden_flowers` (~88+, target 96) & `park_foliage` (~77+, target 84) [combined ~165+, target 180]:
     hydrangea/marigold/daisy/lavender fields, tropical botanical gardens, picnic lawns, lakeside willow/pine paths.
  4. `railing_balcony` (~54+, target 60) & `open_plaza` (~46+, target 52) [combined ~100+, target 112]:
     oceanfront stone/metal railings, resort terrace decks, scenic esplanades.

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming distance
`< 8` rejected on both full 640px thumbnails and 224x224 crops) against ALL FIVE prior datasets:
  1. `raw_index.jsonl` (plus `open_media/raw_index.jsonl` & `open_media/attribution.jsonl`)
  2. `open_media/v18_pinterest_scenic/v18_scenic_index.jsonl` (and `v18_scenic/v18_scenic_index.jsonl`)
  3. `open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
  4. `open_media/v20_merged_1000plus_index.jsonl` (plus v20 shard indices)
  5. `open_media/v21_merged_1000plus_index.jsonl` (plus v21 shard/topup indices and existing manifests)
and all previously accepted images in `v22_shard_coastal`.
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

LOGGER = ElapsedLogger("tigris.data_synth.v22_shard_coastal")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchBot/2.2 "
    "(https://github.com/loctandev/tigriscam; research-v22-coastal@tigriscam.local) "
    "python-requests/2.31"
)

SHARD_DIR_NAME = "v22_shard_coastal"
SHARD_MANIFEST_NAME = "shard_v22_coastal_index.jsonl"
SOURCE_DATASET_TAG = "v22_wikimedia_coastal_mountain_botanical"

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MIN_DECODED_SIDE = 256
THUMB_WIDTH = 640
MAX_SAVED_SIDE = 640
MAX_FALLBACK_BYTES = 2_800_000
MAX_DOWNLOAD_WORKERS = 3
SHARD_JPEG_QUALITY = 92
MIN_DHASH_HAMMING = 8
MIN_TOTAL_SHARD_PHOTOS = 625

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Target counts per scene_class (sum = 680, comfortably above the >= 625 requirement)
TARGET_PER_SCENE: dict[str, int] = {
    "waterfront_beach": 204,
    "mountain_scenic_view": 184,
    "garden_flowers": 96,
    "park_foliage": 84,
    "railing_balcony": 60,
    "open_plaza": 52,
}

# Minimum floor per scene for final verification
MIN_FLOOR_PER_SCENE: dict[str, int] = {
    "waterfront_beach": 180,
    "mountain_scenic_view": 160,
    "garden_flowers": 80,
    "park_foliage": 72,
    "railing_balcony": 48,
    "open_plaza": 42,
}

EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    " map ",
    "map of",
    "diagram",
    "chart",
    "graph",
    "logo",
    " icon",
    "stamp",
    " coin",
    "banknote",
    "flag of",
    "coat of arms",
    "emblem",
    "document",
    "newspaper",
    "poster",
    " menu",
    "brochure",
    "signboard closeup",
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
    "earthquake",
    "landslide",
    "trash",
    "garbage",
    "pollution",
    "bowl of",
    "plate of",
    "raw meat",
    "herbarium",
    "specimen",
    "microscope",
    "micrograph",
    "x-ray",
    "satellite",
    "aerial map",
    "floor plan",
    "blueprint",
    "screenshot",
    "book cover",
    "scanned page",
    "manuscript",
    "sheet music",
    "3d render",
    "minecraft",
    "bathroom",
    "toilet",
    "restroom",
    "elevator interior",
    "fitting room",
    "bookshelf",
    "vespa",
    ".svg",
    ".pdf",
    ".gif",
    ".tif",
    ".xcf",
)

BEACH_BAD_SUBSTRINGS: tuple[str, ...] = (
    "snow ",
    "snowy",
    "iceberg",
    "sea ice",
    "glacier",
    "winter",
    "indoor",
    "bedroom",
    "kitchen",
    "christmas",
    "aquarium",
    "underwater",
    "coral macro",
    "fish market",
    "dead fish",
    "shell specimen",
    "crab macro",
    "oil spill",
    "shipwreck",
)

BOTANICAL_BAD_SUBSTRINGS: tuple[str, ...] = (
    "close-up of a flower",
    "pollen",
    "stamen",
    "pistil",
    "petal macro",
    "seed specimen",
    "pressed flower",
    "dried leaf",
    "caterpillar",
    "spider",
    "beetle",
    "aphid",
    "larva",
    "fungus",
    "disease",
    "wilted",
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
    "kitchen",
)

# Fresh v22 travel, tropical island, coastal surf, Da Lat/Sapa mountain, flower field & esplanade queries
V22_COASTAL_QUERIES: dict[str, tuple[str, ...]] = {
    "waterfront_beach": (
        "Phu Quoc sandy beach",
        "Nha Trang bay beach",
        "Con Dao island beach",
        "Okinawa turquoise beach",
        "Phuket sandy beach bay",
        "Bali ocean surf beach",
        "wooden pier ocean sunset",
        "rocky headland sandy cove",
        "seaside palm promenade beach",
        "wet sand sunset reflection beach",
        "high angle sandy beach waves",
        "tropical bay wooden jetty",
        "Miyakojima turquoise beach",
        "Ishigaki bay beach Okinawa",
        "Krabi Railay limestone beach",
        "Koh Samui palm beach bay",
        "Koh Lanta sunset beach",
        "Lombok sandy bay beach",
        "Nusa Penida rocky coast bay",
        "Palawan turquoise bay beach",
        "Quy Nhon rocky coast beach",
        "Phu Yen sandy bay coast",
        "Cam Ranh sandy beach",
        "Cat Ba island bay beach",
        "Redang turquoise island beach",
        "Tioman wooden pier beach",
        "Lanikai turquoise palm beach",
        "Hanalei Bay pier beach",
        "Algarve rocky headland beach",
        "Amalfi rocky cove beach",
        "Zakynthos turquoise cove beach",
        "Noosa headland surf beach",
        "Seychelles granite boulders beach",
        "Grace Bay turquoise beach",
        "ocean surf wet sand shoreline",
        "coconut palms tropical bay",
        "coastal headland ocean surf",
        "wooden boardwalk sandy beach",
        '"Bai Sao" Phu Quoc beach',
        '"Hon Thom" Phu Quoc bay',
        '"Dam Trau" beach Con Dao',
        '"Kabira Bay" Ishigaki Okinawa',
        '"Kata Noi" beach Phuket',
        '"Nai Harn" beach bay Phuket',
        '"Jimbaran" beach sunset wet sand',
        '"Sanur" beach wooden pier Bali',
    ),
    "mountain_scenic_view": (
        "Da Lat pine hills",
        "Da Lat lake pine forest",
        "Langbiang mountain Da Lat",
        "Cau Dat tea hills",
        "Sapa cloud valley mountains",
        "Fansipan mountain clouds",
        "Muong Hoa valley Sapa",
        "Ha Giang mountain pass",
        "Dong Van karst mountains",
        "Moc Chau green hills",
        "Tam Dao misty mountains",
        "Ba Be mountain lake",
        "wooden deck mountain view",
        "wooden terrace mountain vista",
        "mountain cafe wooden deck",
        "wooden platform misty valley",
        "scenic mountain ridge trail",
        "alpine ridge hiking footpath",
        "misty mountain lake pines",
        "misty pine hills valley",
        "Sun Moon Lake mountains",
        "Alishan sea of clouds",
        "Hehuanshan mountain ridge",
        "Cingjing mountain hills",
        "Doi Inthanon mountain mist",
        "Doi Suthep mountain overlook",
        "Mount Bromo misty caldera",
        "Mount Batur lake mountains",
        "Kamikochi alpine river valley",
        "Lake Kawaguchiko mountain view",
        "Lake Ashi mountain mist",
        "Lake Chuzenji mountains",
        "Seoraksan granite mountain ridge",
        "Hallasan mountain ridge trail",
        "Huangshan pine cloud peaks",
        "Zhangjiajie misty sandstone peaks",
        "Jiuzhaigou alpine lake mountains",
        "Dolomites alpine ridge trail",
        "Alpe di Siusi meadow mountains",
        "Lake Braies alpine mountains",
        "Oeschinensee alpine lake cliffs",
        "Lake Brienz turquoise mountains",
        "Grindelwald alpine ridge trail",
        "Lake Bled misty mountains",
        "Konigssee alpine lake mountains",
        "Moraine Lake pine mountains",
        "Peyto Lake mountain overlook",
        "Lake Tekapo mountain vista",
        "Wanaka lake mountain ridge",
        "Milford Sound misty fjord",
        "Scottish Highlands loch mountains",
        "Blue Ridge misty mountain valley",
    ),
    "garden_flowers": (
        "hydrangea flower garden",
        "blue hydrangea park path",
        "Kamakura hydrangea garden",
        "marigold flower field",
        "orange marigold flowerbed",
        "yellow marigold garden",
        "white daisy flower meadow",
        "oxeye daisy field summer",
        "shasta daisy flower garden",
        "marguerite daisy garden",
        "Provence lavender field",
        "Valensole lavender rows",
        "Furano lavender flower hill",
        "purple lavender garden path",
        "Shikisai no Oka flowers",
        "Hitachi Seaside Park flowers",
        "Singapore Botanic Gardens flowers",
        "Bogor Botanical Gardens plants",
        "Peradeniya Botanical Gardens",
        "Nong Nooch botanical garden",
        "Penang Botanic Gardens",
        "Kirstenbosch flower garden",
        "Longwood Gardens flowerbeds",
        "Brooklyn Botanic Garden flowers",
        "Edinburgh Botanic Garden border",
        "Wisley garden flower border",
        "Giverny flower garden path",
        "bougainvillea garden pergola",
        "purple verbena flower field",
        "purple salvia flowerbed",
        "colorful zinnia flower garden",
        "canna lily garden bed",
        "azalea blooming hillside garden",
        "rhododendron park garden path",
        "lupine wildflower meadow",
        "poppy flower hill meadow",
        "yellow rapeseed flower field",
        "camellia blooming garden",
        "blue agapanthus garden walk",
        "tropical hibiscus garden",
        "jacaranda blossom park avenue",
        "tulip flowerbeds botanical park",
        "dahlia beds botanical garden",
        "peony flower garden path",
    ),
    "park_foliage": (
        "weeping willow lake path",
        "willow trees pond park",
        "West Lake willow walkway",
        "lakeside pine trees path",
        "pine grove lake walkway",
        "pine forest park trail",
        "shaded park picnic lawn",
        "green picnic meadow trees",
        "open park lawn trees",
        "tropical botanical garden palms",
        "botanical park palm avenue",
        "tropical fern garden path",
        "rainforest boardwalk garden",
        "banyan tree park path",
        "royal palm avenue park",
        "cypress trees lake park",
        "birch grove park trail",
        "cedar avenue park path",
        "plane trees riverside walk",
        "oak trees park meadow",
        "chestnut trees park lawn",
        "English landscape garden lake",
        "Kew Gardens tree lawn",
        "Regents Park green lawn",
        "St James Park lake trees",
        "Tiergarten Berlin lake path",
        "Englischer Garten Munich lawn",
        "Bois de Boulogne lake path",
        "Parc Monceau trees walkway",
        "Villa Borghese pine park",
        "Vondelpark pond willow lawn",
        "Stanley Park seawall trees",
        "Golden Gate Park meadow",
        "Melbourne Botanic Gardens lawn",
        "Sydney Botanic Garden palms",
        "Seoul Forest park walkway",
        "Olympic Park Seoul lawn",
        "Daan Forest Park pond",
        "Lumpini Park lake palms",
        "Taiping Lake Gardens trees",
    ),
    "railing_balcony": (
        "oceanfront stone railing",
        "oceanfront metal railing",
        "seaside stone balustrade",
        "resort wooden deck ocean",
        "hotel balcony ocean view",
        "cliffside terrace sea railing",
        "Amalfi terrace sea balustrade",
        "Villa Cimbrone sea balustrade",
        "Positano balcony sea view",
        "Capri terrace sea railing",
        "Santorini caldera terrace wall",
        "Promenade des Anglais railing",
        "Cannes seafront balustrade",
        "Monaco harbor terrace railing",
        "Biarritz coast metal railing",
        "La Concha San Sebastian railing",
        "Santander seafront railing",
        "Cadiz oceanfront parapet",
        "Dubrovnik sea wall parapet",
        "Havana Malecon seawall",
        "La Jolla oceanfront railing",
        "Laguna Beach cliff railing",
        "Big Sur coastal railing",
        "Waikiki oceanfront balcony",
        "Bondi coastal walk railing",
        "Lake Garda stone balustrade",
        "Lugano lakefront balustrade",
        "Montreux lakeside railing",
        "wooden pier railing ocean",
        "lighthouse metal railing sea",
        "seaside terrace wooden railing",
        "harbor overlook metal handrail",
        "ocean overlook deck railing",
        "coastal promenade metal railing",
    ),
    "open_plaza": (
        "waterfront esplanade promenade",
        "seaside palm esplanade",
        "harbor esplanade plaza",
        "oceanfront tiled esplanade",
        "Explanada de Espana Alicante",
        "Port Vell palm esplanade",
        "Malaga palm esplanade",
        "Palma seafront esplanade",
        "San Sebastian esplanade",
        "Marseille Vieux Port plaza",
        "Bordeaux Miroir d'Eau plaza",
        "Place Massena Nice plaza",
        "Esplanade Charles de Gaulle",
        "Piazza Unita d'Italia Trieste",
        "Riva degli Schiavoni Venice",
        "Bari Lungomare esplanade",
        "Naples Lungomare esplanade",
        "Genoa Porto Antico plaza",
        "Lisbon Ribeira esplanade",
        "Cascais bay seafront plaza",
        "Funchal seafront esplanade",
        "Aristotelous Square seafront",
        "Corfu Spianada square",
        "Helsinki Market Square harbor",
        "Oslo Aker Brygge plaza",
        "Sydney Circular Quay plaza",
        "Melbourne Southbank promenade",
        "Auckland Viaduct Harbour plaza",
        "Wellington waterfront plaza",
        "Vancouver Canada Place plaza",
        "San Diego Embarcadero plaza",
        "Singapore Esplanade bay plaza",
        "Yamashita Park Yokohama",
        "Meriken Park Kobe harbor",
        "Tamsui waterfront plaza",
        "May Fourth Square Qingdao",
        "scenic coastal public square",
        "seaside paved plaza palms",
    ),
}


def _min_hamming_u64(val: int, pool_u64: np.ndarray) -> int:
    """Return exact minimum 64-bit Hamming distance between `val` and `pool_u64` (`64` if empty)."""
    if pool_u64.size == 0:
        return 64
    v = np.uint64(val & 0xFFFFFFFFFFFFFFFF)
    xor_bytes = np.bitwise_xor(pool_u64, v).view(np.uint8).reshape(-1, 8)
    dists = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
    return int(dists.min())


def _compute_crop224_dhash(bgr: np.ndarray) -> int:
    """Compute 64-bit dHash on the standard v18/v19/v20/v21 center-cropped 224x224 framing."""
    ih, iw = bgr.shape[:2]
    cropped = bgr
    if iw > ih * 1.28:
        crop_w = int(round(ih * 1.12))
        x0 = max(0, (iw - crop_w) // 2)
        cropped = bgr[:, x0 : x0 + crop_w]
    elif ih > iw * 1.45:
        crop_h = int(round(iw * 1.28))
        y0 = max(0, (ih - crop_h) // 2)
        cropped = bgr[y0 : y0 + crop_h, :]
    bgr224 = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)
    return compute_dhash_bgr(bgr224)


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
    """Polite HTTP GET with jittered exponential backoff on 429 / 503 / 5xx and Retry-After support."""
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
                    wait_s = float(retry_after) + random.uniform(0.35, 1.15)
                else:
                    wait_s = 1.6 * (2**attempt) + random.uniform(0.15, 0.85)
                time.sleep(min(wait_s, 22.0))
                continue
            return None
        except requests.RequestException:
            time.sleep(min(1.3 * (2**attempt) + random.uniform(0.10, 0.65), 16.0))
    return None


def _extract_verified_cc_license(ext: dict[str, Any]) -> tuple[str, str] | None:
    """Verify explicit open Creative Commons license metadata from Wikimedia `extmetadata`."""
    non_free = str((ext.get("NonFree") or {}).get("value", "")).strip().lower()
    if non_free in {"true", "1", "yes"}:
        return None

    lic_short = str((ext.get("LicenseShortName") or {}).get("value", "")).strip()
    lic_url = str((ext.get("LicenseUrl") or {}).get("value", "")).strip()
    usage_terms = str((ext.get("UsageTerms") or {}).get("value", "")).strip()

    low_short = lic_short.lower()
    low_url = lic_url.lower()
    low_terms = usage_terms.lower()
    combined = f"{low_short} {low_url} {low_terms}"

    if any(
        bad in combined
        for bad in (
            "fair use",
            "non-free",
            "all rights reserved",
            "copyrighted free use",
            "by-nc",
            "by-nd",
        )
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
    if scene_class == "waterfront_beach" and any(sub in low for sub in BEACH_BAD_SUBSTRINGS):
        return False
    if scene_class in {"garden_flowers", "park_foliage"} and any(
        sub in low for sub in BOTANICAL_BAD_SUBSTRINGS
    ):
        return False
    if scene_class == "railing_balcony" and any(
        sub in low for sub in ROOFTOP_RAILING_BAD_SUBSTRINGS
    ):
        return False
    return True


def _passes_v22_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Verify scene-consistent lighting, color richness, and absence of blank/cutout/macro artifacts."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    luma = compute_mean_luma(bgr)
    mean_sat = float(sat.mean())

    if mean_sat < 0.048:
        return False

    if scene_class == "waterfront_beach":
        if not (0.17 <= luma <= 0.92):
            return False
        blue_cyan = (hue >= 78) & (hue <= 138) & (val >= 0.23)
        warm_sand_sunset = ((hue <= 34) | (hue >= 162)) & (sat >= 0.12) & (val >= 0.25)
        return float((blue_cyan | warm_sand_sunset).mean()) >= 0.12

    if scene_class == "railing_balcony":
        p96 = float(np.percentile(val, 96))
        return 0.09 <= luma <= 0.91 and p96 >= 0.42

    return 0.14 <= luma <= 0.91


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
    if float(np.std(rgb)) < 20.0:
        return None
    # Reject white-background cutouts / diagrams
    if float(np.mean(np.all(rgb >= 246, axis=2))) > 0.17:
        return None

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Preserve native Wikimedia 640px JPEG bytes directly when already valid JPEG <= MAX_SAVED_SIDE
    is_native_jpeg = len(raw_bytes) >= 3 and raw_bytes[:3] == b"\xff\xd8\xff"
    if is_native_jpeg and max(h, w) <= MAX_SAVED_SIDE and min(h, w) >= MIN_DECODED_SIDE:
        cv_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if cv_bgr is None or min(cv_bgr.shape[:2]) < MIN_DECODED_SIDE:
            return None
        if not _passes_v22_optical_gate(cv_bgr, scene_class):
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
    if not _passes_v22_optical_gate(bgr, scene_class):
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
) -> tuple[set[int], set[str], np.ndarray]:
    """Load all existing `commons_pageid`, `sha1`, and `64-bit dHash` fingerprints across all 5 prior tiers."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes_set: set[int] = set()

    index_candidates = (
        data_dir / "raw_index.jsonl",
        data_dir / "open_media" / "raw_index.jsonl",
        data_dir / "open_media" / "attribution.jsonl",
        data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl",
        data_dir / "open_media" / "v20_merged_1000plus_index.jsonl",
        data_dir / "open_media" / "v20_shard_festive" / "shard_festive_index.jsonl",
        data_dir / "open_media" / "v20_shard_night_beach" / "shard_night_beach_index.jsonl",
        data_dir / "open_media" / "v20_shard_urban_scenic" / "shard_urban_scenic_index.jsonl",
        data_dir / "open_media" / "v21_merged_1000plus_index.jsonl",
        data_dir / "open_media" / "v21_shard_a" / "shard_v21_a_index.jsonl",
        data_dir / "open_media" / "v21_shard_b" / "shard_v21_b_index.jsonl",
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
            for pid_key in ("commons_pageid", "pageid", "page_id"):
                pid = rec.get(pid_key)
                if pid is not None:
                    try:
                        pid_int = int(pid)
                        if pid_int > 0:
                            seen_pageids.add(pid_int)
                    except (TypeError, ValueError):
                        pass

            for sid_field in ("source_image_id", "unique_key"):
                sval = str(rec.get(sid_field, ""))
                if sval.startswith(("coco_", "sun397_")):
                    continue
                m = re.search(r"(?:cc_|commons:|_)(\d{4,12})$", sval)
                if m:
                    seen_pageids.add(int(m.group(1)))

            sha1_val = str(rec.get("sha1", "")).strip().lower()
            if sha1_val:
                seen_sha1s.add(sha1_val)

            for dh_field in ("dhash_hex", "dhash_224_hex", "dhash"):
                dh_str = str(rec.get(dh_field, "")).strip().lower().removeprefix("0x")
                if dh_str:
                    try:
                        seen_dhashes_set.add(int(dh_str, 16) & 0xFFFFFFFFFFFFFFFF)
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

    # Read-only scan of existing manifests to guarantee zero cross-split dHash / pageid / sha1 overlap
    manifests_dir = data_dir / "manifests"
    for mname in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
        "test_v21_1000plus_holdout.jsonl",
        "val_v18_scenic.jsonl",
        "val_v19_holiday_beach.jsonl",
    ):
        mpath = manifests_dir / mname
        if not mpath.is_file():
            continue
        for line in mpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = str(rec.get("source_image_id", ""))
            if sid.startswith("v22_"):
                continue
            if not sid.startswith(("coco_", "sun397_")):
                m = re.search(r"(?:cc_|commons:|_)(\d{4,12})$", sid)
                if m:
                    seen_pageids.add(int(m.group(1)))
            for dh_field in ("dhash_hex", "dhash_224_hex", "dhash"):
                dh_str = str(rec.get(dh_field, "")).strip().lower().removeprefix("0x")
                if dh_str:
                    try:
                        seen_dhashes_set.add(int(dh_str, 16) & 0xFFFFFFFFFFFFFFFF)
                    except ValueError:
                        pass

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
            seen_dhashes_set.add(dh_full & 0xFFFFFFFFFFFFFFFF)
            seen_dhashes_set.add(dh_224 & 0xFFFFFFFFFFFFFFFF)

    dhash_arr = np.array(sorted(seen_dhashes_set), dtype=np.uint64)
    LOGGER.info(
        "Loaded existing dedup fingerprints across all 5 prior tiers (raw + v18 + v19 + v20 + v21) + manifests: "
        "%d pageids, %d sha1s, %d dHashes (%d disk images hashed)",
        len(seen_pageids),
        len(seen_sha1s),
        int(dhash_arr.size),
        len(image_paths_to_hash),
    )
    return seen_pageids, seen_sha1s, dhash_arr


def _search_commons_query(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    scene_class: str,
    query: str,
    gsroffset: int,
    seen_pageids: set[int],
) -> tuple[list[dict[str, Any]], int | None]:
    """Run one Wikimedia Commons `generator=search` call (`gsrnamespace=6`, `gsrlimit=50`, `iiurlwidth=640`)."""
    clean_query = query.strip().rstrip(",")
    params: dict[str, Any] = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{clean_query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo|categories",
        "cllimit": "max",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": THUMB_WIDTH,
    }
    if gsroffset > 0:
        params["gsroffset"] = gsroffset

    payload: dict[str, Any] | None = None
    for attempt in range(6):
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
            parsed = resp.json()
        except ValueError:
            return [], None
        if isinstance(parsed, dict) and "error" in parsed:
            time.sleep(min(1.6 * (2**attempt) + random.uniform(0.15, 0.70), 16.0))
            continue
        payload = parsed
        break

    if payload is None:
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
                "query": clean_query,
                "license": lic_short,
                "license_url": lic_url,
                "artist": artist,
                "download_url": str(dl_url),
            }
        )
    return cands, next_offset


def harvest_v22_shard_coastal(
    data_dir: Path = DEFAULT_DATA_DIR,
    target_per_scene: dict[str, int] | None = None,
    baseline_state: tuple[set[int], set[str], np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Harvest & verify >= 625 unique Creative Commons 640px photos for v22 coastal/mountain/botanical shard."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    targets = dict(target_per_scene or TARGET_PER_SCENE)

    shard_dir = data_dir / "open_media" / SHARD_DIR_NAME
    img_dir = shard_dir / "images"
    index_path = shard_dir / SHARD_MANIFEST_NAME
    img_dir.mkdir(parents=True, exist_ok=True)

    if baseline_state is not None:
        existing_pageids, existing_sha1s, existing_dhashes_u64 = baseline_state
    else:
        existing_pageids, existing_sha1s, existing_dhashes_u64 = load_existing_dedup_state(data_dir)

    seen_pageids: set[int] = set(existing_pageids)
    seen_sha1s: set[str] = set(existing_sha1s)
    shard_dhashes_640: list[int] = []
    shard_dhashes_224: list[int] = []

    accepted_records: list[dict[str, Any]] = []
    kept_by_scene: Counter[str] = Counter()

    def _is_dhash_collision(dh640: int, dh224: int) -> bool:
        if _min_hamming_u64(dh640, existing_dhashes_u64) < MIN_DHASH_HAMMING:
            return True
        if _min_hamming_u64(dh224, existing_dhashes_u64) < MIN_DHASH_HAMMING:
            return True
        for sh_h in shard_dhashes_640:
            if dhash_hamming_distance(dh640, sh_h) < MIN_DHASH_HAMMING:
                return True
            if dhash_hamming_distance(dh224, sh_h) < MIN_DHASH_HAMMING:
                return True
        for sh_h224 in shard_dhashes_224:
            if dhash_hamming_distance(dh640, sh_h224) < MIN_DHASH_HAMMING:
                return True
            if dhash_hamming_distance(dh224, sh_h224) < MIN_DHASH_HAMMING:
                return True
        return False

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
            if _is_dhash_collision(dh640, dh224):
                continue

            seen_pageids.add(pid)
            seen_sha1s.add(f_sha1)
            shard_dhashes_640.append(dh640)
            shard_dhashes_224.append(dh224)
            rec["sha1"] = f_sha1
            rec["dhash_hex"] = format_dhash_hex(dh640)
            rec["dhash_224_hex"] = format_dhash_hex(dh224)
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
    api_limiter = PoliteRateLimiter(min_interval_sec=0.32)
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
        scene_target: int,
    ) -> tuple[dict[str, Any], bytes, np.ndarray, str, str] | None:
        sc = str(cand["scene_class"])
        if kept_by_scene[sc] >= scene_target:
            return None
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
        prepared = _decode_prepare_640_jpeg(resp.content, sc)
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

        queries = V22_COASTAL_QUERIES[scene_class]
        queried_candidate_pids: set[int] = set()
        last_logged_milestone = kept_by_scene[scene_class] // 15
        continuable_queries: set[str] = set(queries)

        # Pass 0: gsroffset=0 across all queries; Pass 1, 2, 3: only queries that returned a next_offset!
        for page_pass in (0, 1, 2, 3):
            if kept_by_scene[scene_class] >= target_cnt or not continuable_queries:
                break
            offset = page_pass * 50
            next_continuable: set[str] = set()

            for q in queries:
                if kept_by_scene[scene_class] >= target_cnt:
                    break
                if page_pass > 0 and q not in continuable_queries:
                    continue

                batch_cands, next_offset = _search_commons_query(
                    session=api_session,
                    limiter=api_limiter,
                    scene_class=scene_class,
                    query=q,
                    gsroffset=offset,
                    seen_pageids=seen_pageids | queried_candidate_pids,
                )
                if next_offset is not None:
                    next_continuable.add(q)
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

                still_need = target_cnt - kept_by_scene[scene_class]
                submit_cands = fresh_cands[: max(8, int(still_need * 2.0))]

                with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS) as pool:
                    futures = [
                        pool.submit(_download_and_prepare, c, target_cnt)
                        for c in submit_cands
                    ]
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
                        dh224 = _compute_crop224_dhash(cv_bgr)
                        if _is_dhash_collision(dh640, dh224):
                            continue

                        sid = f"v22_cc_{pid}"
                        rel_path = f"open_media/{SHARD_DIR_NAME}/images/{sid}.jpg"
                        out_file = data_dir / rel_path
                        out_file.write_bytes(jpeg_bytes)

                        # Verify clean decode from disk & min(width, height) >= 256
                        disk_bgr = cv2.imread(str(out_file))
                        if disk_bgr is None or min(disk_bgr.shape[:2]) < MIN_DECODED_SIDE:
                            out_file.unlink(missing_ok=True)
                            continue
                        disk_dh640 = compute_dhash_bgr(disk_bgr)
                        disk_dh224 = _compute_crop224_dhash(disk_bgr)
                        if _is_dhash_collision(disk_dh640, disk_dh224):
                            out_file.unlink(missing_ok=True)
                            continue

                        disk_sha1 = hashlib.sha1(out_file.read_bytes()).hexdigest()
                        if disk_sha1 in seen_sha1s:
                            out_file.unlink(missing_ok=True)
                            continue

                        seen_pageids.add(pid)
                        seen_sha1s.add(raw_sha1)
                        seen_sha1s.add(saved_sha1)
                        seen_sha1s.add(disk_sha1)
                        shard_dhashes_640.append(disk_dh640)
                        shard_dhashes_224.append(disk_dh224)

                        ih, iw = disk_bgr.shape[:2]
                        accepted_records.append(
                            {
                                "source_image_id": sid,
                                "source_dataset": SOURCE_DATASET_TAG,
                                "shard": SHARD_DIR_NAME,
                                "shard_origin": SHARD_DIR_NAME,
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
                                "sha1": disk_sha1,
                                "dhash_hex": format_dhash_hex(disk_dh640),
                                "dhash_224_hex": format_dhash_hex(disk_dh224),
                                "image_rel_path": rel_path,
                            }
                        )
                        kept_by_scene[scene_class] += 1

                cur_milestone = kept_by_scene[scene_class] // 15
                if cur_milestone > last_logged_milestone or kept_by_scene[scene_class] >= target_cnt:
                    last_logged_milestone = cur_milestone
                    _flush_manifest()
                    LOGGER.info(
                        "Progress [%s]: %d/%d accepted (total shard=%d)",
                        scene_class,
                        kept_by_scene[scene_class],
                        target_cnt,
                        len(accepted_records),
                    )

            continuable_queries = next_continuable

        _flush_manifest()
        LOGGER.info(
            "Completed scene '%s': %d/%d unique CC 640px photos cached (running total=%d)",
            scene_class,
            kept_by_scene[scene_class],
            target_cnt,
            len(accepted_records),
        )

    accepted_records.sort(key=lambda r: (str(r["scene_class"]), int(r["commons_pageid"])))
    _flush_manifest()
    return accepted_records


def verify_shard_v22_coastal(
    data_dir: Path = DEFAULT_DATA_DIR,
    baseline_state: tuple[set[int], set[str], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Audit `shard_v22_coastal_index.jsonl` on disk against all 5-index deduplication and resolution gates."""
    data_dir = Path(data_dir)
    index_path = data_dir / "open_media" / SHARD_DIR_NAME / SHARD_MANIFEST_NAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing shard manifest: {index_path}")

    if baseline_state is not None:
        existing_pageids, existing_sha1s, existing_dhashes_u64 = baseline_state
    else:
        existing_pageids, existing_sha1s, existing_dhashes_u64 = load_existing_dedup_state(data_dir)

    records = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    seen_pids: set[int] = set()
    seen_sids: set[str] = set()
    seen_sha1: set[str] = set()
    seen_dh640: list[int] = []
    seen_dh224: list[int] = []
    min_cross_hamming = 64
    min_internal_hamming = 64
    scene_counts: Counter[str] = Counter()

    for idx, rec in enumerate(records):
        sid = str(rec["source_image_id"])
        pid = int(rec["commons_pageid"])
        sha1 = str(rec["sha1"])
        dh = int(str(rec["dhash_hex"]), 16)
        dh224_manifest = int(str(rec["dhash_224_hex"]), 16)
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
        disk_dh224 = _compute_crop224_dhash(bgr)
        assert disk_dh == dh, f"dHash mismatch on {sid}"
        assert disk_dh224 == dh224_manifest, f"224-dHash mismatch on {sid}"
        assert lic, f"Empty license on {sid}"

        assert sid not in seen_sids, f"Duplicate source_image_id {sid}"
        assert pid not in seen_pids, f"Duplicate internal commons_pageid {pid}"
        assert sha1 not in seen_sha1, f"Duplicate internal sha1 {sha1}"
        assert pid not in existing_pageids, f"commons_pageid {pid} collides with prior dataset!"
        assert sha1 not in existing_sha1s, f"sha1 {sha1} collides with prior dataset!"

        cross_dist_640 = _min_hamming_u64(disk_dh, existing_dhashes_u64)
        cross_dist_224 = _min_hamming_u64(disk_dh224, existing_dhashes_u64)
        cross_dist = min(cross_dist_640, cross_dist_224)
        if cross_dist < min_cross_hamming:
            min_cross_hamming = cross_dist
        assert cross_dist >= MIN_DHASH_HAMMING, (
            f"Cross-dataset dHash collision (dist={cross_dist}) on {sid} (row {idx})"
        )

        for prev_h in seen_dh640:
            dist = min(
                dhash_hamming_distance(disk_dh, prev_h),
                dhash_hamming_distance(disk_dh224, prev_h),
            )
            if dist < min_internal_hamming:
                min_internal_hamming = dist
            assert dist >= MIN_DHASH_HAMMING, (
                f"Internal shard dHash collision (dist={dist}) on {sid} (row {idx})"
            )
        for prev_h224 in seen_dh224:
            dist224 = min(
                dhash_hamming_distance(disk_dh, prev_h224),
                dhash_hamming_distance(disk_dh224, prev_h224),
            )
            if dist224 < min_internal_hamming:
                min_internal_hamming = dist224
            assert dist224 >= MIN_DHASH_HAMMING, (
                f"Internal shard 224-dHash collision (dist={dist224}) on {sid} (row {idx})"
            )

        seen_sids.add(sid)
        seen_pids.add(pid)
        seen_sha1.add(sha1)
        seen_dh640.append(disk_dh)
        seen_dh224.append(disk_dh224)
        scene_counts[sc] += 1

    # Remove any orphan JPEGs in images/ not referenced in shard_v22_coastal_index.jsonl
    referenced_names = {Path(str(r["image_rel_path"])).name for r in records}
    img_dir = data_dir / "open_media" / SHARD_DIR_NAME / "images"
    for f in img_dir.glob("*.jpg"):
        if f.name not in referenced_names:
            f.unlink(missing_ok=True)

    total = len(records)
    assert total >= MIN_TOTAL_SHARD_PHOTOS, (
        f"Expected >= {MIN_TOTAL_SHARD_PHOTOS} unique CC photos, got {total}"
    )
    for sc, floor_cnt in MIN_FLOOR_PER_SCENE.items():
        assert scene_counts[sc] >= floor_cnt, (
            f"Expected >= {floor_cnt} for scene '{sc}', got {scene_counts[sc]}"
        )

    summary = {
        "shard": SHARD_DIR_NAME,
        "manifest_path": str(index_path),
        "total_verified_unique_cc_photos": total,
        "by_scene_class": dict(sorted(scene_counts.items())),
        "min_cross_dataset_dhash_hamming": min_cross_hamming,
        "min_internal_dhash_hamming": min_internal_hamming,
    }
    LOGGER.info("Verified shard integrity: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Harvest v22 coastal/mountain/botanical Wikimedia Commons shard (>= 625 unique CC photos)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    baseline_state = load_existing_dedup_state(args.data_dir)
    if not args.verify_only:
        harvest_v22_shard_coastal(data_dir=args.data_dir, baseline_state=baseline_state)
    summary = verify_shard_v22_coastal(data_dir=args.data_dir, baseline_state=baseline_state)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
