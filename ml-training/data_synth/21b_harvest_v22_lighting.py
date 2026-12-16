"""Stage 1b v22 Shard Lighting Harvester: Challenging Real-World Lighting & Extreme Camera Angle Commons Photos.

Harvests and caches >= 650 (target ~718) brand-new, verified Creative Commons photographs (`640px`
thumbnails via Wikimedia Commons `generator=search`, `gsrnamespace=6`, `gsrlimit=50`, `iiurlwidth=640`,
polite `User-Agent`, max 3 download threads with jittered exponential backoff on 429/503) into:
  - `ml-training/data/open_media/v22_shard_lighting/images/v22_cc_<commons_pageid>.jpg`
  - `ml-training/data/open_media/v22_shard_lighting/shard_v22_lighting_index.jsonl`

Focuses on challenging real-world lighting AND extreme upward/downward camera angle surfaces across 10 scenes:
  1. `night_city` (~150+, target 164): wet neon street reflections, night food markets, warm string-light
     alleys, evening shopfront glow, lantern-lit bridges.
  2. `rooftop_skyline` & `railing_balcony` (~110+, target 62 + 58 = 120): direct golden-hour sunset
     backlight overlooks, twilight city skylines, silhouetted river railings.
  3. `street_walkway`, `open_plaza`, `crosswalk_intersection` (~150+, target 64 + 54 + 48 = 166):
     harsh midday sun & long pavement shadows, textured cobblestone/tile/brick ground surfaces
     (ideal for steep downward pitch `-65..-25 deg` shoe/shadow views).
  4. `park_foliage` & `garden_flowers` (~140+, target 82 + 74 = 156): looking up through sunlit tree
     canopies, cherry/peach/plum blossom branches against blue sky, bamboo canopy lookup
     (ideal for steep upward pitch `+20..+60 deg` sky-lookup views).
  5. `cafe_table` & `indoor_window` (~100+, target 58 + 54 = 112): moody warm tungsten indoor cafes,
     high-contrast window chiaroscuro sunbeams & shadow patterns.

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming distance
`< 8` rejected on both full 640px thumbnails and 224x224 crops) against ALL FIVE prior dataset tiers:
  1. `raw_index.jsonl` & `open_media/raw_index.jsonl` & `open_media/attribution.jsonl`
  2. `open_media/v18_scenic/v18_scenic_index.jsonl` & `open_media/v18_pinterest_scenic/v18_scenic_index.jsonl`
  3. `open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
  4. `open_media/v20_merged_1000plus_index.jsonl` (plus v20 shard indices)
  5. `open_media/v21_merged_1000plus_index.jsonl` (plus v21 shard & top-up indices and existing manifests)
and all previously accepted images within `v22_shard_lighting`.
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

LOGGER = ElapsedLogger("tigris.data_synth.v22_shard_lighting")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchHarvester/22.0 "
    "(https://github.com/loctandev/tigriscam; lighting-angles-v22b@tigriscam.local) "
    "python-requests/2.31"
)

SHARD_DIR_NAME = "v22_shard_lighting"
SHARD_MANIFEST_NAME = "shard_v22_lighting_index.jsonl"
SOURCE_DATASET_TAG = "v22_wikimedia_lighting_extreme_angles"

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MIN_DECODED_SIDE = 256
THUMB_WIDTH = 640
MAX_SAVED_SIDE = 640
MAX_FALLBACK_BYTES = 3_000_000
MAX_DOWNLOAD_WORKERS = 3
SHARD_JPEG_QUALITY = 92
MIN_DHASH_HAMMING = 8
MIN_TOTAL_SHARD_PHOTOS = 650

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Target counts per scene_class (sum = 718, comfortably above the >= 650 requirement)
TARGET_PER_SCENE: dict[str, int] = {
    "night_city": 164,
    "rooftop_skyline": 62,
    "railing_balcony": 58,
    "street_walkway": 64,
    "open_plaza": 54,
    "crosswalk_intersection": 48,
    "park_foliage": 82,
    "garden_flowers": 74,
    "cafe_table": 58,
    "indoor_window": 54,
}

# Minimum floor per scene and per brief thematic group for final verification
MIN_FLOOR_PER_SCENE: dict[str, int] = {
    "night_city": 145,
    "rooftop_skyline": 50,
    "railing_balcony": 46,
    "street_walkway": 50,
    "open_plaza": 42,
    "crosswalk_intersection": 38,
    "park_foliage": 66,
    "garden_flowers": 58,
    "cafe_table": 46,
    "indoor_window": 42,
}

MIN_GROUP_FLOORS: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("night_city", ("night_city",), 145),
    ("rooftop_and_railing", ("rooftop_skyline", "railing_balcony"), 105),
    ("ground_pavement_shadows", ("street_walkway", "open_plaza", "crosswalk_intersection"), 145),
    ("upward_canopy_blossoms", ("park_foliage", "garden_flowers"), 135),
    ("moody_tungsten_chiaroscuro", ("cafe_table", "indoor_window"), 95),
)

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
    ".svg",
    ".pdf",
    ".gif",
    ".tif",
    ".xcf",
)

NIGHT_FESTIVE_OVERLAP_SUBSTRINGS: tuple[str, ...] = (
    "christmas tree",
    "xmas tree",
    "nativity",
    "santa claus",
    "kumquat",
    "ao dai",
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

GROUND_BAD_SUBSTRINGS: tuple[str, ...] = (
    "roadkill",
    "pothole repair",
    "asphalt machine",
    "steamroller",
    "excavator",
    "sewer",
    "manhole diagram",
    "indoor carpet",
    "bedroom",
    "kitchen",
)

CANOPY_FLOWER_BAD_SUBSTRINGS: tuple[str, ...] = (
    "pressed flower",
    "dried specimen",
    "seed packet",
    "pollen grain",
    "caterpillar",
    "fungus",
    "bark disease",
    "chainsaw",
    "lumberjack",
    "logging truck",
    "bedroom",
    "kitchen",
)

CAFE_WINDOW_BAD_SUBSTRINGS: tuple[str, ...] = (
    "construction",
    "broken glass",
    "vandalism",
    "abandoned ruin",
    "hospital",
    "prison",
    "jail",
    "cockpit",
    "train window",
    "bus window",
)

# Lighting-specific & extreme-camera-angle Wikimedia Commons photographic query banks
V22_LIGHTING_QUERIES: dict[str, tuple[str, ...]] = {
    "night_city": (
        "wet asphalt neon night",
        "puddle reflection neon street",
        "rainy alley neon lights",
        "wet pavement city lights night",
        "Osaka Dotonbori night neon",
        "Kabukicho neon street night",
        "Omoide Yokocho lantern alley",
        "Shimbashi izakaya alley night",
        "Golden Gai alley night",
        "Pontocho alley lanterns night",
        "Mong Kok neon signs night",
        "Temple Street night market Hong Kong",
        "Hong Kong neon street night",
        "Myeongdong night market street",
        "Euljiro neon alley Seoul",
        "Hongdae night street lights",
        "Raohe Street Night Market",
        "Shilin Night Market stalls",
        "Ningxia Night Market Taipei",
        "Liuhe Night Market Kaohsiung",
        "Keelung Miaokou Night Market lanterns",
        "Jiufen lantern steps evening",
        "Jalan Alor night food street",
        "Yaowarat night food stalls",
        "Bangkok Chinatown neon night",
        "Chiang Mai night bazaar stalls",
        "Ta Hien street night Hanoi",
        "Bui Vien street night lights",
        "Phu Quoc night market stalls",
        "string lights alley evening",
        "fairy lights pedestrian alley night",
        "bistro lights courtyard evening",
        "warm shopfront window night",
        "bakery window glow evening",
        "cafe storefront warm light night",
        "restaurant window evening street glow",
        "Kurashiki canal evening lights",
        "Fenghuang riverside night lights",
        "Qinhuai River lanterns night",
        "Suzhou Shantang night lanterns",
        "Love River bridge night lights",
        "Banpo Bridge night lights",
        "Helix Bridge Singapore night",
        "Clarke Quay river lights night",
        "Gion Shirakawa night lanterns",
        "Nakasu river neon night Fukuoka",
        "rain reflections street lamps night",
        "lantern bridge night reflections",
    ),
    "rooftop_skyline": (
        "city skyline sunset",
        "skyline golden hour",
        "twilight city skyline",
        "sunset city overlook",
        "rooftop sunset view",
        "city panorama dusk",
        "skyline dusk lights",
        "observation deck sunset",
        "backlit city skyline",
        "urban skyline sunset",
        "Tokyo skyline sunset",
        "Hong Kong skyline sunset",
        "Seoul skyline sunset",
        "Taipei skyline sunset",
        "Singapore skyline sunset",
        "Bangkok skyline sunset",
        "New York skyline sunset",
        "San Francisco skyline sunset",
        "Paris skyline sunset",
        "Florence sunset overlook",
        "Barcelona sunset view",
        "London skyline sunset",
        "Chicago skyline sunset",
        "Sydney skyline sunset",
        "Shanghai skyline dusk",
        "Osaka skyline dusk",
        "Yokohama skyline twilight",
        "rooftop terrace dusk",
        "skyline silhouette sunset",
        "golden hour city view",
        "twilight urban horizon",
        "cityscape sunset glow",
    ),
    "railing_balcony": (
        "river railing sunset",
        "bridge railing sunset",
        "bridge railing dusk",
        "waterfront railing sunset",
        "promenade railing sunset",
        "harbor railing sunset",
        "boardwalk railing sunset",
        "terrace railing sunset",
        "balcony railing sunset",
        "iron railing river",
        "stone balustrade sunset",
        "riverwalk railing evening",
        "esplanade railing twilight",
        "footbridge railing dusk",
        "wooden railing sunset",
        "overlook railing sunset",
        "pier railing twilight",
        "deck railing golden hour",
        "embankment iron railing",
        "canal bridge railing",
        "riverfront balustrade dusk",
        "terrace balustrade view",
        "balcony golden hour",
        "quay stone parapet",
        "bridge parapet sunset",
        "promenade iron railing",
        "harbor boardwalk railing",
        "lakefront railing sunset",
        "seawall railing dusk",
        "scenic overlook railing",
    ),
    "street_walkway": (
        "cobblestone street sunlight",
        "cobblestone street shadow",
        "cobblestone alley sun",
        "cobblestone pavement texture",
        "paving stones sidewalk",
        "Portuguese pavement calcada",
        "brick sidewalk sunlight",
        "brick walkway pavement",
        "granite cobblestone lane",
        "long shadows sidewalk",
        "street long shadows",
        "sunlit cobblestone lane",
        "old stone street paving",
        "mosaic tile sidewalk",
        "red brick footpath",
        "sandstone walkway paving",
        "slate stone walkway",
        "pebble mosaic pathway",
        "tactile paving sidewalk",
        "stone paved alley",
        "brick pedestrian lane",
        "patterned tile promenade",
        "interlocking brick pavers",
        "tree shadow sidewalk",
        "cobblestone road surface",
        "basalt cobblestone street",
        "stone slabs footpath",
        "terracotta brick walkway",
        "sunlit pedestrian alley",
        "sidewalk afternoon shadows",
    ),
    "open_plaza": (
        "cobblestone town square",
        "stone paved plaza",
        "mosaic tile plaza",
        "granite paving square",
        "tiled courtyard sun",
        "stone courtyard shadows",
        "courtyard paving stones",
        "brick paved square",
        "Lisbon wave pavement",
        "Senado Square tiles",
        "piazza stone pavement",
        "terracotta tile courtyard",
        "marble cathedral plaza",
        "travertine stone plaza",
        "plaza long shadows",
        "forecourt stone tiles",
        "civic plaza pavement",
        "market square cobblestones",
        "courtyard cobblestone floor",
        "esplanade stone tiles",
        "sunlit piazza pavement",
        "square afternoon shadows",
        "monument plaza paving",
        "old town cobblestone square",
        "mosaic courtyard floor",
        "cloister courtyard tiles",
        "public square sandstone",
        "pedestrian plaza tiles",
    ),
    "crosswalk_intersection": (
        "zebra crossing shadow",
        "zebra crossing sunlight",
        "crosswalk long shadows",
        "crosswalk pedestrian shadow",
        "painted crosswalk asphalt",
        "cobblestone zebra crossing",
        "brick crosswalk street",
        "Shibuya crossing sunlight",
        "scramble crosswalk street",
        "diagonal crosswalk intersection",
        "yellow zebra crossing",
        "brick pedestrian crossing",
        "street intersection shadows",
        "sunlit white crosswalk",
        "intersection road markings",
        "pedestrian crossing tiles",
        "tram tracks crosswalk",
        "boulevard sunlit crosswalk",
        "urban crosswalk shadow",
        "street corner crosswalk",
        "crosswalk stripes asphalt",
        "avenue zebra crossing",
        "pedestrian crossing pavers",
        "downtown crosswalk sun",
        "city crosswalk stripes",
        "intersection zebra stripes",
        "paved street crosswalk",
        "morning shadow crosswalk",
    ),
    "park_foliage": (
        "tree canopy sunlight",
        "tree canopy blue sky",
        "sunlight through leaves",
        "forest canopy sky",
        "looking up trees sky",
        "bamboo grove sky",
        "tall bamboo sunlight",
        "ginkgo leaves blue sky",
        "redwood canopy sky",
        "sequoia trees looking up",
        "birch canopy blue sky",
        "beech canopy sunlight",
        "oak branches sunlight",
        "banyan tree sunlight",
        "palm trees blue sky",
        "coconut palms sky",
        "pine trees blue sky",
        "sunbeams green leaves",
        "dappled light tree canopy",
        "plane tree green leaves",
        "autumn leaves blue sky",
        "willow branches sky",
        "eucalyptus tree sky",
        "rainforest canopy sunlight",
        "tree crown blue sky",
        "sunlit leaves overhead",
        "tall pines looking up",
        "bamboo stalks sunlight",
        "cypress trees blue sky",
        "linden branches sunlight",
        "elm canopy summer",
        "tropical canopy sun",
    ),
    "garden_flowers": (
        "cherry blossom blue sky",
        "sakura branches sky",
        "cherry blossoms sunlight",
        "peach blossom sky",
        "pink peach blossoms",
        "plum blossom blue sky",
        "ume blossoms sky",
        "apricot blossom branches",
        "magnolia blossoms sky",
        "pink magnolia tree",
        "jacaranda tree sky",
        "purple wisteria trellis",
        "wisteria pergola flowers",
        "bougainvillea blue sky",
        "bougainvillea pergola",
        "apple blossom branches",
        "pear blossom tree",
        "almond blossom sky",
        "dogwood blossoms sky",
        "pink trumpet tree flowers",
        "royal poinciana blossoms",
        "golden shower blossoms",
        "cherry blossom canopy",
        "weeping cherry blossoms",
        "crabapple blossom tree",
        "sakura canopy spring",
        "flowering branches sky",
        "red kapok blossoms",
        "frangipani branches sky",
        "mimosa blossoms sky",
    ),
    "cafe_table": (
        "cafe warm lighting",
        "coffee shop pendant lamps",
        "espresso bar counter",
        "Japanese kissaten interior",
        "kissaten coffee table",
        "candlelit bistro table",
        "coffee bar wooden counter",
        "wooden cafe interior lamps",
        "coffeehouse warm interior",
        "vintage cafe booth",
        "coffee roastery interior",
        "cafe counter lamps",
        "brick cafe interior",
        "teahouse lantern interior",
        "evening bistro tables",
        "espresso machine bar",
        "coffee cup wooden lamp",
        "specialty coffee interior",
        "historic coffeehouse tables",
        "lounge cafe table lamp",
        "bakery cafe warm light",
        "bistro interior evening",
        "wooden tea room interior",
        "cafe booth lighting",
        "coffee bar stools interior",
        "dark wood cafe table",
        "cozy coffee shop table",
        "pendant light bistro table",
    ),
    "indoor_window": (
        "window sunlight room",
        "sunbeam through window",
        "window light shadow room",
        "morning light window room",
        "window shadow floor",
        "sunlight cafe window",
        "arched window sunlight",
        "stained glass sunbeam",
        "window blinds shadow",
        "sheer curtain window light",
        "wooden window sunlight",
        "skylight sunbeam interior",
        "loft window sunlight",
        "library window sunlight",
        "shoji window light room",
        "veranda window sunlight",
        "sunlit window sill",
        "corridor window sunlight",
        "stone window sunlight",
        "cafe window golden hour",
        "sunbeams interior window",
        "dramatic window light",
        "casement window sunlight",
        "backlit window interior",
        "window light wooden table",
        "afternoon sun window room",
        "morning sunbeams floor",
        "alcove window light",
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
    if cropped.shape[0] == 224 and cropped.shape[1] == 224:
        return compute_dhash_bgr(cropped)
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
    max_backoff_sec: float = 18.0,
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
                    wait_s = float(retry_after) + random.uniform(0.20, 0.75)
                else:
                    wait_s = 1.15 * (2**attempt) + random.uniform(0.15, 0.65)
                time.sleep(min(wait_s, max_backoff_sec))
                continue
            return None
        except requests.RequestException:
            time.sleep(min(1.10 * (2**attempt) + random.uniform(0.10, 0.55), max_backoff_sec))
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
    if not any(tok in clean_short.lower() for tok in ("cc", "creative commons", "public domain")):
        clean_short = f"CC ({clean_short})"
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
    if scene_class in {"rooftop_skyline", "railing_balcony"} and any(
        sub in low for sub in ROOFTOP_RAILING_BAD_SUBSTRINGS
    ):
        return False
    if scene_class in {"street_walkway", "open_plaza", "crosswalk_intersection"} and any(
        sub in low for sub in GROUND_BAD_SUBSTRINGS
    ):
        return False
    if scene_class in {"park_foliage", "garden_flowers"} and any(
        sub in low for sub in CANOPY_FLOWER_BAD_SUBSTRINGS
    ):
        return False
    if scene_class in {"cafe_table", "indoor_window"} and any(
        sub in low for sub in CAFE_WINDOW_BAD_SUBSTRINGS
    ):
        return False
    return True


def _passes_v22_lighting_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Verify real-world lighting dynamic range (neon night, sunset backlight, harsh shadows, chiaroscuro)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    luma = compute_mean_luma(bgr)
    mean_sat = float(sat.mean())

    # Reject completely blank pitch-black frames while permitting moody chiaroscuro & night neon
    black_frac = float(np.mean(np.all(bgr <= 5, axis=2)))
    max_black_frac = 0.72 if scene_class in {"night_city", "cafe_table", "indoor_window"} else 0.48
    if black_frac > max_black_frac:
        return False

    if scene_class == "night_city":
        p98 = float(np.percentile(val, 98))
        top_luma = float(val[: max(1, bgr.shape[0] // 3), :].mean())
        return 0.048 <= luma <= 0.60 and top_luma <= 0.72 and p98 >= 0.44 and mean_sat >= 0.052

    if scene_class in {"rooftop_skyline", "railing_balcony"}:
        p96 = float(np.percentile(val, 96))
        return 0.075 <= luma <= 0.91 and p96 >= 0.40 and mean_sat >= 0.042

    if scene_class in {"cafe_table", "indoor_window"}:
        # Allow moody warm tungsten & high-contrast chiaroscuro window beams
        p95 = float(np.percentile(val, 95))
        return 0.075 <= luma <= 0.90 and p95 >= 0.38 and mean_sat >= 0.036

    if scene_class in {"street_walkway", "open_plaza", "crosswalk_intersection"}:
        # Cobblestone, granite tiles, and sunlit asphalt shadows can have lower stone saturation
        p95 = float(np.percentile(val, 95))
        return 0.13 <= luma <= 0.91 and p95 >= 0.38 and mean_sat >= 0.024

    if scene_class in {"park_foliage", "garden_flowers"}:
        p95 = float(np.percentile(val, 95))
        return 0.12 <= luma <= 0.92 and p95 >= 0.42 and mean_sat >= 0.048

    return 0.13 <= luma <= 0.91 and mean_sat >= 0.040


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
    if not (0.42 <= aspect <= 2.40):
        return None
    if float(np.std(rgb)) < 18.0:
        return None
    # Reject white-background cutouts / diagrams
    if float(np.mean(np.all(rgb >= 246, axis=2))) > 0.18:
        return None

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Preserve native Wikimedia 640px JPEG bytes directly when already valid JPEG <= MAX_SAVED_SIDE
    is_native_jpeg = len(raw_bytes) >= 3 and raw_bytes[:3] == b"\xff\xd8\xff"
    if is_native_jpeg and max(h, w) <= MAX_SAVED_SIDE and min(h, w) >= MIN_DECODED_SIDE:
        cv_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if cv_bgr is None or min(cv_bgr.shape[:2]) < MIN_DECODED_SIDE:
            return None
        if not _passes_v22_lighting_optical_gate(cv_bgr, scene_class):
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
    if not _passes_v22_lighting_optical_gate(bgr, scene_class):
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

    # Also include any top-up images cached under open_media/v20_topup or open_media/v21_topup
    for topup_sub in ("v20_topup/images", "v21_topup/images"):
        tdir = data_dir / "open_media" / topup_sub
        if tdir.is_dir():
            for p in tdir.glob("*.jpg"):
                m = re.search(r"(\d{5,12})$", p.stem)
                if m:
                    seen_pageids.add(int(m.group(1)))
                if p not in seen_paths:
                    seen_paths.add(p)
                    image_paths_to_hash.append(p)

    # Read-only scan of existing manifests to ensure zero cross-split dHash / pageid / sha1 overlap
    manifests_dir = data_dir / "manifests"
    for mname in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
        "test_v21_1000plus_holdout.jsonl",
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
                m = re.search(r"(?:cc_|commons:|_)(\d{5,12})$", sid)
                if m:
                    seen_pageids.add(int(m.group(1)))
            dh_str = str(rec.get("dhash_hex", "")).strip().lower().removeprefix("0x")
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
        "Loaded existing dedup fingerprints across all 5 prior tiers (raw + v18 + v19 + v20 + v21 + manifests): "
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
            time.sleep(min(1.6 * (2**attempt) + random.uniform(0.20, 0.75), 18.0))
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
                "query": query,
                "license": lic_short,
                "license_url": lic_url,
                "artist": artist,
                "download_url": str(dl_url),
            }
        )
    return cands, next_offset


def harvest_v22_shard_lighting(
    data_dir: Path = DEFAULT_DATA_DIR,
    target_per_scene: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Harvest & verify >= 650 (target ~718) unique Creative Commons 640px photos for v22 lighting shard."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    targets = dict(target_per_scene or TARGET_PER_SCENE)

    shard_dir = data_dir / "open_media" / SHARD_DIR_NAME
    img_dir = shard_dir / "images"
    index_path = shard_dir / SHARD_MANIFEST_NAME
    img_dir.mkdir(parents=True, exist_ok=True)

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
    api_limiter = PoliteRateLimiter(min_interval_sec=0.28)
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
            max_retries=3,
            timeout=14.0,
            max_backoff_sec=8.0,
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

        queries = V22_LIGHTING_QUERIES[scene_class]
        queried_candidate_pids: set[int] = set()
        exhausted_queries: set[str] = set()

        # Pass 0: gsroffset=0 across all queries; Passes 1..3: deeper pages only for queries with more results
        for page_pass in (0, 1, 2, 3):
            if kept_by_scene[scene_class] >= target_cnt:
                break
            offset = page_pass * 50

            for q in queries:
                if kept_by_scene[scene_class] >= target_cnt:
                    break
                if q in exhausted_queries:
                    continue

                batch_cands, next_offset = _search_commons_query(
                    session=api_session,
                    limiter=api_limiter,
                    scene_class=scene_class,
                    query=q,
                    gsroffset=offset,
                    seen_pageids=seen_pageids | queried_candidate_pids,
                )
                if next_offset is None:
                    exhausted_queries.add(q)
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
                submit_cands = fresh_cands[: max(10, int(still_need * 2.0))]

                prev_kept = kept_by_scene[scene_class]
                pool = ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS)
                try:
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
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)

                if kept_by_scene[scene_class] > prev_kept:
                    _flush_manifest()
                if (
                    kept_by_scene[scene_class] // 20 > prev_kept // 20
                    or kept_by_scene[scene_class] >= target_cnt
                ):
                    LOGGER.info(
                        "Progress [%s]: %d/%d accepted (total shard=%d)",
                        scene_class,
                        kept_by_scene[scene_class],
                        target_cnt,
                        len(accepted_records),
                    )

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


def verify_shard_v22_lighting(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Audit `shard_v22_lighting_index.jsonl` on disk against all 5-tier deduplication and decode gates."""
    data_dir = Path(data_dir)
    index_path = data_dir / "open_media" / SHARD_DIR_NAME / SHARD_MANIFEST_NAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing shard manifest: {index_path}")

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

    # Remove any orphan JPEGs in images/ not referenced in shard_v22_lighting_index.jsonl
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
    group_totals: dict[str, int] = {}
    for group_name, group_scenes, group_floor in MIN_GROUP_FLOORS:
        grp_sum = sum(scene_counts[s] for s in group_scenes)
        group_totals[group_name] = grp_sum
        assert grp_sum >= group_floor, (
            f"Expected >= {group_floor} for group '{group_name}' ({group_scenes}), got {grp_sum}"
        )

    summary = {
        "shard": SHARD_DIR_NAME,
        "manifest_path": str(index_path),
        "total_verified_unique_cc_photos": total,
        "by_scene_class": dict(sorted(scene_counts.items())),
        "by_lighting_angle_group": group_totals,
        "min_cross_dataset_dhash_hamming": min_cross_hamming,
        "min_internal_dhash_hamming": min_internal_hamming,
    }
    LOGGER.info("Verified shard integrity: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Harvest v22 lighting & extreme-angle shard (10 Wikimedia Commons classes)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if not args.verify_only:
        harvest_v22_shard_lighting(data_dir=args.data_dir)
    summary = verify_shard_v22_lighting(data_dir=args.data_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
