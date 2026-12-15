"""Stage 1a v21 Shard A Harvester: Prop-Interaction, Indoor Check-In & Architectural Commons Photos.

Harvests and caches ~620 (strictly >= 560) brand-new unique Creative Commons / Public Domain 640px
photographs from Wikimedia Commons (`iiurlwidth=640`, `generator=search`, `gsrnamespace=6`,
`gsrlimit=50`, polite `User-Agent`, max 3 download threads with exponential backoff on 429/503 and
MediaWiki CirrusSearch busy errors) into `ml-training/data/open_media/v21_shard_a/`:
  - `images/v21_cc_<commons_pageid>.jpg` (`min(width, height) >= 256`, `max(width, height) <= 640`)
  - `shard_v21_a_index.jsonl`

Covers all 11 prop-interaction, indoor, and architectural scene classes (~50-64 photos each):
  1. `cafe_table` (~64): rattan patio chairs, espresso terraces, wooden tea chairs, sidewalk coffee tables, pastry bistro tables.
  2. `indoor_window` (~60): sunlit bay windows, cafe window seats, heritage wooden window shutters, conservatory glass windows.
  3. `mirror_elevator_indoor` (~60): boutique dressing mirrors, hotel lobby mirrors, elevator metallic doors/interiors, hallway full-length mirrors.
  4. `bookstore_workspace` (~56): library wooden reading desks, laptop study tables, bookshop aisles, art/stationery desks.
  5. `doorway_shopfront` (~60): colonial timber doorways, florist/bakery shopfronts, Japanese/Vietnamese shophouse entrances, arched doors.
  6. `vehicle_motorbike_side` (~60): vintage Vespas, Honda Super Cubs, parked motorcycles on Asian streets, classic sedans by curb, bicycles with front baskets.
  7. `tree_pole_pillar` (~56): banyan/plane tree trunks on sidewalks, arcade columns, vintage cast-iron streetlamps, utility poles.
  8. `stairs_steps` (~56): stone temple steps, museum outdoor staircases, terraced steps, porch steps.
  9. `ledge_bench` (~50): wrought-iron park benches, stone seawall ledges, courtyard benches.
  10. `corridor_arch` (~50): brick colonnades, cloister arches, covered verandas, temple corridors.
  11. `wall_facade` (~50): yellow heritage walls, textured brick/ivy walls, minimalist architectural facades.

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming
distance `< 8` rejected on both 640px thumbnails and 224x224 crops) against ALL prior indices:
  - `ml-training/data/raw_index.jsonl` & `ml-training/data/open_media/raw_index.jsonl`
  - `ml-training/data/open_media/v18_scenic/v18_scenic_index.jsonl` & `v18_pinterest_scenic/v18_scenic_index.jsonl`
  - `ml-training/data/open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
  - `ml-training/data/open_media/v20_merged_1000plus_index.jsonl` (plus v20 shards & existing manifests)
  - all previously accepted images within `v21_shard_a`.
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
    format_dhash_hex,
)
from models.tigris_director_net import SCENE_CLASSES

_vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

LOGGER = ElapsedLogger("tigris.data_synth.v21_shard_a")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchHarvester/21.0 "
    "(https://github.com/loctandev/tigriscam; props-indoor-urban-v21a@tigriscam.local) "
    "python-requests"
)

MAX_DOWNLOAD_THREADS = 3
THUMB_TARGET_MAX_SIDE = 640
MIN_DECODED_SIDE = 256
JPEG_SAVE_QUALITY = 92
MAX_FALLBACK_ORIGINAL_BYTES = 3_500_000
MIN_DHASH_HAMMING = 8
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

SHARD_REL_DIR = "open_media/v21_shard_a"
SHARD_INDEX_FILENAME = "shard_v21_a_index.jsonl"
SOURCE_DATASET_TAG = "v21_wikimedia_shard_a"

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Targets across the 11 prop-interaction & architectural scenes (total = 622, comfortably >= 560)
V21_SHARD_A_TARGETS: dict[str, int] = {
    "cafe_table": 64,
    "indoor_window": 60,
    "mirror_elevator_indoor": 60,
    "bookstore_workspace": 56,
    "doorway_shopfront": 60,
    "vehicle_motorbike_side": 60,
    "tree_pole_pillar": 56,
    "stairs_steps": 56,
    "ledge_bench": 50,
    "corridor_arch": 50,
    "wall_facade": 50,
}

# Fresh Wikimedia Commons photographic search queries tailored to v21 prop-interaction & indoor/urban scenes
V21_SHARD_A_QUERIES: dict[str, tuple[str, ...]] = {
    "cafe_table": (
        "rattan cafe chairs table",
        "bistro terrace tables chairs",
        "sidewalk cafe tables Paris",
        "espresso cup cafe table",
        "pastry croissant coffee table",
        "wicker patio chairs cafe",
        "Parisian bistro chairs sidewalk",
        "outdoor coffee tables chairs",
        "teahouse wooden table chairs",
        "matcha cafe wooden table",
        "specialty coffee shop tables",
        "brunch cafe wooden table",
        "bakery patio tables chairs",
        "sidewalk coffee shop chairs",
        "Mediterranean cafe terrace tables",
        "Italian espresso bar terrace",
        "courtyard tea table chairs",
        "Vienna coffeehouse tables chairs",
        "Tokyo kissaten coffee table",
        "Seoul cafe interior tables",
        "Taipei coffee shop wooden table",
        "Saigon sidewalk coffee chairs",
        "cappuccino pastry bistro table",
        "wooden chairs coffee table indoor",
        "coffee terrace rattan chairs",
        "alfresco cafe tables chairs",
        "sidewalk cafe tables",
        "bistro table chairs",
        "coffee shop terrace",
        "street cafe chairs",
        "cafe patio tables",
        "coffeehouse tables chairs",
        "tea house wooden table",
        "latte cup wooden table",
        "cappuccino cafe table",
        "croissant coffee cup table",
        "outdoor bistro chairs",
        "terrace cafe chairs",
        "sidewalk coffee shop",
        "cafe tables Italy",
        "cafe tables Vienna",
        "cafe tables Japan",
        "cafe tables Amsterdam",
        "courtyard coffee tables",
    ),
    "indoor_window": (
        "bay window seat room",
        "window seat cushions interior",
        "wooden window shutters interior",
        "conservatory glass windows plants",
        "sunroom glass windows chairs",
        "cafe window counter stools",
        "french window interior daylight",
        "arched window room sunlight",
        "sash window interior room",
        "casement window interior light",
        "colonial wooden shutters window room",
        "greenhouse conservatory interior seating",
        "living room bay window daylight",
        "attic window sunlight room",
        "library window alcove seat",
        "shoji window tatami room",
        "wooden lattice window tea room",
        "restaurant window booth seating",
        "sunlit window curtains armchair",
        "veranda glass windows interior",
        "louvre window shutters room",
        "heritage window interior wood",
        "large glass window lounge interior",
        "window bench cushions sunlight",
        "bedroom window shutters morning light",
    ),
    "mirror_elevator_indoor": (
        "elevator stainless steel doors",
        "lift doors lobby interior",
        "elevator buttons cabin interior",
        "glass elevator interior modern",
        "brass elevator doors historic",
        "hotel lobby mirror console",
        "boutique fitting room mirror",
        "dressing room mirror lights",
        "full length mirror bedroom",
        "hallway mirror interior",
        "vanity mirror dressing table",
        "ornate wall mirror room interior",
        "gilded mirror salon interior",
        "ballet studio mirror barre",
        "dance rehearsal room mirror",
        "barbershop mirrors chairs",
        "beauty salon mirrors chairs",
        "department store mirror fitting",
        "elevator vestibule doors",
        "lift cabin mirror interior",
        "mirrored wall lobby interior",
        "entryway mirror console table",
        "antique standing mirror room",
        "modern lift interior panels",
        "corridor elevator doors hotel",
        "elevator hall stainless doors",
    ),
    "bookstore_workspace": (
        "bookshop shelves interior",
        "bookstore aisle bookshelves",
        "laptop wooden desk coffee",
        "study desk lamp books",
        "stationery shop interior shelves",
        "art studio wooden table brushes",
        "library reading desk lamp",
        "antiquarian bookshop interior",
        "used bookstore wooden shelves",
        "architectural studio drafting desk",
        "writing desk chair bookshelf",
        "college library study tables",
        "historic library reading room",
        "wooden office desk laptop window",
        "comic bookshop shelves interior",
        "magazine rack bookstore interior",
        "bookstore display tables books",
        "reading room wooden chairs tables",
        "atelier worktable art supplies",
        "study room desk bookshelves",
        "Tokyo bookshop interior",
        "London bookshop interior shelves",
        "library carrel study desk",
        "stationery desk notebook pen",
        "independent bookshop tables shelves",
    ),
    "doorway_shopfront": (
        "bakery storefront entrance",
        "florist shopfront flowers",
        "patisserie storefront Paris",
        "Japanese noren shop entrance",
        "Kyoto machiya wooden entrance",
        "Vietnamese shophouse entrance",
        "Penang shophouse wooden door",
        "Singapore shophouse doorway",
        "arched wooden door stone",
        "colonial timber doorway",
        "carved wooden doorway entrance",
        "vintage boutique shopfront",
        "bookshop storefront window door",
        "bistro shopfront entrance",
        "gelateria shopfront entrance",
        "tea shop storefront entrance",
        "antique shop storefront door",
        "Mediterranean blue wooden door",
        "arched doorway courtyard",
        "Georgian wooden front door",
        "grocery shopfront entrance",
        "tailor shopfront entrance",
        "izakaya noren doorway daytime",
        "heritage timber door facade",
        "confectionery shopfront window door",
    ),
    "vehicle_motorbike_side": (
        "Honda Super Cub parked",
        "Honda Cub street Vietnam",
        "Honda Cub parked Japan",
        "vintage Vespa scooter street",
        "Lambretta scooter parked",
        "bicycle front basket parked",
        "city bicycle basket wall",
        "Dutch bicycle parked street",
        "motorcycles parked street Hanoi",
        "scooters parked curb Saigon",
        "motorbike parked shophouse",
        "classic sedan parked curb",
        "vintage Mercedes parked street",
        "classic Volkswagen parked street",
        "vintage Fiat parked street",
        "retro coupe parked city",
        "parked motorcycle brick wall",
        "moped parked sidewalk cafe",
        "bicycle leaning wall street",
        "scooter parked alley Bangkok",
        "motorbikes parked Penang street",
        "classic Peugeot parked street",
        "bicycle parked shopfront basket",
        "vintage motorcycle parked sidewalk",
        "Yamaha scooter parked street Asia",
    ),
    "tree_pole_pillar": (
        "banyan tree trunk roots sidewalk",
        "plane tree trunk city sidewalk",
        "London plane trees avenue sidewalk",
        "arcade columns covered sidewalk",
        "cast iron streetlamp sidewalk",
        "vintage lamppost cobblestone",
        "ornate street lamp post",
        "utility pole residential street Japan",
        "wooden utility pole street",
        "stone pillar portico walkway",
        "brick pillars covered walkway",
        "shophouse five foot way pillars",
        "Doric columns portico building",
        "courtyard stone columns corridor",
        "old tree trunk sidewalk curb",
        "boulevard tree trunks sidewalk",
        "Victorian lamppost street",
        "Parisian street lamp post",
        "temple stone pillar courtyard",
        "concrete column arcade walkway",
        "iron columns covered market",
        "telegraph pole town street",
        "camphor tree trunk park path",
        "colonnade pillars plaza",
        "sycamore tree trunk sidewalk",
    ),
    "stairs_steps": (
        "stone temple steps Japan",
        "shrine stone steps torii",
        "museum outdoor staircase",
        "front porch wooden steps",
        "brownstone stoop steps",
        "terraced stone steps hillside",
        "monastery stone steps",
        "grand stone staircase exterior",
        "cobblestone stairway old town",
        "pagoda stone steps Vietnam",
        "library entrance stone steps",
        "palace outdoor stone staircase",
        "garden terrace steps stone",
        "Mediterranean alley stone steps",
        "church entrance stone steps",
        "spiral outdoor staircase architecture",
        "concrete steps urban park",
        "wooden deck steps garden",
        "veranda steps wooden house",
        "stone steps balustrade courtyard",
        "city hillside stairway",
        "university building entrance steps",
        "brick stoop steps doorway",
        "ancient stone steps courtyard",
        "outdoor marble steps building",
    ),
    "ledge_bench": (
        "wrought iron park bench",
        "cast iron garden bench",
        "stone seawall ledge promenade",
        "harbor stone seawall walkway",
        "courtyard bench stone wall",
        "cloister stone bench",
        "riverfront promenade bench",
        "esplanade bench water view",
        "wooden garden bench trees",
        "concrete plaza bench modern",
        "tiled bench park courtyard",
        "pergola wooden bench garden",
        "memorial bench park lawn",
        "stone parapet wall ledge",
        "embankment stone ledge bench",
        "campus courtyard wooden bench",
        "botanical garden wrought iron bench",
        "alleyway wooden bench plants",
        "churchyard wooden bench",
        "museum courtyard bench",
        "park bench shaded avenue",
        "terrace stone seating ledge",
        "seaside promenade bench stone",
    ),
    "corridor_arch": (
        "brick colonnade corridor",
        "abbey cloister arches",
        "monastery cloister walkway",
        "covered veranda wooden pillars",
        "colonial veranda corridor",
        "Japanese engawa wooden veranda",
        "temple covered corridor pillars",
        "Bologna portico arcade arches",
        "vaulted stone corridor arches",
        "Moorish courtyard arches corridor",
        "palace arcade colonnade",
        "shophouse covered five foot way",
        "university quadrangle cloister arches",
        "cathedral cloister vaulted walkway",
        "courtyard brick arches walkway",
        "wooden gallery corridor temple",
        "Chinese garden covered corridor",
        "pagoda corridor pillars",
        "roman archway stone passage",
        "terracotta arches veranda",
        "whitewashed arches corridor",
        "covered walkway arches garden",
        "brick vaulted arcade walkway",
    ),
    "wall_facade": (
        "yellow colonial wall Vietnam",
        "Hoi An ancient yellow wall",
        "ochre stucco wall shutters",
        "ivy covered brick wall",
        "red brick wall ivy window",
        "minimalist concrete facade architecture",
        "modernist architectural facade wall",
        "limestone building facade windows",
        "Peranakan shophouse colorful facade",
        "azulejo tiled wall facade Portugal",
        "exposed brick facade loft windows",
        "whitewashed stucco wall bougainvillea",
        "stone masonry facade historic",
        "terracotta plaster wall shutters",
        "pastel facade wooden shutters",
        "climbing vines stone wall",
        "courtyard plastered wall plants",
        "timber framed facade wall",
        "minimalist white facade geometry",
        "sandstone facade carved windows",
        "weathered brick wall alley",
        "colonial facade shuttered windows",
        "textured brick facade street",
    ),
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
    "scanned book",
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
    "grave",
    "gravestone",
    "cemetery",
    "tombstone",
    "funeral",
    "hospital",
    "operating room",
    "military",
    "soldier",
    "weapon",
    "war ",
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
    "toilet",
    "urinal",
    "latrine",
    "aerial view",
    "satellite",
    "drone view",
    "panorama",
    ".svg",
    ".pdf",
    ".djvu",
    ".gif",
    ".tif",
    ".xcf",
    # Keep orthogonal from sibling harvester-v21-b outdoor/festive/beach/night/mountain shard
    "christmas tree",
    "christmas market",
    "lunar new year",
    "tet flower",
    "sandy beach",
    "rice terrace",
    "zebra crossing",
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
    """Polite HTTP GET with exponential backoff + jitter on 429/503/5xx and CirrusSearch busy errors."""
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

    if any(
        bad in combined
        for bad in (
            "by-nc",
            "by-nd",
            "nc-sa",
            "nc-nd",
            "noncommercial",
            "non-commercial",
            "no derivatives",
            "fair use",
            "all rights reserved",
            "non-free",
        )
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


def is_clean_props_indoor_urban_metadata(title: str, categories: list[str], scene_class: str) -> bool:
    """Filter out maps, scans, diagrams, macro specimens, portraits, and off-topic files."""
    blob = f"{title} " + " ".join(categories)
    if scene_class == "mirror_elevator_indoor":
        scrubbed_blob = re.sub(r"\bbathroom\b", "interior", blob, flags=re.IGNORECASE)
        if not is_clean_scene_text(scrubbed_blob):
            return False
    else:
        if not is_clean_scene_text(blob):
            return False

    low = strip_accents_lower(blob)
    if any(sub in low for sub in EXTRA_EXCLUDE_SUBSTRINGS):
        return False

    if any(
        bad in low
        for bad in (
            "official portrait",
            "headshot",
            "mugshot",
            "press conference",
            "passport",
            "autograph",
            "postage",
            "bowl of",
            "plate of",
            "raw meat",
        )
    ):
        return False

    if scene_class in {"indoor_window", "cafe_table"} and any(
        bad in low for bad in ("aircraft", "train window", "bus window", "car window", "cockpit")
    ):
        return False
    if scene_class in {"doorway_shopfront", "corridor_arch"} and any(
        bad in low for bad in ("prison", "jail", "bunker", "demolition")
    ):
        return False
    return True


def _crop_and_resize_224(bgr: np.ndarray) -> np.ndarray:
    """Gentle aspect trim followed by area-interpolated 224x224 resize matching dataset builders."""
    ih, iw = bgr.shape[:2]
    if iw > ih * 1.28:
        crop_w = int(round(ih * 1.12))
        x0 = max(0, (iw - crop_w) // 2)
        bgr = bgr[:, x0 : x0 + crop_w]
    elif ih > iw * 1.45:
        crop_h = int(round(iw * 1.28))
        y0 = max(0, (ih - crop_h) // 2)
        bgr = bgr[y0 : y0 + crop_h, :]
    if bgr.shape[0] == 224 and bgr.shape[1] == 224:
        return bgr
    return cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)


def passes_props_indoor_urban_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Ensure natural photographic dynamic range, color fidelity, and scene-consistent optics."""
    h, w = bgr.shape[:2]
    if min(h, w) < MIN_DECODED_SIDE:
        return False
    aspect = float(w) / float(h)
    if not (0.42 <= aspect <= 2.40):
        return False

    if float(np.std(bgr)) < 20.0:
        return False

    # Reject white-background isolated product cutouts or pure-black frames
    white_frac = float(np.mean(np.all(bgr >= 246, axis=2)))
    if white_frac > 0.18:
        return False
    black_frac = float(np.mean(np.all(bgr <= 6, axis=2)))
    if black_frac > 0.35:
        return False

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    mean_sat = float(sat.mean())
    luma = compute_mean_luma(bgr)
    p95 = float(np.percentile(val, 95))

    # Metallic elevators, stone steps, wrought-iron benches, and minimalist concrete facades can be subtly desaturated
    min_sat = (
        0.028
        if scene_class in {"mirror_elevator_indoor", "stairs_steps", "wall_facade", "corridor_arch", "ledge_bench", "tree_pole_pillar"}
        else 0.044
    )
    if mean_sat < min_sat:
        return False

    return 0.14 <= luma <= 0.91 and p95 >= 0.40


def _min_hamming_u64(val: int, pool_u64: np.ndarray) -> int:
    """Return exact minimum 64-bit Hamming distance between `val` and `pool_u64` (`64` if empty)."""
    if pool_u64.size == 0:
        return 64
    v = np.uint64(val & 0xFFFFFFFFFFFFFFFF)
    xor_bytes = np.bitwise_xor(pool_u64, v).view(np.uint8).reshape(-1, 8)
    dists = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
    return int(dists.min())


def _parse_pageid(rec: dict[str, Any]) -> int | None:
    for k in ("commons_pageid", "pageid", "page_id"):
        val = rec.get(k)
        if val is not None and str(val).strip():
            try:
                pid = int(val)
                if pid > 0:
                    return pid
            except (TypeError, ValueError):
                pass
    sid = str(rec.get("source_image_id", ""))
    if not sid.startswith(("coco_", "sun397_")):
        m = re.search(r"(\d{5,12})$", sid)
        if m:
            return int(m.group(1))
    return None


def _parse_hex_dhash(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val & 0xFFFFFFFFFFFFFFFF
    s = str(val).strip().lower().removeprefix("0x")
    if not s:
        return None
    try:
        return int(s, 16) & 0xFFFFFFFFFFFFFFFF
    except ValueError:
        return None


def load_existing_dedup_state(
    data_dir: Path,
) -> tuple[set[int], set[str], set[int]]:
    """Load `commons_pageid`, `sha1`, and 64-bit `dHash` across ALL prior TIGRIS indices, shards & manifests."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes: set[int] = set()

    candidate_jsonl_paths = [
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
    ]

    files_to_hash: list[Path] = []
    loaded_files = 0

    for jpath in candidate_jsonl_paths:
        if not jpath.is_file():
            continue
        loaded_files += 1
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = _parse_pageid(rec)
            if pid is not None:
                seen_pageids.add(pid)

            sha1_str = str(rec.get("sha1") or "").strip().lower()
            if sha1_str:
                seen_sha1s.add(sha1_str)

            dh1 = _parse_hex_dhash(rec.get("dhash_hex") or rec.get("dhash"))
            dh2 = _parse_hex_dhash(rec.get("dhash_224_hex"))
            if dh1 is not None:
                seen_dhashes.add(dh1)
            if dh2 is not None:
                seen_dhashes.add(dh2)

            if dh1 is None or dh2 is None or not sha1_str:
                rel = rec.get("image_rel_path") or rec.get("rel_path")
                if rel:
                    disk_p = data_dir / str(rel)
                elif rec.get("file"):
                    disk_p = data_dir / "open_media" / str(rec["file"])
                else:
                    disk_p = None
                if disk_p is not None and disk_p.is_file():
                    files_to_hash.append(disk_p)

    # Also read-only scan existing manifests for recorded dHashes / pageids so zero cross-split collision can occur
    manifests_dir = data_dir / "manifests"
    for mname in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
    ):
        mpath = manifests_dir / mname
        if not mpath.is_file():
            continue
        for line in mpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = _parse_pageid(rec)
            if pid is not None:
                seen_pageids.add(pid)
            dh = _parse_hex_dhash(rec.get("dhash_hex") or rec.get("dhash"))
            if dh is not None:
                seen_dhashes.add(dh)

    unique_files = list(dict.fromkeys(files_to_hash))

    def _hash_disk_file(p: Path) -> tuple[str | None, int | None, int | None]:
        try:
            raw = p.read_bytes()
            sha = hashlib.sha1(raw).hexdigest()
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return sha, None, None
            dh_full = compute_dhash_bgr(bgr)
            dh_crop = compute_dhash_bgr(_crop_and_resize_224(bgr))
            return sha, dh_full, dh_crop
        except Exception:
            return None, None, None

    if unique_files:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for sha, dh_full, dh_crop in pool.map(_hash_disk_file, unique_files):
                if sha:
                    seen_sha1s.add(sha)
                if dh_full is not None:
                    seen_dhashes.add(dh_full)
                if dh_crop is not None:
                    seen_dhashes.add(dh_crop)

    LOGGER.info(
        "Loaded prior dedup baseline from %d index files (+ manifests): %d pageids, %d sha1s, %d 64-bit dHashes (hashed %d disk files)",
        loaded_files,
        len(seen_pageids),
        len(seen_sha1s),
        len(seen_dhashes),
        len(unique_files),
    )
    return seen_pageids, seen_sha1s, seen_dhashes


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

    is_jpeg_magic = len(raw_bytes) > 3 and raw_bytes[:3] == b"\xff\xd8\xff"
    if is_jpeg_magic and max(rgb.shape[:2]) <= THUMB_TARGET_MAX_SIDE:
        final_bytes = raw_bytes
    else:
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_SAVE_QUALITY])
        if not ok:
            return None
        final_bytes = enc.tobytes()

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
        if not is_clean_props_indoor_urban_metadata(title, cats, scene_class):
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
    index_path: Path,
    prior_pageids: set[int],
    prior_sha1s: set[str],
    prior_dhashes: set[int],
    min_required: int = 560,
) -> dict[str, Any]:
    """Audit every cached JPEG on disk and verify zero overlap / zero near-duplicates."""
    records = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) >= min_required, f"Expected >= {min_required} records, got {len(records)}"

    prior_pool_u64 = np.array(sorted(prior_dhashes), dtype=np.uint64)
    seen_sids: set[str] = set()
    shard_pids: set[int] = set()
    shard_sha1s: set[str] = set()
    shard_dhashes_list: list[int] = []
    valid_scenes = set(SCENE_CLASSES)

    min_hamming_vs_prior = 64
    min_hamming_internal = 64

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

        assert img_path.is_file(), f"Missing JPEG on disk: {img_path}"
        disk_bytes = img_path.read_bytes()
        assert hashlib.sha1(disk_bytes).hexdigest() == sha1, f"Disk SHA1 mismatch for {img_path}"
        bgr = cv2.imread(str(img_path))
        assert bgr is not None, f"Failed to decode JPEG: {img_path}"
        h, w = bgr.shape[:2]
        assert min(h, w) >= MIN_DECODED_SIDE, f"Image too small ({w}x{h}) for {img_path}"
        assert max(h, w) <= THUMB_TARGET_MAX_SIDE, f"Image exceeds 640px ({w}x{h}) for {img_path}"

        disk_dh = compute_dhash_bgr(bgr)
        assert disk_dh == dhash_val, f"Disk dHash mismatch for {img_path}"
        disk_dh_224 = compute_dhash_bgr(_crop_and_resize_224(bgr))

        d_prior_raw = _min_hamming_u64(disk_dh, prior_pool_u64)
        d_prior_224 = _min_hamming_u64(disk_dh_224, prior_pool_u64)
        d_prior = min(d_prior_raw, d_prior_224)
        assert d_prior >= MIN_DHASH_HAMMING, f"Prior dHash collision (dist={d_prior}) for {sid}"
        min_hamming_vs_prior = min(min_hamming_vs_prior, d_prior)

        if shard_dhashes_list:
            shard_pool_u64 = np.array(shard_dhashes_list, dtype=np.uint64)
            d_int = min(
                _min_hamming_u64(disk_dh, shard_pool_u64),
                _min_hamming_u64(disk_dh_224, shard_pool_u64),
            )
            assert d_int >= MIN_DHASH_HAMMING, f"Intra-shard dHash collision (dist={d_int}) for {sid}"
            min_hamming_internal = min(min_hamming_internal, d_int)

        seen_sids.add(sid)
        shard_pids.add(pid)
        shard_sha1s.add(sha1)
        shard_dhashes_list.append(disk_dh)
        if disk_dh_224 != disk_dh:
            shard_dhashes_list.append(disk_dh_224)

    # Clean up any unreferenced orphan JPEGs in v21_shard_a/images/
    referenced_names = {Path(str(r["image_rel_path"])).name for r in records}
    img_dir = index_path.parent / "images"
    for f in img_dir.glob("*.jpg"):
        if f.name not in referenced_names:
            f.unlink(missing_ok=True)

    by_scene = dict(sorted(Counter(str(r["scene_class"]) for r in records).items()))
    return {
        "shard": "v21_shard_a",
        "total_unique_cc_photos": len(records),
        "by_scene": by_scene,
        "min_dhash_hamming_vs_prior": min_hamming_vs_prior,
        "min_dhash_hamming_internal": min_hamming_internal,
        "index_path": str(index_path),
    }


def harvest_v21_props_indoor_urban(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_total_target: int = 560,
) -> dict[str, Any]:
    """Harvest and cache >= 560 unique CC 640px Wikimedia Commons photos for v21 Shard A."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    for sc in V21_SHARD_A_TARGETS:
        if sc not in SCENE_CLASSES:
            raise ValueError(f"Unknown scene_class '{sc}' not in SCENE_CLASSES")

    shard_dir = data_dir / SHARD_REL_DIR
    img_dir = shard_dir / "images"
    index_path = shard_dir / SHARD_INDEX_FILENAME
    img_dir.mkdir(parents=True, exist_ok=True)

    prior_pageids, prior_sha1s, prior_dhashes = load_existing_dedup_state(data_dir)

    seen_pageids: set[int] = set(prior_pageids)
    seen_sha1s: set[str] = set(prior_sha1s)
    all_dhashes_list: list[int] = sorted(prior_dhashes)
    pool_u64 = np.array(all_dhashes_list, dtype=np.uint64)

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
            if bgr is None or min(bgr.shape[:2]) < MIN_DECODED_SIDE or max(bgr.shape[:2]) > THUMB_TARGET_MAX_SIDE:
                img_p.unlink(missing_ok=True)
                continue
            pid = int(rec["commons_pageid"])
            sha1 = hashlib.sha1(img_p.read_bytes()).hexdigest()
            dh_raw = compute_dhash_bgr(bgr)
            dh_224 = compute_dhash_bgr(_crop_and_resize_224(bgr))
            if (
                pid in seen_pageids
                or sha1 in seen_sha1s
                or _min_hamming_u64(dh_raw, pool_u64) < MIN_DHASH_HAMMING
                or _min_hamming_u64(dh_224, pool_u64) < MIN_DHASH_HAMMING
            ):
                img_p.unlink(missing_ok=True)
                continue
            seen_pageids.add(pid)
            seen_sha1s.add(sha1)
            all_dhashes_list.append(dh_raw)
            if dh_224 != dh_raw:
                all_dhashes_list.append(dh_224)
            pool_u64 = np.array(all_dhashes_list, dtype=np.uint64)
            rec["sha1"] = sha1
            rec["dhash_hex"] = format_dhash_hex(dh_raw)
            rec["dhash_224_hex"] = format_dhash_hex(dh_224)
            rec["height"], rec["width"] = int(bgr.shape[0]), int(bgr.shape[1])
            accepted_records.append(rec)
        if accepted_records:
            LOGGER.info("Resumed %d verified cached records from %s", len(accepted_records), index_path)

    counts_by_scene = Counter(str(r["scene_class"]) for r in accepted_records)
    api_session = _create_session(pool_size=4)
    api_limiter = PoliteRateLimiter(min_interval_sec=0.28)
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
        if not passes_props_indoor_urban_optical_gate(decoded_bgr, str(cand["scene_class"])):
            return None
        return cand, final_bytes, decoded_bgr, raw_sha1

    queried_pageids: set[int] = set(seen_pageids)

    for scene_class, target_cnt in V21_SHARD_A_TARGETS.items():
        if counts_by_scene[scene_class] >= target_cnt:
            LOGGER.info(
                "Scene '%s' already at target (%d/%d)",
                scene_class,
                counts_by_scene[scene_class],
                target_cnt,
            )
            continue

        queries = V21_SHARD_A_QUERIES[scene_class]
        for offset in (0, 50, 100):
            if counts_by_scene[scene_class] >= target_cnt:
                break
            for q in queries:
                need_now = target_cnt - counts_by_scene[scene_class]
                if need_now <= 0:
                    break

                batch_cands, _next_off = search_commons_candidates_for_query(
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

                max_to_try = min(len(batch_cands), max(14, int(need_now * 2.4)))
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

                        dh_mem = compute_dhash_bgr(decoded_bgr)
                        dh_224_mem = compute_dhash_bgr(_crop_and_resize_224(decoded_bgr))
                        if (
                            _min_hamming_u64(dh_mem, pool_u64) < MIN_DHASH_HAMMING
                            or _min_hamming_u64(dh_224_mem, pool_u64) < MIN_DHASH_HAMMING
                        ):
                            continue

                        sid = f"v21_cc_{pid}"
                        rel_path = f"{SHARD_REL_DIR}/images/{sid}.jpg"
                        out_path = data_dir / rel_path
                        out_path.write_bytes(final_bytes)

                        # Final on-disk decode verification
                        verify_bgr = cv2.imread(str(out_path))
                        if (
                            verify_bgr is None
                            or min(verify_bgr.shape[:2]) < MIN_DECODED_SIDE
                            or max(verify_bgr.shape[:2]) > THUMB_TARGET_MAX_SIDE
                        ):
                            out_path.unlink(missing_ok=True)
                            continue
                        vh, vw = verify_bgr.shape[:2]
                        disk_dhash = compute_dhash_bgr(verify_bgr)
                        disk_dhash_224 = compute_dhash_bgr(_crop_and_resize_224(verify_bgr))
                        if (
                            _min_hamming_u64(disk_dhash, pool_u64) < MIN_DHASH_HAMMING
                            or _min_hamming_u64(disk_dhash_224, pool_u64) < MIN_DHASH_HAMMING
                        ):
                            out_path.unlink(missing_ok=True)
                            continue

                        seen_pageids.add(pid)
                        seen_sha1s.add(disk_sha1)
                        seen_sha1s.add(raw_sha1)
                        all_dhashes_list.append(disk_dhash)
                        if disk_dhash_224 != disk_dhash:
                            all_dhashes_list.append(disk_dhash_224)
                        pool_u64 = np.array(all_dhashes_list, dtype=np.uint64)

                        accepted_records.append(
                            {
                                "source_image_id": sid,
                                "source_dataset": SOURCE_DATASET_TAG,
                                "shard_origin": "v21_shard_a",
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
                                "dhash_224_hex": format_dhash_hex(disk_dhash_224),
                                "image_rel_path": rel_path,
                            }
                        )
                        counts_by_scene[scene_class] += 1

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
        index_path=index_path,
        prior_pageids=prior_pageids,
        prior_sha1s=prior_sha1s,
        prior_dhashes=prior_dhashes,
        min_required=min_total_target,
    )
    LOGGER.info(
        "Verified %d unique CC photos at %s | by_scene=%s",
        audit["total_unique_cc_photos"],
        index_path,
        audit["by_scene"],
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest v21 Shard A prop-interaction & indoor/urban CC photos.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--min-target", type=int, default=560)
    args = parser.parse_args()
    audit = harvest_v21_props_indoor_urban(data_dir=args.data_dir, min_total_target=args.min_target)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
