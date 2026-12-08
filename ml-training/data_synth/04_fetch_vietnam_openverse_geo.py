"""Step 04: Purge non-Vietnam/Asia false positives & crawl 1,800+ 100%-Vietnam check-in photos.

Uses ONLY sanctioned public JSON APIs:
1. Openverse CC Search API (`https://api.openverse.org/v1/images/` -> `/thumb/` 500x500 JPEGs, <=40 search/min)
2. Wikimedia Commons GPS `geosearch` (`ggscoord` across 20+ Vietnam hotspots) + Vietnam-mandatory Commons search
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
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
    RAW_JPEG_QUALITY,
    Taxonomy,
    compute_dhash_bgr,
    compute_mean_luma,
    format_dhash_hex,
    load_taxonomy,
)
from train.dataset import assert_no_group_leakage

_build_mod = importlib.import_module("data_synth.02_build_training_set")
_vnasia_mod = importlib.import_module("data_synth.03_fetch_vn_asia_scenes")

_compute_dir_size_mb = _build_mod._compute_dir_size_mb
clamp_manifest_row = _vnasia_mod.clamp_manifest_row
detect_person_bboxes_batch = _vnasia_mod.detect_person_bboxes_batch
draw_vnasia_contact_sheet = _vnasia_mod.draw_vnasia_contact_sheet
synthesize_views_for_records = _vnasia_mod.synthesize_views_for_records

LOGGER = ElapsedLogger("tigris.data_synth.vietnam_v3")

OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchBot/1.0 "
    "(https://github.com/loctandev/tigriscam; research@tigriscam.local)"
)
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MIN_IMAGE_SIDE = 160
MAX_FALLBACK_BYTES = 2_800_000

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

EXCLUDED_TITLE_OR_TAG_SUBSTRINGS: tuple[str, ...] = (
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
    "circuit",
    "aerial",
    "satellite",
    "illustration",
    "vector",
    "clipart",
    "veteran",
    "memorial",
    "soldier",
    "military",
    "usmc",
    "marine corps",
    "air force",
    "helicopter",
    "bunker",
    "weapon",
    "rifle",
    "combat",
    "cemetery",
    "tombstone",
    "grave",
    "funeral",
    "hospital",
    "geograph.org.uk",
    "bowl of",
    "noodle soup",
    "spring roll",
    "plate of",
    "curry rice",
    "fried rice",
    "@ vietnam cafe",
    "saigon vietnam cafe",
    "vietnam restaurant",
    "clouds over",
    "airplane",
    "aircraft",
    "airline",
    "boeing",
    "airbus",
    "inflight",
    "in-flight",
    "from plane",
    "plane window",
    " sp.",
    "haania",
    "mantis",
    "mantodea",
    "coleoptera",
    "lepidoptera",
    "orthoptera",
    "chief justice",
    "supreme court",
    "bathroom",
    "restroom",
    "toilet",
    "spider",
    "insect",
    "snake",
    "lizard",
    "frog",
    "beetle",
    "caterpillar",
    ".svg",
    ".pdf",
    ".gif",
    ".tif",
    ".xcf",
)

# Explicit Vietnam geographic tokens (mandated by brief + accents stripped).
# Note: bare ASCII "hue" is checked contextually because "hue" is also an English color noun.
EXACT_VIETNAM_TAG_TOKENS: frozenset[str] = frozenset(
    {
        "vietnam",
        "viet nam",
        "saigon",
        "sai gon",
        "ho chi minh",
        "ho chi minh city",
        "hochiminh",
        "hochiminhcity",
        "hcmc",
        "hanoi",
        "ha noi",
        "hoi an",
        "hoian",
        "da nang",
        "danang",
        "da lat",
        "dalat",
        "nha trang",
        "nhatrang",
        "phu quoc",
        "phuquoc",
        "sapa",
        "sa pa",
        "ha long",
        "halong",
        "halongbay",
        "ha long bay",
        "ninh binh",
        "ninhbinh",
        "vung tau",
        "vungtau",
        "can tho",
        "cantho",
        "quy nhon",
        "quynhon",
        "mui ne",
        "muine",
        "ha giang",
        "hagiang",
        "cho lon",
        "cholon",
        "thao dien",
        "thaodien",
        "hoan kiem",
        "hoankiem",
        "tay ho",
        "tayho",
        "ba dinh",
        "nguyen hue",
        "ben thanh",
        "tam coc",
        "trang an",
        "phong nha",
        "phan thiet",
        "cat ba",
        "con dao",
        "hai phong",
    }
)

VIETNAM_GEO_REGEX = re.compile(
    r"\b("
    r"vietnam|viet nam|"
    r"saigon|sai gon|ho chi minh|hochiminh|hochiminhcity|hcmc|"
    r"hanoi|ha noi|"
    r"hoi an|hoian|"
    r"da nang|danang|"
    r"da lat|dalat|"
    r"nha trang|nhatrang|"
    r"phu quoc|phuquoc|"
    r"sapa|sa pa|"
    r"ha long|halong|halongbay|"
    r"ninh binh|ninhbinh|"
    r"vung tau|vungtau|"
    r"can tho|cantho|"
    r"quy nhon|quynhon|"
    r"mui ne|muine|"
    r"ha giang|hagiang|"
    r"mekong delta|"
    r"cho lon|cholon|"
    r"thao dien|thaodien|"
    r"hoan kiem|hoankiem|"
    r"tay ho|tayho|"
    r"ba dinh|nguyen hue|ben thanh|tam coc|trang an|phong nha|phan thiet|cat ba|con dao|hai phong|"
    r"quang nam|thua thien|quang ninh|lao cai|kien giang|khanh hoa|lam dong|binh thuan"
    r")\b"
)

HUE_CONTEXT_REGEX = re.compile(
    r"\bhue\b.*\b(vietnam|viet nam|citadel|imperial|khai dinh|minh mang|tu duc|thien mu|perfume river|thua thien|dai noi|trang tien)\b"
    r"|\b(vietnam|viet nam|citadel|imperial|khai dinh|minh mang|tu duc|thien mu|perfume river|thua thien|dai noi|trang tien)\b.*\bhue\b"
)

EAST_SE_ASIA_GEO_REGEX = re.compile(
    r"\b("
    r"japan|japanese|tokyo|kyoto|osaka|yokohama|okinawa|kamakura|shibuya|shinjuku|ginza|"
    r"arashiyama|fushimi|dotonbori|kabukicho|marunouchi|nara|kobe|fukuoka|sapporo|nagoya|shiga|hyakusaiji|"
    r"korea|korean|seoul|busan|jeju|incheon|gyeongju|myeongdong|hongdae|bukchon|gwanghwamun|gyeongbokgung|"
    r"taiwan|taiwanese|taipei|jiufen|kaohsiung|taichung|tainan|shilin|raohe|dihua|"
    r"china|chinese|beijing|shanghai|chongqing|guangzhou|shenzhen|chengdu|hangzhou|suzhou|"
    r"hong kong|hongkong|kowloon|kwun tong|sheung wan|quarry bay|mong kok|wan chai|nathan road|macau|macao|"
    r"thailand|thai|bangkok|phuket|krabi|chiang mai|pattaya|ayutthaya|"
    r"singapore|malaysia|penang|georgetown|malacca|melaka|kuala lumpur|"
    r"indonesia|bali|jakarta|yogyakarta|cambodia|phnom penh|siem reap|laos|vientiane|luang prabang"
    r")\b"
)

# Strict blocklist for Western/non-Asian countries, states, parks & cities.
FOREIGN_NON_ASIA_REGEX = re.compile(
    r"\b("
    r"united states|usa|u\.s\.a|u\.s\.|"
    r"california|los angeles|san francisco|san jose|san diego|orange county|westminster|joshua tree|"
    r"utah|moab|arches|zion|bryce|arizona|nevada|las vegas|colorado|oregon|portland|"
    r"washington|seattle|texas|houston|dallas|austin|florida|miami|orlando|"
    r"new york|manhattan|brooklyn|chicago|illinois|boston|massachusetts|virginia|west virginia|"
    r"kansas|kansascity|kansascitymo|missouri|columbuspark|pennsylvania|philadelphia|georgia|atlanta|"
    r"michigan|ohio|minnesota|north carolina|south carolina|tennessee|louisiana|new orleans|alaska|hawaii|"
    r"canada|toronto|vancouver|montreal|alberta|ontario|quebec|"
    r"united kingdom|england|scotland|wales|ireland|dublin|london|york|yorkshire|herefordshire|lancaster|"
    r"lancashire|manchester|liverpool|oxford|cambridge|birmingham|bristol|edinburgh|glasgow|"
    r"france|paris|parisien|les deux magots|lyon|marseille|nice|bordeaux|"
    r"germany|berlin|munich|hamburg|frankfurt|cologne|radebeul|dresden|"
    r"italy|rome|milan|venice|veneto|florence|naples|spain|madrid|barcelona|seville|valencia|portugal|lisbon|porto|"
    r"netherlands|amsterdam|rotterdam|belgium|brussels|switzerland|zurich|geneva|austria|vienna|"
    r"poland|warsaw|krakow|gdansk|gdynia|czech|prague|hungary|budapest|slovenia|ljubljana|croatia|"
    r"greece|athens|turkey|istanbul|sweden|stockholm|norway|oslo|denmark|copenhagen|finland|helsinki|"
    r"russia|moscow|saint petersburg|ukraine|kyiv|gorelovka|"
    r"australia|sydney|melbourne|brisbane|perth|adelaide|new zealand|auckland|"
    r"mexico|brazil|rio de janeiro|sao paulo|argentina|buenos aires|peru|lima|cusco|chile|colombia|ecuador|quito|"
    r"south africa|cape town|egypt|cairo|morocco|marrakech|israel|dubai|india|uttar pradesh|shantiniketan|santiniketan"
    r")\b"
)

# For the 100%-Vietnam `vietnam_open` dataset, ALSO block other Asian countries in title/categories.
OTHER_ASIA_NON_VIETNAM_REGEX = re.compile(
    r"\b("
    r"japan|tokyo|kyoto|osaka|okinawa|korea|seoul|busan|jeju|"
    r"taiwan|taipei|china|beijing|shanghai|yunnan|chongqing|guangzhou|hong kong|macau|"
    r"thailand|bangkok|phuket|chiang mai|cambodia|phnom penh|siem reap|angkor|"
    r"laos|vientiane|luang prabang|singapore|malaysia|penang|kuala lumpur|indonesia|bali|philippines|manila|myanmar|yangon"
    r")\b"
)

ARCHIVAL_YEAR_REGEX = re.compile(r"\b(18\d{2}|19[0-7]\d)\b")

# 22 GPS coordinates across Vietnam's major check-in cities & scenic hotspots.
VIETNAM_GPS_HOTSPOTS: tuple[tuple[str, str, int], ...] = (
    ("Saigon D1", "10.7769|106.7009", 6000),
    ("Saigon D3", "10.7840|106.6890", 5000),
    ("Thao Dien", "10.8030|106.7330", 5000),
    ("Cho Lon", "10.7510|106.6590", 5000),
    ("Hanoi Old Quarter", "21.0340|105.8500", 5000),
    ("Hoan Kiem", "21.0285|105.8542", 5000),
    ("Tay Ho", "21.0583|105.8233", 6000),
    ("Hoi An", "15.8775|108.3267", 8000),
    ("Da Nang My Khe", "16.0590|108.2460", 8000),
    ("Da Nang Han River", "16.0680|108.2240", 6000),
    ("Hue Citadel", "16.4698|107.5784", 8000),
    ("Da Lat", "11.9404|108.4583", 10000),
    ("Nha Trang", "12.2388|109.1967", 10000),
    ("Phu Quoc", "10.2209|103.9575", 10000),
    ("Sapa", "22.3364|103.8438", 10000),
    ("Ha Long", "20.9599|107.0425", 10000),
    ("Ninh Binh", "20.2506|105.9745", 10000),
    ("Vung Tau", "10.3460|107.0843", 9000),
    ("Can Tho", "10.0341|105.7875", 9000),
    ("Quy Nhon", "13.7765|109.2237", 10000),
    ("Mui Ne", "10.9333|108.2833", 10000),
    ("Ha Giang", "22.8233|104.9836", 10000),
)

# Openverse CC Search queries per scene (2-3 targeted Vietnam queries x pages 1..5 -> ~140-180 calls total).
OPENVERSE_SCENE_QUERIES: dict[str, tuple[str, ...]] = {
    "cafe_table": (
        "vietnam cafe",
        "hanoi coffee shop",
        "saigon cafe coffee",
        "hoi an cafe",
        "vietnam coffee table",
        "da lat cafe",
    ),
    "stairs_steps": (
        "vietnam stairs",
        "vietnam steps temple",
        "hanoi stairs",
        "da lat stairs",
        "sapa steps",
        "ninh binh steps",
    ),
    "ledge_bench": (
        "vietnam bench",
        "hanoi park bench",
        "saigon bench",
        "hoi an veranda patio",
        "vietnam wooden bench",
        "vietnam pavilion garden",
        "hoan kiem lake bench",
        "vietnam courtyard seat",
    ),
    "railing_balcony": (
        "vietnam balcony",
        "hoi an balcony",
        "hanoi balcony",
        "vietnam bridge railing",
        "saigon rooftop balcony",
        "da nang river bridge",
    ),
    "street_walkway": (
        "saigon street",
        "hanoi old quarter street",
        "hoi an street",
        "vietnam alley sidewalk",
        "ho chi minh city street",
        "da lat street",
    ),
    "wall_facade": (
        "hoi an yellow wall",
        "hanoi colonial facade",
        "saigon building facade",
        "vietnam shophouse",
        "hoi an ancient house",
        "hanoi shopfront",
    ),
    "park_foliage": (
        "vietnam garden park",
        "vietnam bamboo trees",
        "da lat garden pine",
        "ninh binh lush landscape",
        "hanoi botanical park",
        "saigon park trees",
        "mekong delta garden",
        "sapa lush green",
    ),
    "waterfront_beach": (
        "da nang beach",
        "phu quoc beach",
        "ha long bay vietnam",
        "nha trang beach",
        "mui ne beach",
        "hoi an riverfront",
    ),
    "indoor_window": (
        "vietnam window",
        "hanoi interior cafe",
        "hoi an window",
        "vietnam room interior",
        "saigon cafe interior",
        "vietnam architecture interior",
    ),
    "corridor_arch": (
        "vietnam gate arch",
        "hue citadel gate",
        "hanoi temple gate corridor",
        "vietnam corridor",
        "vietnam temple courtyard gate",
        "hoi an covered bridge",
    ),
    "night_city": (
        "saigon night",
        "hoi an night lantern",
        "hanoi night street",
        "da nang bridge night",
        "ho chi minh city night",
        "nha trang night",
    ),
    "open_plaza": (
        "ho chi minh square",
        "hanoi square courtyard",
        "hue citadel courtyard",
        "vietnam plaza walking street",
        "nguyen hue walking street",
        "ba dinh square hanoi",
    ),
    "tree_pole_pillar": (
        "vietnam utility pole street",
        "hanoi electric wires pole",
        "saigon street pole",
        "vietnam tree trunk park",
        "hanoi street trees sidewalk",
        "da lat pine tree",
        "vietnam temple pillar column",
        "hoi an lantern pole street",
    ),
}

# Crisp implicit-AND Wikimedia Commons queries (zero unparenthesized OR ambiguity) + strict Vietnam post-filter.
COMMONS_VN_SCENE_QUERIES: dict[str, tuple[str, ...]] = {
    "cafe_table": (
        "Vietnam cafe",
        "Hanoi coffee",
        "Saigon cafe",
        '"Hoi An" cafe',
        '"Ho Chi Minh City" coffee',
        '"Da Lat" cafe',
    ),
    "stairs_steps": (
        "Vietnam stairs",
        "Vietnam staircase",
        "Vietnam temple steps",
        "Hanoi stairs",
        '"Da Lat" stairs',
        "Hue steps Vietnam",
        "Sapa steps Vietnam",
        '"Ninh Binh" steps',
    ),
    "ledge_bench": (
        "Vietnam bench",
        "Hanoi bench",
        "Saigon bench",
        '"Hoi An" veranda',
        "Vietnam pavilion",
        "Vietnam gazebo",
        "Vietnam patio",
        '"Hoan Kiem" bench',
        "Hanoi pavilion",
        "Hue pavilion Vietnam",
        '"Hoi An" patio',
        "Vietnam veranda",
        "Saigon park",
        "Hanoi lake park",
    ),
    "railing_balcony": (
        "Vietnam balcony",
        '"Hoi An" balcony',
        "Hanoi balcony",
        "Saigon balcony",
        "Vietnam bridge railing",
        '"Da Nang" bridge',
        "Vietnam terrace",
    ),
    "street_walkway": (
        "Saigon street",
        "Hanoi Old Quarter street",
        '"Hoi An" street',
        "Vietnam alley",
        "Vietnam sidewalk",
        '"Da Nang" street',
    ),
    "wall_facade": (
        '"Hoi An" wall',
        "Hanoi facade",
        "Saigon building facade",
        "Vietnam shophouse",
        "Vietnam colonial architecture",
        "Hue gate facade Vietnam",
    ),
    "park_foliage": (
        "Vietnam garden",
        "Vietnam park trees",
        "Vietnam bamboo",
        "Vietnam lotus pond",
        '"Da Lat" pine',
        '"Ninh Binh" trees',
        "Sapa valley Vietnam",
        "Mekong garden Vietnam",
    ),
    "waterfront_beach": (
        '"Da Nang" beach',
        '"Phu Quoc" beach',
        '"Nha Trang" beach',
        '"Ha Long" bay',
        '"Mui Ne" beach',
        '"Quy Nhon" beach',
    ),
    "indoor_window": (
        "Vietnam interior",
        "Hanoi cafe interior",
        '"Hoi An" interior',
        "Saigon interior",
        "Vietnam museum interior",
        "Vietnam window room",
        "Vietnam temple interior",
    ),
    "corridor_arch": (
        "Hue Citadel gate",
        "Vietnam corridor",
        "Hanoi gate arch",
        "Vietnam colonnade",
        "Vietnam temple gate",
        "Vietnam archway",
        '"Hoi An" corridor',
    ),
    "night_city": (
        "Saigon night",
        '"Ho Chi Minh City" night',
        '"Hoi An" night lantern',
        "Hanoi night",
        '"Da Nang" night',
        '"Nha Trang" night',
    ),
    "open_plaza": (
        '"Ho Chi Minh City" square',
        "Hanoi square",
        '"Nguyen Hue" Saigon',
        "Hue courtyard Vietnam",
        '"Ba Dinh" Hanoi',
        '"Da Lat" square',
    ),
    "tree_pole_pillar": (
        "Hanoi utility pole",
        "Saigon utility pole",
        "Vietnam electric pole",
        "Vietnam street lamp",
        "Hanoi tree trunk",
        "Vietnam banyan tree",
        '"Da Lat" pine tree',
        "Hue pillar column Vietnam",
        "Hanoi sidewalk tree",
        "Saigon street wires pole",
    ),
}

# Keyword routing for GPS-geotagged Commons photos so each GPS photo lands in a matching scene.
GPS_SCENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("night_city", re.compile(r"\b(night|neon|lantern|illuminat|evening|dusk)\b")),
    ("tree_pole_pillar", re.compile(r"\b(pole|utility pole|lamp post|lamppost|streetlight|pillar|column|tree trunk|banyan|pine tree)\b")),
    ("cafe_table", re.compile(r"\b(cafe|coffee|coffeehouse|caphe|ca phe|tea house|bistro|bakery)\b")),
    ("stairs_steps", re.compile(r"\b(stair|stairs|staircase|stairway|steps)\b")),
    ("ledge_bench", re.compile(r"\b(bench|benches|veranda|gazebo|pavilion|patio)\b")),
    ("railing_balcony", re.compile(r"\b(balcony|balconies|railing|footbridge|rooftop|terrace|deck)\b")),
    ("corridor_arch", re.compile(r"\b(corridor|colonnade|arcade|archway|arch|citadel gate|ngomon|ngo mon|gatehouse|cloister)\b")),
    ("indoor_window", re.compile(r"\b(interior|indoor|inside|lobby|library|reading room|hall interior|window)\b")),
    ("waterfront_beach", re.compile(r"\b(beach|coast|sea|ocean|bay|island|lake|river|waterfront|harbor|pier|lagoon)\b")),
    ("park_foliage", re.compile(r"\b(park|garden|botanical|forest|bamboo|lotus|trees|foliage|valley)\b")),
    ("open_plaza", re.compile(r"\b(plaza|square|courtyard|walking street|nguyen hue|esplanade|forecourt)\b")),
    ("wall_facade", re.compile(r"\b(facade|shophouse|shopfront|yellow wall|colonial|cathedral|villa|building|temple|pagoda)\b")),
    ("street_walkway", re.compile(r"\b(street|alley|road|sidewalk|walkway|lane|quarter|boulevard|avenue)\b")),
)


def strip_accents_lower(text: str) -> str:
    """Normalize Unicode accents (including Vietnamese `đ`/`Đ`) and lowercase."""
    norm = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
    return stripped.lower().replace("đ", "d")


def is_clean_scene_text(text: str) -> bool:
    """Reject maps, diagrams, war/memorial archives, B&W 1900-1979 dates, and macro food/wildlife."""
    lowered = strip_accents_lower(text)
    if any(sub in lowered for sub in EXCLUDED_TITLE_OR_TAG_SUBSTRINGS):
        return False
    # Reject overseas restaurants literally named "Vietnam Cafe" when no Vietnam city is mentioned.
    if "vietnam cafe" in lowered and not re.search(
        r"\b(hanoi|ha noi|saigon|sai gon|ho chi minh|hcmc|hoi an|hoian|da nang|danang|da lat|dalat|tay ho|hoan kiem|nha trang|phu quoc|hue)\b",
        lowered,
    ):
        return False
    if re.search(r"\b(war|army|tank|bomb)\b", lowered):
        return False
    if ARCHIVAL_YEAR_REGEX.search(lowered):
        return False
    return True


def is_coords_in_vietnam(coords: list[dict[str, Any]] | None) -> bool:
    """Return True if Wikimedia GPS coordinate lies inside Vietnam's geographic bounding box."""
    if not coords:
        return False
    for c in coords:
        try:
            lat = float(c.get("lat", 0.0))
            lon = float(c.get("lon", 0.0))
        except (TypeError, ValueError):
            continue
        # Mainland + Phu Quoc / Con Dao tight Vietnam polygon envelope (excluding Phnom Penh / Hainan).
        if 8.3 <= lat <= 23.4 and 102.1 <= lon <= 109.5:
            # Exclude Cambodia pocket (lat < 12.2 and lon < 105.0 except Phu Quoc around 10.0..10.5, 103.8..104.1)
            if lat < 12.2 and lon < 104.4 and not (9.9 <= lat <= 10.55 and 103.8 <= lon <= 104.15):
                continue
            # Exclude Hainan Island China (lat > 18.1 and lon > 108.6)
            if lat > 18.1 and lon > 108.6:
                continue
            # Exclude Laos interior (14.0 <= lat <= 20.5 and lon < 105.3)
            if 14.0 <= lat <= 20.5 and lon < 105.3:
                continue
            return True
    return False


def has_explicit_vietnam_token(
    title: str,
    tags_or_categories: list[str] | tuple[str, ...] = (),
    coords: list[dict[str, Any]] | None = None,
) -> bool:
    """Strictly verify explicit Vietnam geographic provenance and zero foreign location leakage."""
    raw_combined = f"{title} | " + " ; ".join(tags_or_categories)
    norm_title = strip_accents_lower(title)
    norm_tags = [strip_accents_lower(t).strip() for t in tags_or_categories if t]
    norm_combined = f"{norm_title} | " + " ; ".join(norm_tags)

    # Hard block any Western/non-Asian location or other non-Vietnam Asian country in title/tags.
    if FOREIGN_NON_ASIA_REGEX.search(norm_combined):
        return False
    if OTHER_ASIA_NON_VIETNAM_REGEX.search(norm_title):
        return False
    # If tags mention another Asian country, only allow if title itself explicitly names Vietnam.
    if OTHER_ASIA_NON_VIETNAM_REGEX.search(norm_combined) and not VIETNAM_GEO_REGEX.search(norm_title):
        return False

    # Check accented Vietnamese "Huế" / "Việt Nam" / "Hà Nội" / "Sài Gòn" / "Đà Nẵng" / "Hội An" / "Đà Lạt"
    raw_lower = raw_combined.lower()
    if any(
        acc in raw_lower
        for acc in (
            "việt nam",
            "hà nội",
            "sài gòn",
            "hồ chí minh",
            "hội an",
            "đà nẵng",
            "đà lạt",
            "huế",
            "phú quốc",
            "hạ long",
            "ninh bình",
            "vũng tàu",
            "cần thơ",
            "quy nhơn",
            "mũi né",
            "hà giang",
            "chợ lớn",
            "thảo điền",
            "hoàn kiếm",
            "tây hồ",
        )
    ):
        return True

    if VIETNAM_GEO_REGEX.search(norm_combined):
        return True

    if any(t in EXACT_VIETNAM_TAG_TOKENS for t in norm_tags):
        return True

    if HUE_CONTEXT_REGEX.search(norm_combined):
        return True

    # Allow bare "mekong" only when no Cambodia/Laos/Thailand/China token is present and "vietnam" or GPS confirms.
    if is_coords_in_vietnam(coords):
        return True

    return False


def verify_vnasia_record_provenance(
    title: str,
    categories: list[str] | tuple[str, ...] = (),
    coords: list[dict[str, Any]] | None = None,
) -> tuple[bool, bool]:
    """Return `(keep_in_vnasia, is_vietnam_verified)` for an existing `vnasia_commons` record."""
    if not _vnasia_mod._is_clean_photo_title(title):
        return False, False

    norm_title = strip_accents_lower(title)
    norm_combined = norm_title + " | " + " ; ".join(strip_accents_lower(c) for c in categories)

    if FOREIGN_NON_ASIA_REGEX.search(norm_combined):
        return False, False
    if "geograph.org.uk" in norm_combined:
        return False, False
    # Reject generic stock "(Unsplash)" files whose title lacks an explicit place name.
    if "unsplash" in norm_title and not (
        VIETNAM_GEO_REGEX.search(norm_title) or EAST_SE_ASIA_GEO_REGEX.search(norm_title)
    ):
        return False, False

    is_vn = has_explicit_vietnam_token(title, categories, coords)
    if is_vn:
        return True, True

    if EAST_SE_ASIA_GEO_REGEX.search(norm_combined):
        return True, False

    return False, False


class PoliteRateLimiter:
    """Thread-safe minimum-interval rate limiter (e.g. <= 36 req/min for Openverse search)."""

    def __init__(self, min_interval_sec: float) -> None:
        self.min_interval_sec = float(min_interval_sec)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_s = self._next_allowed - now
                self._next_allowed = self._next_allowed + self.min_interval_sec
            else:
                sleep_s = 0.0
                self._next_allowed = now + self.min_interval_sec
        if sleep_s > 0.0:
            time.sleep(sleep_s)


def _create_http_session(pool_size: int = 8) -> requests.Session:
    ensure_ssl_certs()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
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
    """HTTP GET with polite exponential backoff on 429 / 5xx / network errors."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After")
                wait_s = (
                    float(retry_after)
                    if (retry_after and retry_after.isdigit())
                    else (1.2 * (2**attempt))
                )
                time.sleep(min(wait_s, 12.0))
                continue
            return None
        except requests.RequestException:
            time.sleep(0.9 * (2**attempt))
    return None


def _fetch_commons_metadata_by_pageids(
    session: requests.Session,
    pageids: list[int],
) -> dict[int, dict[str, Any]]:
    """Fetch `categories` and `coordinates` for existing Wikimedia `commons_pageid`s in batches of 50."""
    meta: dict[int, dict[str, Any]] = {}
    unique_pids = sorted({int(pid) for pid in pageids if int(pid) > 0})
    for start in range(0, len(unique_pids), 50):
        batch = unique_pids[start : start + 50]
        params = {
            "action": "query",
            "format": "json",
            "pageids": "|".join(str(p) for p in batch),
            "prop": "categories|coordinates",
            "cllimit": "max",
        }
        resp = _request_with_backoff(session, COMMONS_API_URL, params=params, timeout=15.0)
        if resp is None:
            continue
        try:
            payload = resp.json()
        except ValueError:
            continue
        for pk, pv in payload.get("query", {}).get("pages", {}).items():
            try:
                pid_int = int(pv.get("pageid", pk))
            except (TypeError, ValueError):
                continue
            cats = [
                str(c.get("title", "")).removeprefix("Category:")
                for c in (pv.get("categories") or [])
            ]
            coords = pv.get("coordinates") or []
            meta[pid_int] = {"categories": cats, "coordinates": coords}
    return meta


def purge_vnasia_false_positives(
    data_dir: Path = DEFAULT_DATA_DIR,
    fetch_remote_metadata: bool = True,
) -> dict[str, Any]:
    """Purge non-Vietnam/non-Asia false positives from `vnasia_commons` while locking valid splits."""
    data_dir = Path(data_dir)
    raw_index_path = data_dir / "raw_index.jsonl"
    splits_path = data_dir / "splits.json"
    manifests_dir = data_dir / "manifests"

    if not raw_index_path.is_file() or not splits_path.is_file():
        raise FileNotFoundError(f"Missing raw_index.jsonl or splits.json in {data_dir}")

    raw_records = [
        json.loads(line)
        for line in raw_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    vnasia_recs = [r for r in raw_records if str(r.get("source_dataset")) == "vnasia_commons"]

    remote_meta: dict[int, dict[str, Any]] = {}
    if fetch_remote_metadata and vnasia_recs:
        pids = [int(r.get("commons_pageid", 0) or 0) for r in vnasia_recs]
        if any(p > 0 for p in pids):
            session = _create_http_session(pool_size=4)
            remote_meta = _fetch_commons_metadata_by_pageids(session, pids)

    kept_raw: list[dict[str, Any]] = []
    purged_ids: set[str] = set()
    vn_verified_ids: set[str] = set()
    purged_examples: list[tuple[str, str]] = []

    for rec in raw_records:
        ds = str(rec.get("source_dataset", ""))
        sid = str(rec["source_image_id"])
        if ds != "vnasia_commons":
            kept_raw.append(rec)
            continue

        pid = int(rec.get("commons_pageid", 0) or 0)
        m = remote_meta.get(pid, {})
        cats = list(rec.get("commons_categories") or m.get("categories") or [])
        coords = list(rec.get("coordinates") or m.get("coordinates") or [])
        title = str(rec.get("commons_title", ""))

        keep, is_vn = verify_vnasia_record_provenance(title=title, categories=cats, coords=coords)
        if not keep:
            purged_ids.add(sid)
            purged_examples.append((sid, title))
            raw_file = data_dir / str(rec["rel_path"])
            raw_file.unlink(missing_ok=True)
            continue

        updated_rec = dict(rec)
        updated_rec["is_vietnam_verified"] = bool(is_vn)
        updated_rec["is_asia_verified"] = True
        if cats:
            updated_rec["commons_categories"] = cats[:20]
        if is_vn:
            vn_verified_ids.add(sid)
        kept_raw.append(updated_rec)

    # Rewrite raw_index.jsonl without purged false positives.
    with raw_index_path.open("w", encoding="utf-8") as handle:
        for rec in kept_raw:
            handle.write(json.dumps(rec) + "\n")

    # Remove purged IDs from splits.json while keeping all surviving IDs in their exact locked split.
    splits_payload = json.loads(splits_path.read_text(encoding="utf-8"))
    surviving_ids = {str(r["source_image_id"]) for r in kept_raw}
    locked_splits: dict[str, list[str]] = {
        split_name: [
            sid for sid in splits_payload[split_name] if sid in surviving_ids and sid not in purged_ids
        ]
        for split_name in ("train", "val", "test")
    }
    splits_path.write_text(json.dumps(locked_splits, indent=2) + "\n", encoding="utf-8")

    # Remove purged sample files and manifest rows, tagging surviving vnasia rows with `is_vietnam_verified`.
    purged_samples = 0
    for split_name in ("train", "val", "test"):
        manifest_path = manifests_dir / f"{split_name}.jsonl"
        if not manifest_path.is_file():
            continue
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        kept_rows: list[dict[str, Any]] = []
        for row in rows:
            sid = str(row["source_image_id"])
            if sid in purged_ids or sid not in surviving_ids:
                purged_samples += 1
                (data_dir / str(row["image_rel_path"])).unlink(missing_ok=True)
                continue
            clamped = clamp_manifest_row(row)
            if str(clamped.get("source_dataset")) == "vnasia_commons":
                clamped["is_vietnam_verified"] = sid in vn_verified_ids
            elif str(clamped.get("source_dataset")) == "vietnam_open":
                clamped["is_vietnam_verified"] = True
            kept_rows.append(clamped)
        with manifest_path.open("w", encoding="utf-8") as mf:
            for r in kept_rows:
                mf.write(json.dumps(r) + "\n")

    LOGGER.info(
        "Purged %d non-Vietnam/non-Asia vnasia_commons sources (%d samples); "
        "kept %d verified VN/Asia sources (%d Vietnam-verified)",
        len(purged_ids),
        purged_samples,
        sum(1 for r in kept_raw if r.get("source_dataset") == "vnasia_commons"),
        len(vn_verified_ids),
    )
    return {
        "purged_source_count": len(purged_ids),
        "purged_sample_count": purged_samples,
        "kept_vnasia_count": sum(1 for r in kept_raw if r.get("source_dataset") == "vnasia_commons"),
        "kept_vnasia_vietnam_count": len(vn_verified_ids),
        "purged_examples": purged_examples[:20],
    }


def _resize_max_side(image_bgr: np.ndarray, max_side: int = MAX_RAW_SIDE) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _decode_and_validate_photo(
    raw_bytes: bytes,
    scene_class: str,
) -> tuple[np.ndarray, str] | None:
    """Validate RGB color photo dimensions, aspect ratio, texture, saturation (no B&W scans), and luma."""
    if not raw_bytes or len(raw_bytes) < 1500:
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
    # Reject white-background cutouts / diagrams.
    if float(np.mean(np.all(rgb >= 246, axis=2))) > 0.16:
        return None

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    mean_sat = float(np.mean(hsv[:, :, 1]))
    # Reject grayscale / sepia historical scans.
    if mean_sat < 0.045:
        return None

    luma = compute_mean_luma(bgr)
    if scene_class == "night_city" and luma > 0.46:
        return None
    if scene_class in DAYTIME_OUTDOOR_SCENES and luma < 0.21:
        return None

    return bgr, raw_sha1


def search_openverse_vietnam_candidates(
    session: requests.Session,
    rate_limiter: PoliteRateLimiter,
    query: str,
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[dict[str, Any]], int]:
    """Query Openverse `/v1/images/` and return strictly Vietnam-verified `/thumb/` candidates."""
    rate_limiter.wait()
    params = {
        "q": query,
        "page_size": min(20, max(1, page_size)),
        "page": max(1, page),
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
        if bool(item.get("mature", False)):
            continue
        ov_id = str(item.get("id", "")).strip()
        thumb_url = str(item.get("thumbnail", "")).strip()
        if not ov_id or not thumb_url:
            continue
        title = str(item.get("title", "") or "")
        raw_tags = item.get("tags") or []
        tags = [str(t.get("name", "")) for t in raw_tags if isinstance(t, dict) and t.get("name")]

        combined_text = f"{title} " + " ".join(tags)
        if not is_clean_scene_text(combined_text):
            continue
        if not has_explicit_vietnam_token(title=title, tags_or_categories=tags, coords=None):
            continue

        candidates.append(
            {
                "origin": "openverse",
                "unique_key": f"ov:{ov_id}",
                "title": title,
                "tags": tags[:16],
                "query": f"openverse:{query}",
                "download_url": thumb_url,
            }
        )
    return candidates, page_count


def search_commons_geosearch_hotspots(
    session: requests.Session,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch GPS-pinned Wikimedia Commons photos across 22 Vietnam hotspots and route by scene."""
    routed: dict[str, list[dict[str, Any]]] = {}
    seen_pids: set[int] = set()

    for hotspot_name, coord_str, radius_m in VIETNAM_GPS_HOTSPOTS:
        params = {
            "action": "query",
            "format": "json",
            "generator": "geosearch",
            "ggsnamespace": 6,
            "ggscoord": coord_str,
            "ggsradius": min(10000, max(1000, radius_m)),
            "ggslimit": 50,
            "prop": "imageinfo|categories|coordinates",
            "cllimit": "max",
            "iiprop": "url|size|mime",
            "iiurlwidth": 480,
        }
        resp = _request_with_backoff(session, COMMONS_API_URL, params=params, timeout=15.0)
        if resp is None:
            continue
        try:
            payload = resp.json()
        except ValueError:
            continue

        pages = payload.get("query", {}).get("pages", {})
        for page_key, page in pages.items():
            try:
                pageid = int(page.get("pageid", page_key))
            except (TypeError, ValueError):
                continue
            if pageid in seen_pids:
                continue

            title = str(page.get("title", ""))
            cats = [
                str(c.get("title", "")).removeprefix("Category:")
                for c in (page.get("categories") or [])
            ]
            coords = page.get("coordinates") or []
            blob = f"{title} " + " ".join(cats)
            if not is_clean_scene_text(blob):
                continue
            if not is_coords_in_vietnam(coords) and not has_explicit_vietnam_token(title, cats, None):
                continue
            if FOREIGN_NON_ASIA_REGEX.search(strip_accents_lower(blob)):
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
            download_url = info.get("thumburl") or (
                info.get("url")
                if 0 < int(info.get("size", 0) or 0) <= MAX_FALLBACK_BYTES
                else None
            )
            if not download_url:
                continue

            norm_blob = strip_accents_lower(blob)
            matched_scene: str | None = None
            for sc_name, pat in GPS_SCENE_PATTERNS:
                if pat.search(norm_blob):
                    matched_scene = sc_name
                    break
            if matched_scene is None:
                continue

            seen_pids.add(pageid)
            routed.setdefault(matched_scene, []).append(
                {
                    "origin": "commons_geo",
                    "unique_key": f"commons:{pageid}",
                    "commons_pageid": pageid,
                    "title": title,
                    "tags": cats[:12],
                    "query": f"geosearch:{hotspot_name} ({coord_str})",
                    "download_url": str(download_url),
                }
            )
    return routed


def search_commons_vietnam_mandatory(
    session: requests.Session,
    vn_query: str,
    offset: int = 0,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Run crisp implicit-AND Vietnam Commons search (`limit=25` so `cllimit=max` covers every page) + strict Vietnam check."""
    full_query = f"{vn_query} filetype:bitmap"
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": full_query,
        "gsrnamespace": 6,
        "gsrlimit": min(30, max(1, limit)),
        "gsroffset": max(0, offset),
        "prop": "imageinfo|categories|coordinates",
        "cllimit": "max",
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
        cats = [
            str(c.get("title", "")).removeprefix("Category:")
            for c in (page.get("categories") or [])
        ]
        coords = page.get("coordinates") or []
        blob = f"{title} " + " ".join(cats)
        if not is_clean_scene_text(blob):
            continue
        if not has_explicit_vietnam_token(title=title, tags_or_categories=cats, coords=coords):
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
        download_url = info.get("thumburl") or (
            info.get("url")
            if 0 < int(info.get("size", 0) or 0) <= MAX_FALLBACK_BYTES
            else None
        )
        if not download_url:
            continue

        candidates.append(
            {
                "origin": "commons_vn",
                "unique_key": f"commons:{pageid}",
                "commons_pageid": pageid,
                "title": title,
                "tags": cats[:12],
                "query": f"commons_vn:{vn_query}",
                "download_url": str(download_url),
            }
        )
    return candidates


def _download_photo_worker(
    session: requests.Session,
    candidate: dict[str, Any],
    scene_class: str,
) -> dict[str, Any] | None:
    resp = _request_with_backoff(
        session, candidate["download_url"], max_retries=3, timeout=15.0
    )
    if resp is None:
        return None
    validated = _decode_and_validate_photo(resp.content, scene_class=scene_class)
    if validated is None:
        return None
    bgr, raw_sha1 = validated
    resized = _resize_max_side(bgr, max_side=MAX_RAW_SIDE)
    resized_sha1 = hashlib.sha1(resized.tobytes()).hexdigest()
    dhash_val = compute_dhash_bgr(resized)
    return {
        "candidate": candidate,
        "raw_sha1": raw_sha1,
        "resized_sha1": resized_sha1,
        "dhash": dhash_val,
        "bgr": resized,
    }


def collect_existing_dedup_fingerprints(
    data_dir: Path,
) -> tuple[set[int], set[str], set[str]]:
    """Build `(seen_dhashes, seen_sha1s, seen_unique_keys)` across all existing raw images."""
    seen_dhashes: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_keys: set[str] = set()

    raw_index_path = data_dir / "raw_index.jsonl"
    if not raw_index_path.is_file():
        return seen_dhashes, seen_sha1s, seen_keys

    for line in raw_index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if str(rec.get("source_dataset")) == "vietnam_open":
            continue
        sha1 = str(rec.get("sha1", "")).strip()
        if sha1:
            seen_sha1s.add(sha1)
        pid = int(rec.get("commons_pageid", 0) or 0)
        if pid > 0:
            seen_keys.add(f"commons:{pid}")
        ov_key = str(rec.get("unique_key", "")).strip()
        if ov_key:
            seen_keys.add(ov_key)

        img_path = data_dir / str(rec.get("rel_path", ""))
        if img_path.is_file():
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                seen_dhashes.add(compute_dhash_bgr(bgr))
                seen_sha1s.add(hashlib.sha1(bgr.tobytes()).hexdigest())

    return seen_dhashes, seen_sha1s, seen_keys


def fetch_vietnam_open_scenes(
    data_dir: Path = DEFAULT_DATA_DIR,
    per_scene_target: int = 172,
    max_workers: int = 4,
    max_openverse_searches: int = 190,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    run_person_detector: bool = True,
) -> list[dict[str, Any]]:
    """Crawl `per_scene_target` 100%-Vietnam check-in photos per scene via Openverse + Commons GPS/Search."""
    data_dir = Path(data_dir)
    taxonomy = load_taxonomy(taxonomy_path)
    raw_images_dir = data_dir / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    seen_dhashes, seen_sha1s, seen_keys = collect_existing_dedup_fingerprints(data_dir)
    LOGGER.info(
        "Initialized dedup index from existing dataset: %d dHashes, %d SHA-1s, %d source keys",
        len(seen_dhashes),
        len(seen_sha1s),
        len(seen_keys),
    )

    # Reuse any already-saved clean `vnopen_*` images on disk if re-running idempotently.
    reusable_by_scene: dict[str, list[dict[str, Any]]] = {}
    raw_index_path = data_dir / "raw_index.jsonl"
    if raw_index_path.is_file():
        for line in raw_index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if str(rec.get("source_dataset")) != "vietnam_open":
                continue
            title = str(rec.get("title", ""))
            tags = list(rec.get("tags") or [])
            if not is_clean_scene_text(f"{title} " + " ".join(tags)):
                continue
            if not has_explicit_vietnam_token(title, tags, None) and not str(
                rec.get("origin", "")
            ).startswith("commons_geo"):
                continue
            img_path = data_dir / str(rec["rel_path"])
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            dh = compute_dhash_bgr(bgr)
            uk = str(rec.get("unique_key", ""))
            sha1 = str(rec.get("sha1", ""))
            if dh in seen_dhashes or (uk and uk in seen_keys) or (sha1 and sha1 in seen_sha1s):
                continue
            sc = str(rec["scene_class"])
            bucket = reusable_by_scene.setdefault(sc, [])
            if len(bucket) >= per_scene_target:
                continue
            seen_dhashes.add(dh)
            if uk:
                seen_keys.add(uk)
            if sha1:
                seen_sha1s.add(sha1)
            rec["_cached_bgr"] = bgr
            rec["dhash"] = format_dhash_hex(dh)
            bucket.append(rec)

    for old_vnopen in raw_images_dir.glob("vnopen_*.jpg"):
        old_vnopen.unlink(missing_ok=True)

    session = _create_http_session(pool_size=max(8, max_workers * 2))
    # <= 36 search calls/min (well below Openverse 100/min burst & <= 40/min guideline).
    ov_rate_limiter = PoliteRateLimiter(min_interval_sec=1.65)
    ov_search_calls = 0

    LOGGER.info("Querying Wikimedia Commons GPS geosearch across %d Vietnam hotspots...", len(VIETNAM_GPS_HOTSPOTS))
    gps_routed_by_scene = search_commons_geosearch_hotspots(session)
    LOGGER.info(
        "GPS geosearch yielded %d routed Vietnam candidates across %d scenes",
        sum(len(v) for v in gps_routed_by_scene.values()),
        len(gps_routed_by_scene),
    )

    all_records: list[dict[str, Any]] = []
    newly_fetched: list[dict[str, Any]] = []
    per_scene_ov_budget = max(10, max_openverse_searches // len(taxonomy.scene_classes))

    for scene_idx, scene_class in enumerate(taxonomy.scene_classes):
        scene_records: list[dict[str, Any]] = []
        for kept in reusable_by_scene.get(scene_class, []):
            idx_in_scene = len(scene_records)
            source_id = f"vnopen_{scene_class}_{idx_in_scene:03d}"
            rel_path = f"raw_images/{source_id}.jpg"
            bgr = kept.pop("_cached_bgr")
            cv2.imwrite(str(data_dir / rel_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY])
            kept["source_image_id"] = source_id
            kept["rel_path"] = rel_path
            kept["is_vietnam_verified"] = True
            scene_records.append(kept)

        if len(scene_records) >= per_scene_target:
            LOGGER.info(
                "Reused vietnam_open %-18s -> %d/%d",
                scene_class,
                len(scene_records),
                per_scene_target,
            )
            all_records.extend(scene_records)
            continue

        candidate_pool: list[dict[str, Any]] = []
        queued_keys: set[str] = set()

        def _enqueue(cands: list[dict[str, Any]]) -> None:
            for c in cands:
                uk = str(c["unique_key"])
                if uk in seen_keys or uk in queued_keys:
                    continue
                queued_keys.add(uk)
                candidate_pool.append(c)

        # 1. Enqueue GPS-pinned Commons candidates for this scene first.
        needed = max(1, per_scene_target - len(scene_records))
        _enqueue(gps_routed_by_scene.get(scene_class, []))

        # 2. Enqueue crisp Vietnam-mandatory Commons search candidates (fast, high-res, zero Openverse quota).
        commons_queries = COMMONS_VN_SCENE_QUERIES[scene_class]
        for vq in commons_queries:
            for offset in (0, 25, 50, 75, 100):
                if len(candidate_pool) >= int(needed * 2.6):
                    break
                cm_cands = search_commons_vietnam_mandatory(
                    session=session,
                    vn_query=vq,
                    offset=offset,
                    limit=25,
                )
                _enqueue(cm_cands)
                if len(cm_cands) < 3 and offset >= 25:
                    break

        # 3. Enqueue Openverse CC Vietnam candidates (rate-limited <= 36/min) when additional diversity needed.
        ov_queries = OPENVERSE_SCENE_QUERIES[scene_class]
        scene_ov_calls = 0
        remaining_scenes = max(1, len(taxonomy.scene_classes) - scene_idx)
        dynamic_ov_cap = max(
            per_scene_ov_budget,
            (max_openverse_searches - ov_search_calls) // remaining_scenes,
        )
        for oq in ov_queries:
            if scene_ov_calls >= dynamic_ov_cap or ov_search_calls >= max_openverse_searches:
                break
            if len(candidate_pool) >= int(needed * 2.4):
                break
            for page_num in range(1, 5):
                if scene_ov_calls >= dynamic_ov_cap or ov_search_calls >= max_openverse_searches:
                    break
                if len(candidate_pool) >= int(needed * 2.4):
                    break
                ov_cands, page_count = search_openverse_vietnam_candidates(
                    session=session,
                    rate_limiter=ov_rate_limiter,
                    query=oq,
                    page=page_num,
                    page_size=20,
                )
                ov_search_calls += 1
                scene_ov_calls += 1
                _enqueue(ov_cands)
                if page_count > 0 and page_num >= page_count:
                    break

        # Download & deduplicate via ThreadPoolExecutor(max_workers=4) until per_scene_target met.
        cursor = 0
        batch_step = max(max_workers * 5, 20)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while len(scene_records) < per_scene_target and cursor < len(candidate_pool):
                batch = candidate_pool[cursor : cursor + batch_step]
                cursor += batch_step
                futures = [
                    pool.submit(_download_photo_worker, session, cand, scene_class)
                    for cand in batch
                ]
                for fut in as_completed(futures):
                    if len(scene_records) >= per_scene_target:
                        break
                    res = fut.result()
                    if res is None:
                        continue
                    cand = res["candidate"]
                    uk = str(cand["unique_key"])
                    raw_sha1 = str(res["raw_sha1"])
                    res_sha1 = str(res["resized_sha1"])
                    dh = int(res["dhash"])

                    # Exact 64-bit dHash match rejection + SHA-1 + unique_key dedup.
                    if (
                        dh in seen_dhashes
                        or raw_sha1 in seen_sha1s
                        or res_sha1 in seen_sha1s
                        or uk in seen_keys
                    ):
                        continue

                    seen_dhashes.add(dh)
                    seen_sha1s.add(raw_sha1)
                    seen_sha1s.add(res_sha1)
                    seen_keys.add(uk)

                    idx_in_scene = len(scene_records)
                    source_id = f"vnopen_{scene_class}_{idx_in_scene:03d}"
                    rel_path = f"raw_images/{source_id}.jpg"
                    bgr = res["bgr"]
                    rh, rw = bgr.shape[:2]
                    cv2.imwrite(
                        str(data_dir / rel_path),
                        bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_QUALITY],
                    )

                    new_rec: dict[str, Any] = {
                        "source_image_id": source_id,
                        "source_dataset": "vietnam_open",
                        "origin": str(cand["origin"]),
                        "unique_key": uk,
                        "rel_path": rel_path,
                        "scene_class": scene_class,
                        "scene_index": int(taxonomy.scene_to_index[scene_class]),
                        "title": str(cand["title"]),
                        "tags": list(cand.get("tags") or []),
                        "search_query": str(cand["query"]),
                        "sha1": raw_sha1,
                        "dhash": format_dhash_hex(dh),
                        "is_vietnam_verified": True,
                        "width": int(rw),
                        "height": int(rh),
                        "person_bboxes_xyxy": [],
                        "coco_categories": [],
                    }
                    if "commons_pageid" in cand:
                        new_rec["commons_pageid"] = int(cand["commons_pageid"])
                    scene_records.append(new_rec)
                    newly_fetched.append(new_rec)

        origin_counts = Counter(r["origin"] for r in scene_records)
        LOGGER.info(
            "Fetched vietnam_open %-18s -> %d/%d (origins=%s, candidates=%d, ov_calls=%d)",
            scene_class,
            len(scene_records),
            per_scene_target,
            dict(origin_counts),
            len(candidate_pool),
            ov_search_calls,
        )
        all_records.extend(scene_records)

    if run_person_detector and newly_fetched:
        inpainted = detect_person_bboxes_batch(newly_fetched, data_dir=data_dir)
        LOGGER.info(
            "Person detector inspected %d new Vietnam images -> %d queued for foreground inpainting",
            len(newly_fetched),
            inpainted,
        )

    return all_records


def split_vnopen_records_80_10_10(
    vnopen_records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split unique `vnopen_*` source records 80% train / 10% val / 10% test via GroupShuffleSplit."""
    by_scene: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    for rec in vnopen_records:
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

        gss_outer = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=seed + 300 + scene_idx * 11
        )
        train_idx, temp_idx = next(gss_outer.split(indices, groups=groups))

        temp_groups = groups[temp_idx]
        if len(temp_idx) >= 2:
            gss_inner = GroupShuffleSplit(
                n_splits=1, test_size=0.50, random_state=seed + 400 + scene_idx * 11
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
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    return splits


def draw_vietnam_checkin_contact_sheet(
    vnopen_records: list[dict[str, Any]],
    data_dir: Path,
    taxonomy: Taxonomy,
    output_path: Path,
) -> Path:
    """Render a 6x4 grid (24 tiles = 2 images per each of the 12 scene classes from `vietnam_open`)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for rec in vnopen_records:
        by_scene.setdefault(str(rec["scene_class"]), []).append(rec)

    selected: list[dict[str, Any]] = []
    scene_title_hints: dict[str, tuple[str, ...]] = {
        "cafe_table": ("cafe", "coffee", "caphe", "bistro", "tea"),
        "stairs_steps": ("stair", "step", "temple", "pagoda"),
        "ledge_bench": ("bench", "veranda", "pavilion", "patio", "temple", "garden", "dalat", "lake"),
        "railing_balcony": ("balcony", "railing", "bridge", "dalat", "hoi an", "terrace"),
        "street_walkway": ("street", "alley", "road", "quarter", "saigon", "hanoi"),
        "wall_facade": ("wall", "facade", "hoi an", "shophouse", "colonial", "building", "ayuntamiento"),
        "park_foliage": ("park", "garden", "tree", "bamboo", "lotus", "sa pa", "sapa"),
        "waterfront_beach": ("beach", "lake", "bay", "river", "coast", "sea"),
        "indoor_window": ("interior", "window", "inside", "room", "museum", "cafe"),
        "corridor_arch": ("gate", "corridor", "arch", "citadel", "forbidden city"),
        "night_city": ("night", "lantern", "evening", "neon"),
        "open_plaza": ("square", "plaza", "ho chi minh", "courtyard", "ba dinh"),
    }
    for sc in taxonomy.scene_classes:
        hints = scene_title_hints.get(sc, ())
        valid_color: list[dict[str, Any]] = []
        for r in by_scene.get(sc, []):
            if not is_clean_scene_text(f"{r.get('title', '')} " + " ".join(r.get("tags") or [])):
                continue
            img_p = data_dir / str(r.get("rel_path", ""))
            bgr_chk = cv2.imread(str(img_p))
            if bgr_chk is not None:
                spread = float(np.mean(np.max(bgr_chk, axis=2) - np.min(bgr_chk, axis=2)))
                if spread < 14.0:
                    continue
            valid_color.append(r)

        pool = valid_color or by_scene.get(sc, [])
        city_preferred = sorted(
            pool,
            key=lambda r: (
                0
                if (
                    VIETNAM_GEO_REGEX.search(strip_accents_lower(str(r.get("title", ""))))
                    and any(h in strip_accents_lower(str(r.get("title", ""))) for h in hints)
                )
                else (
                    1
                    if any(h in strip_accents_lower(str(r.get("title", ""))) for h in hints)
                    else 2
                )
            ),
        )
        ov = [r for r in city_preferred if str(r.get("origin")) == "openverse"]
        cm = [r for r in city_preferred if str(r.get("origin")) != "openverse"]
        pair: list[dict[str, Any]] = []
        if ov and cm:
            pair = [ov[0], cm[0]]
        else:
            pair = city_preferred[:2]
        while len(pair) < 2 and city_preferred:
            pair.append(city_preferred[0])
        selected.extend(pair[:2])

    # 6 columns x 4 rows = 24 tiles.
    n_cols, n_rows = 6, 4
    tile_w, tile_h = 260, 210
    grid = np.zeros((n_rows * tile_h, n_cols * tile_w, 3), dtype=np.uint8)

    for tile_idx, rec in enumerate(selected[: n_rows * n_cols]):
        bgr = cv2.imread(str(data_dir / rec["rel_path"]))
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

        origin_short = "OV" if str(rec.get("origin")) == "openverse" else (
            "GPS" if str(rec.get("origin")) == "commons_geo" else "WM"
        )
        header = f"{rec['scene_class']} [{origin_short}]"
        clean_title = strip_accents_lower(str(rec.get("title", "")).removeprefix("File:"))
        footer = clean_title[:36] if clean_title else str(rec.get("search_query", ""))[:36]
        cv2.putText(
            tile, header[:32], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (80, 225, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            tile, footer, (6, tile_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 235, 235), 1, cv2.LINE_AA
        )

        r_idx, c_idx = divmod(tile_idx, n_cols)
        grid[r_idx * tile_h : (r_idx + 1) * tile_h, c_idx * tile_w : (c_idx + 1) * tile_w] = tile

    cv2.imwrite(str(output_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def integrate_vietnam_open_into_dataset(
    vnopen_records: list[dict[str, Any]],
    purge_stats: dict[str, Any] | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    views_per_source: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Append leakage-free `vietnam_open` splits/views while keeping all existing splits locked."""
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    taxonomy = load_taxonomy(taxonomy_path)

    raw_index_path = data_dir / "raw_index.jsonl"
    splits_path = data_dir / "splits.json"
    manifests_dir = data_dir / "manifests"

    existing_raw = [
        json.loads(line)
        for line in raw_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_raw = [r for r in existing_raw if str(r.get("source_dataset")) != "vietnam_open"]
    surviving_vnasia = [r for r in base_raw if str(r.get("source_dataset")) == "vnasia_commons"]

    existing_splits = json.loads(splits_path.read_text(encoding="utf-8"))
    base_ids_set = {str(r["source_image_id"]) for r in base_raw}
    locked_base_splits: dict[str, list[str]] = {
        split_name: [sid for sid in existing_splits[split_name] if sid in base_ids_set]
        for split_name in ("train", "val", "test")
    }

    # STRICT ANTI-LEAKAGE: Split ONLY new `vnopen_*` source_image_ids BEFORE synthesizing 3 views!
    vnopen_splits = split_vnopen_records_80_10_10(vnopen_records, seed=seed)

    merged_splits_payload: dict[str, list[str]] = {
        split_name: locked_base_splits[split_name]
        + [str(r["source_image_id"]) for r in vnopen_splits[split_name]]
        for split_name in ("train", "val", "test")
    }

    s_train = set(merged_splits_payload["train"])
    s_val = set(merged_splits_payload["val"])
    s_test = set(merged_splits_payload["test"])
    assert s_train.isdisjoint(s_val) and s_train.isdisjoint(s_test) and s_val.isdisjoint(s_test)

    combined_raw = base_raw + vnopen_records
    with raw_index_path.open("w", encoding="utf-8") as handle:
        for rec in combined_raw:
            handle.write(json.dumps(rec) + "\n")
    splits_path.write_text(json.dumps(merged_splits_payload, indent=2) + "\n", encoding="utf-8")

    # Clean up any prior `vnopen_*_v*.jpg` sample files before synthesizing fresh views.
    for split_name in ("train", "val", "test"):
        split_sample_dir = data_dir / "samples" / split_name
        if split_sample_dir.is_dir():
            for old_sample in split_sample_dir.glob("vnopen_*.jpg"):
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
            if str(r.get("source_dataset")) != "vietnam_open"
            and str(r["source_image_id"]) in base_ids_set
        ]
        new_rows = synthesize_views_for_records(
            records=vnopen_splits[split_name],
            split_name=split_name,
            data_dir=data_dir,
            taxonomy=taxonomy,
            views_per_source=views_per_source,
            seed=seed + 900 + split_idx * 23,
        )
        for nr in new_rows:
            nr["is_vietnam_verified"] = True

        combined_split_rows = base_rows + new_rows
        with manifest_path.open("w", encoding="utf-8") as mf:
            for row in combined_split_rows:
                mf.write(json.dumps(row) + "\n")
        all_rows[split_name] = combined_split_rows
        LOGGER.info(
            "Updated %s manifest: locked_base=%d + vietnam_open=%d -> total=%d",
            split_name,
            len(base_rows),
            len(new_rows),
            len(combined_split_rows),
        )

    assert_no_group_leakage(all_rows["train"], all_rows["val"], all_rows["test"])

    flat_rows = all_rows["train"] + all_rows["val"] + all_rows["test"]
    cx_vals = [float(r["camera_reg_target"][3]) for r in flat_rows]
    cy_vals = [float(r["camera_reg_target"][4]) for r in flat_rows]
    h_vals = [float(r["camera_reg_target"][5]) for r in flat_rows]
    assert min(cx_vals) >= ANCHOR_CX_BOUNDS[0] - 1e-6 and max(cx_vals) <= ANCHOR_CX_BOUNDS[1] + 1e-6
    assert min(cy_vals) >= ANCHOR_CY_BOUNDS[0] - 1e-6 and max(cy_vals) <= ANCHOR_CY_BOUNDS[1] + 1e-6
    assert min(h_vals) >= ANCHOR_H_BOUNDS[0] - 1e-6 and max(h_vals) <= ANCHOR_H_BOUNDS[1] + 1e-6

    vn_sheet_path = draw_vietnam_checkin_contact_sheet(
        vnopen_records=vnopen_records,
        data_dir=data_dir,
        taxonomy=taxonomy,
        output_path=artifacts_dir / "vietnam_checkin_contact_sheet.jpg",
    )
    if surviving_vnasia:
        draw_vnasia_contact_sheet(
            vnasia_records=surviving_vnasia,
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

    summary: dict[str, Any] = {
        "total_source_images": sum(len(v) for v in merged_splits_payload.values()),
        "total_samples": len(flat_rows),
        "split_source_counts": {k: len(v) for k, v in merged_splits_payload.items()},
        "split_sample_counts": {k: len(v) for k, v in all_rows.items()},
        "source_dataset_counts": dict(Counter(r["source_dataset"] for r in flat_rows)),
        "vietnam_open_source_count": len(vnopen_records),
        "vietnam_open_split_source_counts": {k: len(v) for k, v in vnopen_splits.items()},
        "vietnam_open_scene_source_counts": dict(
            Counter(r["scene_class"] for r in vnopen_records)
        ),
        "vietnam_open_origin_counts": dict(
            Counter(str(r.get("origin", "unknown")) for r in vnopen_records)
        ),
        "vnasia_source_count": len(surviving_vnasia),
        "vnasia_vietnam_verified_source_count": sum(
            1 for r in surviving_vnasia if r.get("is_vietnam_verified")
        ),
        "vnasia_purge_audit": purge_stats or {},
        "vietnam_real_test_sample_count": sum(
            1
            for r in all_rows["test"]
            if str(r.get("source_dataset")) == "vietnam_open"
            or (str(r.get("source_dataset")) == "vnasia_commons" and bool(r.get("is_vietnam_verified")))
        ),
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
        "vnasia_contact_sheet_path": "artifacts/vnasia_contact_sheet.jpg",
        "vietnam_checkin_contact_sheet_path": str(
            vn_sheet_path.relative_to(artifacts_dir.parent)
        )
        if vn_sheet_path.is_relative_to(artifacts_dir.parent)
        else str(vn_sheet_path),
    }

    eda_path = artifacts_dir / "data_eda_summary.json"
    eda_path.parent.mkdir(parents=True, exist_ok=True)
    eda_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Vietnam v3 integration complete -> sources=%d (vietnam_open=%d, vnasia=%d) | "
        "samples=%d | vietnam_real_test=%d | zero_leakage=True | sheet=%s",
        summary["total_source_images"],
        len(vnopen_records),
        len(surviving_vnasia),
        summary["total_samples"],
        summary["vietnam_real_test_sample_count"],
        vn_sheet_path,
    )
    return summary


def ensure_dataset_scaffold(data_dir: Path) -> None:
    """Create empty `raw_index.jsonl`, `splits.json`, and `manifests/*.jsonl` only if missing."""
    data_dir = Path(data_dir)
    manifests_dir = data_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    raw_index_path = data_dir / "raw_index.jsonl"
    if not raw_index_path.exists():
        raw_index_path.write_text("", encoding="utf-8")

    splits_path = data_dir / "splits.json"
    if not splits_path.exists():
        splits_path.write_text(
            json.dumps({"train": [], "val": [], "test": []}, indent=2) + "\n",
            encoding="utf-8",
        )

    for split_name in ("train", "val", "test"):
        manifest_path = manifests_dir / f"{split_name}.jsonl"
        if not manifest_path.exists():
            manifest_path.write_text("", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--taxonomy-path", type=Path, default=DEFAULT_TAXONOMY_PATH)
    parser.add_argument("--per-scene-target", type=int, default=172)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-openverse-searches", type=int, default=190)
    parser.add_argument("--views-per-source", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--person-detector",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    ensure_dataset_scaffold(args.data_dir)
    purge_stats = purge_vnasia_false_positives(
        data_dir=args.data_dir,
        fetch_remote_metadata=True,
    )
    vnopen_records = fetch_vietnam_open_scenes(
        data_dir=args.data_dir,
        per_scene_target=args.per_scene_target,
        max_workers=args.max_workers,
        max_openverse_searches=args.max_openverse_searches,
        taxonomy_path=args.taxonomy_path,
        run_person_detector=args.person_detector,
    )
    integrate_vietnam_open_into_dataset(
        vnopen_records=vnopen_records,
        purge_stats=purge_stats,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        taxonomy_path=args.taxonomy_path,
        views_per_source=args.views_per_source,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
