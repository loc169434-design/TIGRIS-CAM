"""Stage 1b v23 HIM/DUO & High-Affordance Prop Harvester: 1,050+ Brand-New Creative Commons Photos.

Harvests and caches >= 1,050 (target ~1,124) brand-new unique Creative Commons / Public Domain 640px
photographs from Wikimedia Commons (`iiurlwidth=640`, `generator=search`, `gsrnamespace=6`,
`gsrlimit=50`, polite `User-Agent`, max 3 download threads with jittered exponential backoff on
429/503 and MediaWiki CirrusSearch busy errors) into `ml-training/data/open_media/v23_shard_him_duo/`:
  - `images/v23_cc_<commons_pageid>.jpg` (`min(width, height) >= 256`, `max(width, height) <= 640`)
  - `shard_v23_him_duo_index.jsonl`

Targets the 11 High-Affordance Prop, Male (`HIM`), Couple (`DUO`), & Evening/Indoor Scenes
(addressing v22's `HIM 55.9%` & `DUO 61.5%` bottleneck) using fresh search queries not used in v20-v22:
  1. `vehicle_motorbike_side` (~110, target 118): classic cars/sedans parked street-side, cafe-racer
     & vintage motorcycles, scooters & bicycles on city curbs, retro vans/convertibles.
  2. `cafe_table` (~105, target 112): specialty coffee bars, industrial/wooden bistro tables,
     outdoor terrace seating, roastery counters, sidewalk coffee stools.
  3. `bookstore_workspace` (~95, target 102): library study tables, co-working wooden desks with
     laptops, independent bookshop shelves, reading lounges.
  4. `rooftop_skyline` (~95, target 102): urban rooftop terraces, observation decks overlooking
     city skyscrapers, sunset rooftop lounges.
  5. `railing_balcony` (~95, target 102): bridge railings over rivers, iron/stone apartment
     balconies, harbor overlooks, scenic boardwalk railings.
  6. `tree_pole_pillar` (~95, target 102): street lamp posts, architectural stone/iron columns,
     large urban tree trunks along walkways.
  7. `doorway_shopfront` (~95, target 102): boutique & tailor shopfronts, vintage wooden doors,
     brick/timber cafe entrances, gallery doorways.
  8. `mirror_elevator_indoor` (~90, target 96): modern elevator lobbies, hotel/boutique mirrors,
     glass/mirrored interior corridors, dressing mirrors.
  9. `ledge_bench` (~90, target 96): stone park ledges, wooden promenade benches, museum courtyard
     benches, low brick walls.
  10. `indoor_window` (~90, target 96): large loft/industrial cafe windows, wooden shuttered
      windows, train/conservatory window seats.
  11. `night_city` (~90, target 96): neon downtown streets, illuminated evening crosswalks,
      night riverside walkways, evening market lights.

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming
distance `< 8` rejected on both 640px thumbnails and 224x224 crops) against ALL SIX prior indices:
  1. `ml-training/data/open_media/raw_index.jsonl` (& `ml-training/data/raw_index.jsonl`, `attribution.jsonl`)
  2. `ml-training/data/open_media/v18_scenic/v18_scenic_index.jsonl` (& `v18_pinterest_scenic/v18_scenic_index.jsonl`)
  3. `ml-training/data/open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
  4. `ml-training/data/open_media/v20_merged_1000plus_index.jsonl` (+ v20 shards & topup)
  5. `ml-training/data/open_media/v21_merged_1000plus_index.jsonl` (+ v21 shards & topup)
  6. `ml-training/data/open_media/v22_merged_2500plus_index.jsonl` (+ v22 shards, topup & existing manifests)
  AND all previously accepted images within `v23_shard_him_duo`.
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

LOGGER = ElapsedLogger("tigris.data_synth.v23_shard_him_duo")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchHarvester/23.0 "
    "(https://github.com/loctandev/tigriscam; him-duo-props-v23b@tigriscam.local) "
    "python-requests"
)

MAX_DOWNLOAD_THREADS = 3
THUMB_TARGET_MAX_SIDE = 640
MIN_DECODED_SIDE = 256
JPEG_SAVE_QUALITY = 92
MAX_FALLBACK_ORIGINAL_BYTES = 3_500_000
MIN_DHASH_HAMMING = 8
MIN_TOTAL_SHARD_PHOTOS = 1050
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

SHARD_DIR_NAME = "v23_shard_him_duo"
SHARD_REL_DIR = f"open_media/{SHARD_DIR_NAME}"
SHARD_INDEX_FILENAME = "shard_v23_him_duo_index.jsonl"
SOURCE_DATASET_TAG = "v23_wikimedia_shard_him_duo"

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Targets across the 11 assigned HIM / DUO / High-Affordance Prop & Evening/Indoor scenes
# Sum = 1,124 (comfortably above >= 1,050 minimum requirement)
V23_HIM_DUO_TARGETS: dict[str, int] = {
    "vehicle_motorbike_side": 118,
    "cafe_table": 112,
    "bookstore_workspace": 102,
    "rooftop_skyline": 102,
    "railing_balcony": 102,
    "tree_pole_pillar": 102,
    "doorway_shopfront": 102,
    "mirror_elevator_indoor": 96,
    "ledge_bench": 96,
    "indoor_window": 96,
    "night_city": 96,
}

# Per-scene minimum floors for final verification
V23_HIM_DUO_MIN_FLOORS: dict[str, int] = {
    "vehicle_motorbike_side": 98,
    "cafe_table": 94,
    "bookstore_workspace": 84,
    "rooftop_skyline": 84,
    "railing_balcony": 84,
    "tree_pole_pillar": 84,
    "doorway_shopfront": 84,
    "mirror_elevator_indoor": 80,
    "ledge_bench": 80,
    "indoor_window": 80,
    "night_city": 80,
}

# Fresh Wikimedia Commons search queries not used in v20-v22, tailored to HIM, DUO & High-Affordance Props
V23_HIM_DUO_QUERIES: dict[str, tuple[str, ...]] = {
    "vehicle_motorbike_side": (
        "cafe racer motorcycle parked",
        "Triumph Bonneville motorcycle street",
        "Royal Enfield motorcycle parked",
        "Ducati Monster motorcycle street",
        "Moto Guzzi motorcycle parked",
        "Harley Davidson motorcycle curb",
        "BMW R nineT motorcycle street",
        "Kawasaki W800 motorcycle parked",
        "scrambler motorcycle street parked",
        "Yamaha SR400 motorcycle street",
        "Honda CB motorcycle parked street",
        "Norton motorcycle parked street",
        "Porsche 911 parked city street",
        "Alfa Romeo coupe parked street",
        "Volvo station wagon parked street",
        "BMW coupe parked street curb",
        "Saab sedan parked street",
        "Jaguar saloon parked street",
        "Land Rover Defender street parked",
        "Suzuki Jimny parked city street",
        "Volkswagen camper van street",
        "VW Transporter campervan parked",
        "retro camper van parked curb",
        "Mazda MX-5 roadster parked street",
        "convertible roadster city curb",
        "cabriolet car parked street",
        "classic saloon car cobblestone",
        "vintage coupe parked boulevard",
        "retro hatchback parked street",
        "Gogoro electric scooter street",
        "Honda PCX scooter street parked",
        "Piaggio Liberty scooter curb",
        "SYM scooter parked street",
        "Kymco scooter sidewalk Taipei",
        "Brompton folding bicycle street",
        "road bicycle leaning brick wall",
        "commuter bicycle parked curb",
        "fixed gear bicycle street wall",
        "touring bicycle panniers street",
        "steel frame bicycle sidewalk",
        "cruiser bicycle boardwalk parked",
        "cargo tricycle parked street",
        'incategory:"Cafe racers"',
        'incategory:"Triumph motorcycles"',
        'incategory:"Royal Enfield motorcycles"',
        'incategory:"Moto Guzzi motorcycles"',
        'incategory:"Convertibles"',
        'incategory:"Campervans"',
        'incategory:"Station wagons"',
        'incategory:"Folding bicycles"',
    ),
    "cafe_table": (
        "pour over coffee bar counter",
        "third wave coffee shop tables",
        "coffee roastery bar stools",
        "industrial cafe wooden tables",
        "concrete coffee counter stools",
        "drip coffee bar counter",
        "specialty espresso counter stools",
        "roastery tasting bar interior",
        "Melbourne laneway cafe tables",
        "Berlin sidewalk cafe chairs",
        "Copenhagen coffee shop terrace",
        "Lisbon esplanada cafe tables",
        "Barcelona terraza bistro chairs",
        "Montreal sidewalk bistro terrace",
        "Prague courtyard cafe seating",
        "Buenos Aires confiteria tables",
        "Brussels sidewalk brasserie tables",
        "Zurich boulevard cafe chairs",
        "marble bistro table chairs",
        "bentwood chairs coffeehouse table",
        "Thonet chairs cafe interior",
        "metal tolix chairs cafe table",
        "low stools sidewalk coffee",
        "wooden stools street coffee bar",
        "high stools coffee window bar",
        "rooftop espresso terrace tables",
        "covered veranda bistro seating",
        "pastry display coffee counter",
        "latte art wooden cafe table",
        "filter coffee wooden table",
        "cold brew glass cafe table",
        "umbrella terrace bistro chairs",
        "cobblestone square coffee terrace",
        "courtyard roastery seating",
        "botanical cafe indoor tables",
        "minimalist coffee bar wooden stools",
        'incategory:"Cafés in Melbourne"',
        'incategory:"Cafés in Berlin"',
        'incategory:"Cafés in Lisbon"',
        'incategory:"Cafés in Barcelona"',
        'incategory:"Cafés in Prague"',
        'incategory:"Cafés in Copenhagen"',
        'incategory:"Cafés in Taipei"',
        'incategory:"Cafés in Seoul"',
        'incategory:"Coffee roasters"',
        'incategory:"Espresso bars"',
    ),
    "bookstore_workspace": (
        "coworking lounge wooden table",
        "shared workspace desks laptops",
        "creative office wooden worktable",
        "design studio desk monitor",
        "wooden workbench laptop lamp",
        "modern coworking space seating",
        "startup workspace long table",
        "architect studio wooden table",
        "law library wooden study tables",
        "faculty library reading tables",
        "quiet study hall wooden desks",
        "green banker lamp study table",
        "wooden study carrel desk",
        "civic library reading lounge",
        "modern public library study desk",
        "university reading hall lamps",
        "art bookshop wooden display",
        "travel bookshop shelves aisle",
        "museum bookshop display tables",
        "academic bookshop wooden shelves",
        "literature bookshop table books",
        "rare books reading lounge",
        "reading lounge leather armchair",
        "hotel library lounge shelves",
        "fireplace reading room bookshelves",
        "mezzanine gallery bookshelves",
        "spiral stairs bookshop shelves",
        "Porto Lello bookshop shelves",
        "Buenos Aires Ateneo bookshop",
        "Taipei Eslite bookstore shelves",
        "Seoul Starfield library books",
        "Amsterdam bookshop shelves",
        "Edinburgh bookshop wooden shelves",
        "Dublin library reading room",
        "Oxford library wooden desks",
        "Cambridge library reading desk",
        'incategory:"Coworking spaces"',
        'incategory:"Study rooms"',
        'incategory:"Library interiors"',
        'incategory:"Bookshops in the United Kingdom"',
        'incategory:"Bookshops in France"',
        'incategory:"Bookshops in Japan"',
        'incategory:"Bookshops in Germany"',
        'incategory:"Computer desks"',
    ),
    "rooftop_skyline": (
        "rooftop bar lounge skyline",
        "rooftop lounge sofa skyscrapers",
        "rooftop deck chairs city view",
        "hotel rooftop terrace skyscrapers",
        "penthouse terrace downtown view",
        "rooftop garden city towers",
        "skydeck observation terrace city",
        "skyscraper observation deck glass",
        "open air observation deck skyline",
        "viewing terrace downtown skyline",
        "rooftop patio urban skyline",
        "roof deck wooden pergola city",
        "Manhattan rooftop terrace towers",
        "Brooklyn rooftop Manhattan view",
        "Midtown observation deck skyscrapers",
        "Chicago rooftop lounge towers",
        "Toronto skyline observation terrace",
        "Melbourne rooftop terrace towers",
        "Kuala Lumpur rooftop skyline view",
        "Marina Bay observation deck city",
        "Victoria Peak terrace skyscrapers",
        "Roppongi Hills sky deck Tokyo",
        "Shibuya Sky rooftop terrace",
        "Namsan tower terrace Seoul view",
        "Makati skyscrapers sunset overlook",
        "Jakarta skyscrapers twilight view",
        "Frankfurt skyline viewing terrace",
        "Milan rooftop terrace cityscape",
        "Madrid azotea rooftop view",
        "Warsaw skyscrapers observation deck",
        "Rotterdam rooftop skyline view",
        "Vancouver rooftop skyline dusk",
        "Seattle skyline observation terrace",
        "Boston rooftop terrace skyline",
        'incategory:"Observation decks"',
        'incategory:"Roof gardens"',
        'incategory:"Roof terraces"',
        'incategory:"Skylines at dusk"',
        'incategory:"Skylines at sunset"',
        'incategory:"Views from observation decks"',
    ),
    "railing_balcony": (
        "wrought iron apartment balcony",
        "Haussmann iron balcony Paris",
        "Juliet balcony ironwork facade",
        "French doors wrought iron balcony",
        "Mediterranean stone balcony sea",
        "carved stone balustrade balcony",
        "wooden chalet balcony mountains",
        "townhouse iron balcony railing",
        "pedestrian footbridge railing river",
        "stone arch bridge parapet river",
        "suspension footbridge handrail water",
        "Seine bridge iron railing Paris",
        "Thames embankment railing river",
        "Danube riverfront iron railing",
        "Amsterdam canal bridge railing",
        "Venice canal bridge balustrade",
        "Prague river bridge stone parapet",
        "Florence Arno bridge railing",
        "harbor overlook metal railing",
        "marina boardwalk wooden handrail",
        "yacht harbor promenade guardrail",
        "coastal cliff overlook guardrail",
        "ferry pier metal railing harbor",
        "bayfront esplanade metal railing",
        "lake overlook wooden railing",
        "timber boardwalk handrail wetland",
        "apartment terrace glass balustrade",
        "hotel balcony harbor view",
        "courtyard upper gallery railing",
        "stone parapet scenic overlook",
        "viaduct walkway iron railing",
        "reservoir dam walkway railing",
        'incategory:"Balconies"',
        'incategory:"Wrought iron balconies"',
        'incategory:"Balustrades"',
        'incategory:"Railings"',
        'incategory:"Guard rails"',
        'incategory:"Boardwalks"',
        'incategory:"Esplanades"',
    ),
    "tree_pole_pillar": (
        "Art Nouveau streetlamp sidewalk",
        "cast iron gas lamppost street",
        "globe street light promenade",
        "ornate lantern post town square",
        "boulevard lamp post tree avenue",
        "heritage streetlight cobblestone",
        "double globe lamppost plaza",
        "Corinthian stone columns portico",
        "Ionic marble columns building",
        "fluted stone pillar museum",
        "granite colonnade pillars square",
        "cast iron columns station arcade",
        "riveted iron pillar market hall",
        "vermilion wooden pillar shrine",
        "painted temple pillar pavilion",
        "sandstone pillars cloister",
        "limestone portico columns facade",
        "travertine columns arcade walk",
        "ancient fig tree trunk park",
        "ficus aerial roots park walkway",
        "massive oak tree trunk footpath",
        "mahogany tree trunk boulevard",
        "rain tree trunk park lawn",
        "elm tree trunk brick sidewalk",
        "horse chestnut trunk avenue",
        "cedar tree trunk park trail",
        "cypress tree trunk stone path",
        "gnarled olive tree trunk garden",
        "eucalyptus tree trunk walkway",
        "linden tree trunk promenade",
        "tree grate sidewalk trunk",
        "bark plane tree avenue curb",
        'incategory:"Lamp posts"',
        'incategory:"Cast-iron columns"',
        'incategory:"Stone columns"',
        'incategory:"Columns"',
        'incategory:"Tree trunks"',
        'incategory:"Avenue trees"',
        'incategory:"Banyan trees"',
    ),
    "doorway_shopfront": (
        "bespoke tailor shopfront window",
        "menswear boutique storefront door",
        "haberdashery vintage storefront",
        "hatter boutique shopfront",
        "shoemaker cobbler storefront",
        "watchmaker vintage shopfront",
        "perfumery boutique entrance",
        "chocolatier shopfront entrance",
        "cheese shop fromagerie storefront",
        "art gallery storefront doorway",
        "contemporary gallery entrance door",
        "ceramics studio shopfront window",
        "antiques shop timber doorway",
        "record store vintage shopfront",
        "violin maker shopfront window",
        "brick timber cafe doorway",
        "half timbered shopfront entrance",
        "glazed tile vintage storefront",
        "dark green wooden shopfront",
        "navy blue timber storefront",
        "burgundy wooden shopfront door",
        "studded oak wooden door stone",
        "arched stone portal timber door",
        "brass knocker wooden front door",
        "double panelled wooden doors",
        "carriage entrance wooden doors",
        "weathered teak doorway stone",
        "rustic painted wooden door alley",
        "Marylebone boutique shopfront",
        "Edinburgh Victoria Street shopfront",
        "Dublin traditional shopfront door",
        "Bruges brick doorway shopfront",
        "Kyoto machiya lattice doorway",
        "Tainan wooden shophouse doorway",
        "Ghent heritage shopfront door",
        'incategory:"Shopfronts in London"',
        'incategory:"Shopfronts in Paris"',
        'incategory:"Wooden doors"',
        'incategory:"Arched doors"',
        'incategory:"Portal doors"',
        'incategory:"Boutiques"',
        'incategory:"Bookshop fronts"',
    ),
    "mirror_elevator_indoor": (
        "modern office elevator lobby",
        "marble elevator lobby doors",
        "skyscraper elevator hall interior",
        "brushed steel lift doors lobby",
        "Art Deco bronze elevator doors",
        "illuminated hotel lift lobby",
        "residential apartment elevator hall",
        "corporate atrium elevator bank",
        "boutique clothing mirror interior",
        "tailor showroom standing mirror",
        "bridal salon full mirror",
        "menswear fitting mirror room",
        "cheval standing mirror bedroom",
        "arched floor mirror room",
        "leaning full length mirror room",
        "hotel corridor console mirror",
        "luxury hotel suite wall mirror",
        "foyer console table mirror lamp",
        "mirrored column shopping mall",
        "glass mirrored hallway modern",
        "mirrored ceiling hotel lobby",
        "reflective glass corridor atrium",
        "yoga studio wooden floor mirror",
        "pilates studio wall mirrors",
        "rehearsal studio mirror floor",
        "backstage dressing table mirrors",
        "barber chair mirror station",
        "hairdressing salon wall mirrors",
        "parlor fireplace overmantel mirror",
        "Baroque hall of mirrors palace",
        "museum mirrored gallery room",
        "optician shop mirrors interior",
        'incategory:"Elevator lobbies"',
        'incategory:"Elevator doors"',
        'incategory:"Hall of Mirrors"',
        'incategory:"Mirrors"',
        'incategory:"Beauty salons"',
        'incategory:"Barbershops"',
        'incategory:"Hotel lobbies"',
    ),
    "ledge_bench": (
        "granite park ledge seating",
        "limestone retaining wall bench",
        "fountain stone rim plaza seating",
        "low stone wall garden path",
        "low brick wall courtyard garden",
        "brick planter wall seating plaza",
        "concrete architectural bench square",
        "travertine bench museum courtyard",
        "museum sculpture garden bench",
        "art gallery courtyard bench",
        "university quad wooden bench",
        "cathedral courtyard stone bench",
        "palace garden balustrade bench",
        "monastery courtyard stone bench",
        "waterfront boardwalk wooden bench",
        "esplanade wooden bench harbor",
        "pier wooden bench overlooking bay",
        "canal towpath wooden bench",
        "lakefront promenade wooden bench",
        "coastal path wooden bench",
        "slatted teak bench botanical",
        "curved stone exedra bench",
        "ceramic tiled park bench",
        "azulejo tiled courtyard bench",
        "pergola shaded garden bench",
        "rose arbor wooden bench",
        "oak wooden bench park lawn",
        "town square benches trees",
        "conservatory bench indoor plants",
        "olive tree courtyard bench",
        "sunken garden stone bench",
        "terrace low stone wall garden",
        'incategory:"Benches"',
        'incategory:"Wooden benches"',
        'incategory:"Benches in parks"',
        'incategory:"Public seating"',
        'incategory:"Garden seats"',
        'incategory:"Stone benches"',
    ),
    "indoor_window": (
        "industrial loft steel windows",
        "factory loft tall windows room",
        "warehouse conversion brick windows",
        "steel grid window cafe interior",
        "warehouse cafe large windows",
        "brick loft arched window room",
        "artist studio large window light",
        "floor to ceiling window lounge",
        "wooden louvered shutters window room",
        "Mediterranean shuttered window interior",
        "rustic timber window shutters interior",
        "painted wooden shutters windowsill",
        "deep stone window seat interior",
        "castle stone embrasure window seat",
        "cottage cushioned window seat",
        "alcove window bench cushions",
        "Victorian conservatory glasshouse bench",
        "palm house glass windows walkway",
        "orangery tall arched windows",
        "botanical glasshouse interior seating",
        "wintergarden glass windows chairs",
        "scenic train window seat table",
        "railway dining car window table",
        "observation car lounge windows",
        "passenger train window seat table",
        "Japanese marumado round window room",
        "Korean hanok lattice window interior",
        "mullioned leaded glass window hall",
        "dormer window attic study desk",
        "reading nook window cushions",
        "hotel lounge panoramic window chairs",
        "tea room overlooking garden window",
        'incategory:"Interiors of windows"',
        'incategory:"Lofts"',
        'incategory:"Conservatories"',
        'incategory:"Orangeries"',
        'incategory:"Dining cars"',
        'incategory:"Mullioned windows"',
    ),
    "night_city": (
        "downtown neon boulevard night",
        "Times Square neon crosswalk night",
        "Broadway theater lights evening street",
        "Soho London neon street night",
        "Piccadilly Circus neon evening",
        "Fremont Street neon canopy night",
        "Granville Street neon night Vancouver",
        "Yonge Street neon night Toronto",
        "Chicago Loop street lights evening",
        "San Francisco Chinatown lanterns night",
        "illuminated zebra crossing night",
        "pedestrian crosswalk headlights evening",
        "Ginza crosswalk neon night",
        "Susukino Sapporo neon street night",
        "Namba Osaka neon street evening",
        "Tenjin Fukuoka night street lights",
        "Shinsekai Osaka neon lights night",
        "Kokusai Dori Naha neon night",
        "Gangnam avenue lights night Seoul",
        "Itaewon neon street evening Seoul",
        "Jongno night street lanterns Seoul",
        "Ximending neon pedestrian zone night",
        "Fengjia Night Market lights Taichung",
        "Tsim Sha Tsui neon street evening",
        "Causeway Bay tram street lights night",
        "Wan Chai neon signs evening street",
        "Seine riverside promenade night lights",
        "South Bank Thames walkway night",
        "Cheonggyecheon stream lights night",
        "Boat Quay Singapore River night lights",
        "Sumida River terrace night lights",
        "Minato Mirai promenade night lights",
        "Shanghai Bund promenade night lights",
        "Han River walkway Da Nang night",
        "Victoria Harbour promenade night lights",
        "Chicago Riverwalk lights evening",
        "evening street market string lights",
        "bazaar lantern alley night",
        "night food stalls neon glow",
        "shopping arcade neon lights night",
        'incategory:"Night in Tokyo"',
        'incategory:"Night in Osaka"',
        'incategory:"Night in Seoul"',
        'incategory:"Night in Taipei"',
        'incategory:"Night in Hong Kong"',
        'incategory:"Neon signs at night"',
        'incategory:"Streets at night"',
        'incategory:"Pedestrian crossings at night"',
    ),
}

EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "map of",
    "locator map",
    "diagram",
    "chart",
    "graph",
    "logo",
    "icon",
    "stamp",
    "postage",
    "coin",
    "banknote",
    "flag of",
    "coat of arms",
    "emblem",
    "document",
    "newspaper",
    "poster",
    "menu",
    "brochure",
    "christmas card",
    "greeting card",
    "postcard",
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
    "restroom",
    "shutterstock",
    "watermark",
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
    max_retries: int = 6,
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
                        for transient in (
                            "too-busy",
                            "maxlag",
                            "ratelimited",
                            "backend-error",
                            "timeout",
                            "dbquery",
                        )
                    ):
                        wait_s = min(18.0, (1.5 * (2**attempt)) + random.uniform(0.2, 0.9))
                        time.sleep(wait_s)
                        continue
                    return None
                return payload

            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after and retry_after.strip().isdigit():
                    base_wait = float(retry_after.strip())
                else:
                    base_wait = 1.5 * (2**attempt)
                time.sleep(min(24.0, base_wait + random.uniform(0.2, 0.95)))
                continue
            return None
        except requests.RequestException:
            time.sleep(min(16.0, (1.2 * (2**attempt)) + random.uniform(0.15, 0.65)))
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
            "copyrighted free use",
        )
    ):
        return False, "", ""

    low_short = lic_short.lower()
    is_cc = (
        low_short.startswith("cc ")
        or low_short.startswith("cc-")
        or low_short in {"cc0", "cc-zero"}
        or "creativecommons.org/" in lic_url.lower()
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
    if not any(tok in clean_label.lower() for tok in ("cc", "creative commons", "public domain", "pd")):
        clean_label = f"CC ({clean_label})"
    return True, clean_label, lic_url


def is_clean_v23_him_duo_metadata(title: str, categories: list[str], scene_class: str) -> bool:
    """Filter out maps, scans, diagrams, greeting cards, macro specimens, portraits, and off-topic files."""
    blob = f"{title} " + " ".join(categories)
    low_raw = strip_accents_lower(blob)
    if "shutterstock" in low_raw:
        return False

    # Allow architectural window shutters while keeping shutterstock blocked
    scrubbed_blob = re.sub(r"\bshuttered\b|\bshutters?\b", "casement", blob, flags=re.IGNORECASE)
    if scene_class == "mirror_elevator_indoor":
        scrubbed_blob = re.sub(r"\bbathroom\b", "interior", scrubbed_blob, flags=re.IGNORECASE)

    if not is_clean_scene_text(scrubbed_blob):
        return False

    if any(sub in low_raw for sub in EXTRA_EXCLUDE_SUBSTRINGS):
        return False

    if any(
        bad in low_raw
        for bad in (
            "official portrait",
            "headshot",
            "mugshot",
            "press conference",
            "passport",
            "autograph",
            "bowl of",
            "plate of",
            "raw meat",
            "isolated on white",
            "white background",
        )
    ):
        return False

    if scene_class == "night_city" and any(sub in low_raw for sub in NIGHT_FESTIVE_OVERLAP_SUBSTRINGS):
        return False
    if scene_class in {"rooftop_skyline", "railing_balcony"} and any(
        sub in low_raw for sub in ROOFTOP_RAILING_BAD_SUBSTRINGS
    ):
        return False
    if scene_class == "cafe_table" and any(
        bad in low_raw for bad in ("aircraft", "cockpit", "hospital", "prison", "jail")
    ):
        return False
    if scene_class == "indoor_window" and any(
        bad in low_raw for bad in ("aircraft", "airplane", "cockpit", "bus window", "car window", "prison", "jail")
    ):
        return False
    if scene_class == "doorway_shopfront" and any(
        bad in low_raw for bad in ("prison", "jail", "bunker", "demolition")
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


def passes_v23_him_duo_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Ensure natural photographic dynamic range, color fidelity, and scene-consistent optics."""
    h, w = bgr.shape[:2]
    if min(h, w) < MIN_DECODED_SIDE:
        return False
    aspect = float(w) / float(h)
    if not (0.42 <= aspect <= 2.40):
        return False

    if float(np.std(bgr)) < 18.0:
        return False

    # Reject white-background isolated product cutouts
    white_frac = float(np.mean(np.all(bgr >= 246, axis=2)))
    if white_frac > 0.19:
        return False

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    mean_sat = float(sat.mean())
    luma = compute_mean_luma(bgr)

    black_frac = float(np.mean(np.all(bgr <= 6, axis=2)))
    if scene_class == "night_city":
        if black_frac > 0.72:
            return False
        p98 = float(np.percentile(val, 98))
        top_luma = float(val[: max(1, h // 3), :].mean())
        return 0.045 <= luma <= 0.64 and top_luma <= 0.76 and p98 >= 0.42 and mean_sat >= 0.048

    max_black = 0.50 if scene_class in {"cafe_table", "indoor_window", "rooftop_skyline", "railing_balcony"} else 0.38
    if black_frac > max_black:
        return False

    p95 = float(np.percentile(val, 95))
    if scene_class in {"rooftop_skyline", "railing_balcony"}:
        return 0.08 <= luma <= 0.91 and p95 >= 0.38 and mean_sat >= 0.036

    if scene_class in {"cafe_table", "indoor_window", "bookstore_workspace"}:
        return 0.08 <= luma <= 0.91 and p95 >= 0.36 and mean_sat >= 0.032

    min_sat = (
        0.026
        if scene_class in {"mirror_elevator_indoor", "ledge_bench", "tree_pole_pillar"}
        else 0.038
    )
    if mean_sat < min_sat:
        return False

    return 0.12 <= luma <= 0.91 and p95 >= 0.38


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
    for sid_field in ("source_image_id", "unique_key"):
        sid = str(rec.get(sid_field, ""))
        if sid.startswith(("coco_", "sun397_")):
            continue
        m = re.search(r"(?:cc_|commons:|_)(\d{4,12})$", sid)
        if m:
            return int(m.group(1))
        m2 = re.search(r"(\d{5,12})$", sid)
        if m2:
            return int(m2.group(1))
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
    """Load `commons_pageid`, `sha1`, and 64-bit `dHash` across ALL SIX prior TIGRIS indices + shards + manifests."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes: set[int] = set()

    candidate_jsonl_paths = [
        # 1. raw_index
        data_dir / "open_media" / "raw_index.jsonl",
        data_dir / "raw_index.jsonl",
        data_dir / "open_media" / "attribution.jsonl",
        # 2. v18_scenic
        data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl",
        # 3. v19_holiday
        data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl",
        # 4. v20_merged_1000plus (+ v20 shards)
        data_dir / "open_media" / "v20_merged_1000plus_index.jsonl",
        data_dir / "open_media" / "v20_shard_festive" / "shard_festive_index.jsonl",
        data_dir / "open_media" / "v20_shard_night_beach" / "shard_night_beach_index.jsonl",
        data_dir / "open_media" / "v20_shard_urban_scenic" / "shard_urban_scenic_index.jsonl",
        # 5. v21_merged_1000plus (+ v21 shards)
        data_dir / "open_media" / "v21_merged_1000plus_index.jsonl",
        data_dir / "open_media" / "v21_shard_a" / "shard_v21_a_index.jsonl",
        data_dir / "open_media" / "v21_shard_b" / "shard_v21_b_index.jsonl",
        # 6. v22_merged_2500plus (+ v22 shards)
        data_dir / "open_media" / "v22_merged_2500plus_index.jsonl",
        data_dir / "open_media" / "v22_shard_multiprop" / "shard_v22_multiprop_index.jsonl",
        data_dir / "open_media" / "v22_shard_lighting" / "shard_v22_lighting_index.jsonl",
        data_dir / "open_media" / "v22_shard_tet_vn" / "shard_v22_tet_vn_index.jsonl",
        data_dir / "open_media" / "v22_shard_coastal" / "shard_v22_coastal_index.jsonl",
    ]

    files_to_hash: list[Path] = []
    seen_disk_paths: set[Path] = set()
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

            # Hash disk image whenever any fingerprint is missing OR for comprehensive disk verification
            if dh1 is None or dh2 is None or not sha1_str:
                for rel_key in ("image_rel_path", "rel_path", "file"):
                    rel_val = str(rec.get(rel_key) or "").strip()
                    if not rel_val:
                        continue
                    disk_p = (
                        (data_dir / "open_media" / rel_val)
                        if rel_key == "file"
                        else (data_dir / rel_val)
                    )
                    if not disk_p.is_file():
                        disk_p = data_dir / "open_media" / rel_val
                    if disk_p.is_file() and disk_p not in seen_disk_paths:
                        seen_disk_paths.add(disk_p)
                        files_to_hash.append(disk_p)

    # Also include any top-up images cached under open_media/v20_topup, v21_topup, or v22_topup (read-only)
    for topup_sub in ("v20_topup/images", "v21_topup/images", "v22_topup/images"):
        tdir = data_dir / "open_media" / topup_sub
        if tdir.is_dir():
            for p in tdir.glob("*.jpg"):
                m = re.search(r"(\d{5,12})$", p.stem)
                if m:
                    seen_pageids.add(int(m.group(1)))
                if p not in seen_disk_paths:
                    seen_disk_paths.add(p)
                    files_to_hash.append(p)

    # Read-only scan existing manifests for recorded dHashes / pageids so zero cross-split collision can occur
    manifests_dir = data_dir / "manifests"
    for mname in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "test_v18_scenic.jsonl",
        "test_v19_holiday_beach.jsonl",
        "test_v20_1000plus_holdout.jsonl",
        "test_v21_1000plus_holdout.jsonl",
        "test_v22_hard_holdout.jsonl",
    ):
        mpath = manifests_dir / mname
        if not mpath.is_file():
            continue
        for line in mpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = str(rec.get("source_image_id", ""))
            if sid.startswith("v23_"):
                continue
            pid = _parse_pageid(rec)
            if pid is not None:
                seen_pageids.add(pid)
            dh = _parse_hex_dhash(rec.get("dhash_hex") or rec.get("dhash"))
            if dh is not None:
                seen_dhashes.add(dh)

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

    if files_to_hash:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for sha, dh_full, dh_crop in pool.map(_hash_disk_file, files_to_hash):
                if sha:
                    seen_sha1s.add(sha)
                if dh_full is not None:
                    seen_dhashes.add(dh_full & 0xFFFFFFFFFFFFFFFF)
                if dh_crop is not None:
                    seen_dhashes.add(dh_crop & 0xFFFFFFFFFFFFFFFF)

    LOGGER.info(
        "Loaded 6-index dedup baseline (raw + v18 + v19 + v20 + v21 + v22) from %d index files (+ manifests): "
        "%d pageids, %d sha1s, %d 64-bit dHashes (hashed %d disk files)",
        loaded_files,
        len(seen_pageids),
        len(seen_sha1s),
        len(seen_dhashes),
        len(files_to_hash),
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
        max_retries=6,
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
        if not is_clean_v23_him_duo_metadata(title, cats, scene_class):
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
        if not (0.43 <= orig_aspect <= 2.35):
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
    ordered = sorted(records, key=lambda r: (str(r["scene_class"]), int(r["commons_pageid"])))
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
    min_required: int = MIN_TOTAL_SHARD_PHOTOS,
) -> dict[str, Any]:
    """Audit every cached JPEG on disk and verify zero overlap / zero near-duplicates against all 6 prior indices."""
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
    assigned_scenes = set(V23_HIM_DUO_TARGETS)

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

        assert sc in valid_scenes and sc in assigned_scenes, f"Invalid scene_class {sc}"
        assert sid not in seen_sids, f"Duplicate source_image_id {sid}"
        assert pid not in prior_pageids and pid not in shard_pids, f"Duplicate commons_pageid {pid}"
        assert sha1 not in prior_sha1s and sha1 not in shard_sha1s, f"Duplicate sha1 {sha1}"
        assert str(rec.get("license", "")).strip(), f"Empty license for {sid}"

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

    # Clean up any unreferenced orphan JPEGs in v23_shard_him_duo/images/
    referenced_names = {Path(str(r["image_rel_path"])).name for r in records}
    img_dir = index_path.parent / "images"
    for f in img_dir.glob("*.jpg"):
        if f.name not in referenced_names:
            f.unlink(missing_ok=True)

    by_scene_counter = Counter(str(r["scene_class"]) for r in records)
    for sc, floor_cnt in V23_HIM_DUO_MIN_FLOORS.items():
        assert by_scene_counter[sc] >= floor_cnt, (
            f"Scene '{sc}' below floor: expected >= {floor_cnt}, got {by_scene_counter[sc]}"
        )

    by_scene = dict(sorted(by_scene_counter.items()))
    return {
        "shard": SHARD_DIR_NAME,
        "total_unique_cc_photos": len(records),
        "by_scene": by_scene,
        "min_dhash_hamming_vs_prior": min_hamming_vs_prior,
        "min_dhash_hamming_internal": min_hamming_internal,
        "index_path": str(index_path),
    }


def harvest_v23_him_duo_props(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_total_target: int = MIN_TOTAL_SHARD_PHOTOS,
) -> dict[str, Any]:
    """Harvest and cache >= 1,050 unique CC 640px Wikimedia Commons photos for v23 HIM/DUO & Prop Shard."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    for sc in V23_HIM_DUO_TARGETS:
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
            if (
                bgr is None
                or min(bgr.shape[:2]) < MIN_DECODED_SIDE
                or max(bgr.shape[:2]) > THUMB_TARGET_MAX_SIDE
            ):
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
    api_limiter = PoliteRateLimiter(min_interval_sec=0.25)
    dl_limiter = PoliteRateLimiter(min_interval_sec=0.13)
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
            max_retries=5,
            timeout=16.0,
            expect_json=False,
        )
        if not isinstance(resp, requests.Response) or not resp.content:
            return None
        prepared = _prepare_640_jpeg_bytes(resp.content)
        if prepared is None:
            return None
        final_bytes, decoded_bgr, raw_sha1 = prepared
        if not passes_v23_him_duo_optical_gate(decoded_bgr, str(cand["scene_class"])):
            return None
        return cand, final_bytes, decoded_bgr, raw_sha1

    queried_pageids: set[int] = set(seen_pageids)

    for scene_class, target_cnt in V23_HIM_DUO_TARGETS.items():
        if counts_by_scene[scene_class] >= target_cnt:
            LOGGER.info(
                "Scene '%s' already at target (%d/%d)",
                scene_class,
                counts_by_scene[scene_class],
                target_cnt,
            )
            continue

        queries = V23_HIM_DUO_QUERIES[scene_class]
        exhausted_queries: set[str] = set()
        for offset in (0, 50, 100, 150, 200):
            if counts_by_scene[scene_class] >= target_cnt:
                break
            for q in queries:
                if q in exhausted_queries:
                    continue
                need_now = target_cnt - counts_by_scene[scene_class]
                if need_now <= 0:
                    break

                batch_cands, next_off = search_commons_candidates_for_query(
                    session=api_session,
                    api_limiter=api_limiter,
                    query=q,
                    scene_class=scene_class,
                    seen_pageids=queried_pageids,
                    gsroffset=offset,
                )
                if next_off is None:
                    exhausted_queries.add(q)
                if not batch_cands:
                    continue

                for c in batch_cands:
                    queried_pageids.add(int(c["commons_pageid"]))

                max_to_try = min(len(batch_cands), max(16, int(need_now * 2.2)))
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

                        sid = f"v23_cc_{pid}"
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
                        actual_disk_sha1 = hashlib.sha1(out_path.read_bytes()).hexdigest()
                        if actual_disk_sha1 in seen_sha1s:
                            out_path.unlink(missing_ok=True)
                            continue
                        disk_dhash = compute_dhash_bgr(verify_bgr)
                        disk_dhash_224 = compute_dhash_bgr(_crop_and_resize_224(verify_bgr))
                        if (
                            _min_hamming_u64(disk_dhash, pool_u64) < MIN_DHASH_HAMMING
                            or _min_hamming_u64(disk_dhash_224, pool_u64) < MIN_DHASH_HAMMING
                        ):
                            out_path.unlink(missing_ok=True)
                            continue

                        seen_pageids.add(pid)
                        seen_sha1s.add(actual_disk_sha1)
                        seen_sha1s.add(raw_sha1)
                        all_dhashes_list.append(disk_dhash)
                        if disk_dhash_224 != disk_dhash:
                            all_dhashes_list.append(disk_dhash_224)
                        pool_u64 = np.array(all_dhashes_list, dtype=np.uint64)

                        accepted_records.append(
                            {
                                "source_image_id": sid,
                                "source_dataset": SOURCE_DATASET_TAG,
                                "shard": SHARD_DIR_NAME,
                                "shard_origin": SHARD_DIR_NAME,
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
                                "sha1": actual_disk_sha1,
                                "dhash_hex": format_dhash_hex(disk_dhash),
                                "dhash_224_hex": format_dhash_hex(disk_dhash_224),
                                "image_rel_path": rel_path,
                            }
                        )
                        counts_by_scene[scene_class] += 1
                        if len(accepted_records) % 25 == 0:
                            _write_shard_index(index_path, accepted_records)
                            LOGGER.info(
                                "Checkpoint: %d unique CC photos saved so far (%s: %d/%d)",
                                len(accepted_records),
                                scene_class,
                                counts_by_scene[scene_class],
                                target_cnt,
                            )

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
    parser = argparse.ArgumentParser(
        description="Harvest v23 HIM/DUO & High-Affordance Prop Creative Commons 640px photos."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--min-target", type=int, default=MIN_TOTAL_SHARD_PHOTOS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        prior_pageids, prior_sha1s, prior_dhashes = load_existing_dedup_state(args.data_dir)
        index_path = Path(args.data_dir) / SHARD_REL_DIR / SHARD_INDEX_FILENAME
        audit = verify_shard_integrity(
            data_dir=Path(args.data_dir),
            index_path=index_path,
            prior_pageids=prior_pageids,
            prior_sha1s=prior_sha1s,
            prior_dhashes=prior_dhashes,
            min_required=args.min_target,
        )
    else:
        audit = harvest_v23_him_duo_props(data_dir=args.data_dir, min_total_target=args.min_target)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
