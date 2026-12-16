"""Stage 1c v22 Shard Tet/VN Harvester: Vietnamese & SE/East Asian Cultural, Tet & Street Architecture Commons Photos.

Harvests and caches ~690 (strictly >= 625) brand-new unique Creative Commons / Public Domain 640px
photographs from Wikimedia Commons (`iiurlwidth=640`, `generator=search`, `gsrnamespace=6`,
`gsrlimit=50`, polite `User-Agent`, max 2-3 download threads with jittered exponential backoff on
429/503 and MediaWiki CirrusSearch busy errors) into `ml-training/data/open_media/v22_shard_tet_vn/`:
  - `images/v22_cc_<commons_pageid>.jpg` (`min(width, height) >= 256`, `max(width, height) <= 640`)
  - `shard_v22_tet_vn_index.jsonl`

Covers the 4 Vietnamese & Southeast/East Asian cultural, Tet, and street architecture buckets:
  1. `festive_holiday_tet` (~165+, target 182): Tet Nguyen Dan flower streets (Nguyen Hue / Hanoi flower
     markets / regional Vietnamese flower villages), Buddhist pagoda & temple courtyards, red couplets &
     spiral incense coils, Lunar New Year decorations in Vietnam/Taiwan/Singapore/Malaysia/HK/Chinatown,
     plum/apricot/kumquat pots.
  2. `wall_facade` (60), `doorway_shopfront` (58), `corridor_arch` (58) [sum=176, ~160+]: Hoi An ancient
     town yellow walls, Hanoi Old Quarter shophouses, Hue imperial wooden corridors, Saigon colonial
     arcades, temple gates (`tam quan`), Peranakan & Taiwanese/East Asian heritage shophouses.
  3. `cafe_table` (56), `ledge_bench` (54), `stairs_steps` (56) [sum=166, ~150+]: Vietnamese street coffee
     stools, kopitiam & Asian teahouse wooden tables/benches, heritage apartment stone/tile stairs,
     pagoda & courtyard steps.
  4. `vehicle_motorbike_side` (56), `tree_pole_pillar` (54), `street_walkway` (56) [sum=166, ~150+]:
     Saigon/Hanoi sidewalk motorbikes, cyclo/trishaw/bicycles, banyan & tamarind street trees, utility
     poles on Asian alleys, narrow heritage pedestrian lanes.

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming
distance `< 8` rejected on both 640px thumbnails and 224x224 crops) against ALL FIVE prior indices:
  1. `ml-training/data/raw_index.jsonl` (& `open_media/raw_index.jsonl`, `open_media/attribution.jsonl`)
  2. `ml-training/data/open_media/v18_pinterest_scenic/v18_scenic_index.jsonl` (& `v18_scenic/v18_scenic_index.jsonl`)
  3. `ml-training/data/open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
  4. `ml-training/data/open_media/v20_merged_1000plus_index.jsonl` (+ v20 shards)
  5. `ml-training/data/open_media/v21_merged_1000plus_index.jsonl` (+ v21 shards & existing manifests)
and all previously accepted images within `v22_shard_tet_vn`.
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

# Fixed 22 scene taxonomy (kept self-contained alongside optional import check so concurrent
# taxonomy pose expansion on `models/tigris_director_net.py` never causes a transient import race).
FALLBACK_SCENE_CLASSES: tuple[str, ...] = (
    "cafe_table",
    "stairs_steps",
    "ledge_bench",
    "railing_balcony",
    "street_walkway",
    "wall_facade",
    "park_foliage",
    "waterfront_beach",
    "indoor_window",
    "corridor_arch",
    "night_city",
    "open_plaza",
    "tree_pole_pillar",
    "doorway_shopfront",
    "vehicle_motorbike_side",
    "crosswalk_intersection",
    "garden_flowers",
    "rooftop_skyline",
    "mirror_elevator_indoor",
    "bookstore_workspace",
    "mountain_scenic_view",
    "festive_holiday_tet",
)

try:
    from models.tigris_director_net import SCENE_CLASSES as _MODEL_SCENE_CLASSES

    SCENE_CLASSES: tuple[str, ...] = tuple(_MODEL_SCENE_CLASSES)
except Exception:
    SCENE_CLASSES = FALLBACK_SCENE_CLASSES

_vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")
is_clean_scene_text = _vn_mod.is_clean_scene_text
strip_accents_lower = _vn_mod.strip_accents_lower

LOGGER = ElapsedLogger("tigris.data_synth.v22_shard_tet_vn")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchHarvester/22.0 "
    "(https://github.com/loctandev/tigriscam; tet-vn-cultural-v22c@tigriscam.local) "
    "python-requests"
)

MAX_DOWNLOAD_THREADS = 3
THUMB_TARGET_MAX_SIDE = 640
MIN_DECODED_SIDE = 256
JPEG_SAVE_QUALITY = 92
MAX_FALLBACK_ORIGINAL_BYTES = 3_500_000
MIN_DHASH_HAMMING = 8
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

SHARD_REL_DIR = "open_media/v22_shard_tet_vn"
SHARD_INDEX_FILENAME = "shard_v22_tet_vn_index.jsonl"
SOURCE_DATASET_TAG = "v22_wikimedia_shard_tet_vn"

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Balanced targets across the 4 cultural / Tet / street architecture buckets (total = 690 >= 625 floor)
V22_TET_VN_TARGETS: dict[str, int] = {
    # Bucket 1 (~165 requested -> 182 target)
    "festive_holiday_tet": 182,
    # Bucket 2 (~160 requested -> 176 target)
    "wall_facade": 60,
    "doorway_shopfront": 58,
    "corridor_arch": 58,
    # Bucket 3 (~150 requested -> 166 target)
    "cafe_table": 56,
    "ledge_bench": 54,
    "stairs_steps": 56,
    # Bucket 4 (~150 requested -> 166 target)
    "vehicle_motorbike_side": 56,
    "tree_pole_pillar": 54,
    "street_walkway": 56,
}

# Minimum per-bucket floors matching the brief proportions
BUCKET_SPECS: dict[str, tuple[tuple[str, ...], int]] = {
    "bucket_1_festive_tet": (("festive_holiday_tet",), 155),
    "bucket_2_heritage_arch": (("wall_facade", "doorway_shopfront", "corridor_arch"), 150),
    "bucket_3_cafe_bench_stairs": (("cafe_table", "ledge_bench", "stairs_steps"), 140),
    "bucket_4_motorbike_tree_street": (("vehicle_motorbike_side", "tree_pole_pillar", "street_walkway"), 140),
}

# Orthogonal Vietnamese & Southeast/East Asian cultural, Tet, and street architecture search queries
V22_TET_VN_QUERIES: dict[str, tuple[str, ...]] = {
    "festive_holiday_tet": (
        '"Nguyen Hue" Tet Saigon',
        "duong hoa Nguyen Hue",
        '"Tao Dan" spring flower festival',
        "hoi hoa xuan Tao Dan",
        '"Quang Ba" flower market Hanoi',
        '"Nhat Tan" peach blossom Hanoi',
        '"Phu Thuong" peach garden Hanoi',
        '"Tay Tuu" flower village Hanoi',
        '"Cho Lach" flower Tet Vietnam',
        '"Cai Mon" flower village Vietnam',
        '"Can Tho" Tet flower street',
        '"Da Nang" Tet flower street',
        '"Hue" Tet festival decorations',
        '"Hai Phong" Tet flower market',
        '"Vung Tau" Tet flower street',
        '"Bien Hoa" Tet flower street',
        '"My Tho" Tet flower street',
        '"Nha Trang" Tet decorations',
        '"Da Lat" spring flower festival',
        "hoa mai vang Tet Vietnam",
        "yellow apricot blossom pot Tet",
        "kumquat pot Tet Vietnam",
        "peach blossom market Hanoi",
        "plum blossom pot Lunar New Year",
        "incense coils temple Vietnam",
        "spiral incense coils temple",
        '"Thien Hau" temple incense Saigon',
        '"Ngoc Son" temple courtyard Hanoi',
        '"Vinh Nghiem" pagoda courtyard Saigon',
        '"Giac Lam" pagoda Saigon',
        '"Bai Dinh" pagoda courtyard Vietnam',
        '"Linh Ung" pagoda courtyard Da Nang',
        '"Linh Phuoc" pagoda Da Lat',
        '"Thien Mu" pagoda courtyard Hue',
        '"Buu Long" pagoda Saigon',
        '"Tran Quoc" pagoda courtyard Hanoi',
        '"Phuc Kien" assembly hall Hoi An',
        "Fujian Assembly Hall Hoi An lanterns",
        "Cantonese Assembly Hall Hoi An courtyard",
        "ong do calligraphy Tet Vietnam",
        "red couplets Lunar New Year doorway",
        "chunlian red couplets Taiwan",
        "spring couplets Chinese New Year door",
        "Longshan Temple Taipei lanterns",
        "Dalongdong Baoan Temple Taipei",
        "Fo Guang Shan Lunar New Year lanterns",
        "Tainan Shennong Street red lanterns",
        "Lukang天后宮 temple lanterns Taiwan",
        "Lukang temple courtyard incense Taiwan",
        "Sanfong Temple Kaohsiung red lanterns",
        "Buddha Tooth Relic Temple lanterns Singapore",
        "Thian Hock Keng temple courtyard Singapore",
        "River Hongbao Singapore Lunar New Year",
        "Chinatown Singapore Lunar New Year decorations",
        "Thean Hou Temple Kuala Lumpur red lanterns",
        "Cheng Hoon Teng temple Melaka lanterns",
        "Jonker Walk Melaka Chinese New Year",
        "Man Mo Temple incense coils Hong Kong",
        "Wong Tai Sin Temple Lunar New Year incense",
        "Victoria Park Lunar New Year flower market Hong Kong",
        "A-Ma Temple Macau incense coils",
        "Senado Square Macau Chinese New Year",
        "Nagasaki Lantern Festival Chinatown",
        "Kobe Nankinmachi Lunar New Year",
        "Binondo Manila Chinese New Year lanterns",
        "Glodok Jakarta Imlek lanterns",
        "kumquat trees Chinese New Year flower market",
        "mandarin orange pots Chinese New Year",
        "pussy willow Lunar New Year market",
        "narcissus pot Lunar New Year",
    ),
    "wall_facade": (
        "Hoi An wall",
        "Hoi An facade",
        "Hanoi facade",
        "Saigon colonial building",
        "Hue building wall",
        "shophouse Penang",
        "shophouse Melaka",
        "shophouse Singapore",
        "Peranakan shophouses",
        "Joo Chiat shophouses",
        "Phuket Old Town",
        "Dadaocheng Taipei",
        "Sanxia Old Street",
        "Lukang Old Street",
        "Macau yellow building",
        "Taipa Village Macau",
        "Ipoh shophouses",
        "Kawagoe kurazukuri",
        "Kurashiki Bikan wall",
        "Bukchon Hanok wall",
        "yellow wall Vietnam",
        "shophouse facade Asia",
        "brick wall Taipei",
        "stucco wall Vietnam",
        "colonial villa Vietnam",
        "Hoi An ancient town yellow wall",
        "Tran Phu street Hoi An facade",
        "Nguyen Thai Hoc street Hoi An",
        "Bach Dang Hoi An shophouses",
        "Hoi An moss tile roof yellow wall",
        "Hoi An bougainvillea yellow wall",
        "Hanoi Old Quarter tube house facade",
        "Hang Bac street Hanoi shophouses",
        "Hang Gai street Hanoi facade",
        "Ta Hien street Hanoi shophouse",
        "Hang Dao street Hanoi facade",
        "Ma May heritage house Hanoi",
        "Phan Dinh Phung Hanoi yellow colonial",
        "French Quarter Hanoi villa facade",
        "Saigon colonial yellow building facade",
        "Dong Khoi street Saigon facade",
        "Cho Lon shophouse facade Saigon",
        "Hai Thuong Lan Ong Cho Lon facade",
        "Hue colonial building yellow wall",
        "Da Lat French villa wall",
        "George Town Penang shophouse wall",
        "Armenian Street Penang heritage wall",
        "Muntri Street Penang shophouse facade",
        "Heeren Street Melaka shophouse facade",
        "Joo Chiat Peranakan shophouse facade",
        "Koon Seng Road Peranakan shophouses",
        "Blair Plain Singapore shophouse facade",
        "Emerald Hill Singapore Peranakan facade",
        "Kampong Glam colorful shophouse wall",
        "Ipoh Old Town heritage shophouse wall",
        "Kuching shophouse heritage facade",
        "Dadaocheng Taipei brick shophouse facade",
        "Sanxia Old Street red brick facade",
        "Daxi Old Street baroque facade Taiwan",
        "Hukou Old Street brick facade Taiwan",
        "Lukang Old Street brick wall Taiwan",
        "Taipa Village Macau pastel facade",
        "Coloane Village Macau yellow wall",
        "Phuket Old Town Thalang Road shophouse",
        "Soi Romanee Phuket colorful shophouses",
        "Luang Prabang heritage shophouse facade",
        "Battambang colonial shophouse facade",
        "Kawagoe kurazukuri clay wall facade",
        "Kurashiki Bikan white wall tile",
        "Bukchon Hanok stone tile wall Seoul",
    ),
    "doorway_shopfront": (
        "wooden door Vietnam",
        "Hoi An door",
        "Hoi An shop",
        "Hanoi shop",
        "Hanoi Old Quarter shop",
        "Saigon shop",
        "temple gate Vietnam",
        "pagoda gate Vietnam",
        "wooden door temple",
        "red door temple",
        "Penang door",
        "Penang shopfront",
        "Melaka door",
        "Singapore shophouse door",
        "Taipei shop",
        "Dihua Street shop",
        "Tainan shop",
        "Hong Kong shopfront",
        "Bangkok shop",
        "Chiang Mai door",
        "Hanok gate Seoul",
        "Insadong shop",
        "Jeonju Hanok gate",
        "Kyoto shop entrance",
        "Takayama shop",
        "Kanazawa wooden door",
        "Lijiang shop",
        "Pingyao shop",
        "Suzhou shop",
        "shophouse entrance",
        "Hoi An wooden shopfront lanterns",
        "Hoi An tailor shopfront wooden",
        "Hanoi Old Quarter shop entrance",
        "Hang Ma shopfront Hanoi",
        "Hang Buom shophouse entrance Hanoi",
        "Lan Ong herbal shopfront Hanoi",
        "Cho Lon traditional shopfront Saigon",
        "Vietnam heritage wooden double door",
        "Hue garden house wooden gate",
        "George Town Penang wooden doorway",
        "Melaka Peranakan wooden front door",
        "pintu pagar Peranakan doorway",
        "Chinatown Singapore shophouse wooden door",
        "Tiong Bahru shopfront entrance",
        "Arab Street Singapore shopfront entrance",
        "Dihua Street Taipei traditional shopfront",
        "Lukang Old Street wooden doorway Taiwan",
        "Tainan traditional wooden shop entrance",
        "Sheung Wan traditional shopfront Hong Kong",
        "Tai O stilt house shop entrance",
        "Macau traditional shopfront street",
        "Songwat Road Bangkok heritage shopfront",
        "Talat Noi Bangkok wooden doorway",
        "Chiang Mai wooden shopfront entrance",
        "Luang Prabang wooden doorway temple",
        "Ikseon-dong hanok shopfront Seoul",
        "Insadong traditional tea shop entrance",
        "Jeonju Hanok Village wooden gate",
        "Kanazawa Higashi Chaya wooden lattice door",
        "Takayama Sanmachi wooden shopfront",
        "Narai-juku wooden shop entrance",
        "Uji tea shop noren entrance",
        "Pingyao ancient city wooden shopfront",
        "Lijiang old town wooden shop doorway",
        "Wuzhen water town wooden shopfront",
        "Suzhou Pingjiang Road shop entrance",
        "Chinese temple red wooden double doors",
        "Buddhist temple carved wooden door Vietnam",
        "ancestral hall wooden doorway Vietnam",
        "heritage shophouse timber door Penang",
    ),
    "corridor_arch": (
        "Hue Imperial City wooden corridor",
        "Forbidden Purple City Hue corridor",
        "Dai Noi Hue red wooden corridor",
        "Tu Duc tomb wooden pavilion corridor",
        "Minh Mang tomb courtyard gate Hue",
        "Khai Dinh tomb archway courtyard",
        "Temple of Literature Hanoi gate courtyard",
        "tam quan gate pagoda Vietnam",
        "three-arched temple gate Vietnam",
        "Saigon Central Post Office arched arcade",
        "Ho Chi Minh City Museum colonial corridor",
        "Fine Arts Museum Saigon yellow corridor",
        "Hanoi Opera House arched colonnade",
        "National Museum History Hanoi yellow arches",
        "five foot way Penang shophouse corridor",
        "five foot way Singapore shophouse arcade",
        "five foot way Melaka covered walkway",
        "Ipoh shophouse covered five foot way",
        "Raffles Hotel Singapore arched veranda",
        "Dadaocheng Taipei brick arcade walkway",
        "Sanxia Old Street red brick arches corridor",
        "Hukou Old Street arched brick colonnade",
        "Daxi Old Street covered arcade Taiwan",
        "Kinmen shophouse qilou arcade",
        "Guangzhou qilou arcade covered sidewalk",
        "Haikou qilou arched arcade street",
        "Xiamen Zhongshan Road qilou arcade",
        "Quanzhou qilou covered corridor",
        "Summer Palace Beijing painted long corridor",
        "Suzhou garden covered corridor courtyard",
        "Yu Garden Shanghai covered wooden corridor",
        "Confucius Temple Tainan covered corridor",
        "Gyeongbokgung palace wooden pillar corridor",
        "Changdeokgung palace wooden corridor",
        "Jongmyo shrine wooden corridor Seoul",
        "Fushimi Inari torii corridor walkway",
        "Nanzen-ji brick aqueduct arches Kyoto",
        "Wat Pho Bangkok covered temple corridor",
        "Wat Phra Kaew covered gallery corridor",
        "Wat Benchamabophit courtyard gallery corridor",
    ),
    "cafe_table": (
        "Vietnam coffee",
        "ca phe Vietnam",
        "Hanoi coffee",
        "Saigon coffee",
        "Hoi An cafe",
        "egg coffee Hanoi",
        "iced coffee Vietnam",
        "kopitiam Singapore",
        "kopitiam Penang",
        "coffee shop Penang",
        "Ipoh coffee shop",
        "cha chaan teng",
        "teahouse Taiwan",
        "Jiufen teahouse",
        "Taipei cafe",
        "Chengdu teahouse",
        "Chinese teahouse table",
        "Bangkok cafe",
        "Chiang Mai cafe",
        "Seoul hanok cafe",
        "Kyoto cafe",
        "matcha table Kyoto",
        "outdoor tea table",
        "wooden tea table",
        "Vietnamese iced coffee table",
        "ca phe sua da cup table",
        "egg coffee Hanoi cup table",
        "sidewalk coffee stools Hanoi",
        "street coffee plastic stools Vietnam",
        "Vietnam sidewalk coffee chairs",
        "Saigon cafe balcony wooden table",
        "Hoi An riverside cafe tables chairs",
        "Vietnam garden cafe wooden table",
        "Hanoi sidewalk tea stall stools",
        "kopitiam marble table wooden chairs",
        "Singapore kopitiam coffee table",
        "Penang coffee shop marble table chairs",
        "Ipoh white coffee shop table",
        "Melaka cafe wooden table chairs",
        "cha chaan teng booth table Hong Kong",
        "Taiwan teahouse wooden table tea set",
        "Jiufen teahouse wooden table terrace",
        "Maokong teahouse wooden table Taipei",
        "Dadaocheng cafe wooden table Taipei",
        "Tainan courtyard cafe wooden chairs",
        "Chengdu park bamboo chairs tea table",
        "Hangzhou teahouse wooden table courtyard",
        "Bangkok canal cafe wooden table",
        "Chiang Mai wooden cafe patio chairs",
        "Luang Prabang Mekong cafe tables",
        "Seoul hanok cafe wooden table courtyard",
        "Ikseon-dong cafe courtyard table",
        "Kyoto machiya cafe wooden table",
        "Kamakura garden cafe wooden table",
        "outdoor bamboo tea table chairs Asia",
        "low wooden coffee table rattan stools",
        "tropical courtyard cafe wooden chairs",
        "iced milk coffee glass wooden table",
    ),
    "ledge_bench": (
        "Hoan Kiem bench",
        "park bench Hanoi",
        "park bench Vietnam",
        "stone bench courtyard",
        "stone bench China",
        "garden bench Suzhou",
        "wooden bench temple",
        "wooden bench Japan",
        "park bench Tokyo",
        "park bench Kyoto",
        "park bench Hong Kong",
        "waterfront bench Hong Kong",
        "promenade bench Singapore",
        "park bench Singapore",
        "park bench Taipei",
        "Tamsui promenade",
        "park bench Seoul",
        "Cheonggyecheon seating",
        "park bench Bangkok",
        "wooden bench garden Asia",
        "seawall promenade Asia",
        "Hoan Kiem Lake park bench Hanoi",
        "West Lake Hanoi promenade bench",
        "Lenin Park Hanoi wooden bench",
        "Bach Dang wharf Saigon bench",
        "Tao Dan park bench Saigon",
        "Perfume River Hue promenade bench",
        "Han River Da Nang promenade bench",
        "Hoi An riverside bench",
        "temple courtyard stone bench Asia",
        "Chinese garden stone bench courtyard",
        "Suzhou garden stone bench pavilion",
        "wooden long bench teahouse Asia",
        "bamboo bench courtyard garden",
        "Singapore River promenade bench",
        "Marina Bay promenade wooden bench",
        "Botanic Gardens Singapore wooden bench",
        "Esplanade Penang seawall stone ledge",
        "Tamsui riverfront promenade bench Taiwan",
        "Daan Forest Park bench Taipei",
        "Sun Moon Lake wooden bench Taiwan",
        "Victoria Harbour promenade bench Hong Kong",
        "Tsim Sha Tsui waterfront bench",
        "Kowloon Park bench Hong Kong",
        "Cheonggyecheon stream stone seating ledge",
        "Hangang Park bench Seoul",
        "Deoksugung park wooden bench Seoul",
        "Kamogawa river bank seating Kyoto",
        "Ueno Park wooden bench trees",
        "Hibiya Park wooden bench Tokyo",
        "Imperial Palace Tokyo moat stone bench",
        "Lumphini Park bench Bangkok",
        "Benjakitti Park bench Bangkok",
        "pagoda garden stone bench",
        "stone balustrade seating ledge courtyard",
        "wooden veranda bench traditional house Asia",
    ),
    "stairs_steps": (
        "stone steps Vietnam",
        "pagoda steps Vietnam",
        "Hue palace steps",
        "Khai Dinh stairs",
        "Hang Mua steps",
        "Jiufen stairs",
        "Jiufen steps",
        "temple steps Taiwan",
        "Batu Caves steps",
        "Kek Lok Si steps",
        "Pottinger Street Hong Kong",
        "Ladder Street Hong Kong",
        "Duddell Street steps",
        "Ruins of St Paul steps",
        "Macau stone steps",
        "Chongqing stairs",
        "Seoul alley stairs",
        "Gamcheon stairs Busan",
        "Doi Suthep stairs",
        "Wat Arun steps",
        "shrine steps Japan",
        "Kamakura shrine steps",
        "Nikko stone steps",
        "Fushimi Inari steps",
        "old apartment staircase Saigon",
        "colonial villa stairs Vietnam",
        "Hue imperial palace dragon stone steps",
        "Khai Dinh tomb dragon staircase Hue",
        "Perfume Pagoda stone steps Vietnam",
        "Yen Tu pagoda stone steps Vietnam",
        "Hang Mua stone steps Ninh Binh",
        "Marble Mountains Da Nang stone steps",
        "Linh Ung pagoda dragon stairs",
        "Temple of Literature stone steps",
        "Jiufen stone steps lanterns daytime",
        "Jinguashi stone stairway hillside Taiwan",
        "Fo Guang Shan temple stone steps",
        "Sun Yat-sen Mausoleum stone steps Nanjing",
        "Batu Caves colorful steps Malaysia",
        "Kek Lok Si temple stone steps Penang",
        "Fort Canning Park stone stairs Singapore",
        "Pottinger Street stone slab steps Hong Kong",
        "Ladder Street stone steps Hong Kong",
        "Duddell Street granite steps Hong Kong",
        "Man Mo Temple stone steps Hong Kong",
        "Ruins of St Paul Macau stone staircase",
        "Calcada Macau stone steps",
        "Chongqing hillside stone steps alley",
        "Namsan park stone steps Seoul",
        "Ihwa Mural Village stairs Seoul",
        "Bukchon Hanok alley stone steps",
        "Gamcheon Culture Village alley stairs Busan",
        "Bulguksa temple stone steps Gyeongju",
        "Doi Suthep Naga dragon stairs Chiang Mai",
        "Wat Arun steep tiled steps Bangkok",
        "Phu Si hill temple steps Luang Prabang",
        "Nikko Toshogu mossy stone steps",
        "Kamakura shrine stone steps trees",
        "Onomichi hillside temple stone steps",
        "Kotohira-gu shrine stone steps",
        "Kiyomizu-dera stone steps Kyoto",
        "tiled outdoor stairway heritage building Asia",
    ),
    "vehicle_motorbike_side": (
        "cyclo Vietnam",
        "cyclo Hanoi",
        "xich lo",
        "motorbike Hanoi",
        "motorbikes Saigon",
        "scooter Vietnam",
        "motorcycle Vietnam",
        "Honda Cub Vietnam",
        "bicycle Hanoi",
        "bicycle Hoi An",
        "scooter Hoi An",
        "trishaw Penang",
        "trishaw Melaka",
        "becak Indonesia",
        "scooters Taipei",
        "scooter Taiwan",
        "Gogoro Taiwan",
        "tuk tuk Bangkok",
        "motorbike Bangkok",
        "scooter Chiang Mai",
        "bicycle Tokyo alley",
        "bicycle Kyoto street",
        "scooter Seoul alley",
        "cyclo parked Hanoi street",
        "xich lo Vietnam street",
        "bicycle flower vendor Hanoi street",
        "Hanoi street flower bicycle",
        "motorbike parked Hanoi Old Quarter",
        "motorbikes parked sidewalk Ho Chi Minh City",
        "scooter parked Hoi An yellow wall",
        "Honda Wave parked Vietnam street",
        "Honda Dream motorcycle Vietnam",
        "bicycle parked Hoi An ancient town",
        "motorbikes parked Hue street",
        "scooter parked Da Lat street",
        "trishaw parked Penang heritage street",
        "becak trishaw parked street Indonesia",
        "Melaka trishaw parked street",
        "scooters parked Taipei alley",
        "Gogoro scooter parked Taiwan street",
        "motorcycles parked Tainan alley",
        "scooter parked Kaohsiung sidewalk",
        "scooter parked shophouse Singapore",
        "tuk tuk parked Bangkok street curb",
        "scooter parked Chiang Mai lane",
        "motorbike parked Phnom Penh sidewalk",
        "scooter parked Vientiane street",
        "mamachari bicycle parked Tokyo alley",
        "bicycle parked Kyoto machiya wooden wall",
        "bicycle parked Osaka residential street",
        "delivery scooter parked Seoul alley",
        "Yamaha scooter parked Taipei curb",
        "Sym scooter parked Taiwan sidewalk",
        "Kymco scooter parked Taipei street",
        "bicycles parked outside shophouse Asia",
        "moped parked temple wall Asia",
        "classic Honda Cub parked alley",
    ),
    "tree_pole_pillar": (
        "banyan tree Vietnam",
        "banyan tree temple",
        "banyan tree Taiwan",
        "banyan tree Hong Kong",
        "stone wall tree Hong Kong",
        "street trees Hanoi",
        "street trees Saigon",
        "utility pole Hanoi",
        "electric wires Hanoi",
        "utility pole Saigon",
        "utility pole Bangkok",
        "utility pole Taipei",
        "utility pole Tokyo",
        "utility pole Kyoto",
        "utility pole Osaka",
        "dragon pillar temple",
        "temple pillar Taiwan",
        "wooden pillar temple",
        "red pillar temple",
        "Hue palace pillars",
        "shophouse pillars Penang",
        "stone lantern Kyoto",
        "camphor tree Taiwan",
        "banyan tree roots temple Vietnam",
        "banyan tree courtyard pagoda Vietnam",
        "Phan Dinh Phung street trees Hanoi",
        "Hoan Kiem Lake banyan tree sidewalk",
        "West Lake Hanoi tree trunk walkway",
        "tamarind trees Saigon street sidewalk",
        "mahogany tree trunk Hanoi sidewalk",
        "flamboyant tree trunk street Vietnam",
        "utility pole tangled wires Hanoi",
        "electric pole cables Saigon street",
        "utility pole wires Bangkok street",
        "utility pole wires Chiang Mai lane",
        "concrete utility pole alley Taipei",
        "utility pole Tainan alley street",
        "wooden utility pole alley Kyoto",
        "utility pole street signs Osaka alley",
        "utility pole residential lane Seoul",
        "stone wall banyan trees Hong Kong",
        "Forbes Street wall trees Hong Kong",
        "Rain tree trunk Singapore avenue",
        "Angsana tree trunk sidewalk Penang",
        "carved dragon stone pillar temple Taiwan",
        "red wooden pillar Buddhist temple",
        "lacquered wooden column palace Hue",
        "laterite pillar heritage gate Vietnam",
        "shophouse square pillar five foot way",
        "colonial street lamp post Hanoi",
        "cast iron lamppost Macau square",
        "ancient camphor tree trunk Taiwan shrine",
        "stone lantern pillar shrine walkway Japan",
        "torii wooden pillar shrine walkway",
        "ginkgo tree trunk temple courtyard",
    ),
    "street_walkway": (
        "Hanoi Old Quarter street",
        "Hanoi alley",
        "Saigon alley",
        "Hoi An street",
        "Hue street",
        "Penang street",
        "Armenian Street Penang",
        "Jonker Street Melaka",
        "Haji Lane Singapore",
        "Emerald Hill Singapore",
        "Dihua Street Taipei",
        "Bopiliao Taipei",
        "Tainan alley",
        "Lukang alley",
        "Hong Kong lane",
        "Macau street",
        "Phuket Old Town street",
        "Luang Prabang street",
        "Bukchon Hanok alley",
        "Jeonju Hanok street",
        "Ninenzaka Kyoto",
        "Sannenzaka Kyoto",
        "Higashiyama street Kyoto",
        "Kurashiki street",
        "Pingjiang Road Suzhou",
        "Kuanzhai Alley Chengdu",
        "narrow alley Hanoi Old Quarter",
        "Hanoi alley ngo daytime",
        "Saigon alley hem daytime",
        "Hoi An pedestrian street lanterns daytime",
        "Tran Phu street Hoi An walkway",
        "Hue quiet tree lined street sidewalk",
        "Da Lat hillside street pine sidewalk",
        "Phan Dinh Phung tree lined sidewalk Hanoi",
        "Hoang Dieu boulevard sidewalk trees Hanoi",
        "Dong Khoi sidewalk trees Saigon",
        "Nguyen Van Binh book street Saigon",
        "Armenian Street Penang pedestrian lane",
        "Love Lane Penang shophouse street",
        "Muntri Street Penang sidewalk",
        "Jonker Street Melaka daytime shophouses",
        "Heeren Street Melaka walkway",
        "Haji Lane Singapore colorful street",
        "Ann Siang Hill Singapore shophouse street",
        "Emerald Hill Road pedestrian walkway Singapore",
        "Dihua Street Taipei pedestrian walkway",
        "Bopiliao Historic Block brick street Taipei",
        "Shennong Street Tainan daytime alley",
        "Anping Old Street brick lane Tainan",
        "Lukang Nine Turns Lane brick alley",
        "Sanxia Old Street brick pavement Taiwan",
        "Tai Ping Shan Street sidewalk Hong Kong",
        "Wing Lee Street Hong Kong shophouse lane",
        "Rua da Felicidade Macau street daytime",
        "Taipa Village Macau narrow lane",
        "Thalang Road Phuket Old Town walkway",
        "Luang Prabang quiet street sidewalk temples",
        "Bukchon Hanok Village alley walkway Seoul",
        "Seochon alley lane Seoul daytime",
        "Jeonju Hanok Village paved street",
        "Higashiyama Kyoto paved pedestrian lane",
        "Ninenzaka Sannenzaka Kyoto stone lane",
        "Gion Shirakawa canal walkway daytime",
        "Kurashiki canal willow street walkway",
        "Pingjiang Road Suzhou canal walkway",
        "Tunxi Old Street Huangshan paved lane",
        "Kuanzhai Alley Chengdu courtyard street",
    ),
}

EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    " map ",
    "map of",
    "diagram",
    "chart",
    "graph",
    "logo",
    "icon",
    "stamp",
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
    "cartoon",
    "drawing",
    "sketch",
    "illustration",
    "vector",
    "clipart",
    "painting",
    "paintings of",
    " in art",
    "watercolor",
    "engraving",
    "lithograph",
    "woodcut",
    "old postcard",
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
    "sheet music",
    "floor plan",
    "blueprint",
    "elevation drawing",
    "cross section",
    "3d render",
    "blender",
    "minecraft",
    "second life",
    "gravestone",
    "cemetery",
    "tombstone",
    "funeral",
    "hospital",
    "operating room",
    "military",
    "soldier",
    "weapon",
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
    # Keep orthogonal to Christmas-only European markets & coastal beaches/alpine ridges in sibling v22 shards
    "christmas tree",
    "christmas market",
    "christkindlmarkt",
    "nativity scene",
    "sandy beach",
    "coral reef",
    "ski resort",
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
    """Polite HTTP GET with jittered exponential backoff on 429/503/5xx and CirrusSearch busy errors."""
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
                        wait_s = min(18.0, (1.5 * (2**attempt)) + random.uniform(0.20, 0.85))
                        time.sleep(wait_s)
                        continue
                    return None
                return payload

            if resp.status_code in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after and retry_after.strip().isdigit():
                    base_wait = float(retry_after.strip()) + 0.4
                else:
                    base_wait = 1.5 * (2**attempt)
                time.sleep(min(22.0, base_wait + random.uniform(0.20, 0.90)))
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
    return True, clean_label, lic_url


def is_clean_tet_vn_metadata(title: str, categories: list[str], scene_class: str) -> bool:
    """Filter out maps, scans, paintings, diagrams, macro specimens, portraits, and off-topic files."""
    blob = f"{title} " + " ".join(categories)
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
            "black-and-white",
            "black and white",
            "monochrome",
        )
    ):
        return False

    if scene_class == "cafe_table" and any(
        bad in low for bad in ("aircraft", "train window", "bus window", "car window", "cockpit")
    ):
        return False
    if scene_class in {"doorway_shopfront", "corridor_arch", "wall_facade"} and any(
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


def passes_tet_vn_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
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
    if black_frac > 0.36:
        return False

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    mean_sat = float(sat.mean())
    luma = compute_mean_luma(bgr)
    p95 = float(np.percentile(val, 95))

    if scene_class == "festive_holiday_tet":
        # Allow warm evening lantern / temple incense light as well as bright daytime flower markets
        return mean_sat >= 0.052 and 0.09 <= luma <= 0.91 and p95 >= 0.42

    min_sat = (
        0.032
        if scene_class in {"stairs_steps", "wall_facade", "corridor_arch", "ledge_bench", "tree_pole_pillar"}
        else 0.045
    )
    if mean_sat < min_sat:
        return False

    return 0.13 <= luma <= 0.91 and p95 >= 0.40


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
    """Load `commons_pageid`, `sha1`, and 64-bit `dHash` across ALL FIVE prior indices, shards & manifests."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes: set[int] = set()

    candidate_jsonl_paths = [
        # 1. raw_index.jsonl (+ open_media attribution)
        data_dir / "raw_index.jsonl",
        data_dir / "open_media" / "raw_index.jsonl",
        data_dir / "open_media" / "attribution.jsonl",
        # 2. v18_scenic_index.jsonl
        data_dir / "open_media" / "v18_scenic" / "v18_scenic_index.jsonl",
        data_dir / "open_media" / "v18_pinterest_scenic" / "v18_scenic_index.jsonl",
        # 3. v19_holiday_index.jsonl
        data_dir / "open_media" / "v19_holiday_tet_beach" / "v19_holiday_index.jsonl",
        # 4. v20_merged_1000plus_index.jsonl (+ v20 shards)
        data_dir / "open_media" / "v20_merged_1000plus_index.jsonl",
        data_dir / "open_media" / "v20_shard_festive" / "shard_festive_index.jsonl",
        data_dir / "open_media" / "v20_shard_night_beach" / "shard_night_beach_index.jsonl",
        data_dir / "open_media" / "v20_shard_urban_scenic" / "shard_urban_scenic_index.jsonl",
        # 5. v21_merged_1000plus_index.jsonl (+ v21 shards)
        data_dir / "open_media" / "v21_merged_1000plus_index.jsonl",
        data_dir / "open_media" / "v21_shard_a" / "shard_v21_a_index.jsonl",
        data_dir / "open_media" / "v21_shard_b" / "shard_v21_b_index.jsonl",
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
        "Loaded 5-index dedup baseline from %d index files (+ manifests): %d pageids, %d sha1s, %d 64-bit dHashes (hashed %d disk files)",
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
        if not is_clean_tet_vn_metadata(title, cats, scene_class):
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
    min_required: int = 625,
) -> dict[str, Any]:
    """Audit every cached JPEG on disk and verify zero overlap / zero near-duplicates against all 5 prior indices."""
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

    # Clean up any unreferenced orphan JPEGs in v22_shard_tet_vn/images/
    referenced_names = {Path(str(r["image_rel_path"])).name for r in records}
    img_dir = index_path.parent / "images"
    for f in img_dir.glob("*.jpg"):
        if f.name not in referenced_names:
            f.unlink(missing_ok=True)

    by_scene = dict(sorted(Counter(str(r["scene_class"]) for r in records).items()))
    by_bucket = {
        bname: sum(by_scene.get(sc, 0) for sc in bscenes)
        for bname, (bscenes, _floor) in BUCKET_SPECS.items()
    }
    return {
        "shard": "v22_shard_tet_vn",
        "total_unique_cc_photos": len(records),
        "by_bucket": by_bucket,
        "by_scene": by_scene,
        "min_dhash_hamming_vs_prior": min_hamming_vs_prior,
        "min_dhash_hamming_internal": min_hamming_internal,
        "index_path": str(index_path),
    }


def harvest_v22_tet_vn(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_total_target: int = 625,
) -> dict[str, Any]:
    """Harvest and cache >= 625 unique CC 640px Wikimedia Commons photos for v22 Shard Tet/VN."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    for sc in V22_TET_VN_TARGETS:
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
    api_limiter = PoliteRateLimiter(min_interval_sec=0.30)
    dl_limiter = PoliteRateLimiter(min_interval_sec=0.16)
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
        if not passes_tet_vn_optical_gate(decoded_bgr, str(cand["scene_class"])):
            return None
        return cand, final_bytes, decoded_bgr, raw_sha1

    queried_pageids: set[int] = set(seen_pageids)

    def _harvest_scene_up_to_target(scene_class: str, target_cnt: int, offsets: tuple[int, ...]) -> None:
        nonlocal pool_u64
        if counts_by_scene[scene_class] >= target_cnt:
            LOGGER.info(
                "Scene '%s' already at target (%d/%d)",
                scene_class,
                counts_by_scene[scene_class],
                target_cnt,
            )
            return

        queries = V22_TET_VN_QUERIES[scene_class]
        exhausted_queries: set[str] = set()
        for offset in offsets:
            if counts_by_scene[scene_class] >= target_cnt:
                break
            for q in queries:
                if offset > 0 and q in exhausted_queries:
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

                max_to_try = min(len(batch_cands), max(14, int(need_now * 2.5)))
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

                        sid = f"v22_cc_{pid}"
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
                                "shard_origin": "v22_shard_tet_vn",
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
                        if len(accepted_records) % 25 == 0:
                            _write_shard_index(index_path, accepted_records)

        _write_shard_index(index_path, accepted_records)
        LOGGER.info(
            "Scene '%s' harvested %d/%d unique CC 640px photos (running shard total=%d)",
            scene_class,
            counts_by_scene[scene_class],
            target_cnt,
            len(accepted_records),
        )

    for scene_class, target_cnt in V22_TET_VN_TARGETS.items():
        _harvest_scene_up_to_target(scene_class, target_cnt, offsets=(0, 50, 100, 150))

    # Safety top-up pass if total is ever below `max(min_total_target + 25, 660)`
    safety_floor = max(min_total_target + 25, 660)
    if len(accepted_records) < safety_floor:
        LOGGER.info(
            "Shard count %d < safety_floor %d; running extended offset top-up across Tet/VN classes...",
            len(accepted_records),
            safety_floor,
        )
        for scene_class, base_target in V22_TET_VN_TARGETS.items():
            if len(accepted_records) >= safety_floor:
                break
            extra_need = min(20, safety_floor - len(accepted_records))
            _harvest_scene_up_to_target(
                scene_class,
                counts_by_scene[scene_class] + extra_need,
                offsets=(150, 200, 250),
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
        "Verified %d unique CC photos at %s | by_bucket=%s | by_scene=%s",
        audit["total_unique_cc_photos"],
        index_path,
        audit["by_bucket"],
        audit["by_scene"],
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Harvest v22 Shard Tet/VN Vietnamese & SE/East Asian cultural, Tet & street architecture CC photos."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--min-target", type=int, default=625)
    args = parser.parse_args()
    audit = harvest_v22_tet_vn(data_dir=args.data_dir, min_total_target=args.min_target)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
