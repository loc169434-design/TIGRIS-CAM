"""Stage 1a v23 Far-Distance & Wide Architectural Perspective Harvester.

Harvests and caches >= 1,050 (target 1,126) brand-new unique Creative Commons 640px photographs
from Wikimedia Commons (`iiurlwidth=640`, `generator=search`, `gsrnamespace=6`, `gsrlimit=50`,
polite `User-Agent`, max 3 download threads with jittered exponential backoff on 429/503 and
MediaWiki CirrusSearch busy errors) into `ml-training/data/open_media/v23_shard_far/`:
  - `images/v23_cc_<commons_pageid>.jpg` (`min(width, height) >= 256`, `max(width, height) <= 640`)
  - `shard_v23_far_index.jsonl`

Targets Wide / Far-Distance (`6m..15m` camera-to-subject depth) & Architectural Perspective Scenes
across 11 outdoor, scenic, and perspective-depth scene classes using fresh geographic & architectural
queries not used in v20-v22:
  1. `open_plaza` (~105, target 112): grand civic squares, museum forecourts, temple courtyards wide view,
     tiled pedestrian plazas, fountain squares.
  2. `waterfront_beach` (~105, target 112): wide coastal bays, distant surf & headlands, long sandy
     beaches, wide harbor esplanades.
  3. `mountain_scenic_view` (~100, target 108): wide alpine panoramas, distant valley overlooks,
     highland tea plantations, wide mountain terraces.
  4. `festive_holiday_tet` (~105, target 112): wide outdoor Christmas tree plazas, wide Lunar New Year
     flower avenues, festival lantern squares, wide temple festival courtyards.
  5. `corridor_arch` (~95, target 102): long receding colonnades, deep cloister arcades, long covered
     walkways, vaulted passages.
  6. `stairs_steps` (~95, target 102): grand wide staircases, long stepped alleys, hillside stone steps,
     amphitheater steps.
  7. `street_walkway` (~95, target 102): long receding pedestrian boulevards, wide cobblestone avenues,
     distant alley vanishing points.
  8. `crosswalk_intersection` (~85, target 92): wide urban intersections, multi-lane zebra crossings,
     avenue corners.
  9. `park_foliage` (~90, target 96): wide tree-lined park avenues, distant lawn pathways, botanical
     park vistas.
  10. `garden_flowers` (~90, target 96): wide flower garden paths, formal parterre gardens, blossom
      avenues wide shot.
  11. `wall_facade` (~85, target 92): wide colonial building facades, long heritage shophouse rows,
      architectural murals/walls.

Strictly deduplicates every candidate by `commons_pageid`, `sha1`, AND `64-bit dHash` (Hamming
distance `< 8` rejected on both 640px thumbnails and 224x224 center crops) against ALL SIX prior
indices:
  1. `ml-training/data/raw_index.jsonl` & `ml-training/data/open_media/raw_index.jsonl`
  2. `ml-training/data/open_media/v18_scenic/v18_scenic_index.jsonl` & `v18_pinterest_scenic/v18_scenic_index.jsonl`
  3. `ml-training/data/open_media/v19_holiday_tet_beach/v19_holiday_index.jsonl`
  4. `ml-training/data/open_media/v20_merged_1000plus_index.jsonl` (+ v20 shards)
  5. `ml-training/data/open_media/v21_merged_1000plus_index.jsonl` (+ v21 shards)
  6. `ml-training/data/open_media/v22_merged_2500plus_index.jsonl` (+ v22 shards & existing manifests)
  AND all previously accepted images within `v23_shard_far`.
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

LOGGER = ElapsedLogger("tigris.data_synth.v23_shard_far")

DEFAULT_DATA_DIR = resolve_ml_dir("data")
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TigrisCamResearchHarvester/23.0 "
    "(https://github.com/loctandev/tigriscam; far-wide-v23a@tigriscam.local) "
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

SHARD_DIR_NAME = "v23_shard_far"
SHARD_REL_DIR = f"open_media/{SHARD_DIR_NAME}"
SHARD_INDEX_FILENAME = "shard_v23_far_index.jsonl"
SOURCE_DATASET_TAG = "v23_wikimedia_shard_far"

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Targets across the 11 Wide / Far-Distance & Architectural Perspective scenes (sum = 1,126 >= 1,050)
V23_FAR_TARGETS: dict[str, int] = {
    "open_plaza": 112,
    "waterfront_beach": 112,
    "mountain_scenic_view": 108,
    "festive_holiday_tet": 112,
    "corridor_arch": 102,
    "stairs_steps": 102,
    "street_walkway": 102,
    "crosswalk_intersection": 92,
    "park_foliage": 96,
    "garden_flowers": 96,
    "wall_facade": 92,
}

MIN_FLOOR_PER_SCENE: dict[str, int] = {
    "open_plaza": 92,
    "waterfront_beach": 92,
    "mountain_scenic_view": 88,
    "festive_holiday_tet": 92,
    "corridor_arch": 84,
    "stairs_steps": 84,
    "street_walkway": 84,
    "crosswalk_intersection": 75,
    "park_foliage": 80,
    "garden_flowers": 80,
    "wall_facade": 75,
}

# Fresh v23 geographic & architectural wide/far-distance perspective search queries (orthogonal to v20-v22)
V23_FAR_WIDE_QUERIES: dict[str, tuple[str, ...]] = {
    "open_plaza": (
        "Piazza del Campo Siena",
        "Piazza Navona fountain Rome",
        "Piazza del Popolo Rome",
        "Piazza Bra Verona",
        "Prato della Valle Padua",
        "Piazza dei Miracoli Pisa",
        "Piazza San Carlo Turin",
        "Piazza Duomo Trento",
        "Piazza Grande Arezzo",
        "Piazza della Signoria Florence",
        "Plaza Mayor Salamanca",
        "Plaza de Espana Seville",
        "Plaza del Pilar Zaragoza",
        "Plaza de Oriente Madrid",
        "Placa Reial Barcelona",
        "Praza do Obradoiro Santiago",
        "Place Stanislas Nancy",
        "Place du Capitole Toulouse",
        "Place Bellecour Lyon",
        "Place de la Comedie Montpellier",
        "Place Royale Brussels",
        "Grote Markt Antwerp",
        "Grote Markt Haarlem",
        "Rynek Glowny Krakow",
        "Wroclaw Market Square",
        "Poznan Old Market Square",
        "Tallinn Town Hall Square",
        "Riga Dome Square",
        "Piata Mare Sibiu",
        "Zocalo Mexico City square",
        "Plaza de Armas Cusco",
        "Plaza de Armas Arequipa",
        "Louvre Cour Napoleon plaza",
        "Getty Center courtyard plaza",
        "Lincoln Center fountain plaza",
        "Imperial City Hue courtyard",
        "Forbidden City courtyard square",
        "Gyeongbokgung palace courtyard",
        "Changdeokgung palace courtyard",
        "Wat Phra Kaew courtyard",
        "Borobudur temple courtyard",
        "civic fountain square",
        "museum forecourt plaza",
        "tiled pedestrian public square",
        "paved temple courtyard wide",
        'incategory:"Town squares"',
        'incategory:"Pedestrian plazas"',
        'incategory:"Fountains in squares"',
    ),
    "waterfront_beach": (
        "Vung Tau Back Beach bay",
        "Mui Ne sandy bay coast",
        "My Khe beach Da Nang",
        "Non Nuoc sandy beach",
        "An Bang beach Hoi An",
        "Lang Co bay beach",
        "Ninh Chu sandy bay",
        "Doc Let sandy beach",
        "Haeundae beach bay Busan",
        "Gwangalli beach bay Busan",
        "Hyeopjae beach Jeju",
        "Jungmun beach headland Jeju",
        "Yuigahama beach Kamakura bay",
        "Enoshima sandy beach coast",
        "Shirahama sandy beach Wakayama",
        "Kenting Baisha bay beach",
        "Qixingtan coastline bay Hualien",
        "Fulong sandy beach bay",
        "Repulse Bay beach Hong Kong",
        "Shek O beach headland",
        "Tanjung Aru beach bay",
        "Pantai Cenang beach Langkawi",
        "Chaweng sandy beach bay",
        "Hua Hin long sandy beach",
        "Camps Bay beach headland",
        "Muizenberg long sandy beach",
        "Manly Beach headland bay",
        "Byron Bay headland surf",
        "Surfers Paradise wide beach",
        "Mount Maunganui beach headland",
        "Piha beach surf headland",
        "Cannon Beach headland coast",
        "Half Moon Bay sandy coast",
        "Coronado wide sandy beach",
        "Copacabana beach bay promenade",
        "Ipanema beach headland bay",
        "La Baule long sandy beach",
        "Biarritz Grande Plage headland",
        "La Concha bay beach",
        "Rhossili Bay wide sandy beach",
        "Luskentyre sandy bay beach",
        "Cornwall sandy bay headland",
        "Pembrokeshire coastal bay beach",
        "wide coastal bay surf",
        "long sandy beach headland",
        "harbor esplanade coastal bay",
        'incategory:"Bays"',
        'incategory:"Sandy beaches"',
    ),
    "mountain_scenic_view": (
        "Munnar tea plantation hills",
        "Cameron Highlands tea plantation",
        "Nuwara Eliya tea plantation hills",
        "Darjeeling tea garden mountains",
        "Wazuka tea plantation hills",
        "Shizuoka tea plantation mountain",
        "Boseong green tea terraces",
        "Pinglin tea hills valley",
        "Chiang Rai tea plantation hills",
        "Bao Loc tea hills Vietnam",
        "Longji rice terraces mountains",
        "Yuanyang terraced mountain valley",
        "Banaue rice terraces mountains",
        "Jatiluwih mountain rice terraces",
        "Tegallalang valley terraces",
        "Mu Cang Chai mountain terraces",
        "Hoang Su Phi mountain terraces",
        "Pu Luong valley mountains",
        "Mai Chau mountain valley overlook",
        "Bac Son karst valley mountains",
        "Lauterbrunnen alpine valley",
        "Zermatt alpine valley vista",
        "Engadin alpine valley mountains",
        "Chamonix alpine valley view",
        "Annecy lake alpine mountains",
        "Grossglockner alpine mountain pass",
        "Hallstatt lake alpine mountains",
        "Val Gardena alpine valley",
        "Jotunheimen mountain valley",
        "Geirangerfjord mountain valley overlook",
        "Lofoten mountains fjord vista",
        "Tatra Mountains valley panorama",
        "Zakopane alpine meadow mountains",
        "Durmitor mountain valley vista",
        "Banff Bow Valley overlook",
        "Jasper Athabasca valley mountains",
        "Yosemite Tunnel View valley",
        "Shenandoah valley mountain overlook",
        "Blue Ridge Parkway valley overlook",
        "Sacred Valley Cusco mountains",
        "Bariloche lake mountains vista",
        "Queenstown Remarkables mountain lake",
        "highland tea plantation valley",
        "wide mountain valley overlook",
        "alpine panorama valley meadow",
        'incategory:"Tea plantations"',
        'incategory:"Mountain valleys"',
    ),
    "festive_holiday_tet": (
        "Rockefeller Center Christmas tree plaza",
        "Trafalgar Square Christmas tree",
        "Grand Place Brussels Christmas tree",
        "Piazza Duomo Milan Christmas tree",
        "Piazza Venezia Rome Christmas tree",
        "Puerta del Sol Christmas tree",
        "Plaza Mayor Madrid Christmas",
        "Rossio Square Lisbon Christmas",
        "Palace Square Christmas tree Petersburg",
        "Warsaw Castle Square Christmas tree",
        "Krakow Main Square Christmas tree",
        "Budapest Vorosmarty Christmas market",
        "Zagreb Ban Jelacic Christmas",
        "Tallinn Town Hall Square Christmas tree",
        "Vilnius Cathedral Square Christmas tree",
        "Riga Dome Square Christmas tree",
        "Frankfurt Romerberg Christmas tree",
        "Stuttgart Schlossplatz Christmas",
        "Salzburg Residenzplatz Christmas market",
        "Basel Munsterplatz Christmas tree",
        "Colmar Christmas market square",
        "Lille Grand Place Christmas",
        "Zurich Sechselautenplatz Christmas market",
        "Union Square San Francisco Christmas tree",
        "Daley Plaza Chicago Christmas tree",
        "Boston Common Christmas tree",
        "Nathan Phillips Square Christmas lights",
        "Federation Square Melbourne Christmas",
        "Martin Place Sydney Christmas tree",
        "Taiwan Lantern Festival plaza",
        "Pingxi Lantern Festival square",
        "Kaohsiung Lantern Festival river",
        "Tainan lantern festival temple courtyard",
        "Seoul Lantern Festival Cheonggyecheon",
        "Jinju Namgang Lantern Festival",
        "Chiang Mai Yi Peng temple lanterns",
        "Lamphun Hariphunchai lantern courtyard",
        "Yu Garden Shanghai Lantern Festival",
        "Nanjing Qinhuai Lantern Festival",
        "Xian City Wall Lantern Festival",
        "Zigong Lantern Festival square",
        "Ditan Park Beijing Lunar New Year",
        "Temple of Earth Beijing festival lanterns",
        "Senado Square Macau Christmas lights",
        "outdoor Christmas tree public square",
        "Lunar New Year flower avenue plaza",
        "festival lantern square courtyard",
        'incategory:"Christmas trees in public spaces"',
        'incategory:"Lantern festivals"',
    ),
    "corridor_arch": (
        "Bologna porticoes walkway",
        "Portico di San Luca Bologna",
        "Via Po arcade Turin",
        "Bern Kramgasse covered arcade",
        "Rue de Rivoli arcade Paris",
        "Place des Vosges brick arcade",
        "Palais Royal colonnade Paris",
        "St Peter Square colonnade Rome",
        "Uffizi colonnade corridor Florence",
        "Brera Palace courtyard colonnade",
        "Procuratie Piazza San Marco arcade",
        "Doge Palace Venice colonnade",
        "Alhambra Court of Lions colonnade",
        "Cordoba Mosque courtyard arcade",
        "Alcazar Seville courtyard arches",
        "Jeronimos Monastery cloister Lisbon",
        "Batalha Monastery cloister arches",
        "Mont Saint Michel cloister colonnade",
        "Fontenay Abbey cloister arches",
        "Moissac Abbey cloister colonnade",
        "Saint Trophime Arles cloister",
        "Wells Cathedral cloister corridor",
        "Gloucester Cathedral vaulted cloister",
        "Canterbury Cathedral cloister walkway",
        "Durham Cathedral cloister arches",
        "Magdalen College Oxford cloister",
        "New College Oxford cloister",
        "Trinity College Cambridge Nevile Court",
        "Stanford Main Quad stone arcade",
        "University of Virginia colonnade",
        "Fushimi Inari torii walkway",
        "Nezu Shrine torii corridor",
        "Kiyomizu-dera wooden veranda corridor",
        "Nanzen-ji Suirokaku brick arches",
        "Summer Palace Long Corridor Beijing",
        "Temple of Literature Hanoi corridor",
        "Imperial City Hue wooden corridor",
        "long stone colonnade perspective",
        "receding arched cloister walkway",
        "vaulted stone arcade passage",
        "long covered walkway pillars",
        'incategory:"Colonnades"',
        'incategory:"Cloisters"',
        'incategory:"Covered walkways"',
    ),
    "stairs_steps": (
        "Spanish Steps Rome Piazza",
        "Potemkin Stairs Odessa",
        "Montmartre Rue Foyatier stairs",
        "Butte Montmartre stone steps",
        "Escadaria Selaron steps Rio",
        "Bom Jesus do Monte staircase Braga",
        "Lamego sanctuary staircase Portugal",
        "Caltagirone Santa Maria Monte stairs",
        "Modica Cathedral wide stone steps",
        "Noto Cathedral grand stone steps",
        "Amalfi Cathedral entrance steps",
        "Dubrovnik Jesuit stone stairs",
        "Girona Cathedral monumental steps",
        "Metropolitan Museum of Art steps",
        "New York Public Library steps",
        "Philadelphia Museum of Art steps",
        "US Capitol west steps plaza",
        "Culver Steps public staircase",
        "Batu Caves staircase steps",
        "Doi Suthep Naga staircase",
        "Sanssouci terrace vineyard steps",
        "Strudlhofstiege staircase Vienna",
        "Montagne de Bueren stairs Liege",
        "Marseille Gare Saint Charles stairs",
        "Lyon Croix Rousse stone stairs",
        "Pottinger Street stone steps",
        "Ladder Street steps Hong Kong",
        "Jinguashi hillside stone steps",
        "Naksan Park stone steps Seoul",
        "Valparaiso hillside colorful stairs",
        "Chand Baori stepwell stairs",
        "Adalaj stepwell stone steps",
        "Surya Kund stepwell stairs",
        "Epidaurus theatre stone steps",
        "Verona Arena amphitheater steps",
        "Taormina theatre stone steps",
        "grand wide stone staircase",
        "long stepped cobblestone alley",
        "hillside stone steps perspective",
        "amphitheater stone seating steps",
        'incategory:"Monumental stairs"',
        'incategory:"Outdoor stairs"',
    ),
    "street_walkway": (
        "La Rambla Barcelona walkway",
        "Passeig de Gracia sidewalk Barcelona",
        "Portal de l'Angel pedestrian Barcelona",
        "Calle Larios Malaga pedestrian",
        "Calle Sierpes Seville walkway",
        "Rua Augusta Lisbon pedestrian",
        "Stroget Copenhagen pedestrian street",
        "Drottninggatan Stockholm pedestrian",
        "Karl Johans gate Oslo boulevard",
        "Aleksanterinkatu Helsinki walkway",
        "Laisves Aleja Kaunas boulevard",
        "Kaufingerstrasse Munich pedestrian",
        "Zeil Frankfurt pedestrian boulevard",
        "Schildergasse Cologne pedestrian",
        "Karntner Strasse Vienna pedestrian",
        "Graben Vienna pedestrian boulevard",
        "Vaci Street Budapest pedestrian",
        "Nowy Swiat Warsaw boulevard",
        "Piotrkowska Street Lodz pedestrian",
        "Knez Mihailova Belgrade walkway",
        "Istiklal Avenue Istanbul pedestrian",
        "Arbat Street Moscow pedestrian",
        "Buchanan Street Glasgow pedestrian",
        "Grafton Street Dublin walkway",
        "Northumberland Street Newcastle pedestrian",
        "Third Street Promenade Santa Monica",
        "Lincoln Road Mall Miami",
        "Pearl Street Mall Boulder",
        "16th Street Mall Denver",
        "Church Street Marketplace Burlington",
        "Petit Champlain street Quebec",
        "Rua XV de Novembro Curitiba pedestrian",
        "Florida Street Buenos Aires walkway",
        "Bourke Street Mall Melbourne",
        "Rundle Mall Adelaide walkway",
        "Cuba Street Wellington pedestrian",
        "Orchard Road wide sidewalk Singapore",
        "receding pedestrian boulevard trees",
        "wide cobblestone avenue old town",
        "paved pedestrian promenade street",
        'incategory:"Pedestrian streets"',
        'incategory:"Boulevards"',
    ),
    "crosswalk_intersection": (
        "Shibuya Crossing Tokyo daylight",
        "Ginza Yonchome intersection crosswalk",
        "Shinjuku intersection pedestrian crossing",
        "Umeda Osaka crosswalk intersection",
        "Karasuma intersection crosswalk Kyoto",
        "Sapporo Odori crosswalk intersection",
        "Gwanghwamun crosswalk intersection Seoul",
        "Gangnam avenue crosswalk Seoul",
        "Taipei Xinyi crosswalk intersection",
        "Zhongxiao Dunhua crosswalk Taipei",
        "Central Pedder Street crosswalk",
        "Causeway Bay crosswalk Hong Kong",
        "Orchard Road crosswalk intersection Singapore",
        "Oxford Circus diagonal crosswalk",
        "Abbey Road zebra crossing",
        "Piccadilly Circus crosswalk London",
        "Champs Elysees crosswalk Paris",
        "Opera Garnier intersection crosswalk",
        "Potsdamer Platz crosswalk Berlin",
        "Kurfurstendamm crosswalk Berlin",
        "Gran Via crosswalk Madrid",
        "Passeig de Gracia crosswalk",
        "Damrak crosswalk intersection Amsterdam",
        "Bahnhofstrasse crosswalk Zurich",
        "Bahnhofplatz Bern crosswalk",
        "Fifth Avenue crosswalk Manhattan",
        "Madison Avenue crosswalk New York",
        "Michigan Avenue crosswalk Chicago",
        "State Street crosswalk Chicago",
        "Market Street crosswalk San Francisco",
        "Yonge Dundas crosswalk Toronto",
        "Robson Street crosswalk Vancouver",
        "Flinders Street crosswalk Melbourne",
        "Collins Street crosswalk Melbourne",
        "George Street crosswalk Sydney",
        "Queen Street crosswalk Auckland",
        "pedestrian scramble intersection",
        "multi lane urban zebra crossing",
        "wide city avenue crosswalk",
        "urban street corner zebra crossing",
        'incategory:"Pedestrian crossings"',
        'incategory:"Zebra crossings"',
        'incategory:"Scramble crossings"',
    ),
    "park_foliage": (
        "Central Park Mall elm avenue",
        "Central Park Literary Walk trees",
        "Prospect Park Long Meadow trees",
        "Grant Park Chicago tree avenue",
        "Boston Public Garden walkway trees",
        "Piedmont Park Atlanta green lawn",
        "Forest Park St Louis tree path",
        "Balboa Park San Diego trees",
        "Mount Royal Park Montreal walkway",
        "Jardin du Luxembourg tree avenue",
        "Jardin des Tuileries tree alley",
        "Parc de Sceaux tree avenue",
        "Parc de la Tete d'Or Lyon",
        "Hyde Park London tree avenue",
        "Kensington Gardens Broad Walk",
        "Greenwich Park chestnut avenue",
        "Phoenix Park Dublin tree avenue",
        "Bute Park Cardiff tree avenue",
        "Retiro Park Madrid tree avenue",
        "Parque Maria Luisa Seville trees",
        "Cascine Park Florence tree avenue",
        "Valentino Park Turin tree path",
        "Prater Hauptallee Vienna trees",
        "Schonbrunn Park tree avenue Vienna",
        "Lazienki Park Warsaw tree walkway",
        "Planty Park Krakow tree path",
        "Stromovka Park Prague lawn trees",
        "Margaret Island Budapest park trees",
        "Frogner Park Oslo tree avenue",
        "Ueno Park wide tree avenue",
        "Yoyogi Park green lawn trees",
        "Showa Kinen Park ginkgo avenue",
        "Meiji Jingu Outer Garden ginkgo",
        "Nara Park wide lawn trees",
        "Odori Park Sapporo lawn trees",
        "Maruyama Park Kyoto trees path",
        "Christchurch Botanic Gardens lawn trees",
        "Hagley Park tree avenue pathway",
        "Auckland Domain park lawn trees",
        "Fitzroy Gardens Melbourne elm avenue",
        "Kings Park Perth tree avenue",
        "Tao Dan Park Saigon tall trees",
        "Thong Nhat Park Hanoi walkway",
        "Rizal Park Manila tree avenue",
        "wide tree lined park avenue",
        "distant lawn pathway botanical park",
        'incategory:"Avenues of trees"',
        'incategory:"Urban parks"',
    ),
    "garden_flowers": (
        "Keukenhof tulip garden paths",
        "Versailles Orangerie parterre garden",
        "Vaux le Vicomte parterre garden",
        "Villandry ornamental garden parterre",
        "Chenonceau flower parterre garden",
        "Jardin des Plantes Paris flowerbeds",
        "Herrenhausen Gardens Hanover parterre",
        "Schwetzingen Palace flower parterre",
        "Nymphenburg Palace parterre flowerbeds",
        "Mirabell Gardens Salzburg flowerbeds",
        "Belvedere Gardens Vienna parterre",
        "Sanssouci Palace flower parterre",
        "Mainau Island flowerbeds pathway",
        "Boboli Gardens Florence parterre",
        "Villa Taranto Pallanza flowerbeds",
        "Isola Bella terraced flower garden",
        "Parco Giardino Sigurta tulip path",
        "Hampton Court Privy Garden parterre",
        "Blenheim Palace formal garden",
        "Chatsworth House flower garden",
        "Powerscourt Gardens terrace flowerbeds",
        "Bodnant Garden flower terrace",
        "Butchart Gardens Sunken Garden",
        "Montreal Botanical Garden flowerbeds",
        "Chicago Botanic Garden flower walk",
        "Missouri Botanical Garden flowerbeds",
        "Denver Botanic Gardens flower path",
        "Filoli formal flower garden",
        "Huntington Botanical Gardens rose beds",
        "Biltmore Estate walled flower garden",
        "Sarah P Duke Gardens flower terrace",
        "Ashikaga Flower Park wisteria garden",
        "Nabana no Sato flower field",
        "Tonami Tulip Park flowerbeds",
        "Kuju Flower Park wide field",
        "Huis Ten Bosch tulip garden",
        "Garden of Morning Calm flowerbeds",
        "Xinshe Sea of Flowers Taichung",
        "Da Lat Flower Park flowerbeds",
        "formal parterre flower garden wide",
        "wide flower garden pathway blooms",
        "cherry blossom avenue wide path",
        "rose garden parterre walkway",
        'incategory:"Parterres"',
        'incategory:"Flower gardens"',
        'incategory:"Rose gardens"',
    ),
    "wall_facade": (
        "Nyhavn Copenhagen buildings",
        "Bryggen Bergen buildings",
        "Burano colorful houses",
        "Cartagena colonial street",
        "Antigua Guatemala colonial",
        "Guanajuato colorful buildings",
        "San Miguel Allende colonial",
        "Old Havana colonial facade",
        "Pelourinho Salvador buildings",
        "Ouro Preto colonial houses",
        "Trinidad Cuba colonial houses",
        "Painted Ladies San Francisco",
        "Rainbow Row Charleston",
        "French Quarter New Orleans facade",
        "Beacon Hill brick rowhouses",
        "Savannah historic rowhouses",
        "Amsterdam canal houses",
        "Delft canal houses",
        "Bruges stepped gable",
        "Ghent Graslei buildings",
        "Gdansk Dlugi Targ buildings",
        "Wroclaw Rynek facades",
        "Telc square houses",
        "Cesky Krumlov facade",
        "Colmar timber houses",
        "Menton old town buildings",
        "Roussillon ochre houses",
        "Royal Crescent Bath",
        "Georgian brick townhouses",
        "Dublin Georgian doors brick",
        "Shamian Island colonial",
        "Gulangyu colonial building",
        "Bund Shanghai buildings",
        "Yangon colonial building",
        "Galle Fort colonial",
        "Pondicherry yellow wall",
        "Vigan Calle Crisologo",
        "colonial building facade",
        "neoclassical building facade",
        "baroque building facade",
        "pastel townhouse facades",
        "brick rowhouse facade",
        "building wall mural",
        "street art building wall",
        'incategory:"Building facades"',
        'incategory:"Row houses"',
        'incategory:"Townhouses"',
        'incategory:"Murals on buildings"',
        'incategory:"Colonial architecture"',
    ),
}

EXTRA_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "map of",
    "locator map",
    "aerial map",
    "diagram",
    "chart",
    "graph",
    "logo",
    " icon",
    "stamp",
    "postage",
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
    "close-up",
    "closeup",
    "macro ",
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
    "tsunami",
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
    "bathroom",
    "shutterstock",
    "watermark",
    "satellite",
    "official portrait",
    "headshot",
    "mugshot",
    "selfie",
    "press conference",
    "passport",
    "autograph",
    "bowl of",
    "plate of",
    "raw meat",
    "isolated on white",
    "white background",
    "plaque on",
    "commemorative plaque",
    "door handle",
    "doorknob",
    ".svg",
    ".pdf",
    ".djvu",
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
    "aquarium",
    "underwater",
    "coral macro",
    "fish market",
    "dead fish",
    "shell specimen",
    "crab macro",
    "oil spill",
    "shipwreck",
    "indoor",
    "bedroom",
    "kitchen",
)

BOTANICAL_BAD_SUBSTRINGS: tuple[str, ...] = (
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
    "bark disease",
    "wilted",
    "chainsaw",
    "logging truck",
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


def extract_verified_cc_license(extmetadata: dict[str, Any]) -> tuple[str, str] | None:
    """Verify authentic Creative Commons (CC0 / CC BY / CC BY-SA) license metadata."""
    non_free = str((extmetadata.get("NonFree") or {}).get("value", "")).strip().lower()
    if non_free in {"true", "1", "yes"}:
        return None

    lic_short = str((extmetadata.get("LicenseShortName") or {}).get("value", "")).strip()
    usage_terms = str((extmetadata.get("UsageTerms") or {}).get("value", "")).strip()
    lic_url = str((extmetadata.get("LicenseUrl") or {}).get("value", "")).strip()

    combined = f"{lic_short} {usage_terms} {lic_url}".lower()
    if not lic_short and not usage_terms and not lic_url:
        return None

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
        return None

    low_short = lic_short.lower()
    is_cc = (
        low_short.startswith(("cc by", "cc-by", "cc0", "cc-zero", "creative commons"))
        or "creativecommons.org/" in lic_url.lower()
        or "creative commons" in usage_terms.lower()
    )
    if not is_cc:
        return None

    clean_label = lic_short if lic_short else "CC BY-SA"
    return clean_label, lic_url


def is_clean_far_wide_metadata(title: str, categories: list[str], scene_class: str) -> bool:
    """Filter out maps, scans, diagrams, close-up macros, portraits, and off-topic files."""
    blob = f"{title} " + " ".join(categories)
    low_raw = strip_accents_lower(blob)
    if "shutterstock" in low_raw:
        return False

    # Preserve legitimate architectural/botanical words whose substrings collide with legacy tokens
    scrubbed_blob = re.sub(
        r"\bshuttered\b|\bshutters?\b|\bflagstones?\b|\bmaples?\b|\btuscany\b|\btuscan\b|\bscandinavian?\b",
        "architecture",
        blob,
        flags=re.IGNORECASE,
    )
    if not is_clean_scene_text(scrubbed_blob):
        return False

    if any(sub in low_raw for sub in EXTRA_EXCLUDE_SUBSTRINGS):
        return False

    if scene_class == "waterfront_beach" and any(sub in low_raw for sub in BEACH_BAD_SUBSTRINGS):
        return False
    if scene_class in {"park_foliage", "garden_flowers"} and any(
        sub in low_raw for sub in BOTANICAL_BAD_SUBSTRINGS
    ):
        return False
    if scene_class in {"corridor_arch", "stairs_steps", "wall_facade"} and any(
        bad in low_raw for bad in ("prison", "jail", "bunker", "demolition", "scaffolding")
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


def passes_far_wide_optical_gate(bgr: np.ndarray, scene_class: str) -> bool:
    """Ensure natural wide/perspective photographic dynamic range, color fidelity, and clean framing."""
    h, w = bgr.shape[:2]
    if min(h, w) < MIN_DECODED_SIDE:
        return False
    aspect = float(w) / float(h)
    if not (0.50 <= aspect <= 2.40):
        return False

    if float(np.std(bgr)) < 19.5:
        return False

    # Reject white-background isolated product cutouts or pure-black frames
    white_frac = float(np.mean(np.all(bgr >= 246, axis=2)))
    if white_frac > 0.18:
        return False
    black_frac = float(np.mean(np.all(bgr <= 6, axis=2)))
    max_black = 0.42 if scene_class == "festive_holiday_tet" else 0.34
    if black_frac > max_black:
        return False

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    mean_sat = float(sat.mean())
    luma = compute_mean_luma(bgr)
    p95 = float(np.percentile(val, 95))

    min_sat = (
        0.032
        if scene_class
        in {
            "stairs_steps",
            "wall_facade",
            "corridor_arch",
            "street_walkway",
            "crosswalk_intersection",
            "open_plaza",
        }
        else 0.045
    )
    if mean_sat < min_sat:
        return False

    if scene_class == "waterfront_beach":
        if not (0.16 <= luma <= 0.92):
            return False
        blue_cyan = (hue >= 76) & (hue <= 140) & (val >= 0.22)
        warm_sand_sunset = ((hue <= 36) | (hue >= 160)) & (sat >= 0.10) & (val >= 0.24)
        return float((blue_cyan | warm_sand_sunset).mean()) >= 0.10

    min_luma = 0.10 if scene_class == "festive_holiday_tet" else 0.14
    return min_luma <= luma <= 0.91 and p95 >= 0.38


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
        if not sid or sid.startswith(("coco_", "sun397_")):
            continue
        m = re.search(r"(?:cc_|commons:|_)(\d{4,12})$", sid) or re.search(r"(\d{5,12})$", sid)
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
    """Load `commons_pageid`, `sha1`, and 64-bit `dHash` across ALL SIX prior TIGRIS indices + shards + manifests."""
    seen_pageids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_dhashes: set[int] = set()

    candidate_jsonl_paths = [
        # 1. raw_index
        data_dir / "raw_index.jsonl",
        data_dir / "open_media" / "raw_index.jsonl",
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

            for rel_key in ("image_rel_path", "rel_path", "file"):
                rel = rec.get(rel_key)
                if not rel:
                    continue
                disk_p = (
                    (data_dir / "open_media" / str(rel))
                    if rel_key == "file"
                    else (data_dir / str(rel))
                )
                if not disk_p.is_file():
                    disk_p = data_dir / "open_media" / str(rel)
                if disk_p.is_file() and disk_p not in seen_disk_paths:
                    seen_disk_paths.add(disk_p)
                    files_to_hash.append(disk_p)

    # Read-only scan of all existing manifests so zero cross-split collision can occur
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
            if sid.startswith("v23_"):
                continue
            pid = _parse_pageid(rec)
            if pid is not None:
                seen_pageids.add(pid)
            for dh_key in ("dhash_hex", "dhash_224_hex", "dhash"):
                dh = _parse_hex_dhash(rec.get(dh_key))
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
                    seen_dhashes.add(dh_full)
                if dh_crop is not None:
                    seen_dhashes.add(dh_crop)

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
    clean_query = query.strip()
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

        title = str(page.get("title", "")).strip()
        cats = [
            str(c.get("title", "")).removeprefix("Category:").strip()
            for c in (page.get("categories") or [])
            if c.get("title")
        ]
        if not is_clean_far_wide_metadata(title, cats, scene_class):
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
        if min(orig_w, orig_h) < 280:
            continue
        orig_aspect = float(orig_w) / float(max(1, orig_h))
        if not (0.50 <= orig_aspect <= 2.38):
            continue

        thumb_w = int(info.get("thumbwidth", 0) or 0)
        thumb_h = int(info.get("thumbheight", 0) or 0)
        if thumb_w > 0 and thumb_h > 0 and min(thumb_w, thumb_h) < MIN_DECODED_SIDE:
            continue

        ext = info.get("extmetadata") or {}
        cc_res = extract_verified_cc_license(ext)
        if cc_res is None:
            continue
        lic_label, lic_url = cc_res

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
                "query": clean_query,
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

    min_hamming_vs_prior = 64
    min_hamming_internal = 64

    for rec in records:
        sid = str(rec["source_image_id"])
        sc = str(rec["scene_class"])
        pid = int(rec["commons_pageid"])
        sha1 = str(rec["sha1"]).lower()
        dhash_val = int(str(rec["dhash_hex"]), 16)
        dhash_224_val = int(str(rec["dhash_224_hex"]), 16)
        rel_path = str(rec["image_rel_path"])
        img_path = data_dir / rel_path

        assert sc in valid_scenes, f"Invalid scene_class {sc}"
        assert sid not in seen_sids, f"Duplicate source_image_id {sid}"
        assert pid not in prior_pageids and pid not in shard_pids, f"Duplicate commons_pageid {pid}"
        assert sha1 not in prior_sha1s and sha1 not in shard_sha1s, f"Duplicate sha1 {sha1}"
        assert str(rec.get("license", "")).strip(), f"Empty license on {sid}"

        assert img_path.is_file(), f"Missing JPEG on disk: {img_path}"
        disk_bytes = img_path.read_bytes()
        assert hashlib.sha1(disk_bytes).hexdigest() == sha1, f"Disk SHA1 mismatch for {img_path}"
        bgr = cv2.imread(str(img_path))
        assert bgr is not None, f"Failed to decode JPEG: {img_path}"
        h, w = bgr.shape[:2]
        assert min(h, w) >= MIN_DECODED_SIDE, f"Image too small ({w}x{h}) for {img_path}"
        assert max(h, w) <= THUMB_TARGET_MAX_SIDE, f"Image exceeds 640px ({w}x{h}) for {img_path}"

        disk_dh = compute_dhash_bgr(bgr)
        disk_dh_224 = compute_dhash_bgr(_crop_and_resize_224(bgr))
        assert disk_dh == dhash_val, f"Disk dHash mismatch for {img_path}"
        assert disk_dh_224 == dhash_224_val, f"Disk 224-dHash mismatch for {img_path}"

        d_prior = min(
            _min_hamming_u64(disk_dh, prior_pool_u64),
            _min_hamming_u64(disk_dh_224, prior_pool_u64),
        )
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

    # Clean up any unreferenced orphan JPEGs in v23_shard_far/images/
    referenced_names = {Path(str(r["image_rel_path"])).name for r in records}
    img_dir = index_path.parent / "images"
    for f in img_dir.glob("*.jpg"):
        if f.name not in referenced_names:
            f.unlink(missing_ok=True)

    by_scene = Counter(str(r["scene_class"]) for r in records)
    for sc, floor_cnt in MIN_FLOOR_PER_SCENE.items():
        assert by_scene[sc] >= floor_cnt, (
            f"Scene '{sc}' below floor ({by_scene[sc]} < {floor_cnt})"
        )

    return {
        "shard": SHARD_DIR_NAME,
        "total_unique_cc_photos": len(records),
        "by_scene": dict(sorted(by_scene.items())),
        "min_dhash_hamming_vs_prior": min_hamming_vs_prior,
        "min_dhash_hamming_internal": min_hamming_internal,
        "index_path": str(index_path),
    }


def harvest_v23_far_wide_scenes(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_total_target: int = MIN_TOTAL_SHARD_PHOTOS,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Harvest and cache >= 1,050 unique CC 640px Wikimedia Commons photos for v23 Far/Wide Shard."""
    ensure_ssl_certs()
    data_dir = Path(data_dir)
    for sc in V23_FAR_TARGETS:
        if sc not in SCENE_CLASSES:
            raise ValueError(f"Unknown scene_class '{sc}' not in SCENE_CLASSES")

    shard_dir = data_dir / SHARD_REL_DIR
    img_dir = shard_dir / "images"
    index_path = shard_dir / SHARD_INDEX_FILENAME
    img_dir.mkdir(parents=True, exist_ok=True)

    prior_pageids, prior_sha1s, prior_dhashes = load_existing_dedup_state(data_dir)
    if verify_only:
        return verify_shard_integrity(
            data_dir=data_dir,
            index_path=index_path,
            prior_pageids=prior_pageids,
            prior_sha1s=prior_sha1s,
            prior_dhashes=prior_dhashes,
            min_required=min_total_target,
        )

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

    def _download_and_prepare(
        cand: dict[str, Any],
        target_cnt: int,
    ) -> tuple[dict[str, Any], bytes, np.ndarray, str] | None:
        sc = str(cand["scene_class"])
        if counts_by_scene[sc] >= target_cnt:
            return None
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
        if not passes_far_wide_optical_gate(decoded_bgr, sc):
            return None
        return cand, final_bytes, decoded_bgr, raw_sha1

    queried_pageids: set[int] = set(seen_pageids)

    for scene_class, target_cnt in V23_FAR_TARGETS.items():
        if counts_by_scene[scene_class] >= target_cnt:
            LOGGER.info(
                "Scene '%s' already at target (%d/%d)",
                scene_class,
                counts_by_scene[scene_class],
                target_cnt,
            )
            continue

        queries = V23_FAR_WIDE_QUERIES[scene_class]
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

                max_to_try = min(len(batch_cands), max(12, int(need_now * 2.0)))
                cands_to_try = batch_cands[:max_to_try]

                with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_THREADS) as pool:
                    futures = [
                        pool.submit(_download_and_prepare, c, target_cnt)
                        for c in cands_to_try
                    ]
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
                                "sha1": disk_sha1,
                                "dhash_hex": format_dhash_hex(disk_dhash),
                                "dhash_224_hex": format_dhash_hex(disk_dhash_224),
                                "image_rel_path": rel_path,
                            }
                        )
                        counts_by_scene[scene_class] += 1
                        if len(accepted_records) % 30 == 0:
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
        description="Harvest v23 Wide / Far-Distance & Architectural Perspective CC photos (>= 1,050)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--min-target", type=int, default=MIN_TOTAL_SHARD_PHOTOS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    audit = harvest_v23_far_wide_scenes(
        data_dir=args.data_dir,
        min_total_target=args.min_target,
        verify_only=args.verify_only,
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
