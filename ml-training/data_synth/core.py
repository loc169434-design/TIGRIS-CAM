"""Core taxonomy, dataset mapping, 3D homography synthesis, and inpainting helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.paths import ML_TRAINING_ROOT, REPO_ROOT, resolve_ml_dir

DEFAULT_TAXONOMY_PATH = REPO_ROOT / "shared-spec" / "poses" / "taxonomy_v1.json"
DEFAULT_DATA_DIR = resolve_ml_dir("data")
DEFAULT_ARTIFACTS_DIR = ML_TRAINING_ROOT / "artifacts"

OUTPUT_IMAGE_SIZE = 224
MAX_RAW_SIDE = 320
RAW_JPEG_QUALITY = 88
SAMPLE_JPEG_QUALITY = 90

ANCHOR_CX_BOUNDS: tuple[float, float] = (0.14, 0.86)
ANCHOR_CY_BOUNDS: tuple[float, float] = (0.16, 0.88)
ANCHOR_H_BOUNDS: tuple[float, float] = (0.16, 0.95)


def clamp_anchor_target(
    anchor: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Clamp normalized (cx, cy, h) anchor targets within physical near/far bounds."""
    cx, cy, h = anchor
    return (
        float(np.clip(cx, ANCHOR_CX_BOUNDS[0], ANCHOR_CX_BOUNDS[1])),
        float(np.clip(cy, ANCHOR_CY_BOUNDS[0], ANCHOR_CY_BOUNDS[1])),
        float(np.clip(h, ANCHOR_H_BOUNDS[0], ANCHOR_H_BOUNDS[1])),
    )

# Curated SUN397 label -> TIGRIS 12 scene_classes mapping.
SUN397_LABEL_TO_SCENE: dict[str, str] = {
    # 0: cafe_table
    "coffee shop": "cafe_table",
    "bistro indoor": "cafe_table",
    "bakery shop": "cafe_table",
    "restaurant": "cafe_table",
    "restaurant patio": "cafe_table",
    "diner indoor": "cafe_table",
    "diner outdoor": "cafe_table",
    "fastfood restaurant": "cafe_table",
    "pub indoor": "cafe_table",
    "bar": "cafe_table",
    "wet bar": "cafe_table",
    "ice cream parlor": "cafe_table",
    "cafeteria": "cafe_table",
    "food court": "cafe_table",
    "dinette home": "cafe_table",
    "dining room": "cafe_table",
    "sushi bar": "cafe_table",
    "delicatessen": "cafe_table",
    "tea room": "cafe_table",
    # 1: stairs_steps
    "staircase": "stairs_steps",
    "escalator indoor": "stairs_steps",
    "amphitheater": "stairs_steps",
    "podium outdoor": "stairs_steps",
    "temple east asia": "stairs_steps",
    "temple south asia": "stairs_steps",
    "pagoda": "stairs_steps",
    # 2: ledge_bench
    "veranda": "ledge_bench",
    "gazebo exterior": "ledge_bench",
    "picnic area": "ledge_bench",
    "playground": "ledge_bench",
    "patio": "ledge_bench",
    "waiting room": "ledge_bench",
    "booth indoor": "ledge_bench",
    "train station platform": "ledge_bench",
    "subway station platform": "ledge_bench",
    "locker room": "ledge_bench",
    # 3: railing_balcony
    "balcony exterior": "railing_balcony",
    "balcony interior": "railing_balcony",
    "boardwalk": "railing_balcony",
    "bridge": "railing_balcony",
    "covered bridge exterior": "railing_balcony",
    "rope bridge": "railing_balcony",
    "lift bridge": "railing_balcony",
    "boat deck": "railing_balcony",
    "lido deck outdoor": "railing_balcony",
    "promenade deck": "railing_balcony",
    "observatory outdoor": "railing_balcony",
    "fire escape": "railing_balcony",
    "viaduct": "railing_balcony",
    # 4: street_walkway
    "street": "street_walkway",
    "alley": "street_walkway",
    "crosswalk": "street_walkway",
    "driveway": "street_walkway",
    "forest path": "street_walkway",
    "forest road": "street_walkway",
    "residential neighborhood": "street_walkway",
    "village": "street_walkway",
    "medina": "street_walkway",
    "bazaar outdoor": "street_walkway",
    "highway": "street_walkway",
    # 5: wall_facade
    "building facade": "wall_facade",
    "shopfront": "wall_facade",
    "doorway outdoor": "wall_facade",
    "apartment building outdoor": "wall_facade",
    "house": "wall_facade",
    "mansion": "wall_facade",
    "hotel outdoor": "wall_facade",
    "library outdoor": "wall_facade",
    "church outdoor": "wall_facade",
    "cathedral outdoor": "wall_facade",
    "castle": "wall_facade",
    "palace": "wall_facade",
    "motel": "wall_facade",
    "inn outdoor": "wall_facade",
    # 6: park_foliage
    "park": "park_foliage",
    "botanical garden": "park_foliage",
    "cottage garden": "park_foliage",
    "formal garden": "park_foliage",
    "topiary garden": "park_foliage",
    "herb garden": "park_foliage",
    "forest broadleaf": "park_foliage",
    "forest needleleaf": "park_foliage",
    "bamboo forest": "park_foliage",
    "rainforest": "park_foliage",
    "orchard": "park_foliage",
    "vineyard": "park_foliage",
    "yard": "park_foliage",
    "tree farm": "park_foliage",
    # 7: waterfront_beach
    "beach": "waterfront_beach",
    "coast": "waterfront_beach",
    "ocean": "waterfront_beach",
    "wave": "waterfront_beach",
    "sea cliff": "waterfront_beach",
    "dock": "waterfront_beach",
    "harbor": "waterfront_beach",
    "lake natural": "waterfront_beach",
    "pond": "waterfront_beach",
    "river": "waterfront_beach",
    "creek": "waterfront_beach",
    "canal natural": "waterfront_beach",
    "canal urban": "waterfront_beach",
    "swimming pool outdoor": "waterfront_beach",
    "boathouse": "waterfront_beach",
    "sandbar": "waterfront_beach",
    "islet": "waterfront_beach",
    # 8: indoor_window
    "bow window indoor": "indoor_window",
    "living room": "indoor_window",
    "bedroom": "indoor_window",
    "home office": "indoor_window",
    "art studio": "indoor_window",
    "greenhouse indoor": "indoor_window",
    "lobby": "indoor_window",
    "reception": "indoor_window",
    "parlor": "indoor_window",
    "attic": "indoor_window",
    "library indoor": "indoor_window",
    "bookstore": "indoor_window",
    "dorm room": "indoor_window",
    "hotel room": "indoor_window",
    "art gallery": "indoor_window",
    "museum indoor": "indoor_window",
    # 9: corridor_arch
    "corridor": "corridor_arch",
    "arch": "corridor_arch",
    "rock arch": "corridor_arch",
    "cloister indoor": "corridor_arch",
    "atrium public": "corridor_arch",
    "abbey": "corridor_arch",
    "basilica": "corridor_arch",
    "cathedral indoor": "corridor_arch",
    "mosque indoor": "corridor_arch",
    "synagogue indoor": "corridor_arch",
    "shopping mall indoor": "corridor_arch",
    "subway interior": "corridor_arch",
    "aqueduct": "corridor_arch",
    "airport terminal": "corridor_arch",
    # 10: night_city (also triggered by dark luma on urban scenes)
    "discotheque": "night_city",
    "casino indoor": "night_city",
    "amusement arcade": "night_city",
    "movie theater indoor": "night_city",
    "theater indoor procenium": "night_city",
    "theater indoor seats": "night_city",
    "skyscraper": "night_city",
    "phone booth": "night_city",
    "gas station": "night_city",
    # 11: open_plaza
    "plaza": "open_plaza",
    "courtyard": "open_plaza",
    "campus": "open_plaza",
    "fountain": "open_plaza",
    "skatepark": "open_plaza",
    "market outdoor": "open_plaza",
    "toll plaza": "open_plaza",
    "stadium baseball": "open_plaza",
    "stadium football": "open_plaza",
    "track outdoor": "open_plaza",
    "bullring": "open_plaza",
    # 12: tree_pole_pillar (vertical street poles, lamp posts, tree trunks, columns)
    "phone booth": "tree_pole_pillar",
    "lighthouse": "tree_pole_pillar",
    "tower": "tree_pole_pillar",
    "water tower": "tree_pole_pillar",
    "wind_mill": "tree_pole_pillar",
    "obelisk": "tree_pole_pillar",
    # 20: mountain_scenic_view (mountain ridges, pine hills, valley overlooks, cloud viewpoints)
    "mountain": "mountain_scenic_view",
    "mountain snowy": "mountain_scenic_view",
    "mountain path": "mountain_scenic_view",
    "valley": "mountain_scenic_view",
    "cliff": "mountain_scenic_view",
    "canyon": "mountain_scenic_view",
    "butte": "mountain_scenic_view",
    "hill": "mountain_scenic_view",
    "pasture": "mountain_scenic_view",
    "field wild": "mountain_scenic_view",
}

DARK_URBAN_SCENES = {
    "street_walkway",
    "wall_facade",
    "open_plaza",
    "railing_balcony",
    "cafe_table",
    "corridor_arch",
}


@dataclass(frozen=True)
class Taxonomy:
    """Parsed `shared-spec/poses/taxonomy_v1.json` contract."""

    scene_classes: tuple[str, ...]
    scene_to_index: dict[str, int]
    shot_scales: dict[str, dict[str, Any]]
    shot_scale_names: tuple[str, ...]
    subject_groups: dict[str, int]
    index_to_subject_group: dict[int, str]
    filters: tuple[str, ...]
    poses: tuple[dict[str, Any], ...]
    skeleton_connections: tuple[tuple[str, str], ...]


def load_taxonomy(path: Path = DEFAULT_TAXONOMY_PATH) -> Taxonomy:
    """Load and index `taxonomy_v1.json`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    scene_classes = tuple(raw["scene_classes"])
    shot_scales = raw["shot_scales"]
    subject_groups = {k: int(v) for k, v in raw["subject_groups"].items()}
    return Taxonomy(
        scene_classes=scene_classes,
        scene_to_index={name: idx for idx, name in enumerate(scene_classes)},
        shot_scales=shot_scales,
        shot_scale_names=tuple(shot_scales.keys()),
        subject_groups=subject_groups,
        index_to_subject_group={v: k for k, v in subject_groups.items()},
        filters=tuple(raw["filters"]),
        poses=tuple(raw["poses"]),
        skeleton_connections=tuple((a, b) for a, b in raw["skeleton_connections"]),
    )


def compute_mean_luma(image_bgr: np.ndarray) -> float:
    """Return normalized mean perceived luminance in [0, 1]."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return float(np.mean(luma))


def compute_dhash_bgr(image_bgr: np.ndarray) -> int:
    """Compute a 64-bit horizontal difference perceptual hash (9x8 grayscale) from BGR image."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    diff = (resized[:, 1:] > resized[:, :-1]).reshape(-1)
    value = 0
    for bit in diff:
        value = (value << 1) | int(bool(bit))
    return value


def format_dhash_hex(dhash: int) -> str:
    """Format a 64-bit dHash integer as 16 lowercase hexadecimal characters."""
    return f"{dhash & 0xFFFFFFFFFFFFFFFF:016x}"


def dhash_hamming_distance(a: int, b: int) -> int:
    """Return bit-level Hamming distance between two 64-bit dHash integers."""
    return ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()


def compute_laplacian_sharpness(image_bgr: np.ndarray) -> float:
    """Return variance of the 3x3 Laplacian on grayscale image (higher = sharper)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def map_sun397_label_to_scene(label_name: str, luma: float | None = None) -> str | None:
    """Map a SUN397 class name to one of the 12 TIGRIS scene classes, or None if excluded."""
    scene = SUN397_LABEL_TO_SCENE.get(label_name)
    if scene is None:
        return None
    if luma is not None and luma < 0.32 and scene in DARK_URBAN_SCENES:
        return "night_city"
    return scene


def map_coco_objects_to_scene(
    categories: list[int],
    luma: float,
    green_fraction: float = 0.0,
) -> str:
    """Assign a TIGRIS scene_class from COCO object co-occurrences and visual cues."""
    cat_set = set(categories)
    # Cafe / dining cues: dining table (60), cup (41), wine glass (40), fork/knife/spoon/bowl (42-45)
    if 60 in cat_set or (bool(cat_set & {40, 41, 42, 43, 44, 45}) and 56 in cat_set):
        return "cafe_table"
    if 13 in cat_set:  # bench
        return "ledge_bench"
    if 8 in cat_set or 37 in cat_set:  # boat / surfboard
        return "waterfront_beach"
    # Vertical roadside props: traffic light (10), fire hydrant (11), stop sign (12), parking meter (14)
    if bool(cat_set & {10, 11, 12, 14}) and luma >= 0.30:
        return "tree_pole_pillar"
    if luma < 0.30 and bool(cat_set & {1, 2, 3, 5, 9, 11, 12, 40, 41}):
        return "night_city"
    if bool(cat_set & {9, 11, 12, 2, 5, 3, 1}):  # street/traffic objects
        return "street_walkway"
    if bool(cat_set & {57, 59, 62, 73}) or (56 in cat_set and 58 in cat_set):  # couch/bed/tv/book
        return "indoor_window"
    if bool(cat_set & {16, 17, 29, 33, 34, 38}) or green_fraction > 0.25:
        return "park_foliage"
    if 6 in cat_set or 28 in cat_set:  # train / suitcase
        return "corridor_arch"
    if luma < 0.30:
        return "night_city"
    if 56 in cat_set or 58 in cat_set:
        return "cafe_table" if 39 in cat_set else "indoor_window"
    return "open_plaza"


def inspect_person_bboxes(
    bboxes_xyxy: list[list[float]],
    width: int,
    height: int,
) -> dict[str, Any]:
    """Inspect COCO person bboxes to determine real shot_scale, union anchor, and area stats."""
    if width <= 0 or height <= 0 or not bboxes_xyxy:
        return {
            "valid": False,
            "count": 0,
            "bboxes": [],
            "anchor": (0.5, 0.54, 0.68),
            "shot_scale": "FULL_BODY",
            "area_fraction": 0.0,
        }

    kept: list[list[float]] = []
    for bb in bboxes_xyxy:
        x1 = max(0.0, min(float(width), float(bb[0])))
        y1 = max(0.0, min(float(height), float(bb[1])))
        x2 = max(0.0, min(float(width), float(bb[2])))
        y2 = max(0.0, min(float(height), float(bb[3])))
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        if bw >= 0.03 and bh >= 0.06:
            kept.append([x1, y1, x2, y2])

    if not kept:
        return {
            "valid": False,
            "count": 0,
            "bboxes": [],
            "anchor": (0.5, 0.54, 0.68),
            "shot_scale": "FULL_BODY",
            "area_fraction": 0.0,
        }

    # Select primary hero person and merge ONLY coherent companions at the same ground depth
    # (prevents distant background pedestrians from inflating the union box into a giant).
    scored = sorted(
        kept,
        key=lambda b: ((b[3] - b[1]) / height) * math.sqrt(max(1e-4, (b[2] - b[0]) / width)),
        reverse=True,
    )
    hero = scored[0]
    hero_h = (hero[3] - hero[1]) / height
    hero_foot = hero[3] / height
    coherent = [hero]
    for cand in scored[1:]:
        cand_h = (cand[3] - cand[1]) / height
        cand_foot = cand[3] / height
        ratio = cand_h / max(1e-4, hero_h)
        foot_diff = abs(cand_foot - hero_foot)
        cur_x1 = min(b[0] for b in coherent) / width
        cur_x2 = max(b[2] for b in coherent) / width
        cand_x1 = cand[0] / width
        cand_x2 = cand[2] / width
        horiz_gap = max(0.0, max(cand_x1 - cur_x2, cur_x1 - cand_x2))
        if 0.58 <= ratio <= 1.72 and foot_diff <= 0.085 and horiz_gap <= 0.24 and len(coherent) < 4:
            coherent.append(cand)

    ux1 = min(b[0] for b in coherent) / width
    uy1 = min(b[1] for b in coherent) / height
    ux2 = max(b[2] for b in coherent) / width
    uy2 = max(b[3] for b in coherent) / height
    anchor_cx = float(np.clip(0.5 * (ux1 + ux2), 0.10, 0.90))
    anchor_cy = float(np.clip(0.5 * (uy1 + uy2), 0.12, 0.90))
    anchor_h = float(np.clip(uy2 - uy1, 0.15, 0.95))
    anchor_w = max(1e-4, ux2 - ux1)

    total_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in coherent)
    area_fraction = float(min(1.0, total_area / float(width * height)))

    # Infer real shot scale from coherent person box aspect and bottom-edge cropping.
    aspect = anchor_h / anchor_w
    if len(coherent) <= 2 and uy2 > 0.90 and aspect < 1.32 and anchor_h > 0.42:
        shot_scale = "PORTRAIT_CLOSEUP"
    elif len(coherent) <= 2 and uy2 > 0.88 and aspect < 1.95 and anchor_h > 0.36:
        shot_scale = "HALF_BODY"
    else:
        shot_scale = "FULL_BODY"

    return {
        "valid": True,
        "count": len(coherent),
        "all_person_count": len(kept),
        "bboxes": kept,
        "coherent_bboxes": coherent,
        "anchor": (anchor_cx, anchor_cy, anchor_h),
        "foot_y": float(np.clip(uy2, 0.45, 0.99)),
        "top_y": float(np.clip(uy1, 0.01, 0.85)),
        "shot_scale": shot_scale,
        "area_fraction": area_fraction,
    }


def inpaint_persons(image_bgr: np.ndarray, bboxes_xyxy: list[list[float]]) -> np.ndarray:
    """Erase persons via dilated bbox mask + cv2.inpaint so the model cannot cheat from limbs."""
    if not bboxes_xyxy:
        return image_bgr.copy()
    h, w = image_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for bb in bboxes_xyxy:
        x1 = int(max(0, math.floor(bb[0])))
        y1 = int(max(0, math.floor(bb[1])))
        x2 = int(min(w - 1, math.ceil(bb[2])))
        y2 = int(min(h - 1, math.ceil(bb[3])))
        if x2 > x1 and y2 > y1:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)

    k = max(5, int(round(0.03 * min(h, w))))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(mask, kernel, iterations=1)
    return cv2.inpaint(image_bgr, dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def _rotation_matrix_xz(pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return 3x3 camera rotation matrix R = Rz(roll) @ Rx(pitch)."""
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]],
        dtype=np.float64,
    )
    rz = np.array(
        [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return rz @ rx


def compute_homography_matrix(
    src_w: int,
    src_h: int,
    dst_size: int,
    pitch_deg: float,
    roll_deg: float,
    zoom_ratio: float,
    center_xy: tuple[float, float],
) -> np.ndarray:
    """Build 3x3 homography mapping source pixels to a zoomed/tilted dst_size x dst_size view."""
    min_side = float(min(src_w, src_h))
    focal_in = 0.95 * float(max(src_w, src_h))
    cx_in = float(center_xy[0]) * src_w
    cy_in = float(center_xy[1]) * src_h

    k_in_inv = np.array(
        [
            [1.0 / focal_in, 0.0, -cx_in / focal_in],
            [0.0, 1.0 / focal_in, -cy_in / focal_in],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    focal_out = focal_in * float(zoom_ratio) * (float(dst_size) / min_side)
    half_dst = 0.5 * float(dst_size)
    k_out = np.array(
        [
            [focal_out, 0.0, half_dst],
            [0.0, focal_out, half_dst],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    rot = _rotation_matrix_xz(pitch_deg=pitch_deg, roll_deg=roll_deg)
    homography = k_out @ rot @ k_in_inv
    if abs(homography[2, 2]) > 1e-9:
        homography /= homography[2, 2]
    return homography


def transform_anchor(
    homography: np.ndarray,
    src_w: int,
    src_h: int,
    dst_size: int,
    anchor_norm: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Project normalized (cx, cy, h) anchor box into the warped dst_size x dst_size frame."""
    cx0, cy0, h0 = anchor_norm
    top_pt = np.array([cx0 * src_w, (cy0 - 0.5 * h0) * src_h, 1.0], dtype=np.float64)
    bot_pt = np.array([cx0 * src_w, (cy0 + 0.5 * h0) * src_h, 1.0], dtype=np.float64)

    t_top = homography @ top_pt
    t_bot = homography @ bot_pt
    t_top = t_top[:2] / max(1e-6, t_top[2])
    t_bot = t_bot[:2] / max(1e-6, t_bot[2])

    cx_out = float(np.clip(0.5 * (t_top[0] + t_bot[0]) / dst_size, 0.08, 0.92))
    cy_out = float(np.clip(0.5 * (t_top[1] + t_bot[1]) / dst_size, 0.08, 0.92))
    h_px = float(math.hypot(t_bot[0] - t_top[0], t_bot[1] - t_top[1]))
    h_out = float(np.clip(h_px / dst_size, 0.12, 0.92))
    return cx_out, cy_out, h_out


def warp_and_crop_view(
    image_bgr: np.ndarray,
    pitch_deg: float,
    roll_deg: float,
    zoom_ratio: float,
    center_xy: tuple[float, float],
    anchor_norm: tuple[float, float, float],
    dst_size: int = OUTPUT_IMAGE_SIZE,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Apply 3D homography camera tilt + zoom crop and return (224x224 BGR, transformed anchor)."""
    src_h, src_w = image_bgr.shape[:2]
    homography = compute_homography_matrix(
        src_w=src_w,
        src_h=src_h,
        dst_size=dst_size,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        zoom_ratio=zoom_ratio,
        center_xy=center_xy,
    )
    warped = cv2.warpPerspective(
        image_bgr,
        homography,
        (dst_size, dst_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Feather out-of-bounds reflected edges softly so wide-zoom/tilted edges lack hard seams.
    src_mask = np.full((src_h, src_w), 255, dtype=np.uint8)
    valid_mask = cv2.warpPerspective(
        src_mask,
        homography,
        (dst_size, dst_size),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if np.any(valid_mask < 255):
        blurred = cv2.GaussianBlur(warped, (11, 11), sigmaX=4.0)
        alpha = cv2.GaussianBlur(valid_mask.astype(np.float32) / 255.0, (9, 9), sigmaX=2.5)
        alpha_3 = alpha[:, :, None]
        warped = np.clip(
            warped.astype(np.float32) * alpha_3 + blurred.astype(np.float32) * (1.0 - alpha_3),
            0.0,
            255.0,
        ).astype(np.uint8)

    transformed_anchor = transform_anchor(
        homography=homography,
        src_w=src_w,
        src_h=src_h,
        dst_size=dst_size,
        anchor_norm=anchor_norm,
    )
    return warped, transformed_anchor


def compute_pose_targets(
    taxonomy: Taxonomy,
    scene_class: str,
    subject_group: str,
    shot_scale: str,
    rng: np.random.Generator,
) -> tuple[list[float], int]:
    """Build 18-dim pose_multi_hot and primary_pose_index with exact + graceful fallback matching."""
    poses = taxonomy.poses
    exact = [
        p["index"]
        for p in poses
        if p["category"] == subject_group
        and p["shot_scale"] == shot_scale
        and scene_class in p["compatible_scenes"]
    ]
    if not exact:
        exact = [
            p["index"]
            for p in poses
            if p["category"] == subject_group and p["shot_scale"] == shot_scale
        ]
    if not exact:
        exact = [p["index"] for p in poses if p["category"] == subject_group]
    if not exact:
        exact = [p["index"] for p in poses if p["shot_scale"] == shot_scale]
    if not exact:
        exact = [0]

    multi_hot = [0.0] * len(poses)
    for idx in exact:
        multi_hot[int(idx)] = 1.0
    primary_idx = int(exact[int(rng.integers(0, len(exact)))])
    return multi_hot, primary_idx


def assign_filter_index(
    image_bgr: np.ndarray,
    scene_class: str,
    shot_scale: str,
    rng: np.random.Generator,
) -> int:
    """Assign a balanced, visually grounded filter_index in 0..5."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    luma = float(np.mean(0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]))
    warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))
    green_excess = float(np.mean(rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2])))
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    sat = float(np.mean(hsv[:, :, 1]))
    contrast = float(np.std(rgb))

    # 0: original, 1: tiger_gold_200, 2: obsidian_noir, 3: portra_velvet, 4: cinestill_800t, 5: fuji_classic_jade
    if scene_class == "night_city" or (luma < 0.34 and warmth < 0.02):
        return 4 if rng.random() < 0.80 else 2
    if scene_class in {"park_foliage", "waterfront_beach", "tree_pole_pillar"} or green_excess > 0.04:
        return 5 if rng.random() < 0.65 else 1
    if shot_scale == "PORTRAIT_CLOSEUP" and scene_class in {"cafe_table", "indoor_window"}:
        return 3 if rng.random() < 0.72 else 0
    if contrast > 0.25 and sat < 0.26 and scene_class in {"wall_facade", "corridor_arch", "stairs_steps"}:
        return 2 if rng.random() < 0.75 else 0
    if warmth > 0.04 and luma > 0.45:
        return 1 if rng.random() < 0.70 else 3
    if sat < 0.22:
        return 2 if rng.random() < 0.50 else 0
    return int(rng.choice([0, 1, 3, 5], p=[0.40, 0.22, 0.22, 0.16]))


def build_telemetry(
    pitch_deg: float,
    roll_deg: float,
    zoom_ratio: float,
    subject_group_code: int,
    shot_scale_hint: float,
) -> list[float]:
    """Construct the exact 7-float telemetry input expected by TigrisDirectorNet."""
    p_rad = math.radians(pitch_deg)
    r_rad = math.radians(roll_deg)
    return [
        round(math.sin(p_rad), 6),
        round(math.cos(p_rad), 6),
        round(math.sin(r_rad), 6),
        round(math.cos(r_rad), 6),
        round(math.log2(max(1e-4, zoom_ratio)), 6),
        round(float(subject_group_code) / 3.0, 6),
        round(float(shot_scale_hint), 6),
    ]
