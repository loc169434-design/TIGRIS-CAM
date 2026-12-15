# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "pillow",
# ]
# ///
"""Generate TIGRIS CAM seed 3D-LUT Hald level 8 filter packs and bundled assets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

HALD_CUBE_SIZE = 64
HALD_IMAGE_SIZE = 512
HALD_PIXEL_COUNT = HALD_IMAGE_SIZE * HALD_IMAGE_SIZE
BLUE_SLICE_STRIDE = HALD_CUBE_SIZE * HALD_CUBE_SIZE
PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 240
LUT_FILENAME = "lut_hald8.png"
PREVIEW_FILENAME = "preview.webp"
MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class FilterPackSpec:
    pack_id: str
    display_name: str
    version: int
    description: str
    scene_tags: list[str]
    default_params: dict[str, float]
    transform: Callable[[np.ndarray], np.ndarray]
    seed_export: bool = True


def build_identity_hald8_grid() -> np.ndarray:
    """Return normalized [0, 1] RGB coordinates in exact Hald level 8 row-major order.

    For pixel (x, y) with index = y * 512 + x:
      r = index % 64
      g = (index // 64) % 64
      b = index // 4096
    """
    indices = np.arange(HALD_PIXEL_COUNT, dtype=np.int32)
    r = (indices % HALD_CUBE_SIZE).astype(np.float32) / float(HALD_CUBE_SIZE - 1)
    g = ((indices // HALD_CUBE_SIZE) % HALD_CUBE_SIZE).astype(np.float32) / float(HALD_CUBE_SIZE - 1)
    b = (indices // BLUE_SLICE_STRIDE).astype(np.float32) / float(HALD_CUBE_SIZE - 1)
    return np.stack([r, g, b], axis=-1)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., None]


def _smooth_s_curve(x: np.ndarray, strength: float) -> np.ndarray:
    curved = x * x * (3.0 - 2.0 * x)
    return np.clip(x * (1.0 - strength) + curved * strength, 0.0, 1.0)


def _split_tone(
    rgb: np.ndarray,
    shadow_tint: tuple[float, float, float],
    highlight_tint: tuple[float, float, float],
    balance: float = 0.5,
) -> np.ndarray:
    lum = _luma(rgb)
    shadow_w = np.clip((balance - lum) / max(balance, 1e-4), 0.0, 1.0) ** 1.4
    highlight_w = np.clip((lum - balance) / max(1.0 - balance, 1e-4), 0.0, 1.0) ** 1.4
    s_arr = np.array(shadow_tint, dtype=np.float32)
    h_arr = np.array(highlight_tint, dtype=np.float32)
    return rgb + shadow_w * s_arr + highlight_w * h_arr


def _adjust_saturation(rgb: np.ndarray, factor: float) -> np.ndarray:
    lum = _luma(rgb)
    return lum + (rgb - lum) * factor


def _apply_matrix(rgb: np.ndarray, matrix: list[list[float]]) -> np.ndarray:
    m = np.array(matrix, dtype=np.float32)
    return rgb @ m.T


def transform_original(rgb: np.ndarray) -> np.ndarray:
    return rgb.copy()


def transform_tiger_gold_200(rgb: np.ndarray) -> np.ndarray:
    """Kodak Gold 200 inspired warm golden-hour stock with punchy S-curve."""
    out = _smooth_s_curve(rgb, 0.28)
    # Lift blacks slightly for nostalgic film latitude
    out = out * 0.94 + 0.025
    # Warm golden color matrix
    out = _apply_matrix(
        out,
        [
            [1.04, 0.03, -0.04],
            [0.01, 1.01, -0.02],
            [-0.03, -0.01, 0.96],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(0.018, 0.008, -0.012),
        highlight_tint=(0.045, 0.024, -0.025),
        balance=0.48,
    )
    out = _adjust_saturation(out, 1.12)
    # Soft highlight roll-off
    out = out - 0.04 * np.maximum(out - 0.85, 0.0)
    return np.clip(out, 0.0, 1.0)


def transform_obsidian_noir(rgb: np.ndarray) -> np.ndarray:
    """High-contrast silver gelatin monochrome with subtle obsidian split-tone."""
    # Red/orange filter style channel mix for dramatic sky and clean skin luminance
    mono = (0.36 * rgb[..., 0] + 0.54 * rgb[..., 1] + 0.10 * rgb[..., 2])[..., None]
    mono = _smooth_s_curve(mono, 0.52)
    # Deep obsidian blacks and smooth silver highlight shoulder
    mono = np.clip(mono * 1.04 - 0.02, 0.0, 1.0)
    mono = mono - 0.12 * np.maximum(mono - 0.82, 0.0)
    out = np.repeat(mono, 3, axis=-1)
    # Subtle cool charcoal shadows, warm ivory highlights
    out = _split_tone(
        out,
        shadow_tint=(-0.014, -0.006, 0.018),
        highlight_tint=(0.018, 0.012, -0.008),
        balance=0.45,
    )
    return np.clip(out, 0.0, 1.0)


def transform_portra_velvet(rgb: np.ndarray) -> np.ndarray:
    """Kodak Portra editorial look: creamy highlights, lifted shadows, flattering skin."""
    out = _smooth_s_curve(rgb, 0.14)
    out = out * 0.92 + 0.038
    # Gentle pastel shift: tame harsh greens, warm clean skin reds
    out = _apply_matrix(
        out,
        [
            [1.02, 0.02, 0.00],
            [-0.01, 0.99, 0.01],
            [-0.01, 0.02, 0.98],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(0.012, 0.010, 0.004),
        highlight_tint=(0.025, 0.015, 0.005),
        balance=0.52,
    )
    out = _adjust_saturation(out, 0.92)
    # Creamy highlight compression
    out = out - 0.08 * np.maximum(out - 0.80, 0.0)
    return np.clip(out, 0.0, 1.0)


def transform_cinestill_800t(rgb: np.ndarray) -> np.ndarray:
    """CineStill 800T tungsten night cinema: cyan-teal shadows, warm amber highlights."""
    out = _smooth_s_curve(rgb, 0.34)
    out = out * 0.95 + 0.015
    # Tungsten cool blue-teal shift
    out = _apply_matrix(
        out,
        [
            [0.95, -0.02, 0.04],
            [0.00, 1.00, 0.03],
            [-0.04, 0.04, 1.08],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(-0.035, 0.014, 0.048),
        highlight_tint=(0.065, 0.018, -0.045),
        balance=0.55,
    )
    out = _adjust_saturation(out, 1.08)
    return np.clip(out, 0.0, 1.0)


def transform_fuji_classic_jade(rgb: np.ndarray) -> np.ndarray:
    """Fujifilm Classic Chrome / Jade look: deep emerald greens, muted warm reds, slate shadows."""
    out = _smooth_s_curve(rgb, 0.24)
    out = out * 0.93 + 0.022
    out = _apply_matrix(
        out,
        [
            [0.96, 0.02, -0.01],
            [-0.02, 1.04, 0.01],
            [-0.01, 0.03, 0.98],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(-0.018, 0.014, 0.018),
        highlight_tint=(0.016, 0.010, -0.012),
        balance=0.46,
    )
    out = _adjust_saturation(out, 0.88)
    return np.clip(out, 0.0, 1.0)


def transform_instax_cream(rgb: np.ndarray) -> np.ndarray:
    """Polaroid 600 / Instax C creamy instant film: milky highlights, faded moss-slate shadows."""
    out = _smooth_s_curve(rgb, 0.18)
    out = out * 0.88 + 0.055
    out = _apply_matrix(
        out,
        [
            [1.02, 0.02, -0.01],
            [0.00, 1.00, 0.01],
            [-0.02, 0.03, 0.97],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(-0.008, 0.014, 0.010),
        highlight_tint=(0.034, 0.026, 0.008),
        balance=0.50,
    )
    out = _adjust_saturation(out, 0.90)
    out = out - 0.07 * np.maximum(out - 0.80, 0.0)
    return np.clip(out, 0.0, 1.0)


def transform_noel_velvet_500t(rgb: np.ndarray) -> np.ndarray:
    """Kodak Vision3 500T cozy Christmas look: rich velvet reds, glowing warm fairy lights."""
    out = _smooth_s_curve(rgb, 0.26)
    out = out * 0.93 + 0.024
    out = _apply_matrix(
        out,
        [
            [1.06, 0.01, -0.03],
            [-0.01, 0.99, 0.00],
            [-0.02, 0.01, 0.98],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(-0.012, 0.006, 0.022),
        highlight_tint=(0.048, 0.024, -0.018),
        balance=0.52,
    )
    out = _adjust_saturation(out, 1.10)
    out = out - 0.05 * np.maximum(out - 0.84, 0.0)
    return np.clip(out, 0.0, 1.0)


def transform_tet_blossom_400h(rgb: np.ndarray) -> np.ndarray:
    """Fujifilm Pro 400H airy spring stock for Ao Dai, peach/apricot blossoms & luminous skin."""
    out = _smooth_s_curve(rgb, 0.12)
    out = out * 0.94 + 0.036
    out = _apply_matrix(
        out,
        [
            [1.03, 0.02, 0.00],
            [-0.02, 1.00, 0.03],
            [-0.01, 0.02, 1.01],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(-0.004, 0.012, 0.010),
        highlight_tint=(0.026, 0.014, 0.012),
        balance=0.48,
    )
    out = _adjust_saturation(out, 1.04)
    out = out - 0.05 * np.maximum(out - 0.84, 0.0)
    return np.clip(out, 0.0, 1.0)


def transform_seoul_latte(rgb: np.ndarray) -> np.ndarray:
    """Korean cream-beige cafe stock: low contrast, soft oat-milk highlights & mocha shadows."""
    out = _smooth_s_curve(rgb, 0.10)
    out = out * 0.89 + 0.048
    out = _apply_matrix(
        out,
        [
            [1.02, 0.02, -0.01],
            [0.01, 0.99, 0.00],
            [-0.01, 0.01, 0.96],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(0.014, 0.008, 0.000),
        highlight_tint=(0.028, 0.022, 0.012),
        balance=0.50,
    )
    out = _adjust_saturation(out, 0.86)
    return np.clip(out, 0.0, 1.0)


def transform_nostalgic_amber(rgb: np.ndarray) -> np.ndarray:
    """Fujifilm Nostalgic Neg heritage amber: rich warm honey midtones & deep cinematic shadows."""
    out = _smooth_s_curve(rgb, 0.30)
    out = out * 0.93 + 0.022
    out = _apply_matrix(
        out,
        [
            [1.05, 0.03, -0.05],
            [0.01, 0.99, -0.02],
            [-0.03, 0.00, 0.92],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(0.010, -0.004, -0.010),
        highlight_tint=(0.050, 0.026, -0.028),
        balance=0.47,
    )
    out = _adjust_saturation(out, 1.05)
    return np.clip(out, 0.0, 1.0)


def transform_okinawa_sea(rgb: np.ndarray) -> np.ndarray:
    """Japanese summer coastal film: crisp cyan-turquoise sky/sea & bright sunlit whites."""
    out = _smooth_s_curve(rgb, 0.20)
    out = out * 0.95 + 0.020
    out = _apply_matrix(
        out,
        [
            [0.98, 0.01, 0.00],
            [-0.01, 1.02, 0.03],
            [-0.03, 0.04, 1.05],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(-0.016, 0.012, 0.026),
        highlight_tint=(0.016, 0.018, 0.014),
        balance=0.48,
    )
    out = _adjust_saturation(out, 1.08)
    return np.clip(out, 0.0, 1.0)


FILTER_SPECS: list[FilterPackSpec] = [
    FilterPackSpec(
        pack_id="original",
        display_name="Original",
        version=1,
        description="Unmodified sensor color profile with identity Hald8 3D-LUT.",
        scene_tags=["natural", "neutral", "default"],
        default_params={
            "lut_intensity": 1.0,
            "skin_protect": 0.0,
            "halation": 0.0,
            "grain": 0.0,
            "vignette": 0.0,
        },
        transform=transform_original,
        seed_export=False,
    ),
    FilterPackSpec(
        pack_id="tiger_gold_200",
        display_name="Tiger Gold 200",
        version=1,
        description="Warm golden-hour street film stock with amber highlights and crisp latitude.",
        scene_tags=["golden_hour", "street", "portrait", "daylight", "warm"],
        default_params={
            "lut_intensity": 0.85,
            "skin_protect": 0.75,
            "halation": 0.22,
            "grain": 0.28,
            "vignette": 0.25,
        },
        transform=transform_tiger_gold_200,
    ),
    FilterPackSpec(
        pack_id="obsidian_noir",
        display_name="Obsidian Noir",
        version=1,
        description="High-contrast silver gelatin monochrome with obsidian shadow split-toning.",
        scene_tags=["monochrome", "street", "architecture", "portrait", "dramatic"],
        default_params={
            "lut_intensity": 0.95,
            "skin_protect": 0.20,
            "halation": 0.10,
            "grain": 0.45,
            "vignette": 0.40,
        },
        transform=transform_obsidian_noir,
    ),
    FilterPackSpec(
        pack_id="portra_velvet",
        display_name="Portra Velvet",
        version=1,
        description="Creamy editorial portrait palette with lifted shadows and gentle skin tones.",
        scene_tags=["portrait", "editorial", "soft_light", "couple", "indoor"],
        default_params={
            "lut_intensity": 0.80,
            "skin_protect": 0.90,
            "halation": 0.15,
            "grain": 0.22,
            "vignette": 0.18,
        },
        transform=transform_portra_velvet,
    ),
    FilterPackSpec(
        pack_id="cinestill_800t",
        display_name="CineStill 800T",
        version=1,
        description="Tungsten-balanced cinema film with cyan shadows and glowing amber highlights.",
        scene_tags=["night", "neon", "cafe", "tungsten", "urban"],
        default_params={
            "lut_intensity": 0.90,
            "skin_protect": 0.65,
            "halation": 0.55,
            "grain": 0.35,
            "vignette": 0.35,
        },
        transform=transform_cinestill_800t,
    ),
    FilterPackSpec(
        pack_id="fuji_classic_jade",
        display_name="Fuji Classic Jade",
        version=1,
        description="Muted editorial film aesthetic with deep jade greens and cool slate shadows.",
        scene_tags=["nature", "cafe", "travel", "overcast", "editorial"],
        default_params={
            "lut_intensity": 0.85,
            "skin_protect": 0.75,
            "halation": 0.12,
            "grain": 0.25,
            "vignette": 0.22,
        },
        transform=transform_fuji_classic_jade,
    ),
    FilterPackSpec(
        pack_id="instax_cream",
        display_name="Polaroid 600",
        version=1,
        description="Creamy instant Polaroid film with milky highlights and soft faded shadows.",
        scene_tags=["polaroid", "instant", "cafe", "portrait", "holiday"],
        default_params={
            "lut_intensity": 0.86,
            "skin_protect": 0.85,
            "halation": 0.24,
            "grain": 0.30,
            "vignette": 0.28,
        },
        transform=transform_instax_cream,
        seed_export=False,
    ),
    FilterPackSpec(
        pack_id="noel_velvet_500t",
        display_name="Noel Velvet 500T",
        version=1,
        description="Cozy Christmas cinema stock with velvet reds and glowing warm fairy lights.",
        scene_tags=["holiday", "christmas", "night", "cafe", "warm"],
        default_params={
            "lut_intensity": 0.88,
            "skin_protect": 0.86,
            "halation": 0.46,
            "grain": 0.28,
            "vignette": 0.26,
        },
        transform=transform_noel_velvet_500t,
        seed_export=False,
    ),
    FilterPackSpec(
        pack_id="tet_blossom_400h",
        display_name="Đào Xuân 400H",
        version=1,
        description="Luminous spring film flattering Ao Dai, peach/apricot blossoms, and clean skin.",
        scene_tags=["tet", "spring", "flowers", "portrait", "daylight"],
        default_params={
            "lut_intensity": 0.84,
            "skin_protect": 0.92,
            "halation": 0.16,
            "grain": 0.18,
            "vignette": 0.14,
        },
        transform=transform_tet_blossom_400h,
        seed_export=False,
    ),
    FilterPackSpec(
        pack_id="seoul_latte",
        display_name="Seoul Latte",
        version=1,
        description="Korean cream-beige cafe palette with soft oat-milk highlights.",
        scene_tags=["cafe", "indoor", "portrait", "soft_light", "pastel"],
        default_params={
            "lut_intensity": 0.82,
            "skin_protect": 0.88,
            "halation": 0.14,
            "grain": 0.18,
            "vignette": 0.16,
        },
        transform=transform_seoul_latte,
        seed_export=False,
    ),
    FilterPackSpec(
        pack_id="nostalgic_amber",
        display_name="Hội An Amber",
        version=1,
        description="Fujifilm Nostalgic Neg inspired heritage amber for old walls and sunset light.",
        scene_tags=["heritage", "golden_hour", "street", "tet", "warm"],
        default_params={
            "lut_intensity": 0.86,
            "skin_protect": 0.78,
            "halation": 0.28,
            "grain": 0.32,
            "vignette": 0.30,
        },
        transform=transform_nostalgic_amber,
        seed_export=False,
    ),
    FilterPackSpec(
        pack_id="okinawa_sea",
        display_name="Okinawa Blue",
        version=1,
        description="Crisp Japanese summer coastal film with turquoise ocean and clear sunlit sky.",
        scene_tags=["beach", "ocean", "daylight", "summer", "travel"],
        default_params={
            "lut_intensity": 0.86,
            "skin_protect": 0.84,
            "halation": 0.18,
            "grain": 0.20,
            "vignette": 0.18,
        },
        transform=transform_okinawa_sea,
        seed_export=False,
    ),
]


def _build_reference_preview_scene() -> np.ndarray:
    """Create a deterministic synthetic reference scene exercising sky, skin, foliage, and neon."""
    y = np.linspace(0.0, 1.0, PREVIEW_HEIGHT, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, PREVIEW_WIDTH, dtype=np.float32)[None, :]

    # Base sky-to-horizon warm gradient
    r = 0.18 + 0.55 * y + 0.18 * (1.0 - x)
    g = 0.26 + 0.36 * y + 0.08 * np.sin(x * np.pi)
    b = 0.58 - 0.28 * y + 0.12 * x
    scene = np.stack([r, g, b], axis=-1)

    # Foliage strip at lower third
    foliage_mask = np.clip((y - 0.62) / 0.12, 0.0, 1.0)[..., None]
    foliage_r, foliage_g, foliage_b = np.broadcast_arrays(
        0.14 + 0.08 * np.sin(x * 18.0),
        0.38 + 0.12 * np.cos(y * 14.0),
        0.18 + 0.05 * x,
    )
    foliage = np.stack([foliage_r, foliage_g, foliage_b], axis=-1)
    scene = scene * (1.0 - foliage_mask) + foliage * foliage_mask

    # Warm portrait skin-tone sphere in center-left
    dist_skin = np.sqrt(((x - 0.36) / 0.16) ** 2 + ((y - 0.52) / 0.22) ** 2)
    skin_mask = np.clip((1.0 - dist_skin) * 4.0, 0.0, 1.0)[..., None]
    shade = np.clip(0.65 + 0.35 * (0.42 - x) * 3.0, 0.35, 1.0)[..., None]
    skin_color = np.array([0.84, 0.64, 0.52], dtype=np.float32) * shade
    scene = scene * (1.0 - skin_mask) + skin_color * skin_mask

    # Bright specular / neon accent orb at upper-right
    dist_lamp = np.sqrt(((x - 0.76) / 0.10) ** 2 + ((y - 0.28) / 0.13) ** 2)
    lamp_glow = np.exp(-dist_lamp * dist_lamp * 3.2)[..., None]
    scene = scene + lamp_glow * np.array([0.85, 0.42, 0.18], dtype=np.float32)

    return np.clip(scene, 0.0, 1.0)


def _apply_lut_trilinear(image_rgb: np.ndarray, lut_grid: np.ndarray) -> np.ndarray:
    """Apply (64^3, 3) Hald8 LUT via trilinear interpolation to an HxWx3 [0,1] image."""
    cube = lut_grid.reshape(HALD_CUBE_SIZE, HALD_CUBE_SIZE, HALD_CUBE_SIZE, 3)
    scaled = np.clip(image_rgb, 0.0, 1.0) * float(HALD_CUBE_SIZE - 1)
    b0 = np.floor(scaled[..., 2]).astype(np.int32)
    g0 = np.floor(scaled[..., 1]).astype(np.int32)
    r0 = np.floor(scaled[..., 0]).astype(np.int32)
    b1 = np.minimum(b0 + 1, HALD_CUBE_SIZE - 1)
    g1 = np.minimum(g0 + 1, HALD_CUBE_SIZE - 1)
    r1 = np.minimum(r0 + 1, HALD_CUBE_SIZE - 1)

    fb = (scaled[..., 2] - b0)[..., None]
    fg = (scaled[..., 1] - g0)[..., None]
    fr = (scaled[..., 0] - r0)[..., None]

    c000 = cube[b0, g0, r0]
    c001 = cube[b0, g0, r1]
    c010 = cube[b0, g1, r0]
    c011 = cube[b0, g1, r1]
    c100 = cube[b1, g0, r0]
    c101 = cube[b1, g0, r1]
    c110 = cube[b1, g1, r0]
    c111 = cube[b1, g1, r1]

    c00 = c000 * (1.0 - fr) + c001 * fr
    c01 = c010 * (1.0 - fr) + c011 * fr
    c10 = c100 * (1.0 - fr) + c101 * fr
    c11 = c110 * (1.0 - fr) + c111 * fr

    c0 = c00 * (1.0 - fg) + c01 * fg
    c1 = c10 * (1.0 - fg) + c11 * fg
    return np.clip(c0 * (1.0 - fb) + c1 * fb, 0.0, 1.0)


def _render_preview(
    reference_scene: np.ndarray,
    lut_grid: np.ndarray,
    params: dict[str, float],
) -> Image.Image:
    graded = _apply_lut_trilinear(reference_scene, lut_grid)
    intensity = params["lut_intensity"]
    blended = reference_scene * (1.0 - intensity) + graded * intensity

    # Subtle vignette preview
    vignette_strength = params["vignette"]
    if vignette_strength > 0.0:
        yy, xx = np.mgrid[0:PREVIEW_HEIGHT, 0:PREVIEW_WIDTH]
        nx = (xx / float(PREVIEW_WIDTH - 1)) * 2.0 - 1.0
        ny = (yy / float(PREVIEW_HEIGHT - 1)) * 2.0 - 1.0
        dist_sq = (nx * nx + ny * ny) * 0.5
        vig = np.clip(1.0 - dist_sq * vignette_strength * 0.55, 0.25, 1.0)[..., None]
        blended = blended * vig

    rgb_u8 = np.round(np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(rgb_u8, mode="RGB")


def write_pack(
    target_dir: Path,
    spec: FilterPackSpec,
    identity_grid: np.ndarray,
    reference_scene: np.ndarray,
) -> str:
    target_dir.mkdir(parents=True, exist_ok=True)
    transformed_grid = np.clip(spec.transform(identity_grid), 0.0, 1.0)
    rgb_u8 = np.round(transformed_grid * 255.0).astype(np.uint8)
    alpha_u8 = np.full((HALD_PIXEL_COUNT, 1), 255, dtype=np.uint8)
    rgba_u8 = np.concatenate([rgb_u8, alpha_u8], axis=-1).reshape(
        HALD_IMAGE_SIZE,
        HALD_IMAGE_SIZE,
        4,
    )

    lut_path = target_dir / LUT_FILENAME
    Image.fromarray(rgba_u8, mode="RGBA").save(lut_path, format="PNG", compress_level=9)
    sha256_hex = hashlib.sha256(lut_path.read_bytes()).hexdigest().lower()

    preview_path = target_dir / PREVIEW_FILENAME
    preview_image = _render_preview(reference_scene, transformed_grid, spec.default_params)
    preview_image.save(preview_path, format="WEBP", quality=88, method=6)

    manifest = {
        "id": spec.pack_id,
        "display_name": spec.display_name,
        "version": spec.version,
        "description": spec.description,
        "scene_tags": spec.scene_tags,
        "default_params": spec.default_params,
        "lut_file": LUT_FILENAME,
        "preview_file": PREVIEW_FILENAME,
        "sha256": sha256_hex,
    }
    manifest_path = target_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return sha256_hex


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    seed_root = repo_root / "shared-spec" / "seed-filters"
    assets_root = repo_root / "app" / "src" / "main" / "assets" / "filters"

    identity_grid = build_identity_hald8_grid()
    reference_scene = _build_reference_preview_scene()

    for spec in FILTER_SPECS:
        if spec.seed_export:
            seed_sha = write_pack(seed_root / spec.pack_id, spec, identity_grid, reference_scene)
            print(f"[seed]   {spec.pack_id:20s} sha256={seed_sha}")
        asset_sha = write_pack(assets_root / spec.pack_id, spec, identity_grid, reference_scene)
        print(f"[assets] {spec.pack_id:20s} sha256={asset_sha}")


if __name__ == "__main__":
    main()
