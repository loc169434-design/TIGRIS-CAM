"""Turnkey importer converting .cube 3D LUTs, Hald CLUT PNGs, or Before/After reference photo pairs
into TIGRIS CAM bundled Hald8 filter packs (`app/src/main/assets/filters/<pack_id>/`).

Usage examples:
  # 1. From an Adobe / CapCut / DaVinci .cube 3D LUT file:
  ml-training/.venv/bin/python shared-spec/tools/import_custom_filter_lut.py \
      --id instax_cream --name "Polaroid 600" --cube /path/to/look.cube

  # 2. From a Before + After graded photo pair:
  ml-training/.venv/bin/python shared-spec/tools/import_custom_filter_lut.py \
      --id seoul_latte --name "Seoul Latte" --before raw.jpg --after graded.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from generate_seed_filters import (
    HALD_CUBE_SIZE,
    HALD_IMAGE_SIZE,
    HALD_PIXEL_COUNT,
    LUT_FILENAME,
    MANIFEST_FILENAME,
    PREVIEW_FILENAME,
    _build_reference_preview_scene,
    _render_preview,
    build_identity_hald8_grid,
)


def parse_cube_3d_lut(cube_path: Path) -> tuple[int, np.ndarray]:
    """Parse an Adobe/Iridas `.cube` 3D LUT file into `(size, table[b, g, r, 3])`."""
    lut_size = 0
    rows: list[list[float]] = []
    for raw_line in cube_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE") or upper.startswith("DOMAIN_"):
            continue
        if upper.startswith("LUT_3D_SIZE"):
            lut_size = int(line.split()[-1])
            continue
        if upper.startswith("LUT_1D_SIZE"):
            raise ValueError("1D .cube LUT is not supported; please provide a 3D .cube LUT")
        parts = line.split()
        if len(parts) >= 3:
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if lut_size <= 1 or len(rows) != lut_size ** 3:
        raise ValueError(
            f"Invalid .cube LUT {cube_path}: size={lut_size}, parsed_rows={len(rows)}"
        )
    # .cube specification iterates R fastest, then G, then B -> reshape [B, G, R, 3]
    cube = np.asarray(rows, dtype=np.float32).reshape(lut_size, lut_size, lut_size, 3)
    return lut_size, np.clip(cube, 0.0, 1.0)


def sample_3d_cube_trilinear(cube: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Trilinearly resample an `N x N x N x 3` cube onto `rgb[..., 3]` in `[0, 1]`."""
    n = cube.shape[0]
    scaled = np.clip(rgb, 0.0, 1.0) * float(n - 1)
    r0 = np.floor(scaled[..., 0]).astype(np.int32)
    g0 = np.floor(scaled[..., 1]).astype(np.int32)
    b0 = np.floor(scaled[..., 2]).astype(np.int32)
    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)
    fr = (scaled[..., 0] - r0)[..., None]
    fg = (scaled[..., 1] - g0)[..., None]
    fb = (scaled[..., 2] - b0)[..., None]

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


def fit_polynomial_grade_from_pair(before_path: Path, after_path: Path) -> np.ndarray:
    """Fit a smooth degree-2 polynomial 3D color transform from a Before/After image pair."""
    before_img = Image.open(before_path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    after_img = Image.open(after_path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    x = np.asarray(before_img, dtype=np.float32).reshape(-1, 3) / 255.0
    y = np.asarray(after_img, dtype=np.float32).reshape(-1, 3) / 255.0

    def _design(rgb: np.ndarray) -> np.ndarray:
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        ones = np.ones_like(r)
        return np.stack([ones, r, g, b, r * r, g * g, b * b, r * g, g * b, r * b], axis=-1)

    phi = _design(x)
    reg = 1e-3 * np.eye(phi.shape[1], dtype=np.float32)
    weights = np.linalg.solve(phi.T @ phi + reg, phi.T @ y)
    grid = build_identity_hald8_grid()
    return np.clip(_design(grid) @ weights, 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, help="Snake_case filter pack ID")
    parser.add_argument("--name", required=True, help="User-facing display name")
    parser.add_argument("--description", default="Custom imported 3D-LUT film grade.")
    parser.add_argument("--cube", type=Path, default=None, help="Path to .cube 3D LUT file")
    parser.add_argument("--hald-png", type=Path, default=None, help="Path to 512x512 Hald8 PNG")
    parser.add_argument("--before", type=Path, default=None, help="Unedited reference image")
    parser.add_argument("--after", type=Path, default=None, help="Color-graded reference image")
    parser.add_argument("--skin-protect", type=float, default=0.82)
    parser.add_argument("--halation", type=float, default=0.20)
    parser.add_argument("--grain", type=float, default=0.22)
    parser.add_argument("--vignette", type=float, default=0.20)
    args = parser.parse_args()

    identity_grid = build_identity_hald8_grid()
    if args.cube is not None:
        _, cube = parse_cube_3d_lut(args.cube)
        transformed = sample_3d_cube_trilinear(cube, identity_grid)
    elif args.hald_png is not None:
        img = Image.open(args.hald_png).convert("RGB")
        if img.size != (HALD_IMAGE_SIZE, HALD_IMAGE_SIZE):
            raise ValueError(f"Expected 512x512 Hald8 PNG, got {img.size}")
        transformed = np.asarray(img, dtype=np.float32).reshape(HALD_PIXEL_COUNT, 3) / 255.0
    elif args.before is not None and args.after is not None:
        transformed = fit_polynomial_grade_from_pair(args.before, args.after)
    else:
        raise ValueError("Provide --cube, --hald-png, or both --before and --after")

    repo_root = Path(__file__).resolve().parents[2]
    target_dir = repo_root / "app" / "src" / "main" / "assets" / "filters" / args.id
    target_dir.mkdir(parents=True, exist_ok=True)

    rgb_u8 = np.round(np.clip(transformed, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha_u8 = np.full((HALD_PIXEL_COUNT, 1), 255, dtype=np.uint8)
    rgba_u8 = np.concatenate([rgb_u8, alpha_u8], axis=-1).reshape(
        HALD_IMAGE_SIZE,
        HALD_IMAGE_SIZE,
        4,
    )
    lut_path = target_dir / LUT_FILENAME
    Image.fromarray(rgba_u8, mode="RGBA").save(lut_path, format="PNG", compress_level=9)
    sha256_hex = hashlib.sha256(lut_path.read_bytes()).hexdigest().lower()

    params = {
        "lut_intensity": 0.86,
        "skin_protect": float(args.skin_protect),
        "halation": float(args.halation),
        "grain": float(args.grain),
        "vignette": float(args.vignette),
    }
    preview_img = _render_preview(_build_reference_preview_scene(), transformed, params)
    preview_img.save(target_dir / PREVIEW_FILENAME, format="WEBP", quality=88, method=6)

    manifest = {
        "id": args.id,
        "display_name": args.name,
        "version": 1,
        "description": args.description,
        "scene_tags": ["custom", "film", "portrait"],
        "default_params": params,
        "lut_file": LUT_FILENAME,
        "preview_file": PREVIEW_FILENAME,
        "sha256": sha256_hex,
    }
    (target_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[imported] {args.id} ({args.name}) -> {target_dir} (sha256={sha256_hex[:16]}...)")


if __name__ == "__main__":
    main()
