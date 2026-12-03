# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "jsonschema",
#     "numpy",
#     "pillow",
# ]
# ///
"""Generate TIGRIS CAM OTA-only 3D-LUT Hald level 8 filter packs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import jsonschema
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from generate_seed_filters import (  # noqa: E402
    LUT_FILENAME,
    MANIFEST_FILENAME,
    FilterPackSpec,
    _adjust_saturation,
    _apply_matrix,
    _build_reference_preview_scene,
    _smooth_s_curve,
    _split_tone,
    build_identity_hald8_grid,
    write_pack,
)


def transform_saigon_dusk_400(rgb: np.ndarray) -> np.ndarray:
    """Saigon twilight 400-speed look: warm golden-magenta highlights + deep Mekong teal shadows."""
    out = _smooth_s_curve(rgb, 0.30)
    out = out * 0.93 + 0.020
    out = _apply_matrix(
        out,
        [
            [1.04, 0.02, -0.02],
            [-0.01, 0.99, 0.02],
            [-0.02, 0.02, 1.03],
        ],
    )
    out = _split_tone(
        out,
        shadow_tint=(-0.032, 0.016, 0.034),
        highlight_tint=(0.062, 0.022, 0.024),
        balance=0.50,
    )
    out = _adjust_saturation(out, 1.10)
    out = out - 0.05 * np.maximum(out - 0.83, 0.0)
    return np.clip(out, 0.0, 1.0)


OTA_FILTER_SPECS: list[FilterPackSpec] = [
    FilterPackSpec(
        pack_id="saigon_dusk_400",
        display_name="Saigon Dusk 400",
        version=1,
        description=(
            "Warm golden-magenta Saigon twilight highlights balanced with deep Mekong teal shadows."
        ),
        scene_tags=["sunset", "golden_hour", "street", "rooftop", "urban"],
        default_params={
            "lut_intensity": 0.88,
            "skin_protect": 0.80,
            "halation": 0.38,
            "grain": 0.26,
            "vignette": 0.28,
        },
        transform=transform_saigon_dusk_400,
        seed_export=False,
    ),
]


def validate_pack_against_schema(pack_dir: Path, schema_path: Path) -> None:
    """Validate generated manifest.json against tigrpack.schema.json and verify LUT SHA-256."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    manifest = json.loads((pack_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=schema)

    lut_bytes = (pack_dir / LUT_FILENAME).read_bytes()
    actual_sha = hashlib.sha256(lut_bytes).hexdigest().lower()
    if actual_sha != manifest["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {pack_dir.name}: expected {manifest['sha256']}, got {actual_sha}"
        )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ota_root = repo_root / "shared-spec" / "ota-filters"
    schema_path = repo_root / "shared-spec" / "schemas" / "tigrpack.schema.json"

    identity_grid = build_identity_hald8_grid()
    reference_scene = _build_reference_preview_scene()

    for spec in OTA_FILTER_SPECS:
        pack_dir = ota_root / spec.pack_id
        ota_sha = write_pack(pack_dir, spec, identity_grid, reference_scene)
        validate_pack_against_schema(pack_dir, schema_path)
        print(f"[ota] {spec.pack_id:20s} sha256={ota_sha} (schema valid)")


if __name__ == "__main__":
    main()
