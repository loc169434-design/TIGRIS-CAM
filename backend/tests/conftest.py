"""Shared test fixtures and synthetic image helpers for TIGRIS CAM backend tests."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = REPO_ROOT / "shared-spec"
DIRECTOR_SCHEMA_PATH = SPEC_DIR / "schemas" / "director_analyze_response.schema.json"
TIGRPACK_SCHEMA_PATH = SPEC_DIR / "schemas" / "tigrpack.schema.json"


def make_settings(**overrides) -> Settings:
    """Create Settings pointed at repo shared-spec with customizable overrides."""
    base = Settings(
        spec_dir=SPEC_DIR,
        gemini_api_key=None,
        primary_model="gemini-2.5-flash",
        secondary_model="gemini-2.5-flash-lite",
        vlm_timeout_s=2.0,
        rate_limit_burst=10.0,
        rate_limit_refill_per_sec=0.5,
        rate_limit_max_keys=2048,
        cache_ttl_s=300.0,
        cache_max_entries=512,
        cache_hamming_threshold=4,
        cb_failure_threshold=3,
        cb_cooldown_s=30.0,
        max_image_bytes=4 * 1024 * 1024,
    )
    return Settings(**{**base.__dict__, **overrides})


def make_synthetic_jpeg_bytes(
    *,
    width: int = 128,
    height: int = 96,
    top_rgb: tuple[int, int, int] = (230, 145, 95),
    bottom_rgb: tuple[int, int, int] = (28, 65, 80),
    brightness_delta: int = 0,
    seed: int = 0,
) -> bytes:
    """Generate a structured synthetic scene JPEG suitable for dHash and cue tests."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    top = np.array(top_rgb, dtype=np.float32)
    bottom = np.array(bottom_rgb, dtype=np.float32)
    grad = top * (1.0 - y[..., None]) + bottom * y[..., None]

    # Add deterministic asymmetric structure so dHash has rich non-zero gradients
    phase = (seed % 7) * 0.35
    wave = 22.0 * np.sin(x * (3.2 + phase) + y * 1.7)
    arr = grad + wave[..., None] + float(brightness_delta)
    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def encode_b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def load_director_schema() -> dict:
    return json.loads(DIRECTOR_SCHEMA_PATH.read_text(encoding="utf-8"))


def load_tigrpack_schema() -> dict:
    return json.loads(TIGRPACK_SCHEMA_PATH.read_text(encoding="utf-8"))
