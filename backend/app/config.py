"""Runtime configuration for TIGRIS CAM backend loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_spec_dir() -> Path:
    env_dir = os.getenv("TIGRIS_SPEC_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "shared-spec").resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable service settings."""

    spec_dir: Path
    gemini_api_key: str | None
    primary_model: str
    secondary_model: str
    vlm_timeout_s: float
    rate_limit_burst: float
    rate_limit_refill_per_sec: float
    rate_limit_max_keys: int
    cache_ttl_s: float
    cache_max_entries: int
    cache_hamming_threshold: int
    cb_failure_threshold: int
    cb_cooldown_s: float
    max_image_bytes: int

    @classmethod
    def from_env(cls) -> Settings:
        """Build Settings from process environment with safe $0/month defaults."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        return cls(
            spec_dir=_default_spec_dir(),
            gemini_api_key=api_key,
            primary_model=os.getenv("TIGRIS_PRIMARY_MODEL", "gemini-2.5-flash"),
            secondary_model=os.getenv("TIGRIS_SECONDARY_MODEL", "gemini-2.5-flash-lite"),
            vlm_timeout_s=float(os.getenv("TIGRIS_VLM_TIMEOUT_S", "8.0")),
            rate_limit_burst=float(os.getenv("TIGRIS_RATE_LIMIT_BURST", "10.0")),
            rate_limit_refill_per_sec=float(os.getenv("TIGRIS_RATE_LIMIT_REFILL_PER_SEC", "0.5")),
            rate_limit_max_keys=int(os.getenv("TIGRIS_RATE_LIMIT_MAX_KEYS", "2048")),
            cache_ttl_s=float(os.getenv("TIGRIS_CACHE_TTL_S", "300.0")),
            cache_max_entries=int(os.getenv("TIGRIS_CACHE_MAX_ENTRIES", "512")),
            cache_hamming_threshold=int(os.getenv("TIGRIS_CACHE_HAMMING_THRESHOLD", "4")),
            cb_failure_threshold=int(os.getenv("TIGRIS_CB_FAILURE_THRESHOLD", "3")),
            cb_cooldown_s=float(os.getenv("TIGRIS_CB_COOLDOWN_S", "30.0")),
            max_image_bytes=int(os.getenv("TIGRIS_MAX_IMAGE_BYTES", str(4 * 1024 * 1024))),
        )
