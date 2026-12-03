"""Pydantic contracts shared across FastAPI routes, Filter Vault, and VLM Gateway."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FilterParams(BaseModel):
    """Default shader parameters for a 3D-LUT film filter pack."""

    model_config = ConfigDict(extra="forbid")

    lut_intensity: float = Field(ge=0.0, le=1.0)
    skin_protect: float = Field(ge=0.0, le=1.0)
    halation: float = Field(ge=0.0, le=1.0)
    grain: float = Field(ge=0.0, le=1.0)
    vignette: float = Field(ge=0.0, le=1.0)


class FilterManifestModel(BaseModel):
    """Validated `.tigrpack` manifest matching `tigrpack.schema.json`."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]{1,64}$")
    display_name: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    description: str | None = Field(default=None, max_length=256)
    scene_tags: list[str] = Field(min_length=1)
    default_params: FilterParams
    lut_file: Literal["lut_hald8.png"]
    preview_file: Literal["preview.webp"] | None = None
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class RemoteFilterCatalogEntry(BaseModel):
    """Catalog entry matching Android `RemoteFilterCatalogEntry`."""

    id: str = Field(pattern=r"^[a-z0-9_]{1,64}$")
    display_name: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    description: str | None = Field(default=None, max_length=256)
    scene_tags: list[str] = Field(min_length=1)
    default_params: FilterParams
    lut_file: str = "lut_hald8.png"
    lut_url: str
    preview_file: str | None = None
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class RemoteFilterCatalogResponse(BaseModel):
    """Catalog wrapper matching Android `RemoteFilterCatalog`."""

    packs: list[RemoteFilterCatalogEntry]


SubjectCategory = Literal["HER", "HIM", "DUO", "CREW"]
ShotScale = Literal["FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP"]
DirectorSource = Literal["cache", "gemini-2.5-flash", "gemini-2.5-flash-lite", "on_device_fallback"]


class DirectorAnalyzeRequest(BaseModel):
    """Input payload for `POST /v1/director/analyze`."""

    model_config = ConfigDict(extra="ignore")

    image_base64: str = Field(min_length=1)
    pitch_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    roll_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    zoom_ratio: float = Field(default=1.0, ge=0.25, le=10.0)
    subject_count: int = Field(default=1, ge=0, le=20)
    preferred_category: SubjectCategory | None = None
    device_id: str | None = Field(default=None, max_length=128)
    bypass_cache: bool = False


class AnchorBox(BaseModel):
    """Normalized pose overlay anchor inside the viewfinder."""

    model_config = ConfigDict(extra="forbid")

    cx: float = Field(ge=0.0, le=1.0)
    cy: float = Field(ge=0.0, le=1.0)
    h: float = Field(ge=0.05, le=1.0)


class CameraGuidance(BaseModel):
    """Camera framing adjustments and concise Vietnamese guidance."""

    model_config = ConfigDict(extra="forbid")

    delta_pitch_deg: float = Field(ge=-45.0, le=45.0)
    delta_roll_deg: float = Field(ge=-45.0, le=45.0)
    delta_zoom_log2: float = Field(ge=-2.0, le=2.0)
    anchor: AnchorBox
    vietnamese_tip: str = Field(min_length=1, max_length=48)


class DirectorAnalyzeResponse(BaseModel):
    """Output contract matching `director_analyze_response.schema.json`."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    source: DirectorSource
    fallback_recommended: bool
    cache_hit: bool
    dhash_hex: str = Field(pattern=r"^[a-f0-9]{16}$")
    scene_id: str
    shot_scale: ShotScale
    top_pose_ids: list[str] = Field(min_length=3, max_length=3)
    recommended_filter_id: str = Field(pattern=r"^[a-z0-9_]{1,64}$")
    camera_guidance: CameraGuidance
    latency_ms: float = Field(ge=0.0)
