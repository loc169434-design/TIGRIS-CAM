"""FastAPI application for TIGRIS CAM OTA Filter Vault & Cloud VLM Director Gateway."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app import __version__
from app.circuit_breaker import CircuitBreaker
from app.config import Settings
from app.dhash_cache import DHashCache
from app.filter_vault import FilterVault, InvalidPackIdError, PackNotFoundError
from app.model_vault import DirectorModelMetadataResponse, ModelNotFoundError, ModelVault
from app.models import DirectorAnalyzeRequest, DirectorAnalyzeResponse, RemoteFilterCatalogResponse
from app.rate_limiter import TokenBucketRateLimiter
from app.taxonomy import TaxonomyRegistry
from app.vlm_gateway import (
    DirectorGateway,
    GoogleGenAiClient,
    ImageTooLargeError,
    InvalidImageError,
    VlmModelClient,
)


@dataclass
class AppContainer:
    """Dependency container attached to `app.state.container`."""

    settings: Settings
    taxonomy: TaxonomyRegistry
    vault: FilterVault
    model_vault: ModelVault
    rate_limiter: TokenBucketRateLimiter
    cache: DHashCache
    primary_breaker: CircuitBreaker
    secondary_breaker: CircuitBreaker
    gateway: DirectorGateway


def create_app(
    settings: Settings | None = None,
    *,
    vlm_client: VlmModelClient | None = None,
    clock: Callable[[], float] | None = None,
    model_dir: Path | None = None,
) -> FastAPI:
    """Application factory supporting injectable VLM clients and deterministic clocks."""
    cfg = settings or Settings.from_env()
    taxonomy = TaxonomyRegistry(cfg.spec_dir / "poses" / "taxonomy_v1.json")
    vault = FilterVault(cfg.spec_dir)
    model_vault = ModelVault(model_dir)

    limiter_kwargs: dict = {
        "burst": cfg.rate_limit_burst,
        "refill_per_sec": cfg.rate_limit_refill_per_sec,
        "max_keys": cfg.rate_limit_max_keys,
    }
    cache_kwargs: dict = {
        "ttl_s": cfg.cache_ttl_s,
        "max_entries": cfg.cache_max_entries,
        "hamming_threshold": cfg.cache_hamming_threshold,
    }
    cb_kwargs: dict = {
        "failure_threshold": cfg.cb_failure_threshold,
        "cooldown_s": cfg.cb_cooldown_s,
    }
    if clock is not None:
        limiter_kwargs["clock"] = clock
        cache_kwargs["clock"] = clock
        cb_kwargs["clock"] = clock

    rate_limiter = TokenBucketRateLimiter(**limiter_kwargs)
    cache = DHashCache(**cache_kwargs)
    primary_breaker = CircuitBreaker(cfg.primary_model, **cb_kwargs)
    secondary_breaker = CircuitBreaker(cfg.secondary_model, **cb_kwargs)

    effective_client = vlm_client
    if effective_client is None and cfg.gemini_api_key:
        effective_client = GoogleGenAiClient(cfg.gemini_api_key)

    gateway = DirectorGateway(
        taxonomy=taxonomy,
        vault=vault,
        cache=cache,
        primary_model=cfg.primary_model,
        secondary_model=cfg.secondary_model,
        primary_breaker=primary_breaker,
        secondary_breaker=secondary_breaker,
        vlm_client=effective_client,
        vlm_timeout_s=cfg.vlm_timeout_s,
        max_image_bytes=cfg.max_image_bytes,
    )

    container = AppContainer(
        settings=cfg,
        taxonomy=taxonomy,
        vault=vault,
        model_vault=model_vault,
        rate_limiter=rate_limiter,
        cache=cache,
        primary_breaker=primary_breaker,
        secondary_breaker=secondary_breaker,
        gateway=gateway,
    )

    fastapi_app = FastAPI(
        title="TIGRIS CAM Backend",
        version=__version__,
        description="OTA 3D-LUT Filter Vault and Cloud VLM Director Gateway ($0/month tier).",
    )
    fastapi_app.state.container = container

    @fastapi_app.get("/health")
    def health() -> dict:
        c: AppContainer = fastapi_app.state.container
        return {
            "status": "ok",
            "version": __version__,
            "taxonomy": {
                "scenes": len(c.taxonomy.scene_classes),
                "poses": len(c.taxonomy.poses),
                "filters": c.vault.pack_count,
            },
            "vault_pack_count": c.vault.pack_count,
            "vlm_mode": c.gateway.vlm_mode,
            "cache": c.cache.stats(),
            "circuit_breakers": {
                c.settings.primary_model: c.primary_breaker.snapshot(),
                c.settings.secondary_model: c.secondary_breaker.snapshot(),
            },
        }

    @fastapi_app.get("/v1/filters", response_model=RemoteFilterCatalogResponse)
    @fastapi_app.get("/v1/filters/catalog", response_model=RemoteFilterCatalogResponse)
    def get_filters_catalog() -> RemoteFilterCatalogResponse:
        c: AppContainer = fastapi_app.state.container
        return RemoteFilterCatalogResponse(packs=c.vault.list_catalog())

    def _resolve_pack(pack_id: str):
        c: AppContainer = fastapi_app.state.container
        try:
            return c.vault.get_pack(pack_id)
        except InvalidPackIdError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PackNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.get("/v1/filters/{pack_id}/manifest.json")
    def get_filter_manifest(pack_id: str) -> Response:
        pack = _resolve_pack(pack_id)
        return Response(
            content=pack.manifest_bytes,
            media_type="application/json",
            headers={"Cache-Control": "public, max-age=300"},
        )

    @fastapi_app.get("/v1/filters/{pack_id}/lut_hald8.png")
    def get_filter_lut(pack_id: str) -> Response:
        pack = _resolve_pack(pack_id)
        return Response(
            content=pack.lut_bytes,
            media_type="image/png",
            headers={
                "ETag": f'"{pack.manifest.sha256}"',
                "X-Content-SHA256": pack.manifest.sha256,
                "Cache-Control": "public, max-age=86400",
            },
        )

    @fastapi_app.get("/v1/filters/{pack_id}/preview.webp")
    def get_filter_preview(pack_id: str) -> Response:
        pack = _resolve_pack(pack_id)
        if pack.preview_bytes is None:
            raise HTTPException(status_code=404, detail=f"No preview for pack '{pack_id}'")
        return Response(
            content=pack.preview_bytes,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @fastapi_app.get("/v1/filters/{pack_id}/pack")
    def get_filter_tigrpack(pack_id: str) -> Response:
        pack = _resolve_pack(pack_id)
        return Response(
            content=pack.archive_bytes,
            media_type="application/vnd.tigriscam.pack+zip",
            headers={
                "Content-Disposition": f'attachment; filename="{pack.manifest.id}.tigrpack"',
                "ETag": f'"{pack.manifest.sha256}"',
                "X-Content-SHA256": pack.manifest.sha256,
            },
        )

    @fastapi_app.get("/v1/models/director", response_model=DirectorModelMetadataResponse)
    def get_director_model_metadata() -> DirectorModelMetadataResponse:
        c: AppContainer = fastapi_app.state.container
        try:
            return c.model_vault.get_director_model().metadata
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.get("/v1/models/director/tigris_director_fp16.tflite")
    def get_director_model_binary(request: Request) -> Response:
        c: AppContainer = fastapi_app.state.container
        try:
            bundle = c.model_vault.get_director_model()
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        etag = f'"{bundle.metadata.sha256}"'
        headers = {
            "ETag": etag,
            "X-Content-SHA256": bundle.metadata.sha256,
            "Cache-Control": "public, max-age=86400",
        }
        if_none_match = request.headers.get("If-None-Match", "").strip()
        if if_none_match and etag in {tok.strip() for tok in if_none_match.split(",")}:
            return Response(status_code=304, headers=headers)

        headers["Content-Length"] = str(bundle.metadata.size_bytes)
        return StreamingResponse(
            bundle.iter_bytes(),
            media_type="application/octet-stream",
            headers=headers,
        )

    @fastapi_app.post("/v1/director/analyze", response_model=DirectorAnalyzeResponse)
    async def analyze_director(
        payload: DirectorAnalyzeRequest,
        request: Request,
    ) -> DirectorAnalyzeResponse | JSONResponse:
        c: AppContainer = fastapi_app.state.container
        rate_key = _resolve_rate_limit_key(payload, request)
        allowed, retry_after_s = c.rate_limiter.allow(rate_key)
        if not allowed:
            retry_after_header = str(max(1, math.ceil(retry_after_s)))
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded", "retry_after_s": round(retry_after_s, 2)},
                headers={"Retry-After": retry_after_header},
            )

        try:
            return await c.gateway.analyze(payload)
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return fastapi_app


def _resolve_rate_limit_key(payload: DirectorAnalyzeRequest, request: Request) -> str:
    if payload.device_id and payload.device_id.strip():
        return f"dev:{payload.device_id.strip()}"
    header_device_id = request.headers.get("X-Device-Id", "").strip()
    if header_device_id:
        return f"dev:{header_device_id}"
    forwarded_for = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    if forwarded_for:
        return f"ip:{forwarded_for}"
    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"


app = create_app()
