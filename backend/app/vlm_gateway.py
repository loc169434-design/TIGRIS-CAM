"""Multi-model Cloud VLM Director gateway with perceptual cache, circuit breakers, and fallback."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.circuit_breaker import CircuitBreaker
from app.dhash_cache import DHashCache, compute_dhash, format_dhash_hex
from app.filter_vault import FilterVault
from app.models import (
    AnchorBox,
    CameraGuidance,
    DirectorAnalyzeRequest,
    DirectorAnalyzeResponse,
    DirectorSource,
    ShotScale,
    SubjectCategory,
)
from app.taxonomy import TaxonomyRegistry

MAX_VIETNAMESE_TIP_LEN = 48
DEFAULT_TIP_VI = "Giữ máy ổn định và bấm chụp ngay"
_DIGITS_AND_SYMBOLS_RE = re.compile(r"[0-9°%]+")


class InvalidImageError(ValueError):
    """Raised when `image_base64` cannot be decoded as a valid image."""


class ImageTooLargeError(ValueError):
    """Raised when decoded image bytes exceed `max_image_bytes`."""


class VlmTransientError(RuntimeError):
    """Raised for retryable/failover-eligible upstream errors (429, 5xx, timeout)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class VlmSuggestion:
    """Structured scene/pose/filter suggestion returned by a VLM client."""

    scene_id: str
    shot_scale: ShotScale
    top_pose_ids: list[str]
    recommended_filter_id: str
    delta_pitch_deg: float
    delta_roll_deg: float
    delta_zoom_log2: float
    anchor: AnchorBox
    vietnamese_tip: str


class VlmModelClient(Protocol):
    """Pluggable async VLM model client interface for Google GenAI or test/eval mocks."""

    async def analyze(
        self,
        *,
        model_name: str,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        timeout_s: float,
    ) -> VlmSuggestion: ...


def _sanitize_vietnamese_tip(raw_tip: str | None) -> str:
    """Enforce concise plain Vietnamese tip <= 48 chars with zero technical numbers."""
    if not raw_tip:
        return DEFAULT_TIP_VI
    cleaned = _DIGITS_AND_SYMBOLS_RE.sub("", raw_tip)
    cleaned = " ".join(cleaned.split()).strip(" ,.-:;")
    if not cleaned:
        return DEFAULT_TIP_VI
    if len(cleaned) <= MAX_VIETNAMESE_TIP_LEN:
        return cleaned
    truncated = cleaned[:MAX_VIETNAMESE_TIP_LEN].rsplit(" ", 1)[0].strip()
    return truncated or cleaned[:MAX_VIETNAMESE_TIP_LEN]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def decode_and_validate_image(
    image_base64: str,
    *,
    max_image_bytes: int,
) -> tuple[bytes, str]:
    """Decode base64 JPEG/PNG/WebP payload and enforce decoded byte limit."""
    raw_str = image_base64.strip()
    if raw_str.startswith("data:") and "," in raw_str:
        _, raw_str = raw_str.split(",", 1)

    if not raw_str:
        raise InvalidImageError("Empty base64 image payload")

    # Quick pre-check before allocating full decoded buffer
    estimated_bytes = (len(raw_str) * 3) // 4
    if estimated_bytes > max_image_bytes + 1024:
        raise ImageTooLargeError(f"Decoded image exceeds {max_image_bytes} bytes limit")

    try:
        image_bytes = base64.b64decode(raw_str, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("Invalid base64 image encoding") from exc

    if len(image_bytes) == 0:
        raise InvalidImageError("Decoded image is empty")
    if len(image_bytes) > max_image_bytes:
        raise ImageTooLargeError(
            f"Decoded image size {len(image_bytes)} exceeds limit {max_image_bytes}"
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("Payload is not a supported image") from exc

    mime_map = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
    }
    mime_type = mime_map.get(fmt)
    if mime_type is None:
        raise InvalidImageError(f"Unsupported image format '{fmt}'; expected JPEG, PNG, or WebP")

    return image_bytes, mime_type


class GoogleGenAiClient:
    """Official `google-genai` SDK client for Gemini 2.5 Flash / Flash-Lite."""

    def __init__(self, api_key: str) -> None:
        from google import genai  # imported lazily when live key is present

        self._client = genai.Client(api_key=api_key)

    async def analyze(
        self,
        *,
        model_name: str,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        timeout_s: float,
    ) -> VlmSuggestion:
        from google.genai import errors as genai_errors
        from google.genai import types

        def _call_sync() -> str:
            response = self._client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=512,
                    response_mime_type="application/json",
                ),
            )
            return response.text or ""

        try:
            raw_text = await asyncio.wait_for(asyncio.to_thread(_call_sync), timeout=timeout_s)
        except TimeoutError as exc:
            raise VlmTransientError(f"Model {model_name} timed out", status_code=504) from exc
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in (429, 500, 502, 503, 504) or code is None:
                raise VlmTransientError(
                    f"Gemini API error ({code}) on {model_name}: {exc}",
                    status_code=code,
                ) from exc
            raise ValueError(f"Gemini non-retryable error ({code}): {exc}") from exc
        except (httpx.HTTPError, OSError) as exc:
            raise VlmTransientError(f"Network error on {model_name}: {exc}") from exc

        try:
            data: dict[str, Any] = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise VlmTransientError(f"Invalid JSON from {model_name}") from exc

        anchor_raw = data.get("anchor") or {}
        return VlmSuggestion(
            scene_id=str(data.get("scene_id", "")),
            shot_scale=str(data.get("shot_scale", "FULL_BODY")),  # type: ignore[arg-type]
            top_pose_ids=[str(p) for p in (data.get("top_pose_ids") or [])],
            recommended_filter_id=str(data.get("recommended_filter_id", "original")),
            delta_pitch_deg=float(data.get("delta_pitch_deg", 0.0)),
            delta_roll_deg=float(data.get("delta_roll_deg", 0.0)),
            delta_zoom_log2=float(data.get("delta_zoom_log2", 0.0)),
            anchor=AnchorBox(
                cx=_clamp(float(anchor_raw.get("cx", 0.5)), 0.0, 1.0),
                cy=_clamp(float(anchor_raw.get("cy", 0.52)), 0.0, 1.0),
                h=_clamp(float(anchor_raw.get("h", 0.68)), 0.05, 1.0),
            ),
            vietnamese_tip=_sanitize_vietnamese_tip(str(data.get("vietnamese_tip", ""))),
        )


class LocalFallbackAnalyzer:
    """Zero-cost deterministic visual + telemetry analyzer when cloud VLM is unavailable."""

    def __init__(self, taxonomy: TaxonomyRegistry, vault: FilterVault) -> None:
        self.taxonomy = taxonomy
        self.vault = vault

    def analyze(
        self,
        *,
        image_bytes: bytes,
        request: DirectorAnalyzeRequest,
    ) -> VlmSuggestion:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0

        r = arr[..., 0]
        g = arr[..., 1]
        b = arr[..., 2]
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

        mean_luma = float(np.mean(luma))
        contrast = float(np.std(luma))
        warmth = float(np.mean(r - b))
        dusk_magenta = float(np.mean((r + b) * 0.5 - g))
        green_ratio = float(np.mean((g > r + 0.04) & (g > b + 0.04)))
        blue_ratio = float(np.mean((b > r + 0.06) & (b > g + 0.02)))

        shot_scale = self.taxonomy.infer_shot_scale(request.zoom_ratio)
        subject_group = self.taxonomy.infer_subject_group(
            request.subject_count,
            request.preferred_category,
        )

        scene_id = self._classify_scene(
            mean_luma=mean_luma,
            contrast=contrast,
            warmth=warmth,
            dusk_magenta=dusk_magenta,
            green_ratio=green_ratio,
            blue_ratio=blue_ratio,
            shot_scale=shot_scale,
            pitch_deg=request.pitch_deg,
        )
        top_poses = self.taxonomy.rank_poses(
            scene_id=scene_id,
            shot_scale=shot_scale,
            subject_group=subject_group,
        )
        recommended_filter = self._pick_filter(
            scene_id=scene_id,
            shot_scale=shot_scale,
            warmth=warmth,
            dusk_magenta=dusk_magenta,
            contrast=contrast,
        )

        primary_pose = self.taxonomy.pose_by_id[top_poses[0]]
        delta_pitch = round(_clamp(-request.pitch_deg * 0.65, -45.0, 45.0), 2)
        delta_roll = round(_clamp(-request.roll_deg, -45.0, 45.0), 2)
        delta_zoom = 0.2 if request.zoom_ratio < 0.7 else 0.0
        tip = self._pick_vietnamese_tip(
            request=request,
            scene_id=scene_id,
            subject_group=subject_group,
        )

        return VlmSuggestion(
            scene_id=scene_id,
            shot_scale=shot_scale,
            top_pose_ids=top_poses,
            recommended_filter_id=recommended_filter,
            delta_pitch_deg=delta_pitch,
            delta_roll_deg=delta_roll,
            delta_zoom_log2=delta_zoom,
            anchor=primary_pose.default_anchor,
            vietnamese_tip=tip,
        )

    def _classify_scene(
        self,
        *,
        mean_luma: float,
        contrast: float,
        warmth: float,
        dusk_magenta: float,
        green_ratio: float,
        blue_ratio: float,
        shot_scale: ShotScale,
        pitch_deg: float,
    ) -> str:
        if mean_luma < 0.24:
            return "night_city"
        if green_ratio >= 0.20:
            return "park_foliage"
        if blue_ratio >= 0.22 and warmth < 0.0:
            return "waterfront_beach"
        if dusk_magenta >= 0.07 or (warmth >= 0.09 and mean_luma < 0.65):
            return "railing_balcony" if shot_scale != "FULL_BODY" else "street_walkway"
        if contrast >= 0.24 and abs(pitch_deg) >= 8.0:
            return "stairs_steps"
        if mean_luma < 0.45:
            return "indoor_window" if shot_scale == "PORTRAIT_CLOSEUP" else "cafe_table"
        if contrast >= 0.20:
            return "wall_facade"
        return "open_plaza"

    def _pick_filter(
        self,
        *,
        scene_id: str,
        shot_scale: ShotScale,
        warmth: float,
        dusk_magenta: float,
        contrast: float,
    ) -> str:
        valid_filters = self.vault.pack_ids | {"original"}
        if scene_id == "night_city" and "cinestill_800t" in valid_filters:
            return "cinestill_800t"
        if scene_id == "park_foliage" and "fuji_classic_jade" in valid_filters:
            return "fuji_classic_jade"
        if (
            dusk_magenta >= 0.06
            or (
                warmth >= 0.08
                and scene_id in {"railing_balcony", "street_walkway", "waterfront_beach"}
            )
        ) and "saigon_dusk_400" in valid_filters:
            return "saigon_dusk_400"
        if (
            scene_id in {"cafe_table", "indoor_window"} or shot_scale == "PORTRAIT_CLOSEUP"
        ) and "portra_velvet" in valid_filters:
            return "portra_velvet"
        if contrast >= 0.25 and abs(warmth) < 0.04 and "obsidian_noir" in valid_filters:
            return "obsidian_noir"
        if "tiger_gold_200" in valid_filters:
            return "tiger_gold_200"
        return "original"

    def _pick_vietnamese_tip(
        self,
        *,
        request: DirectorAnalyzeRequest,
        scene_id: str,
        subject_group: SubjectCategory,
    ) -> str:
        if abs(request.roll_deg) >= 4.0:
            tip = "Nghiêng nhẹ máy để cân đường chân trời"
        elif request.pitch_deg > 5.0:
            tip = "Hạ nhẹ góc máy xuống cho cân đối"
        elif request.pitch_deg < -5.0:
            tip = "Nâng nhẹ góc máy lên ngang tầm mắt"
        elif scene_id == "night_city":
            tip = "Giữ chắc tay máy và tránh nguồn sáng gắt"
        elif subject_group == "DUO":
            tip = "Đứng gần nhau hơn và giữ khung cân đối"
        elif subject_group == "CREW":
            tip = "Xếp hàng ngang đều nhau trước ống kính"
        else:
            tip = DEFAULT_TIP_VI
        return _sanitize_vietnamese_tip(tip)


class DirectorGateway:
    """Orchestrates dHash caching, primary/secondary VLM circuit breakers, and fallback."""

    def __init__(
        self,
        *,
        taxonomy: TaxonomyRegistry,
        vault: FilterVault,
        cache: DHashCache,
        primary_model: str,
        secondary_model: str,
        primary_breaker: CircuitBreaker,
        secondary_breaker: CircuitBreaker,
        vlm_client: VlmModelClient | None = None,
        vlm_timeout_s: float = 8.0,
        max_image_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.taxonomy = taxonomy
        self.vault = vault
        self.cache = cache
        self.primary_model = primary_model
        self.secondary_model = secondary_model
        self.primary_breaker = primary_breaker
        self.secondary_breaker = secondary_breaker
        self.vlm_client = vlm_client
        self.vlm_timeout_s = vlm_timeout_s
        self.max_image_bytes = max_image_bytes
        self.fallback_analyzer = LocalFallbackAnalyzer(taxonomy=taxonomy, vault=vault)

    @property
    def vlm_mode(self) -> str:
        return "live" if self.vlm_client is not None else "on_device_fallback"

    def _build_prompt(
        self,
        request: DirectorAnalyzeRequest,
        shot_scale: ShotScale,
        subject_group: SubjectCategory,
    ) -> str:
        available_filters = sorted(self.vault.pack_ids | {"original"})
        return (
            "You are TIGRIS CAM AI Director. Analyze this camera frame and return JSON ONLY "
            "with keys: scene_id, shot_scale, top_pose_ids (exactly 3 distinct ids), "
            "recommended_filter_id, delta_pitch_deg, delta_roll_deg, delta_zoom_log2, "
            "anchor {cx, cy, h}, vietnamese_tip.\n"
            f"Allowed scene_id: {list(self.taxonomy.scene_classes)}\n"
            f"Allowed shot_scale: {list(self.taxonomy.shot_scales)} (hint: {shot_scale})\n"
            f"Allowed pose_ids: {sorted(self.taxonomy.pose_ids)} (group: {subject_group})\n"
            f"Allowed filter_ids: {available_filters}\n"
            f"Telemetry: pitch_deg={request.pitch_deg:.1f}, roll_deg={request.roll_deg:.1f}, "
            f"zoom_ratio={request.zoom_ratio:.2f}, subject_count={request.subject_count}.\n"
            "Constraint: vietnamese_tip must be plain Vietnamese <= 48 chars with ZERO digits."
        )

    def _normalize_suggestion(
        self,
        suggestion: VlmSuggestion,
        *,
        request: DirectorAnalyzeRequest,
    ) -> VlmSuggestion:
        shot_scale: ShotScale = (
            suggestion.shot_scale
            if suggestion.shot_scale in self.taxonomy.shot_scales
            else self.taxonomy.infer_shot_scale(request.zoom_ratio)
        )
        subject_group = self.taxonomy.infer_subject_group(
            request.subject_count,
            request.preferred_category,
        )
        scene_id = (
            suggestion.scene_id
            if suggestion.scene_id in self.taxonomy.scene_set
            else "street_walkway"
        )
        top_poses = self.taxonomy.normalize_top_poses(
            suggestion.top_pose_ids,
            scene_id=scene_id,
            shot_scale=shot_scale,
            subject_group=subject_group,
        )
        valid_filters = self.vault.pack_ids | {"original"}
        filter_id = (
            suggestion.recommended_filter_id
            if suggestion.recommended_filter_id in valid_filters
            else "original"
        )
        return VlmSuggestion(
            scene_id=scene_id,
            shot_scale=shot_scale,
            top_pose_ids=top_poses,
            recommended_filter_id=filter_id,
            delta_pitch_deg=round(_clamp(suggestion.delta_pitch_deg, -45.0, 45.0), 2),
            delta_roll_deg=round(_clamp(suggestion.delta_roll_deg, -45.0, 45.0), 2),
            delta_zoom_log2=round(_clamp(suggestion.delta_zoom_log2, -2.0, 2.0), 3),
            anchor=AnchorBox(
                cx=_clamp(suggestion.anchor.cx, 0.0, 1.0),
                cy=_clamp(suggestion.anchor.cy, 0.0, 1.0),
                h=_clamp(suggestion.anchor.h, 0.05, 1.0),
            ),
            vietnamese_tip=_sanitize_vietnamese_tip(suggestion.vietnamese_tip),
        )

    async def _try_model(
        self,
        *,
        model_name: str,
        breaker: CircuitBreaker,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
    ) -> VlmSuggestion | None:
        if self.vlm_client is None:
            return None
        if not breaker.allow_request():
            return None
        try:
            suggestion = await self.vlm_client.analyze(
                model_name=model_name,
                image_bytes=image_bytes,
                mime_type=mime_type,
                prompt=prompt,
                timeout_s=self.vlm_timeout_s,
            )
            breaker.record_success()
            return suggestion
        except VlmTransientError:
            breaker.record_failure()
            return None
        except Exception:
            breaker.record_failure()
            return None

    async def analyze(self, request: DirectorAnalyzeRequest) -> DirectorAnalyzeResponse:
        """Execute full dHash cache -> primary/secondary VLM -> local fallback pipeline."""
        start_ns = time.perf_counter_ns()
        request_id = str(uuid.uuid4())

        image_bytes, mime_type = decode_and_validate_image(
            request.image_base64,
            max_image_bytes=self.max_image_bytes,
        )
        dhash = compute_dhash(image_bytes)
        dhash_hex = format_dhash_hex(dhash)

        shot_scale = self.taxonomy.infer_shot_scale(request.zoom_ratio)
        subject_group = self.taxonomy.infer_subject_group(
            request.subject_count,
            request.preferred_category,
        )
        bucket = (shot_scale, subject_group)

        if not request.bypass_cache:
            cached = self.cache.get(dhash, bucket)
            if cached is not None:
                latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
                return cached.model_copy(
                    update={
                        "request_id": request_id,
                        "source": "cache",
                        "cache_hit": True,
                        "fallback_recommended": False,
                        "dhash_hex": dhash_hex,
                        "latency_ms": latency_ms,
                    }
                )

        source: DirectorSource = "on_device_fallback"
        fallback_recommended = True
        suggestion: VlmSuggestion | None = None

        if self.vlm_client is not None:
            prompt = self._build_prompt(request, shot_scale, subject_group)
            raw_primary = await self._try_model(
                model_name=self.primary_model,
                breaker=self.primary_breaker,
                image_bytes=image_bytes,
                mime_type=mime_type,
                prompt=prompt,
            )
            if raw_primary is not None:
                suggestion = self._normalize_suggestion(raw_primary, request=request)
                source = self.primary_model  # type: ignore[assignment]
                fallback_recommended = False
            else:
                raw_secondary = await self._try_model(
                    model_name=self.secondary_model,
                    breaker=self.secondary_breaker,
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                    prompt=prompt,
                )
                if raw_secondary is not None:
                    suggestion = self._normalize_suggestion(raw_secondary, request=request)
                    source = self.secondary_model  # type: ignore[assignment]
                    fallback_recommended = False

        if suggestion is None:
            suggestion = self.fallback_analyzer.analyze(image_bytes=image_bytes, request=request)
            source = "on_device_fallback"
            fallback_recommended = True

        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
        response = DirectorAnalyzeResponse(
            request_id=request_id,
            source=source,
            fallback_recommended=fallback_recommended,
            cache_hit=False,
            dhash_hex=dhash_hex,
            scene_id=suggestion.scene_id,
            shot_scale=suggestion.shot_scale,
            top_pose_ids=suggestion.top_pose_ids,
            recommended_filter_id=suggestion.recommended_filter_id,
            camera_guidance=CameraGuidance(
                delta_pitch_deg=suggestion.delta_pitch_deg,
                delta_roll_deg=suggestion.delta_roll_deg,
                delta_zoom_log2=suggestion.delta_zoom_log2,
                anchor=suggestion.anchor,
                vietnamese_tip=suggestion.vietnamese_tip,
            ),
            latency_ms=latency_ms,
        )

        if not fallback_recommended:
            self.cache.put(dhash, bucket, response)

        return response
