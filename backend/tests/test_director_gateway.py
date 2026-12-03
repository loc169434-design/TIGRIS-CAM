"""Tests for dHash cache, bucket isolation, rate limiter, circuit breaker, and VLM gateway."""

from __future__ import annotations

import jsonschema
from fastapi.testclient import TestClient

from app.circuit_breaker import CircuitBreaker, CircuitState
from app.dhash_cache import DHashCache, compute_dhash, format_dhash_hex, hamming_distance
from app.main import create_app
from app.models import AnchorBox
from app.rate_limiter import TokenBucketRateLimiter
from app.vlm_gateway import VlmModelClient, VlmSuggestion, VlmTransientError
from tests.conftest import (
    encode_b64,
    load_director_schema,
    make_settings,
    make_synthetic_jpeg_bytes,
)


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ScriptedVlmClient(VlmModelClient):
    """Injectable mock VLM client supporting per-model scripted errors and call tracking."""

    def __init__(self, *, fail_models: set[str] | None = None) -> None:
        self.fail_models = fail_models or set()
        self.calls: list[str] = []

    async def analyze(
        self,
        *,
        model_name: str,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        timeout_s: float,
    ) -> VlmSuggestion:
        self.calls.append(model_name)
        if model_name in self.fail_models:
            raise VlmTransientError(f"Simulated 429 on {model_name}", status_code=429)
        return VlmSuggestion(
            scene_id="railing_balcony",
            shot_scale="HALF_BODY",
            top_pose_ids=[
                "her_balcony_lean",
                "her_cafe_chin_rest",
                "him_railing_look_away",
            ],
            recommended_filter_id="saigon_dusk_400",
            delta_pitch_deg=-1.5,
            delta_roll_deg=0.5,
            delta_zoom_log2=0.0,
            anchor=AnchorBox(cx=0.5, cy=0.52, h=0.68),
            vietnamese_tip="Tựa nhẹ lan can và giữ máy cân bằng",
        )


def test_dhash_near_duplicate_hit_under_5ms_and_bucket_isolation() -> None:
    clock = FakeClock()
    vlm = ScriptedVlmClient()
    app = create_app(make_settings(), vlm_client=vlm, clock=clock)
    client = TestClient(app)
    schema = load_director_schema()

    img_a = make_synthetic_jpeg_bytes(seed=2, brightness_delta=0)
    img_b = make_synthetic_jpeg_bytes(seed=2, brightness_delta=6)
    dist = hamming_distance(compute_dhash(img_a), compute_dhash(img_b))
    assert dist <= 4

    # 1. Cold call -> primary VLM
    r1 = client.post(
        "/v1/director/analyze",
        json={
            "image_base64": encode_b64(img_a),
            "zoom_ratio": 1.3,
            "subject_count": 1,
            "preferred_category": "HER",
            "device_id": "dev-cache-1",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    jsonschema.validate(instance=d1, schema=schema)
    assert d1["source"] == "gemini-2.5-flash"
    assert d1["cache_hit"] is False
    assert d1["fallback_recommended"] is False
    assert d1["dhash_hex"] == format_dhash_hex(compute_dhash(img_a))
    assert len(vlm.calls) == 1

    # 2. Near-duplicate in same (HALF_BODY, HER) bucket -> cache hit < 5ms
    r2 = client.post(
        "/v1/director/analyze",
        json={
            "image_base64": encode_b64(img_b),
            "zoom_ratio": 1.3,
            "subject_count": 1,
            "preferred_category": "HER",
            "device_id": "dev-cache-1",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    jsonschema.validate(instance=d2, schema=schema)
    assert d2["source"] == "cache"
    assert d2["cache_hit"] is True
    assert d2["latency_ms"] < 5.0
    assert len(vlm.calls) == 1

    # 3. Zoom change -> PORTRAIT_CLOSEUP bucket -> MUST NOT hit HALF_BODY cache
    r3 = client.post(
        "/v1/director/analyze",
        json={
            "image_base64": encode_b64(img_a),
            "zoom_ratio": 2.1,
            "subject_count": 1,
            "preferred_category": "HER",
            "device_id": "dev-cache-1",
        },
    )
    assert r3.status_code == 200
    assert r3.json()["source"] == "gemini-2.5-flash"
    assert r3.json()["cache_hit"] is False
    assert len(vlm.calls) == 2

    # 4. Subject group change (HER -> DUO) -> MUST NOT hit HER cache
    r4 = client.post(
        "/v1/director/analyze",
        json={
            "image_base64": encode_b64(img_a),
            "zoom_ratio": 1.3,
            "subject_count": 2,
            "preferred_category": "DUO",
            "device_id": "dev-cache-1",
        },
    )
    assert r4.status_code == 200
    assert r4.json()["source"] == "gemini-2.5-flash"
    assert r4.json()["cache_hit"] is False
    assert len(vlm.calls) == 3

    # 5. bypass_cache=True skips cache even for exact same bucket
    r5 = client.post(
        "/v1/director/analyze",
        json={
            "image_base64": encode_b64(img_a),
            "zoom_ratio": 1.3,
            "subject_count": 1,
            "preferred_category": "HER",
            "device_id": "dev-cache-1",
            "bypass_cache": True,
        },
    )
    assert r5.status_code == 200
    assert r5.json()["source"] == "gemini-2.5-flash"
    assert r5.json()["cache_hit"] is False
    assert len(vlm.calls) == 4


def test_dhash_cache_ttl_expiration_and_lru_eviction() -> None:
    clock = FakeClock(initial=10.0)
    cache = DHashCache(ttl_s=300.0, max_entries=2, hamming_threshold=4, clock=clock)
    app = create_app(make_settings(), vlm_client=ScriptedVlmClient(), clock=clock)
    client = TestClient(app)
    sample = client.post(
        "/v1/director/analyze",
        json={"image_base64": encode_b64(make_synthetic_jpeg_bytes()), "device_id": "d0"},
    ).json()
    from app.models import DirectorAnalyzeResponse

    model = DirectorAnalyzeResponse.model_validate(sample)
    bucket = ("FULL_BODY", "HER")

    cache.put(0x0000000000000001, bucket, model)
    cache.put(0x000000000000FFFF, bucket, model)
    # Touch first key so second key becomes LRU
    assert cache.get(0x0000000000000001, bucket) is not None
    # Insert third key -> evicts 0x...FFFF
    cache.put(0xFFFF000000000000, bucket, model)
    assert cache.get(0x000000000000FFFF, bucket) is None
    assert cache.get(0x0000000000000001, bucket) is not None

    # Advance past TTL -> expires remaining entries
    clock.advance(301.0)
    assert cache.get(0x0000000000000001, bucket) is None


def test_rate_limiter_enforces_429_refills_and_bounds_keys() -> None:
    clock = FakeClock(initial=0.0)
    limiter = TokenBucketRateLimiter(burst=10.0, refill_per_sec=0.5, max_keys=3, clock=clock)

    for _ in range(10):
        allowed, retry = limiter.allow("dev-a")
        assert allowed is True
        assert retry == 0.0

    allowed, retry = limiter.allow("dev-a")
    assert allowed is False
    assert retry == 2.0

    clock.advance(2.0)
    allowed_after_refill, _ = limiter.allow("dev-a")
    assert allowed_after_refill is True

    # Verify bounded key eviction (max_keys=3)
    limiter.allow("dev-b")
    limiter.allow("dev-c")
    limiter.allow("dev-d")
    assert limiter.active_keys() == 3


def test_director_endpoint_returns_http_429_with_retry_after() -> None:
    clock = FakeClock(initial=0.0)
    app = create_app(
        make_settings(rate_limit_burst=2.0, rate_limit_refill_per_sec=0.5),
        clock=clock,
    )
    client = TestClient(app)
    payload = {"image_base64": encode_b64(make_synthetic_jpeg_bytes()), "device_id": "spam-phone"}

    assert client.post("/v1/director/analyze", json=payload).status_code == 200
    assert client.post("/v1/director/analyze", json=payload).status_code == 200
    blocked = client.post("/v1/director/analyze", json=payload)
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) >= 1

    clock.advance(2.5)
    assert client.post("/v1/director/analyze", json=payload).status_code == 200


def test_circuit_breaker_primary_to_secondary_to_fallback_and_half_open_recovery() -> None:
    clock = FakeClock(initial=0.0)
    vlm = ScriptedVlmClient(fail_models={"gemini-2.5-flash"})
    app = create_app(
        make_settings(cb_failure_threshold=3, cb_cooldown_s=30.0, rate_limit_burst=50.0),
        vlm_client=vlm,
        clock=clock,
    )
    client = TestClient(app)
    schema = load_director_schema()

    # 1..3: Primary returns 429 -> fails over to secondary (gemini-2.5-flash-lite)
    for idx in range(3):
        img = make_synthetic_jpeg_bytes(seed=idx + 1, top_rgb=(200 - idx * 20, 120, 80))
        resp = client.post(
            "/v1/director/analyze",
            json={"image_base64": encode_b64(img), "bypass_cache": True, "device_id": f"d-{idx}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        jsonschema.validate(instance=body, schema=schema)
        assert body["source"] == "gemini-2.5-flash-lite"
        assert body["fallback_recommended"] is False

    health = client.get("/health").json()
    assert health["circuit_breakers"]["gemini-2.5-flash"]["state"] == "OPEN"
    assert health["circuit_breakers"]["gemini-2.5-flash-lite"]["state"] == "CLOSED"

    # 4: While primary OPEN, primary is skipped completely
    calls_before = len(vlm.calls)
    resp4 = client.post(
        "/v1/director/analyze",
        json={"image_base64": encode_b64(make_synthetic_jpeg_bytes(seed=5)), "bypass_cache": True},
    )
    assert resp4.status_code == 200
    assert resp4.json()["source"] == "gemini-2.5-flash-lite"
    assert vlm.calls[calls_before:] == ["gemini-2.5-flash-lite"]

    # 5: Now fail secondary too -> trips secondary OPEN -> on_device_fallback
    vlm.fail_models.add("gemini-2.5-flash-lite")
    for idx in range(4):
        resp_fb = client.post(
            "/v1/director/analyze",
            json={
                "image_base64": encode_b64(make_synthetic_jpeg_bytes(seed=10 + idx)),
                "bypass_cache": True,
                "device_id": f"fb-{idx}",
            },
        )
        assert resp_fb.status_code == 200
        fb_body = resp_fb.json()
        jsonschema.validate(instance=fb_body, schema=schema)
        assert fb_body["source"] == "on_device_fallback"
        assert fb_body["fallback_recommended"] is True

    health_both_open = client.get("/health").json()
    assert health_both_open["circuit_breakers"]["gemini-2.5-flash-lite"]["state"] == "OPEN"

    # 6: Advance 30s cooldown and restore primary -> HALF_OPEN probe succeeds -> CLOSED
    clock.advance(31.0)
    vlm.fail_models.discard("gemini-2.5-flash")
    resp_recovered = client.post(
        "/v1/director/analyze",
        json={"image_base64": encode_b64(make_synthetic_jpeg_bytes(seed=20)), "bypass_cache": True},
    )
    assert resp_recovered.status_code == 200
    assert resp_recovered.json()["source"] == "gemini-2.5-flash"
    assert client.get("/health").json()["circuit_breakers"]["gemini-2.5-flash"]["state"] == "CLOSED"


def test_circuit_breaker_half_open_probe_failure_reopens() -> None:
    clock = FakeClock(initial=0.0)
    cb = CircuitBreaker("gemini-2.5-flash", failure_threshold=2, cooldown_s=30.0, clock=clock)
    assert cb.allow_request() is True
    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    clock.advance(30.0)
    assert cb.allow_request() is True
    assert cb.state == CircuitState.HALF_OPEN
    # Concurrent second request blocked while probe in flight
    assert cb.allow_request() is False

    cb.record_failure()
    assert cb.state == CircuitState.OPEN


def test_local_fallback_visual_cues_and_vietnamese_tip_constraints() -> None:
    app = create_app(make_settings(rate_limit_burst=50.0))
    client = TestClient(app)
    schema = load_director_schema()

    scenarios = [
        # Dark night city -> cinestill_800t
        (
            make_synthetic_jpeg_bytes(top_rgb=(15, 18, 30), bottom_rgb=(10, 12, 22)),
            0.9,
            1,
            "HER",
            0.0,
            0.0,
            "cinestill_800t",
        ),
        # Lush green foliage -> fuji_classic_jade
        (
            make_synthetic_jpeg_bytes(top_rgb=(45, 175, 55), bottom_rgb=(30, 130, 40)),
            1.0,
            1,
            "HER",
            7.0,
            0.0,
            "fuji_classic_jade",
        ),
        # Warm golden-magenta dusk -> saigon_dusk_400
        (
            make_synthetic_jpeg_bytes(top_rgb=(235, 120, 150), bottom_rgb=(180, 95, 70)),
            1.3,
            2,
            "DUO",
            0.0,
            6.0,
            "saigon_dusk_400",
        ),
    ]

    for img_bytes, zoom, count, cat, pitch, roll, expected_filter in scenarios:
        resp = client.post(
            "/v1/director/analyze",
            json={
                "image_base64": encode_b64(img_bytes),
                "zoom_ratio": zoom,
                "subject_count": count,
                "preferred_category": cat,
                "pitch_deg": pitch,
                "roll_deg": roll,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        jsonschema.validate(instance=body, schema=schema)
        assert body["source"] == "on_device_fallback"
        assert body["fallback_recommended"] is True
        assert body["recommended_filter_id"] == expected_filter
        assert len(set(body["top_pose_ids"])) == 3
        tip = body["camera_guidance"]["vietnamese_tip"]
        assert len(tip) <= 48
        assert not any(ch.isdigit() for ch in tip)


def test_director_rejects_invalid_base64_and_oversized_images() -> None:
    app = create_app(make_settings(max_image_bytes=256))
    client = TestClient(app)

    bad_b64 = client.post(
        "/v1/director/analyze",
        json={"image_base64": "not-valid-base64!!!"},
    )
    assert bad_b64.status_code == 400

    oversized = client.post(
        "/v1/director/analyze",
        json={"image_base64": encode_b64(make_synthetic_jpeg_bytes(width=256, height=256))},
    )
    assert oversized.status_code == 413


def test_director_timeout_triggers_failover_to_secondary() -> None:
    class TimeoutPrimaryClient(VlmModelClient):
        async def analyze(self, *, model_name: str, **kwargs) -> VlmSuggestion:
            if model_name == "gemini-2.5-flash":
                raise VlmTransientError("Timed out", status_code=504)
            return VlmSuggestion(
                scene_id="cafe_table",
                shot_scale="HALF_BODY",
                top_pose_ids=["her_cafe_chin_rest", "him_cafe_lean_forward", "crew_table_toast"],
                recommended_filter_id="portra_velvet",
                delta_pitch_deg=0.0,
                delta_roll_deg=0.0,
                delta_zoom_log2=0.0,
                anchor=AnchorBox(cx=0.5, cy=0.52, h=0.66),
                vietnamese_tip="Giữ máy ổn định và bấm chụp ngay",
            )

    app = create_app(make_settings(), vlm_client=TimeoutPrimaryClient())
    client = TestClient(app)
    resp = client.post(
        "/v1/director/analyze",
        json={"image_base64": encode_b64(make_synthetic_jpeg_bytes()), "zoom_ratio": 1.3},
    )
    assert resp.status_code == 200
    assert resp.json()["source"] == "gemini-2.5-flash-lite"


def test_rate_limiter_uses_x_device_id_header_isolation() -> None:
    clock = FakeClock()
    app = create_app(make_settings(rate_limit_burst=1.0), clock=clock)
    client = TestClient(app)
    body = {"image_base64": encode_b64(make_synthetic_jpeg_bytes())}

    r1 = client.post("/v1/director/analyze", json=body, headers={"X-Device-Id": "phone-1"})
    r2 = client.post("/v1/director/analyze", json=body, headers={"X-Device-Id": "phone-1"})
    r3 = client.post("/v1/director/analyze", json=body, headers={"X-Device-Id": "phone-2"})
    assert r1.status_code == 200
    assert r2.status_code == 429
    assert r3.status_code == 200

