"""Automated backend evaluation suite: 24 scenes, dHash cache, 429 storm failover, JSON Schema."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import jsonschema
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.models import AnchorBox
from app.vlm_gateway import VlmSuggestion, VlmTransientError


@dataclass(frozen=True)
class SyntheticSceneSpec:
    scene_id: str
    top_rgb: tuple[int, int, int]
    bottom_rgb: tuple[int, int, int]
    zoom_ratio: float
    pitch_deg: float
    roll_deg: float
    subject_count: int
    preferred_category: str
    expected_filter: str
    seed: int


def _build_24_scenes() -> list[SyntheticSceneSpec]:
    base_scenes = [
        ("cafe_table", (165, 130, 105), (90, 68, 52), 1.3, 3.0, 0.5, 1, "HER", "portra_velvet"),
        (
            "stairs_steps",
            (195, 185, 175),
            (85, 82, 78),
            0.9,
            10.0,
            -1.0,
            1,
            "HIM",
            "tiger_gold_200",
        ),
        (
            "ledge_bench",
            (180, 175, 165),
            (110, 105, 95),
            0.9,
            -4.0,
            1.0,
            1,
            "HER",
            "tiger_gold_200",
        ),
        (
            "railing_balcony",
            (235, 125, 150),
            (140, 90, 95),
            1.4,
            2.0,
            0.0,
            1,
            "HER",
            "saigon_dusk_400",
        ),
        (
            "street_walkway",
            (230, 145, 95),
            (110, 95, 85),
            0.85,
            -2.0,
            0.5,
            1,
            "HIM",
            "saigon_dusk_400",
        ),
        ("wall_facade", (220, 220, 218), (60, 60, 62), 1.0, 1.0, -0.5, 1, "HER", "obsidian_noir"),
        (
            "park_foliage",
            (50, 175, 60),
            (32, 125, 42),
            0.95,
            0.0,
            0.0,
            2,
            "DUO",
            "fuji_classic_jade",
        ),
        (
            "waterfront_beach",
            (95, 165, 225),
            (85, 125, 175),
            0.8,
            0.0,
            1.5,
            2,
            "DUO",
            "tiger_gold_200",
        ),
        (
            "indoor_window",
            (145, 125, 110),
            (70, 58, 52),
            1.9,
            1.5,
            0.0,
            1,
            "HER",
            "portra_velvet",
        ),
        (
            "corridor_arch",
            (185, 175, 165),
            (95, 88, 82),
            1.0,
            2.0,
            -0.5,
            1,
            "HIM",
            "tiger_gold_200",
        ),
        ("night_city", (18, 22, 38), (10, 12, 24), 0.9, -1.0, 0.0, 1, "HER", "cinestill_800t"),
        (
            "open_plaza",
            (200, 198, 192),
            (130, 128, 122),
            0.75,
            0.5,
            0.0,
            3,
            "CREW",
            "tiger_gold_200",
        ),
    ]
    scenes: list[SyntheticSceneSpec] = []
    for variant in range(2):
        for idx, (sc, top, bot, zoom, pitch, roll, cnt, cat, flt) in enumerate(base_scenes):
            scenes.append(
                SyntheticSceneSpec(
                    scene_id=sc,
                    top_rgb=top,
                    bottom_rgb=bot,
                    zoom_ratio=zoom if variant == 0 else min(2.4, zoom + 0.15),
                    pitch_deg=pitch + (variant * 1.5),
                    roll_deg=roll,
                    subject_count=cnt,
                    preferred_category=cat,
                    expected_filter=flt,
                    seed=variant * 100 + idx * 7 + 1,
                )
            )
    assert len(scenes) == 24
    return scenes


def _render_scene_jpeg(spec: SyntheticSceneSpec, *, brightness_delta: int = 0) -> str:
    width, height = 160, 120
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    top = np.array(spec.top_rgb, dtype=np.float32)
    bot = np.array(spec.bottom_rgb, dtype=np.float32)
    grad = top * (1.0 - y[..., None]) + bot * y[..., None]
    wave = 24.0 * np.sin(x * (3.0 + (spec.seed % 11) * 0.41) + y * (1.5 + (spec.seed % 5) * 0.3))
    arr = np.clip(grad + wave[..., None] + float(brightness_delta), 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class EvalHealthyVlmClient:
    """Deterministic healthy mock VLM simulating live Gemini responses."""

    def __init__(self, scenes_by_seed: list[SyntheticSceneSpec]) -> None:
        self._idx = 0
        self._scenes = scenes_by_seed

    async def analyze(self, **kwargs) -> VlmSuggestion:
        spec = self._scenes[self._idx % len(self._scenes)]
        self._idx += 1
        return VlmSuggestion(
            scene_id=spec.scene_id,
            shot_scale="FULL_BODY",
            top_pose_ids=["her_standing_hip", "him_hands_pocket", "duo_holding_hands"],
            recommended_filter_id=spec.expected_filter,
            delta_pitch_deg=-spec.pitch_deg * 0.5,
            delta_roll_deg=-spec.roll_deg,
            delta_zoom_log2=0.0,
            anchor=AnchorBox(cx=0.5, cy=0.53, h=0.7),
            vietnamese_tip="Giữ máy ổn định và bấm chụp ngay",
        )


class EvalStorm429VlmClient:
    """Mock VLM throwing HTTP 429 on every upstream model invocation."""

    async def analyze(self, *, model_name: str, **kwargs) -> VlmSuggestion:
        raise VlmTransientError(f"HTTP 429 storm on {model_name}", status_code=429)


def run_eval_suite() -> dict:
    backend_dir = Path(__file__).resolve().parents[1]
    repo_root = backend_dir.parent
    spec_dir = repo_root / "shared-spec"
    schema = json.loads(
        (spec_dir / "schemas" / "director_analyze_response.schema.json").read_text(encoding="utf-8")
    )

    scenes = _build_24_scenes()
    base_settings = Settings(
        spec_dir=spec_dir,
        gemini_api_key=None,
        primary_model="gemini-2.5-flash",
        secondary_model="gemini-2.5-flash-lite",
        vlm_timeout_s=2.0,
        rate_limit_burst=200.0,
        rate_limit_refill_per_sec=100.0,
        rate_limit_max_keys=2048,
        cache_ttl_s=300.0,
        cache_max_entries=512,
        cache_hamming_threshold=4,
        cb_failure_threshold=3,
        cb_cooldown_s=30.0,
        max_image_bytes=4 * 1024 * 1024,
    )

    schema_checks = 0
    schema_passes = 0

    def _validate(payload: dict) -> None:
        nonlocal schema_checks, schema_passes
        schema_checks += 1
        jsonschema.validate(instance=payload, schema=schema)
        schema_passes += 1

    # 1. Cold pass across 24 scenes with healthy VLM + near-duplicate cache perturbation
    healthy_app = create_app(base_settings, vlm_client=EvalHealthyVlmClient(scenes))
    healthy_client = TestClient(healthy_app)

    cold_sources: list[str] = []
    for idx, scene in enumerate(scenes):
        resp = healthy_client.post(
            "/v1/director/analyze",
            json={
                "image_base64": _render_scene_jpeg(scene, brightness_delta=0),
                "zoom_ratio": scene.zoom_ratio,
                "pitch_deg": scene.pitch_deg,
                "roll_deg": scene.roll_deg,
                "subject_count": scene.subject_count,
                "preferred_category": scene.preferred_category,
                "device_id": f"eval-cold-{idx}",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        _validate(body)
        cold_sources.append(body["source"])

    near_dup_hits = 0
    cache_hit_latencies_ms: list[float] = []
    for idx, scene in enumerate(scenes):
        resp = healthy_client.post(
            "/v1/director/analyze",
            json={
                "image_base64": _render_scene_jpeg(scene, brightness_delta=5),
                "zoom_ratio": scene.zoom_ratio,
                "pitch_deg": scene.pitch_deg,
                "roll_deg": scene.roll_deg,
                "subject_count": scene.subject_count,
                "preferred_category": scene.preferred_category,
                "device_id": f"eval-dup-{idx}",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        _validate(body)
        if body["cache_hit"] and body["source"] == "cache":
            near_dup_hits += 1
            cache_hit_latencies_ms.append(float(body["latency_ms"]))

    near_dup_cache_hit_rate = near_dup_hits / len(scenes)
    cache_hit_p95_ms = (
        float(np.percentile(cache_hit_latencies_ms, 95)) if cache_hit_latencies_ms else 999.0
    )

    # 2. HTTP 429 storm failover + on_device_fallback verification
    storm_app = create_app(base_settings, vlm_client=EvalStorm429VlmClient())
    storm_client = TestClient(storm_app)
    failover_5xx_count = 0
    fallback_count = 0

    for idx, scene in enumerate(scenes[:15]):
        resp = storm_client.post(
            "/v1/director/analyze",
            json={
                "image_base64": _render_scene_jpeg(scene, brightness_delta=0),
                "zoom_ratio": scene.zoom_ratio,
                "pitch_deg": scene.pitch_deg,
                "roll_deg": scene.roll_deg,
                "subject_count": scene.subject_count,
                "preferred_category": scene.preferred_category,
                "device_id": f"eval-storm-{idx}",
                "bypass_cache": True,
            },
        )
        if resp.status_code >= 500:
            failover_5xx_count += 1
            continue
        assert resp.status_code == 200
        body = resp.json()
        _validate(body)
        if body["source"] == "on_device_fallback" and body["fallback_recommended"]:
            fallback_count += 1

    storm_health = storm_client.get("/health").json()
    schema_pass_rate = schema_passes / schema_checks if schema_checks else 0.0

    report = {
        "total_synthetic_scenes": len(scenes),
        "schema_checks": schema_checks,
        "schema_passes": schema_passes,
        "schema_pass_rate": round(schema_pass_rate, 4),
        "near_dup_cache_hits": near_dup_hits,
        "near_dup_cache_hit_rate": round(near_dup_cache_hit_rate, 4),
        "cache_hit_p95_ms": round(cache_hit_p95_ms, 3),
        "storm_requests": 15,
        "storm_fallback_responses": fallback_count,
        "failover_5xx_count": failover_5xx_count,
        "storm_circuit_breakers": storm_health["circuit_breakers"],
        "vault_pack_count": storm_health["vault_pack_count"],
    }

    out_dir = backend_dir / "evals" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    assert schema_pass_rate == 1.0, f"Expected schema_pass_rate == 1.0, got {schema_pass_rate}"
    assert near_dup_cache_hit_rate >= 0.90, (
        f"Expected near_dup_cache_hit_rate >= 0.90, got {near_dup_cache_hit_rate}"
    )
    assert cache_hit_p95_ms < 5.0, f"Expected cache_hit_p95_ms < 5.0, got {cache_hit_p95_ms}"
    assert failover_5xx_count == 0, f"Expected failover_5xx_count == 0, got {failover_5xx_count}"

    return report


def main() -> None:
    report = run_eval_suite()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
