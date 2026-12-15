"""Additional unit tests covering taxonomy ranking, config, and VLM suggestion normalization."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models import AnchorBox
from app.taxonomy import TaxonomyRegistry
from app.vlm_gateway import VlmSuggestion, _sanitize_vietnamese_tip
from tests.conftest import SPEC_DIR, encode_b64, make_settings, make_synthetic_jpeg_bytes


def test_taxonomy_ranking_prefers_matching_group_and_shot_scale() -> None:
    reg = TaxonomyRegistry(SPEC_DIR / "poses" / "taxonomy_v1.json")
    assert len(reg.scene_classes) == 22
    assert len(reg.poses) == 100

    duo_half = reg.rank_poses(
        scene_id="railing_balcony",
        shot_scale="HALF_BODY",
        subject_group="DUO",
    )
    assert len(duo_half) == 3
    assert len(set(duo_half)) == 3
    assert duo_half[0] == "duo_halfbody_embrace"

    crew_full = reg.rank_poses(
        scene_id="open_plaza",
        shot_scale="FULL_BODY",
        subject_group="CREW",
    )
    assert crew_full[0] == "crew_three_standing"


def test_sanitize_vietnamese_tip_removes_digits_and_truncates() -> None:
    tip = _sanitize_vietnamese_tip("Hạ máy 12° xuống và giữ góc 45% thật ổn định để chụp")
    assert len(tip) <= 48
    assert not any(ch.isdigit() for ch in tip)
    assert "°" not in tip and "%" not in tip


def test_vlm_normalization_clamps_invalid_fields_to_schema() -> None:
    class DirtyVlmClient:
        async def analyze(self, **kwargs) -> VlmSuggestion:
            return VlmSuggestion(
                scene_id="unknown_scene",
                shot_scale="FULL_BODY",
                top_pose_ids=["invalid_pose", "her_standing_hip", "her_standing_hip"],
                recommended_filter_id="does_not_exist",
                delta_pitch_deg=90.0,
                delta_roll_deg=-90.0,
                delta_zoom_log2=5.0,
                anchor=AnchorBox(cx=0.5, cy=0.5, h=0.7),
                vietnamese_tip="Nâng máy lên 15° chút nữa nhé",
            )

    app = create_app(make_settings(), vlm_client=DirtyVlmClient())
    client = TestClient(app)
    resp = client.post(
        "/v1/director/analyze",
        json={"image_base64": encode_b64(make_synthetic_jpeg_bytes())},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["scene_id"] == "street_walkway"
    assert body["recommended_filter_id"] == "original"
    assert len(set(body["top_pose_ids"])) == 3
    assert body["camera_guidance"]["delta_pitch_deg"] == 45.0
    assert body["camera_guidance"]["delta_roll_deg"] == -45.0
    assert body["camera_guidance"]["delta_zoom_log2"] == 2.0
    assert not any(ch.isdigit() for ch in body["camera_guidance"]["vietnamese_tip"])


def test_settings_from_env_resolves_spec_dir(monkeypatch) -> None:
    monkeypatch.setenv("TIGRIS_SPEC_DIR", str(SPEC_DIR))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = Settings.from_env()
    assert cfg.spec_dir == SPEC_DIR.resolve()
    assert cfg.gemini_api_key is None
    assert (cfg.spec_dir / "poses" / "taxonomy_v1.json").is_file()


def test_data_uri_base64_prefix_is_accepted() -> None:
    app = create_app(make_settings())
    client = TestClient(app)
    b64 = encode_b64(make_synthetic_jpeg_bytes())
    resp = client.post(
        "/v1/director/analyze",
        json={"image_base64": f"data:image/jpeg;base64,{b64}"},
    )
    assert resp.status_code == 200
    assert json.loads(resp.text)["source"] == "on_device_fallback"
