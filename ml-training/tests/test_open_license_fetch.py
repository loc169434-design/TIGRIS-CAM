"""Unit tests for Step 06 open-license media fetcher (mocked HTTP, zero live network calls)."""

from __future__ import annotations

import csv
import importlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image

from data_synth.core import load_taxonomy

mod06 = importlib.import_module("data_synth.06_fetch_open_license_media")


def _encode_textured_jpeg(seed: int, width: int = 320, height: int = 400) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(50, 210, size=(height, width, 3), dtype=np.uint8)
    # Add colorful bands so saturation and std thresholds pass cleanly.
    arr[40:140, :, 0] = 210
    arr[160:260, :, 1] = 185
    arr[280:360, :, 2] = 195
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, content: bytes = b"") -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.content = content
        self.headers: dict[str, str] = {}

    def json(self) -> Any:
        return self._json_data


class _NoOpLimiter:
    def wait(self) -> None:
        return None


class _FakePoseFilter:
    def __init__(self, pass_flag: bool = True) -> None:
        self._pass_flag = pass_flag

    def inspect(self, image_bgr: np.ndarray) -> dict[str, Any]:
        h, w = image_bgr.shape[:2]
        return {
            "passed": self._pass_flag,
            "bboxes_xyxy": [[0.25 * w, 0.15 * h, 0.75 * w, 0.80 * h]] if self._pass_flag else [],
            "max_height_ratio": 0.65 if self._pass_flag else 0.0,
            "reason": "ok" if self._pass_flag else "no_pose",
        }


def test_filter_openverse_item_license_and_mature_checks() -> None:
    allowed = mod06.parse_allowed_licenses("cc0,pdm,by,by-sa")

    # Non-commercial license (`by-nc`) must be rejected.
    nc_item = {
        "id": "nc_1",
        "title": "Saigon coffee portrait",
        "license": "by-nc",
        "mature": False,
        "thumbnail": "https://example.com/nc.jpg",
        "tags": [{"name": "cafe"}],
    }
    assert mod06.filter_openverse_item(nc_item, allowed) is None

    # Mature item must be rejected.
    mature_item = {
        "id": "mat_1",
        "title": "Portrait",
        "license": "by",
        "mature": True,
        "thumbnail": "https://example.com/mat.jpg",
    }
    assert mod06.filter_openverse_item(mature_item, allowed) is None

    # Valid CC-BY item passes.
    ok_item = {
        "id": "ok_1",
        "title": "Woman at Saigon cafe",
        "creator": "Minh",
        "license": "BY",
        "license_version": "4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "foreign_landing_url": "https://example.com/photo/ok_1",
        "mature": False,
        "thumbnail": "https://example.com/ok_1.jpg",
        "tags": [{"name": "saigon"}, {"name": "portrait"}],
    }
    parsed = mod06.filter_openverse_item(ok_item, allowed)
    assert parsed is not None
    assert parsed["id"] == "ok_1"
    assert parsed["license"] == "by"


def test_filter_person_bboxes_by_height_and_landmark_visibility() -> None:
    # Too small (height ratio = 0.20 < 0.30)
    small = mod06.filter_person_bboxes_by_height([[20, 100, 100, 180]], image_height=400)
    assert small["passed"] is False
    assert small["reason"] == "person_too_small"

    # Close-up selfie too large (height ratio = 0.95 > 0.90)
    huge = mod06.filter_person_bboxes_by_height([[10, 5, 290, 385]], image_height=400)
    assert huge["passed"] is False
    assert huge["reason"] == "closeup_selfie_too_large"

    # Ideal person scale (height ratio = 0.65 in [0.30, 0.90])
    good = mod06.filter_person_bboxes_by_height([[50, 40, 200, 300]], image_height=400)
    assert good["passed"] is True
    assert good["reason"] == "ok"

    # Landmark visibility check: missing hips must fail.
    no_hips = [SimpleNamespace(x=0.5, y=0.2, visibility=0.95) for _ in range(33)]
    for idx in (23, 24):
        no_hips[idx] = SimpleNamespace(x=0.5, y=0.8, visibility=0.05)
    res_no_hips = mod06.evaluate_pose_landmarks_for_curation([no_hips], image_width=320, image_height=400)
    assert res_no_hips["passed"] is False
    assert res_no_hips["reason"] == "missing_shoulders_or_hips"

    # Landmark visibility check: shoulders + hips present within [0.30, 0.90] passes.
    valid_lm = [SimpleNamespace(x=0.5, y=0.5, visibility=0.1) for _ in range(33)]
    valid_lm[0] = SimpleNamespace(x=0.50, y=0.25, visibility=0.95)
    valid_lm[11] = SimpleNamespace(x=0.40, y=0.35, visibility=0.95)
    valid_lm[12] = SimpleNamespace(x=0.60, y=0.35, visibility=0.95)
    valid_lm[23] = SimpleNamespace(x=0.43, y=0.62, visibility=0.95)
    valid_lm[24] = SimpleNamespace(x=0.57, y=0.62, visibility=0.95)
    res_valid = mod06.evaluate_pose_landmarks_for_curation([valid_lm], image_width=320, image_height=400)
    assert res_valid["passed"] is True


def test_openverse_fetch_dedup_attribution_and_csv(tmp_path: Path, monkeypatch: Any) -> None:
    taxonomy = load_taxonomy()
    img_a = _encode_textured_jpeg(101)
    img_b = _encode_textured_jpeg(202)

    api_payload = {
        "page_count": 1,
        "results": [
            {
                "id": "dup_1",
                "title": "Cafe portrait 1",
                "creator": "An",
                "license": "by",
                "license_version": "4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "foreign_landing_url": "https://example.com/1",
                "mature": False,
                "thumbnail": "https://img.example/a.jpg",
                "tags": [{"name": "cafe"}],
            },
            {
                "id": "dup_2_same_bytes",
                "title": "Cafe portrait duplicate bytes",
                "creator": "An",
                "license": "by",
                "license_version": "4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "foreign_landing_url": "https://example.com/2",
                "mature": False,
                "thumbnail": "https://img.example/a_copy.jpg",
                "tags": [{"name": "cafe"}],
            },
            {
                "id": "rejected_nc",
                "title": "Non-commercial photo",
                "creator": "Binh",
                "license": "by-nc-sa",
                "mature": False,
                "thumbnail": "https://img.example/b.jpg",
                "tags": [{"name": "cafe"}],
            },
            {
                "id": "unique_3",
                "title": "Cafe portrait 2",
                "creator": "Chi",
                "license": "cc0",
                "license_version": "1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "foreign_landing_url": "https://example.com/3",
                "mature": False,
                "thumbnail": "https://img.example/b.jpg",
                "tags": [{"name": "saigon"}],
            },
        ],
    }

    def _fake_request(session: Any, url: str, params: Any = None, **kwargs: Any) -> _FakeResponse:
        if "api.openverse.org" in url:
            return _FakeResponse(200, json_data=api_payload)
        if url.endswith("b.jpg"):
            return _FakeResponse(200, content=img_b)
        return _FakeResponse(200, content=img_a)

    monkeypatch.setattr(mod06, "_request_with_backoff", _fake_request)
    monkeypatch.setattr(
        mod06,
        "PEOPLE_SCENE_QUERIES",
        {sc: ("cafe query",) if sc == "cafe_table" else () for sc in taxonomy.scene_classes},
    )

    out_dir = tmp_path / "open_media"
    records, counts = mod06.fetch_openverse_people_photos(
        out_dir=out_dir,
        taxonomy=taxonomy,
        pose_filter=_FakePoseFilter(pass_flag=True),
        per_scene_target=5,
        max_openverse_searches=5,
        session=object(),
        rate_limiter=_NoOpLimiter(),
    )

    # `dup_2_same_bytes` deduplicated by sha1/dhash; `rejected_nc` rejected by license -> 2 saved.
    assert counts["cafe_table"] == 2
    assert len(records) == 2
    assert (out_dir / "photos" / "cafe_table" / "ov_dup_1.jpg").is_file()
    assert (out_dir / "photos" / "cafe_table" / "ov_unique_3.jpg").is_file()

    csv_path = tmp_path / "artifacts" / "open_media_attribution.csv"
    jsonl_path, written_csv = mod06.write_attribution_outputs(out_dir, records, csv_path)
    assert jsonl_path.is_file() and written_csv.is_file()

    with written_csv.open("r", encoding="utf-8", newline="") as cf:
        rows = list(csv.DictReader(cf))
    assert len(rows) == 2
    assert {r["license"] for r in rows} == {"by", "cc0"}

    sheet = mod06.render_open_media_contact_sheet(
        out_dir=out_dir,
        taxonomy=taxonomy,
        output_path=tmp_path / "artifacts" / "open_media_contact_sheet.jpg",
    )
    assert sheet.is_file() and cv2.imread(str(sheet)) is not None


def test_verify_youtube_info_license_deletes_non_cc(tmp_path: Path) -> None:
    vdir = tmp_path / "videos" / "_auto"
    vdir.mkdir(parents=True, exist_ok=True)

    # Non-CC video must be deleted.
    bad_vid = vdir / "yt_bad123.mp4"
    bad_info = vdir / "yt_bad123.info.json"
    bad_vid.write_bytes(b"fake_mp4")
    bad_info.write_text(json.dumps({"id": "bad123", "license": "Standard YouTube License"}), encoding="utf-8")
    assert mod06.verify_youtube_info_license(bad_info) is None
    assert not bad_vid.exists() and not bad_info.exists()

    # CC video must be kept and produce attribution dict.
    good_vid = vdir / "yt_good456.mp4"
    good_info = vdir / "yt_good456.info.json"
    good_vid.write_bytes(b"fake_mp4_cc")
    good_info.write_text(
        json.dumps(
            {
                "id": "good456",
                "title": "Posing Tutorial",
                "uploader": "PhotoSchool",
                "license": "Creative Commons Attribution license (reuse allowed)",
                "webpage_url": "https://www.youtube.com/watch?v=good456",
            }
        ),
        encoding="utf-8",
    )
    attr = mod06.verify_youtube_info_license(good_info)
    assert attr is not None
    assert attr["source"] == "youtube"
    assert attr["id"] == "good456"
    assert good_vid.exists()


def test_expanded_queries_and_ytdlp_format_and_resilience(tmp_path: Path, monkeypatch: Any) -> None:
    taxonomy = load_taxonomy()
    assert set(mod06.PEOPLE_SCENE_QUERIES.keys()) == set(taxonomy.scene_classes)
    for sc, queries in mod06.PEOPLE_SCENE_QUERIES.items():
        assert len(queries) >= 10, f"Scene {sc} should have >= 10 queries"

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_cmds.append(cmd)
        # First query exits 1 (e.g. one missing format item), should still continue to remaining queries.
        rc = 1 if len(seen_cmds) == 1 else 101
        return SimpleNamespace(returncode=rc, stdout="", stderr="")

    monkeypatch.setattr(mod06.subprocess, "run", _fake_run)
    monkeypatch.setattr(mod06, "YOUTUBE_CC_QUERIES", ("q1", "q2"))

    attrs, status = mod06.fetch_youtube_cc_videos(tmp_path, max_per_query=2, max_duration=300)
    assert attrs == []
    assert status["bot_blocked"] is False
    assert len(seen_cmds) == 2
    for cmd in seen_cmds:
        f_idx = cmd.index("-f")
        assert cmd[f_idx + 1] == "bv*[height<=720][ext=mp4]/b[height<=720]/bv*/b"

