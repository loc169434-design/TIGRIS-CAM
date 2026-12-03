"""Tests for OTA `.tflite` Model Vault (`/v1/models/director`) metadata, SHA-256, and ETag."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_vault import ModelVault
from tests.conftest import make_settings


def _make_fake_tfl3_bytes(payload: bytes = b"tigris_fp16_weights_v2") -> bytes:
    return b"\x1c\x00\x00\x00TFL3" + payload


def _write_model_bundle(
    target_dir: Path,
    *,
    version: int = 2,
    tflite_bytes: bytes | None = None,
    override_sha256: str | None = None,
) -> tuple[bytes, str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    raw = tflite_bytes if tflite_bytes is not None else _make_fake_tfl3_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest().lower()
    (target_dir / "tigris_director_fp16.tflite").write_bytes(raw)
    meta = {
        "id": "tigris_director_fp16",
        "model_name": "TigrisDirectorNet",
        "version": version,
        "sha256": override_sha256 if override_sha256 is not None else actual_sha,
        "model_file": "tigris_director_fp16.tflite",
    }
    (target_dir / "tigris_director_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return raw, actual_sha


def test_director_model_ota_metadata_and_binary_stream_with_etag_and_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model_out"
    expected_bytes, expected_sha = _write_model_bundle(model_dir, version=2)
    monkeypatch.setenv("TIGRIS_MODEL_DIR", str(model_dir))

    app = create_app(make_settings())
    client = TestClient(app)

    meta_resp = client.get("/v1/models/director")
    assert meta_resp.status_code == 200
    body = meta_resp.json()
    assert body == {
        "id": "tigris_director_fp16",
        "version": 2,
        "sha256": expected_sha,
        "model_file": "tigris_director_fp16.tflite",
        "model_url": "models/director/tigris_director_fp16.tflite",
        "size_bytes": len(expected_bytes),
    }

    bin_resp = client.get("/v1/models/director/tigris_director_fp16.tflite")
    assert bin_resp.status_code == 200
    assert bin_resp.headers["content-type"] == "application/octet-stream"
    assert bin_resp.headers["etag"] == f'"{expected_sha}"'
    assert bin_resp.headers["x-content-sha256"] == expected_sha
    assert bin_resp.content == expected_bytes
    assert bin_resp.content[4:8] == b"TFL3"
    assert hashlib.sha256(bin_resp.content).hexdigest().lower() == expected_sha

    # Conditional If-None-Match returns 304 Not Modified without re-transferring payload.
    not_modified = client.get(
        "/v1/models/director/tigris_director_fp16.tflite",
        headers={"If-None-Match": f'"{expected_sha}"'},
    )
    assert not_modified.status_code == 304
    assert not_modified.headers["etag"] == f'"{expected_sha}"'


def test_director_model_ota_graceful_404_when_absent_in_minimal_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_dir = tmp_path / "absent_models"
    monkeypatch.setenv("TIGRIS_MODEL_DIR", str(empty_dir))

    app = create_app(make_settings())
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/v1/models/director").status_code == 404
    assert client.get("/v1/models/director/tigris_director_fp16.tflite").status_code == 404


def test_model_vault_rejects_corrupt_header_or_sha256_mismatch(tmp_path: Path) -> None:
    bad_header_dir = tmp_path / "bad_header"
    _write_model_bundle(bad_header_dir, tflite_bytes=b"NOT_TFLITE_BYTES")
    with pytest.raises(ValueError, match="TFL3"):
        ModelVault(bad_header_dir)

    bad_sha_dir = tmp_path / "bad_sha"
    _write_model_bundle(bad_sha_dir, override_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ModelVault(bad_sha_dir)


def test_exported_repo_director_model_bundle_serves_real_fp16_tflite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TIGRIS_MODEL_DIR", raising=False)
    app = create_app(make_settings())
    client = TestClient(app)

    meta_resp = client.get("/v1/models/director")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["id"] == "tigris_director_fp16"
    assert meta["version"] >= 1
    assert meta["size_bytes"] > 1_000_000

    dl_resp = client.get("/v1/models/director/tigris_director_fp16.tflite")
    assert dl_resp.status_code == 200
    assert dl_resp.content[4:8] == b"TFL3"
    assert len(dl_resp.content) == meta["size_bytes"]
    assert hashlib.sha256(dl_resp.content).hexdigest().lower() == meta["sha256"]
