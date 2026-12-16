"""Tests for /health and OTA Filter Vault endpoints + SHA-256 + .tigrpack ZIP integrity."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.filter_vault import FilterVault, InvalidPackIdError
from app.main import create_app
from tests.conftest import REPO_ROOT, load_tigrpack_schema, make_settings


def test_health_endpoint_reports_taxonomy_and_vault_counts() -> None:
    app = create_app(make_settings())
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == "1.0.0"
    assert body["taxonomy"] == {"scenes": 22, "poses": 104, "filters": 6}
    assert body["vault_pack_count"] == 6
    assert body["vlm_mode"] == "on_device_fallback"
    assert "cache" in body
    assert "circuit_breakers" in body


def test_filter_catalog_endpoints_match_android_contract() -> None:
    app = create_app(make_settings())
    client = TestClient(app)

    r1 = client.get("/v1/filters")
    r2 = client.get("/v1/filters/catalog")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json() == r2.json()

    packs = r1.json()["packs"]
    assert len(packs) == 6
    pack_ids = {p["id"] for p in packs}
    assert "saigon_dusk_400" in pack_ids
    assert {
        "tiger_gold_200",
        "obsidian_noir",
        "portra_velvet",
        "cinestill_800t",
        "fuji_classic_jade",
    }.issubset(pack_ids)

    saigon = next(p for p in packs if p["id"] == "saigon_dusk_400")
    assert saigon["display_name"] == "Saigon Dusk 400"
    assert saigon["version"] == 1
    assert saigon["lut_file"] == "lut_hald8.png"
    assert saigon["lut_url"] == "filters/saigon_dusk_400/lut_hald8.png"
    assert saigon["preview_file"] == "preview.webp"
    assert saigon["scene_tags"] == ["sunset", "golden_hour", "street", "rooftop", "urban"]
    assert saigon["default_params"] == {
        "lut_intensity": 0.88,
        "skin_protect": 0.8,
        "halation": 0.38,
        "grain": 0.26,
        "vignette": 0.28,
    }


def test_saigon_dusk_is_ota_only_not_bundled_in_android_assets() -> None:
    bundled_dir = REPO_ROOT / "app" / "src" / "main" / "assets" / "filters" / "saigon_dusk_400"
    assert not bundled_dir.exists()


def test_saigon_dusk_manifest_lut_preview_and_sha256_integrity() -> None:
    app = create_app(make_settings())
    client = TestClient(app)
    schema = load_tigrpack_schema()

    manifest_resp = client.get("/v1/filters/saigon_dusk_400/manifest.json")
    assert manifest_resp.status_code == 200
    manifest = manifest_resp.json()
    jsonschema.validate(instance=manifest, schema=schema)

    lut_resp = client.get("/v1/filters/saigon_dusk_400/lut_hald8.png")
    assert lut_resp.status_code == 200
    assert lut_resp.headers["content-type"] == "image/png"
    expected_sha = manifest["sha256"]
    assert lut_resp.headers["x-content-sha256"] == expected_sha
    assert lut_resp.headers["etag"] == f'"{expected_sha}"'
    assert hashlib.sha256(lut_resp.content).hexdigest().lower() == expected_sha

    with Image.open(io.BytesIO(lut_resp.content)) as img:
        assert img.size == (512, 512)
        assert img.mode == "RGBA"

    preview_resp = client.get("/v1/filters/saigon_dusk_400/preview.webp")
    assert preview_resp.status_code == 200
    assert preview_resp.headers["content-type"] == "image/webp"
    with Image.open(io.BytesIO(preview_resp.content)) as prev:
        assert prev.size == (320, 240)


def test_tigrpack_zip_archive_is_deterministic_and_valid() -> None:
    app = create_app(make_settings())
    client = TestClient(app)

    resp1 = client.get("/v1/filters/saigon_dusk_400/pack")
    resp2 = client.get("/v1/filters/saigon_dusk_400/pack")
    assert resp1.status_code == 200
    assert resp1.headers["content-type"] == "application/vnd.tigriscam.pack+zip"
    assert resp1.content == resp2.content

    with zipfile.ZipFile(io.BytesIO(resp1.content), "r") as zf:
        names = set(zf.namelist())
        assert names == {"manifest.json", "lut_hald8.png", "preview.webp"}
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        lut_sha = hashlib.sha256(zf.read("lut_hald8.png")).hexdigest().lower()
        assert lut_sha == manifest["sha256"]


def test_filter_pack_rejects_invalid_ids_and_returns_404_on_unknown() -> None:
    app = create_app(make_settings())
    client = TestClient(app)

    # Path normalization / encoded slashes fail routing with 404 or validation with 400
    for traversal_id in ["..", "..%2F..%2Fetc"]:
        traversal_resp = client.get(f"/v1/filters/{traversal_id}/lut_hald8.png")
        assert traversal_resp.status_code in (400, 404)

    for bad_id in ["Bad-Id", "saigon.dusk", "a" * 65]:
        resp = client.get(f"/v1/filters/{bad_id}/lut_hald8.png")
        assert resp.status_code == 400

    with pytest.raises(InvalidPackIdError):
        app.state.container.vault.get_pack("../etc")

    unknown_resp = client.get("/v1/filters/nonexistent_pack_99/lut_hald8.png")
    assert unknown_resp.status_code == 404


def test_filter_vault_startup_fails_on_sha256_mismatch(tmp_path: Path) -> None:
    spec_copy = tmp_path / "shared-spec"
    src_pack = REPO_ROOT / "shared-spec" / "ota-filters" / "saigon_dusk_400"
    dst_pack = spec_copy / "ota-filters" / "saigon_dusk_400"
    shutil.copytree(src_pack, dst_pack)

    # Corrupt one byte in lut_hald8.png
    lut_path = dst_pack / "lut_hald8.png"
    raw = bytearray(lut_path.read_bytes())
    raw[-1] ^= 0xFF
    lut_path.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FilterVault(spec_copy)


def test_all_vault_packs_pass_schema_and_sha256_endpoints() -> None:
    app = create_app(make_settings())
    client = TestClient(app)
    schema = load_tigrpack_schema()

    catalog = client.get("/v1/filters/catalog").json()["packs"]
    assert len(catalog) == 6
    for entry in catalog:
        pack_id = entry["id"]
        manifest = client.get(f"/v1/filters/{pack_id}/manifest.json").json()
        jsonschema.validate(instance=manifest, schema=schema)
        lut_resp = client.get(f"/v1/filters/{pack_id}/lut_hald8.png")
        assert lut_resp.status_code == 200
        assert hashlib.sha256(lut_resp.content).hexdigest().lower() == entry["sha256"]

