"""OTA Filter Vault loader, SHA-256 verifier, and deterministic .tigrpack ZIP builder."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from app.models import FilterManifestModel, RemoteFilterCatalogEntry

PACK_ID_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
WEBP_RIFF_SIGNATURE = b"RIFF"
FIXED_ZIP_TIMESTAMP = (2025, 1, 1, 0, 0, 0)


class InvalidPackIdError(ValueError):
    """Raised when a pack_id fails strict identifier validation."""


class PackNotFoundError(KeyError):
    """Raised when a valid pack_id does not exist in the vault."""


@dataclass
class LoadedFilterPack:
    """Verified filter pack held in memory for fast zero-disk-thrash serving."""

    manifest: FilterManifestModel
    manifest_bytes: bytes
    lut_bytes: bytes
    preview_bytes: bytes | None
    _archive_bytes: bytes | None = None

    @property
    def archive_bytes(self) -> bytes:
        """Lazily build and cache deterministic `.tigrpack` ZIP archive bytes."""
        if self._archive_bytes is None:
            self._archive_bytes = _build_deterministic_tigrpack(
                self.manifest_bytes,
                self.lut_bytes,
                self.preview_bytes,
            )
        return self._archive_bytes

    def to_catalog_entry(self) -> RemoteFilterCatalogEntry:
        """Convert loaded pack to Android-compatible catalog entry."""
        return RemoteFilterCatalogEntry(
            id=self.manifest.id,
            display_name=self.manifest.display_name,
            version=self.manifest.version,
            description=self.manifest.description,
            scene_tags=self.manifest.scene_tags,
            default_params=self.manifest.default_params,
            lut_file=self.manifest.lut_file,
            lut_url=f"filters/{self.manifest.id}/{self.manifest.lut_file}",
            preview_file=self.manifest.preview_file,
            sha256=self.manifest.sha256,
        )


def _build_deterministic_tigrpack(
    manifest_bytes: bytes,
    lut_bytes: bytes,
    preview_bytes: bytes | None,
) -> bytes:
    """Create a deterministic ZIP archive for `.tigrpack` distribution."""
    entries: list[tuple[str, bytes]] = [
        ("manifest.json", manifest_bytes),
        ("lut_hald8.png", lut_bytes),
    ]
    if preview_bytes is not None:
        entries.append(("preview.webp", preview_bytes))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for filename, payload in entries:
            info = zipfile.ZipInfo(filename=filename, date_time=FIXED_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, payload)
    return buf.getvalue()


class FilterVault:
    """In-memory verified repository of seed and OTA Hald8 3D-LUT filter packs."""

    def __init__(self, spec_dir: Path) -> None:
        self.spec_dir = spec_dir
        self._packs: dict[str, LoadedFilterPack] = {}
        self._load_all()

    def _load_all(self) -> None:
        roots = [self.spec_dir / "seed-filters", self.spec_dir / "ota-filters"]
        discovered: dict[str, LoadedFilterPack] = {}
        for root in roots:
            if not root.is_dir():
                continue
            for pack_dir in sorted(root.iterdir(), key=lambda p: p.name):
                if not pack_dir.is_dir() or pack_dir.name.startswith("."):
                    continue
                pack = self._load_pack_dir(pack_dir)
                discovered[pack.manifest.id] = pack
        self._packs = discovered

    def _load_pack_dir(self, pack_dir: Path) -> LoadedFilterPack:
        manifest_path = pack_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {pack_dir}")

        manifest_bytes = manifest_path.read_bytes()
        manifest = FilterManifestModel.model_validate(json.loads(manifest_bytes.decode("utf-8")))
        if manifest.id != pack_dir.name:
            raise ValueError(
                f"Manifest id '{manifest.id}' does not match directory '{pack_dir.name}'"
            )

        lut_path = pack_dir / manifest.lut_file
        if not lut_path.is_file():
            raise FileNotFoundError(f"Missing LUT file {lut_path}")
        lut_bytes = lut_path.read_bytes()
        if not lut_bytes.startswith(PNG_SIGNATURE):
            raise ValueError(f"Invalid PNG signature in {lut_path}")

        actual_sha = hashlib.sha256(lut_bytes).hexdigest().lower()
        if actual_sha != manifest.sha256:
            raise ValueError(
                f"SHA-256 mismatch for pack '{manifest.id}': "
                f"expected {manifest.sha256}, got {actual_sha}"
            )

        preview_bytes: bytes | None = None
        if manifest.preview_file is not None:
            preview_path = pack_dir / manifest.preview_file
            if not preview_path.is_file():
                raise FileNotFoundError(f"Missing preview file {preview_path}")
            preview_bytes = preview_path.read_bytes()
            if not preview_bytes.startswith(WEBP_RIFF_SIGNATURE):
                raise ValueError(f"Invalid WebP signature in {preview_path}")

        return LoadedFilterPack(
            manifest=manifest,
            manifest_bytes=manifest_bytes,
            lut_bytes=lut_bytes,
            preview_bytes=preview_bytes,
        )

    @property
    def pack_count(self) -> int:
        return len(self._packs)

    @property
    def pack_ids(self) -> frozenset[str]:
        return frozenset(self._packs.keys())

    def list_catalog(self) -> list[RemoteFilterCatalogEntry]:
        """Return all verified packs formatted for Android `RemoteFilterCatalog`."""
        return [pack.to_catalog_entry() for pack in self._packs.values()]

    def get_pack(self, pack_id: str) -> LoadedFilterPack:
        """Validate pack_id format strictly and return loaded pack."""
        if not PACK_ID_PATTERN.fullmatch(pack_id):
            raise InvalidPackIdError(f"Invalid pack_id '{pack_id}'")
        pack = self._packs.get(pack_id)
        if pack is None:
            raise PackNotFoundError(f"Filter pack '{pack_id}' not found")
        return pack
