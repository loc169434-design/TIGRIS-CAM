"""OTA FP16 `.tflite` Model Vault for zero-APK-rebuild `TigrisDirectorNet` hot updates."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DIRECTOR_MODEL_ID = "tigris_director_fp16"
DIRECTOR_MODEL_FILE = "tigris_director_fp16.tflite"
DIRECTOR_META_FILE = "tigris_director_meta.json"
DIRECTOR_MODEL_URL = f"models/director/{DIRECTOR_MODEL_FILE}"
TFL3_MAGIC = b"TFL3"
STREAM_CHUNK_BYTES = 65536


class ModelNotFoundError(FileNotFoundError):
    """Raised when the OTA `.tflite` model bundle is absent (e.g. minimal container)."""


class DirectorModelMetadataResponse(BaseModel):
    """JSON contract returned by `GET /v1/models/director`."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default=DIRECTOR_MODEL_ID, pattern=r"^[a-z0-9_]{1,64}$")
    version: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_file: str = DIRECTOR_MODEL_FILE
    model_url: str = DIRECTOR_MODEL_URL
    size_bytes: int = Field(ge=8)


@dataclass(frozen=True)
class LoadedDirectorModel:
    """Verified on-disk `.tflite` model bundle ready for OTA metadata & streaming."""

    tflite_path: Path
    metadata: DirectorModelMetadataResponse

    def iter_bytes(self, chunk_size: int = STREAM_CHUNK_BYTES) -> Iterator[bytes]:
        """Yield `.tflite` file chunks without buffering duplicates per request."""
        with self.tflite_path.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                yield chunk


def default_model_dir() -> Path:
    """Resolve `TIGRIS_MODEL_DIR` env var or fallback to `ml-training/export/out`."""
    env_dir = os.getenv("TIGRIS_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "ml-training" / "export" / "out").resolve()


def _compute_file_sha256_and_size(path: Path) -> tuple[str, int, bytes]:
    digest = hashlib.sha256()
    total = 0
    prefix = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            if len(prefix) < 8:
                prefix += chunk[: 8 - len(prefix)]
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest().lower(), total, prefix


class ModelVault:
    """Verified OTA `.tflite` model repository gracefully supporting minimal containers."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = (
            model_dir.expanduser().resolve() if model_dir is not None else default_model_dir()
        )
        self._bundle: LoadedDirectorModel | None = self._load_if_present()

    def _load_if_present(self) -> LoadedDirectorModel | None:
        if not self.model_dir.is_dir():
            return None

        tflite_path = self.model_dir / DIRECTOR_MODEL_FILE
        meta_path = self.model_dir / DIRECTOR_META_FILE
        if not tflite_path.is_file() or not meta_path.is_file():
            return None

        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha, size_bytes, prefix = _compute_file_sha256_and_size(tflite_path)

        if size_bytes < 8 or prefix[4:8] != TFL3_MAGIC:
            raise ValueError(f"Invalid TFL3 FlatBuffer header in {tflite_path}")

        declared_sha = str(raw_meta.get("sha256", "")).strip().lower()
        if declared_sha and declared_sha != actual_sha:
            raise ValueError(
                f"SHA-256 mismatch for '{DIRECTOR_MODEL_FILE}': "
                f"meta={declared_sha}, actual={actual_sha}"
            )

        version = int(raw_meta.get("version", 1))
        if version < 1:
            raise ValueError(f"Invalid model version {version} in {meta_path}")

        model_id = str(raw_meta.get("id", DIRECTOR_MODEL_ID)).strip() or DIRECTOR_MODEL_ID
        raw_file = str(raw_meta.get("model_file", DIRECTOR_MODEL_FILE)).strip()
        model_file = raw_file or DIRECTOR_MODEL_FILE

        metadata = DirectorModelMetadataResponse(
            id=model_id,
            version=version,
            sha256=actual_sha,
            model_file=model_file,
            model_url=f"models/director/{model_file}",
            size_bytes=size_bytes,
        )
        return LoadedDirectorModel(tflite_path=tflite_path, metadata=metadata)

    @property
    def is_available(self) -> bool:
        return self._bundle is not None

    def get_director_model(self) -> LoadedDirectorModel:
        """Return verified director `.tflite` bundle or raise `ModelNotFoundError`."""
        if self._bundle is None:
            raise ModelNotFoundError(
                f"Director model bundle not found in {self.model_dir}"
            )
        return self._bundle
