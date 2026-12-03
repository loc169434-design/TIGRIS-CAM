"""Perceptual 64-bit dHash computation and bucket-scoped LRU+TTL cache."""

from __future__ import annotations

import io
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.models import DirectorAnalyzeResponse


def compute_dhash(image_bytes: bytes) -> int:
    """Compute a 64-bit horizontal difference hash (9x8 grayscale) in < 1 ms."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray, dtype=np.int16)

    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def format_dhash_hex(dhash: int) -> str:
    """Format a 64-bit dHash integer as 16 lowercase hexadecimal characters."""
    return f"{dhash & 0xFFFFFFFFFFFFFFFF:016x}"


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integers."""
    return ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()


CacheBucket = tuple[str, str]


@dataclass
class _CacheRecord:
    bucket: CacheBucket
    dhash: int
    response: DirectorAnalyzeResponse
    created_at: float


class DHashCache:
    """LRU + TTL perceptual cache scoped by `(shot_scale, subject_group)`."""

    def __init__(
        self,
        *,
        ttl_s: float = 300.0,
        max_entries: int = 512,
        hamming_threshold: int = 4,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.max_entries = int(max_entries)
        self.hamming_threshold = int(hamming_threshold)
        self._clock = clock

        self._entries: OrderedDict[tuple[CacheBucket, int], _CacheRecord] = OrderedDict()
        self._bucket_keys: dict[CacheBucket, set[int]] = {}
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def _evict_key(self, composite_key: tuple[CacheBucket, int]) -> None:
        record = self._entries.pop(composite_key, None)
        if record is None:
            return
        bucket, dhash = composite_key
        keys = self._bucket_keys.get(bucket)
        if keys is not None:
            keys.discard(dhash)
            if not keys:
                self._bucket_keys.pop(bucket, None)

    def _purge_expired(self, now: float) -> None:
        expired_keys = [
            key for key, record in self._entries.items() if (now - record.created_at) > self.ttl_s
        ]
        for key in expired_keys:
            self._evict_key(key)

    def get(self, dhash: int, bucket: CacheBucket) -> DirectorAnalyzeResponse | None:
        """Look up exact or near-duplicate dHash within `bucket` and TTL."""
        now = self._clock()
        with self._lock:
            self._purge_expired(now)
            candidates = self._bucket_keys.get(bucket)
            if not candidates:
                self._misses += 1
                return None

            exact_key = (bucket, dhash)
            if exact_key in self._entries:
                self._entries.move_to_end(exact_key)
                self._hits += 1
                return self._entries[exact_key].response

            best_dhash: int | None = None
            best_dist = self.hamming_threshold + 1
            for cand_dhash in candidates:
                dist = hamming_distance(dhash, cand_dhash)
                if dist < best_dist:
                    best_dist = dist
                    best_dhash = cand_dhash
                    if dist == 0:
                        break

            if best_dhash is not None and best_dist <= self.hamming_threshold:
                hit_key = (bucket, best_dhash)
                self._entries.move_to_end(hit_key)
                self._hits += 1
                return self._entries[hit_key].response

            self._misses += 1
            return None

    def put(self, dhash: int, bucket: CacheBucket, response: DirectorAnalyzeResponse) -> None:
        """Store `response` under `(bucket, dhash)`, evicting LRU if at capacity."""
        if self.max_entries <= 0:
            return
        now = self._clock()
        composite_key = (bucket, dhash)
        with self._lock:
            self._purge_expired(now)
            if composite_key in self._entries:
                self._entries.move_to_end(composite_key)
            elif len(self._entries) >= self.max_entries:
                oldest_key = next(iter(self._entries))
                self._evict_key(oldest_key)

            self._entries[composite_key] = _CacheRecord(
                bucket=bucket,
                dhash=dhash,
                response=response,
                created_at=now,
            )
            self._bucket_keys.setdefault(bucket, set()).add(dhash)

    def stats(self) -> dict[str, int | float]:
        """Return cache telemetry for `/health`."""
        now = self._clock()
        with self._lock:
            self._purge_expired(now)
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "ttl_s": self.ttl_s,
                "hamming_threshold": self.hamming_threshold,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
            }
