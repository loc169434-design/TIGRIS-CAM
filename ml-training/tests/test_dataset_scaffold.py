"""Unit tests for `ensure_dataset_scaffold` and empty-data compatibility in Step 04."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

vn_mod = importlib.import_module("data_synth.04_fetch_vietnam_openverse_geo")


def test_ensure_dataset_scaffold_creates_empty_files_without_overwriting(tmp_path: Path) -> None:
    data_dir = tmp_path / "fresh_data"
    vn_mod.ensure_dataset_scaffold(data_dir)

    raw_index = data_dir / "raw_index.jsonl"
    splits_file = data_dir / "splits.json"
    train_manifest = data_dir / "manifests" / "train.jsonl"
    val_manifest = data_dir / "manifests" / "val.jsonl"
    test_manifest = data_dir / "manifests" / "test.jsonl"

    assert raw_index.is_file() and raw_index.read_text(encoding="utf-8") == ""
    assert json.loads(splits_file.read_text(encoding="utf-8")) == {
        "train": [],
        "val": [],
        "test": [],
    }
    for mp in (train_manifest, val_manifest, test_manifest):
        assert mp.is_file() and mp.read_text(encoding="utf-8") == ""

    # Populate existing files and verify calling ensure_dataset_scaffold again never overwrites.
    existing_raw_line = '{"source_image_id": "keep_me"}\n'
    existing_splits = {"train": ["keep_me"], "val": [], "test": []}
    existing_train_line = '{"sample_id": "keep_me_v0", "source_image_id": "keep_me"}\n'
    raw_index.write_text(existing_raw_line, encoding="utf-8")
    splits_file.write_text(json.dumps(existing_splits), encoding="utf-8")
    train_manifest.write_text(existing_train_line, encoding="utf-8")

    vn_mod.ensure_dataset_scaffold(data_dir)

    assert raw_index.read_text(encoding="utf-8") == existing_raw_line
    assert json.loads(splits_file.read_text(encoding="utf-8")) == existing_splits
    assert train_manifest.read_text(encoding="utf-8") == existing_train_line


def test_purge_vnasia_false_positives_succeeds_on_empty_scaffold(tmp_path: Path) -> None:
    data_dir = tmp_path / "empty_scaffold_data"
    vn_mod.ensure_dataset_scaffold(data_dir)

    stats = vn_mod.purge_vnasia_false_positives(
        data_dir=data_dir,
        fetch_remote_metadata=False,
    )

    assert stats["purged_source_count"] == 0
    assert stats["purged_sample_count"] == 0
    assert stats["kept_vnasia_count"] == 0
    assert stats["kept_vnasia_vietnam_count"] == 0
