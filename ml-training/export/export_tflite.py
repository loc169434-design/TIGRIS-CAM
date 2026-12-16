"""Export a versioned TigrisDirectorNet checkpoint to FP16 TFLite + meta, portable `.npz`, and the Android app assets.

Usage:
    PYTHONPATH=ml-training ml-training/.venv/bin/python ml-training/export/export_tflite.py --version 24

Writes:
    - `ml-training/export/out/tigris_director_fp16.tflite` + `tigris_director_meta.json` (+ `export_report.json`)
    - `ml-training/export/out/tigris_director_v{version}_fp16.npz` (portable FP16 weights)
    - `app/src/main/assets/ml/tigris_director_fp16.tflite` + `app/src/main/assets/ml/tigris_director_meta.json`
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from common.paths import ML_TRAINING_ROOT, REPO_ROOT
from export.export_models import (
    META_FILENAME,
    TFLITE_FP16_FILENAME,
    _load_model_and_meta,
    compute_sha256_hex,
    export_portable_weights_npz,
    export_release_bundle,
    verify_tflite_header,
)
from models.tigris_director_net import DEFAULT_BACKBONE
from train.dataset import DEFAULT_DATA_DIR

DEFAULT_OUTPUT_DIR = ML_TRAINING_ROOT / "export" / "out"
DEFAULT_APP_ASSETS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "ml"
DEFAULT_MAX_TFLITE_MB = 8.5


def export_versioned_tflite(
    version: int,
    checkpoint: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    app_assets_dir: Path | None = DEFAULT_APP_ASSETS_DIR,
    data_dir: Path | None = DEFAULT_DATA_DIR,
    max_tflite_mb: float = DEFAULT_MAX_TFLITE_MB,
) -> dict[str, object]:
    """Export `checkpoints/v{version}/best_director.pt` and (optionally) install it into the Android app assets."""
    ckpt = checkpoint or (ML_TRAINING_ROOT / "checkpoints" / f"v{version}" / "best_director.pt")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model, ckpt_meta = _load_model_and_meta(backbone=DEFAULT_BACKBONE, checkpoint=ckpt, pretrained=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = export_portable_weights_npz(
        ckpt, output_dir / f"tigris_director_v{version}_fp16.npz", backbone=model.backbone_name, version=version
    )
    meta = export_release_bundle(
        model=model,
        output_dir=output_dir,
        version=version,
        checkpoint_meta=ckpt_meta,
        data_dir=data_dir if (data_dir is not None and Path(data_dir).is_dir()) else None,
    )
    tflite_path = output_dir / TFLITE_FP16_FILENAME
    meta_path = output_dir / META_FILENAME
    size_mb = tflite_path.stat().st_size / 1e6
    if size_mb >= max_tflite_mb:
        raise RuntimeError(f"TFLite size {size_mb:.3f} MB exceeds limit {max_tflite_mb} MB")
    if not verify_tflite_header(tflite_path):
        raise RuntimeError(f"Invalid TFL3 header: {tflite_path}")
    sha = compute_sha256_hex(tflite_path)
    if sha != meta["sha256"] or int(meta["version"]) != int(version):
        raise RuntimeError("Exported meta sha256/version mismatch")

    installed: dict[str, str] = {}
    if app_assets_dir is not None:
        app_assets_dir.mkdir(parents=True, exist_ok=True)
        dst_tflite = app_assets_dir / TFLITE_FP16_FILENAME
        dst_meta = app_assets_dir / META_FILENAME
        shutil.copy2(tflite_path, dst_tflite)
        shutil.copy2(meta_path, dst_meta)
        if compute_sha256_hex(dst_tflite) != sha:
            raise RuntimeError("App asset TFLite sha256 mismatch after copy")
        installed = {"tflite": str(dst_tflite), "meta": str(dst_meta)}

    summary = {
        "version": int(version),
        "checkpoint": str(ckpt),
        "checkpoint_epoch": int(ckpt_meta.get("epoch", 0)),
        "tflite_path": str(tflite_path),
        "tflite_bytes": int(tflite_path.stat().st_size),
        "tflite_size_mb": round(size_mb, 4),
        "sha256": sha,
        "portable_npz": str(npz_path),
        "app_assets": installed,
        "tflite_smoke_parity_max_abs_diff": meta["parity_vs_pytorch_fp32"]["smoke_input"]["tflite_fp16"]["max_abs_diff"],
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--app-assets-dir", type=Path, default=DEFAULT_APP_ASSETS_DIR)
    parser.add_argument("--no-install", action="store_true", help="Skip copying into app/src/main/assets/ml")
    parser.add_argument("--max-tflite-mb", type=float, default=DEFAULT_MAX_TFLITE_MB)
    args = parser.parse_args(argv)
    summary = export_versioned_tflite(
        version=args.version,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        app_assets_dir=None if args.no_install else args.app_assets_dir,
        max_tflite_mb=args.max_tflite_mb,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
