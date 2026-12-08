"""Unit tests for Windows compatibility, portable v3 .npz weights, and Curated Aesthetic Inverse-Warping."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

import export.export_models as export_mod
import train.train_mps as train_mod
from common.paths import (
    ML_TRAINING_ROOT,
    PORTABLE_V3_NPZ_PATH,
    resolve_ml_dir,
)
from data_synth.core import (
    ANCHOR_CX_BOUNDS,
    ANCHOR_CY_BOUNDS,
    ANCHOR_H_BOUNDS,
    Taxonomy,
)
from export.export_models import (
    META_FILENAME,
    ONNX_FILENAME,
    TFLITE_FILENAME,
    TFLITE_FP16_FILENAME,
    export_all,
    export_portable_weights_npz,
    export_release_bundle,
    verify_tflite_header,
)
from models.tigris_director_net import OUTPUT_NAMES, POSE_CLASSES, TigrisDirectorNet
from tests.test_local_ingest import _render_sharp_pattern_frame
from train.train_mps import (
    BEST_CHECKPOINT_FILENAME,
    TrainConfig,
    build_sample_weights,
    load_warmstart_weights,
    parse_args,
    resolve_device,
    resolve_warmstart_source,
    train_model,
)

ingest_mod = importlib.import_module("data_synth.05_ingest_local_tiktok_or_photos")


def test_portable_v3_npz_exists_roundtrip_and_warmstarts_small_user_local_dataset(
    tmp_path: Path,
) -> None:
    # 1. Tracked `export/out/tigris_director_v3_fp16.npz` must exist and load cleanly.
    assert PORTABLE_V3_NPZ_PATH.is_file(), f"Missing tracked portable v3 archive: {PORTABLE_V3_NPZ_PATH}"
    size_mb = PORTABLE_V3_NPZ_PATH.stat().st_size / (1024.0 * 1024.0)
    assert 3.0 <= size_mb <= 10.0, f"Unexpected portable .npz size: {size_mb:.2f} MB"

    v3_model, v3_meta = load_warmstart_weights(PORTABLE_V3_NPZ_PATH)
    v3_model.eval()
    assert v3_meta.get("version") == 3

    # 2. Saving any TigrisDirectorNet to FP16 `.npz` and reloading preserves forward outputs (< 5e-2).
    torch.manual_seed(2026)
    ref_model = TigrisDirectorNet(pretrained=False).eval()
    npz_out = tmp_path / "portable_roundtrip.npz"
    export_portable_weights_npz(ref_model, npz_out, version=4)
    reloaded_model, reloaded_meta = load_warmstart_weights(npz_out)
    reloaded_model.eval()
    assert reloaded_meta["version"] == 4

    img = torch.rand(2, 3, 224, 224, dtype=torch.float32)
    tel = torch.tensor(
        [
            [0.05, 0.9987, -0.02, 0.9998, 0.0, 0.0, 0.0],
            [-0.10, 0.9950, 0.08, 0.9968, 0.4, 0.6667, 0.5],
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        ref_out = ref_model(img, tel)
        rel_out = reloaded_model(img, tel)
    for name in OUTPUT_NAMES:
        max_diff = float(torch.max(torch.abs(ref_out[name] - rel_out[name])).item())
        assert max_diff < 5e-2, f"FP16 .npz reload drift too large on {name}: {max_diff}"

    # 3. Fresh Windows clone simulation: missing `checkpoints/best_director.pt` auto-resolves to `.npz`.
    empty_ckpt_dir = tmp_path / "fresh_win_checkpoints"
    cfg_auto = TrainConfig(checkpoint_dir=empty_ckpt_dir, resume_from=None, pretrained=True)
    assert resolve_warmstart_source(cfg_auto, portable_npz_path=npz_out) == npz_out

    cfg_missing_default = TrainConfig(
        checkpoint_dir=empty_ckpt_dir,
        resume_from=empty_ckpt_dir / BEST_CHECKPOINT_FILENAME,
        pretrained=False,
    )
    assert resolve_warmstart_source(cfg_missing_default, portable_npz_path=npz_out) == npz_out

    # AutoSceneClassifier also loads `.npz` fallback when `best_director.pt` does not exist.
    auto_clf = ingest_mod.AutoSceneClassifier(
        checkpoint_path=empty_ckpt_dir / BEST_CHECKPOINT_FILENAME,
        device="cpu",
        enabled=True,
        portable_npz_path=npz_out,
    )
    assert auto_clf._model is not None
    predicted_scene = auto_clf.predict_scene(_render_sharp_pattern_frame(2))
    assert isinstance(predicted_scene, str) and len(predicted_scene) > 0

    # 4. Verify `--user-local-weight` defaults to 5.0 and small `user_local`-only dataset (len == 4) trains cleanly!
    parsed_default = parse_args([])
    assert parsed_default.user_local_weight == pytest.approx(5.0)
    mixed_weights = build_sample_weights(
        [{"source_dataset": "user_local"}, {"source_dataset": "sun397"}],
        parsed_default,
    )
    assert mixed_weights == [5.0, 1.0]

    # Build a tiny 4-sample `user_local`-only dataset (single source -> empty val.jsonl & test.jsonl!)
    tiny_data = tmp_path / "tiny_user_data"
    (tiny_data / "manifests").mkdir(parents=True, exist_ok=True)
    (tiny_data / "samples" / "train").mkdir(parents=True, exist_ok=True)
    tiny_rows: list[str] = []
    for idx in range(4):
        rel = f"samples/train/user_only_{idx}.jpg"
        cv2.imwrite(str(tiny_data / rel), cv2.resize(_render_sharp_pattern_frame(idx), (224, 224)))
        tiny_rows.append(
            json.dumps(
                {
                    "sample_id": f"user_only_{idx}",
                    "source_image_id": "user_single_clip",
                    "source_dataset": "user_local",
                    "split": "train",
                    "image_rel_path": rel,
                    "scene_index": 0,
                    "scene_class": "cafe_table",
                    "shot_scale_index": 1,
                    "shot_scale": "HALF_BODY",
                    "subject_group_code": 0,
                    "subject_group": "HER",
                    "pose_multi_hot": [0.0] * 8 + [1.0] + [0.0] * (len(POSE_CLASSES) - 9),
                    "primary_pose_index": 8,
                    "filter_index": 1,
                    "telemetry": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.5],
                    "camera_reg_target": [0.0, 0.0, 0.0, 0.5, 0.52, 0.5],
                }
            )
        )
    (tiny_data / "manifests" / "train.jsonl").write_text("\n".join(tiny_rows) + "\n", encoding="utf-8")
    (tiny_data / "manifests" / "val.jsonl").write_text("", encoding="utf-8")
    (tiny_data / "manifests" / "test.jsonl").write_text("", encoding="utf-8")

    summary = train_model(
        TrainConfig(
            data_dir=tiny_data,
            checkpoint_dir=empty_ckpt_dir,
            resume_from=npz_out,
            pretrained=False,
            epochs=2,
            batch_size=64,
            lr=1.5e-4,
            device="cpu",
            seed=42,
        )
    )
    assert summary.epochs_ran == 2
    assert (empty_ckpt_dir / BEST_CHECKPOINT_FILENAME).is_file()


def test_curated_aesthetic_inverse_warping_and_require_person(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_media = tmp_path / "user_media"
    cafe_dir = user_media / "cafe_table"
    cafe_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 curated model photos (`person_*.jpg`) and 2 empty B-roll background photos (`empty_*.jpg`).
    for idx in range(4):
        cv2.imwrite(str(cafe_dir / f"person_shot_{idx}.jpg"), _render_sharp_pattern_frame(idx + 1))
    for idx in range(2):
        cv2.imwrite(str(cafe_dir / f"empty_broll_{idx}.jpg"), _render_sharp_pattern_frame(idx + 10))

    gold_pose_idx = 8  # `her_cafe_chin_rest`
    gold_multi_hot = [0.0] * len(POSE_CLASSES)
    gold_multi_hot[gold_pose_idx] = 1.0
    gold_multi_hot[9] = 1.0

    # Deterministic mock analyzer: images with a red badge (`person_*`) return `has_person=True`, else `False`.
    # Mark `person_shot_*` with a bright red corner patch so frame content distinguishes person vs empty B-roll.
    for idx in range(4):
        p = cafe_dir / f"person_shot_{idx}.jpg"
        bgr = cv2.imread(str(p))
        assert bgr is not None
        bgr[0:24, 0:24] = (0, 0, 255)
        cv2.imwrite(str(p), bgr)

    def _fake_analyze(
        self: Any,
        image_bgr: np.ndarray,
        taxonomy: Taxonomy,
        scene_class: str,
        rng: np.random.Generator,
        subject_group_override: str | None = None,
    ) -> dict[str, Any]:
        patch = image_bgr[0:12, 0:12]
        is_person = bool(np.mean(patch[:, :, 2]) > 220 and np.mean(patch[:, :, 0]) < 40)
        h, w = image_bgr.shape[:2]
        if is_person:
            return {
                "has_person": True,
                "bboxes_xyxy": [[0.34 * w, 0.20 * h, 0.66 * w, 0.84 * h]],
                "subject_group": "HER",
                "shot_scale": "HALF_BODY",
                "anchor": (0.50, 0.52, 0.56),
                "pose_multi_hot": list(gold_multi_hot),
                "primary_pose_index": gold_pose_idx,
            }
        return {
            "has_person": False,
            "bboxes_xyxy": [],
            "subject_group": "HER",
            "shot_scale": "FULL_BODY",
            "anchor": (0.50, 0.54, 0.62),
            "pose_multi_hot": [1.0] + [0.0] * (len(POSE_CLASSES) - 1),
            "primary_pose_index": 0,
        }

    monkeypatch.setattr(ingest_mod.PoseAndPersonAnalyzer, "analyze", _fake_analyze)

    data_dir = tmp_path / "data"
    summary = ingest_mod.ingest_local_media(
        input_dir=user_media,
        data_dir=data_dir,
        checkpoint_path=None,
        views_per_frame=4,
        require_person=True,
        enable_mediapipe=False,
        enable_scene_model=False,
        device="cpu",
        seed=77,
    )

    assert summary["ingested_images"] == 4
    assert summary["skipped_no_person_frames"] == 2
    assert summary["extracted_frames"] == 4
    assert summary["synthesized_samples"] == 16  # 4 person shots * 4 views
    assert summary["zero_group_leakage"] is True

    all_rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        mp = data_dir / "manifests" / f"{split_name}.jsonl"
        if mp.is_file():
            all_rows.extend(
                json.loads(line)
                for line in mp.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    assert len(all_rows) == 16

    for row in all_rows:
        assert "empty_broll" not in row["source_image_id"]
        assert row["is_curated_aesthetic"] is True
        assert row["is_inpainted"] is True

        # Human pose MUST be preserved across ALL views (Golden Anchor + Amateur Mistake views)!
        assert row["primary_pose_index"] == gold_pose_idx
        assert row["pose_multi_hot"] == gold_multi_hot

        ap = float(row["applied_pitch_deg"])
        ar = float(row["applied_roll_deg"])
        az = float(row["applied_zoom_ratio"])
        dp, dr, dz, acx, acy, ah = row["camera_reg_target"]

        # Exact mathematical inverse back to `I_gold`:
        assert dp == pytest.approx(-ap, abs=1e-4)
        assert dr == pytest.approx(-ar, abs=1e-4)
        assert dz == pytest.approx(round(-math.log2(az), 4), abs=1e-4)
        assert ANCHOR_CX_BOUNDS[0] <= acx <= ANCHOR_CX_BOUNDS[1]
        assert ANCHOR_CY_BOUNDS[0] <= acy <= ANCHOR_CY_BOUNDS[1]
        assert ANCHOR_H_BOUNDS[0] <= ah <= ANCHOR_H_BOUNDS[1]

        if row["sample_id"].endswith("_v0"):
            assert -1.5 <= ap <= 1.5
            assert -1.2 <= ar <= 1.2
            assert 0.96 <= az <= 1.04
            assert row["shot_scale"] == "HALF_BODY"
        else:
            assert 0.68 <= az <= 1.42


def test_windows_paths_cuda_device_priority_and_coreml_optional_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. `resolve_ml_dir` Windows vs env var resolution
    monkeypatch.delenv("TIGRIS_ML_DATA_DIR", raising=False)
    monkeypatch.delenv("TIGRIS_ML_CHECKPOINT_DIR", raising=False)
    assert resolve_ml_dir("data", platform_name="win32") == ML_TRAINING_ROOT / "data"
    assert resolve_ml_dir("checkpoints", platform_name="win32") == ML_TRAINING_ROOT / "checkpoints"

    custom_env_dir = tmp_path / "custom_win_data"
    monkeypatch.setenv("TIGRIS_ML_DATA_DIR", str(custom_env_dir))
    assert resolve_ml_dir("data", platform_name="win32") == custom_env_dir
    monkeypatch.delenv("TIGRIS_ML_DATA_DIR", raising=False)

    # 2. `resolve_device("auto")` checks CUDA -> MPS -> CPU
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto").type == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"

    with pytest.raises(RuntimeError, match="cuda"):
        resolve_device("cuda")
    assert train_mod.DEVICE_CHOICES == ("auto", "cuda", "mps", "cpu")

    # 3. Simulate Windows (`export_models.ct = None`) for BOTH `export_all` and `export_release_bundle`!
    monkeypatch.setattr(export_mod, "ct", None)
    torch.manual_seed(99)
    model = TigrisDirectorNet(pretrained=False).eval()

    smoke_dir = tmp_path / "win_smoke_export"
    report = export_all(model, smoke_dir)
    assert (smoke_dir / ONNX_FILENAME).is_file()
    assert (smoke_dir / TFLITE_FILENAME).is_file()
    assert verify_tflite_header(smoke_dir / TFLITE_FILENAME)
    assert report.coreml_bytes == 0
    assert report.coreml_path == ""

    rel_dir = tmp_path / "win_release_export"
    meta = export_release_bundle(
        model=model,
        output_dir=rel_dir,
        version=4,
        checkpoint_meta={"epoch": 8, "val_loss": 2.41},
        data_dir=None,
    )
    tflite_fp16 = rel_dir / TFLITE_FP16_FILENAME
    meta_file = rel_dir / META_FILENAME
    export_rep_file = rel_dir / "export_report.json"

    assert tflite_fp16.is_file()
    assert verify_tflite_header(tflite_fp16)
    assert meta_file.is_file()
    assert export_rep_file.is_file()
    assert meta["version"] == 4
    assert meta["artifacts"]["coreml_fp16"]["bytes"] == 0
    assert meta["artifacts"]["coreml_fp16"]["path"] == ""
    assert meta["parity_vs_pytorch_fp32"]["smoke_input"]["tflite_fp16"]["passed"] is True
    assert meta["parity_vs_pytorch_fp32"]["smoke_input"]["coreml_fp16"]["skipped"] is True

    rep_json = json.loads(export_rep_file.read_text(encoding="utf-8"))
    assert rep_json["coreml_bytes"] == 0
    assert rep_json["coreml_path"] == ""
