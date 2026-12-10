"""Export TigrisDirectorNet to ONNX, TFLite (FP16), optional CoreML (.mlpackage FP16), portable .npz, and OTA metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import coremltools as ct
except ImportError:
    ct = None  # type: ignore[assignment]

import numpy as np
import onnx
import onnx2tf
import onnxruntime as ort
import torch

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore[no-redef]
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter  # type: ignore[misc,assignment]

from common.paths import (
    PORTABLE_V3_NPZ_FILENAME,
    PORTABLE_V3_NPZ_PATH,
    load_weights_payload,
    save_state_dict_as_fp16_npz,
)
from common.timing import ensure_ssl_certs, get_logger
from models.tigris_director_net import (
    AFFORDANCE_CLASSES,
    ANCHOR_HEATMAP_DIM,
    CONTACT_XY_DIM,
    DEFAULT_BACKBONE,
    FILTER_CLASSES,
    HEATMAP_GRID,
    METRIC_REF_OUT_DIM,
    OUTPUT_NAMES,
    POSE_CLASSES,
    REF_ANCHOR_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
    ExportWrapper,
    TigrisDirectorNet,
)
from train.dataset import DEFAULT_DATA_DIR, decode_rgb_tensor, load_manifest
from train.train_mps import BEST_CHECKPOINT_FILENAME, DEFAULT_CHECKPOINT_DIR

LOGGER = get_logger("tigris.export")

ONNX_FILENAME = "tigris_director.onnx"
TFLITE_FILENAME = "tigris_director.tflite"
TFLITE_FP16_FILENAME = "tigris_director_fp16.tflite"
COREML_FILENAME = "TigrisDirector.mlpackage"
META_FILENAME = "tigris_director_meta.json"
MODEL_ID = "tigris_director_fp16"
DEFAULT_MODEL_VERSION = 3
TFL3_MAGIC = b"TFL3"


@dataclass(frozen=True)
class ExportReport:
    """Paths and sizes (bytes) of all exported artifacts (used by smoke gate tests)."""

    backbone: str
    output_dir: str
    onnx_path: str
    tflite_path: str
    coreml_path: str
    onnx_bytes: int
    tflite_bytes: int
    coreml_bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_path_bytes(path: Path) -> int:
    """Return total byte size of a file or directory tree (e.g. .mlpackage)."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def compute_sha256_hex(path: Path) -> str:
    """Compute lowercase 64-char SHA-256 hex digest of `path`."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_tflite_header(path: Path) -> bool:
    """Return True iff `path` is a readable file >= 8 bytes with FlatBuffers `TFL3` magic at 4..8."""
    if not path.is_file() or path.stat().st_size < 8:
        return False
    with path.open("rb") as handle:
        header = handle.read(8)
    return len(header) == 8 and header[4:8] == TFL3_MAGIC


def export_portable_weights_npz(
    checkpoint_or_model: str | Path | TigrisDirectorNet,
    output_path: str | Path = PORTABLE_V3_NPZ_PATH,
    *,
    backbone: str = DEFAULT_BACKBONE,
    version: int = DEFAULT_MODEL_VERSION,
) -> Path:
    """Export a compact Git-trackable FP16 `.npz` weight archive (~6.1 MB) for cross-platform warm-start."""
    if isinstance(checkpoint_or_model, TigrisDirectorNet):
        state_dict = checkpoint_or_model.state_dict()
        resolved_backbone = checkpoint_or_model.backbone_name
        epoch = 0
        val_loss = 0.0
    else:
        state_dict, resolved_backbone, meta = load_weights_payload(checkpoint_or_model, backbone)
        epoch = int(meta.get("epoch", 0))
        val_loss = float(meta.get("val_loss", 0.0))

    saved_path = save_state_dict_as_fp16_npz(
        state_dict,
        output_path,
        backbone=resolved_backbone,
        version=version,
        epoch=epoch,
        val_loss=val_loss,
    )
    LOGGER.info(
        "Saved portable FP16 weights archive to %s (%.2f MB)",
        saved_path,
        compute_path_bytes(saved_path) / 1e6,
    )
    return saved_path


def export_onnx(
    wrapper: ExportWrapper,
    onnx_path: Path,
    dummy_image: torch.Tensor,
    dummy_telemetry: torch.Tensor,
    opset_version: int = 17,
) -> Path:
    """Export wrapped TigrisDirectorNet to ONNX with fixed [1, 3, 224, 224] & [1, 7] inputs."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_image, dummy_telemetry),
        str(onnx_path),
        input_names=["image", "telemetry"],
        output_names=list(OUTPUT_NAMES),
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)
    return onnx_path


def export_tflite_fp16(onnx_path: Path, tflite_path: Path) -> Path:
    """Convert ONNX model to FP16 TFLite via onnx2tf, keeping NCHW `image` input."""
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tigris_onnx2tf_") as tmp_dir:
        tf_dir = Path(tmp_dir) / "saved_model"
        onnx2tf.convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=str(tf_dir),
            non_verbose=True,
            keep_ncw_or_nchw_or_ncdhw_input_names=["image"],
            copy_onnx_input_output_names_to_tflite=True,
            output_signaturedefs=True,
        )
        stem = onnx_path.stem
        candidates = [
            tf_dir / f"{stem}_float16.tflite",
            tf_dir / "model_float16.tflite",
        ]
        fp16_file = next((p for p in candidates if p.is_file()), None)
        if fp16_file is None:
            found = sorted(p.name for p in tf_dir.glob("*.tflite"))
            raise FileNotFoundError(
                f"FP16 TFLite file not generated by onnx2tf in {tf_dir}; found: {found}"
            )
        shutil.copy2(fp16_file, tflite_path)
    return tflite_path


def export_coreml_fp16(
    wrapper: ExportWrapper,
    coreml_path: Path,
    dummy_image: torch.Tensor,
    dummy_telemetry: torch.Tensor,
) -> Path | None:
    """Trace wrapped TigrisDirectorNet and export CoreML MLProgram (.mlpackage) in FP16 when coremltools is available."""
    if ct is None:
        LOGGER.info(
            "Skipping CoreML (.mlpackage) export: coremltools is unavailable on %s.",
            platform.system(),
        )
        return None

    coreml_path.parent.mkdir(parents=True, exist_ok=True)
    if coreml_path.exists():
        shutil.rmtree(coreml_path)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (dummy_image, dummy_telemetry))

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="image", shape=tuple(dummy_image.shape)),
            ct.TensorType(name="telemetry", shape=tuple(dummy_telemetry.shape)),
        ],
        outputs=[ct.TensorType(name=name) for name in OUTPUT_NAMES],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.save(str(coreml_path))
    return coreml_path


def export_all(
    model: TigrisDirectorNet,
    output_dir: str | Path,
) -> ExportReport:
    """Export model to ONNX, TFLite (FP16), and CoreML (.mlpackage FP16 if available) in `output_dir`."""
    ensure_ssl_certs()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    wrapper = ExportWrapper(cpu_model).eval()

    dummy_image = torch.full((1, 3, 224, 224), 0.5, dtype=torch.float32)
    dummy_telemetry = torch.zeros((1, 7), dtype=torch.float32)
    dummy_telemetry[0, 1] = 1.0  # cos(pitch=0)
    dummy_telemetry[0, 3] = 1.0  # cos(roll=0)

    LOGGER.info("Exporting ONNX (%s)...", cpu_model.backbone_name)
    onnx_path = export_onnx(wrapper, out_dir / ONNX_FILENAME, dummy_image, dummy_telemetry)

    LOGGER.info("Exporting TFLite FP16 via onnx2tf...")
    tflite_path = export_tflite_fp16(onnx_path, out_dir / TFLITE_FILENAME)

    if ct is None:
        LOGGER.info(
            "Skipping CoreML MLPackage FP16 export: coremltools is unavailable on %s.",
            platform.system(),
        )
        coreml_path_str = ""
        coreml_bytes = 0
    else:
        LOGGER.info("Exporting CoreML MLPackage FP16 via coremltools...")
        coreml_out = export_coreml_fp16(
            wrapper, out_dir / COREML_FILENAME, dummy_image, dummy_telemetry
        )
        coreml_path_str = str(coreml_out) if coreml_out is not None else ""
        coreml_bytes = compute_path_bytes(coreml_out) if coreml_out is not None else 0

    report = ExportReport(
        backbone=cpu_model.backbone_name,
        output_dir=str(out_dir),
        onnx_path=str(onnx_path),
        tflite_path=str(tflite_path),
        coreml_path=coreml_path_str,
        onnx_bytes=compute_path_bytes(onnx_path),
        tflite_bytes=compute_path_bytes(tflite_path),
        coreml_bytes=coreml_bytes,
    )
    LOGGER.info(
        "Export complete: ONNX=%.2fMB, TFLite=%.2fMB, CoreML=%.2fMB",
        report.onnx_bytes / 1e6,
        report.tflite_bytes / 1e6,
        report.coreml_bytes / 1e6,
    )
    return report


def _run_tflite_single(
    interpreter: Any,
    image_np: np.ndarray,
    telemetry_np: np.ndarray,
) -> list[np.ndarray]:
    for detail in interpreter.get_input_details():
        shape = detail["shape"].tolist()
        if "image" in detail["name"] or shape == [1, 3, 224, 224]:
            interpreter.set_tensor(detail["index"], image_np)
        elif "telemetry" in detail["name"] or shape == [1, 7]:
            interpreter.set_tensor(detail["index"], telemetry_np)
        else:
            raise ValueError(f"Unexpected TFLite input detail: {detail}")
    interpreter.invoke()
    return [interpreter.get_tensor(d["index"]).copy() for d in interpreter.get_output_details()]


def _benchmark_latency_ms(fn: Any, warmup: int = 10, runs: int = 50) -> dict[str, float | int]:
    for _ in range(warmup):
        fn()
    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "runs": runs,
        "warmup": warmup,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def export_release_bundle(
    model: TigrisDirectorNet,
    output_dir: str | Path,
    version: int = DEFAULT_MODEL_VERSION,
    checkpoint_meta: dict[str, Any] | None = None,
    data_dir: str | Path | None = DEFAULT_DATA_DIR,
    parity_threshold: float = 0.08,
) -> dict[str, Any]:
    """Export production FP16 `.tflite` + optional `.mlpackage` + `tigris_director_meta.json` + `export_report.json`."""
    ensure_ssl_certs()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    wrapper = ExportWrapper(cpu_model).eval()

    dummy_image = torch.full((1, 3, 224, 224), 0.5, dtype=torch.float32)
    dummy_telemetry = torch.zeros((1, 7), dtype=torch.float32)
    dummy_telemetry[0, 1] = 1.0
    dummy_telemetry[0, 3] = 1.0

    tflite_path = out_dir / TFLITE_FP16_FILENAME
    coreml_path = out_dir / COREML_FILENAME

    rng = np.random.default_rng(123)
    smoke_img = rng.uniform(0.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    smoke_tel = np.array([[0.05, 0.9987, -0.02, 0.9998, 0.0, 0.3333, 0.5]], dtype=np.float32)

    with torch.no_grad():
        pt_smoke = [
            t.numpy()
            for t in wrapper(torch.from_numpy(smoke_img), torch.from_numpy(smoke_tel))
        ]

    # Export ONNX inside temporary directory so no `.onnx` remains in `export/out/`.
    with tempfile.TemporaryDirectory(prefix="tigris_onnx_stage_") as onnx_tmp:
        onnx_path = export_onnx(
            wrapper,
            Path(onnx_tmp) / ONNX_FILENAME,
            dummy_image,
            dummy_telemetry,
        )
        ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_smoke = ort_session.run(
            list(OUTPUT_NAMES),
            {"image": smoke_img, "telemetry": smoke_tel},
        )
        onnx_per_out = {
            name: float(np.max(np.abs(pt - ort_t)))
            for name, pt, ort_t in zip(OUTPUT_NAMES, pt_smoke, ort_smoke)
        }
        export_tflite_fp16(onnx_path, tflite_path)

    # Remove any legacy tigris_director.onnx or tigris_director.tflite if left in out_dir.
    (out_dir / ONNX_FILENAME).unlink(missing_ok=True)
    (out_dir / TFLITE_FILENAME).unlink(missing_ok=True)

    exported_coreml = export_coreml_fp16(wrapper, coreml_path, dummy_image, dummy_telemetry)

    if not verify_tflite_header(tflite_path):
        raise RuntimeError(f"Exported TFLite file failed TFL3 header check: {tflite_path}")

    tflite_bytes = compute_path_bytes(tflite_path)
    coreml_bytes = compute_path_bytes(exported_coreml) if exported_coreml is not None else 0
    tflite_sha256 = compute_sha256_hex(tflite_path)

    # Verify TFLite (and CoreML when available) FP16 parity on smoke input.
    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    tf_smoke = _run_tflite_single(interpreter, smoke_img, smoke_tel)
    tf_smoke_diffs = {
        name: float(np.max(np.abs(pt - tf_t)))
        for name, pt, tf_t in zip(OUTPUT_NAMES, pt_smoke, tf_smoke)
    }

    mlmodel: Any = None
    cm_smoke_diffs: dict[str, float] | None = None
    if ct is not None and exported_coreml is not None:
        mlmodel = ct.models.MLModel(str(exported_coreml))
        cm_smoke_pred = mlmodel.predict({"image": smoke_img, "telemetry": smoke_tel})
        cm_smoke_diffs = {
            name: float(np.max(np.abs(pt - cm_smoke_pred[name])))
            for name, pt in zip(OUTPUT_NAMES, pt_smoke)
        }

    if max(tf_smoke_diffs.values()) >= parity_threshold:
        raise AssertionError(f"TFLite FP16 smoke parity exceeded {parity_threshold}: {tf_smoke_diffs}")

    # Optional 10-sample held-out test parity check (including vnasia_commons / user_local if available).
    heldout_parity: dict[str, Any] | None = None
    if data_dir is not None:
        test_manifest = Path(data_dir) / "manifests" / "test.jsonl"
        if test_manifest.is_file() and test_manifest.stat().st_size > 0:
            test_rows = load_manifest(test_manifest)
            vn_rows = [
                r
                for r in test_rows
                if str(r.get("source_dataset")) in {"user_local", "vietnam_open", "vnasia_commons"}
            ]
            base_rows = [
                r
                for r in test_rows
                if str(r.get("source_dataset")) not in {"user_local", "vietnam_open", "vnasia_commons"}
            ]
            sample_rows = (vn_rows[:6] + base_rows[:4])[:10] or test_rows[:10]

            tf_max_per_out = {name: 0.0 for name in OUTPUT_NAMES}
            cm_max_per_out = {name: 0.0 for name in OUTPUT_NAMES}
            tf_pose_sig_diff = 0.0
            cm_pose_sig_diff = 0.0
            tf_top3_agree = 0
            cm_top3_agree = 0

            for row in sample_rows:
                img_t = decode_rgb_tensor(Path(data_dir) / row["image_rel_path"]).unsqueeze(0)
                tel_t = torch.tensor([row["telemetry"]], dtype=torch.float32)
                img_np = img_t.numpy()
                tel_np = tel_t.numpy()

                with torch.no_grad():
                    pt_outs = [t.numpy() for t in wrapper(img_t, tel_t)]
                tf_outs = _run_tflite_single(interpreter, img_np, tel_np)

                for name, pt_o, tf_o in zip(OUTPUT_NAMES, pt_outs, tf_outs):
                    tf_max_per_out[name] = max(tf_max_per_out[name], float(np.max(np.abs(pt_o - tf_o))))

                pt_sig = 1.0 / (1.0 + np.exp(-np.clip(pt_outs[2], -40.0, 40.0)))
                tf_sig = 1.0 / (1.0 + np.exp(-np.clip(tf_outs[2], -40.0, 40.0)))
                tf_pose_sig_diff = max(tf_pose_sig_diff, float(np.max(np.abs(pt_sig - tf_sig))))

                pt_top3 = set(np.argsort(pt_outs[2][0])[-3:].tolist())
                if set(np.argsort(tf_outs[2][0])[-3:].tolist()) == pt_top3:
                    tf_top3_agree += 1

                if mlmodel is not None:
                    cm_pred = mlmodel.predict({"image": img_np, "telemetry": tel_np})
                    cm_outs = [cm_pred[name] for name in OUTPUT_NAMES]
                    for name, pt_o, cm_o in zip(OUTPUT_NAMES, pt_outs, cm_outs):
                        cm_max_per_out[name] = max(cm_max_per_out[name], float(np.max(np.abs(pt_o - cm_o))))
                    cm_sig = 1.0 / (1.0 + np.exp(-np.clip(cm_outs[2], -40.0, 40.0)))
                    cm_pose_sig_diff = max(cm_pose_sig_diff, float(np.max(np.abs(pt_sig - cm_sig))))
                    if set(np.argsort(cm_outs[2][0])[-3:].tolist()) == pt_top3:
                        cm_top3_agree += 1

            n_eval = max(1, len(sample_rows))
            heldout_parity = {
                "tflite_fp16": {
                    "max_abs_diff": max(tf_max_per_out.values()),
                    "per_output_max_abs_diff": tf_max_per_out,
                    "pose_sigmoid_max_abs_diff": tf_pose_sig_diff,
                    "pose_top3_agreement": tf_top3_agree / float(n_eval),
                    "passed": tf_pose_sig_diff < parity_threshold,
                },
                "coreml_fp16": (
                    {
                        "max_abs_diff": max(cm_max_per_out.values()),
                        "per_output_max_abs_diff": cm_max_per_out,
                        "pose_sigmoid_max_abs_diff": cm_pose_sig_diff,
                        "pose_top3_agreement": cm_top3_agree / float(n_eval),
                    }
                    if mlmodel is not None
                    else {"skipped": True, "reason": "coremltools unavailable"}
                ),
            }

    # Latency benchmark across PyTorch (CUDA/MPS/CPU), LiteRT FP16, and optional CoreML FP16.
    latency_bench: dict[str, Any] = {
        "host": platform.machine(),
        "platform": platform.platform(),
        "tflite_fp16_cpu_litert": _benchmark_latency_ms(
            lambda: _run_tflite_single(interpreter, smoke_img, smoke_tel),
            warmup=5,
            runs=30,
        ),
    }
    if mlmodel is not None:
        latency_bench["coreml_fp16_coremltools"] = _benchmark_latency_ms(
            lambda: mlmodel.predict({"image": smoke_img, "telemetry": smoke_tel}),
            warmup=5,
            runs=30,
        )
    if torch.cuda.is_available():
        cuda_model = TigrisDirectorNet(backbone_name=cpu_model.backbone_name, pretrained=False)
        cuda_model.load_state_dict(cpu_model.state_dict())
        cuda_model = cuda_model.to("cuda").eval()
        cuda_img = torch.from_numpy(smoke_img).to("cuda")
        cuda_tel = torch.from_numpy(smoke_tel).to("cuda")

        def _cuda_step() -> None:
            with torch.no_grad():
                cuda_model(cuda_img, cuda_tel)
                torch.cuda.synchronize()

        latency_bench["pytorch_cuda"] = _benchmark_latency_ms(_cuda_step, warmup=5, runs=30)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        mps_model = TigrisDirectorNet(backbone_name=cpu_model.backbone_name, pretrained=False)
        mps_model.load_state_dict(cpu_model.state_dict())
        mps_model = mps_model.to("mps").eval()
        mps_img = torch.from_numpy(smoke_img).to("mps")
        mps_tel = torch.from_numpy(smoke_tel).to("mps")

        def _mps_step() -> None:
            with torch.no_grad():
                mps_model(mps_img, mps_tel)
                torch.mps.synchronize()

        latency_bench["pytorch_mps"] = _benchmark_latency_ms(_mps_step, warmup=5, runs=30)

    ckpt_info = checkpoint_meta or {}
    rel_tflite = "export/out/tigris_director_fp16.tflite"
    rel_coreml = "export/out/TigrisDirector.mlpackage" if exported_coreml is not None else ""

    parity_payload: dict[str, Any] = {
        "threshold": parity_threshold,
        "smoke_input": {
            "tflite_fp16": {
                "max_abs_diff": max(tf_smoke_diffs.values()),
                "per_output_max_abs_diff": tf_smoke_diffs,
                "passed": max(tf_smoke_diffs.values()) < parity_threshold,
            },
            "coreml_fp16": (
                {
                    "max_abs_diff": max(cm_smoke_diffs.values()),
                    "per_output_max_abs_diff": cm_smoke_diffs,
                    "passed": max(cm_smoke_diffs.values()) < parity_threshold,
                }
                if cm_smoke_diffs is not None
                else {"skipped": True, "reason": "coremltools unavailable"}
            ),
            "onnx_fp32_pre_cleanup": {
                "max_abs_diff": max(onnx_per_out.values()),
                "per_output_max_abs_diff": onnx_per_out,
                "passed": max(onnx_per_out.values()) < 1e-3,
            },
        },
    }
    if heldout_parity is not None:
        parity_payload["heldout_test_10_samples"] = heldout_parity

    meta_payload: dict[str, Any] = {
        "id": MODEL_ID,
        "model_name": "TigrisDirectorNet",
        "version": int(version),
        "sha256": tflite_sha256,
        "model_file": TFLITE_FP16_FILENAME,
        "backbone": cpu_model.backbone_name,
        "taxonomy_version": "1.0",
        "checkpoint_epoch": int(ckpt_info.get("epoch", 0)),
        "checkpoint_val_loss": float(ckpt_info.get("val_loss", 0.0)),
        "inputs": {
            "image": {
                "shape": [1, 3, 224, 224],
                "dtype": "float32",
                "range": [0.0, 1.0],
                "color_space": "RGB_NCHW",
            },
            "telemetry": {
                "shape": [1, 7],
                "dtype": "float32",
                "fields": [
                    "sin_pitch",
                    "cos_pitch",
                    "sin_roll",
                    "cos_roll",
                    "log2_zoom_ratio",
                    "subject_group_code_norm",
                    "shot_scale_hint",
                ],
            },
        },
        "outputs": {
            "scene_logits": {"shape": [1, len(SCENE_CLASSES)], "dtype": "float32"},
            "shot_scale_logits": {"shape": [1, len(SHOT_SCALE_CLASSES)], "dtype": "float32"},
            "pose_logits": {"shape": [1, len(POSE_CLASSES)], "dtype": "float32"},
            "filter_logits": {"shape": [1, len(FILTER_CLASSES)], "dtype": "float32"},
            "camera_reg": {
                "shape": [1, 6],
                "dtype": "float32",
                "fields": [
                    "delta_pitch_deg",
                    "delta_roll_deg",
                    "delta_zoom_log2",
                    "anchor_cx",
                    "anchor_cy",
                    "anchor_h",
                ],
            },
            "anchor_heatmap": {
                "shape": [1, ANCHOR_HEATMAP_DIM],
                "grid": [HEATMAP_GRID, HEATMAP_GRID],
                "dtype": "float32",
            },
            "affordance_logits": {
                "shape": [1, len(AFFORDANCE_CLASSES)],
                "dtype": "float32",
            },
            "contact_xy": {
                "shape": [1, CONTACT_XY_DIM],
                "dtype": "float32",
                "fields": ["contact_x", "contact_y"],
            },
            "metric_ref_out": {
                "shape": [1, METRIC_REF_OUT_DIM],
                "dtype": "float32",
                "fields": [
                    "ref_class_logits_0..15",
                    "ref_cx",
                    "ref_foot_y",
                    "ref_obs_size",
                    "ref_implied_h_norm",
                    "horizon_norm",
                    "distance_m_norm",
                ],
            },
        },
        "classes": {
            "scene_classes": list(SCENE_CLASSES),
            "shot_scale_classes": list(SHOT_SCALE_CLASSES),
            "pose_classes": list(POSE_CLASSES),
            "filter_classes": list(FILTER_CLASSES),
            "affordance_classes": list(AFFORDANCE_CLASSES),
            "ref_anchor_classes": list(REF_ANCHOR_CLASSES),
        },
        "artifacts": {
            "tflite_fp16": {
                "path": rel_tflite,
                "bytes": tflite_bytes,
                "size_mb": round(tflite_bytes / 1e6, 4),
                "sha256": tflite_sha256,
            },
            "coreml_fp16": {
                "path": rel_coreml,
                "bytes": coreml_bytes,
                "size_mb": round(coreml_bytes / 1e6, 4),
            },
        },
        "parity_vs_pytorch_fp32": parity_payload,
        "latency_benchmark": latency_bench,
    }

    meta_path = out_dir / META_FILENAME
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    export_report_payload = {
        "id": MODEL_ID,
        "version": int(version),
        "sha256": tflite_sha256,
        "backbone": cpu_model.backbone_name,
        "output_dir": "export/out",
        "tflite_path": rel_tflite,
        "coreml_path": rel_coreml,
        "tflite_bytes": tflite_bytes,
        "coreml_bytes": coreml_bytes,
    }
    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(export_report_payload, indent=2) + "\n", encoding="utf-8")

    LOGGER.info(
        "Release bundle exported (v%d) -> TFLite=%.2fMB (sha256=%s...) | CoreML=%.2fMB | smoke_diff=%.5f",
        version,
        tflite_bytes / 1e6,
        tflite_sha256[:12],
        coreml_bytes / 1e6,
        max(tf_smoke_diffs.values()),
    )
    return meta_payload


def _load_model_and_meta(
    backbone: str = DEFAULT_BACKBONE,
    checkpoint: str | Path | None = None,
    pretrained: bool = False,
) -> tuple[TigrisDirectorNet, dict[str, Any]]:
    """Instantiate TigrisDirectorNet from `.pt`/`.pth` or portable `.npz` and return `(model, checkpoint_meta)`."""
    ensure_ssl_certs()
    ckpt_meta: dict[str, Any] = {}
    resolved_backbone = backbone
    state_dict: dict[str, torch.Tensor] | None = None

    if checkpoint is not None:
        state_dict, resolved_backbone, ckpt_meta = load_weights_payload(checkpoint, backbone)

    model = TigrisDirectorNet(backbone_name=resolved_backbone, pretrained=pretrained)
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, ckpt_meta


def load_model_for_export(
    backbone: str = DEFAULT_BACKBONE,
    checkpoint: str | Path | None = None,
    pretrained: bool = False,
) -> TigrisDirectorNet:
    """Instantiate TigrisDirectorNet and optionally load weights from a `.pt`/`.pth` or `.npz` file."""
    model, _ = _load_model_and_meta(
        backbone=backbone,
        checkpoint=checkpoint,
        pretrained=pretrained,
    )
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR / BEST_CHECKPOINT_FILENAME,
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--version", type=int, default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--save-portable-npz",
        type=Path,
        default=None,
        help=f"Optional path to also write portable FP16 weights (e.g. export/out/{PORTABLE_V3_NPZ_FILENAME})",
    )
    parser.add_argument("--portable-npz-only", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "out",
    )
    args = parser.parse_args(argv)

    ckpt_arg: Path | None = None
    if args.checkpoint is not None and args.checkpoint.is_file():
        ckpt_arg = args.checkpoint
    elif (
        args.checkpoint is not None
        and args.checkpoint.name == BEST_CHECKPOINT_FILENAME
        and PORTABLE_V3_NPZ_PATH.is_file()
    ):
        ckpt_arg = PORTABLE_V3_NPZ_PATH

    model, ckpt_meta = _load_model_and_meta(
        backbone=args.backbone,
        checkpoint=ckpt_arg,
        pretrained=args.pretrained,
    )
    if args.save_portable_npz is not None:
        export_portable_weights_npz(
            ckpt_arg if ckpt_arg is not None else model,
            output_path=args.save_portable_npz,
            backbone=model.backbone_name,
            version=args.version,
        )
    if args.portable_npz_only:
        return

    export_release_bundle(
        model=model,
        output_dir=args.output_dir,
        version=args.version,
        checkpoint_meta=ckpt_meta,
        data_dir=args.data_dir if args.data_dir.is_dir() else None,
    )
    LOGGER.info("Finished exporting release bundle into %s", os.fspath(args.output_dir))


if __name__ == "__main__":
    main()
