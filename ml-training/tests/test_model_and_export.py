"""Stage 1 smoke gate and unit tests for taxonomy_v1, TigrisDirectorNet, and model export."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path

import certifi

try:
    import coremltools as ct
except ImportError:
    ct = None  # type: ignore[assignment]

import numpy as np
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

from common.timing import ElapsedFormatter, ensure_ssl_certs
from export.export_models import (
    COREML_FILENAME,
    META_FILENAME,
    ONNX_FILENAME,
    TFLITE_FILENAME,
    TFLITE_FP16_FILENAME,
    compute_path_bytes,
    compute_sha256_hex,
    export_all,
    export_release_bundle,
    verify_tflite_header,
)
from models.tigris_director_net import (
    FILTER_CLASSES,
    METRIC_REF_OUT_DIM,
    OUTPUT_NAMES,
    POSE_CLASSES,
    POSE_SHOT_SCALE_INDICES,
    REF_ANCHOR_CLASSES,
    SCENE_CLASSES,
    SHOT_SCALE_CLASSES,
    ExportWrapper,
    TigrisDirectorNet,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_EXPORT_DIR = Path("/tmp/tigris_smoke_export")
MAX_ARTIFACT_BYTES = 15 * 1024 * 1024
MAX_PARITY_DIFF = 5e-2


def test_taxonomy_v1_matches_spec_and_poses_json() -> None:
    taxonomy_path = REPO_ROOT / "shared-spec" / "poses" / "taxonomy_v1.json"
    poses_json_path = REPO_ROOT / "shared-spec" / "poses" / "poses.json"

    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    base_poses = json.loads(poses_json_path.read_text(encoding="utf-8"))

    assert tuple(taxonomy["scene_classes"]) == SCENE_CLASSES
    assert tuple(taxonomy["filters"]) == FILTER_CLASSES
    assert tuple(taxonomy["shot_scales"].keys()) == SHOT_SCALE_CLASSES
    assert taxonomy["shot_scales"]["FULL_BODY"]["zoom_range"] == [0.5, 1.1]
    assert taxonomy["shot_scales"]["HALF_BODY"]["zoom_range"] == [1.1, 1.8]
    assert taxonomy["shot_scales"]["PORTRAIT_CLOSEUP"]["zoom_range"] == [1.6, 3.0]

    poses = taxonomy["poses"]
    assert len(poses) == 104
    assert len(SCENE_CLASSES) == 22
    assert len(REF_ANCHOR_CLASSES) == 16
    assert tuple(p["id"] for p in poses) == POSE_CLASSES
    assert [p["index"] for p in poses] == list(range(104))
    assert tuple(SHOT_SCALE_CLASSES.index(p["shot_scale"]) for p in poses) == POSE_SHOT_SCALE_INDICES

    for idx, base in enumerate(base_poses):
        assert poses[idx]["id"] == base["id"]
        assert poses[idx]["category"] == base["category"]
        assert poses[idx]["display_name_vi"] == base["display_name_vi"]
        if idx < 8:
            assert poses[idx]["shot_scale"] == "FULL_BODY"
        if "shot_scale" in base:
            assert poses[idx]["shot_scale"] == base["shot_scale"]

    scene_set = set(SCENE_CLASSES)
    for pose in poses:
        assert pose["category"] in {"HER", "HIM", "DUO", "CREW"}
        assert pose["shot_scale"] in SHOT_SCALE_CLASSES
        assert len(pose["ideal_zoom_range"]) == 2
        assert pose["ideal_zoom_range"][0] < pose["ideal_zoom_range"][1]
        assert len(pose["ideal_pitch_range_deg"]) == 2
        assert pose["ideal_pitch_range_deg"][0] < pose["ideal_pitch_range_deg"][1]
        assert set(pose["compatible_scenes"]).issubset(scene_set)
        assert len(pose["compatible_scenes"]) >= 1

        anchor = pose["default_anchor"]
        assert set(anchor.keys()) == {"cx", "cy", "h"}
        assert 0.0 < anchor["cx"] < 1.0
        assert 0.0 < anchor["cy"] < 1.0
        assert 0.0 < anchor["h"] <= 1.0

        assert len(pose["skeleton_points"]) >= 1
        for subject in pose["skeleton_points"]:
            assert "head" in subject
            for joint, coords in subject.items():
                assert len(coords) == 2, f"{pose['id']} joint {joint} must have 2 coords"
                assert 0.0 <= coords[0] <= 1.0
                assert 0.0 <= coords[1] <= 1.0


def test_timing_formatter_and_ensure_ssl_certs() -> None:
    ca_path = ensure_ssl_certs()
    expected = certifi.where()
    assert ca_path == expected
    assert os.environ["SSL_CERT_FILE"] == expected
    assert os.environ["REQUESTS_CA_BUNDLE"] == expected
    assert Path(ca_path).is_file()

    formatter = ElapsedFormatter(start_time=0.0)
    record = logging.LogRecord(
        name="tigris.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert re.match(r"^\[\+\d{2,}:\d{2}\] \[INFO\] tigris\.test: hello$", formatted)


def test_tigris_director_net_outputs_and_telemetry_dropout() -> None:
    torch.manual_seed(7)
    model = TigrisDirectorNet(pretrained=False)
    model.eval()

    image = torch.rand(2, 3, 224, 224, dtype=torch.float32)
    telemetry = torch.tensor(
        [
            [0.1, 0.995, -0.05, 0.998, 0.0, 0.33, 0.5],
            [-0.2, 0.98, 0.1, 0.995, 0.5, 0.67, 1.0],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        outputs = model(image, telemetry)
        wrapped = ExportWrapper(model)(image, telemetry)

    assert outputs["scene_logits"].shape == (2, len(SCENE_CLASSES))
    assert outputs["shot_scale_logits"].shape == (2, 3)
    assert outputs["pose_logits"].shape == (2, len(POSE_CLASSES))
    assert outputs["filter_logits"].shape == (2, 6)
    assert outputs["camera_reg"].shape == (2, 6)
    assert outputs["anchor_heatmap"].shape == (2, 49)
    assert outputs["metric_ref_out"].shape == (2, METRIC_REF_OUT_DIM)
    assert len(wrapped) == len(OUTPUT_NAMES)

    anchors = outputs["camera_reg"][:, 3:]
    assert torch.all(anchors > 0.0) and torch.all(anchors < 1.0)

    for name, tuple_tensor in zip(OUTPUT_NAMES, wrapped):
        assert torch.allclose(outputs[name], tuple_tensor)

    # Verify telemetry dropout zeros conditioning during training when dropout=1.0
    full_drop_model = TigrisDirectorNet(pretrained=False, telemetry_dropout=1.0)
    full_drop_model.load_state_dict(model.state_dict())
    full_drop_model.train()
    for module in full_drop_model.modules():
        if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
            module.eval()

    zero_telemetry = torch.zeros_like(telemetry)
    with torch.no_grad():
        dropped_out = full_drop_model(image, telemetry)
        full_drop_model.eval()
        zero_out = full_drop_model(image, zero_telemetry)
    assert torch.allclose(dropped_out["pose_logits"], zero_out["pose_logits"], atol=1e-5)


def test_smoke_export_all_formats_parity_and_sizes() -> None:
    shutil.rmtree(SMOKE_EXPORT_DIR, ignore_errors=True)
    SMOKE_EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    model = TigrisDirectorNet(pretrained=False).eval()
    wrapper = ExportWrapper(model).eval()

    report = export_all(model, SMOKE_EXPORT_DIR)

    onnx_path = SMOKE_EXPORT_DIR / ONNX_FILENAME
    tflite_path = SMOKE_EXPORT_DIR / TFLITE_FILENAME
    coreml_path = SMOKE_EXPORT_DIR / COREML_FILENAME

    assert onnx_path.is_file()
    assert tflite_path.is_file()

    assert 0 < report.onnx_bytes < MAX_ARTIFACT_BYTES
    assert 0 < report.tflite_bytes < MAX_ARTIFACT_BYTES
    if ct is not None:
        assert coreml_path.is_dir()
        assert 0 < report.coreml_bytes < MAX_ARTIFACT_BYTES
        assert compute_path_bytes(coreml_path) == report.coreml_bytes
    else:
        assert report.coreml_bytes == 0
        assert report.coreml_path == ""

    rng = np.random.default_rng(123)
    dummy_image_np = rng.uniform(0.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    dummy_telemetry_np = np.array(
        [[0.05, 0.9987, -0.02, 0.9998, 0.0, 0.3333, 0.5]],
        dtype=np.float32,
    )

    with torch.no_grad():
        pt_outputs = [
            t.numpy()
            for t in wrapper(
                torch.from_numpy(dummy_image_np),
                torch.from_numpy(dummy_telemetry_np),
            )
        ]

    # 1. ONNX Runtime parity
    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outputs = ort_session.run(
        list(OUTPUT_NAMES),
        {"image": dummy_image_np, "telemetry": dummy_telemetry_np},
    )
    onnx_diffs = [
        float(np.max(np.abs(pt - ort_out)))
        for pt, ort_out in zip(pt_outputs, ort_outputs)
    ]
    assert max(onnx_diffs) < MAX_PARITY_DIFF, f"ONNX parity exceeded: {onnx_diffs}"

    # 2. TFLite (LiteRT) FP16 parity
    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    for detail in input_details:
        shape = detail["shape"].tolist()
        if "image" in detail["name"] or shape == [1, 3, 224, 224]:
            interpreter.set_tensor(detail["index"], dummy_image_np)
        elif "telemetry" in detail["name"] or shape == [1, 7]:
            interpreter.set_tensor(detail["index"], dummy_telemetry_np)
        else:
            raise AssertionError(f"Unexpected TFLite input: {detail}")

    interpreter.invoke()
    tflite_outputs = [interpreter.get_tensor(detail["index"]) for detail in output_details]
    assert [t.shape for t in tflite_outputs] == [p.shape for p in pt_outputs]
    tflite_diffs = [
        float(np.max(np.abs(pt - tf_out)))
        for pt, tf_out in zip(pt_outputs, tflite_outputs)
    ]
    assert max(tflite_diffs) < MAX_PARITY_DIFF, f"TFLite parity exceeded: {tflite_diffs}"

    # 3. CoreML (.mlpackage) FP16 parity (macOS)
    # Note: camera_reg (index 4) scales pitch by 25.0 deg, so ~2e-3 FP16 MIL diff = ~0.055 deg.
    coreml_diffs = [0.0]
    if ct is not None:
        mlmodel = ct.models.MLModel(str(coreml_path))
        coreml_pred = mlmodel.predict(
            {"image": dummy_image_np, "telemetry": dummy_telemetry_np}
        )
        coreml_outputs = [coreml_pred[name] for name in OUTPUT_NAMES]
        coreml_diffs = [
            float(np.max(np.abs(pt - cm_out)))
            for pt, cm_out in zip(pt_outputs, coreml_outputs)
        ]
        for head_idx, diff in enumerate(coreml_diffs):
            tol = 0.12 if OUTPUT_NAMES[head_idx] == "camera_reg" else MAX_PARITY_DIFF
            assert diff < tol, f"CoreML parity exceeded on {OUTPUT_NAMES[head_idx]}: {coreml_diffs}"

    print(
        f"\n[SMOKE REPORT] backbone={report.backbone} | "
        f"onnx={report.onnx_bytes/1e6:.2f}MB (max_diff={max(onnx_diffs):.6f}) | "
        f"tflite_fp16={report.tflite_bytes/1e6:.2f}MB (max_diff={max(tflite_diffs):.6f}) | "
        f"mlpackage_fp16={report.coreml_bytes/1e6:.2f}MB (max_diff={max(coreml_diffs):.6f})"
    )


def test_release_bundle_writes_version_sha256_and_cleans_temp_onnx(tmp_path: Path) -> None:
    out_dir = tmp_path / "release_out"
    torch.manual_seed(11)
    model = TigrisDirectorNet(pretrained=False).eval()

    meta = export_release_bundle(
        model=model,
        output_dir=out_dir,
        version=2,
        checkpoint_meta={"epoch": 10, "val_loss": 2.95},
        data_dir=None,
    )

    tflite_file = out_dir / TFLITE_FP16_FILENAME
    meta_file = out_dir / META_FILENAME
    report_file = out_dir / "export_report.json"

    assert tflite_file.is_file()
    assert meta_file.is_file()
    assert report_file.is_file()
    assert not (out_dir / ONNX_FILENAME).exists()
    assert verify_tflite_header(tflite_file)

    expected_sha = compute_sha256_hex(tflite_file)
    assert meta["version"] == 2
    assert meta["sha256"] == expected_sha
    assert meta["id"] == "tigris_director_fp16"
    assert meta["parity_vs_pytorch_fp32"]["smoke_input"]["tflite_fp16"]["passed"] is True


def test_adapt_state_dict_warmstarts_100_to_104_poses() -> None:
    from common.paths import adapt_state_dict_for_model

    torch.manual_seed(22)
    model = TigrisDirectorNet(pretrained=False).eval()
    legacy_100_state = {
        k: (v[:100].clone() if k.startswith(("pose_head.2.", "pose_fpn_ref_head.3.", "pose_scene_ruler_head.2.")) else v.clone())
        for k, v in model.state_dict().items()
    }

    warm_adapted = adapt_state_dict_for_model(model, legacy_100_state, pad_new_classes_for_eval=False)
    model.load_state_dict(warm_adapted, strict=True)
    assert torch.allclose(
        warm_adapted["pose_head.2.weight"][100],
        0.5 * (legacy_100_state["pose_head.2.weight"][23] + legacy_100_state["pose_head.2.weight"][33]),
    )
    assert torch.allclose(
        warm_adapted["pose_head.2.weight"][103],
        0.5 * (legacy_100_state["pose_head.2.weight"][22] + legacy_100_state["pose_head.2.weight"][85]),
    )

    eval_adapted = adapt_state_dict_for_model(model, legacy_100_state, pad_new_classes_for_eval=True)
    assert torch.all(eval_adapted["pose_head.2.bias"][100:] == -20.0)
    assert torch.all(eval_adapted["pose_head.2.weight"][100:] == 0.0)

