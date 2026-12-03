"""Cross-platform path resolution and portable weight archive helpers for TIGRIS ML."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ML_TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_TRAINING_ROOT.parent
SHARED_MAC_ML_ROOT = Path("/Users/loc.nguyen2/AndroidStudioProjects/TIGRISCAM/ml-training")
PORTABLE_V3_NPZ_FILENAME = "tigris_director_v3_fp16.npz"
PORTABLE_V3_NPZ_PATH = ML_TRAINING_ROOT / "export" / "out" / PORTABLE_V3_NPZ_FILENAME

_ENV_VAR_BY_SUBDIR: dict[str, str] = {
    "data": "TIGRIS_ML_DATA_DIR",
    "checkpoints": "TIGRIS_ML_CHECKPOINT_DIR",
}


def resolve_ml_dir(
    subdir: str,
    *,
    platform_name: str | None = None,
    shared_mac_root: Path = SHARED_MAC_ML_ROOT,
) -> Path:
    """Resolve `ml-training/<subdir>` across Windows, Linux, and macOS git worktrees.

    Priority:
    1. Explicit `TIGRIS_ML_DATA_DIR` / `TIGRIS_ML_CHECKPOINT_DIR` environment variable if set.
    2. On non-Windows (`sys.platform != 'win32'`), shared macOS repo directory if it exists.
    3. Local `ML_TRAINING_ROOT / subdir` (native default on Windows `C:\\...\\ml-training\\<subdir>`).
    """
    env_key = _ENV_VAR_BY_SUBDIR.get(subdir, f"TIGRIS_ML_{subdir.upper()}_DIR")
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return Path(env_val).expanduser()

    active_platform = sys.platform if platform_name is None else platform_name
    if active_platform != "win32":
        shared_candidate = shared_mac_root / subdir
        if shared_candidate.exists():
            return shared_candidate

    return ML_TRAINING_ROOT / subdir


def save_state_dict_as_fp16_npz(
    state_dict: dict[str, torch.Tensor],
    output_path: str | Path,
    *,
    backbone: str,
    version: int = 3,
    epoch: int = 0,
    val_loss: float = 0.0,
) -> Path:
    """Serialize a PyTorch `state_dict` into a compact, pickle-free FP16 `.npz` archive."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "__meta__backbone": np.asarray(str(backbone)),
        "__meta__version": np.asarray(int(version), dtype=np.int64),
        "__meta__epoch": np.asarray(int(epoch), dtype=np.int64),
        "__meta__val_loss": np.asarray(float(val_loss), dtype=np.float32),
    }
    for key, tensor in state_dict.items():
        cpu_t = tensor.detach().cpu()
        if cpu_t.is_floating_point():
            arrays[key] = cpu_t.to(torch.float16).numpy()
        else:
            arrays[key] = cpu_t.numpy()

    np.savez_compressed(out_path, **arrays)
    return out_path


def load_weights_payload(
    weights_path: str | Path,
    default_backbone: str,
) -> tuple[dict[str, torch.Tensor], str, dict[str, Any]]:
    """Load `(state_dict_fp32, backbone_name, metadata)` from either `.pt`/`.pth` or `.npz`."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model weights file not found: {path}")

    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            files = set(archive.files)
            backbone = (
                str(archive["__meta__backbone"].item())
                if "__meta__backbone" in files
                else default_backbone
            )
            meta: dict[str, Any] = {}
            if "__meta__version" in files:
                meta["version"] = int(archive["__meta__version"].item())
            if "__meta__epoch" in files:
                meta["epoch"] = int(archive["__meta__epoch"].item())
            if "__meta__val_loss" in files:
                meta["val_loss"] = float(archive["__meta__val_loss"].item())

            state_dict: dict[str, torch.Tensor] = {}
            for key in archive.files:
                if key.startswith("__meta__"):
                    continue
                tensor = torch.from_numpy(archive[key])
                if tensor.is_floating_point():
                    tensor = tensor.to(torch.float32)
                state_dict[key] = tensor
        return state_dict, backbone, meta

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        backbone = str(ckpt.get("backbone", default_backbone))
        raw_state = ckpt["model_state_dict"]
        meta = {
            "epoch": int(ckpt.get("epoch", 0)),
            "val_loss": float(ckpt.get("val_loss", 0.0)),
        }
    else:
        backbone = default_backbone
        raw_state = ckpt
        meta = {}

    state_dict = {
        key: (val.detach().cpu().to(torch.float32) if val.is_floating_point() else val.detach().cpu())
        for key, val in raw_state.items()
    }
    return state_dict, backbone, meta
