# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "pillow",
# ]
# ///
"""Process raw pose line-art JPGs and filter sample image into TIGRIS CAM assets."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_RAW_DIR = Path(
    "/Users/loc.nguyen2/.gemini/antigravity/brain/9c6b3e60-dc56-4619-8e16-2458ab680afb/scratch/pose_raw"
)
ALPHA_NOISE_THRESHOLD = 40
BBOX_PADDING_RATIO = 0.04
TARGET_POSE_HEIGHT = 1280
SAMPLE_SIZE = 256
SAMPLE_JPEG_QUALITY = 90


@dataclass(frozen=True)
class PoseSpec:
    pose_id: str
    category: str
    display_name_vi: str

    @property
    def raw_filename(self) -> str:
        return f"{self.pose_id}.jpg"

    @property
    def asset_filename(self) -> str:
        return f"{self.pose_id}.png"


POSE_SPECS: tuple[PoseSpec, ...] = (
    PoseSpec("her_standing_hip", "HER", "Đứng nghiêng"),
    PoseSpec("her_sitting_ledge", "HER", "Ngồi thả chân"),
    PoseSpec("her_look_back", "HER", "Ngoái lại"),
    PoseSpec("him_hands_pocket", "HIM", "Tay túi quần"),
    PoseSpec("him_sitting_steps", "HIM", "Ngồi bậc thềm"),
    PoseSpec("duo_holding_hands", "DUO", "Nắm tay"),
    PoseSpec("duo_lean_shoulder", "DUO", "Tựa vai"),
    PoseSpec("crew_three_standing", "CREW", "Nhóm 3 người"),
)


def convert_pose_to_rgba(raw_path: Path) -> Image.Image:
    """Convert black-background line art to pure-white RGBA with luminance alpha."""
    luma_img = Image.open(raw_path).convert("L")
    luma = np.asarray(luma_img, dtype=np.uint8)
    alpha = np.where(luma < ALPHA_NOISE_THRESHOLD, 0, luma).astype(np.uint8)

    nonzero_y, nonzero_x = np.nonzero(alpha > 0)
    if nonzero_x.size == 0 or nonzero_y.size == 0:
        raise ValueError(f"Pose image has no pixels above threshold {ALPHA_NOISE_THRESHOLD}: {raw_path}")

    img_h, img_w = alpha.shape
    min_x = int(nonzero_x.min())
    max_x = int(nonzero_x.max()) + 1
    min_y = int(nonzero_y.min())
    max_y = int(nonzero_y.max()) + 1

    box_w = max_x - min_x
    box_h = max_y - min_y
    pad_x = max(1, round(box_w * BBOX_PADDING_RATIO))
    pad_y = max(1, round(box_h * BBOX_PADDING_RATIO))

    crop_x0 = max(0, min_x - pad_x)
    crop_y0 = max(0, min_y - pad_y)
    crop_x1 = min(img_w, max_x + pad_x)
    crop_y1 = min(img_h, max_y + pad_y)

    cropped_alpha = alpha[crop_y0:crop_y1, crop_x0:crop_x1]
    crop_h, crop_w = cropped_alpha.shape

    rgba = np.empty((crop_h, crop_w, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 255
    rgba[..., 2] = 255
    rgba[..., 3] = cropped_alpha

    target_w = max(1, round(crop_w * (TARGET_POSE_HEIGHT / float(crop_h))))
    pil_rgba = Image.fromarray(rgba, mode="RGBA")
    resized = pil_rgba.resize((target_w, TARGET_POSE_HEIGHT), Image.Resampling.LANCZOS)

    # Ensure RGB channels remain pure white after resampling.
    resized_arr = np.asarray(resized, dtype=np.uint8).copy()
    resized_arr[..., 0] = 255
    resized_arr[..., 1] = 255
    resized_arr[..., 2] = 255
    return Image.fromarray(resized_arr, mode="RGBA")


def process_filter_sample(raw_path: Path, dst_path: Path) -> tuple[int, int]:
    """Center-crop to square and resize filter sample to 256x256 JPEG quality 90."""
    with Image.open(raw_path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        cropped = rgb.crop((left, top, left + side, top + side))
        resized = cropped.resize((SAMPLE_SIZE, SAMPLE_SIZE), Image.Resampling.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(dst_path, format="JPEG", quality=SAMPLE_JPEG_QUALITY, optimize=True)
        return resized.size


def run(raw_dir: Path, repo_root: Path) -> None:
    shared_poses_dir = repo_root / "shared-spec" / "poses"
    assets_poses_dir = repo_root / "app" / "src" / "main" / "assets" / "poses"
    assets_samples_dir = repo_root / "app" / "src" / "main" / "assets" / "samples"

    shared_poses_dir.mkdir(parents=True, exist_ok=True)
    assets_poses_dir.mkdir(parents=True, exist_ok=True)
    assets_samples_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, str]] = []
    for spec in POSE_SPECS:
        raw_path = raw_dir / spec.raw_filename
        if not raw_path.is_file():
            raise FileNotFoundError(f"Missing raw pose input: {raw_path}")

        processed = convert_pose_to_rgba(raw_path)
        shared_png = shared_poses_dir / spec.asset_filename
        asset_png = assets_poses_dir / spec.asset_filename
        processed.save(shared_png, format="PNG", optimize=True)
        shutil.copy2(shared_png, asset_png)

        manifest_entries.append(
            {
                "id": spec.pose_id,
                "category": spec.category,
                "display_name_vi": spec.display_name_vi,
                "asset": spec.asset_filename,
            }
        )
        print(f"pose {spec.pose_id}: {processed.size[0]}x{processed.size[1]} -> {shared_png}")

    shared_json = shared_poses_dir / "poses.json"
    asset_json = assets_poses_dir / "poses.json"
    json_text = json.dumps(manifest_entries, ensure_ascii=False, indent=2) + "\n"
    shared_json.write_text(json_text, encoding="utf-8")
    shutil.copy2(shared_json, asset_json)
    print(f"manifest: {len(manifest_entries)} poses -> {shared_json}")

    raw_sample = raw_dir / "filter_sample.jpg"
    if not raw_sample.is_file():
        raise FileNotFoundError(f"Missing raw filter sample: {raw_sample}")
    dst_sample = assets_samples_dir / "filter_sample.jpg"
    sample_size = process_filter_sample(raw_sample, dst_sample)
    print(f"filter_sample: {sample_size[0]}x{sample_size[1]} -> {dst_sample}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    args = parser.parse_args()
    run(raw_dir=args.raw_dir, repo_root=args.repo_root)


if __name__ == "__main__":
    main()
