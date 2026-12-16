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
DEFAULT_RAW_V2_DIR = Path(
    "/Users/loc.nguyen2/.gemini/antigravity/brain/9c6b3e60-dc56-4619-8e16-2458ab680afb/scratch/pose_raw_v2"
)
DEFAULT_RAW_V3_DIR = Path(
    "/Users/loc.nguyen2/.gemini/antigravity/brain/504a2e4d-c09f-4a38-85f6-f190f3fa139d/scratch/pose_raw_v3"
)
DEFAULT_RAW_V4_DIR = Path(
    "/Users/loc.nguyen2/.gemini/antigravity/brain/504a2e4d-c09f-4a38-85f6-f190f3fa139d/scratch/pose_raw_v4"
)
DEFAULT_RAW_V5_DIR = Path(
    "/Users/loc.nguyen2/.gemini/antigravity/brain/504a2e4d-c09f-4a38-85f6-f190f3fa139d/scratch/pose_raw_v5"
)
DEFAULT_RAW_V6_DIR = Path(
    "/Users/loc.nguyen2/.gemini/antigravity/brain/504a2e4d-c09f-4a38-85f6-f190f3fa139d/scratch/pose_raw_v6"
)
DEFAULT_RAW_V7_DIR = Path(
    "/Users/loc.nguyen2/.gemini/antigravity/brain/de42be05-5b2b-46ee-b275-ae624e50ae4e/scratch/pose_raw_v7"
)
ALPHA_NOISE_THRESHOLD = 40
BBOX_PADDING_RATIO = 0.04
TARGET_POSE_HEIGHT = 1280
SAMPLE_SIZE = 256
SAMPLE_JPEG_QUALITY = 90
ALLOWED_SHOT_SCALES = frozenset({"FULL_BODY", "HALF_BODY", "PORTRAIT_CLOSEUP"})


@dataclass(frozen=True)
class PoseSpec:
    pose_id: str
    category: str
    shot_scale: str
    display_name_vi: str

    @property
    def raw_filename(self) -> str:
        return f"{self.pose_id}.jpg"

    @property
    def asset_filename(self) -> str:
        return f"{self.pose_id}.png"


POSE_SPECS: tuple[PoseSpec, ...] = (
    PoseSpec("her_standing_hip", "HER", "FULL_BODY", "Đứng nghiêng"),
    PoseSpec("her_sitting_ledge", "HER", "FULL_BODY", "Ngồi thả chân"),
    PoseSpec("her_look_back", "HER", "FULL_BODY", "Ngoái lại"),
    PoseSpec("him_hands_pocket", "HIM", "FULL_BODY", "Tay túi quần"),
    PoseSpec("him_sitting_steps", "HIM", "FULL_BODY", "Ngồi bậc thềm"),
    PoseSpec("duo_holding_hands", "DUO", "FULL_BODY", "Nắm tay"),
    PoseSpec("duo_lean_shoulder", "DUO", "FULL_BODY", "Tựa vai"),
    PoseSpec("crew_three_standing", "CREW", "FULL_BODY", "Nhóm 3 người"),
    PoseSpec("her_cafe_chin_rest", "HER", "HALF_BODY", "Chống cằm bàn cafe"),
    PoseSpec("her_balcony_lean", "HER", "HALF_BODY", "Tựa lan can"),
    PoseSpec("her_portrait_side_glow", "HER", "PORTRAIT_CLOSEUP", "Chân dung góc nghiêng"),
    PoseSpec("her_portrait_hand_hair", "HER", "PORTRAIT_CLOSEUP", "Chân dung vuốt tóc"),
    PoseSpec("him_cafe_lean_forward", "HIM", "HALF_BODY", "Ngồi tựa bàn"),
    PoseSpec("him_railing_look_away", "HIM", "HALF_BODY", "Tựa lan can nhìn xa"),
    PoseSpec("him_portrait_three_quarter", "HIM", "PORTRAIT_CLOSEUP", "Chân dung nam 3/4"),
    PoseSpec("duo_halfbody_embrace", "DUO", "HALF_BODY", "Cặp đôi bán thân"),
    PoseSpec("duo_portrait_cheek", "DUO", "PORTRAIT_CLOSEUP", "Chân dung đôi cận mặt"),
    PoseSpec("crew_table_toast", "CREW", "HALF_BODY", "Nhóm ngồi bàn"),
    PoseSpec("her_tree_pole_lean", "HER", "FULL_BODY", "Tựa gốc cây / cột"),
    PoseSpec("him_tree_pole_lean", "HIM", "FULL_BODY", "Tựa cột / gốc cây"),
    PoseSpec("her_low_angle_stride", "HER", "FULL_BODY", "Sải bước góc thấp"),
    PoseSpec("him_low_angle_stride", "HIM", "FULL_BODY", "Bước dài góc thấp"),
    PoseSpec("her_pov_hand_reach", "HER", "HALF_BODY", "Vươn tay chiều sâu"),
    PoseSpec("her_high_angle_look_up", "HER", "HALF_BODY", "Ngước nhìn góc cao"),
    PoseSpec("him_wall_depth_lean", "HIM", "FULL_BODY", "Tựa tường chiều sâu"),
    PoseSpec("duo_pov_follow_me", "DUO", "FULL_BODY", "Nắm tay dẫn lối"),
    PoseSpec("her_cafe_hold_cup", "HER", "HALF_BODY", "Cầm ly cafe"),
    PoseSpec("him_cafe_hold_cup", "HIM", "HALF_BODY", "Nam cầm ly"),
    PoseSpec("her_doorway_peek_lean", "HER", "FULL_BODY", "Tựa khung cửa"),
    PoseSpec("him_doorway_frame_lean", "HIM", "FULL_BODY", "Nam tựa cửa"),
    PoseSpec("her_reading_book_cafe", "HER", "HALF_BODY", "Đọc sách cafe"),
    PoseSpec("him_bookstore_browse", "HIM", "HALF_BODY", "Nam xem sách"),
    PoseSpec("her_window_daydream", "HER", "HALF_BODY", "Chống tay cửa sổ"),
    PoseSpec("her_crosswalk_stride", "HER", "FULL_BODY", "Bước qua đường"),
    PoseSpec("him_crosswalk_stride", "HIM", "FULL_BODY", "Nam qua đường"),
    PoseSpec("her_motorbike_hip_lean", "HER", "FULL_BODY", "Tựa bên xe"),
    PoseSpec("him_motorbike_sit_cool", "HIM", "FULL_BODY", "Ngồi yên xe"),
    PoseSpec("her_street_bag_ootd", "HER", "FULL_BODY", "Dáng OOTD phố"),
    PoseSpec("him_jacket_over_shoulder", "HIM", "FULL_BODY", "Khoác áo qua vai"),
    PoseSpec("her_wall_cross_legs", "HER", "FULL_BODY", "Tựa tường bắt chéo"),
    PoseSpec("him_arms_crossed_wall", "HIM", "HALF_BODY", "Khoanh tay nam"),
    PoseSpec("her_flower_crouch_touch", "HER", "FULL_BODY", "Ngồi bên hoa"),
    PoseSpec("her_flower_smell_closeup", "HER", "PORTRAIT_CLOSEUP", "Chân dung bên hoa"),
    PoseSpec("her_stairs_sit_knees", "HER", "FULL_BODY", "Ngồi bậc ôm gối"),
    PoseSpec("him_stairs_elbow_knee", "HIM", "FULL_BODY", "Nam ngồi bậc"),
    PoseSpec("her_rooftop_breeze_arms", "HER", "HALF_BODY", "Đón gió tầng cao"),
    PoseSpec("him_rooftop_railing_lean", "HIM", "FULL_BODY", "Nam sân thượng"),
    PoseSpec("her_beach_hat_breeze", "HER", "HALF_BODY", "Giữ vành mũ gió"),
    PoseSpec("her_bench_side_stretch", "HER", "FULL_BODY", "Ngồi ghế duỗi chân"),
    PoseSpec("him_street_crouch_cool", "HIM", "FULL_BODY", "Nam ngồi xổm cool"),
    PoseSpec("her_mirror_phone_ootd", "HER", "HALF_BODY", "Chụp gương OOTD"),
    PoseSpec("him_mirror_casual_fit", "HIM", "HALF_BODY", "Nam chụp gương"),
    PoseSpec("duo_back_to_back_cool", "DUO", "HALF_BODY", "Đôi tựa lưng"),
    PoseSpec("duo_bench_sit_chat", "DUO", "FULL_BODY", "Đôi ngồi ghế"),
    PoseSpec("duo_walking_look_each", "DUO", "FULL_BODY", "Đôi dạo phố"),
    PoseSpec("crew_four_v_formation", "CREW", "FULL_BODY", "Nhóm đội hình V"),
    PoseSpec("her_car_window_portrait", "HER", "HALF_BODY", "Chân dung bên ô tô"),
    PoseSpec("her_car_hood_casual_lean", "HER", "FULL_BODY", "Tựa hông ô tô"),
    PoseSpec("her_bicycle_basket_stand", "HER", "FULL_BODY", "Đứng bên xe đạp hoa"),
    PoseSpec("her_cafe_chair_table_sit", "HER", "FULL_BODY", "Ngồi ghế bàn cafe"),
    PoseSpec("him_car_hood_casual_lean", "HIM", "FULL_BODY", "Nam tựa ô tô"),
    PoseSpec("him_car_window_portrait", "HIM", "HALF_BODY", "Nam bên kính xe"),
    PoseSpec("him_cafe_chair_table_sit", "HIM", "FULL_BODY", "Nam ngồi bàn cafe"),
    PoseSpec("him_sidewalk_stool_coffee", "HIM", "FULL_BODY", "Nam ghế cóc cafe"),
    PoseSpec("her_sidewalk_stool_coffee", "HER", "FULL_BODY", "Nữ ghế cóc cafe"),
    PoseSpec("her_railing_sea_breeze", "HER", "FULL_BODY", "Tựa lan can biển"),
    PoseSpec("her_stairs_walk_up_back", "HER", "FULL_BODY", "Bước bậc ngoái lại"),
    PoseSpec("her_tree_trunk_peek", "HER", "HALF_BODY", "Nép gốc cây nắng"),
    PoseSpec("duo_car_side_lean", "DUO", "FULL_BODY", "Đôi tựa bên ô tô"),
    PoseSpec("duo_cafe_table_chat", "DUO", "HALF_BODY", "Đôi trò chuyện cafe"),
    PoseSpec("duo_mirror_ootd_selfie", "DUO", "HALF_BODY", "Đôi chụp gương OOTD"),
    PoseSpec("crew_stairs_sit_tier", "CREW", "FULL_BODY", "Nhóm ngồi bậc thang"),
    PoseSpec("her_mirror_standing_ootd", "HER", "FULL_BODY", "Đứng trước gương"),
    PoseSpec("him_mirror_standing_ootd", "HIM", "FULL_BODY", "Nam đứng trước gương"),
    PoseSpec("duo_mirror_standing_ootd", "DUO", "FULL_BODY", "Đôi đứng trước gương"),
    PoseSpec("her_scooter_side_stand_far", "HER", "FULL_BODY", "Đứng cạnh xe máy"),
    PoseSpec("him_scooter_lean_casual", "HIM", "FULL_BODY", "Nam đứng bên xe"),
    PoseSpec("her_courtyard_plant_stand", "HER", "FULL_BODY", "Dáng đứng sân vườn"),
    PoseSpec("duo_sidewalk_stool_chat", "DUO", "FULL_BODY", "Đôi ngồi ghế cóc"),
    PoseSpec("crew_cafe_patio_gather", "CREW", "FULL_BODY", "Nhóm sân vườn cafe"),
    PoseSpec("her_cafe_terrace_mountain_gaze", "HER", "HALF_BODY", "Ngắm núi ban công"),
    PoseSpec("her_mountain_railing_back_look", "HER", "FULL_BODY", "Quay lưng ngắm núi"),
    PoseSpec("her_cafe_garden_chair_chill", "HER", "FULL_BODY", "Ghế vườn cafe chill"),
    PoseSpec("her_cafe_window_cup_daydream", "HER", "HALF_BODY", "Bên ô cửa quán đẹp"),
    PoseSpec("her_floral_branch_gentle_touch", "HER", "FULL_BODY", "Chạm cành hoa lá"),
    PoseSpec("her_bouquet_sun_shield_smile", "HER", "HALF_BODY", "Hoa lá che nắng"),
    PoseSpec("her_hillside_meadow_dress_breeze", "HER", "FULL_BODY", "Dạo đồi gió núi"),
    PoseSpec("duo_mountain_cafe_balcony_chill", "DUO", "FULL_BODY", "Đôi ngắm view núi"),
    PoseSpec("her_xmas_tree_glow_stand", "HER", "FULL_BODY", "Bên cây thông Noel"),
    PoseSpec("her_holiday_cafe_warm_cup", "HER", "HALF_BODY", "Nâng cốc lễ hội"),
    PoseSpec("duo_xmas_lights_close", "DUO", "FULL_BODY", "Đôi đêm Giáng Sinh"),
    PoseSpec("crew_holiday_party_toast", "CREW", "HALF_BODY", "Nhóm tiệc lễ hội"),
    PoseSpec("her_aodai_blossom_branch", "HER", "FULL_BODY", "Áo dài chạm hoa"),
    PoseSpec("her_aodai_graceful_walk", "HER", "FULL_BODY", "Áo dài dạo xuân"),
    PoseSpec("her_aodai_wooden_chair_tea", "HER", "FULL_BODY", "Áo dài thưởng trà"),
    PoseSpec("him_tet_courtyard_stand", "HIM", "FULL_BODY", "Nam áo dài Tết"),
    PoseSpec("duo_tet_aodai_stroll", "DUO", "FULL_BODY", "Đôi áo dài xuân"),
    PoseSpec("crew_tet_family_reunion", "CREW", "FULL_BODY", "Sum vầy Tết"),
    PoseSpec("her_beach_wave_walk_back", "HER", "FULL_BODY", "Dạo sóng biển"),
    PoseSpec("duo_beach_sunset_stroll", "DUO", "FULL_BODY", "Đôi dạo bờ biển"),
    PoseSpec("her_ground_shoe_shadow_step", "HER", "FULL_BODY", "Chụp giày & bóng nắng"),
    PoseSpec("duo_ground_sneakers_touch", "DUO", "FULL_BODY", "Mũi giày đôi chạm nhau"),
    PoseSpec("crew_ground_shoe_circle", "CREW", "FULL_BODY", "Vòng tròn giày nhóm"),
    PoseSpec("her_sky_lookup_canopy_reach", "HER", "HALF_BODY", "Ngước trời chạm nắng"),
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


def find_raw_pose_path(raw_dirs: tuple[Path, ...], raw_filename: str) -> Path:
    """Resolve a raw pose JPG across the configured raw input directories."""
    for directory in raw_dirs:
        candidate = directory / raw_filename
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(d / raw_filename) for d in raw_dirs)
    raise FileNotFoundError(f"Missing raw pose input (checked: {searched})")


def validate_specs_against_taxonomy(taxonomy_path: Path) -> None:
    """Verify POSE_SPECS matches shared-spec/poses/taxonomy_v1.json order and metadata."""
    if not taxonomy_path.is_file():
        return
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    taxonomy_poses = taxonomy.get("poses", [])
    if len(taxonomy_poses) != len(POSE_SPECS):
        raise ValueError(
            f"POSE_SPECS length ({len(POSE_SPECS)}) != taxonomy poses length ({len(taxonomy_poses)})"
        )
    for expected_index, (spec, tax_entry) in enumerate(zip(POSE_SPECS, taxonomy_poses)):
        if tax_entry.get("index") != expected_index:
            raise ValueError(
                f"Taxonomy index mismatch for {spec.pose_id}: expected {expected_index}, got {tax_entry.get('index')}"
            )
        if tax_entry.get("id") != spec.pose_id:
            raise ValueError(
                f"Pose order mismatch at index {expected_index}: spec={spec.pose_id}, taxonomy={tax_entry.get('id')}"
            )
        if tax_entry.get("category") != spec.category:
            raise ValueError(
                f"Category mismatch for {spec.pose_id}: spec={spec.category}, taxonomy={tax_entry.get('category')}"
            )
        if tax_entry.get("shot_scale") != spec.shot_scale:
            raise ValueError(
                f"Shot scale mismatch for {spec.pose_id}: spec={spec.shot_scale}, taxonomy={tax_entry.get('shot_scale')}"
            )
        if spec.shot_scale not in ALLOWED_SHOT_SCALES:
            raise ValueError(f"Unsupported shot_scale '{spec.shot_scale}' for {spec.pose_id}")
        if tax_entry.get("display_name_vi") != spec.display_name_vi:
            raise ValueError(
                f"Display name mismatch for {spec.pose_id}: spec={spec.display_name_vi}, taxonomy={tax_entry.get('display_name_vi')}"
            )


def run(
    raw_dir: Path,
    raw_v2_dir: Path,
    repo_root: Path,
    raw_v3_dir: Path = DEFAULT_RAW_V3_DIR,
    raw_v4_dir: Path = DEFAULT_RAW_V4_DIR,
    raw_v5_dir: Path = DEFAULT_RAW_V5_DIR,
    raw_v6_dir: Path = DEFAULT_RAW_V6_DIR,
    raw_v7_dir: Path = DEFAULT_RAW_V7_DIR,
) -> None:
    shared_poses_dir = repo_root / "shared-spec" / "poses"
    assets_poses_dir = repo_root / "app" / "src" / "main" / "assets" / "poses"
    assets_samples_dir = repo_root / "app" / "src" / "main" / "assets" / "samples"

    validate_specs_against_taxonomy(shared_poses_dir / "taxonomy_v1.json")

    shared_poses_dir.mkdir(parents=True, exist_ok=True)
    assets_poses_dir.mkdir(parents=True, exist_ok=True)

    raw_dirs = (raw_v7_dir, raw_v6_dir, raw_v5_dir, raw_v4_dir, raw_v3_dir, raw_v2_dir, raw_dir)
    manifest_entries: list[dict[str, str]] = []
    for spec in POSE_SPECS:
        shared_png = shared_poses_dir / spec.asset_filename
        asset_png = assets_poses_dir / spec.asset_filename
        try:
            raw_path = find_raw_pose_path(raw_dirs, spec.raw_filename)
            processed = convert_pose_to_rgba(raw_path)
            processed.save(shared_png, format="PNG", optimize=True)
            shutil.copy2(shared_png, asset_png)
            size_str = f"{processed.size[0]}x{processed.size[1]}"
        except FileNotFoundError:
            if not shared_png.is_file():
                raise
            shutil.copy2(shared_png, asset_png)
            with Image.open(shared_png) as existing_img:
                size_str = f"{existing_img.size[0]}x{existing_img.size[1]} (cached)"

        manifest_entries.append(
            {
                "id": spec.pose_id,
                "category": spec.category,
                "shot_scale": spec.shot_scale,
                "display_name_vi": spec.display_name_vi,
                "asset": spec.asset_filename,
            }
        )
        print(f"pose {spec.pose_id}: {size_str} -> {shared_png}")

    shared_json = shared_poses_dir / "poses.json"
    asset_json = assets_poses_dir / "poses.json"
    json_text = json.dumps(manifest_entries, ensure_ascii=False, indent=2) + "\n"
    shared_json.write_text(json_text, encoding="utf-8")
    shutil.copy2(shared_json, asset_json)
    print(f"manifest: {len(manifest_entries)} poses -> {shared_json}")

    raw_sample = raw_dir / "filter_sample.jpg"
    dst_sample = assets_samples_dir / "filter_sample.jpg"
    if not dst_sample.is_file():
        if not raw_sample.is_file():
            raise FileNotFoundError(f"Missing raw filter sample: {raw_sample}")
        sample_size = process_filter_sample(raw_sample, dst_sample)
        print(f"filter_sample: {sample_size[0]}x{sample_size[1]} -> {dst_sample}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--raw-v2-dir", type=Path, default=DEFAULT_RAW_V2_DIR)
    parser.add_argument("--raw-v3-dir", type=Path, default=DEFAULT_RAW_V3_DIR)
    parser.add_argument("--raw-v4-dir", type=Path, default=DEFAULT_RAW_V4_DIR)
    parser.add_argument("--raw-v5-dir", type=Path, default=DEFAULT_RAW_V5_DIR)
    parser.add_argument("--raw-v6-dir", type=Path, default=DEFAULT_RAW_V6_DIR)
    parser.add_argument("--raw-v7-dir", type=Path, default=DEFAULT_RAW_V7_DIR)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    args = parser.parse_args()
    run(
        raw_dir=args.raw_dir,
        raw_v2_dir=args.raw_v2_dir,
        repo_root=args.repo_root,
        raw_v3_dir=args.raw_v3_dir,
        raw_v4_dir=args.raw_v4_dir,
        raw_v5_dir=args.raw_v5_dir,
        raw_v6_dir=args.raw_v6_dir,
        raw_v7_dir=args.raw_v7_dir,
    )


if __name__ == "__main__":
    main()
