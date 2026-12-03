# TIGRIS CAM — On-Device AI Director Training & Local Media Ingestion (`v3`)

Pipeline huấn luyện, tổng hợp dữ liệu bối cảnh Việt Nam (`vietnam_open`), nhập video TikTok / ảnh tham khảo cục bộ (`.mp4`, `.mov`, `.jpg`, `.png`), đánh giá benchmark có khoảng tin cậy Bootstrap 95% (`1,000` lần lặp), và xuất mô hình **`TigrisDirectorNet v3`** sang **FP16 LiteRT (`.tflite`)** & **CoreML (`.mlpackage`)**.

Training, Vietnam scene curation (`vietnam_open`), turnkey local TikTok video / Google Images folder ingestion CLI, 1,000-bootstrap benchmark suite, and FP16 `.tflite` / `.mlpackage` exporter for **`TigrisDirectorNet v3`**.

---

## 1. Hướng dẫn Tiếng Việt (Vietnamese Guide)

### 1.1. Cài đặt môi trường (Setup)

**macOS (Apple Silicon M1/M2/M3/M4 — zsh/bash):**
```bash
cd ml-training
uv sync
```

**Windows (PowerShell):**
```powershell
cd ml-training
uv sync
```

> **Lưu ý bảo mật Git:** Thư mục `ml-training/data/`, `ml-training/checkpoints/`, các file `.pt` và `.onnx` đã được `.gitignore` tự động bỏ qua để không đẩy dữ liệu thô hoặc trọng số nặng lên Git.

---

### 1.2. Nạp video TikTok (`.mp4`/`.mov`) & thư mục ảnh mẫu Google Images của riêng bạn

Không cần cào trực tiếp các trang chặn bot/CAPTCHA: bạn chỉ cần tải video hướng dẫn tạo dáng từ TikTok (`.mp4`, `.mov`, `.webm`) hoặc lưu thư mục ảnh check-in tham khảo (`.jpg`, `.jpeg`, `.png`, `.webp`) vào `ml-training/data/user_media/` và chạy **1 lệnh duy nhất**:

#### Cách tổ chức thư mục tuỳ chọn (`data/user_media/`):
- Thả trực tiếp video/ảnh vào `data/user_media/`: CLI sẽ dùng `TigrisDirectorNet` tự động phân loại 1 trong 12 bối cảnh (`scene_class`).
- **Hoặc** đặt trong thư mục con trùng tên bối cảnh (ví dụ `data/user_media/cafe_table/`, `data/user_media/street_walkway/`, `data/user_media/waterfront_beach/`, `data/user_media/night_city/`) hay truyền `--scene cafe_table` để gán nhãn bối cảnh chính xác tuyệt đối.

#### Chạy trên macOS (zsh/bash):
```bash
cd ml-training
mkdir -p data/user_media

# Chép video TikTok (.mp4/.mov) hoặc thư mục ảnh (.jpg/.png/.webp) vào data/user_media/
uv run python -m data_synth.05_ingest_local_tiktok_or_photos --input-dir data/user_media
```

#### Chạy trên Windows (PowerShell):
```powershell
cd ml-training
New-Item -ItemType Directory -Force -Path data\user_media

# Sao chép video TikTok (.mp4/.mov) hoặc ảnh (.jpg/.png/.webp) vào data\user_media\
uv run python -m data_synth.05_ingest_local_tiktok_or_photos --input-dir data\user_media --device cpu
```

#### Pipeline tự động thực hiện những gì?
1. **Trích xuất khung hình sắc nét (Keyframe Extraction):** Lấy mẫu mỗi `0.75s`, loại bỏ khung hình mờ chuyển động bằng phương sai Laplacian (`>= 50.0`), và khử trùng lặp trong cùng video bằng `64-bit dHash` (`Hamming > 6`).
2. **Chống rò rỉ dữ liệu tuyệt đối (Zero Frame Leakage):** Mọi khung hình trích từ cùng một video `clip.mp4` đều được gộp chung dưới một mã `source_image_id = "user_clip"` duy nhất trước khi chia tập `train / val / test` (`GroupShuffleSplit`).
3. **Nhận diện dáng MediaPipe & xóa chủ thể nền (Inpainting):** Tự động phát hiện khung xương người bằng MediaPipe `PoseLandmarker`, khớp với 18 dáng chuẩn trong `shared-spec/poses/taxonomy_v1.json` để suy ra `(subject_group, shot_scale, primary_pose_index, anchor_cx_cy_h)`, sau đó xóa người khỏi nền (`cv2.inpaint`) để mô hình học bố cục cảnh thật thay vì gian lận nhìn tay chân.
4. **Tổng hợp góc nghiêng 3D Homography:** Tạo các góc máy xoay/nghiêng/zoom `224x224` kèm nhãn điều chỉnh `(delta_pitch_deg, delta_roll_deg, delta_zoom_log2, anchor_cx, anchor_cy, anchor_h)` trong vùng an toàn `cy ∈ [0.42, 0.60]`, `h ∈ [0.36, 0.64]`.

---

### 1.3. Fine-tune `TigrisDirectorNet v3`, Đánh giá & Xuất `.tflite` (OTA / Android)

**macOS (Apple Silicon MPS):**
```bash
cd ml-training

# 1. Fine-tune từ checkpoint v2 với trọng số ưu tiên ảnh Việt Nam (vietnam_open 3.0x, vnasia_commons 2.0x)
uv run python -m train.train_mps \
  --resume-from checkpoints/best_director_v2_baseline.pt \
  --epochs 11 \
  --batch-size 64 \
  --lr 3.5e-4 \
  --vietnam-open-weight 3.0 \
  --vnasia-weight 2.0

# 2. Chạy benchmark v1 vs v2 vs v3 (1,000-bootstrap 95% CI + tập con vietnam_real)
uv run python -m eval.evaluate_models --n-bootstrap 1000

# 3. Xuất gói phát hành version = 3 (FP16 .tflite + CoreML .mlpackage + SHA-256 meta)
uv run python -m export.export_models --version 3
```

**Windows (PowerShell):**
```powershell
cd ml-training
uv run python -m train.train_mps --epochs 11 --batch-size 64 --lr 3.5e-4 --vietnam-open-weight 3.0 --vnasia-weight 2.0 --device cpu
uv run python -m eval.evaluate_models --n-bootstrap 1000 --device cpu
uv run python -m export.export_models --version 3
```

Sau khi xuất xong, chép `export/out/tigris_director_fp16.tflite` và `export/out/tigris_director_meta.json` sang `app/src/main/assets/ml/` (hoặc để FastAPI `backend/` tự động phục vụ bản cập nhật nóng OTA qua `GET /v1/models/director`).

---

## 2. English Guide

### 2.1. Environment Setup

**macOS (zsh/bash):**
```bash
cd ml-training
uv sync
```

**Windows (PowerShell):**
```powershell
cd ml-training
uv sync
```

---

### 2.2. Ingest Local TikTok Pose Videos (`.mp4`/`.mov`) & Reference Photo Folders

Drop any locally saved TikTok pose clips (`.mp4`, `.mov`, `.webm`) or reference check-in image folders (`.jpg`, `.jpeg`, `.png`, `.webp`) into `ml-training/data/user_media/` (gitignored by default) and run a single command:

**macOS (zsh/bash):**
```bash
cd ml-training
mkdir -p data/user_media
uv run python -m data_synth.05_ingest_local_tiktok_or_photos --input-dir data/user_media
```

**Windows (PowerShell):**
```powershell
cd ml-training
New-Item -ItemType Directory -Force -Path data\user_media
uv run python -m data_synth.05_ingest_local_tiktok_or_photos --input-dir data\user_media --device cpu
```

#### Helpful CLI Flags (`05_ingest_local_tiktok_or_photos.py`):
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input-dir` | `data/user_media` | Folder scanned recursively for `.mp4/.mov/.webm` and `.jpg/.jpeg/.png/.webp`. |
| `--scene` | `None` (Auto) | Optional explicit override from the 12 `scene_classes` (e.g. `cafe_table`, `night_city`). Subfolders named after a `scene_class` are also recognized automatically. |
| `--subject-group` | `None` (Auto) | Optional override (`HER`, `HIM`, `DUO`, `CREW`). |
| `--interval-sec` | `0.75` | Seconds between candidate keyframes sampled from videos. |
| `--min-sharpness` | `50.0` | Minimum 3x3 grayscale Laplacian variance to reject motion blur. |
| `--min-dhash-hamming` | `6` | Minimum intra-video 64-bit dHash Hamming distance to skip near-duplicate frames. |
| `--views-per-frame` | `3` | Number of 3D-homography tilted/zoomed `224x224` training samples synthesized per frame. |

---

### 2.3. Sanctioned Vietnam Open-API Crawler, Training, Evaluation & Export

1. **Step 04 (`data_synth.04_fetch_vietnam_openverse_geo`):** Purges non-Asian false positives from `vnasia_commons` while keeping valid train/val/test split IDs locked, and crawls `1,800+` geo/tag-verified Vietnam check-in photos exclusively via the public **Openverse CC Search API** (`/thumb/`, `<= 40` searches/min) and **Wikimedia Commons GPS `geosearch`** across 22 Vietnam hotspots, deduplicated via `64-bit dHash` + `SHA-1`.
2. **Train (`train.train_mps`):** Warm-starts `TigrisDirectorNet v3` (`mobilenetv4_conv_small.e2400_r224_in1k` + 7-D IMU/camera telemetry fusion) on Apple M4 MPS using `WeightedRandomSampler` (`vietnam_open=3.0x`, `vnasia_commons=2.0x`).
3. **Evaluate (`eval.evaluate_models`):** Benchmarks `NaiveBaseline`, `LinearProbeBaseline`, `TigrisDirectorNet_v1`, `TigrisDirectorNet_v2`, and `TigrisDirectorNet_v3` with `1,000`-iteration bootstrap 95% confidence intervals across both the full test set and the **`vietnam_real` test slice** (`vietnam_open` + Vietnam-verified `vnasia_commons`).
4. **Export (`export.export_models`):** Exports `version = 3` FP16 `.tflite` + CoreML `.mlpackage` + SHA-256 `tigris_director_meta.json`, verifying `< 0.08` max logit parity against FP32 PyTorch.

### 2.4. Running the Test Suite

```bash
cd ml-training
uv run pytest -q
```
