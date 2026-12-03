# TIGRIS CAM — On-Device AI Director Training & Aesthetic Inverse-Warping (`v3` / `v4`)

Pipeline huấn luyện đa nền tảng (**Windows 10/11 CUDA/CPU** & **macOS Apple Silicon MPS**), học ngược bố cục thẩm mỹ từ ảnh/video người thật (**True Curated Aesthetic Inverse-Warping**), đánh giá benchmark có khoảng tin cậy Bootstrap 95% (`1,000` lần lặp), và xuất mô hình **`TigrisDirectorNet`** sang **FP16 LiteRT (`.tflite`)**, **CoreML (`.mlpackage`)** & gói trọng số di động **`tigris_director_v3_fp16.npz`**.

> **Đọc ngay tài liệu thực chiến đầy đủ bằng Tiếng Việt:**
> [**`docs/AESTHETIC_CURATION_AND_WINDOWS_GUIDE.md`**](../docs/AESTHETIC_CURATION_AND_WINDOWS_GUIDE.md) — Giải thích chi tiết cơ chế *Học Ngược Từ Ảnh Đẹp (`Inverse Aesthetic Warping`)*, bảng từ khóa săn ảnh/clip đẹp Việt Nam cho 12 bối cảnh và hướng dẫn train 1-click trên Windows bằng `.\train_windows.ps1`.

---

## 1. Hướng dẫn Tiếng Việt (Vietnamese Guide)

### 1.1. Cài đặt môi trường (`Python 3.12` + `uv`)

**Windows 10/11 (PowerShell — tự động bỏ qua `coremltools` của macOS):**
```powershell
cd ml-training
uv sync

# (Tuỳ chọn) Nếu máy Windows có card rời NVIDIA RTX/GTX, cài bản PyTorch CUDA 12.6 để train siêu tốc:
# uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
# Lưu ý QUAN TRỌNG: Sau khi cài PyTorch CUDA bằng `uv pip install`, luôn thêm cờ `--no-sync`
# khi chạy `uv run --no-sync ...` để uv không tự đồng bộ lại bản PyTorch CPU từ `uv.lock`!
```

**macOS (Apple Silicon M1/M2/M3/M4 — zsh/bash):**
```bash
cd ml-training
uv sync
```

> **Lưu ý bảo mật Git & Khả năng chạy độc lập trên Windows:**
> - Thư mục `ml-training/data/`, `ml-training/checkpoints/`, các file `.pt` và `.onnx` được `.gitignore` tự động bỏ qua để không đẩy dữ liệu thô lên Git.
> - Tuy nhiên, gói trọng số chuẩn **`ml-training/export/out/tigris_director_v3_fp16.npz` (`~5.8 MB`)** đã được lưu sẵn trong Git! Khi clone sang máy Windows mới (chưa có `checkpoints/best_director.pt`), cả bước phân loại cảnh lẫn bước `train_mps` đều **tự động nạp não `v3` từ `.npz`** để fine-tune ngay lập tức mà không cần tải lại bộ dataset gốc 23,000 ảnh!

---

### 1.2. Chạy 1-Click trên Windows (`train_windows.ps1`)

Chỉ cần thả video TikTok dạy tạo dáng (`.mp4`, `.mov`, `.webm`) hoặc ảnh check-in đẹp có người mẫu thật (`.jpg`, `.jpeg`, `.png`, `.webp`) vào `ml-training\data\user_media\<tên_bối_cảnh>\` (ví dụ `data\user_media\cafe_table\`, `data\user_media\street_walkway\`, `data\user_media\night_city\`) rồi chạy **1 lệnh duy nhất**:

```powershell
cd ml-training
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\train_windows.ps1 -Epochs 8 -LearningRate 0.00015 -Version 4 -RequirePerson
```

Script tự động thực hiện trọn gói 5 bước:
1. Kiểm tra `uv` & đồng bộ `uv sync`.
2. Quét `data\user_media\`, lọc bỏ frame rỗng không có người (`--require-person`) và chạy **Curated Aesthetic Inverse-Warping** (`05_ingest_local_tiktok_or_photos`).
3. Fine-tune `TigrisDirectorNet` kế thừa não `v3` với trọng số ưu tiên `--user-local-weight 5.0` (tự nhận GPU `cuda` nếu có, hoặc chạy `cpu`).
4. Xuất `export\out\tigris_director_fp16.tflite` + `tigris_director_meta.json` (`--version 4`).
5. Tự động chép `.tflite` + `meta.json` sang `..\app\src\main\assets\ml\` để cài APK hoặc phát OTA qua `backend/`.

---

### 1.3. Chạy thủ công từng bước trên macOS / Windows

#### Bước A — Nạp video TikTok & thư mục ảnh mẫu đẹp (`05_ingest_local_tiktok_or_photos`):

**macOS (zsh/bash):**
```bash
cd ml-training
mkdir -p data/user_media
uv run python -m data_synth.05_ingest_local_tiktok_or_photos \
  --input-dir data/user_media \
  --require-person \
  --device auto
```

**Windows (PowerShell):**
```powershell
cd ml-training
New-Item -ItemType Directory -Force -Path data\user_media
uv run python -m data_synth.05_ingest_local_tiktok_or_photos `
  --input-dir data\user_media `
  --require-person `
  --device auto
```

##### Cơ chế *True Curated Aesthetic Inverse-Warping* hoạt động như thế nào?
1. **Trích xuất khung hình sắc nét & Chống rò rỉ dữ liệu (`Zero Frame Leakage`):** Lấy mẫu mỗi `0.75s`, lọc mờ chuyển động (`Laplacian >= 50.0`), khử trùng lặp `64-bit dHash` (`Hamming > 6`), và gom mọi frame của cùng một video `clip.mp4` vào một mã `source_image_id = "user_clip"` duy nhất trước khi chia `train / val / test`.
2. **Khóa tọa độ vàng & Dáng người thật (`I_gold`):** Dùng MediaPipe `PoseLandmarker` trích xuất hộp neo vàng `(cx*, cy*, h*)` và dáng thật `pose_gold`, sau đó xóa người khỏi nền (`cv2.inpaint`). Khi bật `--require-person`, các frame cảnh trống không có người tạo dáng được tự động bỏ qua.
3. **Học ngược từ lỗi cầm máy về ảnh đẹp:**
   - `view_idx == 0` (**Golden Anchor View**): Nhiễu cực nhỏ quanh `I_gold` (`pitch ±1.5°`, `roll ±1.2°`, `zoom ∈ [0.96, 1.04]`) để dạy AI giữ nguyên góc máy đẹp.
   - `view_idx >= 1` (**Amateur Mistake Recovery**): Giả lập cầm máy nghiêng/lệch/sai tiêu cự (`zoom ∈ [0.68, 1.42]`) và đặt nhãn mục tiêu là nghịch đảo toán học chính xác (`delta_pitch = -pitch`, `delta_roll = -roll`, `delta_zoom_log2 = -log2(zoom)`) kéo thẳng về `I_gold`, giữ nguyên `pose_gold` xuyên suốt mọi góc nhìn!

#### Bước B — Fine-tune, Đánh giá & Xuất gói `.tflite`:

**macOS (Apple Silicon MPS):**
```bash
cd ml-training
uv run python -m train.train_mps \
  --epochs 10 \
  --batch-size 64 \
  --lr 1.5e-4 \
  --user-local-weight 5.0 \
  --vietnam-open-weight 3.0 \
  --vnasia-weight 2.0 \
  --device auto

uv run python -m eval.evaluate_models --n-bootstrap 1000 --device auto
uv run python -m export.export_models --version 4
```

**Windows (PowerShell — Pipeline dữ liệu lớn `v5` trên `--data-dir data\v5`, CUDA/CPU qua `--device auto`):**
```powershell
cd ml-training
# 1. Tải dữ liệu nền lớn SUN397 + COCO và dựng splits/views vào data\v5:
uv run --no-sync python -m data_synth.01_fetch_open_scenes --data-dir data\v5 --sun-target 6000 --coco-target 4000
uv run --no-sync python -m data_synth.02_build_training_set --data-dir data\v5 --artifacts-dir artifacts\v5_windows

# 2. Bổ sung cảnh VN/Asia và ảnh Việt Nam xác thực:
uv run --no-sync python -m data_synth.03_fetch_vn_asia_scenes --data-dir data\v5 --artifacts-dir artifacts\v5_windows --per-scene-target 80
uv run --no-sync python -m data_synth.04_fetch_vietnam_openverse_geo --data-dir data\v5 --artifacts-dir artifacts\v5_windows --per-scene-target 120 --max-openverse-searches 300

# 3. Tải ảnh chân dung/tạo dáng giấy phép CC mở từ Openverse (kèm lọc MediaPipe "4 NÊN - 4 TRÁNH") & video hướng dẫn YouTube CC:
uv run --no-sync python -m data_synth.06_fetch_open_license_media --per-scene-target 120 --max-openverse-searches 400 --artifacts-dir artifacts\v5_windows

# 4. Nạp ảnh/video CC (và clip người dùng tự lưu trong data\user_media\<tên_bối_cảnh>\) vào data\v5:
uv run --no-sync python -m data_synth.05_ingest_local_tiktok_or_photos --data-dir data\v5 --input-dir data\open_media\photos --require-person --views-per-frame 3 --device auto
uv run --no-sync python -m data_synth.05_ingest_local_tiktok_or_photos --data-dir data\v5 --input-dir data\open_media\videos --require-person --views-per-frame 3 --interval-sec 2.0 --max-frames-per-video 24 --device auto
# Nếu bạn tự lưu clip TikTok (bấm nút "Lưu video" trong app/trình duyệt rồi thả vào data\user_media\<tên_bối_cảnh>\):
# uv run --no-sync python -m data_synth.05_ingest_local_tiktok_or_photos --data-dir data\v5 --input-dir data\user_media --require-person --views-per-frame 3 --interval-sec 1.0 --max-frames-per-video 24 --device auto

# 5. Train v5, đánh giá đối chiếu v3/v4/v5 và xuất TFLite v5:
uv run --no-sync python -m train.train_mps --data-dir data\v5 --checkpoint-dir checkpoints\v5 --resume-from export\out\tigris_director_v4_fp16.npz --epochs 15 --batch-size 32 --lr 3e-4 --patience 5 --user-local-weight 3.0 --vietnam-open-weight 2.0 --vnasia-weight 1.5 --device auto
uv run --no-sync python -m eval.evaluate_models --data-dir data\v5 --checkpoint checkpoints\v5\best_director.pt --checkpoint-v1 checkpoints\v3_from_npz.pt --checkpoint-v2 checkpoints\v4_from_npz.pt --artifacts-dir artifacts\v5_windows --n-bootstrap 1000 --device auto
uv run --no-sync python -m export.export_models --checkpoint checkpoints\v5\best_director.pt --version 5 --data-dir data\v5 --save-portable-npz export\out\tigris_director_v5_fp16.npz
```

---

## 2. English Reference

### 2.1. Cross-Platform Setup & Turnkey Windows Support
- **Windows (`win32` / `x86_64`)**: `coremltools` is conditionally gated (`sys_platform != 'win32'`), `export_models.py` cleanly skips `.mlpackage` generation when `coremltools` is absent (`coreml_bytes = 0`, `coreml_path = ""`) while still exporting & verifying FP16 `.tflite` + `tigris_director_meta.json`, and `resolve_device("auto")` prioritizes `cuda` -> `mps` -> `cpu`.
- **Portable Pretrained `v3` Weights**: `export/out/tigris_director_v3_fp16.npz` (`~5.8 MB`, Git-tracked) allows fresh Windows clones without gitignored `checkpoints/*.pt` to warm-start `train_mps.py` and `AutoSceneClassifier` out of the box.

### 2.2. CLI Flags (`05_ingest_local_tiktok_or_photos.py`)
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input-dir` | `data/user_media` | Folder scanned recursively for `.mp4/.mov/.webm` and `.jpg/.jpeg/.png/.webp`. |
| `--require-person` / `--no-require-person` | `False` | Recommended `--require-person` when curating aesthetic check-in media so personless B-roll frames are skipped. |
| `--scene` | `None` (Auto) | Optional explicit override from the 12 `scene_classes` (subfolders named after a `scene_class` are also auto-detected). |
| `--subject-group` | `None` (Auto) | Optional override (`HER`, `HIM`, `DUO`, `CREW`). |
| `--interval-sec` | `0.75` | Seconds between candidate keyframes sampled from videos. |
| `--min-sharpness` | `50.0` | Minimum 3x3 grayscale Laplacian variance to reject motion blur. |
| `--min-dhash-hamming` | `6` | Minimum intra-video 64-bit dHash Hamming distance to skip near-duplicate frames. |
| `--views-per-frame` | `3` | `1` Golden Anchor View + `N-1` Inverse-Warped Amateur Mistake views per frame. |
| `--device` | `auto` | `auto` (`cuda` -> `mps` -> `cpu`), `cuda`, `mps`, or `cpu`. |

### 2.3. CLI Flags (`06_fetch_open_license_media.py`)
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--out-dir` | `data/open_media` | Output root for CC photos (`photos/<scene>/`), YouTube CC videos (`videos/_auto/`), and `attribution.jsonl`. |
| `--artifacts-dir` | `artifacts/v4_windows` | Output folder for `open_media_attribution.csv` and `open_media_contact_sheet.jpg`. |
| `--per-scene-target` | `40` | Target curated people photos per scene class from Openverse. |
| `--max-openverse-searches` | `120` | Total Openverse API search budget across all 12 scenes (rate-limited at `>= 1.6s`/call). |
| `--licenses` | `cc0,pdm,by,by-sa` | Comma-separated Openverse Creative Commons licenses to keep. |
| `--youtube` / `--no-youtube` | `True` | Optionally download Creative Commons tutorial videos via `uv tool run yt-dlp`. |
| `--youtube-max-per-query` | `3` | Maximum downloaded videos per YouTube CC search query. |
| `--youtube-max-duration` | `480` | Maximum video duration in seconds. |

### 2.4. Running the Test Suite

```bash
cd ml-training
uv run --no-sync pytest -q
```
