# TIGRIS CAM — AI Camera Director & Film-Grade 3D-LUT Atelier

Ứng dụng chụp ảnh tích hợp **AI Đạo Diễn Góc Máy & Tạo Dáng Trực Tiếp Trên Thiết Bị (`On-Device AI Director`)** kết hợp **Giả Lập Màu Phim Điện Ảnh 3D-LUT 60fps** mang ngôn ngữ thiết kế cơ khí **Hắc Hổ Kim Thủy** dành cho **Android (`Kotlin` + `Jetpack Compose`)** và **iOS (`Swift 6` + `Metal`)**, đi kèm hệ thống huấn luyện mô hình riêng (`PyTorch` $\rightarrow$ `LiteRT .tflite` / `CoreML .mlpackage`) và cổng dịch vụ OTA miễn phí `$0/tháng` (`FastAPI`).

---

## 1. Điểm Nổi Bật Cốt Lõi

- **AI Đạo Diễn Góc Máy `< 10 ms` Không Cần Mạng (`TigrisDirectorNet`):**
  - Kết hợp `MobileNetV4-Conv-Small` + cảm biến góc nghiêng IMU 7 chiều (`pitch`, `roll`, `zoom`, nhóm chủ thể) + `MediaPipe` (Pose Landmarker 33 khớp xương, nhận diện nhắm/mở mắt, cử chỉ bàn tay `Open_Palm`).
  - Tự động nhận diện **12 bối cảnh chụp thực tế**, gợi ý **Top-3 dáng chuẩn** trong **18 khung dáng** (`HER` / `HIM` / `DUO` / `CREW`), dịch chuyển khung dáng động vào đúng vị trí vàng `(anchor_cx, anchor_cy, anchor_h)` và hướng dẫn căn chỉnh góc cầm máy `(Δpitch, Δroll, Δzoom)`.
  - Chế độ **`Smart Auto-Shutter`** rảnh tay cho điện thoại gập (`Tabletop Mode`) hoặc Tripod: tự đếm ngược `3–2–1` và bấm máy khi khớp dáng `>= 88%` (hoặc giơ bàn tay), không rung nhòe và tất cả mọi người đều mở mắt.
- **Học Ngược Thẩm Mỹ Từ Ảnh Đẹp Tuyển Chọn (`Curated Aesthetic Inverse-Warping`):**
  - Cho phép thả trực tiếp video TikTok dạy tạo dáng (`.mp4`/`.mov`) và thư mục ảnh check-in Việt Nam đẹp vào `ml-training/data/user_media/` để dạy AI học đúng bố cục vàng của nhiếp ảnh gia thật trên cả **Windows PC (`CUDA`/`CPU`)** lẫn **macOS (`Apple Silicon MPS`)**.
- **Màu Phim Điện Ảnh Thời Gian Thực & Cập Nhật Nóng OTA (`$0/tháng`):**
  - Dựng màu HaldCLUT 3D-LUT bằng `OpenGL ES 3.0` / `Metal` mượt `60 FPS`, bảo toàn tông da tự nhiên, hỗ trợ tải nóng gói màu `.tigrpack` và cập nhật nóng model `.tflite` qua `FastAPI` có kiểm chứng chữ ký `SHA-256`.

---

## 2. Cấu Trúc Thư Mục Dự Án (`Multi-Process Monorepo`)

```text
TIGRISCAM/
├── app/                  # Android Native App (Kotlin 2.2, Compose, CameraX, OpenGL ES 3.0, LiteRT, MediaPipe)
├── ios/                  # iOS Native App (Swift 6 Strict Concurrency, SwiftUI, AVFoundation, Metal, CoreML)
├── shared-spec/          # Chuẩn dùng chung 100%: taxonomy_v1.json (12 cảnh, 18 dáng), design tokens, Hald8 LUTs
├── ml-training/          # Pipeline huấn luyện PyTorch (CUDA/MPS/CPU), nạp ảnh thẩm mỹ & xuất .tflite / .mlpackage
├── backend/              # Server FastAPI ($0/tháng): OTA Filter Vault, OTA Model Vault & Gemini VLM Gateway
└── docs/                 # Tài liệu phân tích chuyên sâu & hướng dẫn vận hành thực chiến
```

---

## 3. Bản Đồ Tài Liệu Quan Trọng

| Tài liệu | Nội dung chính |
| :--- | :--- |
| [**`TIGRIS_CAM_MASTER_SPEC.md`**](./TIGRIS_CAM_MASTER_SPEC.md) | Đặc tả kiến trúc tổng thể (Single Source of Truth), bảng khóa phiên bản kỹ thuật và ngôn ngữ thiết kế **Hắc Hổ Kim Thủy**. |
| [**`NEXT_PHASE_PLAN.md`**](./NEXT_PHASE_PLAN.md) | Lộ trình triển khai kỹ thuật các chặng On-Device AI, Backend `$0/tháng`, iOS Swift 6 và các mốc nghiệm thu. |
| [**`docs/AESTHETIC_CURATION_AND_WINDOWS_GUIDE.md`**](./docs/AESTHETIC_CURATION_AND_WINDOWS_GUIDE.md) | **Phân tích chuyên sâu về Thẩm mỹ Bố cục AI (`Inverse Aesthetic Warping`), bí kíp săn ảnh/clip đẹp Việt Nam cho 12 bối cảnh & hướng dẫn Train 1-click trên Windows (`PowerShell` từ A–Z).** |
| [**`ml-training/README.md`**](./ml-training/README.md) | Hướng dẫn CLI huấn luyện `TigrisDirectorNet`, nạp media cục bộ, đánh giá Bootstrap 95% CI và xuất `.tflite` / `.mlpackage`. |
| [**`backend/README.md`**](./backend/README.md) | Hướng dẫn chạy `FastAPI` cục bộ, cập nhật nóng OTA Filter/Model qua `adb reverse` và deploy miễn phí trên Hugging Face Spaces / Render. |

---

## 4. Khởi Chạy Nhanh (`Quickstart`)

### 4.1. Huấn luyện bổ sung gu thẩm mỹ riêng trên Windows (`PowerShell` 1-Click)
```powershell
cd ml-training
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# Thả ảnh/video đẹp có người tạo dáng vào ml-training\data\user_media\<tên_bối_cảnh>\ rồi chạy:
.\train_windows.ps1 -Epochs 8 -Version 4 -RequirePerson
```
*(Xem chi tiết từng bước tại [`docs/AESTHETIC_CURATION_AND_WINDOWS_GUIDE.md`](./docs/AESTHETIC_CURATION_AND_WINDOWS_GUIDE.md)).*

### 4.2. Chạy Backend OTA Filter & Model Vault cục bộ (`macOS` / `Windows`)
```bash
cd backend
uv sync --dev
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4.3. Kiểm tra chất lượng & Build ứng dụng Android (`app/`)
```bash
JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home" \
  ./gradlew :app:spotlessCheck :app:testSbxDebugUnitTest :app:assembleSbxDebug
```
