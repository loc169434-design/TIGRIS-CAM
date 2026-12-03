# TIGRIS CAM — Master Architecture, Version Lock & Implementation Spec

> **Mục đích file này:** Đây là tài liệu đặc tả gốc toàn diện (Single Source of Truth) cho dự án **TIGRIS CAM**. Khi mở thư mục dự án này trong **Antigravity Project Workspace**, Agent chỉ cần đọc file này là nắm trọn 100% bối cảnh, yêu cầu sản phẩm, ngôn ngữ thiết kế, bảng khóa phiên bản và lộ trình code từng bước.

---

## 1. Tầm Nhìn Sản Phẩm & Mục Tiêu Nghề Nghiệp

1. **Bài toán thực tế cần giải quyết**:
   - Xây dựng ứng dụng chụp ảnh tích hợp AI cho cả **Android & iOS** dành cho cá nhân sử dụng thực tế (đặc biệt giải quyết nỗi đau phổ biến khi bạn trai/người chụp cầm máy chụp cho người yêu, bạn bè hoặc nhóm nhưng không biết căn góc máy, bố cục và hướng dẫn tạo dáng).
   - Hỗ trợ cả **nhờ người khác cầm máy chụp** lẫn **tự đặt máy chụp rảnh tay trên điện thoại gập (Flip/Foldable Tabletop Mode) hoặc Tripod** có tự động bấm máy thông minh (**Smart Auto-Shutter**).
   - Bộ **Filter màu phải đạt chuẩn phim nhựa điện ảnh thực thụ (Film-grade 3D-LUT)** — giữ da đẹp tự nhiên, có hạt phim/quầng sáng quang học, và **cho phép tải thêm các gói Filter mới từ Server riêng (OTA Filter Vault)** về tích hợp trực tiếp vào camera mà không cần cập nhật app.
2. **Định vị Hồ sơ Phỏng vấn (`AI Application Engineer` Flagship Portfolio)**:
   - Chứng minh năng lực **Polyglot Native + AI Systems + On-device ML**:
     - Viết thuần Native (**Kotlin** cho Android + **Swift 6** cho iOS) chạm thẳng phần cứng Camera ISP, GPU Shader 60/120FPS, cảm biến IMU và NPU.
     - Tự xây dựng pipeline **Huấn luyện & Chưng cất Model riêng (`PyTorch` -> `LiteRT .tflite` & `CoreML .mlpackage`)** chạy trực tiếp trên điện thoại với độ trễ `<10ms`, **chi phí Server = $0, không bao giờ lo hết Quota khi đông user**.
     - Kết hợp **Backend AI Gateway (`Python FastAPI`)** có Perceptual Cache, Rate Limiter và Multi-Model Circuit Breaker (`Gemini 2.5 Flash` -> Fallback Model) + bộ **AI Evaluation Suite**.

---

## 2. Kiến Trúc Đa Process Độc Lập Trong Workspace `TIGRISCAM`

Thư mục gốc `/Users/loc.nguyen2/AndroidStudioProjects/TIGRISCAM` vừa là **Android Studio Root Project (`app/`)**, vừa chứa gọn các thư mục process độc lập (Gradle hoàn toàn bỏ qua các thư mục không khai báo trong `settings.gradle.kts` nên Android Studio chạy cực nhẹ):

```text
/Users/loc.nguyen2/AndroidStudioProjects/TIGRISCAM/
├── TIGRIS_CAM_MASTER_SPEC.md    # File đặc tả tổng thể này
├── app/                         # Process 1 (Android Native): com.loctandev.tigriscam (Compose + CameraX + OpenGL/AGSL + MediaPipe + Flip Mode)
├── gradle/                      # Version Catalog (libs.versions.toml) của Android
├── shared-spec/                 # Chuẩn dữ liệu dùng chung 100% giữa Android, iOS, Backend & ML
│   ├── design-tokens.json       # Hệ màu "Hắc Hổ Kim Thủy" & cấu hình Custom Atelier Theme
│   ├── schemas/                 # JSON Schema cho gói Filter (.tigrpack) & Output AI Director
│   ├── poses/                   # Tọa độ Vector Bezier khung dáng (Her / Him / Duo / Crew)
│   └── seed-filters/            # Gói Filter gốc chuẩn phim nhựa (HaldCLUT PNG + Manifest)
├── backend/                     # Process 2 (Python 3.12 + uv + FastAPI): Kho tải Filter OTA, VLM Gateway & Evals
│   ├── app/
│   └── evals/
├── ml-training/                 # Process 3 (Python 3.12 + uv + PyTorch MPS): Tự train & xuất .tflite / .mlpackage
│   ├── data_synth/
│   ├── models/
│   └── export/
└── ios/                         # Process 4 (iOS Native — Mở riêng bằng Xcode): com.loctandev.tigriscam
    └── TigrisCam/               # Swift 6 + SwiftUI + AVFoundation + Metal EDR + Vision/CoreML + CoreHaptics
```

---

## 3. Bảng Khóa Phiên Bản Kỹ Thuật (Version Lock Matrix)

*(Đã khớp trực tiếp với project Android Studio vừa khởi tạo & cấu hình máy `macOS 26.4 arm64`, `Xcode 26.4 / Swift 6.3`, `Android SDK 36.1`, `uv 0.12.15`)*

### 3.1. Process Android (`app/` — `com.loctandev.tigriscam`)
- **Application ID / Namespace**: `com.loctandev.tigriscam`
- **Build System (Giữ nguyên bản mới của Android Studio — KHÔNG hạ cấp)**:
  - `AGP = 9.3.3` (Built-in Kotlin support — không cần khai báo `kotlin-android` plugin cũ)
  - `Kotlin = 2.2.10` (`org.jetbrains.kotlin.plugin.compose`)
  - `Compose BOM = 2026.02.01`
  - **Lưu ý khi chạy `./gradlew` bằng CLI**: AGP 9.x yêu cầu JDK 21 -> luôn truyền `JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home" ./gradlew ...` (Terminal mặc định đang là JDK 17).
- **Flavors & Code Quality**: Bổ sung flavors `sbx` / `pro` và cấu hình **`Spotless`** (`ktlint`), hằng số dùng `SCREAMING_SNAKE_CASE`, kiến trúc **MVI + Container DI** giữ nguyên state khi xoay/gập màn hình.
- **SDK Levels**: `compileSdk = 37` • `targetSdk = 36` • `minSdk = 28` (tối ưu Scoped Storage & HardwareBuffer GPU)
- **Camera & GPU**: `CameraX 1.4.2+` (`camera-core`, `camera-camera2`, `camera-lifecycle`, `camera-view`, `camera-effects`) + `OpenGL ES 3.0` / `AGSL`
- **Foldable / Flip Support**: `androidx.window:window:1.4.0+` (`FoldingFeature.State.HALF_OPENED`)
- **On-Device AI**:
  - `com.google.mediapipe:tasks-vision:0.10.21+` (Pose Landmarker 33 điểm + Face/Blink + Segmentation)
  - `com.google.ai.edge.litert:litert:1.2.0+` & `litert-gpu:1.2.0+` (chạy model tự train `tigris_director.tflite`)
- **Data & Network**: `Retrofit` + `OkHttp` + `Kotlinx Serialization` + `Room` + `DataStore`

### 3.2. Process `ios/` (`com.loctandev.tigriscam`)
- **Xcode & Ngôn ngữ**: `Xcode 26.4` • `Swift 6.0 Language Mode` (Strict Concurrency với `Actor` cho Camera/Metal/AI)
- **Deployment Target**: `iOS 17.0+`
- **Kiến trúc State**: Unidirectional MVI với macro `@Observable` (`Observation` framework) + `SwiftData`
- **Dependencies**: **Zero 3rd-party dependencies** (100% Apple Native Frameworks: `AVFoundation`, `Metal`, `MetalKit`, `CoreImage`, `Vision`, `CoreML`, `CoreMotion`, `CoreHaptics`, `URLSession` async/await)

### 3.3. Process `backend/` & `ml-training/`
- **Quản lý môi trường**: Dùng **`uv`** ghim cứng **`Python 3.12`** (`.python-version` = `3.12`, tuyệt đối không cài `pip` toàn cục, không dùng Python 3.14 cho môi trường ML để đảm bảo tương thích C++/GPU wheels).
- **`backend/pyproject.toml`**: `fastapi >= 0.115`, `uvicorn[standard] >= 0.34`, `pydantic >= 2.11`, `google-genai >= 1.15` (SDK mới chính thức của Google), `httpx >= 0.28`, `pillow >= 11.1`, `numpy >= 2.1`.
- **`ml-training/pyproject.toml`**: `torch >= 2.6`, `torchvision >= 0.21` (tăng tốc bằng `mps` trên Apple Silicon), `timm >= 1.0.15`, `scikit-learn >= 1.6`, `onnx >= 1.17`, `coremltools >= 8.2`, `onnx2tf` / `ai-edge-litert`.

---

## 4. Đặc Tả Chi Tiết Các Phân Hệ Chức Năng

### 4.1. Ngôn Ngữ Thiết Kế "HẮC HỔ KIM THỦY" (Chống "AI Slop" Tuyệt Đối)
- **Triết lý**: Giao diện mang khí chất máy ảnh cơ khí cao cấp (Leica M / Hasselblad) kết hợp bản mệnh cá nhân (**Mệnh Thổ - Bát Tự Thủy - Tuổi Dần**). **CẤM TUYỆT ĐỐI**: gradient tím-xanh kiểu AI đại trà, bo góc tròn xoe bong bóng, thẻ kính mờ rối rắm, hay font chữ mặc định nhạt nhòa.
- **Bảng màu gốc (`Default Preset: Black Tiger`)**:
  - **Thủy (Bát Tự — Nền chủ đạo)**: Đen Huyền Thủy `#08090C`, Xám Khói Sâu `#11141B`, Bề mặt kim loại `#191C24` kèm viền mảnh `1px #2A2E39`.
  - **Thổ (Bản Mệnh — Điểm nhấn kim khí)**: Vàng Hoàng Kim phay xước `#D4AF37`, Hổ Phách Nung `#E5A93C`, Cát Trầm `#9E8C6C` cho nhãn phụ.
  - **Dần (Tuổi Hổ — Hình học & Chi tiết cơ khí)**: Khung thẻ và nút chọn dùng **góc vát kim cương 45° (`Chamfered 5px`)**; vòng nhẫn nút chụp (Shutter Ring) và bánh xe bù sáng (`EV Knurled Dial`) khắc họa tiết vạch chéo mô phỏng vằn hổ tinh tế; phản hồi xúc giác khấc cơ khí (`CoreHaptics` / `VibrationEffect`).
  - **Cảnh báo / Đếm ngược**: Đỏ Chu Sa `#D94E34`.
- **Tuỳ biến màu cá nhân (`Custom Atelier Theme Engine`)**: Cho phép người dùng tự đổi chất liệu nền, màu kim loại chủ đạo (Vàng Hắc Hổ, Bạc Titan Bạch Hổ, Đỏ Chu Sa, Xanh Ngọc, hoặc tự chọn mã màu Hue) và kiểu lưới ngắm.
- **Bộ 3 Font chữ (Hỗ trợ đầy đủ Tiếng Việt)**:
  1. `Space Grotesk` (Bold/SemiBold, In hoa, giãn chữ `+0.08em`): Tiêu đề chế độ, tab danh mục, tên Filter ngắn.
  2. `JetBrains Mono` (Medium, Tabular Numbers): Chỉ dùng trong màn hình debug ẩn cho thông số kỹ thuật; không hiển thị số liệu kỹ thuật lên giao diện chụp chính.
  3. `Be Vietnam Pro` (Regular/Medium): Nhãn nút ngắn và tối đa một gợi ý Tiếng Việt khi cần.

#### Nguyên tắc UX: Đơn giản trước – hình ảnh thay chữ
- **Ưu tiên biểu tượng thay chữ**: Các nút điều khiển camera (đèn flash, lưới căn, đổi camera, phong cách, dáng mẫu, bộ lọc màu) dùng icon nét trắng tối giản thay cho chữ viết tắt hay nhãn kỹ thuật.
- **Hướng dẫn bằng hình ảnh (Picture-first)**: Dùng ảnh xem trước cho bộ lọc màu, hình dáng mẫu (`Pose Outline`), thanh cân bằng chân trời và biểu tượng mặt trời chỉnh sáng thay vì bảng thông số.
- **Bảng màu tối Hắc Hổ đen–vàng**: Giữ nền tối `#08090C` / `#11141B` / `#191C24`, vàng `#D4AF37` cho trạng thái đang chọn hoặc đạt chuẩn, đỏ chu sa `#D94E34` chỉ dùng khi có sự cố/cảnh báo, góc vát nhẹ `CutCornerShape(5.dp)` và hạn chế viền để nhường tối đa không gian cho khung ảnh.
- **Tiếng Việt ngắn gọn khi cần thiết**: Chỉ hiển thị chữ Tiếng Việt ngắn dễ hiểu cho người dùng phổ thông (tên dáng, tên màu, hoặc tối đa 1 câu gợi ý ngắn), tuyệt đối tránh thuật ngữ kỹ thuật hay dãy số trên màn hình chụp.

### 4.2. Hướng Dẫn Trực Quan Trên Ống Ngắm & Dáng Mẫu (Nữ / Nam / Đôi / Nhóm)
- **Hiển thị bằng hình ảnh là chính**: Hướng dẫn căn góc thể hiện trực tiếp trên khung ảnh bằng hình ảnh trực quan gồm **viền dáng mẫu (`Pose Outline`)**, **thanh cân bằng đường chân trời (`Level Line`)** xoay theo độ nghiêng và chuyển vàng khi cân bằng, cùng **mũi tên định hướng** nhẹ nhàng.
- **Tối đa 1 gợi ý Tiếng Việt ngắn**: Khi cần nhắc thao tác, chỉ hiện tối đa 1 gợi ý ngắn dễ hiểu (ví dụ: *"Hạ máy thấp hơn"* hoặc *"Nghiêng nhẹ sang trái"*), không hiện số độ góc, phần trăm hay mã kỹ thuật.
- **Thông số số học chỉ nằm trong màn hình debug ẩn**: Toàn bộ số liệu telemetry (`pitch`, `roll`, độ khớp, FPS, thông số cảm biến/AI) chỉ được hiển thị trong một màn hình debug ẩn dành cho kiểm thử.
- **Chọn nhanh nhóm dáng mẫu (`Nữ` / `Nam` / `Đôi` / `Nhóm`)**:
  - `NỮ`: Dáng đứng, ngồi thả chân, ngoái lại tôn chiều cao và thần thái chân dung.
  - `NAM`: Dáng tự nhiên ngang ngực tôn bờ vai và bố cục gọn gàng.
  - `ĐÔI`: Dáng nắm tay, tựa vai với khoảng cách tương tác tự nhiên.
  - `NHÓM`: Khung bố cục đa chủ thể cân đối cho nhóm bạn bè/gia đình.
- **Viền Dáng Mẫu (`Pose Outline`)**: Đường nét trắng mảnh có bóng tối nhẹ để nổi bật trên nền sáng; người dùng chỉ cần đưa chủ thể khớp vào dáng mẫu và bấm chụp.

### 4.3. Chế Độ Điện Thoại Flip Đặt Bàn & Tự Động Chụp (`Smart Auto-Shutter`)
- **Flip / Foldable Flex Mode**: Khi điện thoại gập mở góc 90°–120° (`HALF_OPENED`), tự động đẩy toàn bộ ống ngắm + viền dáng + thanh điểm số khổng lồ lên nửa màn hình trên để nhìn rõ từ xa 2–3m; nửa dưới đặt trên bàn biến thành bàn điều khiển cơ khí.
- **Smart Auto-Shutter**: Tự động đếm ngược 3-2-1 và chụp Burst 3 tấm (giữ tấm nét nhất) khi hội tụ đủ **4 điều kiện trong `600ms`**: (1) Khớp góc & viền dáng `>= 88%`, (2) Khớp xương đứng yên không nhòe chuyển động, (3) Tất cả người trong ảnh đều mở mắt, (4) Đã khóa nét AF/AE. Hỗ trợ thêm cử chỉ **giơ lòng bàn tay (`Palm Gesture`)** để kích hoạt từ xa.

### 4.4. Engine Filter Phim Nhựa 60FPS & Kho Tải Filter OTA (`.tigrpack`)
- **Pipeline Shader 5 bước trên GPU (`OpenGL ES 3.0 / AGSL` & `Metal`)**:
  1. Nội suy màu **3D LUT (`64x64x64` HaldCLUT lossless PNG)**.
  2. **Skin-Tone Protection**: Bảo vệ vùng màu da người châu Á tự nhiên, không ám bệt.
  3. **Halation**: Quầng sáng cam đỏ điện ảnh quanh vùng nguồn sáng mạnh.
  4. **Luminance Film Grain**: Hạt phim mịn phân bổ tự nhiên theo vùng tối/trung tính.
  5. **Optical Vignette & Soft Highlight Roll-off**.
- **Định dạng gói `.tigrpack` tải từ `backend/`**: Gồm `manifest.json` (metadata, thông số shader mặc định, `scene_tags` để AI tự gợi ý Filter hợp cảnh), `lut_hald8.png`, `preview.webp`, kiểm tra toàn vẹn bằng `SHA-256` và nạp nóng vào GPU không cần khởi động lại app.

### 4.5. Hệ Thống AI 2 Tầng: Model Tự Train Trên Máy (`$0 Quota`) + Cloud VLM Dự Phòng
1. **Tầng 1 — Mặc định 95% thời gian (`TigrisDirector` On-Device Custom Model)**:
   - Quy trình train tại `ml-training/`: Dùng kỹ thuật **Self-Supervised Perspective Warping** (tạo các góc máy nghiêng/cắt lỗi có nhãn toán học chính xác từ tập ảnh đẹp chuẩn) kết hợp **Teacher VLM Distillation**; chia dữ liệu nghiêm ngặt theo ID cảnh gốc (`GroupShuffleSplit`) **trước khi** tiền xử lý để chống Data Leakage.
   - Kiến trúc: `MobileNetV4-Small` (`224x224`) kết hợp vector tọa độ khớp xương + góc `IMU (pitch, roll)` -> 3 nhánh đầu ra: `Angle Delta Regression (Δpitch, Δroll, Δpan, zoom)`, `Top-3 Pose Template`, `Best Filter Tag`.
   - Xuất ra `tigris_director.tflite` (Android) & `TigrisDirector.mlpackage` (iOS) dung lượng ~6–10MB, chạy `<10ms` Offline hoàn toàn, miễn nhiễm lỗi hết Quota.
2. **Tầng 2 — Phân tích bối cảnh phức tạp (`FastAPI` Multi-Model Router)**:
   - Chỉ gọi khi user bấm *"AI Đạo Diễn Sâu"* hoặc độ tự tin model nội bộ thấp. Có sẵn Perceptual Hash Cache, Token Bucket Rate Limit và Circuit Breaker (`Gemini 2.5 Flash` -> tự chuyển sang model dự phòng nếu gặp `HTTP 429`).

---

## 5. Lộ Trình Triển Khai Từng Bước (Execution Phases)

*(Xem kế hoạch kỹ thuật chi tiết cho các phần còn lại tại [NEXT_PHASE_PLAN.md](./NEXT_PHASE_PLAN.md))*

- [x] **Phase 1 — Khởi tạo Nền móng (`shared-spec/` + `backend/` FastAPI + Seed & OTA Filter Packs)**:
  - [x] Thiết lập `shared-spec/schemas/tigrpack.schema.json`, `director_analyze_response.schema.json`, `shared-spec/poses/poses.json` + `taxonomy_v1.json`, `5` gói Filter 3D-LUT mẫu (`Tiger Gold 200`, `Obsidian Noir`, `Portra Velvet`, `CineStill 800T`, `Fuji Classic Jade`), và gói OTA thứ 7 (`Saigon Dusk 400`).
  - [x] Dựng `backend/` với `uv` (`Python 3.12`) theo kiến trúc miễn phí `$0/tháng`: API danh sách & tải gói `.tigrpack` + API AI Scene Director (Perceptual `64-bit dHash` Cache, Token Bucket Rate Limit, 3-state Circuit Breaker & `on_device_fallback`) + `Dockerfile` + `backend/evals/`.
- [x] **Phase 2 — Pipeline Tự Train Model (`ml-training/` -> Xuất `.tflite` & `.mlpackage`)**:
  - Đã hoàn thành bộ tổng hợp `15,600` mẫu (`SUN397` + `COCO` xóa người + nghiêng 3D homography + zoom đa tỷ lệ) chống rò rỉ nhóm, train `TigrisDirectorNet` trên Apple M4 MPS (`Pose@3 = 1.000`, `Shot-Scale F1 = 1.000`, `PitchMAE = 0.372°`, `RollMAE = 0.139°`), xuất & kiểm định parity `tigris_director_fp16.tflite` (`6.14 MB`) và `TigrisDirector.mlpackage` (`6.17 MB`).
- [x] **Phase 3 — App Android (`app/` — `com.loctandev.tigriscam`: Design System Hắc Hổ UI v2 + CameraX + OpenGL 3D-LUT + OTA Client)**:
  - Đã hoàn thành MVI + Spotless + Flavors (`sbx`, `pro`) + R8, giao diện tối giản trực quan Hắc Hổ Kim Thủy + Theme Studio `PHONG CÁCH`, CameraX + Shader 3D-LUT 60FPS + offscreen full-res capture, `8` khung dáng tĩnh, `6` filter đóng gói sẵn + `RemoteFilterSource`.
- [ ] **Phase 4 — App iOS (`ios/` — `com.loctandev.tigriscam`: Design System Hắc Hổ + AVFoundation + Metal EDR 3D-LUT + CoreHaptics + OTA Filter Vault)**:
  - Khởi tạo Xcode project chuẩn Swift 6 / iOS 17+, dựng UI Hắc Hổ đồng bộ, tích hợp pipeline Zero-copy Metal 3D-LUT + CoreHaptics, nạp `TigrisDirector.mlpackage` và kho tải Filter OTA.
- [ ] **Phase 5 — Đấu Nối AI Căn Góc, Flip Auto-Shutter & Bộ Hồ Sơ Phỏng Vấn**:
  - [x] Chặng 1 (Android): Mở rộng đủ `18` khung dáng (`HALF_BODY` / `PORTRAIT_CLOSEUP`), nhúng `MediaPipe` + `tigris_director_fp16.tflite` + `IMU` + `WindowManager Flip Mode`, khung dáng động (`Dynamic Anchor`), gợi ý nâng/hạ máy trực quan, `Smart Auto-Shutter` (`Open_Palm` + mở mắt), và màn hình `AI Telemetry Debug` ẩn.
  - [x] Chặng 2 (Backend & Evals): Bộ test `pytest` + `backend/evals/` kiểm định JSON Schema, `64-bit dHash` cache, và failover Circuit Breaker `429` + gói OTA `saigon_dusk_400`.
  - [ ] Chặng 3 (iOS): Nhúng `Apple Vision` + `TigrisDirector.mlpackage` + `CoreMotion` trên iOS.

---

## 6. Lệnh Bắt Đầu Nhanh Khi Mở Workspace Mới

Khi mở thư mục `/Users/loc.nguyen2/AndroidStudioProjects/TIGRISCAM` làm **Project Workspace** trong Antigravity, xem chi tiết các chặng tiếp theo trong `NEXT_PHASE_PLAN.md` và nhắn cho Agent:

> *"Đọc `NEXT_PHASE_PLAN.md` và bắt đầu triển khai Chặng 1 bằng `/swarm`: bổ sung đủ 18 khung dáng, nhúng `tigris_director_fp16.tflite` + `MediaPipe`, làm khung dáng động + `Smart Auto-Shutter`, kiểm tra và cài lên máy Samsung."*
