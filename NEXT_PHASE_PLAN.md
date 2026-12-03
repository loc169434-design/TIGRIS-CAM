# TIGRIS CAM — Kế Hoạch Triển Khai Chi Tiết Các Chặng Tiếp Theo (`NEXT_PHASE_PLAN.md`)

> Tài liệu này nối tiếp [TIGRIS_CAM_MASTER_SPEC.md](./TIGRIS_CAM_MASTER_SPEC.md), mô tả chi tiết từng bước kỹ thuật, cấu trúc file, kiến trúc miễn phí `$0/tháng` và tiêu chí nghiệm thu cho **3 chặng tiếp theo**.

---

## 0. Hiện trạng đã hoàn thành (`origin/main` @ `b26d838`)

- **Android App (`app/` — Phase 3 + UI v2 tối giản Hắc Hổ Kim Thủy):**
  - Build chuẩn `AGP 9.3.3` / `Kotlin 2.2.10` / `Compose BOM 2026.02.01` / `compileSdk = 37` / `minSdk = 28` / `targetSdk = 36`, 2 flavor `sbx` & `pro`, Spotless (`ktlint`), R8 release.
  - CameraX + OpenGL ES 3.0 3D-LUT 60fps + Offscreen Full-Res Capture lưu `MediaStore` giữ EXIF; `6` gói màu phim chuẩn (`original`, `tiger_gold_200`, `obsidian_noir`, `portra_velvet`, `cinestill_800t`, `fuji_classic_jade`) kèm `SHA-256` & client OTA sẵn sàng (`RemoteFilterSource`).
  - Giao diện UI v2 trực quan: đường cân bằng ngang đổi vàng, chạm lấy nét + thanh chỉnh sáng mặt trời, chế độ `DÁNG` (`8` khung nét vẽ trắng) / `MÀU` (ảnh mẫu qua LUT), màn `PHONG CÁCH` tối giản, `92/92` JVM unit tests pass và đã cài chạy thực tế trên Samsung `SM-S711B`.
- **On-Device ML Pipeline (`ml-training/` — Phase 2):**
  - [taxonomy_v1.json](./shared-spec/poses/taxonomy_v1.json): `12` bối cảnh, `3` cỡ khung hình (`FULL_BODY`, `HALF_BODY`, `PORTRAIT_CLOSEUP`), `18` dáng (`HER` / `HIM` / `DUO` / `CREW`), `6` filter.
  - Tập `15,600` mẫu (`311.33 MB`) từ `SUN397` + `COCO` xóa người (`inpainting`) + biến dạng góc nghiêng 3D (`pitch ∈ [-22°, +22°]`, `roll ∈ [-18°, +18°]`) + zoom đa tỷ lệ (`0.5x–2.4x`), kiểm định `zero_group_leakage = true`.
  - Kết quả đánh giá trên tập `test` (`n = 1,560`, 1,000-bootstrap 95% CI): `Pose@3 = 1.000`, `Shot-Scale Macro-F1 = 1.000`, `Scene@1 = 0.532`, `Filter@1 = 0.389`, `Pitch MAE = 0.372°`, `Roll MAE = 0.139°`, `Zoom MAE = 0.019 log2`, `Anchor MAE = 0.058` — vượt cả `NaiveBaseline` lẫn `LinearProbeBaseline`.
  - Đã xuất & kiểm tra sai số FP16 (`< 5e-2`):
    - Android LiteRT: `ml-training/export/out/tigris_director_fp16.tflite` (`6.14 MB`, `p50 = 0.95 ms`)
    - iOS CoreML: `ml-training/export/out/TigrisDirector.mlpackage` (`6.17 MB`, `p50 = 0.31 ms`)
    - `12/12` pytest pass.

---

## 1. Chặng 1 (Ưu tiên #1) — Đấu Nối On-Device AI vào App Android (`app/`)

- [x] **Hoàn thành Chặng 1** (`1d92857`): `18` khung dáng, `tigris_director_fp16.tflite` + `MediaPipe`, khung dáng động + `Smart Auto-Shutter`, và màn hình `AI Telemetry Debug`.

> **Ước tính thời gian qua `/swarm`:** ~`25 – 40 phút` (có thể tách làm 2 nhịp: nhịp A gắn AI gợi ý dáng + khung dáng động ~20 phút, nhịp B gắn `Smart Auto-Shutter` ~15 phút).

### Bước 1.1 — Mở rộng đủ `18` khung dáng khớp `taxonomy_v1.json`
- Sinh và xử lý thêm `10` hình nét vẽ trắng trên nền trong suốt cho `HALF_BODY` và `PORTRAIT_CLOSEUP` (bổ sung cùng `8` dáng `FULL_BODY` hiện có):
  1. `her_cafe_chin_rest` (`HER`, `HALF_BODY`, *"Chống cằm bàn cafe"*)
  2. `her_balcony_lean` (`HER`, `HALF_BODY`, *"Tựa lan can"*)
  3. `her_portrait_side_glow` (`HER`, `PORTRAIT_CLOSEUP`, *"Chân dung góc nghiêng"*)
  4. `her_portrait_hand_hair` (`HER`, `PORTRAIT_CLOSEUP`, *"Chân dung vuốt tóc"*)
  5. `him_cafe_lean_forward` (`HIM`, `HALF_BODY`, *"Ngồi tựa bàn"*)
  6. `him_railing_look_away` (`HIM`, `HALF_BODY`, *"Tựa lan can nhìn xa"*)
  7. `him_portrait_three_quarter` (`HIM`, `PORTRAIT_CLOSEUP`, *"Chân dung nam 3/4"*)
  8. `duo_halfbody_embrace` (`DUO`, `HALF_BODY`, *"Cặp đôi bán thân"*)
  9. `duo_portrait_cheek` (`DUO`, `PORTRAIT_CLOSEUP`, *"Chân dung đôi cận mặt"*)
  10. `crew_table_toast` (`CREW`, `HALF_BODY`, *"Nhóm ngồi bàn"*)
- Cập nhật `shared-spec/poses/poses.json` và `app/src/main/assets/poses/` kèm thuộc tính `category` và `shotScale`.

### Bước 1.2 — Engine Suy Luận On-Device (`app/src/main/java/com/loctandev/tigriscam/ai/`)
- Đóng gói `tigris_director_fp16.tflite` và `tigris_director_meta.json` vào `app/src/main/assets/ml/`, thêm `androidResources { noCompress += "tflite" }` trong `app/build.gradle.kts`.
- Bổ sung dependencies vào `gradle/libs.versions.toml`:
  - `com.google.ai.edge.litert:litert`
  - `com.google.mediapipe:tasks-vision`
- Gắn `CameraX ImageAnalysis` (`STRATEGY_KEEP_ONLY_LATEST`, chạy nền `10–12 FPS`, khoảng `90–100 ms/frame`) tách biệt hoàn toàn khỏi luồng GPU shader `60 FPS`; tự hạ nhịp xuống `4 FPS` nếu `PowerManager` báo nhiệt độ máy cao.
- Luồng xử lý mỗi nhịp AI:
  1. `MediaPipe` Pose Landmarker & Face/Gesture: đếm số người (`0 / 1 / 2 / 3+`), lấy 33 khớp xương, kiểm tra nhắm/mở mắt (`eyeBlink`) và cử chỉ giơ lòng bàn tay (`Open_Palm`).
  2. Chuẩn bị `image [1, 3, 224, 224]` (`[0, 1]`) + `telemetry [1, 7]` (`sin/cos pitch`, `sin/cos roll`, `log2(zoom)`, `subject_group`, `shot_scale_hint`).
  3. Chạy `TigrisDirectorInterpreter` (`LiteRT`) -> ra xác suất `12` cảnh, `3` cỡ khung, `18` dáng, `6` filter, và `(Δpitch, Δroll, Δzoom, anchor_cx, anchor_cy, anchor_h)`.
  4. Làm mượt kết quả bằng **EMA (`alpha = 0.25`)** và khóa chống nhảy gợi ý (**hysteresis `1.2s`**) để khung dáng trên màn hình không bị rung.

### Bước 1.3 — Giao diện AI Trực Quan "Hình Ảnh Thay Chữ"
- **Tự xếp Top-3 dáng & gợi ý màu:** Đưa 3 dáng hợp bối cảnh + độ zoom hiện tại lên đầu dải `DÁNG` (đánh dấu chấm vàng `#D4AF37` nhỏ; không ghi đè nếu người dùng vừa bấm chọn dáng thủ công).
- **Khung dáng động (`Dynamic Pose Anchor`):** Dịch chuyển & co giãn `PoseOutlineOverlay` theo `(anchor_cx, anchor_cy, anchor_h)` khớp đúng lên mép ghế/bậc thềm/người thật; tính điểm khớp xương với dáng mẫu và đổi viền sang **vàng `#D4AF37` + rung khấc nhẹ** khi `poseMatchScore >= 0.88`.
- **Mũi tên căn góc & Màn Debug ẩn:** Hiện mũi tên mảnh lên/xuống kèm tối đa 1 câu nhắc ngắn (*"Hạ máy thấp chút"*, *"Nâng máy lên"*) khi lệch `|Δpitch| > 4°`. Nhấn giữ `2s` vào nút `PHONG CÁCH` để mở bảng `AI Telemetry Debug` ẩn (xem latency ms, FPS AI, xác suất cảnh/cỡ khung, nhiệt độ).

### Bước 1.4 — `Smart Auto-Shutter` (Chụp Rảnh Tay Tabletop / Tripod)
- Bật/tắt chế độ tự động chụp khi đặt máy (`HALF_OPENED_TABLETOP` hoặc Tripod):
  - Hiển thị vòng đếm ngược vàng `3–2–1` quanh `TigerShutterButton` và tự bấm chụp khi giữ ổn định **`600 ms`** thỏa đồng thời: (1) khớp dáng `>= 88%` hoặc nhận diện `Open_Palm`, (2) chủ thể đứng yên không nhòe chuyển động, (3) tất cả người trong khung hình đều mở mắt.

### Bước 1.5 — Kiểm chứng Chặng 1
- Unit tests cho `TigrisDirectorInterpreter` (shape/output), EMA + hysteresis, logic tính `poseMatchScore`, và state machine `Smart Auto-Shutter`.
- Chạy `./gradlew :app:spotlessCheck :app:assembleSbxDebug :app:testSbxDebugUnitTest :app:assembleProRelease`.
- Cài trực tiếp lên thiết bị thật Samsung `SM-S711B` (`adb`), kiểm tra mượt preview `60 FPS`, độ trễ inference `< 15 ms` và giữ nhiệt độ ổn định.

---

## 2. Chặng 2 — Backend `FastAPI` + Hạ Tầng Miễn Phí `$0/tháng` (`backend/`)

- [x] **Hoàn thành Chặng 2**: `backend/` FastAPI (`Python 3.12` + `uv`), gói OTA thứ 7 `saigon_dusk_400`, Perceptual `64-bit dHash` Cache, Token Bucket Rate Limiter, 3-state Circuit Breaker, `Dockerfile` (`$0/tháng`), `pytest`, và `backend/evals/`.

> **Ước tính thời gian qua `/swarm`:** ~`20 – 30 phút`.

### Bước 2.1 — Kiến Trúc Deploy `$0/tháng` (Không cần thẻ tín dụng)
| Thành phần | Dịch vụ Free | Vai trò & Giới hạn an toàn |
|---|---|---|
| **Kho `.tigrpack` & `catalog.json`** | **GitHub Pages / Releases** hoặc **Cloudflare R2** | Lưu file LUT tĩnh + SHA-256, `10 GB` free, `$0` băng thông tải về |
| **Server `FastAPI` (`Python 3.12` + `uv`)** | **Hugging Face Spaces (Docker)** hoặc **Render Free** *(hoặc Cloud Run)* | `2 vCPU / 16 GB RAM` miễn phí, tự build từ `Dockerfile` |
| **VLM Cloud (`AI Đạo Diễn Sâu`)** | **Google AI Studio Free Key (`Gemini 2.5 Flash` / `Flash-Lite`)** | Không gắn thẻ = khóa cứng `$0`; vượt quota trả `429` tự fallback về `.tflite` |
| **Test nhanh qua USB** | `adb reverse tcp:8000 tcp:8000` | Điện thoại Samsung gọi thẳng `localhost:8000` trên Mac M4 |

### Bước 2.2 — Cấu trúc & API trong `backend/`
- `GET /health`: Kiểm tra trạng thái server & model gateway.
- `GET /v1/filters/catalog` & `GET /v1/filters/{pack_id}/pack`: Trả danh sách `.tigrpack` khớp `RemoteFilterSource.kt` đã viết sẵn trong app Android; thêm ít nhất 1 gói màu mới thứ 7 (ví dụ `saigon_dusk_400`) để kiểm chứng tải OTA nóng vào app không cần cập nhật APK.
- `POST /v1/director/analyze`: Cổng VLM dự phòng khi người dùng chủ động yêu cầu *"AI Đạo Diễn Sâu"*:
  - **Perceptual Hash Cache (`64-bit dHash`):** Trùng cảnh tương tự trả kết quả từ cache trong `< 5 ms`, không tốn request Gemini.
  - **Token Bucket Rate Limiter:** Giới hạn theo thiết bị/IP chống spam.
  - **Circuit Breaker:** `Gemini 2.5 Flash` -> `Gemini 2.5 Flash-Lite` -> graceful fallback về `.tflite` trên máy khi gặp `HTTP 429` hoặc timeout.

### Bước 2.3 — Bộ Đánh Giá `backend/evals/` & Test End-to-End
- Suite kiểm định schema JSON, tỷ lệ cache hit, kịch bản Circuit Breaker khi mock `HTTP 429` và độ khớp bối cảnh trên tập ảnh thử nghiệm.
- Cấu hình `FILTER_VAULT_BASE_URL` cho flavor `sbx` qua `adb reverse` để test tải nóng gói filter mới từ server về Samsung `SM-S711B`.

---

## 3. Chặng 3 — App iOS Native (`ios/TigrisCam/`)

> **Ước tính thời gian qua `/swarm`:** ~`35 – 50 phút`.

- Khởi tạo Xcode project `Swift 6.0 Language Mode` (Strict Concurrency, `iOS 17.0+`, **Zero 3rd-party dependencies**): `CameraActor` (`AVFoundation`), `MetalRenderActor` (`Metal` 5-step 3D-LUT + offscreen capture), `DirectorAIActor` (`Apple Vision` + `CoreML` + `CoreMotion`), `CoreHaptics`.
- Tái sử dụng 100% tài nguyên dùng chung từ `shared-spec/` (`seed-filters/`, `poses/`, `taxonomy_v1.json`, bảng màu Hắc Hổ Kim Thủy) và nạp thẳng file `ml-training/export/out/TigrisDirector.mlpackage` (`6.17 MB`, `0.31 ms` trên Apple Silicon) đã huấn luyện & kiểm định ở Phase 2.

---

## 4. Lệnh Bắt Đầu Nhanh Cho Các Phiên Tiếp Theo

- **Bắt đầu Chặng 1 (Đấu nối AI vào Android):**
  > *"Đọc `NEXT_PHASE_PLAN.md` và bắt đầu triển khai Chặng 1 bằng `/swarm`: bổ sung đủ 18 khung dáng, nhúng `tigris_director_fp16.tflite` + `MediaPipe`, làm khung dáng động + `Smart Auto-Shutter`, kiểm tra và cài lên máy Samsung."*
- **Bắt đầu Chặng 2 (Backend FastAPI `$0/tháng` + OTA Filter):**
  > *"Đọc `NEXT_PHASE_PLAN.md` và triển khai Chặng 2 (`backend/` FastAPI + `evals/` + `Dockerfile` chạy trên Hugging Face Spaces / `$0` tier) rồi test tải filter OTA qua `adb reverse` trên máy Samsung."*
- **Bắt đầu Chặng 3 (App iOS Native):**
  > *"Đọc `NEXT_PHASE_PLAN.md` và `TIGRIS_CAM_MASTER_SPEC.md`, khởi tạo Chặng 3 (`ios/TigrisCam/` Swift 6 + Metal + `TigrisDirector.mlpackage`)."*
