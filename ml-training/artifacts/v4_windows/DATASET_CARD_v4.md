# Dataset Card — `TIGRIS CAM v4 Windows` (Open-License / Creative Commons)

> Tài liệu mô tả nguồn gốc, giấy phép, phân bố dữ liệu, bộ lọc chất lượng và giới hạn của bộ dữ liệu huấn luyện **`TigrisDirectorNet v4`** được xây dựng hoàn toàn từ nguồn giấy phép mở trên Windows (`NVIDIA GeForce GTX 1650`).

---

## 1. Nguồn Dữ Liệu & Giấy Phép (`Open-License Only`)

Toàn bộ dữ liệu mới thu thập cho bản `v4` đều sử dụng **API công khai hợp lệ và giấy phép mở** (không cào dữ liệu từ TikTok, không vượt tường chặn/CAPTCHA):

1. **Dữ liệu nền bối cảnh Việt Nam (`source_dataset = "vietnam_open"`):**
   - **Nguồn:** Wikimedia Commons API (`commons_vn` truy vấn theo địa danh Việt Nam: `531` ảnh; `commons_geo` truy vấn GPS geosearch tại 22 điểm check-in Việt Nam: `189` ảnh).
   - **Giấy phép:** Các tài nguyên công cộng / Creative Commons trên Wikimedia Commons.
   - **Quy mô:** `720` ảnh nguồn (`60` ảnh × `12` bối cảnh) → `2,160` mẫu sau khi tổng hợp 3 góc nhìn (`train: 1,728`, `val: 216`, `test: 216`). Có `78` ảnh chứa người được tự động phát hiện và xóa tiền cảnh (`cv2.inpaint`) trước khi biến đổi phối cảnh.

2. **Dữ liệu ảnh người thật tạo dáng giấy phép CC (`source_dataset = "user_local"`):**
   - **Nguồn:** Openverse API (`/v1/images/`), chỉ giữ các giấy phép cho phép sử dụng mở (`cc0`, `pdm`, `by`, `by-sa`, loại bỏ `mature` và `NC`/`ND`).
   - **Phân bố giấy phép trong 166 ảnh tải về (`open_media_attribution.csv`):**
     - `CC BY`: `138` ảnh
     - `CC BY-SA`: `19` ảnh
     - `CC0`: `8` ảnh
     - `PDM` (Public Domain Mark): `1` ảnh
   - **Video hướng dẫn YouTube CC:** Đã thử truy vấn bằng `yt-dlp` với bộ lọc `Creative Commons`, tuy nhiên không thu được video hợp lệ (`yt-dlp` thoát với mã `1` ở truy vấn đầu tiên; ghi nhận `0` video YouTube CC trong tập dữ liệu này).
   - **Quy mô sau bước Ingest (`05_ingest_local_tiktok_or_photos --require-person`):** `158` ảnh sắc nét giữ lại (`8` ảnh bị loại do không đạt ngưỡng person/sharpness ở kích thước `320px`) → `474` mẫu theo cơ chế *Curated Aesthetic Inverse-Warping* (`train: 378`, `val: 48`, `test: 48`).

---

## 2. Thống Kê Phân Bố Theo Split, Nguồn & Bối Cảnh

| Split | Tổng số mẫu | `vietnam_open` | `user_local` | Tỷ lệ |
| :--- | :---: | :---: | :---: | :---: |
| **`train`** | **2,106** | 1,728 | 378 | ~80.0% |
| **`val`** | **264** | 216 | 48 | ~10.0% |
| **`test`** | **264** | 216 | 48 | ~10.0% |
| **Tổng cộng** | **2,634** | **2,160** | **474** | **100%** |

### Phân bố theo 12 bối cảnh (`scene_class`)
| Bối cảnh (`scene_class`) | `train` | `val` | `test` | Tổng mẫu |
| :--- | :---: | :---: | :---: | :---: |
| `cafe_table` | 162 | 21 | 18 | 201 |
| `stairs_steps` | 165 | 18 | 18 | 201 |
| `ledge_bench` | 237 | 21 | 21 | 279 |
| `railing_balcony` | 153 | 18 | 18 | 189 |
| `street_walkway` | 180 | 24 | 27 | 231 |
| `wall_facade` | 159 | 21 | 21 | 201 |
| `park_foliage` | 168 | 18 | 21 | 207 |
| `waterfront_beach` | 183 | 24 | 24 | 231 |
| `indoor_window` | 207 | 33 | 33 | 273 |
| `corridor_arch` | 159 | 27 | 21 | 207 |
| `night_city` | 162 | 21 | 24 | 207 |
| `open_plaza` | 171 | 18 | 18 | 207 |

---

## 3. Bộ Lọc Chất Lượng & Cơ Chế Chống Rò Rỉ Dữ Liệu

- **Lọc nhiễu văn bản & ảnh kỹ thuật:** Loại bỏ bản đồ, biểu tượng, scan trắng đen (`mean_sat < 0.045`), nền cắt ghép trắng (`white_fraction > 0.16`), và kiểm tra độ sáng theo ngày/đêm (`night_city` yêu cầu `luma <= 0.46`; cảnh ngoài trời ban ngày yêu cầu `luma >= 0.21`).
- **Khử trùng lặp (`Deduplication`):** Kiểm tra trùng tuyệt đối qua `SHA-1` và trùng gần đúng qua `64-bit dHash` (`Hamming <= 6`).
- **Lọc người & bố cục ("4 NÊN – 4 TRÁNH") trong `06_fetch_open_license_media.py`:** Dùng `MediaPipe PoseLandmarker` (`IMAGE` mode) giữ lại các ảnh có ít nhất 1 người thấy rõ cả **vai (`11`/`12`)** lẫn **hông (`23`/`24`)**, đồng thời chiều cao hộp bao người lớn nhất nằm trong khoảng **`[0.30, 0.90]`** chiều cao khung hình để loại bỏ selfie dí sát mặt hoặc người quá nhỏ.
- **Chống rò rỉ nhóm (`Zero Group Leakage`):** Mọi phân tách `train / val / test` được thực hiện theo **`source_image_id`** bằng `GroupShuffleSplit` **trước khi** sinh 3 biến thể phối cảnh, và được xác minh tự động bằng `assert_no_group_leakage` (`zero_group_leakage = true`).

---

## 4. Hạn Chế Đã Biết & Quy Trình Gỡ Ảnh (`Takedown / Attribution`)

1. **Hạn chế dữ liệu:**
   - Tập ảnh `user_local` (`158` ảnh Openverse) được thu thập tự động theo từ khóa truy vấn mở trên web chứ chưa qua bước chọn tay từng bức theo gu thẩm mỹ cá nhân (do đó khi train đặt trọng số `--user-local-weight 3.0` thay vì `5.0`).
   - Ảnh từ Openverse sử dụng thumbnail độ phân giải ~500px (sau đó đưa về `320px` cho `raw_images` và `224x224` khi nạp mô hình) nên đủ cho huấn luyện backbone `MobileNetV4-Small`, nhưng một số bối cảnh ít ảnh chân dung CC như `railing_balcony` (`3` ảnh) hay `cafe_table` (`7` ảnh) vẫn cần bổ sung thêm ảnh chụp thực tế của người dùng về sau.
   - Phần dữ liệu nền gốc `SUN397` / `COCO` của bản `v3` (`15,600+` mẫu) không nằm trên máy Windows này; bản `v4` kế thừa tri thức từ trọng số `tigris_director_v3_fp16.npz` và tinh chỉnh trên `2,634` mẫu Việt Nam/CC với tốc độ học thấp (`1.5e-4`).

2. **Ghi công & Cách gỡ bỏ ảnh:**
   - Toàn bộ metadata bản quyền (`creator`, `license`, `license_url`, `foreign_landing_url`) của `166` ảnh được lưu tại [`open_media_attribution.csv`](./open_media_attribution.csv) và `ml-training/data/open_media/attribution.jsonl`.
   - Nếu chủ sở hữu bản quyền hoặc người dùng muốn gỡ bất kỳ ảnh nào theo `id` hoặc `file`, chỉ cần xóa file ảnh tương ứng trong `ml-training/data/open_media/photos/`, xóa dòng khớp `source_image_id` khỏi `raw_index.jsonl`, `splits.json`, `manifests/*.jsonl`, hoặc dựng lại `data/` từ đầu bằng script `04` và `06`.
