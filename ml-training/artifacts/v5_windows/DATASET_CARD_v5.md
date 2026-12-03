# Dataset Card — `TIGRIS CAM v5 Windows` (Large-Scale SUN397/COCO + Vietnam/Asia + Open-License CC)

> Tài liệu mô tả nguồn dữ liệu, giấy phép, phân bố quy mô lớn, bộ lọc chất lượng và hạn chế của bộ dữ liệu **`data\v5`** dùng để huấn luyện **`TigrisDirectorNet v5`** trên Windows (`NVIDIA GeForce GTX 1650`).

---

## 1. Nguồn Dữ Liệu & Giấy Phép (`100%` Nguồn Công Khai / Giấy Phép Mở)

Không cào dữ liệu tự động từ TikTok; toàn bộ `12,836` nguồn gốc (`38,508` mẫu tổng hợp) đến từ các nguồn công khai hợp lệ:

1. **`sun397` (`tanganke/sun397`, HuggingFace Datasets):**
   - **Quy mô:** `6,000` ảnh nền cảnh thực (`154` lớp SUN397 ánh xạ vào `12` bối cảnh TIGRIS) → **`18,000` mẫu**.
2. **`coco` (`detection-datasets/coco`, HuggingFace Datasets):**
   - **Quy mô:** `4,000` ảnh đời thực có hộp bao người → tự động xóa tiền cảnh (`cv2.inpaint`) để học bố cục và vị trí vàng (`9` bối cảnh) → **`12,000` mẫu**.
3. **`vnasia_commons` (Wikimedia Commons API — Script `03` & lọc provenance ở Script `04`):**
   - **Quy mô:** `960` ảnh tải ban đầu, qua bộ lọc nguồn gốc chặt chẽ loại bỏ `319` ảnh ngoài khu vực → giữ **`641` ảnh VN/Đông Á xác thực** (`336` ảnh xác thực Việt Nam) → **`1,923` mẫu**.
4. **`vietnam_open` (Wikimedia Commons GPS Geosearch + Openverse — Script `04`):**
   - **Quy mô:** **`1,440` ảnh Việt Nam** (`120` ảnh × `12` bối cảnh; `162` ảnh có người được đưa vào hàng đợi inpaint) → **`4,320` mẫu**.
5. **`user_local` (Openverse CC Portraits + YouTube CC Tutorials — Script `06` → Script `05`):**
   - **Openverse CC (`photos`):** **`477` ảnh** người tạo dáng qua bộ lọc MediaPipe ("4 NÊN – 4 TRÁNH"): `401` `CC BY`, `54` `CC BY-SA`, `17` `CC0`, `5` `PDM` → sau bước ingest (`--require-person`, kiểm tra sharpness ở `320px`) giữ **`450` ảnh** (`1,350` mẫu).
   - **YouTube Creative Commons (`videos`):** **`19` video `.mp4`** hướng dẫn chụp ảnh/tạo dáng mang nhãn `Creative Commons Attribution license (reuse allowed)` (tổng `496` mục ghi công trong [`open_media_attribution.csv`](./open_media_attribution.csv); sửa lỗi format bằng `-f "bv*[height<=720][ext=mp4]/b[height<=720]/bv*/b"` không cần `ffmpeg`, không gặp anti-bot block). Qua bước trích keyframe mỗi `2.0s` (lọc nhòe Laplacian & trùng lặp dHash, bỏ `78` frame không có người) giữ **`305` khung hình sắc nét** (`915` mẫu).
   - **Tổng `user_local`:** `755` khung hình gốc → **`2,265` mẫu** *Curated Aesthetic Inverse-Warping*.
   - **Thư mục tự lưu của người dùng (`data\user_media\<12_scene>\`):** Đã tạo sẵn 12 thư mục con theo bối cảnh để người dùng tự thả clip/ảnh cá nhân vào khi cần tinh chỉnh thêm.

---

## 2. Thống Kê Phân Bố Theo Split, Nguồn & Bối Cảnh

| Split | Tổng mẫu | `sun397` | `coco` | `vietnam_open` | `user_local` | `vnasia_commons` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | **30,786** | 14,409 | 9,591 | 3,456 | 1,800 | 1,530 |
| **`val`** | **3,894** | 1,731 | 1,269 | 432 | 264 | 198 |
| **`test`** | **3,828** | 1,860 | 1,140 | 432 | 201 | 195 |
| **Tổng** | **38,508** | **18,000** | **12,000** | **4,320** | **2,265** | **1,923** |

### Phân bố theo 12 bối cảnh (`scene_class`)
| Bối cảnh | `train` | `val` | `test` | Tổng mẫu |
| :--- | :---: | :---: | :---: | :---: |
| `open_plaza` | 4,362 | 555 | 534 | 5,451 |
| `park_foliage` | 3,681 | 438 | 438 | 4,557 |
| `indoor_window` | 3,027 | 411 | 399 | 3,837 |
| `street_walkway` | 3,018 | 387 | 354 | 3,759 |
| `cafe_table` | 2,910 | 333 | 345 | 3,588 |
| `waterfront_beach` | 2,700 | 312 | 363 | 3,375 |
| `ledge_bench` | 2,295 | 327 | 288 | 2,910 |
| `night_city` | 2,253 | 276 | 294 | 2,823 |
| `corridor_arch` | 1,764 | 201 | 252 | 2,217 |
| `wall_facade` | 1,722 | 255 | 195 | 2,172 |
| `railing_balcony` | 1,686 | 183 | 198 | 2,067 |
| `stairs_steps` | 1,368 | 216 | 168 | 1,752 |

---

## 3. Bộ Lọc Chất Lượng & Chống Rò Rỉ Dữ Liệu

- **Lọc người "4 NÊN – 4 TRÁNH" (`06_fetch_open_license_media.py`):** `MediaPipe PoseLandmarker` yêu cầu thấy rõ cả vai lẫn hông và tỷ lệ chiều cao hộp người nằm trong `[0.30, 0.90]`.
- **Trích xuất video không rò rỉ (`05_ingest_local_tiktok_or_photos.py`):** Toàn bộ keyframe từ cùng 1 video YouTube `yt_<id>.mp4` chia sẻ chung một `source_image_id`, nên luôn rơi cùng về `train`, `val` hoặc `test` (`zero_group_leakage = true`).
- **Xóa người giữ nền (`inpaint_persons`):** Áp dụng cho `coco`, ảnh VN/Asia có người, và toàn bộ `user_local` để mô hình học bố cục từ hình học cảnh thay vì "ăn gian" từ vị trí tay chân.

---

## 4. Hạn Chế & Ghi Công

1. **Hạn chế đã biết:**
   - Số lượng ảnh người thật CC theo từng cảnh vẫn chưa hoàn toàn đồng đều (ví dụ `railing_balcony`: `6` ảnh Openverse, `corridor_arch`: `14`, `open_plaza`: `14`, `stairs_steps`: `17` — trong khi `indoor_window`: `83`, `waterfront_beach`: `77`).
   - Ảnh Openverse sử dụng thumbnail ~500px; keyframe video YouTube CC thuộc nhóm hướng dẫn chụp ảnh nói chung (`_auto`, gán cảnh tự động bởi `AutoSceneClassifier` v4) chứ không phải clip check-in địa danh Việt Nam như TikTok.
   - Đã tạo sẵn `ml-training/data/user_media/<12_scene>/` để người dùng có thể chủ động lưu các clip/ảnh tự chọn và fine-tune tiếp bất cứ lúc nào.
2. **Ghi công & Gỡ bỏ:** Toàn bộ `496` nguồn Openverse/YouTube CC được ghi công đầy đủ tại [`open_media_attribution.csv`](./open_media_attribution.csv).
