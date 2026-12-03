# Cẩm Nang Kiến Thức Nhiếp Ảnh Thực Chiến & Liên Kết Kiến Trúc `TigrisDirectorNet`

> Tài liệu tổng hợp nguyên lý nhiếp ảnh chân dung, bố cục khung hình, ánh sáng và ngôn ngữ màu phim dùng làm cơ sở lý thuyết cho hệ thống **AI Đạo Diễn Góc Máy & Tạo Dáng On-Device (`TigrisDirectorNet`)** của **TIGRIS CAM**.

---

## Tổng Quan Ánh Xạ Từ Nguyên Lý Nhiếp Ảnh Sang Đầu Ra Mô Hình

Trong `TIGRIS CAM`, các nguyên lý nhiếp ảnh kinh điển được số hóa thành **5 đầu ra song song** từ `TigrisDirectorNet` (`MobileNetV4-Conv-Small` + vector `telemetry` 7 chiều của cảm biến IMU) kết hợp với cơ chế **Học Ngược Thẩm Mỹ (`Curated Aesthetic Inverse-Warping`)**:

| Đầu ra của `TigrisDirectorNet` | Đại lượng vật lý / Nhiếp ảnh tương ứng | Vai trò trên ống ngắm `TIGRIS CAM` |
| :--- | :--- | :--- |
| `camera_reg[0]` (`delta_pitch_deg`) | Độ chúc/ngẩng máy theo trục dọc (`Pitch`) | Mũi tên nhắc nâng/hạ máy khi lệch `> 4°` |
| `camera_reg[1]` (`delta_roll_deg`) | Độ nghiêng đường chân trời (`Roll`) | Thanh cân bằng chân trời đổi vàng `#D4AF37` khi thẳng |
| `camera_reg[2]` (`delta_zoom_log2`) | Thay đổi tiêu cự / cỡ khung (`log2(zoom)`) | Gợi ý thu gọn (`1x`/`2x`) hoặc mở rộng (`0.5x`) |
| `camera_reg[3:6]` (`anchor_cx, anchor_cy, anchor_h`) | Vị trí vàng & chiều cao tương đối của chủ thể | Dịch chuyển và co giãn `PoseOutlineOverlay` động |
| `pose_logits` (`18` lớp) | Tư thế tạo dáng phù hợp ngữ cảnh & nhóm người | Xếp hạng Top-3 dáng mẫu (`HER`/`HIM`/`DUO`/`CREW`) |
| `shot_scale_logits` (`3` lớp) | Cỡ khung `FULL_BODY` / `HALF_BODY` / `PORTRAIT_CLOSEUP` | Đồng bộ dáng mẫu với khoảng cách & tiêu cự đang chọn |
| `scene_logits` (`12` lớp) & `filter_logits` (`6` lớp) | Bối cảnh chụp thực tế & màu phim điện ảnh | Tự động gợi ý Filter 3D-LUT khớp ánh sáng/cảnh |

---

## Chương 1: Quy Tắc 1/3 (`Rule of Thirds`) & Các Điểm Vàng Bố Cục

### 1.1. Nguyên lý nhiếp ảnh
- Chia khung hình thành 9 ô bằng 2 đường ngang và 2 đường dọc cách đều nhau. Bốn giao điểm của lưới là **các điểm mạnh (power points)** — nơi mắt người tự nhiên hướng tới đầu tiên.
- Đặt chủ thể vào giữa khung (`bullseye`) tạo cảm giác tĩnh, đơn điệu (chỉ hiệu quả khi ảnh có **tính đối xứng kiến trúc** mạnh như hành lang mái vòm hoặc cầu thang chính diện).
- Trong ảnh chân dung đứng/ngồi, trục mắt hoặc khuôn mặt thường đặt gần đường ngang `1/3` trên (`y ≈ 0.25–0.35`), còn trục thân người đặt dọc theo đường `1/3` trái/phải (`x ≈ 0.33` hoặc `0.67`) tùy hướng nhìn.

### 1.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Tọa độ neo dự đoán **`anchor_cx` và `anchor_cy`** trong `camera_reg[3:5]` không cố định ở `(0.50, 0.54)` như công thức thô sơ cũ, mà học trực tiếp vị trí vàng từ ảnh đẹp (`I_gold`) qua biên an toàn `anchor_cx ∈ [0.28, 0.72]`, `anchor_cy ∈ [0.42, 0.60]`.
- Khi áp dụng **Curated Aesthetic Inverse-Warping**, các khung ảnh mẫu bị lệch tâm (`center_xy` dịch sai) được gắn nhãn để kéo chủ thể trở lại đúng điểm vàng `(cx*, cy*)` của bức ảnh chuẩn.
- Trên giao diện camera, người dùng có thể bật lưới `Rule of Thirds` và thấy khung dáng mẫu tự dịch chuyển vào đúng điểm giao `1/3` phù hợp bối cảnh (ví dụ đứng lệch 1/3 bên ghế đá hoặc dọc hành lang).

---

## Chương 2: Chiều Cao Đặt Máy & Góc Ngẩng/Chúc (`Pitch`) — Hiệu Ứng Kéo Dài Tỷ Lệ Cơ Thể

### 2.1. Nguyên lý nhiếp ảnh
- **Góc ngang tầm mắt (`Eye-level`, `pitch ≈ 0°`):** Tạo cảm giác tự nhiên, chân thực, cân bằng cho chân dung bán thân và cận mặt.
- **Góc máy thấp hơi hất lên (`Low angle` / đặt máy ngang hông hoặc thắt lưng, `pitch` nhẹ khoảng `-3°` đến `-8°`):** Theo phối cảnh quang học, phần gần ống kính (bàn chân, cẳng chân) trông lớn và dài hơn, còn phần đầu xa hơn thu gọn lại — giúp **kéo dài chân, tôn chiều cao** khi chụp toàn thân (`FULL_BODY`). Tuy nhiên nếu chúc ngửa quá gắt (`> 15°`) sẽ làm cằm to và biến dạng tường nhà.
- **Góc máy cao chúc xuống (`High angle`, `pitch > +6°`):** Khi chụp toàn thân từ trên xuống, đầu và thân trên bị phóng đại còn chân bị rút ngắn ("chân ngắn, đầu to"). Góc hơi cao chỉ phù hợp với chân dung cận mặt (`PORTRAIT_CLOSEUP`) hoặc chụp từ trên ban công nhìn xuống bàn cafe.

### 2.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Vector `telemetry` đầu vào mã hóa góc nghiêng hiện tại từ cảm biến IMU dưới dạng **`(sin(pitch), cos(pitch))`** để tránh điểm đứt gãy góc và giúp mạng học mượt mà.
- Đầu ra **`camera_reg[0]` (`delta_pitch_deg`)** dự đoán độ lệch góc dọc cần điều chỉnh (`Δpitch = pitch_gold - pitch_current`). Trong thuật toán Inverse-Warping từ ảnh đẹp (`view_idx >= 1`), ảnh được biến đổi phối cảnh `3D Homography` giả lập lỗi cầm máy chúc/ngửa (`pitch ±16°`) và gắn nhãn chính xác `Δpitch = -pitch_bad` để kéo máy về đúng chiều cao/góc máy chuẩn của nhiếp ảnh gia.
- Trong `taxonomy_v1.json`, mỗi dáng mẫu cũng có khoảng `ideal_pitch_range_deg` riêng (ví dụ `her_sitting_ledge` là `[-8°, +3°]`, còn `her_portrait_side_glow` là `[-3°, +5°]`). Khi `|Δpitch| > 4°`, ứng dụng hiển thị mũi tên định hướng lên/xuống kèm tối đa 1 câu nhắc ngắn (*"Hạ máy thấp hơn"* / *"Nâng máy lên"*).

---

## Chương 3: Cân Bằng Đường Chân Trời (`Roll`)

### 3.1. Nguyên lý nhiếp ảnh
- Đường chân trời (mặt biển, mép đường phố, cạnh tường kiến trúc, mặt bàn) bị nghiêng lệch gây cảm giác mất thăng bằng thị giác ngay lập tức.
- Ngay cả khi chụp theo phong cách đường phố năng động, sai số nghiêng `roll` vô tình từ `3°` đến `15°` là lỗi phổ biến nhất của người chụp không chuyên. (Góc nghiêng `Dutch angle` chỉ nên dùng có chủ đích nghệ thuật rất rõ ràng, không dùng cho ảnh check-in thông thường).

### 3.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Cảm biến IMU cung cấp **`(sin(roll), cos(roll))`** trong 7 chiều `telemetry`.
- Đầu ra **`camera_reg[1]` (`delta_roll_deg`)** dự đoán góc xoay cần bù (`Δroll = -roll_bad`), đạt sai số cực thấp trên tập kiểm thử (với v3 là `0.095°–0.139°` MAE nhờ liên kết skip `telemetry_delta_skip` kết hợp đặc trưng thị giác nhận biết đường ngang kiến trúc).
- Trên ống ngắm `TIGRIS CAM`, thanh `LevelIndicator` xoay theo `roll` thực tế và chuyển sang màu **Vàng Hoàng Kim `#D4AF37`** khi máy đạt cân bằng chuẩn, là một trong các điều kiện khóa ổn định cho `Smart Auto-Shutter`.

---

## Chương 4: Khoảng Trống Trên Đầu (`Headroom`) & Khoảng Thở Hướng Nhìn (`Lead Room`)

### 4.1. Nguyên lý nhiếp ảnh
- **Headroom (Khoảng trống trên đỉnh đầu):** Nếu để trống quá nhiều phía trên đầu, chủ thể trông nhỏ bé và bị "chìm" xuống đáy khung hình. Ngược lại, cắt quá sát đỉnh đầu gây cảm giác chật chội, bức bối. Với ảnh toàn thân, nguyên tắc thực chiến đẹp là để chân gần mép dưới (chừa khoảng `5%–10%` nền đất) và giữ headroom vừa phải (`10%–18%` phía trên đầu) để vóc dáng cao ráo.
- **Lead Room / Looking Space (Khoảng thở theo hướng nhìn):** Khi chủ thể quay đầu nhìn sang trái hoặc bước đi về phía phải, phần không gian phía trước ánh mắt/hướng chuyển động cần rộng hơn phần lưng phía sau. Điều này tạo dòng chảy thị giác tự nhiên và chiều sâu câu chuyện.

### 4.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Bộ ba **`anchor_cx, anchor_cy, anchor_h`** trong `camera_reg[3:6]` trực tiếp mã hóa kích thước khung người và vị trí dọc/ngang tối ưu:
  - `anchor_h` được giới hạn trong `[0.36, 0.64]` ở đầu ra regression (và lọc dữ liệu người thật trong `[0.30, 0.90]` ở bước tuyển chọn) để loại bỏ cả lỗi người quá nhỏ lọt thỏm lẫn lỗi selfie dí sát mất bối cảnh.
  - `anchor_cy` giữ trọng tâm đứng/ngồi chuẩn theo từng cỡ khung, tự động kiểm soát headroom mà không cần công thức cứng.
- Các dáng như `her_look_back`, `him_railing_look_away` hay `her_portrait_side_glow` được thiết kế bất đối xứng nhẹ để khi đặt lên `anchor_cx` lệch `1/3`, khung hình tự nhiên có `lead room` thoáng mắt.

---

## Chương 5: Chọn Tiêu Cự (`0.5x` / `1x` / `2x`) & Cỡ Khung Hình (`Shot Scale`)

### 5.1. Nguyên lý nhiếp ảnh
- Khoảng cách chụp quyết định **phối cảnh (perspective)**, còn tiêu cự quyết định **góc nhìn (FOV)** và độ nén hậu cảnh (**lens compression**):
  - **`0.5x` (Góc siêu rộng ~13–14mm quy đổi):** Lấy trọn không gian kiến trúc rộng, kéo dài đường dẫn và tôn chiều cao khi đặt máy thẳng/hơi thấp; nhưng dễ méo rìa nếu đặt mặt người sát mép ảnh. Phù hợp `open_plaza`, `corridor_arch`, `waterfront_beach`, chụp nhóm `CREW`.
  - **`1x` (Tiêu chuẩn ~24–28mm):** Gần với góc nhìn tự nhiên, linh hoạt cho toàn thân (`FULL_BODY`, `zoom ∈ [0.5, 1.1]`) và bán thân môi trường (`HALF_BODY`, `zoom ∈ [1.1, 1.8]`) ở quán cafe, vỉa hè.
  - **`2x` / `3x` (Tele ~50–85mm quy đổi):** Nén hậu cảnh lại gần và làm mờ phông tốt hơn, giữ tỷ lệ ngũ quan cân đối không bị to mũi khi chụp cận mặt (`PORTRAIT_CLOSEUP`, `zoom ∈ [1.6, 3.0]`).

### 5.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- `telemetry` truyền vào **`log2(zoom_ratio)`** và **`shot_scale_hint`** (`0.0` cho toàn thân, `0.5` cho bán thân, `1.0` cho cận cảnh).
- Mô hình dự đoán đồng thời nhánh phân loại **`shot_scale_logits`** (`FULL_BODY`, `HALF_BODY`, `PORTRAIT_CLOSEUP`) và nhánh hồi quy **`camera_reg[2]` (`delta_zoom_log2`)** để gợi ý tăng/giảm mức zoom phù hợp với không gian thực tế.
- Trên app, `shot_scale` lọc và ưu tiên đúng những dáng tương thích với tiêu cự hiện tại (ví dụ zoom `2x` tự động đẩy các dáng `PORTRAIT_CLOSEUP` lên Top-3 thay vì gợi ý dáng đứng toàn thân).

---

## Chương 6: Hậu Cảnh Sạch, Đường Dẫn (`Leading Lines`) & Khung Trong Khung (`Framing`)

### 6.1. Nguyên lý nhiếp ảnh
- **Hậu cảnh sạch (Clean Background):** Tránh cột điện, biển hiệu chói, thùng rác hoặc người qua đường đâm thẳng sau đầu chủ thể ("visual tangents"). Đổi góc đứng vài bước hoặc hạ/nâng máy có thể loại bỏ hoàn toàn rác thị giác.
- **Đường dẫn (Leading Lines):** Mép vỉa hè, lan can cầu, bậc cầu thang, dãy hành lang dẫn mắt người xem đi thẳng tới chủ thể chính.
- **Khung trong khung (Frame within a Frame):** Dùng vòm cửa, khung cửa sổ quán cafe, tán lá cây hoặc hai cột hành lang bao quanh chủ thể để tạo chiều sâu 3D.

### 6.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Ở bước tạo dữ liệu huấn luyện (cả bước `04` và bước `05` Inverse-Warping), **người mẫu được xóa khỏi nền bằng `cv2.inpaint` (`inpaint_persons`)** để thu được nền sạch `I_clean`.
- Việc xóa người trước khi cho mạng nhìn ảnh là thiết kế có chủ đích: mô hình buộc phải học từ **cấu trúc hình học của nền** (mép bàn cafe, đường dẫn cầu thang, vòm hành lang, khoảng trống sạch trên tường) để dự đoán đúng `(anchor_cx, anchor_cy, anchor_h)` và `scene_class`, thay vì "nhìn thấy người đang đứng đâu thì đoán ở đó".

---

## Chương 7: Ánh Sáng (`Window Light`, `Golden Hour`, `Night & Flash`)

### 7.1. Nguyên lý nhiếp ảnh
- **Ánh sáng cửa sổ (`indoor_window`):** Cửa sổ đóng vai trò như một hộp tản sáng (`softbox`) khổng lồ. Đặt mẫu nghiêng `45°` so với cửa sổ tạo khối sáng-tối mềm mại trên gương mặt; quay mặt vào cửa sổ giúp ánh sáng đều, mịn da.
- **Giờ vàng (`Golden Hour` — sau bình minh / trước hoàng hôn ~1 giờ):** Ánh nắng góc thấp, sắc ấm tự nhiên. Đặt nắng chếch sau lưng (`backlighting`) tạo viền tóc rực sáng (`rim light`) tách chủ thể khỏi hậu cảnh; đo sáng vào mặt (`+0.3` đến `+0.7 EV` hoặc dùng thanh chỉnh sáng mặt trời trên app).
- **Phố đêm & Đèn Flash (`night_city`):** Sai lầm phổ biến là bật flash gắt đánh thẳng khiến mặt trắng bệch còn nền đen kịt. Kỹ thuật đúng là giữ cân bằng ánh sáng môi trường (đèn đường, bảng hiệu neon) kết hợp flash dịu hoặc nguồn sáng phụ ấm/lạnh hài hòa.

### 7.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Các bối cảnh ánh sáng đặc thù được tách thành các lớp riêng trong `12 scene_classes` như `indoor_window`, `night_city`, `waterfront_beach`, `cafe_table`.
- Trong kiểm định chất lượng đầu vào ở script `04` và `06`, độ sáng trung bình (`compute_mean_luma`) được kiểm soát theo cảnh (`night_city` yêu cầu `luma <= 0.46`, cảnh ban ngày ngoài trời yêu cầu `luma >= 0.21`), đồng thời lúc train có bước **Photometric Augmentation** (dao động độ sáng/tương phản) giúp mô hình bền vững trước điều kiện nắng gắt hay thiếu sáng.
- Nhánh **`filter_logits`** học ghép bối cảnh ánh sáng với giả lập màu phim phù hợp (ví dụ `night_city` ưu tiên `cinestill_800t` với hiệu ứng halation quanh đèn đêm; giờ vàng ưu tiên `tiger_gold_200` / `portra_velvet`).

---

## Chương 8: Tạo Dáng Theo Nhóm Chủ Thể (`HER` / `HIM` / `DUO` / `CREW`)

### 8.1. Nguyên lý nhiếp ảnh
- **Nữ đơn (`HER`):** Áp dụng đường cong chữ S (dồn trọng tâm vào 1 chân, hông đẩy nhẹ), xoay vai góc `3/4` để thân hình thanh thoát, cho tay "có việc làm" (chống cằm bàn cafe, vuốt tóc, tựa nhẹ lan can) và hơi vươn nhẹ cằm về phía trước để rõ đường hàm.
- **Nam đơn (`HIM`):** Tạo dáng vững chãi, vai mở rộng tự nhiên, đút 1 hoặc 2 tay túi quần để tránh tay buông thõng cứng đơ, ngồi bậc thềm mở rộng góc đầu gối hoặc tựa lan can nhìn xa xăm tạo nét điềm tĩnh.
- **Cặp đôi (`DUO`):** Ưu tiên sự kết nối tự nhiên hơn là đứng song song nhìn thẳng ống kính — nắm tay bước đi, tựa đầu vào vai, ôm bán thân hoặc ghé má gần nhau, giữ khoảng cách đầu chênh lệch độ cao tự nhiên.
- **Nhóm bạn (`CREW`):** Tránh xếp hàng ngang đều tăm tắp kiểu "ảnh thẻ". Sắp xếp theo quy tắc **tam giác và phân tầng độ cao** (người đứng, người ngồi, người nghiêng nhẹ), chụm vào trung tâm khi ngồi quanh bàn cafe (`crew_table_toast`).

### 8.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Nhóm chủ thể được truyền vào `telemetry[5]` (`subject_group_code / 3.0`), đồng thời ở runtime `MediaPipe PoseLandmarker` tự đếm số người (`0 / 1 / 2 / 3+`) và ước lượng tỷ lệ vai/hông để đề xuất nhóm phù hợp.
- `pose_logits` là đầu ra **multi-label (`18` dáng)** kết hợp loss `BCEWithLogitsLoss`, cho phép trong cùng một bối cảnh (ví dụ `cafe_table`) gợi ý **Top-3 dáng** tốt nhất khớp với `subject_group` và `shot_scale`.
- Tại `05_ingest_local_tiktok_or_photos.py`, hàm `match_skeleton_to_taxonomy_poses` so khớp **bất biến lật gương trái-phải** (Mirror-Invariant Skeleton Matching) giữa 13 khớp xương MediaPipe của người thật và bộ khung mẫu trong `taxonomy_v1.json`, giúp ảnh chụp thật của người mẫu truyền thẳng "gu dáng" vào mô hình.

---

## Chương 9: Màu Phim Điện Ảnh & Bối Cảnh (`3D-LUT` & `Filter Recommendation`)

### 9.1. Nguyên lý nhiếp ảnh
- Giả lập màu phim nhựa không chỉ là tăng bão hòa màu mà gồm 5 đặc tính quang học: (1) đường cong tông màu & bảng chuyển sắc **3D-LUT** (giữ vùng tối có chiều sâu, vùng sáng chuyển mượt), (2) **bảo toàn tông da (skin-tone protection)** tránh da bị ám xanh hoặc cháy cam, (3) **quầng sáng Halation** cam đỏ quanh nguồn sáng mạnh vào ban đêm, (4) **hạt phim theo độ sáng (luminance grain)**, và (5) **tối góc quang học nhẹ (optical vignette)**.
- Mỗi màu phim phù hợp với một nhóm cảnh và ánh sáng:
  - `tiger_gold_200`: Vàng ấm hoài niệm, hợp nắng chiều, tường vàng Hội An, quán cafe gỗ.
  - `portra_velvet`: Tôn da mềm mại, dải sáng rộng, hợp chân dung ngoại cảnh, cửa sổ nắng, cặp đôi.
  - `cinestill_800t`: Cân bằng tungsten + quầng đỏ điện ảnh, đặc trị phố đêm đèn neon (`night_city`), quán bar/cafe tối.
  - `fuji_classic_jade`: Xanh ngọc điện ảnh dịu mắt, hợp công viên cây xanh (`park_foliage`), bờ biển (`waterfront_beach`), kiến trúc cổ.
  - `obsidian_noir`: Đen trắng tương phản cao, hợp hành lang vòm, bậc thềm, kiến trúc tối giản.

### 9.2. Liên hệ với mô hình (`TigrisDirectorNet`)
- Trên Android, toàn bộ 5 bước shader được dựng thời gian thực `60 FPS` bằng `OpenGL ES 3.0` từ gói HaldCLUT `64x64x64` (`lut_hald8.png`), hỗ trợ cập nhật nóng `.tigrpack` qua OTA.
- Nhánh **`filter_logits` (`6` lớp)** trong `TigrisDirectorNet` học mối tương quan giữa sắc độ ảnh, `scene_class`, và `shot_scale` (`assign_filter_index`) để gợi ý nhanh bộ lọc màu ăn nhập nhất ngay khi người dùng hướng ống kính vào bối cảnh.
