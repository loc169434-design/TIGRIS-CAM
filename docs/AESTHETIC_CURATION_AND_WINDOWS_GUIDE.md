# TIGRIS CAM — Phân Tích Thẩm Mỹ Nhiếp Ảnh AI & Cẩm Nang Huấn Luyện Trên Windows Từ A–Z

> Tài liệu này giải phẫu trực diện nguyên nhân vì sao các bộ dữ liệu tự cào trên mạng thường thiếu tính thẩm mỹ thực chiến, trình bày cơ chế **"Học Ngược Từ Ảnh Đẹp Của Người Thật" (`True Curated Aesthetic Inverse-Warping`)** vừa được nâng cấp trong `ml-training/`, bí kíp tuyển chọn bộ ảnh/video check-in Việt Nam "ít mà tinh", và hướng dẫn từng bước chạy train ngay tối nay trên máy tính **Windows 10/11 (`PowerShell` + `CUDA` hoặc `CPU`)**.

---

## Phần 1: Phân Tích Sâu Vấn Đề — *"Tại Sao Máy Tự Cào Cảnh Rồi Gắn Dáng Vào Lại Xấu Òm?"*

Nhận xét của bạn đánh trúng **điểm mù cốt tử nhất của Computer Vision ứng dụng trong nhiếp ảnh**:

> *"Máy không nhận diện được đẹp xấu, nó chỉ biết lấy cái cảnh rồi gắn đại cái dáng vô nên nhìn xấu òm!"*

### 1.1. Nhận diện bối cảnh (`Scene Classification`) $\neq$ Thẩm mỹ bố cục nhiếp ảnh (`Aesthetic Composition`)

Khi dùng script cào tự động hàng ngàn bức ảnh từ các kho dữ liệu mở (`SUN397`, `COCO`, `Wikimedia Commons`, `Openverse`) theo từ khóa như *"coffee shop Vietnam"*, *"street Hanoi"*, *"balcony"*, máy tính chỉ kiểm tra đúng một điều kiện ngữ nghĩa: **"Trong ảnh có cái bàn cà phê hay con đường không?"**.

Máy cào tự động hoàn toàn **mù thẩm mỹ (`Aesthetic Blindness`)** trước 4 yếu tố quyết định một bức ảnh check-in đẹp:

| Yếu tố nhiếp ảnh | Ảnh khách du lịch / cào đại trà trên mạng | Ảnh KOL / Nhiếp ảnh gia căn góc chuẩn (`I_gold`) |
| :--- | :--- | :--- |
| **1. Góc đặt máy & Chiều cao (`Pitch` & `Camera Height`)** | Cầm máy ngang tầm mắt (`1m65`) hoặc chúc từ trên xuống $\rightarrow$ chủ thể bị **to đầu, lưng dài, chân ngắn ngủn**, mất hoàn toàn chiều sâu không gian. | Hạ máy ngang hông/ngực, hơi hất nhẹ hợp lý hoặc lấy tiền cảnh mép bàn/bậc thang $\rightarrow$ kéo chân dài tự nhiên, tôn dáng thanh thoát. |
| **2. Độ sạch của hậu cảnh (`Background Clutter`)** | Dính thùng rác nhựa, xe máy dựng lộn xộn, dây điện đâm ngang đầu, biển hiệu quảng cáo chói mắt, người qua đường cắt ngang. | Chọn đúng góc khuất rác thị giác, dùng đường dẫn kiến trúc (cầu thang, vòm cửa, mảng tường sạch, tán cây) ôm lấy chủ thể. |
| **3. Tỷ lệ khung hình & Khoảng thở (`Framing & Headroom`)** | Đứng lọt thỏm giữa khung hoặc cụt cổ chân/cụt bàn tay vô duyên; khoảng trống trên đầu thừa thãi hoặc sát mép. | Đặt chủ thể đúng giao điểm vàng `1/3`, chừa khoảng thở theo hướng ánh mắt nhìn, chân gần sát mép dưới để ăn gian chiều cao. |
| **4. Sự ăn nhập giữa Dáng & Cảnh (`Pose-Scene Harmony`)** | Ở pipeline cũ, khi ảnh cảnh trống không có người, thuật toán đặt khung xương mặc định vào giữa ảnh `(cx ≈ 0.50, cy ≈ 0.54)` $\rightarrow$ **người ảo đè xuyên qua mặt bàn, lơ lửng giữa bậc thang, hoặc đứng vào chỗ tối/ngược sáng**. | Người thật ngồi đúng mép ghế, khuỷu tay đặt đúng cạnh bàn gỗ, lưng tựa đúng lan can có nắng xiên ven tóc! |

**Kết luận cốt lõi:** Không một công thức hình học cứng nhắc nào tự "bịa" được chỗ đứng đẹp trên một bức ảnh cảnh xấu. Muốn AI biết làm "Đạo diễn hình ảnh" có gu, **dữ liệu gốc đưa vào phải là những khung hình ĐÃ ĐƯỢC MẮT NGƯỜI TUYỂN CHỌN LÀ ĐẸP!**

---

### 1.2. Giải pháp vừa nâng cấp: Cơ chế *"Học Ngược Từ Ảnh Đẹp Của Người Thật"* (`True Curated Aesthetic Inverse-Warping`)

Thay vì lấy cảnh trống rồi gắn đại khung xương giả vào, pipeline [`ml-training/data_synth/05_ingest_local_tiktok_or_photos.py`](../ml-training/data_synth/05_ingest_local_tiktok_or_photos.py) đã được nâng cấp sang cơ chế **Đảo Ngược Thẩm Mỹ (`Inverse Aesthetic Warping`)** gồm 4 bước chặt chẽ:

```mermaid
flowchart LR
    A["1. Ảnh / Video mẫu ĐẸP\ndo bạn chọn (I_gold)"] --> B["2. MediaPipe đọc\nTọa độ vàng (cx*, cy*, h*)\n+ Dáng thật (pose_gold)"]
    B --> C["3. Xóa người giữ nền\n(Inpaint -> I_clean)\nChống AI học vẹt tay chân"]
    C --> D["4a. View 0 (Góc Vàng):\nGiữ nguyên bố cục I_gold\nΔpitch≈0°, Δroll≈0°, Δzoom≈0"]
    C --> E["4b. View 1..N (Giả lập cầm máy XẤU):\nXoay nghiêng, lệch tâm, sai zoom (I_bad)\nDạy AI kéo NGƯỢC VỀ I_gold!"]
```

1. **Bước 1 — Lấy bức ảnh đẹp của người thật làm "Chuẩn Vàng" (`I_gold`):**
   Khi bạn thả một bức ảnh check-in đẹp hoặc clip TikTok hướng dẫn tạo dáng vào `data/user_media/` kèm cờ `--require-person`, mọi khung hình rỗng không có người (như cảnh quay ly nước B-roll, quay bảng hiệu quán) sẽ bị **tự động loại bỏ**. Chỉ những khung hình sắc nét có người thật đang tạo dáng đẹp mới được giữ lại.
2. **Bước 2 — Đọc chính xác tọa độ vàng & dáng thật bằng `MediaPipe PoseLandmarker`:**
   Trước khi chạm vào điểm ảnh, MediaPipe quét 33 khớp xương người thật trong `I_gold` để ghi nhận:
   - **Tọa độ hộp neo vàng thực tế `(cx*, cy*, h*)`**: Đúng vị trí cái ghế, bậc thềm, góc bàn mà nhiếp ảnh gia đã chọn.
   - **Dáng tạo mẫu thật (`pose_gold`) & Cỡ khung (`shot_scale`)**: Khớp trực tiếp khung xương người thật (có bất biến lật gương trái-phải) với 18 dáng trong [`taxonomy_v1.json`](../shared-spec/poses/taxonomy_v1.json) và khóa cứng dáng này xuyên suốt mọi mẫu sinh ra từ bức ảnh đó!
3. **Bước 3 — Tách người ra khỏi cảnh (`Person Inpainting -> I_clean`):**
   Dùng mặt nạ giãn nở (`Dilated Morphological Mask`) + thuật toán `cv2.inpaint` xóa người mẫu khỏi ảnh để thu được bối cảnh sạch `I_clean`. Việc này cực kỳ quan trọng: khi bạn dùng app ngoài đời thật, lúc mới giơ máy lên quét quán cà phê thì **chưa có ai ngồi vào ghế** (hoặc bạn gái đang đứng lệch chỗ) — nhờ xóa người khi học, AI học cách nhìn **mép bàn, hướng ánh sáng cửa sổ, đường dẫn cầu thang** để chỉ đúng chỗ ngồi vàng!
4. **Bước 4 — Giả lập lỗi cầm máy xấu (`I_bad`) và dạy AI kéo ngược về `I_gold`:**
   Từ `I_clean`, thuật toán sinh ra 2 nhóm mẫu huấn luyện:
   - **Góc Chuẩn Vàng (`view_idx == 0` — Golden Anchor View):** Chỉ rung nhẹ sai số tay cầm tự nhiên (`pitch ∈ [-1.5°, +1.5°]`, `roll ∈ [-1.2°, +1.2°]`, `zoom ∈ [0.96, 1.04]`). AI được dạy rằng: *"Góc này đã đạt điểm 10 của nhiếp ảnh gia rồi, không cần sửa góc máy nữa (`Δpitch = -pitch ≈ 0°`, `Δroll = -roll ≈ 0°`, `Δzoom = -log2(zoom) ≈ 0`), hãy hiện ngay khung dáng `pose_gold` tại đúng vị trí `(cx*, cy*, h*)`!"*
   - **Góc Cầm Máy Nghiệp Dư (`view_idx >= 1` — Amateur Mistake Recovery):** Cố tình áp phép biến đổi phối cảnh 3D Homography làm nghiêng đường chân trời (`roll ±15°`), chúc/ngửa máy sai góc (`pitch ±16°`), đứng sai tiêu cự (`zoom ∈ [0.68, 1.42]`) và lệch tâm ngắm (`center_xy`) tạo thành bức ảnh lỗi `I_bad`. Nhãn mục tiêu (`camera_reg_target`) không còn lấy số trung bình chung chung nữa, mà là **nghịch đảo toán học chính xác 100% để kéo từ `I_bad` quay về đúng `I_gold`**:
     $$\Delta\text{pitch} = -\text{pitch}_{\text{bad}}, \quad \Delta\text{roll} = -\text{roll}_{\text{bad}}, \quad \Delta\text{zoom}_{\log_2} = -\log_2(\text{zoom}_{\text{bad}})$$
   - Đồng thời trong `train_mps.py`, toàn bộ ảnh do bạn tuyển chọn (`source_dataset = "user_local"`) được gán **trọng số ưu tiên mặc định `--user-local-weight 5.0`** (cao gấp 5 lần dữ liệu nền), ép mạng nơ-ron ưu tiên học gu thẩm mỹ của bạn!

---

## Phần 2: Bí Kíp Săn Bộ Ảnh / Video *"Góc Chụp Đẹp Việt Nam"* Chất Lượng Cao (Ít Mà Tinh)

### 2.1. Cần bao nhiêu ảnh/video là đủ mạnh?

Trong huấn luyện tinh chỉnh (`Fine-tuning`) từ mô hình nền `v3`, **chất lượng thẩm mỹ quan trọng gấp 20 lần số lượng**:

- **Con số vàng khuyên dùng:** Chỉ cần **`20 – 40` bức ảnh đẹp** (hoặc **`3 – 6` video TikTok hướng dẫn tạo dáng dài 10–20 giây**) cho **mỗi bối cảnh**.
- Với **12 bối cảnh**, tổng cộng bạn chỉ cần tuyển chọn bằng mắt khoảng **`250 – 450` ảnh/frame thực sự ưng ý** (tốn khoảng `30 – 45 phút` lướt lưu ảnh):
  - Mỗi frame tự động nhân thành `3` mẫu góc nhìn (`1` góc vàng + `2` góc lỗi ngược) $\rightarrow$ tạo ra **`750 – 1,350` mẫu huấn luyện tinh hoa**.
  - Kết hợp trọng số lặp `5.0x`, sức ảnh hưởng của bộ ảnh này tương đương **`4,000 – 6,500` mẫu**, vừa đủ để định hình gu thẩm mỹ cực nét mà thời gian train trên Windows chỉ mất vài phút!
- *(Mẹo thực tế: Tối nay bạn hoàn toàn có thể gom trước **50 – 100 ảnh/clip** cho 3–4 bối cảnh bạn hay đi chụp nhất như `cafe_table`, `street_walkway`, `indoor_window`, `night_city` để train thử bản `v4` đầu tiên ngay trong 3 phút, thấy ưng rồi bồi đắp dần thêm!)*

---

### 2.2. Bảng từ khóa & Nguồn săn ảnh/clip thực chiến cho đủ 12 bối cảnh

Mẹo tiết kiệm công phân loại: Khi lưu ảnh/video về máy, hãy thả thẳng vào **thư mục con trùng tên bối cảnh** bên trong `ml-training/data/user_media/<tên_bối_cảnh>/` — script sẽ nhận diện nhãn bối cảnh chính xác **100%** mà không cần đoán!

| STT | Tên thư mục (`scene_class`) | Mô tả thực tế tại Việt Nam | Từ khóa tìm kiếm cực nhạy (TikTok / Pinterest / Instagram / Tiểu Hồng Thư) | Nguồn săn ảnh đẹp nhất |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `cafe_table` | Ngồi bàn cà phê trong nhà / vỉa hè / sân vườn | *"cách tạo dáng quán cafe"*, *"pose ngồi bàn cafe"*, *"saigon cafe aesthetic outfit"*, *"hanoi coffee shop check in"* | TikTok clip dạy pose, Pinterest, **Google Maps (mục Ảnh khách chụp tại các quán cafe đẹp ở Thảo Điền, Quận 1, Quận 3, Hồ Tây, Đà Lạt)** |
| **2** | `stairs_steps` | Cầu thang bộ, bậc thềm chung cư cũ, bậc tam cấp bảo tàng | *"tạo dáng cầu thang"*, *"chụp ảnh bậc thềm bảo tàng"*, *"apartment stairs outfit vietnam"*, *"pose ngồi bậc thang"* | Pinterest, Instagram lookbook local brand Việt, TikTok *"góc chụp chung cư Tôn Thất Đạm / Hào Sỹ Phường"* |
| **3** | `ledge_bench` | Ghế đá công viên, bục gỗ quán cafe, hiên nhà, ghế băng chờ | *"tạo dáng ngồi ghế gỗ trước quán"*, *"bench street style outfit"*, *"pose ngồi bục cửa quán cafe"* | Instagram OOTD Việt Nam, Pinterest *"asian street bench pose"*, Xiaohongshu (*街拍长椅拍照姿势*) |
| **4** | `railing_balcony` | Lan can ban công, cầu đi bộ, boong tàu, sân thượng rooftop | *"tạo dáng tựa lan can"*, *"chụp ảnh ban công chung cư"*, *"rooftop bar saigon check in"*, *"cầu ánh sao / cầu thủ thiêm pose"* | TikTok *"cách chụp ảnh trên cầu Thủ Thiêm / ban công Hội An"*, Instagram |
| **5** | `street_walkway` | Vỉa hè rợp bóng cây, vạch sang đường, con hẻm nhỏ, phố đi bộ | *"street style sài gòn"*, *"chụp ảnh qua đường"*, *"tạo dáng đi bộ ngoài phố"*, *"hanoi autumn street photo"* | Lookbook thời trang dạo phố trên Instagram, Pinterest *"saigon street snap"*, Xiaohongshu (*扫街拍照姿势*) |
| **6** | `wall_facade` | Mặt tiền quán cafe, tường vàng Hội An, cửa hiệu vintage, mảng tường trơn | *"chụp ảnh trước mặt tiền quán"*, *"shopfront ootd vietnam"*, *"tường vàng hội an pose"*, *"facade aesthetic portrait"* | Pinterest *"cafe storefront pose"*, Instagram các quán cafe mặt tiền đẹp Đà Lạt / Hà Nội / Sài Gòn |
| **7** | `park_foliage` | Công viên cây xanh, vườn bách thảo, rừng thông Đà Lạt, bãi cỏ | *"chụp ảnh Thảo Cầm Viên"*, *"tạo dáng công viên cây xanh"*, *"dalat pine forest outfit"*, *"picnic park pose"* | TikTok *"bí kíp chụp ảnh Thảo Cầm Viên / Công viên Thống Nhất"*, Pinterest |
| **8** | `waterfront_beach` | Bãi biển, bờ sông Sài Gòn, bến tàu Waterbus, hồ Tây, hồ Xuân Hương | *"tạo dáng chụp ảnh đi biển"*, *"bến bạch đằng waterbus check in"*, *"chụp ảnh hoàng hôn Hồ Tây"*, *"beach outfit pose"* | TikTok *"pose dáng đi biển Phú Quốc / Nha Trang / Vũng Tàu"*, Pinterest |
| **9** | `indoor_window` | Cạnh cửa sổ đón nắng, phòng khách studio, hiệu sách, phòng trưng bày | *"chụp ảnh bên cửa sổ nắng"*, *"art museum check in vietnam"*, *"window light portrait cafe"*, *"bookstore pose"* | Pinterest *"window light cafe portrait"*, Instagram Bảo tàng Mỹ thuật TP.HCM / Hà Nội |
| **10** | `corridor_arch` | Hành lang dài, mái vòm cổ điển, lối đi bảo tàng, nhà thờ, trung tâm thương mại | *"hành lang bảo tàng mỹ thuật"*, *"tạo dáng hành lang mái vòm"*, *"archway corridor pose"* | TikTok / Instagram check-in Bảo tàng Mỹ thuật, Dinh Độc Lập, Nhà hát Lớn, trường đại học kiến trúc Pháp |
| **11** | `night_city` | Phố đêm đèn neon, cầu đêm, rooftop tối, phố đi bộ buổi tối bật flash | *"chụp ảnh ban đêm bật flash"*, *"night street photography saigon"*, *"cầu thủ thiêm ban đêm"*, *"cinestill night portrait"* | TikTok *"cách chụp ảnh đêm bằng điện thoại"*, Pinterest *"night city flash pose asian"* |
| **12** | `open_plaza` | Quảng trường rộng, sân bảo tàng, phố đi bộ Nguyễn Huệ, sân vận động/khuôn viên rộng | *"chụp ảnh phố đi bộ Nguyễn Huệ"*, *"quảng trường Lâm Viên Đà Lạt pose"*, *"open courtyard ootd"* | TikTok, Instagram OOTD góc rộng `0.5x` / `1x` |

> [!TIP]
> **Mẹo tải video TikTok / ảnh chất lượng gốc sạch chữ:**
> - Với **video TikTok dạy tạo dáng** (ví dụ các clip *"5 dáng ngồi quán cafe cho nàng ngại ống kính"*): mỗi clip 15 giây thường chứa tới **4–5 góc chụp đẹp liên tiếp**! Hãy lưu bản `.mp4` rõ nét không dính khung bình luận, pipeline sẽ tự cắt mỗi `0.75s`, lọc bỏ các frame bị nhòe chuyển động (`Laplacian < 50`), lọc trùng lặp (`dHash`) và tự động gộp toàn bộ các frame của cùng 1 video vào chung 1 mã `source_image_id` để chống rò rỉ dữ liệu tuyệt đối.
> - Với **Google Maps**: Mở các quán cafe nổi tiếng có gu thẩm mỹ cao, bấm vào mục **Ảnh (Photos) -> Mới nhất / Bởi khách** — đây là kho ảnh góc chụp điện thoại thực tế tại Việt Nam cực kỳ sát với góc nhìn camera của người dùng thật!

---

### 2.3. Quy tắc vàng "4 NÊN – 4 TRÁNH" khi duyệt ảnh thả vào `data/user_media/`

Trước khi thả ảnh/video vào thư mục train, chỉ cần lướt mắt 1 giây theo bộ lọc này:

#### 4 NÊN CHỌN:
1. **NÊN chọn ảnh thấy rõ CẢ NGƯỜI LẪN KHÔNG GIAN CẢNH XUNG QUANH:** Người mẫu chiếm khoảng `35% – 75%` chiều cao khung hình, nhìn rõ mặt đất dưới chân, mép bàn, thành ghế hoặc đường dẫn phía sau (để sau khi xóa người, phông nền `I_clean` vẫn còn đủ dữ kiện hình học cho AI học).
2. **NÊN chọn ảnh chụp bằng tiêu cự điện thoại thực tế (`0.5x` góc rộng, `1x` tiêu chuẩn, `2x` chân dung):** Tỷ lệ dọc `3:4`, `9:16` hoặc `4:5` chưa bị crop méo dị dạng.
3. **NÊN chọn ảnh có đường chân trời thẳng đẹp & góc máy tôn dáng:** Bức ảnh bạn chọn chính là "đáp án chuẩn" (`I_gold`) mà AI sẽ bắt chước theo!
4. **NÊN đa dạng hóa đối tượng (`HER` nữ đơn, `HIM` nam đơn, `DUO` cặp đôi, `CREW` nhóm bạn 3–4 người):** Giúp AI giỏi đều cả khi chụp cho bạn gái, bạn trai lẫn chụp nhóm.

#### 4 TUYỆT ĐỐI TRÁNH:
1. **TRÁNH ảnh Selfie dí sát mặt chiếm 85–90% màn hình:** Khi xóa người đi thì toàn bộ bức ảnh chỉ còn mảng mờ xóa phông không còn bối cảnh gì để học.
2. **TRÁNH ảnh cắt ghép nhiều ô (`Collage` 2–4 ảnh ghép làm 1), ảnh có khung viền trắng dày hoặc chữ/sticker che ngang người:** Viền trắng và chữ chèn làm hỏng ma trận phối cảnh 3D Homography và làm nhiễu MediaPipe.
3. **TRÁNH ảnh dùng ống kính mắt cá (`Fisheye`) cong vẹo cột tường hoặc ảnh AI vẽ sai giải phẫu:** Làm sai lệch phép đo góc nghiêng `pitch` / `roll` của cảm biến con quay hồi chuyển IMU trên điện thoại.
4. **TRÁNH video TikTok nháy đèn chớp giật liên tục, lồng hiệu ứng mờ ảo (` CapCut blur/shake`) hoặc quay cảnh tĩnh vật không có người:** Nếu lỡ có vài giây quay ly nước ở đầu video thì không sao — nhớ bật cờ `--require-person` (hoặc `-RequirePerson` trên PowerShell) để máy tự vứt bỏ các frame không có người!

---

## Phần 3: Hướng Dẫn Từng Bước Chạy Train Trên Máy Windows Tối Nay (`PowerShell` Từ A–Z)

Toàn bộ mã nguồn trong `ml-training/` đã được chuẩn hóa **100% tương thích gốc trên Windows 10/11 (`win32` / `x86_64`)**:
- Thư viện `coremltools` (vốn chỉ có của Apple macOS) đã được gắn điều kiện `sys_platform != 'win32'` trong `pyproject.toml` & `uv.lock`, đồng thời tự động bỏ qua gọn gàng khi xuất model trên Windows.
- Toàn bộ đường dẫn dữ liệu & trọng số tự động chuyển về thư mục cục bộ `ml-training\data` và `ml-training\checkpoints` trên Windows.
- Bộ trọng số não `v3` đã train sẵn trên Mac (**`ml-training/export/out/tigris_director_v3_fp16.npz`**, chỉ nặng **`~5.8 MB`**) đã được đóng gói sẵn trong Git để máy Windows kéo về là **fine-tune nối tiếp được ngay lập tức**!

---

### Bước 1: Cài `Git` + `uv` trên Windows & Kiểm tra GPU NVIDIA CUDA

Mở **Windows PowerShell** (bấm phím `Windows`, gõ `PowerShell`, mở cửa sổ thường không cần quyền Admin):

```powershell
# 1. Kiểm tra Git (nếu chưa có thì cài bằng winget có sẵn trên Windows 10/11)
git --version
# Nếu chưa có Git, chạy dòng dưới rồi tắt mở lại PowerShell:
# winget install --id Git.Git -e --source winget

# 2. Cài đặt trình quản lý môi trường Python siêu tốc `uv` (tự tải sẵn Python 3.12 chuẩn!)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

*(Sau khi cài `uv` xong, hãy đóng cửa sổ PowerShell cũ và mở cửa sổ PowerShell mới để nhận lệnh `uv`, hoặc script `train_windows.ps1` bên dưới cũng sẽ tự tìm `uv.exe` giúp bạn!)*

#### Kiểm tra xem máy Windows của bạn có Card đồ họa rời NVIDIA (`RTX` / `GTX`) không:
```powershell
nvidia-smi
```
- **Trường hợp 1 — Máy có card NVIDIA (`RTX 2060 / 3060 / 4060 / 4070...`):**
  Sau khi chạy `uv sync` ở Bước 2, bạn có thể chạy thêm 1 dòng dưới đây để đổi PyTorch sang bản tăng tốc phần cứng **CUDA 12.6** (giúp tốc độ train nhanh gấp `8–15 lần`, chỉ mất **30 giây – 2 phút**!):
  ```powershell
  cd ml-training
  uv sync
  uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
  ```
  *(Code đã tích hợp tự động nhận diện `torch.cuda.is_available() -> "cuda"` khi để `--device auto`!)*
- **Trường hợp 2 — Máy không có card rời NVIDIA (Laptop văn phòng Intel Iris / AMD Radeon / CPU thuần):**
  **Không cần cài thêm bất cứ gì cả!** Mạng `TigrisDirectorNet` dùng kiến trúc siêu nhẹ `MobileNetV4-Conv-Small` (~3.1 triệu tham số, ảnh đầu vào `224x224`), nên chạy thẳng trên **CPU Windows** với bộ ảnh tuyển chọn `300 – 500` tấm vẫn xong gọn trong khoảng **`3 – 8 phút`**!

---

### Bước 2: `git clone` / `git pull` & Chiến lược chống *"Quên Kiến Thức Cũ"* (`Catastrophic Forgetting`)

Trong PowerShell, di chuyển tới thư mục làm việc của bạn (ví dụ ổ `D:\` hoặc `C:\Projects\`) và kéo code mới nhất về:

```powershell
# Nếu máy Windows chưa từng clone repo này:
git clone <URL_REPO_CUA_BAN> TIGRISCAM
cd TIGRISCAM\ml-training

# Hoặc nếu đã có sẵn thư mục TIGRISCAM trên máy Windows:
cd TIGRISCAM
git pull
cd ml-training
```

> [!IMPORTANT]
> **Giải thích vì sao không cần copy bộ 23,000 ảnh nặng hàng GB từ máy Mac sang Windows & Lưu ý chống "Quên kiến thức cũ":**
> - Trong thư mục `ml-training\export\out\tigris_director_v3_fp16.npz` (`~5.8 MB` đi kèm sẵn khi `git pull`) đã chứa toàn bộ bộ não `TigrisDirectorNet v3` từng học qua 23,000 mẫu cảnh gốc (`SUN397` + `COCO` + `Vietnam Open`).
> - Tuy nhiên, trong học sâu có hiện tượng **Catastrophic Forgetting (Quên thảm khốc)**: nếu bạn chỉ đưa vào 50 bức ảnh quán cafe mà ép máy học với tốc độ quá cao (`lr` lớn) trong 30 vòng (`epochs`), máy sẽ cực giỏi quán cafe nhưng "quên" mất cảnh bãi biển hay cầu thang!
> - Để bảo vệ trí thông minh nền tảng của `v3`, bạn hãy chọn **1 trong 2 chế độ** dưới đây:

| Chế độ | Khi nào nên dùng? | Thiết lập chuẩn an toàn (đã cấu hình sẵn trong `train_windows.ps1`) |
| :--- | :--- | :--- |
| **Chế độ A: Fine-tune nhanh chỉ với `data\user_media\`** *(Khuyên dùng tối nay!)* | Bạn muốn thả ngay `50 – 500` ảnh/video đẹp tự chọn và có model mới trong 3–5 phút mà không cần tải dữ liệu nền. | Giữ tốc độ học êm **`-LearningRate 0.00015`** (`1.5e-4`) và chạy vừa đủ **`-Epochs 6` đến `10`**. Bên trong `train_mps.py`, tốc độ học của tầng thị giác `backbone` tự động giảm còn `0.15x` (`2.25e-5`) và tự khóa thống kê `BatchNorm` khi tập ảnh nhỏ, giữ nguyên khả năng nhận diện 12 cảnh của `v3`! |
| **Chế độ B: Trộn chung ảnh nền mở Việt Nam + `data\user_media\`** | Khi bạn muốn train sâu `12 – 18` epochs để đóng gói bản phát hành lớn mà muốn có lớp đệm dữ liệu đa dạng đủ 12 bối cảnh. | Chạy thêm 1 lệnh tải tự động `360` ảnh Việt Nam (`30` ảnh/bối cảnh $\times$ `12` bối cảnh) làm lớp đệm trước khi chạy `train_windows.ps1` *(từ bản nâng cấp v4, script `04` tự động tạo scaffold `raw_index.jsonl`, `splits.json`, `manifests/*.jsonl` khi thư mục `data\` còn trống)*:<br>`uv run --no-sync python -m data_synth.04_fetch_vietnam_openverse_geo --per-scene-target 30 --artifacts-dir artifacts\v4_windows`<br>Ngoài ra có thể dùng `06_fetch_open_license_media` để tải ảnh người tạo dáng giấy phép CC từ Openverse/YouTube CC làm dữ liệu bổ sung. Khi đó `--user-local-weight 5.0` (hoặc `3.0` cho ảnh CC web) sẽ giữ ảnh có người ưu tiên cao hơn ảnh nền! |

---

### Bước 3: Thả video TikTok / ảnh đẹp vào `data\user_media\` & Chạy 1 lệnh duy nhất!

1. **Tạo sẵn toàn bộ 12 thư mục bối cảnh (hoặc chạy `.\train_windows.ps1` lần đầu để script tự tạo giúp bạn):**
   ```powershell
   # Mở quyền chạy file .ps1 cho phiên PowerShell hiện tại (chỉ cần gõ 1 lần):
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

   # Chạy lần đầu để tự cài uv sync + tự tạo sẵn 12 thư mục con trong data\user_media\
   .\train_windows.ps1
   ```
2. **Mở File Explorer tới `TIGRISCAM\ml-training\data\user_media\`** và thả ảnh (`.jpg`, `.jpeg`, `.png`, `.webp`) hoặc video TikTok (`.mp4`, `.mov`, `.webm`) vào đúng thư mục bối cảnh tương ứng:
   ```text
   ml-training\data\user_media\
   ├── cafe_table\          <-- Thả ảnh/clip tạo dáng quán cafe đẹp vào đây
   ├── stairs_steps\        <-- Thả ảnh/clip cầu thang, bậc thềm vào đây
   ├── ledge_bench\         <-- Thả ảnh/clip ngồi ghế dài, bục cửa vào đây
   ├── railing_balcony\     <-- Thả ảnh/clip ban công, lan can cầu vào đây
   ├── street_walkway\      <-- Thả ảnh/clip dạo phố, vỉa hè, hẻm đẹp vào đây
   ├── wall_facade\         <-- Thả ảnh/clip mặt tiền quán, tường Hội An vào đây
   ├── park_foliage\        <-- Thả ảnh/clip công viên, vườn cây, rừng thông vào đây
   ├── waterfront_beach\    <-- Thả ảnh/clip biển, bờ sông, hồ Tây vào đây
   ├── indoor_window\       <-- Thả ảnh/clip cửa sổ nắng, bảo tàng trong nhà vào đây
   ├── corridor_arch\       <-- Thả ảnh/clip hành lang, mái vòm vào đây
   ├── night_city\          <-- Thả ảnh/clip phố đêm bật flash, đèn neon vào đây
   └── open_plaza\          <-- Thả ảnh/clip quảng trường, phố đi bộ rộng vào đây
   ```
   *(Nếu có vài video tổng hợp nhiều bối cảnh lẫn lộn, bạn cứ thả thẳng ở ngoài `data\user_media\` — `AutoSceneClassifier` sẽ dùng não `v3` tự phân loại bối cảnh cho từng khung hình!)*

3. **Bấm chạy 1 lệnh duy nhất để Nạp ảnh $\rightarrow$ Train $\rightarrow$ Xuất `.tflite` $\rightarrow$ Chép sang Android:**
   ```powershell
   .\train_windows.ps1 -Epochs 8 -LearningRate 0.00015 -Version 4 -RequirePerson
   ```

#### (Tuỳ chọn nâng cao) Chạy rời từng lệnh Python nếu bạn muốn kiểm soát chi tiết:
```powershell
# Bước 3A: Nạp ảnh/video với cơ chế Inverse Aesthetic Warping + lọc bắt buộc có người mẫu thật
uv run python -m data_synth.05_ingest_local_tiktok_or_photos `
  --input-dir data\user_media `
  --require-person `
  --views-per-frame 3 `
  --device auto

# Bước 3B: Fine-tune từ não v3 (tự nhận CUDA nếu có, ưu tiên ảnh tuyển chọn gấp 5.0 lần)
uv run python -m train.train_mps `
  --resume-from export\out\tigris_director_v3_fp16.npz `
  --epochs 8 `
  --batch-size 32 `
  --lr 1.5e-4 `
  --user-local-weight 5.0 `
  --device auto

# Bước 3C: Xuất gói phát hành FP16 TFLite + SHA-256 metadata (tự động bỏ qua CoreML trên Windows)
uv run python -m export.export_models `
  --checkpoint checkpoints\best_director.pt `
  --version 4
```

---

### Bước 4: Đẩy Model `.tflite` Mới Lên Điện Thoại Kiểm Chứng Thực Tế

Ngay khi `.\train_windows.ps1` báo **`HOAN TAT!`**, bạn có 2 file thành phẩm chuẩn xác đã được kiểm tra header `TFL3` và độ lệch FP16 `< 0.08`:
- `ml-training\export\out\tigris_director_fp16.tflite` (`~6.14 MB`)
- `ml-training\export\out\tigris_director_meta.json` (chứa `"version": 4` và mã băm `"sha256"` mới)
*(Đồng thời cả 2 file này cũng đã được tự động copy đè vào `app\src\main\assets\ml\`!)*

Bạn có thể đưa bộ não mới lên điện thoại theo **1 trong 2 cách**:

#### Cách 1: Bơm nóng qua mạng / cáp USB bằng Server FastAPI OTA (Không cần cài lại App Android!)
Backend FastAPI của dự án (`backend\app\model_vault.py`) đọc trực tiếp từ thư mục `ml-training\export\out\`. Khi thấy `"version": 4` lớn hơn bản đang cài trong máy (`version: 3`), điện thoại sẽ tự tải bản cập nhật nóng về chạy ngay:

```powershell
# Mở cửa sổ PowerShell tại thư mục backend:
cd ..\backend
uv sync
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- Nếu cắm cáp USB điện thoại Android vào máy Windows (đã có `adb`): chạy `adb reverse tcp:8000 tcp:8000`, mở lại app **TIGRIS CAM** (bản `sbx`) — app gọi `GET http://127.0.0.1:8000/v1/models/director`, kiểm tra khớp mã băm `SHA-256` và nạp nóng `tigris_director_fp16.tflite` mới ngay lập tức!

#### Cách 2: Đẩy lên Git (hoặc Build thẳng APK trên Android Studio)
Vì thư mục `ml-training/export/out/` và `app/src/main/assets/ml/` được quản lý bởi Git (trong khi `data/`, `checkpoints/`, `*.pt` đã được `.gitignore` chặn an toàn không làm nặng repo), bạn chỉ cần đẩy thành quả từ máy Windows lên Git để đồng bộ về máy Mac hoặc build thẳng APK:

```powershell
cd ..
git status --short
# Kiểm tra chỉ có file trong export/out/ và app/src/main/assets/ml/ thay đổi:
git add ml-training/export/out/tigris_director_fp16.tflite `
        ml-training/export/out/tigris_director_meta.json `
        ml-training/export/out/export_report.json `
        app/src/main/assets/ml/tigris_director_fp16.tflite `
        app/src/main/assets/ml/tigris_director_meta.json
git commit -m "feat(ml): release TigrisDirectorNet v4 trained with curated Vietnam aesthetic shots"
git push
```

> [!TIP]
> **Mẹo kiểm chứng trực quan trên điện thoại:** Mở app **TIGRIS CAM**, nhấn giữ `2 giây` vào nút **`PHONG CÁCH`** để bật bảng ẩn **`AI Telemetry Debug`** — bạn sẽ thấy ngay phiên bản model đang chạy, độ trễ suy luận (`~1–8 ms`), bối cảnh dự đoán, Top-3 dáng gợi ý và vector điều chỉnh góc máy `(Δpitch, Δroll, Δzoom)` mượt mà theo đúng gu thẩm mỹ bạn vừa dạy!
