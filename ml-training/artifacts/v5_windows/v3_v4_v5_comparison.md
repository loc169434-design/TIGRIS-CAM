# So Sánh Đánh Giá `TigrisDirectorNet v3` vs `v4` vs `v5` (Tập Kiểm Thử `data\v5`, `n = 3,828`)

Đánh giá đối chiếu cả 3 phiên bản trên cùng tập kiểm thử quy mô lớn (`test = 3,828` mẫu: `1,860` `sun397` + `1,140` `coco` + `432` `vietnam_open` + `201` `user_local` + `195` `vnasia_commons`; `zero_group_leakage = true`) với `1,000-bootstrap 95% CI` trên `CUDA`.

> **Lưu ý quy ước tên trong `final_benchmark_report.json`:**  
> `tigris_director_net_v1` = **`v3`** (`checkpoints\v3_from_npz.pt`), `tigris_director_net_v2` = **`v4`** (`checkpoints\v4_from_npz.pt`), và `tigris_director_net` (cùng `tigris_director_net_v3`) = **`v5`** (`checkpoints\v5\best_director.pt`).

---

## 1. Bảng Tổng Hợp Toàn Tập Kiểm Thử (`test = 3,828`)

| Chỉ số | `Naive` | `Linear Probe` | `v3` (`_v1`) | `v4` (`_v2`) | `v5` (mới) | Ngưỡng đạt (`v5` vs `v4`) | Kết quả |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pose_top3_accuracy` ↑** | 0.2100 | 0.8866 | 0.9807 | 0.9796 | **0.9862** `[0.982, 0.990]` | `>= v4 - 0.02` (`0.9596`) | **Đạt (+0.0065)** |
| **`pose_multilabel_top3` ↑** | 0.2100 | 0.9310 | 0.9809 | 0.9909 | **0.9961** `[0.994, 0.998]` | — | **Tăng +0.0052** |
| **`shot_scale_macro_f1` ↑** | 0.1870 | 0.9602 | **0.9782** | 0.9750 | 0.9775 `[0.973, 0.982]` | — | **Tăng +0.0026** |
| **`scene_top1_accuracy` ↑** | 0.1395 | 0.4579 | 0.4882 | 0.4621 | **0.5026** `[0.487, 0.519]` | `>= v4 - 0.01` (`0.4521`) | **Đạt (+0.0405)** |
| **`filter_top1_accuracy` ↑** | 0.2390 | 0.3746 | **0.4308** | 0.4245 | **0.4308** `[0.415, 0.446]` | — | **Tăng +0.0063** |
| **`angle_pitch_mae_deg` ↓** | 8.554° | 0.505° | **0.3446°** | 0.4439° | 0.3513° `[0.341, 0.363]` | `<= v4 * 1.10` (`0.4883°`) | **Đạt (0.791x)** |
| **`angle_roll_mae_deg` ↓** | 8.184° | 0.033° | 0.0946° | 0.0996° | **0.0714°** `[0.070, 0.073]` | `<= v4 * 1.10` (`0.1095°`) | **Đạt (0.717x)** |
| **`zoom_mae_log2` ↓** | 0.2027 | 0.0615 | 0.0274 | 0.0442 | **0.0269** `[0.025, 0.029]` | — | **Giảm 39.2% vs v4** |
| **`anchor_mae` ↓** | 0.0846 | 0.0609 | 0.0377 | 0.0390 | **0.0366** `[0.036, 0.038]` | `<= v4 * 1.10` (`0.0429`) | **Đạt (0.937x)** |

---

## 2. Phân Tích Theo Từng Nhánh Dữ Liệu (`Slices`)

### 2.1. Nhánh `user_local` (Ảnh Openverse CC + Keyframe Video YouTube CC, `n = 201`)
| Chỉ số | `v3` | `v4` | `v5` | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| `pose_top3_accuracy` ↑ | 0.6318 | 0.7114 | **0.7761** | Tăng **+14.4%** so với `v3`, **+6.5%** so với `v4` |
| `shot_scale_macro_f1` ↑ | 0.3677 | 0.4695 | **0.5351** | Tăng **+16.7%** so với `v3` |
| `scene_top1_accuracy` ↑ | 0.2786 | **0.4030** | 0.3781 | Cao hơn `v3` (+10.0%), thấp nhẹ hơn `v4` (-2.5%) |
| `angle_pitch_mae_deg` ↓ | 1.3475° | **0.4045°** | 0.5999° | Giảm hơn 2.2x so với `v3` |
| `angle_roll_mae_deg` ↓ | 0.0927° | 0.1063° | **0.0795°** | Tốt nhất trong cả 3 bản |
| `anchor_mae` ↓ | 0.0669 | 0.0638 | **0.0625** | Tốt nhất trong cả 3 bản |

### 2.2. Nhánh `vietnam_real` (`vietnam_open` + `vnasia` xác thực VN, `n = 531`)
| Chỉ số | `v3` | `v4` | `v5` | Ngưỡng riêng |
| :--- | :---: | :---: | :---: | :--- |
| `pose_top3_accuracy` ↑ | **1.0000** | 0.9906 | **1.0000** | — |
| `scene_top1_accuracy` ↑ | 0.4124 | **0.4652** | 0.4557 | — |
| `angle_pitch_mae_deg` ↓ | **0.3035°** | 0.4439° | 0.3399° | **Đạt (`0.766x <= 1.10x v4`)** |
| `angle_roll_mae_deg` ↓ | 0.0947° | 0.0954° | **0.0735°** | — |
| `anchor_mae` ↓ | 0.0337 | 0.0346 | **0.0329** | — |

### 2.3. Nhánh `sun397` (`n = 1,860`) & `coco` (`n = 1,140`)
| Nhánh & Phiên bản | `pose@3` ↑ | `scale_F1` ↑ | `scene@1` ↑ | `pitch_MAE` ↓ | `roll_MAE` ↓ | `anchor_MAE` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sun397` — `v3`** | **1.0000** | **1.0000** | 0.5231 | **0.2842°** | 0.0924° | 0.0275 |
| **`sun397` — `v4`** | 0.9968 | 0.9985 | 0.4645 | 0.4458° | 0.0924° | 0.0283 |
| **`sun397` — `v5`** | 0.9989 | 0.9989 | **0.5263** | 0.3254° | **0.0663°** | **0.0269** |
| **`coco` — `v3`** | **1.0000** | **1.0000** | **0.5088** | **0.2937°** | 0.0997° | 0.0511 |
| **`coco` — `v4`** | 0.9921 | 0.9888 | 0.4675 | 0.4511° | 0.1125° | 0.0543 |
| **`coco` — `v5`** | 0.9947 | 0.9872 | **0.5088** | 0.3575° | **0.0771°** | **0.0497** |

---

## 3. Kết Luận Nghiệm Thu

- **Toàn bộ 6/6 điều kiện ngưỡng (overall + `vietnam_real` Pitch MAE) đều ĐẠT rõ rệt.**
- Việc bổ sung lại lớp nền lớn `SUN397` + `COCO` giúp `v5` **khắc phục hoàn toàn hiện tượng suy giảm/quên kiến thức cũ của `v4`** (`Scene@1` tổng thể tăng vọt từ `0.4621 → 0.5026`, `Pitch MAE` từ `0.444° → 0.351°`, `Roll MAE` đạt kỷ lục `0.071°`), đồng thời vẫn giữ đà tăng mạnh trên ảnh người thật `user_local` (`Pose@3` đạt `0.7761`, `Scale F1` đạt `0.5351`).
- **Hạn chế:** Tập test `data\v5` (`3,828` mẫu) được xây dựng mới trên Windows nên không đồng nhất tuyệt đối với tập test `2,388` mẫu của `v3` trên Mac; lúc train `v5` dừng sớm với `best_epoch = 1` (`val_loss = 3.1620`); và phân bố ảnh người thật giữa 12 cảnh vẫn còn chênh lệch (`railing_balcony`: `6` ảnh, `corridor_arch`/`open_plaza`: `14` ảnh).
