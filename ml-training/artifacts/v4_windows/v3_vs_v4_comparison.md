# So Sánh Đánh Giá `TigrisDirectorNet v3` vs `v4` (Tập Kiểm Thử `v4_windows`, `n = 264`)

Đánh giá đối chiếu trên cùng tập kiểm thử (`test = 264` mẫu: `216` mẫu `vietnam_open` + `48` mẫu `user_local` từ Openverse CC, `zero_group_leakage = true`) với khoảng tin cậy `1,000-bootstrap 95% CI` chạy trên `CUDA` (`NVIDIA GeForce GTX 1650`).

---

## 1. Bảng Tổng Hợp Toàn Tập Kiểm Thử (`test = 264`)

| Chỉ số | `Naive` | `Linear Probe` | `v3` (`v3_from_npz.pt`) | `v4` (`best_director.pt`) | Ngưỡng đạt (`v4` vs `v3`) | Kết quả |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pose_top3_accuracy` ↑** | 0.2614 | 0.5417 | 0.9394 | **0.9735** `[0.951, 0.992]` | `>= v3 - 0.02` (`0.9194`) | **Đạt (+0.0341)** |
| **`pose_multilabel_top3_accuracy` ↑** | 0.2841 | 0.5871 | 0.9394 | **0.9811** `[0.962, 0.996]` | — | **Tăng +0.0417** |
| **`shot_scale_macro_f1` ↑** | 0.1910 | 0.7443 | **0.9632** | 0.9503 `[0.926, 0.973]` | — | Ổn định |
| **`scene_top1_accuracy` ↑** | 0.0795 | 0.5833 | 0.3750 | **0.4242** `[0.364, 0.481]` | `>= v3 - 0.01` (`0.3650`) | **Đạt (+0.0492)** |
| **`filter_top1_accuracy` ↑** | 0.2008 | 0.3182 | 0.4545 | **0.4697** `[0.409, 0.527]` | — | **Tăng +0.0152** |
| **`angle_pitch_mae_deg` ↓** | 8.711° | 0.761° | 0.4374° | **0.4203°** `[0.368, 0.475]` | `<= v3 * 1.10` (`0.4811°`) | **Đạt (0.961x)** |
| **`angle_roll_mae_deg` ↓** | 8.121° | 0.054° | **0.0982°** | 0.1025° `[0.093, 0.113]` | `<= v3 * 1.10` (`0.1080°`) | **Đạt (1.044x)** |
| **`zoom_mae_log2` ↓** | 0.2071 | 0.1574 | **0.0683** | 0.0709 `[0.057, 0.086]` | — | Tương đương |
| **`anchor_mae` ↓** | 0.0843 | 0.1049 | **0.0358** | 0.0364 `[0.033, 0.040]` | `<= v3 * 1.10` (`0.0394`) | **Đạt (1.017x)** |

---

## 2. Phân Tích Theo Nhánh Dữ Liệu (`Slices`)

### 2.1. Nhánh `user_local` (Ảnh người thật Openverse CC qua *Inverse-Warping*, `n = 48`)
| Chỉ số | `v3` | `v4` | Chênh lệch |
| :--- | :---: | :---: | :---: |
| `pose_top3_accuracy` ↑ | 0.6667 | **0.8542** | **+0.1875** |
| `scene_top1_accuracy` ↑ | 0.2292 | **0.3542** | **+0.1250** |
| `angle_pitch_mae_deg` ↓ | 1.2053° | **0.3455°** | **-0.8598° (giảm ~3.5x)** |
| `zoom_mae_log2` ↓ | 0.3007 | **0.2208** | **-0.0799** |
| `anchor_mae` ↓ | 0.0683 | **0.0662** | **-0.0021** |
| `angle_roll_mae_deg` ↓ | **0.0853°** | 0.1087° | +0.0234° |
| `shot_scale_macro_f1` ↑ | **0.5393** | 0.5020 | -0.0373 |

### 2.2. Nhánh `vietnam_real` (Ảnh bối cảnh Việt Nam, `n = 216`)
| Chỉ số | `v3` | `v4` | Chênh lệch |
| :--- | :---: | :---: | :---: |
| `pose_top3_accuracy` ↑ | 1.0000 | 1.0000 | 0.0000 |
| `scene_top1_accuracy` ↑ | 0.4074 | **0.4398** | **+0.0324** |
| `filter_top1_accuracy` ↑ | 0.4676 | **0.4722** | **+0.0046** |
| `angle_pitch_mae_deg` ↓ | **0.2667°** | 0.4369° | +0.1702° |
| `angle_roll_mae_deg` ↓ | **0.1011°** | 0.1012° | +0.0001° |
| `anchor_mae` ↓ | **0.0286** | 0.0298 | +0.0012 |

---

## 3. Kết Luận Nghiệm Thu

- **Toàn bộ 5/5 tiêu chí ngưỡng đạt đều PASS.**
- Điểm cải thiện nổi bật nhất của `v4` nằm ở tập ảnh người thật (`user_local`): độ chính xác gợi ý Top-3 dáng mẫu tăng từ **66.7% → 85.4%**, nhận diện cảnh tăng từ **22.9% → 35.4%**, và sai số góc ngẩng/chúc (`Pitch MAE`) giảm mạnh từ **1.205° → 0.345°**.
- Báo cáo chi tiết JSON & các biểu đồ (`confusion_scene.png`, `confusion_scale.png`, `angle_residuals.png`, `test_predictions_showcase.jpg`) được lưu tại `ml-training/artifacts/v4_windows/`.
