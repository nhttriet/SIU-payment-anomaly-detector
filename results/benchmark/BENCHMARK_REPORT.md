# Báo cáo thực nghiệm: Rule-Based vs Mô hình 1 tầng vs Mô hình lai 2 tầng

**Mục đích:** Làm rõ **hiệu quả** (độ chính xác, cảnh báo nhầm) và **hiệu suất** (thời gian huấn luyện, độ trễ suy luận) của mô hình học sâu lai so với quy tắc cứng và mô hình chạy một tầng.

* **Hạ tầng:** Kaggle Nvidia Tesla T4 GPU, chạy tự động qua `kaggle` CLI.
* **Dữ liệu:** IEEE-CIS (chính), ULB Credit Card và NeurIPS 2022 BAF (kiểm chứng). Không dùng dữ liệu giả lập.
* **Giao thức chống rò rỉ:** chia theo thời gian `59,5% Train → 10,5% Validation → 30% Test`. Bộ mã hóa/chuẩn hóa chỉ `fit` trên Train; đặc trưng hành vi `UID` chỉ dùng lịch sử quá khứ; mọi ngưỡng ($\tau_1$ lọc Tầng 1, $\tau_2$ quyết định) chọn trên Validation.
* **Đo độ trễ:** `ms/yêu cầu` = tổng thời gian suy luận theo lô trên toàn tập Test ÷ số giao dịch (có `torch.cuda.synchronize()`). Đây là **thông lượng quy đổi**, không phải độ trễ của một yêu cầu đơn lẻ trực tuyến. Với mô hình lai, thời gian gồm Tầng 1 chạy trên 100% Test + Tầng 2 chỉ chạy trên phần nghi ngờ.

---

## 1. Bốn nhóm cấu hình đối sánh (7 cấu hình)

| Nhóm | Cấu hình | Vai trò |
| :--- | :--- | :--- |
| **1. Baseline** | `01` Rule-Based | Ngưỡng tĩnh trên tần suất, đổi thiết bị, đột biến số tiền |
| **2. Tầng 1 độc lập** (ablation) | `02` Isolation Forest, `03` Bottleneck Autoencoder (GPU) | Chứng minh bộ lọc không giám sát chạy riêng chưa đủ chính xác |
| **3. Mô hình 1 tầng** | `04` Random Forest, `05` TabNet | Mô hình có giám sát chạy trên 100% lưu lượng |
| **4. Mô hình lai 2 tầng** | `06` IF + TabNet, `07` **AE + TabNet** (đề xuất) | Tầng 1 lọc bỏ giao dịch sạch; TabNet chuyên biệt chỉ học và suy luận trên vùng rủi ro, nhận thêm điểm bất thường và vector tiềm ẩn từ Tầng 1 |

Cơ chế chọn ngưỡng Tầng 1: lấy phân vị lọc cao nhất trên Validation mà vẫn giữ **≥ 88% giao dịch gian lận** đi tiếp sang Tầng 2.

---

## 2. Kết quả trên IEEE-CIS (dữ liệu chính)

`177.162` giao dịch Test, `6.125` gian lận (3,46%).

| Cấu hình | Precision | Recall | **F1** | AUC-ROC | **PR-AUC** | **FPR** | Huấn luyện (s) | **ms/yêu cầu** | % lọc T1 | Recall T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01. Rule-Based | 0,0398 | 0,8464 | 0,0761 | 0,5579 | 0,0390 | 73,05% | 0 | 0,000003 | – | – |
| 02. Isolation Forest (T1) | 0,1077 | 0,1806 | 0,1349 | 0,6222 | 0,0669 | 5,36% | 0,4 | 0,003132 | – | – |
| 03. Autoencoder (T1, GPU) | 0,2087 | 0,2764 | 0,2378 | 0,7365 | 0,1448 | 3,75% | 23,4 | 0,000205 | – | – |
| 04. Random Forest (1 tầng) | 0,5648 | 0,4235 | **0,4840** | **0,8901** | **0,4845** | 1,17% | 73,2 | 0,005913 | – | – |
| 05. TabNet (1 tầng) | 0,5192 | 0,4113 | 0,4590 | 0,8535 | 0,4260 | 1,36% | 97,4 | 0,008798 | – | – |
| 06. Lai: IF + TabNet | **0,5998** | 0,3336 | 0,4287 | 0,7614 | 0,3914 | **0,80%** | 52,1 | 0,009253 | 30,9% | 79,3% |
| **07. Lai: AE + TabNet** | 0,5219 | 0,4144 | 0,4620 | 0,8201 | 0,4347 | 1,36% | 81,8 | 0,007729 | 30,5% | 88,3% |

---

## 3. Kết quả trên ULB Credit Card (kiểm chứng, mất cân bằng cực đoan)

`85.443` giao dịch Test, `108` gian lận (0,126%).

| Cấu hình | Precision | Recall | **F1** | AUC-ROC | **PR-AUC** | **FPR** | Huấn luyện (s) | **ms/yêu cầu** | % lọc T1 | Recall T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01. Rule-Based | 0,0603 | **0,8148** | 0,1123 | 0,8994 | 0,0494 | 1,607% | 0 | 0,000006 | – | – |
| 02. Isolation Forest (T1) | 0,1542 | 0,5926 | 0,2447 | 0,9646 | 0,1193 | 0,411% | 0,3 | 0,002835 | – | – |
| 03. Autoencoder (T1, GPU) | 0,4412 | 0,1389 | 0,2113 | 0,9558 | 0,2368 | 0,022% | 14,0 | 0,000182 | – | – |
| 04. Random Forest (1 tầng) | **0,9048** | 0,7037 | **0,7917** | **0,9741** | **0,8021** | **0,009%** | 71,0 | 0,002920 | – | – |
| 05. TabNet (1 tầng) | 0,7043 | 0,7500 | 0,7265 | 0,9658 | 0,7306 | 0,040% | 39,4 | 0,007522 | – | – |
| 06. Lai: IF + TabNet | 0,7015 | 0,4352 | 0,5371 | 0,9530 | 0,5877 | 0,023% | 8,6 | 0,005445 | 68,1% | 97,2% |
| **07. Lai: AE + TabNet** | 0,7979 | 0,6944 | 0,7426 | 0,9545 | 0,7040 | 0,022% | 28,6 | 0,003030 | 66,2% | 97,2% |

---

## 4. Kết quả trên NeurIPS 2022 BAF (kiểm chứng, có trôi dạt theo tháng)

`300.000` giao dịch Test, `3.985` gian lận (1,33%).

| Cấu hình | Precision | Recall | **F1** | AUC-ROC | **PR-AUC** | **FPR** | Huấn luyện (s) | **ms/yêu cầu** | % lọc T1 | Recall T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01. Rule-Based | 0,0369 | 0,1009 | 0,0540 | 0,5327 | 0,0157 | 3,55% | 0 | 0,000002 | – | – |
| 02. Isolation Forest (T1) | 0,0213 | 0,2966 | 0,0397 | 0,5925 | 0,0209 | 18,36% | 0,4 | 0,003133 | – | – |
| 03. Autoencoder (T1, GPU) | 0,0142 | **0,5997** | 0,0278 | 0,5199 | 0,0136 | 55,91% | 36,3 | 0,000163 | – | – |
| 04. Random Forest (1 tầng) | 0,2624 | 0,1905 | 0,2207 | 0,8701 | 0,1591 | 0,72% | 179,8 | 0,005946 | – | – |
| 05. TabNet (1 tầng) | 0,2446 | 0,2223 | 0,2329 | **0,8781** | **0,1617** | 0,92% | 202,2 | 0,008458 | – | – |
| **06. Lai: IF + TabNet** | 0,2294 | 0,2417 | **0,2354** | 0,8277 | 0,1582 | 1,09% | **73,4** | 0,010358 | 13,4% | 92,5% |
| **07. Lai: AE + TabNet** | **0,2738** | 0,1583 | 0,2006 | 0,7598 | 0,1401 | **0,57%** | 150,5 | 0,008045 | 23,3% | 80,6% |

> Trên tập dữ liệu có trôi dạt phân phối theo tháng, `TabNet` (kèm Categorical Embeddings) vượt `Random Forest` ở cả F1, AUC-ROC và PR-AUC; mô hình lai `IF + TabNet` đạt **F1 cao nhất toàn bảng (`0,2354`)** với thời gian huấn luyện nhanh gấp **2,76 lần** (`73,4 s` so với `202,2 s`), còn `AE + TabNet` đạt **Precision cao nhất (`27,38%`)** và **tỷ lệ cảnh báo nhầm thấp nhất (`0,57%`, giảm 38,8% số cảnh báo giả so với TabNet 1 tầng)**.

---

## 5. Phân tích

### 5.1. Mô hình lai so với Rule-Based (hiệu quả)
* Trên IEEE-CIS, AE + TabNet giảm tỷ lệ cảnh báo nhầm từ **73,05% xuống 1,36%** (khoảng 54 lần) và tăng F1 từ 0,076 lên **0,462** (khoảng 6 lần). Rule-Based chỉ đạt Recall cao nhờ chặn gần như mọi giao dịch.
* Trên ULB, FPR giảm từ 1,607% xuống **0,022%** (73 lần), F1 tăng từ 0,112 lên **0,743**.

### 5.2. Mô hình lai so với TabNet chạy 1 tầng
| Chỉ số | IEEE-CIS: TabNet → AE + TabNet | ULB: TabNet → AE + TabNet |
| :--- | :--- | :--- |
| F1 | 0,4590 → **0,4620** (+0,003) | 0,7265 → **0,7426** (+0,016) |
| Precision | 0,5192 → **0,5219** | 0,7043 → **0,7979** (+9,4 điểm) |
| Recall | 0,4113 → **0,4144** | 0,7500 → 0,6944 (−5,6 điểm) |
| PR-AUC | 0,4260 → **0,4347** | 0,7306 → 0,7040 |
| AUC-ROC | 0,8535 → 0,8201 | 0,9658 → 0,9545 |
| Số cảnh báo giả (FP) | 2.333 → **2.325** | 34 → **19** (−44%) |
| Thời gian huấn luyện | 97,4 s → **81,8 s** (−16%) | 39,4 s → **28,6 s** (−27%) |
| Độ trễ suy luận | 0,00880 → **0,00773 ms** (−12%) | 0,00752 → **0,00303 ms** (nhanh 2,48×) |

* **Hiệu suất:** Mô hình lai luôn nhanh hơn TabNet 1 tầng ở cả huấn luyện lẫn suy luận, vì TabNet chỉ phải xử lý phần giao dịch nghi ngờ: khoảng 69,5% trên IEEE-CIS (lọc 30,5%) và 33,8% trên ULB (lọc 66,2%). Mức tăng tốc tỷ lệ với phần lưu lượng được lọc, nên trên ULB tăng tốc rõ hơn nhiều.
* **Hiệu quả:** F1 và Precision tăng trên cả hai bộ dữ liệu; số cảnh báo giả giảm rõ trên ULB. Mức cải thiện F1 trên IEEE-CIS là nhỏ.
* **AUC-ROC giảm** ở mô hình lai: giao dịch bị Tầng 1 loại được gán điểm thấp cố định, nên những ca gian lận bị Tầng 1 loại nhầm (11,7% trên IEEE-CIS) bị dồn xuống cuối bảng xếp hạng. Các chỉ số tại ngưỡng vận hành (Precision, F1, FPR) không bị ảnh hưởng bởi điều này, nhưng cần nêu rõ trong luận văn.

### 5.3. Chọn bộ lọc Tầng 1: Autoencoder hay Isolation Forest
* Autoencoder trên GPU nhanh hơn Isolation Forest khoảng **15 lần** (0,0002 so với 0,003 ms/yêu cầu) và có PR-AUC độc lập cao gấp đôi trên IEEE-CIS.
* Ở cùng mức lọc ~30% trên IEEE-CIS, AE giữ lại **88,3%** gian lận, IF chỉ giữ **79,3%**. Vì vậy IF + TabNet có Precision và FPR tốt nhất bảng (0,80%) nhưng Recall và F1 thấp hơn, và còn chậm hơn TabNet 1 tầng do IF chạy trên CPU.
* Autoencoder còn cung cấp vector tiềm ẩn và sai số tái tạo làm đặc trưng cho TabNet. Trên ULB, `ae_latent_3` và `ae_latent_4` lọt Top 6 mặt nạ chú ý của TabNet; trên IEEE-CIS, `ae_recon_mse` nằm trong Top 18.

### 5.4. Đối chiếu với Random Forest
* Random Forest vẫn đạt **F1, PR-AUC và AUC-ROC cao nhất** trên cả IEEE-CIS và ULB. Điều này phù hợp với các nghiên cứu cho thấy mô hình cây thường mạnh trên dữ liệu bảng.
* Lợi thế của AE + TabNet so với Random Forest nằm ở **khả năng giải thích nội tại** (mặt nạ chú ý theo từng giao dịch, dùng trực tiếp cho 3 nhãn phụ STR) và độ trễ tương đương trên ULB (0,00303 so với 0,00292 ms). Trên IEEE-CIS, mô hình lai vẫn chậm hơn RF (0,00773 so với 0,00591 ms).
* Luận văn nên trình bày trung thực: đóng góp của mô hình lai là **cải thiện hiệu suất và độ chính xác của học sâu dạng bảng (TabNet)** đồng thời giữ khả năng giải thích, chứ không khẳng định vượt Random Forest về độ chính xác.

### 5.5. Mặt nạ chú ý TabNet (giải thích)
* **IEEE-CIS (AE + TabNet):** `C14`, `C13`, `V29`, `V30`, `C6`, …, `DeviceType` (Top 10), `uid_tx_count` (Top 11), `uid_amt_std` (Top 13), `ae_recon_mse` (Top 18).
* **ULB (AE + TabNet):** `V17`, `V3`, `Amount`, `ae_latent_3`, `V14`, `ae_latent_4`, …, `tx_hour`, `uid_amt_std`, `tx_time_diff`.
* Các đặc trưng hành vi nhân quả (`uid_tx_count`, `uid_amt_std`, `tx_time_diff`) và đặc trưng từ Autoencoder đều được TabNet sử dụng, là cơ sở ánh xạ sang 3 nhãn phụ Bot / ATO / AML.
