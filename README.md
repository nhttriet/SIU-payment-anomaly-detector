# payment-anomaly-detector

## Nghiên cứu mô hình học sâu kết hợp nhằm nâng cao hiệu quả phát hiện bất thường trong giao dịch thanh toán trực tuyến

---

## 1. Bối cảnh và Phạm vi bài toán

Thanh toán điện tử tại Việt Nam đang tăng trưởng nhanh trên nền hạ tầng chuyển mạch liên ngân hàng. Năm 2024, hệ thống NAPAS xử lý **9,56 tỷ giao dịch** với tổng giá trị **61 triệu tỷ đồng**; sang năm 2025, số lượng giao dịch tiếp tục tăng **23,7%** và giá trị tăng **8,7%** so với năm 2024, đạt bình quân hơn **32 triệu giao dịch mỗi ngày**. Riêng năm 2025, NAPAS đã gửi hơn **3,4 triệu lượt cảnh báo** giao dịch đáng ngờ tới khách hàng và triển khai công cụ cảnh báo tới **47 ngân hàng**.

Nhiều giao dịch bất thường có giá trị không lớn, hợp lệ về hình thức và chỉ bộc lộ dấu hiệu khi đặt trong chuỗi hành vi theo thời gian của cùng một chủ thể. Hệ thống phát hiện và giải thích **3 nhóm hành vi bất thường (Sub-tags)** phục vụ tuân thủ pháp lý:

```text
Tag 1 - Lạm dụng truy cập tự động (Bot / Frequency Anomaly):
  Tần suất và nhịp độ giao dịch mang tính máy móc, khoảng cách giữa các yêu cầu cực ngắn.

Tag 2 - Chiếm đoạt tài khoản (Account Takeover - ATO):
  Giao dịch từ thiết bị, hệ điều hành/trình duyệt hoặc môi trường mạng/Proxy lạ so với lịch sử.

Tag 3 - Dòng tiền đáng ngờ (Suspicious Flow / AML - STR):
  Số tiền lớn bất thường so với trung bình cá nhân hoặc biến động đột biến.
```

---

## 2. Vấn đề của hệ thống giám sát truyền thống

* **Né ngưỡng:** Chia nhỏ số tiền hoặc điều chỉnh nhịp truy vấn ngay dưới ngưỡng tĩnh sẽ bị bỏ lọt.
* **Hợp lệ về hình thức:** Phiên bị đánh cắp hoặc tiền chia nhỏ vẫn qua được tầng bảo mật cơ bản nếu không xét chuỗi hành vi.
* **Cảnh báo nhầm cao:** Hạ ngưỡng để tăng độ phủ khiến chặn nhầm hàng loạt khách hàng thật. Trên tập Test IEEE-CIS, Rule-Based đạt Recall 84,6% nhưng tỷ lệ cảnh báo nhầm lên tới **73,05%**.
* **Phản ứng chậm:** Quy tắc cập nhật thủ công nên phát hiện thường quá muộn.

---

## 3. Mục tiêu

Xây dựng và đánh giá **mô hình học sâu lai hai tầng `Autoencoder + TabNet`**:
* **Tầng 1 — Bottleneck Autoencoder (GPU):** học không giám sát chỉ trên giao dịch hợp lệ, lọc bỏ nhanh phần lưu lượng sạch và sinh thêm đặc trưng (sai số tái tạo, vector tiềm ẩn).
* **Tầng 2 — TabNet chuyên biệt:** chỉ huấn luyện và suy luận trên vùng giao dịch nghi ngờ, cung cấp mặt nạ chú ý (Attention Masks) để giải thích quyết định.

Thực nghiệm làm rõ **hiệu quả** và **hiệu suất** của mô hình lai qua 4 nhóm đối sánh: **Rule-Based**, **Tầng 1 chạy độc lập**, **mô hình 1 tầng (Random Forest, TabNet)** và **mô hình lai (IF + TabNet, AE + TabNet)**.

Đầu ra AI là nhãn nhị phân (`0` Bình thường / `1` Bất thường). Backend FastAPI gắn **3 nhãn phụ** cho giao dịch Nhãn 1 và hiển thị trên Dashboard React + D3.js, hỗ trợ lập **Báo cáo giao dịch đáng ngờ (STR)** theo Luật Phòng, chống rửa tiền số 14/2022/QH15.

---

## 4. Dữ liệu thực nghiệm

### 4.1. Bộ dữ liệu

| Bộ dữ liệu | Quy mô | Test (30% cuối) | Tỷ lệ gian lận (Test) | Vai trò |
| :--- | :---: | :---: | :---: | :--- |
| **IEEE-CIS Fraud Detection** | 590.540 | 177.162 (6.125 gian lận) | 3,46% | **Dữ liệu chính:** giao dịch trực tuyến thực tế, có thông tin thiết bị/mạng và tái tạo được `UID` |
| **ULB Credit Card** | 284.807 | 85.443 (108 gian lận) | 0,13% | Kiểm chứng trên dữ liệu mất cân bằng cực đoan |
| **NeurIPS 2022 BAF (`Base`)** | 1.000.000 | 300.000 | ~1,3% | Kiểm chứng khi phân phối trôi dạt theo tháng |

### 4.2. Giao thức chống rò rỉ dữ liệu
* Chia theo thời gian: **59,5% Train → 10,5% Validation → 30% Test**. Tập Test giữ nguyên phân phối gốc.
* `OrdinalEncoder`, `SimpleImputer`, `RobustScaler` và mã hóa tần suất chỉ `fit` trên Train.
* Đặc trưng hành vi theo `UID` tại thời điểm $t$ chỉ dùng giao dịch quá khứ.
* Mọi ngưỡng (lọc Tầng 1 và quyết định cuối) đều chọn trên Validation.

### 4.3. Nhóm đặc trưng (IEEE-CIS)

| Nhóm | Trường đại diện | Mô tả |
| :--- | :--- | :--- |
| **Định danh & Thời gian** | `TransactionID`, `TransactionDT`, `tx_hour` | Mã giao dịch, dấu thời gian, khung giờ |
| **Tài khoản & Giao dịch** | `TransactionAmt`, `ProductCD`, `card1`–`card6`, `addr1`–`addr2`, `P_emaildomain` | Số tiền, loại dịch vụ, thẻ, vùng địa lý, email |
| **Thiết bị & Mạng** | `DeviceType`, `DeviceInfo`, `id_01`–`id_38` | Thiết bị, hệ điều hành, trình duyệt, IP/Proxy |
| **Đặc trưng Vesta** | `C1`–`C14`, `D1`–`D15`, `M1`–`M9`, `V*` | Tần suất liên kết, khoảng cách thời gian |
| **Hành vi nhân quả theo `UID`** | `uid_tx_count`, `tx_time_diff`, `uid_velocity_3tx`, `uid_device_changed`, `uid_cum_device_switches`, `amt_ratio_mean`, `uid_amt_std` | `UID = card1 + addr1`: tần suất, nhịp độ, đổi thiết bị, biến động số tiền |

Các trường phân loại (`card1`, `addr1`, `DeviceInfo`, `id_31`, …) được đưa vào TabNet dưới dạng **Categorical Embeddings**.

---

## 5. Kiến trúc hệ thống

### 5.1. Luồng vận hành (MLOps)

```text
[Local]                         [Kaggle Tesla T4 GPU]                 [DigitalOcean]
kaggle_benchmark/       ───►    Temporal Split 59.5/10.5/30    ───►   FastAPI REST API
  data_loader.py                Huấn luyện 7 cấu hình                 (2 tầng + 3 Sub-tags)
  benchmark_engine.py           Xuất trọng số & kết quả                     │
  build_kernels.py              ae_tier1.pt, tabnet_tier2.zip        React + D3.js Dashboard
```

### 5.2. Quy trình xử lý 2 tầng

```text
Giao dịch & Định danh thiết bị
        │
        ▼
Đặc trưng hành vi nhân quả (UID = card1 + addr1)
        │
        ▼
┌──────────────────────────────────────────────┐
│ Tầng 1: Bottleneck Autoencoder (GPU)         │ ── Điểm thấp (giao dịch sạch) ──► Cho qua
│ Học trên giao dịch hợp lệ · Ngưỡng giữ ≥88%  │
│ gian lận trên Validation                     │
└──────────────────────────────────────────────┘
        │ Nghi ngờ + [sai số tái tạo, vector tiềm ẩn]
        ▼
┌──────────────────────────────────────────────┐
│ Tầng 2: TabNet chuyên biệt vùng rủi ro       │ ── Nhãn 0/1 + Attention Masks
└──────────────────────────────────────────────┘
        │ Nhãn 1
        ▼
┌──────────────────────────────────────────────┐
│ FastAPI: gắn Tag 1 Bot / Tag 2 ATO / Tag 3   │
│ AML dựa trên đặc trưng kích hoạt             │
└──────────────────────────────────────────────┘
        │
        ▼
   Dashboard React + D3.js (hỗ trợ lập STR)
```

### 5.3. Các cấu hình đối sánh

| Nhóm | Cấu hình | Vai trò |
| :--- | :--- | :--- |
| **1. Baseline** | Rule-Based | Ngưỡng tĩnh trên tần suất, đổi thiết bị, đột biến số tiền |
| **2. Tầng 1 độc lập** | Isolation Forest, Autoencoder | Kiểm tra bộ lọc không giám sát chạy riêng |
| **3. Mô hình 1 tầng** | Random Forest, TabNet | Mô hình có giám sát chạy trên 100% lưu lượng |
| **4. Mô hình lai** | IF + TabNet, **AE + TabNet** | Lọc ở Tầng 1, TabNet chuyên biệt ở Tầng 2 |

---

## 6. Kết quả thực nghiệm

> Chi tiết: [BENCHMARK_REPORT.md](results/benchmark/BENCHMARK_REPORT.md) · Số liệu gốc: [all_benchmarks_combined.csv](results/benchmark/all_benchmarks_combined.csv)
>
> `ms/yêu cầu` là thời gian suy luận theo lô trên toàn tập Test chia cho số giao dịch (Kaggle T4 GPU).

### 6.1. IEEE-CIS (177.162 giao dịch Test, 6.125 gian lận)

| Cấu hình | Precision | Recall | **F1** | AUC-ROC | **PR-AUC** | **FPR** | Huấn luyện (s) | **ms/yêu cầu** | % lọc T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based | 0,0398 | 0,8464 | 0,0761 | 0,5579 | 0,0390 | 73,05% | 0 | 0,000003 | – |
| Isolation Forest (T1) | 0,1077 | 0,1806 | 0,1349 | 0,6222 | 0,0669 | 5,36% | 0,4 | 0,003132 | – |
| Autoencoder (T1) | 0,2087 | 0,2764 | 0,2378 | 0,7365 | 0,1448 | 3,75% | 23,4 | 0,000205 | – |
| Random Forest (1 tầng) | 0,5648 | 0,4235 | **0,4840** | **0,8901** | **0,4845** | 1,17% | 73,2 | 0,005913 | – |
| TabNet (1 tầng) | 0,5192 | 0,4113 | 0,4590 | 0,8535 | 0,4260 | 1,36% | 97,4 | 0,008798 | – |
| Lai: IF + TabNet | **0,5998** | 0,3336 | 0,4287 | 0,7614 | 0,3914 | **0,80%** | 52,1 | 0,009253 | 30,9% |
| **Lai: AE + TabNet** | 0,5219 | 0,4144 | 0,4620 | 0,8201 | 0,4347 | 1,36% | 81,8 | 0,007729 | 30,5% |

### 6.2. ULB Credit Card (85.443 giao dịch Test, 108 gian lận)

| Cấu hình | Precision | Recall | **F1** | AUC-ROC | **PR-AUC** | **FPR** | Huấn luyện (s) | **ms/yêu cầu** | % lọc T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based | 0,0603 | **0,8148** | 0,1123 | 0,8994 | 0,0494 | 1,607% | 0 | 0,000006 | – |
| Random Forest (1 tầng) | **0,9048** | 0,7037 | **0,7917** | **0,9741** | **0,8021** | **0,009%** | 71,0 | 0,002920 | – |
| TabNet (1 tầng) | 0,7043 | 0,7500 | 0,7265 | 0,9658 | 0,7306 | 0,040% | 39,4 | 0,007522 | – |
| Lai: IF + TabNet | 0,7015 | 0,4352 | 0,5371 | 0,9530 | 0,5877 | 0,023% | 8,6 | 0,005445 | 68,1% |
| **Lai: AE + TabNet** | 0,7979 | 0,6944 | 0,7426 | 0,9545 | 0,7040 | 0,022% | 28,6 | 0,003030 | 66,2% |

### 6.3. NeurIPS 2022 BAF (300.000 giao dịch Test, 3.985 gian lận — Trôi dạt theo tháng)

| Cấu hình | Precision | Recall | **F1** | AUC-ROC | **PR-AUC** | **FPR** | Huấn luyện (s) | **ms/yêu cầu** | % lọc T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based | 0,0369 | 0,1009 | 0,0540 | 0,5327 | 0,0157 | 3,55% | 0 | 0,000002 | – |
| Random Forest (1 tầng) | 0,2624 | 0,1905 | 0,2207 | 0,8701 | 0,1591 | 0,72% | 179,8 | 0,005946 | – |
| TabNet (1 tầng) | 0,2446 | 0,2223 | 0,2329 | **0,8781** | **0,1617** | 0,92% | 202,2 | 0,008458 | – |
| **Lai: IF + TabNet** | 0,2294 | **0,2417** | **0,2354** | 0,8277 | 0,1582 | 1,09% | **73,4** | 0,010358 | 13,4% |
| **Lai: AE + TabNet** | **0,2738** | 0,1583 | 0,2006 | 0,7598 | 0,1401 | **0,57%** | 150,5 | 0,008045 | 23,3% |

### 6.4. Nhận xét chính

**So với Rule-Based:** AE + TabNet giảm tỷ lệ cảnh báo nhầm từ **73,05% xuống 1,36%** trên IEEE-CIS (khoảng 54 lần) và tăng F1 khoảng **6 lần** (0,076 → 0,462).

**So với TabNet chạy 1 tầng:**

| | IEEE-CIS | ULB |
| :--- | :--- | :--- |
| F1 | 0,4590 → **0,4620** | 0,7265 → **0,7426** |
| Precision | 0,5192 → **0,5219** | 0,7043 → **0,7979** |
| Cảnh báo giả (FP) | 2.333 → **2.325** | 34 → **19** (−44%) |
| Thời gian huấn luyện | **−16%** | **−27%** |
| Độ trễ suy luận | **−12%** | **nhanh 2,48×** |
| AUC-ROC | 0,854 → 0,820 | 0,966 → 0,955 |

* Mô hình lai **nhanh hơn** TabNet 1 tầng ở cả huấn luyện và suy luận, và **chính xác hơn** ở F1 và Precision. Mức tăng tốc phụ thuộc phần lưu lượng được lọc (30% trên IEEE-CIS, 66% trên ULB).
* AUC-ROC giảm vì giao dịch bị Tầng 1 loại được gán điểm thấp cố định; các chỉ số tại ngưỡng vận hành không bị ảnh hưởng.

**Chọn Autoencoder cho Tầng 1:** nhanh hơn Isolation Forest khoảng **15 lần** và giữ lại nhiều gian lận hơn ở cùng mức lọc (88,3% so với 79,3% trên IEEE-CIS). IF + TabNet cho FPR thấp nhất (0,80%) nhưng Recall và F1 thấp hơn.

**Đối chiếu với Random Forest:** Random Forest vẫn có F1 và PR-AUC cao nhất trên cả hai bộ dữ liệu. Đóng góp của mô hình lai là cải thiện hiệu quả và hiệu suất của **học sâu dạng bảng**, đồng thời giữ khả năng giải thích theo từng giao dịch qua mặt nạ chú ý.

**Giải thích (Attention Masks):** TabNet trong mô hình lai sử dụng các đặc trưng hành vi (`uid_tx_count`, `uid_amt_std`, `tx_time_diff`, `DeviceType`) và đặc trưng từ Autoencoder (`ae_recon_mse`, `ae_latent_*`), làm cơ sở gắn 3 nhãn phụ.

---

## 7. Hướng xử lý sau phát hiện & Hỗ trợ tuân thủ STR

| Nhãn phụ | Căn cứ đặc trưng | Hành động đề xuất |
| :--- | :--- | :--- |
| **Tag 1 — Bot (Tần suất)** | `uid_tx_count`, `uid_velocity_3tx` tăng vọt; `tx_time_diff` cực ngắn | Rate Limiting + xác thực bổ sung (OTP) |
| **Tag 2 — ATO** | `uid_device_changed = 1`, `uid_cum_device_switches` cao, trình duyệt/IP lạ | Vô hiệu hóa phiên + tạm giữ giao dịch + cảnh báo nhóm Bảo mật |
| **Tag 3 — Dòng tiền đáng ngờ** | `amt_ratio_mean`, `amt_change_ratio`, `uid_amt_std` đột biến | Tạm khóa chiều ghi nợ + chuyển nhóm Tuân thủ lập **STR** theo Luật PCRT 14/2022/QH15 |

---

## 8. Cấu trúc thư mục

```text
payment-anomaly-detector/
├── data/
│   ├── raw/                            # Dữ liệu gốc (.gitignore)
│   └── processed/                      # Dữ liệu đã xử lý (.gitignore)
│
├── kaggle_benchmark/                   # Pipeline thực nghiệm tự động trên Kaggle GPU
│   ├── data_loader.py                  # Tiền xử lý & đặc trưng nhân quả chống rò rỉ
│   ├── benchmark_engine.py             # 7 cấu hình: Rule, IF, AE, RF, TabNet, IF+TabNet, AE+TabNet
│   ├── build_kernels.py                # Đóng gói Kaggle Kernels
│   └── kernels/                        # Cấu hình `kaggle kernels push`
│
├── results/benchmark/
│   ├── BENCHMARK_REPORT.md             # Báo cáo phân tích
│   ├── all_benchmarks_combined.csv     # Số liệu tổng hợp
│   ├── ieee_cis/                       # Kết quả & Attention Masks
│   ├── ulb_creditcard/
│   └── neurips_baf/
│
├── notebooks/
│   ├── 01_eda_and_memory_opt.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_train_tier1_filter.ipynb     # Autoencoder & Isolation Forest
│   └── 04_train_tier2_tabnet.ipynb     # TabNet & đối sánh
│
├── ml/
│   ├── features.py
│   ├── autoencoder_model.py            # Tầng 1
│   ├── isolation_forest.py             # Tầng 1 (đối sánh)
│   ├── tabnet_model.py                 # Tầng 2
│   └── saved_models/                   # ae_tier1.pt, if_tier1.pkl, tabnet_tier2.zip (.gitignore)
│
├── backend/                            # FastAPI
│   ├── main.py
│   ├── routers/{predict.py, logs.py}
│   ├── services/{model_service.py, tag_rules.py}
│   └── requirements.txt
│
├── frontend/                           # React + D3.js
│   ├── src/components/{Dashboard, AnomalyChart, LogTable, AlertPanel}.jsx
│   ├── src/App.jsx
│   └── package.json
│
├── docs/{architecture.png, thesis/}
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## 9. Công nghệ sử dụng

| Tầng | Công nghệ |
| :--- | :--- |
| **Dữ liệu** | IEEE-CIS (chính), ULB Credit Card, NeurIPS 2022 BAF |
| **Huấn luyện** | Kaggle Tesla T4 GPU + `kaggle` CLI |
| **Tiền xử lý** | Python, Pandas, NumPy, Scikit-learn |
| **Tầng 1** | PyTorch (Bottleneck Autoencoder); Scikit-learn (Isolation Forest — đối sánh) |
| **Tầng 2** | `pytorch-tabnet` (TabNet + Categorical Embeddings + Attention Masks) |
| **Đối sánh** | Rule-Based, Random Forest |
| **Backend** | FastAPI (gắn 3 Sub-tags) |
| **Giao diện** | React + D3.js |
| **Triển khai** | Docker Compose + DigitalOcean |

---

## 10. Đóng góp chính

1. **Khoa học:** Đề xuất mô hình lai `Autoencoder + TabNet`, trong đó Autoencoder vừa lọc lưu lượng sạch vừa cung cấp đặc trưng tiềm ẩn cho TabNet chuyên biệt vùng rủi ro. Thực nghiệm cho thấy mô hình lai nhanh hơn TabNet 1 tầng (huấn luyện −16% đến −27%, suy luận −12% đến 2,48×) và có F1/Precision cao hơn, đồng thời giảm cảnh báo nhầm khoảng 54 lần so với Rule-Based trên IEEE-CIS.
2. **Kỹ thuật:** Pipeline thực nghiệm tự động trên Kaggle GPU với giao thức chống rò rỉ theo thời gian; triển khai FastAPI + React/D3.js bằng Docker Compose.
3. **Thực tiễn:** Dùng mặt nạ chú ý của TabNet kết hợp 3 nhãn phụ (Bot, ATO, Dòng tiền đáng ngờ) để giải thích từng cảnh báo, hỗ trợ lập **STR** theo Luật Phòng, chống rửa tiền 2022.

---

## 11. Kế hoạch thực hiện (10/2026 – 03/2027)

| Tháng | Nội dung |
| :---: | :--- |
| **1 (10/2026)** | Cơ sở lý thuyết (Autoencoder, Isolation Forest, TabNet, Random Forest), nghiệp vụ STR |
| **2 (11/2026)** | Giao thức chia theo thời gian, tái tạo `UID`, trích xuất đặc trưng nhân quả |
| **3 (12/2026)** | Huấn luyện và đối sánh 7 cấu hình trên 3 bộ dữ liệu (Kaggle GPU) |
| **4 (01/2027)** | FastAPI (suy luận AE + TabNet, 3 Sub-tags), Dashboard React + D3.js, Docker Compose |
| **5 (02/2027)** | Tổng hợp kết quả, viết bài báo và bản thảo luận văn |
| **6 (03/2027)** | Hoàn thiện luận văn, kiểm thử demo, bảo vệ |

---

* **Học viên thực hiện:** Nguyễn Huỳnh Thanh Triết (MSHV: 8480101250013)
* **Giảng viên hướng dẫn:** TS. Huỳnh Đệ Thủ — TS. Phạm Công Thành
* **Chương trình:** Thạc sĩ Khoa học Máy tính (Khóa 2025–2027) — Trường Đại học Tư thục Quốc tế Sài Gòn (SIU)
