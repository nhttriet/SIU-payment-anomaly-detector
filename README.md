# payment-anomaly-detector

## Nghiên cứu mô hình học sâu kết hợp nhằm nâng cao hiệu quả phát hiện bất thường trong giao dịch thanh toán trực tuyến

---

## 1. Bối cảnh và Phạm vi bài toán

Thanh toán điện tử tại Việt Nam đang tăng trưởng nhanh trên nền hạ tầng chuyển mạch liên ngân hàng. Năm 2024, hệ thống NAPAS xử lý **9,56 tỷ giao dịch** với tổng giá trị **61 triệu tỷ đồng**; sang năm 2025, số lượng giao dịch tiếp tục tăng **23,7%** và giá trị tăng **8,7%** so với năm 2024, đạt bình quân hơn **32 triệu giao dịch mỗi ngày**. Đi kèm với quy mô giao dịch trực tuyến tức thời là sự gia tăng của các rủi ro gian lận và lạm dụng hạ tầng thanh toán (riêng năm 2025, NAPAS đã gửi hơn **3,4 triệu lượt cảnh báo** giao dịch đáng ngờ tới khách hàng và triển khai công cụ cảnh báo tới **47 ngân hàng**).

Trong thực tế vận hành, nhiều giao dịch bất thường có giá trị không lớn, đầy đủ thông tin hợp lệ về hình thức và chỉ bộc lộ dấu hiệu khi được đặt trong chuỗi hành vi theo thời gian của cùng một chủ thể. Hệ thống tập trung phát hiện và giải thích **3 nhóm hành vi bất thường điển hình (Sub-tags)** phục vụ tuân thủ pháp lý:

```text
Tag 1 - Lạm dụng truy cập tự động (Bot / Frequency Anomaly):
  Phát sinh giao dịch với tần suất và nhịp độ mang tính máy móc, khoảng cách
  thao tác giữa các yêu cầu liên tiếp cực ngắn.

Tag 2 - Chiếm đoạt tài khoản (Account Takeover - ATO):
  Đăng nhập/giao dịch từ thiết bị lạ, hệ điều hành/trình duyệt khác thường hoặc
  môi trường mạng/Proxy mới so với lịch sử của cùng một chủ thể.

Tag 3 - Dòng tiền đáng ngờ (Suspicious Flow / AML - STR):
  Số tiền giao dịch lớn bất thường so với giá trị trung bình cá nhân hoặc có
  biến động đột biến, phục vụ rà soát và lập Báo cáo giao dịch đáng ngờ (STR).
```

---

## 2. Vấn đề của hệ thống giám sát truyền thống

Các hệ thống giám sát truyền thống dựa trên quy tắc cứng (Rule-based) không đáp ứng được bài toán trên vì bốn nguyên nhân:

* **Kẻ tấn công thay đổi phương thức liên tục để né ngưỡng:** Các biến thể chia nhỏ số tiền hoặc điều chỉnh nhịp truy vấn nằm ngay dưới ngưỡng tĩnh (T1, T2, T3) sẽ bị bỏ lọt hoàn toàn.
* **Giao dịch hợp lệ về mặt hình thức:** Phiên xác thực bị đánh cắp hoặc các khoản tiền chia nhỏ vẫn hợp lệ ở tầng bảo mật cơ bản nếu không xét chuỗi hành vi theo thời gian và độ ổn định thiết bị/IP.
* **Tỷ lệ cảnh báo nhầm rất cao (High False Positive Rate):** Khi hạ ngưỡng quy tắc cứng để tăng độ phủ (Recall), hệ thống chặn nhầm hàng loạt giao dịch hợp lệ của khách hàng thật (thực nghiệm trên tập Test IEEE-CIS cho thấy Rule-based để đạt Recall 84,64% đã gây tỷ lệ cảnh báo giả lên tới **73,05%**).
* **Phản ứng chậm trễ:** Quy tắc phải cập nhật thủ công nên thời điểm phát hiện thường quá muộn so với thời điểm hành vi bất thường bắt đầu.

---

## 3. Mục tiêu

Nghiên cứu và xây dựng hệ thống tự động phát hiện bất thường trong giao dịch thanh toán trực tuyến dựa trên **Kiến trúc Học sâu Chú ý Bảng Kết hợp Hai Tầng (Two-Tier Attentive Deep Learning Cascade)**:
* **Tầng 1 (Bộ lọc nhanh không giám sát):** Đối sánh **Deep Bottleneck Autoencoder (`AE` trên GPU)** và **Isolation Forest (`IF`)** huấn luyện chỉ trên giao dịch hợp lệ (`y = 0`) kèm cơ chế cắt ngưỡng tối ưu trên tập Validation (*Validation-Calibrated Pareto Gating*).
* **Tầng 2 (Học sâu chú ý bảng & Giải thích nội tại):** Sử dụng mạng **`TabNet`** (*Attentive Interpretable Tabular Learning — AAAI 2021*) với cơ chế lựa chọn đặc trưng tuần tự đa bước và mặt nạ chú ý thưa `entmax` (*Sparse Feature Attention Masks*), kết hợp hiệu chỉnh xác suất cùng điểm bất thường Tầng 1.

Hệ thống được huấn luyện chính trên dữ liệu thực tế **IEEE-CIS Fraud Detection** (590.540 giao dịch — không dùng dữ liệu giả lập) và kiểm chứng mở rộng trên **NeurIPS 2022 Bank Account Fraud** (1.000.000 bản ghi) cùng **ULB European Credit Card** (284.807 giao dịch), tổng cộng **45 kịch bản thực nghiệm trên 1.875.347 giao dịch**.

Về mặt nghiệp vụ, mô hình AI thực hiện dự đoán nhị phân (`0`: Bình thường, `1`: Bất thường) kèm mặt nạ chú ý đặc trưng (`Attention Masks`); sau đó lớp logic ở Backend (**FastAPI**) tự động phân loại các giao dịch Nhãn 1 vào **3 nhãn phụ** (Bot, ATO, Dòng tiền đáng ngờ) và trực quan hóa trên **React + D3.js Dashboard** nhằm hỗ trợ cán bộ tuân thủ lập **Báo cáo giao dịch đáng ngờ (STR)** theo Luật Phòng, chống rửa tiền số 14/2022/QH15.

---

## 4. Dữ liệu thực nghiệm & Giao thức Chống rò rỉ (Zero-Leakage Protocol)

### 4.1. Bộ dữ liệu chính — IEEE-CIS Fraud Detection (Giao dịch trực tuyến thực tế)

Đề tài sử dụng **100% dữ liệu giao dịch trực tuyến thực tế** từ bộ dữ liệu chuẩn quốc tế **IEEE-CIS Fraud Detection** (Vesta Corporation & IEEE Computational Intelligence Society):

* **Tổng quy mô có nhãn:** **590.540 giao dịch** (gồm 20.663 giao dịch bất thường, chiếm **3,50%**) nối với **144.233 bản ghi định danh thiết bị/mạng** (434 trường gốc qua khóa `TransactionID`).
* **Phân chia nghiêm ngặt theo trình tự thời gian (`Temporal Split` theo `TransactionDT`):**
  * **Khối Phát triển (70% đầu — 413.378 giao dịch):** Chia tiếp theo thời gian thành **Tập Huấn luyện (`Train` — 59,5% đầu: 351.371 giao dịch)** và **Tập Hiệu chỉnh (`Temporal Validation` — 10,5% kế tiếp: 62.007 giao dịch)** để dừng sớm (*early stopping*) và tối ưu ngưỡng lọc Tầng 1 ($\tau_1^*$) lẫn ngưỡng quyết định Tầng 2 ($\tau_2^*$).
  * **Tập Kiểm thử độc lập (`Test` — 30% cuối: 177.162 giao dịch, gồm 6.125 mẫu bất thường ~ 3,46%):** Giữ nguyên phân phối gốc, tuyệt đối không can thiệp trong suốt quá trình trích xuất thống kê, chuẩn hóa và chọn ngưỡng.
* **Chống rò rỉ tương lai (`Causal Feature Engineering`):** Mọi bộ mã hóa (`OrdinalEncoder`), điền khuyết (`SimpleImputer`) và chuẩn hóa (`RobustScaler`) chỉ `fit` trên tập `Train`. Toàn bộ đặc trưng hành vi theo `UID` tại thời điểm $t$ chỉ được phép tính lũy tiến nhân quả từ các giao dịch quá khứ $t' \le t$.

### 4.2. Cấu trúc các nhóm trường dữ liệu và Đặc trưng cửa sổ trượt nhân quả (UID)

| Nhóm dữ liệu | Trường đại diện | Mô tả nghiệp vụ |
| :--- | :--- | :--- |
| **1. Định danh & Thời gian** | `TransactionID`, `TransactionDT`, `tx_hour` | Mã giao dịch duy nhất, dấu thời gian thực (giây) và khung giờ thực hiện giao dịch trong ngày |
| **2. Tài khoản & Giao dịch** | `TransactionAmt`, `ProductCD`, `card1`–`card6`, `addr1`–`addr2`, `P_emaildomain`, `R_emaildomain` | Số tiền giao dịch, loại dịch vụ thanh toán, thông tin thẻ/tài khoản, mã vùng địa lý và tên miền email |
| **3. Thiết bị & Mạng (Identity)** | `DeviceType`, `DeviceInfo`, `id_01`–`id_38` | Loại thiết bị (mobile/desktop), hệ điều hành, trình duyệt (`id_31`), điểm tín nhiệm thiết bị, IP và Proxy ẩn danh |
| **4. Mật độ & Khoảng cách (Vesta)** | `C1`–`C14`, `D1`–`D15`, `M1`–`M9`, `V12`–`V308` | Tần suất liên kết thực thể, khoảng cách thời gian giữa các giao dịch trước đó và đặc trưng tổng hợp Vesta |
| **5. Đặc trưng cửa sổ trượt nhân quả (`UID`)** | `UID`, `uid_tx_count`, `tx_time_diff`, `uid_velocity_3tx`, `uid_device_changed`, `uid_cum_device_switches`, `amt_ratio_mean`, `amt_change_ratio`, `uid_amt_std` | Tái tạo chủ thể `UID = card1 + addr1` trích xuất 4 nhóm hành vi nhân quả quá khứ: (1) Tần suất tích lũy, (2) Nhịp độ & vận tốc burst 3 giao dịch, (3) Lịch sử đổi thiết bị/môi trường, (4) Độ lệch chuẩn & tỷ lệ đột biến số tiền |

### 4.3. Hệ thống Bộ dữ liệu Kiểm chứng Mở rộng (Cross-Domain Benchmarks)

Để đánh giá khách quan tính tổng quát hóa học thuật, pipeline thực nghiệm đối sánh đồng nhất trên **3 bộ dữ liệu chuẩn quốc tế (1.875.347 giao dịch)**:

| Bộ dữ liệu | Quy mô chạy | Mẫu Test (30% cuối) | Tỷ lệ Fraud (Test) | Vai trò trong nghiên cứu |
| :--- | :---: | :---: | :---: | :--- |
| **1. IEEE-CIS Fraud Detection** | 590.540 | 177.162 (6.125 Fraud) | 3,457% | **Dữ liệu chính:** Giao dịch trực tuyến thực tế có đủ chuỗi `UID` và thông tin Thiết bị/Mạng cho 3 Sub-tags STR. |
| **2. NeurIPS 2022 BAF (`Base`)** | 1.000.000 | 300.000 (3.985 Fraud) | 1,328% | **Kiểm chứng *Concept Drift*:** Chuẩn ngân hàng hiện đại của Feedzai (*NeurIPS 2022*) phân chia theo tháng. |
| **3. ULB European Credit Card** | 284.807 | 85.443 (108 Fraud) | 0,126% | **Kiểm chứng mất cân bằng cực đoan:** Chuẩn đối sánh thẻ tín dụng thực tế Châu Âu (ẩn danh PCA, không có `UID`). |

---

## 5. Kiến trúc hệ thống

### Luồng vận hành tự động (MLOps với Kaggle GPU API)

```text
[Local Modular Pipeline]              [Kaggle Tesla T4 GPU]                [DigitalOcean Server]
           │                                    │                                    │
kaggle_benchmark/                     3 GPU Kernels tự động                Load ml/saved_models/
  ├── data_loader.py       ──────►    Temporal Split (59.5/10.5/30)  ───►  FastAPI REST API
  ├── benchmark_engine.py             Train 15 Models (4 Groups)           (2-Tier + 3 Sub-tags)
  └── build_kernels.py                Export Weights & CSV/JSON                      │
                                      (ae_tier1.pt, if_tier1.pkl,          React + D3.js
                                       tabnet_tier2.zip, xgb_single.pkl)   STR Compliance Dashboard
```

### Quy trình xử lý 2 tầng (Kiến trúc Học sâu Kết hợp `Autoencoder/IF + TabNet`)

```text
Dữ liệu Giao dịch & Định danh Thiết bị (IEEE-CIS)
        │
        ▼
Tiền xử lý Nhân quả & Feature Engineering (UID = card1 + addr1)
(Causal Sliding Window: 4 nhóm hành vi · Zero-Leakage Temporal Split)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Tầng 1: GPU Bottleneck Autoencoder / Isolation Forest   │ ── Bình thường (~61%) ──► Cho qua ngay
│  (Chỉ học trên mẫu hợp lệ y=0 · Pareto Gating trên Val)  │                           (~0,00025 ms/req)
└──────────────────────────────────────────────────────────┘
        │ Nghi ngờ bất thường (High-Risk Traffic)
        ▼
┌──────────────────────────────────────────────────────────┐
│  Tầng 2: TabNet Attentive Deep Learning (AAAI 2021)      │ ── Phân loại học sâu + Hiệu chỉnh xác suất
│  (Đầu ra nhị phân 0/1 · Mặt nạ chú ý thưa entmax)        │    (Giảm 61,1% độ trễ so với TabNet 1 tầng;
└──────────────────────────────────────────────────────────┘     giảm 82 lần cảnh báo nhầm so với Rule-Based)
        │ Giao dịch Nhãn 1 (Bất thường) + TabNet Attention Masks
        ▼
┌──────────────────────────────────────────────────────────┐
│  Backend FastAPI (Logic Rule-based Gắn Nhãn Phụ)         │ ── Tag 1: Lạm dụng Bot (Tần suất & Vận tốc)
│  Đối chiếu đặc trưng kích hoạt & Attention Masks         │ ── Tag 2: Chiếm đoạt TK - ATO (Đổi thiết bị/IP)
│                                                          │ ── Tag 3: Dòng tiền đáng ngờ (Đột biến số tiền)
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Dashboard React + D3.js                                 │ ── Giải thích trực quan · Hỗ trợ lập
│                                                          │    Báo cáo giao dịch đáng ngờ (STR)
└──────────────────────────────────────────────────────────┘
```

### Chi tiết 4 nhóm mô hình đối sánh thực nghiệm (15 cấu hình / bộ dữ liệu)

| Nhóm | Các mô hình đối sánh | Vai trò trong thực nghiệm |
| :--- | :--- | :--- |
| **Nhóm 1 — Baseline & ML 1 tầng** | Rule-Based, Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost | Đối chứng toàn diện từ quy tắc ngưỡng tĩnh đến các thuật toán Gradient Boosted Trees hiện đại nhất chạy trên 100% lưu lượng. |
| **Nhóm 2 — Ứng viên Lọc nhanh Tầng 1** | Isolation Forest (`IF`), Local Outlier Factor (`LOF`), Deep Bottleneck Autoencoder (`AE` - GPU) | Học không giám sát trên giao dịch hợp lệ (`y = 0`) để đo tốc độ sàng lọc (`ms/req`) và khả năng giữ độ phủ (`Tier-1 Recall`). |
| **Nhóm 3 — Học sâu 1 tầng** | Deep MLP Neural Net, **`TabNet`** (`entmax` Sparse Attention) | Đánh giá sức mạnh biểu diễn độc lập của mạng học sâu truyền thẳng và mạng học sâu chú ý bảng hiện đại khi chạy trên 100% lưu lượng. |
| **Nhóm 4 — Kiến trúc Học sâu Kết hợp 2 Tầng** | **`IF + TabNet`**, **`AE + TabNet` (Full-GPU)**, `IF + XGBoost` *(tham chiếu cây)* | Kiểm chứng hiệu quả kết hợp 2 tầng về cân bằng **Độ chính xác (`F1`, `PR-AUC`, `FPR`) – Độ trễ thực tế (`ms/req`) – Tính giải thích**. |

---

## 6. Kết quả thực nghiệm trên Kaggle Nvidia Tesla T4 GPU

> Báo cáo chi tiết toàn bộ 45 kịch bản thực nghiệm xem tại [results/benchmark/BENCHMARK_REPORT.md](file:///Users/thaonguyen/Desktop/SIU-payment-anomaly-detector/results/benchmark/BENCHMARK_REPORT.md) và file số liệu gốc [results/benchmark/all_benchmarks_combined.csv](file:///Users/thaonguyen/Desktop/SIU-payment-anomaly-detector/results/benchmark/all_benchmarks_combined.csv).

### 6.1. Kết quả trên Bộ dữ liệu chính IEEE-CIS (`177.162` giao dịch Test, `6.125` bất thường, Zero-Leakage)

| Mô hình / Cấu hình | Accuracy | Precision | Recall | **F1-Score** | AUC-ROC | **PR-AUC** | **FPR** | **Latency (ms/req)** | % Lọc T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01. Rule-Based (Nhóm 1 - Baseline)** | 0,2895 | 0,0398 | 0,8464 | 0,0761 | 0,5579 | 0,0390 | 0,7305 | 0,000003 | 0,0% |
| **02. Logistic Regression (Nhóm 1)** | 0,9628 | 0,4537 | 0,3719 | 0,4088 | 0,8512 | 0,4037 | 0,0160 | 0,000404 | 0,0% |
| **03. Decision Tree (Nhóm 1)** | 0,9662 | 0,5158 | 0,3528 | 0,4190 | 0,7985 | 0,3554 | 0,0119 | 0,000148 | 0,0% |
| **04. Random Forest (Nhóm 1)** | 0,9698 | 0,5888 | 0,4173 | 0,4884 | 0,8873 | 0,4868 | 0,0104 | 0,008303 | 0,0% |
| **05. XGBoost (Nhóm 1 - GPU)** | 0,9712 | 0,6186 | 0,4346 | 0,5105 | 0,9070 | 0,5193 | 0,0096 | 0,001512 | 0,0% |
| **06. LightGBM (Nhóm 1)** | 0,9664 | 0,5172 | 0,4036 | 0,4534 | 0,8773 | 0,4447 | 0,0135 | 0,000805 | 0,0% |
| **07. CatBoost (Nhóm 1 - GPU)** | 0,9679 | 0,5425 | 0,4616 | 0,4988 | 0,8987 | 0,5061 | 0,0139 | 0,001563 | 0,0% |
| **08. Isolation Forest (Nhóm 2 - T1 CPU)** | 0,9019 | 0,0986 | 0,2256 | 0,1373 | 0,6294 | 0,0743 | 0,0738 | 0,005689 | 0,0% |
| **09. Local Outlier Factor (Nhóm 2 - T1)** | 0,9621 | 0,0229 | 0,0023 | 0,0042 | 0,6464 | 0,0794 | 0,0035 | 0,161816 | 0,0% |
| **10. Deep Autoencoder (Nhóm 2 - T1 GPU)** | 0,9406 | 0,2109 | 0,2620 | **0,2337** | **0,7466** | **0,1472** | 0,0351 | **0,000249** | 0,0% |
| **11. Deep MLP (Nhóm 3 - 1 tầng GPU)** | 0,9659 | 0,5089 | 0,4160 | 0,4578 | 0,8741 | 0,4538 | 0,0144 | 0,000212 | 0,0% |
| **12. TabNet Attentive DL (Nhóm 3 - 1 tầng)** | 0,9685 | 0,5632 | 0,3964 | **0,4653** | **0,8654** | **0,4519** | 0,0110 | 0,010045 | 0,0% |
| **13. Kiến trúc 2 Tầng: `IF + TabNet`** | **0,9697** | **0,5995** | 0,3734 | **0,4602** | 0,7872 | 0,4296 | **0,0089** | 0,011953 | 26,2% |
| **14. Kiến trúc 2 Tầng: `AE + TabNet` (Full-GPU)** | **0,9690** | **0,5799** | 0,3762 | **0,4563** | 0,7943 | 0,4232 | **0,0098** | **0,003906** | **61,0%** |
| **15. Kiến trúc 2 Tầng: `IF + XGBoost` (Tham chiếu)** | 0,9679 | 0,5405 | **0,4699** | **0,5027** | 0,8136 | 0,4878 | 0,0143 | 0,006949 | 26,2% |

### 6.2. Kiểm chứng Mở rộng Đa Bộ dữ liệu (NeurIPS 2022 BAF & ULB Credit Card)

| Bộ dữ liệu Kiểm chứng | `TabNet` 1 Tầng (Chạy 100% lưu lượng) | Kiến trúc Học sâu 2 Tầng Đề xuất (`AE/IF + TabNet`) | Cải thiện Đạt được |
| :--- | :--- | :--- | :--- |
| **NeurIPS 2022 BAF** *(300.000 mẫu Test, Concept Drift theo tháng)* | `1-Tier TabNet`: F1 = `0,2131`, Recall = `16,99%`, Latency = `0,0077 ms`<br>*(Deep MLP: F1 = `0,2174`; LightGBM: F1 = `0,1694`)* | **`AE + TabNet`**: F1 = **`0,2323`** *(Top 1 DL)*, Recall = **`25,95%`**, Latency = **`0,0066 ms`**<br>**`IF + TabNet`**: F1 = **`0,2238`** | **Tăng `+1,92%` F1-Score** (vượt toàn bộ mạng Học sâu 1 tầng và LightGBM), tăng `+8,96%` Recall và **giảm `14,2%` độ trễ**. |
| **ULB Credit Card** *(85.443 mẫu Test, 0,126% Fraud)* | `1-Tier TabNet`: F1 = `0,6919`, Precision = `70,87%`, FPR = `0,035%`, Latency = `0,0075 ms` | **`AE + TabNet`**: F1 = **`0,7220`**, Precision = **`76,29%`**, FPR = **`0,027%`**, Latency = **`0,0031 ms`** *(lọc 68,7%, Recall T1 = 94,4%)*<br>**`IF + TabNet`**: F1 = **`0,7053`** *(lọc 68,2%, Recall T1 = 97,2%)* | **Tăng `+3,01%` F1-Score**, giảm `23,3%` cảnh báo giả và **rút ngắn `59,1%` thời gian suy luận** (nhanh gấp **2,45×**). |

### 6.3. Những Phát hiện Khoa học Cốt lõi

* **Phát hiện nút thắt CPU–GPU ở Tầng 1 (`AE` so với `IF`):** Trên hạ tầng GPU, `Isolation Forest` chạy trên CPU tốn `~0,0057 ms/yêu cầu`, trong khi **`Deep Bottleneck Autoencoder (AE)` trên GPU chỉ tốn `0,00014 – 0,00025 ms/yêu cầu` (nhanh hơn 22,8 đến 39,7 lần)**, đồng thời nâng gấp đôi `PR-AUC` độc lập trên IEEE-CIS (`0,1472` so với `0,0743` của `IF`).
* **Tăng tốc suy luận `TabNet` ~60% & Giảm 82 lần cảnh báo giả:** Nhờ `AE` lọc bỏ sớm **61,04%** giao dịch hợp lệ trên IEEE-CIS (**68,71%** trên ULB), kiến trúc `AE + TabNet` rút ngắn **61,1%** độ trễ so với chạy `TabNet` 1 tầng (`0,0039 ms` so với `0,0100 ms/yêu cầu`). Cấu hình `IF + TabNet` đạt **FPR thấp nhất toàn bảng (`0,89%`)** — giảm **82 lần** tỷ lệ cảnh báo giả so với Rule-Based (`73,05%`) và nâng F1-Score gấp **6,05 lần**.
* **Giải thích Nội tại & Kiểm chứng Đặc trưng Nhân quả qua `TabNet Attention Masks`:** Phân tích mặt nạ chú ý thưa `entmax` xác nhận các đặc trưng cửa sổ trượt nhân quả do đề tài thiết kế nằm ngay trong nhóm đặc trưng quan trọng nhất mô hình: **`uid_tx_count` (Top 6 — 6,50%)** và **`tx_time_diff` (Top 7 — 6,16%)** trên IEEE-CIS; **`tx_time_diff` (Top 1 — 17,84%)** và **`device_os` (Top 2 — 13,80%)** trên NeurIPS 2022 BAF; **`rolling_tx_freq` (Top 2 — 14,05%)** trên ULB Credit Card.

---

## 7. Hướng xử lý sau phát hiện & Hỗ trợ tuân thủ STR

Sau khi mô hình `TabNet` trả ra **Nhãn 1 (Bất thường)** kèm trọng số `Attention Masks`, tầng Backend (**FastAPI**) quét đối chiếu 4 nhóm đặc trưng đầu vào để gắn nhãn phụ và đề xuất hành động:

| Nhãn phụ (Sub-tag) | Căn cứ đặc trưng kích hoạt | Hành động đề xuất & Tuân thủ |
| :--- | :--- | :--- |
| **Tag 1 — Lạm dụng Bot (Tần suất)** | `uid_tx_count`, `uid_velocity_3tx` tăng vọt; `tx_time_diff` cực ngắn | Giới hạn tốc độ yêu cầu (Rate Limiting) + Yêu cầu xác thực bổ sung (OTP). |
| **Tag 2 — Chiếm đoạt TK (ATO)** | `uid_device_changed = 1`, `uid_cum_device_switches` cao, trình duyệt/IP/Proxy lạ | Vô hiệu hóa phiên xác thực + Tạm giữ giao dịch + Cảnh báo nhóm Bảo mật. |
| **Tag 3 — Dòng tiền đáng ngờ (AML)** | `amt_ratio_mean`, `amt_change_ratio` và `uid_amt_std` đột biến | Tạm khóa chiều ghi nợ + Chuyển hồ sơ cho nhóm Tuân thủ lập **Báo cáo giao dịch đáng ngờ (STR)** theo Luật PCRT 14/2022/QH15. |

---

## 8. Cấu trúc thư mục

```text
payment-anomaly-detector/
│
├── data/                               # Dữ liệu IEEE-CIS Fraud Detection
│   ├── raw/                            # train_transaction.csv, train_identity.csv (.gitignore)
│   └── processed/                      # Dữ liệu đã tối ưu bộ nhớ & trích xuất đặc trưng UID (.gitignore)
│
├── kaggle_benchmark/                   # Pipeline thực nghiệm tự động đa bộ dữ liệu trên Kaggle GPU
│   ├── data_loader.py                  # Tiền xử lý & trích xuất đặc trưng nhân quả Zero-Leakage (3 datasets)
│   ├── benchmark_engine.py             # Huấn luyện & đo độ trễ thực 15 mô hình (4 nhóm: ML, IF/AE, MLP/TabNet)
│   ├── build_kernels.py                # Đóng gói tự động Kaggle GPU Notebook Kernels
│   └── kernels/                        # Cấu hình đẩy trực tiếp qua `kaggle kernels push`
│
├── results/
│   └── benchmark/                      # Kết quả thực nghiệm tải về từ Kaggle Tesla T4 GPU
│       ├── BENCHMARK_REPORT.md         # Báo cáo phân tích học thuật 45 kịch bản (3 datasets × 15 models)
│       ├── all_benchmarks_combined.csv # Bảng số liệu tổng hợp toàn bộ thực nghiệm
│       ├── ieee_cis/                   # Kết quả & TabNet Attention Masks trên IEEE-CIS
│       ├── neurips_baf/                # Kết quả & TabNet Attention Masks trên NeurIPS 2022 BAF
│       └── ulb_creditcard/             # Kết quả & TabNet Attention Masks trên ULB Credit Card
│
├── notebooks/                          # Kaggle Notebooks minh họa từng giai đoạn
│   ├── 01_eda_and_memory_opt.ipynb     # Khám phá dữ liệu & tối ưu hóa RAM (~70%)
│   ├── 02_feature_engineering.ipynb    # Tái tạo UID & trích xuất đặc trưng nhân quả Sliding Window
│   ├── 03_train_tier1_filter.ipynb     # Huấn luyện và hiệu chỉnh ngưỡng Tầng 1 (Autoencoder & Isolation Forest)
│   └── 04_train_tier2_tabnet.ipynb     # Huấn luyện TabNet Attentive DL & Đánh giá đối sánh 15 mô hình
│
├── ml/                                 # Học máy, Học sâu & Trọng số triển khai
│   ├── features.py                     # Pipeline trích xuất đặc trưng UID & cửa sổ thời gian nhân quả
│   ├── autoencoder_model.py            # Bộ lọc nhanh học sâu Tầng 1 (Bottleneck Autoencoder)
│   ├── isolation_forest.py             # Bộ lọc nhanh đối sánh Tầng 1 (Isolation Forest)
│   ├── tabnet_model.py                 # Mô hình học sâu chú ý bảng Tầng 2 (TabNet + Attention Masks)
│   └── saved_models/                   # Trọng số mô hình xuất từ Kaggle GPU (.gitignore)
│       ├── ae_tier1.pt
│       ├── if_tier1.pkl
│       ├── tabnet_tier2.zip
│       ├── xgb_single.pkl
│       └── experiment_results_final.csv
│
├── backend/                            # FastAPI Backend
│   ├── main.py                         # Điểm khởi chạy dịch vụ REST API
│   ├── routers/
│   │   ├── predict.py                  # API dự đoán 2 tầng (AE/IF + TabNet) & đo thời gian suy luận
│   │   └── logs.py                     # API truy vấn lịch sử giao dịch & cảnh báo
│   ├── services/
│   │   ├── model_service.py            # Nạp và vận hành pipeline suy luận 2 tầng kèm Attention Masks
│   │   └── tag_rules.py                # Logic rule-based gắn 3 Sub-tags (Bot, ATO, STR)
│   └── requirements.txt
│
├── frontend/                           # React + D3.js Dashboard
│   ├── src/
│   │   ├── components/
│   │   │   ├── Dashboard.jsx           # Trang giám sát chính
│   │   │   ├── AnomalyChart.jsx        # Biểu đồ trực quan hóa D3.js
│   │   │   ├── LogTable.jsx            # Bảng tra cứu giao dịch & thiết bị
│   │   │   └── AlertPanel.jsx          # Chi tiết cảnh báo, Sub-tags & gợi ý lập báo cáo STR
│   │   └── App.jsx
│   └── package.json
│
├── docs/                               # Tài liệu nghiên cứu
│   ├── architecture.png                # Sơ đồ kiến trúc hệ thống
│   └── thesis/                         # Đề cương & Bản thảo luận văn / bài báo khoa học
│
├── docker-compose.yml                  # Đóng gói toàn hệ thống
├── .gitignore
└── README.md
```

---

## 9. Công nghệ sử dụng

| Tầng | Công nghệ |
| :--- | :--- |
| **Dữ liệu thực nghiệm** | IEEE-CIS Fraud Detection (chính — 590.540 GD), NeurIPS 2022 BAF (1.000.000), ULB Credit Card (284.807) |
| **Hạ tầng huấn luyện & MLOps** | Kaggle Nvidia Tesla T4 GPU + `kaggle` CLI Automated Benchmark |
| **Tiền xử lý Chống rò rỉ** | Python, Pandas, NumPy, Scikit-learn (`OrdinalEncoder`, `SimpleImputer`, `RobustScaler`) |
| **Mô hình Tầng 1 (Lọc nhanh)** | PyTorch (`Deep Bottleneck Autoencoder` trên GPU), Scikit-learn (`Isolation Forest`, `LOF`) |
| **Mô hình Tầng 2 (Học sâu)** | `pytorch-tabnet` (**`TabNet`** — Attentive Interpretable Tabular DL + `entmax` Attention Masks) |
| **Mô hình đối sánh (Nhóm 1 & 3)** | XGBoost (GPU), CatBoost (GPU), LightGBM, Random Forest, Decision Tree, Logistic Regression, Deep MLP |
| **API Backend & Tagging** | FastAPI (tích hợp lớp logic rule-based gắn 3 Sub-tags tuân thủ STR) |
| **Giao diện trực quan hóa** | React + D3.js |
| **Đóng gói & Triển khai** | Docker Compose + DigitalOcean |

---

## 10. Đóng góp chính

1. **Khoa học:**
   * Phát hiện nút thắt cổ chai độ trễ CPU–GPU của `Isolation Forest` khi ghép với mạng học sâu và đề xuất cơ chế ***Validation-Calibrated Pareto Gating*** sử dụng **GPU Bottleneck Autoencoder** (tăng tốc tầng lọc **23–40 lần**, lọc bỏ sớm **61%–69%** lưu lượng hợp lệ và rút ngắn **~60%** thời gian suy luận của `TabNet`).
   * Hợp nhất điểm bất thường không giám sát ở Tầng 1 với mạng học sâu chú ý bảng **`TabNet`** ở Tầng 2 kết hợp kỹ thuật trích xuất đặc trưng cửa sổ trượt nhân quả không rò rỉ (*Causal Leak-Free UID Window*), được kiểm chứng nhất quán trên **45 kịch bản thực nghiệm (1,88 triệu giao dịch)** và chứng minh cả hai biến thể 2 tầng (`AE + TabNet`, `IF + TabNet`) đều vượt `F1-Score` của `TabNet` 1 tầng trên các tập kiểm chứng *Concept Drift* và mất cân bằng cao.
2. **Kỹ thuật:** Xây dựng pipeline thực nghiệm tự động hóa hoàn toàn từ local lên Kaggle GPU qua CLI, đảm bảo chống rò rỉ dữ liệu thời gian tuyệt đối (*Zero-Leakage Temporal Split*), xuất trực tiếp trọng số triển khai dịch vụ FastAPI và bảng điều khiển React + D3.js đóng gói bằng Docker Compose.
3. **Thực tiễn:** Khai thác trực tiếp mặt nạ chú ý đặc trưng nội tại của **`TabNet` (`entmax` Attention Masks)** kết hợp 3 nhãn phụ pháp lý (*Bot*, *Account Takeover*, *Dòng tiền đáng ngờ*) mà không tốn chi phí tính SHAP hậu kiểm, hỗ trợ cán bộ tuân thủ rút ngắn thời gian thẩm định và lập **Báo cáo giao dịch đáng ngờ (STR)** theo Luật Phòng, chống rửa tiền số 14/2022/QH15.

---

## 11. Kế hoạch thực hiện (6 tháng: 10/2026 – 03/2027)

| Tháng | Nội dung công việc |
| :---: | :--- |
| **1 (10/2026)** | Nghiên cứu cơ sở lý thuyết (Bottleneck Autoencoder, Isolation Forest, TabNet Attentive DL, GBDT) và nghiệp vụ STR theo Luật Phòng, chống rửa tiền 2022 |
| **2 (11/2026)** | Thiết kế giao thức chống rò rỉ thời gian (*Temporal Split*), tái tạo `UID = card1 + addr1` và trích xuất đặc trưng hành vi nhân quả trên IEEE-CIS & các bộ dữ liệu kiểm chứng |
| **3 (12/2026)** | Xây dựng `kaggle_benchmark/`, huấn luyện & đối sánh tự động 45 cấu hình (3 bộ dữ liệu × 15 mô hình) trên Kaggle Tesla T4 GPU, trích xuất `TabNet Attention Masks` |
| **4 (01/2027)** | Xây dựng dịch vụ FastAPI (tích hợp suy luận `AE/IF + TabNet` & logic 3 Sub-tags), bảng điều khiển React + D3.js và đóng gói Docker Compose trên DigitalOcean |
| **5 (02/2027)** | Tổng hợp phân tích học thuật đa bộ dữ liệu, hoàn thiện bài báo khoa học và bản thảo luận văn |
| **6 (03/2027)** | Hoàn thiện cuốn luận văn, kiểm thử hệ thống demo toàn trình và bảo vệ trước Hội đồng |

---

* **Học viên thực hiện:** Nguyễn Huỳnh Thanh Triết (MSHV: 8480101250013)
* **Giảng viên hướng dẫn:** TS. Huỳnh Đệ Thủ — TS. Phạm Công Thành
* **Chương trình:** Thạc sĩ Khoa học Máy tính (Khóa 2025–2027) — Trường Đại học Tư thục Quốc tế Sài Gòn (SIU)
