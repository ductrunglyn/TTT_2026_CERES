# CERES — định nghĩa bài toán trên Data_v2

Cập nhật 2026-10-28. Tài liệu này thay toàn bộ spec CERES v3/v4 cũ. Mọi số liệu dưới đây đo trên **khối A
(2023–2024, phần train/val)** của `ThayToan/Data_v2`, trừ vài thống kê mô tả của khối B ghi rõ "(B)" (số sự kiện, PDR
trung bình — đo khi đọc dữ liệu lần đầu, không dùng để chọn mô hình). Khối B (2025) là tập test.

Code và tài liệu cũ (v3, v4 legacy/final/ff, audit dữ liệu cũ) đã được dọn khỏi repo, lưu trữ một bản nén duy nhất ở
`ThayToan/_archive/CERES_v4_va_audit_du_lieu_cu_20261028.tar.gz` để tra cứu khi cần chuyển lại một đoạn code.

---

## 1. Bài toán trong một câu

Từ chuỗi thời gian của 40 nút cảm biến (chỉ số mạng + môi trường, bước 5 phút), **nhận diện** nút nào đang bất thường
và vì sao, gom thành các đợt bất thường, và **dự báo** mỗi đợt đang diễn ra còn kéo dài bao lâu.

## 2. Đầu ra của mô hình (3 đầu ra)

| # | Đầu ra | Mức | Loại | Học hay suy ra |
|---|---|---|---|---|
| 1 | **Trạng thái nút** — xác suất 6 lớp {bình thường, CB, INT, LD, NF, BD} | nút × bước | nhận diện | head học |
| 2 | **Đợt bất thường** — (nút, nguyên nhân, bắt đầu, kết thúc) | nút × đợt | nhận diện | suy ra từ (1), không học |
| 3 | **Thời gian còn lại** của đợt đang diễn ra — đường cong S(h) = P(còn bất thường sau h bước) | nút × bước bất thường | dự báo | head học |

CB = congestion_burst, INT = interference, LD = link_degradation, NF = node_failure, BD = battery_drain.

### 2.1 Đầu ra 1 — trạng thái nút

- **Nhãn:** `anomaly_label` của `routing_timeseries` (mang CB/INT/LD/NF), ghi đè bằng `battery_drain` từ `energy`.
  Đã kiểm: nhãn routing và traffic khớp 100 % trên các lớp chung (traffic không mang INT/LD); BD chỉ xuất hiện khi
  routing ghi `normal` ⇒ **mỗi nút–bước đúng một nhãn**, bài toán là phân lớp đơn nhãn 6 lớp (không phải đa nhãn).
- **Mặt nạ:** bỏ khỏi loss và metric các nút–bước `not_applicable` (`label_suppression_reason = battery_off`,
  nút đã cạn pin; khối A: 38 đợt ở 3 nút, 16.582 dòng).
- **Tỉ lệ lớp (khối A):** CB 8,27 % · BD 8,20 % · INT 2,15 % · NF 1,22 % · LD 0,97 % · bình thường ≈ 79 %.
- **Metric:** macro-F1 6 lớp; PR-AUC từng lớp; PR-AUC nhị phân bình thường/bất thường (để so với các phương pháp
  phát hiện bất thường không giám sát).

### 2.2 Đầu ra 2 — đợt bất thường

- **Định nghĩa GT:** một đợt = đoạn liền mạch của cùng một `primary_scenario_event_id` trên một nút. Đã kiểm: mỗi
  cặp (sự kiện, nút) đúng **một** đoạn liền (100 %). Thời lượng 3–72 bước, trung vị 24, như nhau giữa các nguyên nhân
  (BD có một ngoại lệ 1.229 bước).
- **Vì sao theo nút mà không theo sự kiện toàn mạng:** trong một sự kiện các nút bắt đầu lệch pha nhau (chỉ 9,6 % sự
  kiện có mọi nút cùng bắt đầu–kết thúc); một "sự kiện" BD trải nhiều tháng qua các nút. Đơn vị nút–đợt nhất quán cho
  cả 5 nguyên nhân. Sự kiện toàn mạng vẫn dựng lại được bằng cách gộp các nút–đợt cùng nguyên nhân chồng nhau theo thời
  gian — chỉ dùng để báo cáo, không phải đầu ra chính.
- **Cách suy ra từ đầu ra 1:** argmax theo bước → đoạn liền cùng nhãn → nối khe ngắn → bỏ đoạn quá ngắn (2 tham số
  mỗi nguyên nhân, chọn trên val). Thời điểm kết thúc của đợt đang mở lấy từ đầu ra 3.
- **Metric:** F1 mức đợt với ngưỡng IoU ≥ 0,5 (giống temporal action localization), sai số bắt đầu/kết thúc (bước),
  độ trễ phát hiện.

### 2.3 Đầu ra 3 — thời gian còn lại

- **Nhãn:** với mỗi nút–bước t thuộc một đợt kết thúc ở t_end: T_rem = t_end − t + 1. Bị kiểm duyệt (censored) khi đợt
  chưa kết thúc ở cuối khối. Rời rạc hoá theo K bin trên 1…72 cộng một bin "> 72".
- **Vì sao dự báo được:** độ nặng quan sát ở 4 bước đầu tương quan với thời lượng đợt (Spearman, khối A):
  CB −0,73 với `generated_packets`, LD +0,43 với `rssi_dbm`, NF +0,40 với `energy_idle_j`, INT +0,35 với `pdr`.
  Riêng BD gần như không (|ρ| ≤ 0,03 với đặc trưng, 0,23 với số nút) ⇒ với BD kỳ vọng chỉ ngang Kaplan–Meier.
- **Khởi phát (dự báo trước khi sự cố xảy ra) bị loại khỏi bài toán:** sự cố được bơm theo lịch soạn sẵn, không sinh
  từ trạng thái mạng ⇒ không có tín hiệu báo trước (lượt chạy cũ N₁ ≈ 0 xác nhận).
- **Metric:** C-index phụ thuộc thời gian, Integrated Brier Score, MAE của trung vị thời gian còn lại; đánh giá
  (a) trên bước bất thường thật (tách khỏi lỗi phát hiện) và (b) đầu–cuối trên đợt mà đầu ra 2 phát hiện được.
- **Sàn so sánh:** Kaplan–Meier theo nguyên nhân + tuổi đợt (không nhìn đặc trưng).

## 3. Đầu vào

Lưới: 40 nút cảm biến (+ sink làm nút gốc đồ thị), bước 5 phút. Khối A: interval 4812–116659 (111.848 bước); khối B:
193452–292956 (99.505 bước). Hai khối là hai lượt mô phỏng độc lập, không nối qua khoảng trống.

### 3.1 Cột dùng làm đặc trưng

| Bảng | Cột |
|---|---|
| routing_timeseries | route_valid, sink_reachable_flag, hop_count_to_sink, parent_change_flag, rank; `parent_id` dùng để dựng đồ thị |
| link_quality (liên kết lên nút cha — 99,96 % số dòng) | metric_observed, tx_attempts, successful_deliveries, rssi_dbm, snr_db, pdr, packet_loss_rate, etx, retransmission_count, one_hop_delay_ms, degradation_flag |
| traffic_congestion | generated/forwarded/tx_attempted/received/dropped packets, successful_transmissions, dropped_transmissions, avg/max_queue_length, mac_tx_drop_count, mac_retry_count, csma_backoff_count, offered_load_bps, throughput_bps, source_generated/transmitted_packets, delivered/network_dropped/dropped_source_samples, mean_sample_age_at_delivery_s |
| energy | residual_energy_j, soc, energy_tx/rx/idle/sleep/harvested_j, radio_tx/rx_airtime_s, radio_awake_s, radio_sleep_s, low_energy_flag |
| environment_data | air_temperature, air_humidity, soil_temperature, soil_humidity, ph, ec, light, missing_flag, gap_flag |
| node_metadata (tĩnh) | x_m, y_m, zone_id |

### 3.2 Cột bị loại và lý do

| Cột | Lý do |
|---|---|
| is_anomaly, anomaly_type, anomaly_label, primary_scenario_event_id, scheduled_* , label_applicable_flag, label_suppression_reason | nhãn / mã sự kiện |
| energy_anomaly_extra_j, radio_stuck_on_flag | bài báo DIB cấm dùng (chỉ báo can thiệp trực tiếp); extra_j tách BD với AUC 1,000 |
| operational_state, operational_start/end, scenario_disabled, battery_depleted_start/end, soc_start, node_alive_* | trạng thái vòng đời do bộ mô phỏng ghi; lộ NF (AUC 0,68) và cạn pin (AUC 1,000) |
| routing_zone_id, zone_root_id, zone_depth, zone_role | rỗng khi nút cạn pin (AUC 0,999 với not_applicable) và gần như định danh nút |
| battery_capacity_j, energy_extra_is_idle_subset, ending_queue_length, buffer_dropped_samples, expired_samples, buffered_samples_end | hằng số |
| cột nhãn môi trường (is_anomaly, anomaly_label, primary_env_event_id, cờ ngưỡng…), provenance, temporal_support | nhãn bất thường môi trường / nguồn gốc dữ liệu — không thuộc bài toán |
| routing_events, sink | routing_events suy ra từ routing_timeseries (trùng thông tin) |

Sau khi loại, không cột nào còn tách một nguyên nhân với AUC đơn biến > 0,84 (CB 0,83 · BD 0,79 · LD 0,72 · NF 0,72
· **INT 0,56** — INT là lớp khó nhất).

### 3.3 Đồ thị

- **Tĩnh:** khoảng cách giữa các nút (từ x_m, y_m), giới hạn ứng viên cha 25 m như bộ mô phỏng.
- **Động:** cây định tuyến tại mỗi bước từ `parent_id` — thông tin riêng của dữ liệu này mà các mô hình đồ thị chuẩn
  (GWNet, MTGNN, STGCN) không dùng.

## 4. Chia tập

Code: `data/dataset.py::split_codes`, `train_cl.py::apply_cl_split`; tham số ở `configs/config.py`
(`N_SPLIT_BLOCKS = 15`, `VAL_BLOCKS = (3, 8, 13)`, `PURGE = 168`, `B_ADAPT_FRAC = 0.2`).

### 4.1 Bảng chia

Một bước = 5 phút; mỗi bước có 40 nút ⇒ số nút–bước = số bước × 40. "Số đợt" = đợt bất thường (nút, sự kiện) bắt đầu
trong phần đó.

| Phần | Khối | Thời gian | Số bước | Tỉ lệ trong khối | Số ngày | Nút–bước | Số đợt | Dùng để |
|---|---|---|---|---|---|---|---|---|
| Train | A | 17/3/2023 → 9/4/2024, trừ 3 đoạn val và vùng đệm | 88.470 | 79,1 % | 307 | 3.538.800 | 27.236 | học trọng số |
| Val | A | 3/6–29/6/2023 · 10/10–5/11/2023 · 17/2–14/3/2024 | 22.370 | 20,0 % | 78 | 894.800 | 6.724 | chọn epoch (lưu trọng số tốt nhất), chỉnh bộ giải mã đợt và ngưỡng |
| Đệm (purge) | A | 6 đoạn × 168 bước, ngay trước và sau mỗi đoạn val | 1.008 | 0,9 % | 3,5 | — | — | bỏ: không học, không chấm |
| Adapt | B | 31/12/2024 → 10/3/2025 | 19.901 | 20,0 % | 69 | 796.040 | 5.955 | **chỉ** thí nghiệm continual learning |
| Đệm (purge) | B | 168 bước giữa adapt và test | 168 | 0,2 % | 0,6 | — | — | bỏ |
| Test | B | 11/3/2025 → 12/12/2025 | 79.436 | 79,8 % | 276 | 3.177.440 | 24.253 | đánh giá cuối, **chung cho mọi mô hình và mọi thí nghiệm** |

Bên trong adapt, thí nghiệm continual learning chia tiếp theo thời gian: 16.915 bước đầu (≈ 59 ngày, 85 %) để học,
168 bước đệm, 2.818 bước cuối (≈ 10 ngày) làm **val thích nghi** để dừng sớm. Test không đổi.

### 4.2 Vì sao chia như vậy

**Chia theo thời gian, không xáo trộn.** Các bước liền nhau gần như giống nhau và một đợt bất thường kéo dài 3–72
bước. Nếu rút ngẫu nhiên từng bước vào train / val, cùng một đợt sẽ nằm ở cả hai phía và val bị thổi phồng. Vì vậy mọi
phần đều là các đoạn thời gian liền.

**Khối A làm train / val, khối B làm test.** Data_v2 gồm hai phiên mô phỏng chạy độc lập: khối A (2023–2024) với lớp
vật lý (PHY) LR-WPAN đã vá và khối B (2025) với PHY gốc. Dùng trọn khối B cho test (trừ phần adapt) nghĩa là test vừa
nằm sau train về thời gian, vừa khác phiên, vừa khác PHY ⇒ kết quả test đo luôn khả năng chịu lệch miền, đúng với tình
huống triển khai: học trên dữ liệu cũ, chạy trên mạng đang hoạt động.

**Val A — vì sao là 3 đoạn và vì sao đúng 3 đoạn này.**

- Khối A được chia thành 15 đoạn liền dài bằng nhau (≈ 7.457 bước ≈ 26 ngày mỗi đoạn); lấy đoạn số 3, 8 và 13
  (đánh số từ 0) làm val. Khoảng cách giữa chúng đều nhau (cứ 5 đoạn lấy 1) ⇒ val rải đều trên cả năm, gặp ba mùa
  khác nhau: đầu hè (tháng 6/2023), thu (10–11/2023), cuối đông (2–3/2024). Môi trường (nhiệt, ẩm, ánh sáng, mức
  thu năng lượng) đổi theo mùa và kéo theo các đợt cạn pin, nên một val chỉ nằm trong một mùa sẽ chọn ra mô hình
  thiên về mùa đó.
- 3 / 15 = 20 % khối A: đủ lớn để có ≈ 6.700 đợt bất thường cho việc chọn epoch và chỉnh bộ giải mã đợt theo từng
  nguyên nhân, mà vẫn để lại ≈ 80 % cho train.
- Không lấy đoạn đầu (0) hay đoạn cuối (14): mỗi đoạn val đều có train ở cả hai phía, nên val không trùng với giai
  đoạn khởi động mạng ở đầu phiên mô phỏng và cũng không bị lệch hẳn về cuối năm.
- Ba đoạn được cố định trước khi huấn luyện mô hình nào và dùng chung cho mọi mô hình.

**Adapt B — vì sao là 20 % đầu khối B.**

- Trong thực tế, sau khi mạng đổi phần mềm lớp vật lý, thứ duy nhất có thể dùng để thích nghi là dữ liệu **đầu tiên**
  thu được sau thay đổi. Lấy 20 % **đầu** khối B mô phỏng đúng điều đó, và test (80 % sau) nằm hoàn toàn trong tương
  lai của dữ liệu thích nghi — không mô hình nào được nhìn trước bất kỳ bước test nào.
- 20 % khối B (69 ngày, ≈ 6.000 đợt) có cùng cỡ với val A (20 % khối A): đủ cho vài epoch thích nghi có dừng sớm,
  nhưng nhỏ so với 307 ngày train ⇒ đúng bối cảnh "ít dữ liệu mới" của continual learning.
- 80 % còn lại (276 ngày, 11/3–12/12/2025) phủ xuân, hè, thu và đầu đông, nên test không bị dồn vào một mùa.
- Adapt **không** dùng cho kết quả chính: mọi mô hình ở bảng chính chỉ học trên train A. Adapt chỉ xuất hiện ở thí
  nghiệm continual learning, và mọi kết quả (kể cả continual learning) chấm trên cùng một test.
- Hạn chế cần ghi: adapt rơi vào mùa đông (31/12–10/3), nên dữ liệu thích nghi không chứa các tình huống mùa hè.

**Vùng đệm 168 bước.** 168 = 96 (độ dài đầu vào tối đa của mọi mô hình) + 72 (đợt bất thường dài nhất). Với vùng đệm
này: (i) không cửa sổ đầu vào nào của train chứa bước của val (hay của adapt chứa bước của test); (ii) không đợt bất
thường nào nằm vắt qua ranh giới giữa hai phần. Độ dài đệm cố định, không phụ thuộc mô hình, để mọi mô hình dùng
đúng một cách chia.

### 4.3 Quy trình đánh giá (mọi mô hình)

1. Học trọng số trên train A.
2. Sau mỗi epoch chấm loss trên val A; lưu trọng số của epoch có loss val nhỏ nhất (dừng sớm sau 8 epoch không cải
   thiện). Tham số bộ giải mã đợt (nối khe, độ dài tối thiểu, theo từng nguyên nhân) và ngưỡng điểm chọn trên val A.
3. Nạp trọng số đã lưu, chấm trên test. Các cấu hình chống quá khớp của CERES (`REG_GRID`) được chấm test đủ cả lưới
   và cấu hình có kết quả tốt nhất (r1_wd) là CERES chính — xem `results/SUMMARY_CERES_r1.md` §8.
4. Continual learning: xuất phát từ trọng số CERES chính, học thêm trên phần học của adapt; dừng sớm theo loss val
   thích nghi; chấm trên cùng test (độ dẻo) và chấm lại val A (mức quên).

### 4.4 Cách tính ± độ lệch chuẩn

Test được chia thành 10 đoạn liền nhau (≈ 7.944 bước ≈ 27,6 ngày mỗi đoạn). Mỗi chỉ số được tính riêng trên từng
đoạn; bảng báo trung bình ± độ lệch chuẩn (ddof = 1) qua 10 đoạn. Khi so hai mô hình, ngoài trung bình ± độ lệch
chuẩn còn báo hiệu theo cặp trên cùng từng đoạn và số đoạn mô hình đề xuất tốt hơn. Seed cố định 42 cho mọi lượt
huấn luyện, nên độ lệch chuẩn phản ánh biến động theo thời gian của test (mùa, lịch sự kiện), **không** phản ánh độ
ngẫu nhiên khi huấn luyện.

## 5. Kiến trúc đề xuất — một mạng, hai head, huấn luyện đầu–cuối

Chi tiết (đã duyệt nền Graph WaveNet ngày 2026-10-28, đã code): [KIEN_TRUC.md](KIEN_TRUC.md). Tóm tắt:

```text
X_net (40 nút × W bước × ~50 đặc trưng) ─► mã hoá thời gian từng nút (TCN giãn nở, nhân quả)
X_env (40 nút × W bước × 9)            ─► ghép vào qua FiLM có cổng (cổng khởi tạo 0)
                                         ─► khối không gian: đồ thị tĩnh + cây định tuyến động + đồ thị tự học
                                         ─► h(nút, bước)
                                              ├─► Head trạng thái: softmax 6 lớp            → đầu ra 1
                                              └─► Head thời gian còn lại: hazard rời rạc K bin → đầu ra 3
Bộ giải mã đợt (không học): đầu ra 1 → đoạn liền cùng nhãn (+ kết thúc ước lượng từ đầu ra 3) → đầu ra 2
```

Loss = cross-entropy có trọng số lớp (đầu ra 1) + negative log-likelihood hazard rời rạc có kiểm duyệt (đầu ra 3, chỉ
trên bước bất thường). Không có Stage 3, không tracker, không huấn luyện nhiều phase.

**Vai trò của môi trường.** Trong Data_v2, môi trường chỉ tác động lên mạng qua ánh sáng → năng lượng thu được
(tương quan 0,993); tương quan với RSSI/SNR/PDR ≈ 0 (|r| ≤ 0,007). Thử nhanh trên khối A: thêm môi trường quá khứ cải
thiện dự báo ΔSOC 6 giờ 8 %, không giúp ở 1 giờ, làm xấu ở 24 giờ. ⇒ Giữ môi trường làm đầu vào có cổng và **báo cáo
trung thực** bằng ablation có/không môi trường; không kỳ vọng môi trường cải thiện nhận diện.

## 6. Mô hình tham khảo và hướng nâng cấp

| Mô hình | Giải quyết | Code | Dùng thế nào |
|---|---|---|---|
| **Graph WaveNet** (IJCAI 2019) | dự báo không–thời gian; TCN giãn nở + đồ thị tự học, nhận nhiều ma trận kề | github.com/nnzhan/Graph-WaveNet | **Nền code đề xuất** — lượt chạy cũ B4-GWNet đã ngang CERES ở phát hiện |
| MTGNN (KDD 2020) | như trên, học đồ thị từ dữ liệu | github.com/nnzhan/MTGNN | baseline đồ thị |
| GDN (AAAI 2021) | phát hiện bất thường đa biến bằng đồ thị, không giám sát | github.com/d-ailin/GDN | baseline không giám sát (chỉ nhị phân) |
| TimesNet / iTransformer / PatchTST (Time-Series-Library) | backbone chuỗi thời gian tổng quát, có chế độ phân lớp | github.com/thuml/Time-Series-Library | baseline không đồ thị |
| TimeXer (NeurIPS 2024) | Transformer tách biến nội sinh / ngoại sinh | github.com/thuml/TimeXer | tham khảo cách đưa môi trường vào như biến ngoại sinh |
| MS-TCN (CVPR 2019) | phân đoạn hành động theo từng khung, có loss làm mượt | github.com/yabufarha/ms-tcn | baseline có giám sát theo bước; ý tưởng loss mượt cho đầu ra 2 |
| ActionFormer (ECCV 2022) | định vị đoạn: phân lớp từng bước + hồi quy khoảng cách tới đầu/cuối đoạn | github.com/happyharrycn/actionformer_release | baseline cho đầu ra 2; ý tưởng hồi quy "khoảng cách tới cuối" ≈ đầu ra 3 |
| DeepHit / Dynamic-DeepHit, Nnet-survival (pycox) | sống sót rời rạc thời gian, có kiểm duyệt | github.com/havakv/pycox | loss và metric cho đầu ra 3 |
| HistGradientBoosting trên đặc trưng cửa sổ | — | scikit-learn | baseline mạnh, rẻ |

Phân nhóm "đủ 3 đầu ra (thay backbone, giữ head)" và "đơn nhiệm": [KIEN_TRUC.md §5](KIEN_TRUC.md).

**Phần nâng cấp từ Graph WaveNet** (đóng góp của CERES, dựa trên đặc trưng riêng của dữ liệu):

1. **Cây định tuyến động** từ `parent_id(t)` làm ma trận kề thay đổi theo bước, bên cạnh đồ thị khoảng cách và đồ thị tự
   học (GWNet gốc chỉ có ma trận kề tĩnh).
2. **Đặc trưng liên kết lên nút cha** (RSSI, PDR, ETX, độ trễ) gắn vào cạnh của cây định tuyến.
3. **Môi trường làm biến ngoại sinh** qua FiLM có cổng (ý tưởng TimeXer), đo đóng góp bằng ablation.
4. **Hai head đa nhiệm**: trạng thái 6 lớp + hazard thời gian còn lại (GWNet gốc chỉ hồi quy giá trị tương lai).
5. **Bộ giải mã đợt** từ đầu ra theo bước.

Thực tế cần nói rõ: lượt chạy cũ cho thấy độ chính xác phát hiện của CERES chỉ ngang GWNet. Đóng góp đáng kể nhất kỳ
vọng nằm ở (1) đồ thị định tuyến động và (4) dự báo thời gian còn lại, không ở con số phát hiện.

## 7. Đặc điểm và hạn chế của Data_v2 sẽ ghi vào bài báo

Bản đầy đủ (nhận xét, 13 hạn chế, hướng phát triển): [BAO_CAO_DU_LIEU.md](BAO_CAO_DU_LIEU.md).

1. **Môi trường do mô hình sinh** từ 2 cảm biến thật ở Đà Lạt; 38 vị trí chưa kiểm chứng. Môi trường chỉ tác động lên
   mạng qua ánh sáng → năng lượng thu; tương quan với RSSI/SNR/PDR ≈ 0, trái với mô tả trong bài DIB.
2. **Nhãn là phơi nhiễm theo lịch**, không phải phản ứng đã xác nhận; sự cố không sinh từ trạng thái mạng nên không dự
   báo được thời điểm khởi phát.
3. **Hai lịch sự kiện chồng nhau:** lịch gốc `V4_*` (~450 sự kiện mỗi nguyên nhân mỗi khối) và lịch bổ sung `R3_*`
   chỉ thêm CB (~2.990 ở A) và BD (~2.860 ở A). Cần báo cáo kết quả tách theo lịch nếu hai lịch khác đặc tính.
4. **Lệch miền train → test có sẵn:** khối A dùng thư viện PHY LR-WPAN đã vá, khối B dùng PHY gốc (Bảng A9 bài DIB).
   PDR bình thường 0,860 (A) so với 0,846 (B).
5. **LD làm RSSI giảm ~3,9 dB nhưng không làm giảm PDR** (liên kết quanh −70 dBm, còn xa ngưỡng −95 dBm).
6. **Tín hiệu BD chỉ là phần năng lượng bơm thêm**, gộp trong `energy_idle_j`/`radio_awake_s` (AUC 0,79); trừ phần bơm
   ra thì AUC 0,499.
7. **SNR − RSSI ≈ 95,3 ± 0,12 dB**, không khớp sàn nhiễu −101 dBm mà bài DIB nêu.
8. **INT khó tách** (AUC đơn biến tốt nhất 0,56); **LD hiếm** (0,97 % nút–bước).

## 8. Cấu trúc repo

```text
CERES/
  README.md
  docs/BAI_TOAN.md, docs/KIEN_TRUC.md
  configs/config.py          cấu hình duy nhất (cột, bin hazard, chia tập, siêu tham số)
  data/build_arrays.py       Data_v2 CSV → cache/<khối>/*.npy (nhãn 3 đầu ra, cây định tuyến)
  data/dataset.py            chia tập, chuẩn hoá theo train, cắt cửa sổ trên GPU
  data/graph.py              đồ thị khoảng cách + cây định tuyến động
  models/ceres.py            CERES trên nền Graph WaveNet
  models/losses.py           CE + NLL hazard rời rạc
  decode/episodes.py         giải mã đợt + so khớp IoU
  evaluation/                metric 3 đầu ra, baseline Kaplan–Meier, chạy trên một phần
  train.py                   huấn luyện + chọn epoch trên val (không chạm khối B)
  tests/                     pytest
  cache/, results/           (gitignore)
```

Còn lại: baseline (HGB, GWNet gốc, MTGNN, STGCN, TSLib, GDN, MS-TCN, ActionFormer, DeepHit) → ablation → thí nghiệm
continual learning → mở test.
