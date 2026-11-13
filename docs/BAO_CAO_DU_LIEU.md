# Báo cáo dữ liệu Data_v2 — nhận xét, hạn chế và hướng phát triển

Cập nhật 2026-10-29. Định nghĩa bài toán, cột dùng / cột loại, cách chia tập: [BAI_TOAN.md](BAI_TOAN.md). Kết quả mô
hình: `results/SUMMARY_CERES_r1.md`. Mọi số liệu dưới đây đo trên `cache/{A,B}` (đã loại cột lộ nhãn) và trên dự
đoán test của CERES chính (r1_wd).

## 1. Tổng quan

| | Khối A (2023–2024) | Khối B (2025) |
|---|---|---|
| Vai trò | train + val | adapt (chỉ continual learning) + test |
| Số bước 5 phút | 111.848 (≈ 388 ngày) | 99.505 (≈ 346 ngày) |
| Lớp vật lý (PHY) LR-WPAN | đã vá | gốc |
| Nút–bước bị che (`not_applicable`, nút đã tắt do cạn pin) | 0,40 % | 0,24 % |
| Số đợt bất thường (nút, sự kiện) | 34.322 | 30.285 |
| Đợt bị kiểm duyệt (cắt ở cuối khối) | 6 | 0 |

Mạng gồm 40 nút cảm biến và một sink. Có 8 bảng: `routing_timeseries`, `link_quality`, `traffic_congestion`,
`energy`, `environment_data`, `routing_events`, `temporal_support`, `node_metadata`.

**Phân bố nhãn ở mức nút–bước** (đơn nhãn, 6 lớp; hai khối gần như giống nhau):

| Lớp | Khối A | Khối B | Số đợt A / B | Độ dài đợt trung vị (bước) |
|---|---|---|---|---|
| normal | 79,11 % | 79,18 % | — | — |
| congestion_burst | 8,31 % | 8,27 % | 13.894 / 12.142 | 24 |
| battery_drain | 8,24 % | 8,20 % | 13.260 / 11.787 | 24 |
| interference | 2,15 % | 1,90 % | 3.518 / 2.847 | 23–25 |
| node_failure | 1,22 % | 1,25 % | 1.943 / 1.759 | 25 |
| link_degradation | 0,97 % | 1,20 % | 1.707 / 1.750 | 23–25 |

Mọi đợt dài 3–72 bước, trung vị khoảng 24 bước (2 giờ) ở cả 5 nguyên nhân.

## 2. Nhận xét về dữ liệu

### 2.1 Nhãn và sự kiện

1. **Nhãn là "phơi nhiễm theo lịch", không phải phản ứng đã xác nhận.** Bộ mô phỏng bật một kịch bản lỗi theo lịch
   định trước và gán nhãn cho các nút trong phạm vi kịch bản. Sự cố không sinh ra từ trạng thái mạng, nên **không dự
   báo được thời điểm khởi phát** từ dữ liệu quá khứ. Vì vậy đầu ra "khởi phát trong 6/12/24/48 bước" đã bị bỏ.
2. **Hai lịch sự kiện chồng nhau.**
   - Lịch `V4` có đủ 5 nguyên nhân, khoảng 1.700–3.500 đợt mỗi loại.
   - Lịch `R3` chỉ thêm nghẽn chớp nhoáng và cạn pin (khoảng 11.000–12.000 đợt mỗi loại ở A). Do đó hai lớp này chiếm
     khoảng 80 % số đợt.
3. **Mỗi sự kiện chạm nhiều nút**, trung bình 4,2 nút (tối đa 16). Riêng nhiễu chạm 7,3 nút vì nhiễu lan theo không
   gian. Các nút trong cùng sự kiện lệch pha nhau, nên đơn vị đợt được định nghĩa theo **từng nút**.
4. **Kiểm duyệt gần như không có** (6 đợt ở A, 0 ở B). Phần xử lý dữ liệu bị kiểm duyệt trong loss và metric của T3
   đúng về lý thuyết nhưng hầu như không tác động tới kết quả.
5. **Thời lượng đợt chỉ dự báo được một phần.** Tương quan Spearman giữa 4 bước đầu của đợt và thời lượng: nghẽn
   −0,73; suy giảm liên kết 0,43; hỏng nút 0,40; nhiễu 0,35; cạn pin ≈ 0.

### 2.2 Tín hiệu theo từng nguyên nhân

| Nguyên nhân | Tín hiệu trong dữ liệu (sau khi loại cột lộ nhãn) | AUC đơn biến tốt nhất |
|---|---|---|
| congestion_burst | hàng đợi, gói rớt, backoff CSMA tăng rõ | 0,83 |
| battery_drain | chỉ là phần năng lượng bơm thêm, gộp vào `energy_idle_j` và `radio_awake_s`; trừ phần bơm ra thì AUC còn 0,499 | 0,79 |
| link_degradation | RSSI giảm khoảng 3,9 dB nhưng **PDR không giảm**, vì liên kết quanh −70 dBm, còn xa ngưỡng −95 dBm | 0,72 |
| node_failure | mất tuyến, nút con đổi cha | 0,72 |
| interference | gần như không có dấu hiệu riêng trên chính nút | **0,56** |

Nhiễu và suy giảm liên kết là hai lớp khó nhất. Đây cũng là hai lớp có F1 thấp nhất ở mọi mô hình (CERES: 0,69 và
0,39).

### 2.3 Quan hệ giữa các nút

1. **Liên kết chỉ có tới nút cha.** 99,96 % số dòng của `link_quality` là liên kết lên cha hiện tại. Không có chất
   lượng liên kết tới các hàng xóm khác, nên không dựng được đồ thị liên kết đầy đủ.
2. **`routing_events` trùng thông tin** với `parent_id` và `parent_change_flag` trong `routing_timeseries`.
3. **Nhãn không lan theo cây định tuyến, nhưng tín hiệu thì có.**
   - Khi nút cha đang bất thường, nút con chỉ bị gán bất thường khoảng 23 % thời gian, gần bằng mức nền 21 %. Nút con
     chỉ mang nhãn của sự kiện xảy ra với chính nó.
   - Tuy vậy, chỉ số mạng của nút con xấu theo nút cha. Trên test, CERES báo nhầm các nút–bước bình thường như sau:

| Trạng thái của nút cha | CERES báo nhầm nút con là bất thường | Trong đó nhầm sang đúng loại lỗi của cha |
|---|---|---|
| bình thường | 4,0 % | — |
| interference | **24,2 %** | 22,8 % |
| link_degradation | **21,6 %** | 19,2 % |
| congestion_burst / battery_drain / node_failure | 4,0–4,6 % | 1–2 % |

   Đây là nguồn lỗi chính của hai lớp yếu nhất. Hiện chưa tách được hai khả năng: mô hình nhầm nút bị ảnh hưởng thành
   nút gốc gây lỗi, hay nút con thật sự bị ảnh hưởng về mặt vật lý mà bộ sinh dữ liệu không gán nhãn.

### 2.4 Môi trường

1. **Môi trường do mô hình sinh ra** từ 2 cảm biến thật ở Đà Lạt; 38 vị trí còn lại chưa được kiểm chứng.
2. **Môi trường gần như không tác động lên mạng.** Tương quan với RSSI / SNR / PDR có |r| ≤ 0,007, trái với mô tả
   trong bài DIB. Chỉ có ánh sáng tác động lên năng lượng thu được (r = 0,993).
3. Hệ quả cho CERES: ablation bỏ môi trường gần như trung tính. Với cấu hình r1, T1 và T2 không đổi, chỉ MAE của T3
   tốt hơn khi có môi trường.

### 2.5 Hai khối và lệch miền

1. **Khối A chạy PHY đã vá, khối B chạy PHY gốc** (Bảng A9 bài DIB). PDR ở trạng thái bình thường là 0,860 ở A và
   0,846 ở B, tức lệch miền nhỏ. Thực nghiệm khớp với điều này:
   - zero-shot của CERES trên val thích nghi của B đạt macro-F1 0,750, không thấp hơn val A (0,744);
   - thích nghi chủ yếu giúp T3 (C-index tăng 0,012), T1 gần như không đổi.
2. **SNR − RSSI ≈ 95,3 ± 0,12 dB** ở mọi nơi. Con số này không khớp với sàn nhiễu −101 dBm mà bài DIB nêu, nên SNR
   gần như chỉ là bản sao của RSSI.

### 2.6 Cột lộ nhãn

Các cột sau tách nhãn gần như hoàn hảo và đã bị loại (lý do chi tiết ở [BAI_TOAN.md §3.2](BAI_TOAN.md)):

| Cột | Mức lộ nhãn |
|---|---|
| `energy_anomaly_extra_j` | AUC 1,000 với cạn pin |
| `radio_stuck_on_flag` | bài DIB cấm dùng |
| `operational_*`, `scenario_disabled`, `battery_depleted_*`, `soc_start`, `node_alive_*` | hỏng nút AUC 0,68, cạn pin 1,000 |
| `zone_*` | rỗng khi nút cạn pin (AUC 0,999) và gần như định danh nút |

Sau khi loại, không cột nào còn tách một nguyên nhân với AUC đơn biến lớn hơn 0,84.

## 3. Hạn chế của dữ liệu (ghi vào bài báo)

| # | Hạn chế | Ảnh hưởng tới kết quả |
|---|---|---|
| L1 | Dữ liệu mô phỏng ns-3; môi trường do mô hình sinh, chỉ 2 / 40 vị trí có cảm biến thật | kết luận về vai trò của môi trường không chuyển sang mạng thật được |
| L2 | Nhãn theo lịch, sự cố không sinh từ trạng thái mạng | không dự báo được thời điểm khởi phát; T3 chỉ dự báo thời lượng còn lại **sau khi** đợt đã bắt đầu |
| L3 | Hai lịch sự kiện chồng nhau; `R3` chỉ thêm nghẽn và cạn pin | phân bố lớp lệch (nghẽn, cạn pin ≈ 80 % số đợt); macro-F1 bị kéo xuống bởi các lớp hiếm |
| L4 | Môi trường gần như không tác động lên mạng (trừ ánh sáng → năng lượng thu) | ablation bỏ môi trường trung tính |
| L5 | Suy giảm liên kết làm giảm RSSI nhưng không giảm PDR; nhiễu gần như không có dấu hiệu riêng trên chính nút | hai lớp này có F1 thấp ở mọi mô hình |
| L6 | Tín hiệu cạn pin chỉ là phần năng lượng bơm thêm | lớp cạn pin có precision cao nhưng recall thấp |
| L7 | Nhãn không lan sang nút con dù tín hiệu có lan | báo nhầm khoảng 22–24 % ở nút con của nút bị nhiễu hoặc suy giảm liên kết |
| L8 | `link_quality` chỉ có liên kết lên cha | không dựng được đồ thị chất lượng liên kết tới mọi hàng xóm |
| L9 | SNR − RSSI gần như hằng số (95,3 dB) | SNR không thêm thông tin |
| L10 | Lệch miền A → B (đổi PHY) nhỏ | thí nghiệm continual learning chỉ cho thấy mức quên nhẹ |
| L11 | Phần adapt của B rơi vào mùa đông (31/12–10/3) | dữ liệu thích nghi không có tình huống mùa hè |
| L12 | Gần như không có đợt bị kiểm duyệt; đợt dài nhất là 72 bước | ở tầm nhìn h = 72 mọi mô hình đều đạt AUC ≈ 1 và Brier ≈ 0, nên tầm nhìn này không mang thông tin |
| L13 | Đầu đợt chỉ nhận ra được sau vài bước | mọi mô hình nhân quả phát hiện đầu đợt trễ khoảng 3 bước (15 phút) so với nhãn |

## 4. Ba hướng phát triển

Cả ba hướng đều nhắm vào các nhận xét ở §2.3. Test đã được mở, nên khi làm phải chọn mọi thứ trên val và ghi rõ đây là
vòng cải tiến sau.

### Hướng 1 — Phân biệt nút gốc và nút bị ảnh hưởng (ưu tiên cao nhất)

- **Vấn đề:** nút con của nút bị nhiễu hoặc suy giảm liên kết bị báo nhầm 22–24 % (L7), trong khi mức nền chỉ 4 %.
- **Ý tưởng:**
  - (a) Thêm đặc trưng tương phản giữa nút với cha và các con: hiệu và tỉ số của PDR, RSSI, hàng đợi, độ trễ. Câu
    hỏi cần trả lời là "chỉ nút này xấu, hay cả nhánh cùng xấu?".
  - (b) Đưa xác suất trạng thái của cha (do chính mô hình dự đoán ở bước trước) vào làm đầu vào cho con, vẫn giữ
    nhân quả. Mô hình khi đó học được "cha đang nhiễu nên con xấu theo, nhưng con vẫn bình thường".
  - (c) Thêm một số hạng loss phạt việc gán lỗi của cha cho con khi nhãn của con là bình thường.
- **Đo:** tỉ lệ báo nhầm ở nút con theo trạng thái của cha (bảng §2.3), F1 của nhiễu và suy giảm liên kết, macro-F1.
- **Đóng góp cho bài báo:** một cơ chế phân biệt nguồn lỗi và nút bị ảnh hưởng dựa trên cây định tuyến, có số liệu
  trước và sau.

### Hướng 2 — Đặc trưng theo đường đi tới sink (đa hop tường minh)

- **Vấn đề:** hiện đa hop chỉ được khai thác gián tiếp, qua `hop_count_to_sink`, `rank` và việc xếp chồng các lớp
  tích chập đồ thị. Mô hình không thấy trực tiếp trạng thái của cả đường đi tới sink.
- **Ý tưởng:** tại mỗi bước, đi theo `parent_id(t)` tới sink và tính:
  - liên kết yếu nhất trên đường (PDR / RSSI nhỏ nhất, ETX lớn nhất);
  - tổng độ trễ một hop dọc đường;
  - số nút tổ tiên có hàng đợi đầy hoặc vừa đổi cha;
  - kích thước cây con và lưu lượng chuyển tiếp từ cây con.
- **Đo:** F1 của suy giảm liên kết và hỏng nút, C-index và AUC(h) của T3.

### Hướng 3 — Phát hiện sự kiện nhiều nút (T2 mức sự kiện)

- **Vấn đề:** mỗi sự kiện chạm trung bình 4,2 nút (nhiễu 7,3 nút), nhưng T2 hiện tìm đợt riêng lẻ trên từng nút.
- **Ý tưởng:** gom các đợt cùng nguyên nhân, gần nhau về không gian (đồ thị khoảng cách) và thời gian thành một "sự
  kiện vùng". Có thể làm bằng hậu xử lý không học, hoặc thêm một head dự đoán "cùng sự kiện với hàng xóm". Thông tin
  cấp sự kiện cũng có thể đưa ngược lại để tăng recall của nhiễu.
- **Đo:** thêm chỉ số T2 mức sự kiện (P / R / F1 theo `event_id`, số nút bị bỏ sót trong mỗi sự kiện), bên cạnh F1 đợt
  theo nút hiện có.
