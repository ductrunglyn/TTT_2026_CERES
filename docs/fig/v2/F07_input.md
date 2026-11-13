# F07 (v2) — Thiết kế đầu vào: từ sáu bảng thô đến đầu vào mô hình

Bản vẽ draw.io: [drawio/F07_input.drawio](drawio/F07_input.drawio). Bản này **thay** `../F07_input.md`. Code dữ liệu: `data/build_arrays.py` (ghép lưới), `data/dataset.py` (chuẩn hoá, cắt cửa sổ), `data/graph.py` (`A_dist`).

## 1. Cách đọc hình

Năm cột trái → phải: **Bảng thô → Ghép lưới → Tensor → Chuẩn hoá → Cửa sổ ⇒ mô hình**. Màu tô theo view (README gốc). **Nét đứt xám** là thứ không phải đầu vào mô hình (nhãn chỉ vào hàm mất mát).

## 2. Logic thật của code

| # | Sự thật | Tệp : dòng |
|---|---|---|
| 1 | Sáu CSV của Data_v2: `routing_timeseries`, `link_quality`, `traffic_congestion`, `energy`, `environment_data`, `node_metadata` | `build_arrays.py:55–100` |
| 2 | Khoá nối `(interval_id, node_id)`; lưới liền, 40 nút (`node_id` 1…40; sink không là nút của lưới) | `build_arrays.py:55–66` |
| 3 | `link_quality` chỉ giữ dòng `is_current_parent_link == 1` (liên kết **lên cha hiện tại**), thêm cột `link_present`, `one_hop_delay_missing` | `build_arrays.py:67–76` |
| 4 | `environment_data` nối theo `timestamp → interval_id`; thêm `hour_sin`, `hour_cos` theo giờ Asia/Ho_Chi_Minh (+7) | `build_arrays.py:89–99` |
| 5 | `parent_id` (NaN → −1; 0 = sink; 1…40 = nút cha) → tensor `π` | `build_arrays.py:65` |
| 6 | Nhãn: routing (`CB`, `INT`, `LD`, `NF`) + energy (`BD`) → 6 lớp đơn nhãn; `not_applicable` ⇒ `−1` (bị che); `t_rem`, `censored` cho đợt | `build_arrays.py:101–135` |
| 7 | `A_dist` từ toạ độ `x_m, y_m` trong `node_metadata`: nhân Gauss `exp(−(d/σ)²)` cho cặp ≤ 25 m, chuẩn hoá hàng | `graph.py:17–33` |
| 8 | Chuẩn hoá chỉ cho `X^net`, `X^env`: `log1p` cho cột không âm có max > 50 → z-score theo thống kê **bước train của khối A** → `NaN → 0` → kẹp ±10. `π` **không** chuẩn hoá | `dataset.py:50–72` |
| 9 | Cửa sổ: `context = 94` (= trường nhìn) ⇒ `W = 93 + 48 = 141` bước vào, nhãn cho **48 bước cuối**; cửa sổ nằm trọn trong một phần (train/val/…); vùng đệm 168 bước giữa các phần | `dataset.py:31–47, 99–126` |
| 10 | Đầu vào mô hình: `x_net (B,W,40,48)`, `x_env (B,W,40,10)`, `parent (B,W,40)`; `A_dist (40,40)` cố định trong mô hình | `ceres.py:142–148` |

## 3. Bảng kênh (để ghi chú nhỏ nếu cần)

| View | Số kênh | Kênh |
|---|---|---|
| routing | 5 | route_valid, sink_reachable_flag, hop_count_to_sink, parent_change_flag, rank |
| link | 12 | link_present, metric_observed, tx_attempts, successful_deliveries, rssi_dbm, snr_db, pdr, etx, retransmission_count, one_hop_delay_ms, one_hop_delay_missing, degradation_flag |
| traffic | 20 | generated_packets, forwarded_packets, tx_attempted_packets, successful_transmissions, received_packets, dropped_transmissions, avg_queue_length, max_queue_length, mac_tx_drop_count, mac_retry_count, csma_backoff_count, offered_load_bps, throughput_bps, source_generated_packets, source_transmitted_packets, delivered_source_samples, network_dropped_source_samples, dropped_source_samples, mean_sample_age_at_delivery_s, sample_age_missing |
| energy | 11 | soc, energy_tx_j, energy_rx_j, energy_idle_j, energy_sleep_j, energy_harvested_j, radio_tx_airtime_s, radio_rx_airtime_s, radio_awake_s, radio_sleep_s, low_energy_flag |
| environment | 10 | air_temperature, air_humidity, soil_temperature, soil_humidity, ph, ec, light, missing_flag, hour_sin, hour_cos |

## 4. Khác biệt so với bản cũ

1. Thêm nhánh **nhãn nét đứt** (không phải đầu vào, chỉ vào mất mát).
2. Thêm **chuẩn hoá** thành một cột riêng với bốn bước; `π` đi tắt vì là số nguyên.
3. Thêm **cửa sổ `W = 141` = 93 ngữ cảnh + 48 dự đoán**.
4. Sửa mũi tên môi trường: `environment_data` vào **`X^env`** (bản cũ vào `X^net`).
5. `A_dist` hiện là đầu vào riêng của mô hình (bản cũ ghi chung với `π`).

## Bảng khối và mũi tên

Toạ độ px trên canvas `1600 × 830`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| C1 | khung | 10 | 10 | 270 | 800 | `#FAFAFA` | `#CCCCCC` |  |  |
| C2 | khung | 290 | 10 | 290 | 800 | `#F7F9FC` | `#C8D3E3` |  |  |
| C3 | khung | 590 | 10 | 270 | 800 | `#FAFAFA` | `#CCCCCC` |  |  |
| C4 | khung | 870 | 10 | 270 | 800 | `#FFF8EF` | `#E5D3A8` |  |  |
| C5 | khung | 1150 | 10 | 440 | 800 | `#F7FAF7` | `#C6D8C6` |  |  |
| h1 | chữ (30 px, đậm) | 30 | 22 | | | | `#222222` | | `1  Bảng thô` |
| h2 | chữ (30 px, đậm) | 310 | 22 | | | | `#222222` | | `2  Ghép lưới` |
| h3 | chữ (30 px, đậm) | 610 | 22 | | | | `#222222` | | `3  Tensor` |
| h4 | chữ (30 px, đậm) | 890 | 22 | | | | `#222222` | | `4  Chuẩn hoá` |
| h5 | chữ (30 px, đậm) | 1170 | 22 | | | | `#222222` | | `5  Cửa sổ → mô hình` |
| T0 | hộp | 30 | 80 | 230 | 80 | `#D8E4F0` | `#4E79A7` | I16 bảng (đầu cột tô màu) | `routing_timeseries` |
| T1 | hộp | 30 | 198 | 230 | 80 | `#DDEED8` | `#59A14F` | I16 bảng (đầu cột tô màu) | `link_quality` |
| T2 | hộp | 30 | 316 | 230 | 80 | `#FCE3C8` | `#F28E2B` | I16 bảng (đầu cột tô màu) | `traffic_congestion` |
| T3 | hộp | 30 | 434 | 230 | 80 | `#EBDDEA` | `#B07AA1` | I16 bảng (đầu cột tô màu) | `energy` |
| T4 | hộp | 30 | 552 | 230 | 80 | `#E8DFD0` | `#8C6D46` | I16 bảng (đầu cột tô màu) | `environment_data` |
| T5 | hộp | 30 | 670 | 230 | 80 | `#EFEFEF` | `#777777` | I16 bảng (đầu cột tô màu) | `node_metadata` |
| J_key | hộp | 330 | 90 | 210 | 80 | `white` | `#222222` | I27 lưới 5 phút × 40 nút | `(interval, node)` — khoá nối: interval_id × node_id; lưới liền (assert) |
| J_lnk | hộp | 330 | 200 | 210 | 70 | `#DDEED8` | `#59A14F` | I28 chọn cạnh | `cạnh tới cha` — chỉ dòng is_current_parent_link = 1 |
| J_env | hộp | 330 | 330 | 210 | 70 | `#E8DFD0` | `#8C6D46` | I29 đồng hồ | `+ giờ sin/cos` — map timestamp → interval; hour_sin/cos theo giờ địa phương (+7) |
| J_par | hộp | 330 | 440 | 210 | 70 | `#D8E4F0` | `#4E79A7` | I15 cây | `parent_id → π` — NaN → −1; 0 = sink; 1..40 = id nút cha |
| J_lab | hộp nét đứt | 330 | 560 | 210 | 70 | `#F4F4F4` | `#888888` | I18 6 cột lớp | `nhãn 6 lớp` — routing CB/INT/LD/NF + energy BD; bị che ⇒ −1 |
| J_met | hộp | 330 | 670 | 210 | 70 | `#EFEFEF` | `#777777` | I24 bản đồ nút | `toạ độ → A_dist` — Gauss e^{−(d/σ)²} cho cặp ≤ 25 m, chuẩn hoá hàng |
| P_routing | khối tensor (dày 8) | 620 | 74 | 84 | 52 | `#D8E4F0` | `#4E79A7` | I01 |  — 5 kênh routing |
| tg_routing | chữ (24 px) | 718 | 88 | | | | `#222222` | | `5` |
| P_link | khối tensor (dày 16) | 620 | 134 | 84 | 52 | `#DDEED8` | `#59A14F` | I01 |  — 12 kênh link |
| tg_link | chữ (24 px) | 726 | 148 | | | | `#222222` | | `12` |
| P_traffic | khối tensor (dày 24) | 620 | 194 | 84 | 52 | `#FCE3C8` | `#F28E2B` | I01 |  — 20 kênh traffic |
| tg_traffic | chữ (24 px) | 734 | 208 | | | | `#222222` | | `20` |
| P_energy | khối tensor (dày 14) | 620 | 254 | 84 | 52 | `#EBDDEA` | `#B07AA1` | I01 |  — 11 kênh energy |
| tg_energy | chữ (24 px) | 724 | 268 | | | | `#222222` | | `11` |
| lab_x | chữ (22 px, đậm) | 610 | 318 | | | | `#222222` | | `X^net  W×40×48` |
| P_env | khối tensor (dày 12) | 620 | 380 | 84 | 52 | `#E8DFD0` | `#8C6D46` |  |  — 10 kênh môi trường |
| tg_env | chữ (24 px) | 722 | 394 | | | | `#222222` | | `10` |
| lab_env | chữ (22 px, đậm) | 610 | 440 | | | | `#222222` | | `X^env  W×40×10` |
| P_pi | khối tensor (dày 8) | 620 | 491 | 84 | 40 | `#D8E4F0` | `#4E79A7` |  |  — π (số nguyên) |
| lab_pi | chữ (22 px, đậm) | 722 | 495 | | | | `#222222` | | `π  W×40` |
| P_A | hộp | 640 | 580 | 60 | 60 | `white` | `#999999` | I14b ma trận xám |  — A_dist 40×40 (tĩnh, tính 1 lần) |
| lab_A | chữ (22 px, đậm) | 720 | 596 | | | | `#222222` | | `A_dist` |
| P_y | khối tensor nét đứt (dày 8) | 620 | 690 | 84 | 40 | `#F4F4F4` | `#888888` |  |  — y, t_rem, censored |
| lab_y | chữ (22 px) | 722 | 690 | | | | `#222222` | | `y · T_rem` |
| NRM | khung | 890 | 70 | 230 | 400 | `white` | `#C98200` |  |  |
| nrm_t | chữ (22 px, đậm) | 900 | 78 | | | | `#8F6000` | | `chỉ X^net, X^env` |
| N0 | hộp | 910 | 120 | 190 | 60 | `#FFF6E6` | `#C98200` | I30 đường log | `log1p` — cột không âm có max > 50 |
| N1 | hộp | 910 | 205 | 190 | 60 | `#FFF6E6` | `#C98200` | I31 chuông | `z-score` — mean/std tính trên bước train của khối A |
| N2 | hộp | 910 | 290 | 190 | 60 | `#FFF6E6` | `#C98200` | I32 | `NaN → 0` — dữ liệu thiếu thay bằng 0 sau chuẩn hoá |
| N3 | hộp | 910 | 375 | 190 | 60 | `#FFF6E6` | `#C98200` | I33 kẹp | `clip ±10` — giới hạn [−10, 10] |
| W_ctx | hộp | 1170 | 80 | 280 | 56 | `#E8EEF6` | `#222222` | I34 dải thời gian | `ngữ cảnh 93` |
| W_out | hộp | 1450 | 80 | 130 | 56 | `#FCE3C8` | `#222222` |  | `dự đoán 48` |
| W_t | chữ (22 px) | 1170 | 146 | | | | `#222222` | | `cửa sổ W = 141 bước (5 phút/bước)` |
| M_net | hộp | 1170 | 210 | 410 | 78 | `white` | `#F28E2B` | I01 |  — đầu vào mô hình: X^net (B,W,40,48) |
| M_env | hộp | 1170 | 305 | 410 | 78 | `white` | `#8C6D46` |  |  — X^env (B,W,40,10) |
| M_pi | hộp | 1170 | 400 | 410 | 78 | `white` | `#4E79A7` |  |  — π (B,W,40) |
| M_A | hộp | 1170 | 495 | 410 | 78 | `white` | `#999999` |  |  — A_dist (40,40) cố định |
| M_y | hộp nét đứt | 1170 | 600 | 410 | 90 | `#F4F4F4` | `#888888` |  |  — nhãn chỉ vào hàm mất mát, 48 bước cuối |
| mn | chữ (28 px, đậm) | 1182 | 226 | | | | `#222222` | | `X^net` |
| mn2 | chữ (22 px) | 1182 | 258 | | | | `#222222` | | `B×W×40×48` |
| me | chữ (28 px, đậm) | 1182 | 321 | | | | `#222222` | | `X^env` |
| me2 | chữ (22 px) | 1182 | 353 | | | | `#222222` | | `B×W×40×10` |
| mp | chữ (28 px, đậm) | 1182 | 416 | | | | `#222222` | | `π` |
| mp2 | chữ (22 px) | 1182 | 448 | | | | `#222222` | | `B×W×40 (số nguyên)` |
| ma | chữ (28 px, đậm) | 1182 | 511 | | | | `#222222` | | `A_dist` |
| ma2 | chữ (22 px) | 1182 | 543 | | | | `#222222` | | `40×40 (tĩnh)` |
| my | chữ (26 px, đậm) | 1182 | 614 | | | | `#222222` | | `y · T_rem · censored` |
| my2 | chữ (22 px) | 1182 | 650 | | | | `#222222` | | `chỉ cho mất mát, 48 bước cuối` |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| at0 | (262,120) → (330,120) | `#4E79A7` · 3px |  |
| at1 | (262,238) → (330,238) | `#59A14F` · 3px |  |
| at2 | (262,356) → (330,356) | `#F28E2B` · 3px |  |
| at3 | (262,474) → (330,474) | `#B07AA1` · 3px |  |
| at4 | (262,592) → (330,592) | `#8C6D46` · 3px |  |
| at5 | (262,710) → (330,710) | `#777777` · 3px |  |
| ap_routing | (542,130) → (616,100) | `#4E79A7` · 2px |  |
| ap_link | (542,130) → (616,160) | `#59A14F` · 2px |  |
| ap_traffic | (542,130) → (616,220) | `#F28E2B` · 2px |  |
| ap_energy | (542,130) → (616,280) | `#B07AA1` · 2px |  |
| ae | (542,365) → (616,406) | `#8C6D46` · 2px |  |
| api | (542,475) → (616,511) | `#4E79A7` · 2px |  |
| aA | (542,705) → (600,705) → (600,610) → (636,610) | `#999999` · 2px |  |
| ay | (542,595) → (580,595) → (580,710) → (616,710) | `#888888` · 2px · đứt |  |
| an0 | (1005,180) → (1005,205) | `#222222` · 3px |  |
| an1 | (1005,265) → (1005,290) | `#222222` · 3px |  |
| an2 | (1005,350) → (1005,375) | `#222222` · 3px |  |
| a_net_n | (740,190) → (888,190) | `#222222` · 3px | X^net vào chuẩn hoá |
| a_env_n | (740,406) → (888,406) | `#8C6D46` · 3px |  |
| b1 | (1122,237) → (1168,237) | `#222222` · 3px |  |
| b2 | (1122,344) → (1168,344) | `#8C6D46` · 3px |  |
| b3 | (706,511) → (840,511) → (840,760) → (1140,760) → (1140,439) → (1168,439) | `#4E79A7` · 3px | π không qua chuẩn hoá (số nguyên) |
| b4 | (706,610) → (800,610) → (800,780) → (1150,780) → (1150,534) → (1168,534) | `#999999` · 3px |  |
| b5 | (706,710) → (780,710) → (780,740) → (1130,740) → (1130,645) → (1168,645) | `#888888` · 3px · đứt | nhãn không phải đầu vào |

## Ảnh nhiệt trong cột 3

Cột 3 chỉ cần tấm tensor (không cần ảnh nhiệt). Nếu muốn thêm ảnh nhiệt `RdBu_r` (đỏ dương, xanh âm, cắt ±3) trên mặt trước của tấm `X^net`, dùng một mẫu 40 hàng × 48 cột; chia cột theo 5 : 12 : 20 : 11.

## Chú thích trong hình

Bảng **Chú thích** ở dưới hình gồm bốn nhóm: *Bảng thô* (màu của sáu bảng), *Nét và khối* (luồng dữ liệu, nét đứt = không phải đầu vào, tensor, ma trận support tĩnh, cây định tuyến), *Chuẩn hoá (chỉ `X^net`, `X^env`)* (`log1p` cho cột không âm có max > 50; `z-score` theo mean/std của bước train khối A; `NaN → 0` sau chuẩn hoá; `clip` ±10; `π` là số nguyên nên không chuẩn hoá) và *Cửa sổ* (`W = 141 = 93 + 48`, 1 bước = 5 phút, `N = 40`, `B` = batch, khoá nối `(interval, node)`).

Ghi chú trên hình: dưới mỗi bảng thô có số kênh nó đóng góp (`→ 5 kênh (routing)`, `→ 12 kênh · chỉ cạnh tới cha`, `→ 20 kênh`, `→ 11 kênh`, `→ 10 kênh (gồm giờ sin/cos)`, `→ toạ độ (x, y) của 40 nút`).

## Kiểm tra khi vẽ xong

1. Năm cột đúng thứ tự; chỉ cột 4 có khung vàng; cột `Tensor` có 4 tấm view tách, một `X^env`, một `π`, một ma trận `A_dist`, một tấm nét đứt nhãn.
2. `π` và `A_dist` đi **vòng** khung chuẩn hoá; nhãn đi vòng bằng nét đứt.
3. Cột 5: dải `93 | 48`, bốn hộp đầu vào mô hình và một hộp nét đứt.
