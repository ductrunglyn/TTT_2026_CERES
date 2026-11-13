# F02 — Năm view đồng bộ của mỗi nút và quan hệ giữa chúng

Hình trong bài: `Paper_CERES/figures/F02_views.pdf` (mục Dữ liệu, đầu phần phân tích). Mã: `Paper_CERES/figure_src/f02_views.py`. Quy ước chung: [README.md](README.md).

## 1. Ý hình

Hai nửa. **(a)** (trái): năm hộp xếp dọc, mỗi hộp là một view (tên, số kênh, vài ví dụ kênh), cộng một hộp ghi chú khoá nối và nguồn nhãn. **(b)** (phải): đồ thị năm nút (mỗi nút là một view) với các mũi tên thể hiện view nào tác động lên view nào; nét liền = cơ chế của bộ mô phỏng, nét đứt = tương quan đo được nhưng yếu.

## 2. Khung

Hình `6,4 × 3,5` in; khung `x ∈ [0, 1]`, `y ∈ [0, 1]`; 1 đơn vị x = 357 pt, 1 đơn vị y = 194 pt. Nền trắng, không trục, không khung. Hai tiêu đề đậm 8,6 pt, căn trên-trái:

| Tiêu đề | Vị trí |
|---|---|
| `(a) Five synchronised views per node` | (0,00; 1,00) |
| `(b) How the views act on each other` | (0,53; 1,00) |

## 3. Nửa (a): năm hộp view

Năm hộp cùng cỡ `x = 0`, `w = 0,44`, `h = 0,118`, bo 0,012, viền 1,0, nền = màu nhạt của view, viền = màu đậm của view. Bước dọc 0,146 (khe 0,028). Từ trên xuống:

| # | y (đáy) | Nền / viền | Tên (đậm 7,8 pt, tại (0,028; y + 0,0826)) | Số kênh (đậm 6,6 pt, **căn phải** tại (0,425; y + 0,0826), màu = viền) | Mô tả 1 dòng (6,2 pt, `#333333`, tại (0,028; y + 0,0354)) |
|---|---|---|---|---|---|
| 1 | 0,805 | `#D8E4F0` / `#4E79A7` | `Routing` | `5 channels` | `validity, hops, rank, parent change` |
| 2 | 0,659 | `#DDEED8` / `#59A14F` | `Link to parent` | `12 channels` | `RSSI, SNR, PDR, ETX, retries, delay` |
| 3 | 0,513 | `#FCE3C8` / `#F28E2B` | `Traffic` | `20 channels` | `packets, queues, MAC retries, load` |
| 4 | 0,367 | `#EBDDEA` / `#B07AA1` | `Energy` | `11 channels` | `SOC, TX/RX/idle energy, harvesting, airtime` |
| 5 | 0,221 | `#E8DFD0` / `#8C6D46` | `Environment` | `10 channels` | `temperature, humidity, pH, EC, light, hour` |

Mỗi hộp có **thanh màu đặc ở mép trái**: hình chữ nhật `(0; y; 0,011; 0,118)` màu đậm của view, nằm đè lên viền trái.

**Hộp ghi chú dưới cùng:** `(0,00; 0,012; 0,44; 0,085)`, bo 0,012, nền `#F4F4F4`, viền `#999999` (0,7). Chữ hai dòng, 6,0 pt, căn trái tại (0,014; 0,0545): `join key: (node, 5-min interval)` / `labels: routing (CB, INT, LD, NF) + energy (BD)`.

## 4. Nửa (b): đồ thị năm nút

Năm nút là các hộp `w = 0,185`, `h = 0,085`, bo 0,012, viền **1,3** pt, nền/viền theo view, tên đậm 7,6 pt ở giữa. Tâm hộp:

| Nút | Tâm (x, y) | Hộp (x, y) góc dưới-trái |
|---|---|---|
| Environment | (0,625; 0,800) | (0,5325; 0,7575) |
| Energy | (0,895; 0,800) | (0,8025; 0,7575) |
| Routing | (0,760; 0,500) | (0,6675; 0,4575) |
| Link | (0,625; 0,190) | (0,5325; 0,1475) |
| Traffic | (0,895; 0,190) | (0,8025; 0,1475) |

Bố cục: hàng trên Environment (trái) – Energy (phải); giữa Routing (đặt giữa hai cột); hàng dưới Link (trái) – Traffic (phải) — hình ngũ giác dẹt có Routing là trung tâm.

### Mũi tên (đầu mũi tên đặc, ms 7)

| # | Ý nghĩa | Từ → Đến | Màu, độ dày | Nhãn (cỡ chữ, nền trắng che mũi tên) |
|---|---|---|---|---|
| 1 | môi trường → năng lượng (ánh sáng quyết định thu năng lượng) | (0,7225; 0,800) → (0,7975; 0,800) | `#8C6D46`, **1,8** | `light drives harvesting / (r = 0.99)` 6,2 pt, màu `#8C6D46`, tâm (0,76; 0,905) |
| 2 | năng lượng → định tuyến | (0,855; 0,7525) → (0,805; 0,5475) | `#222222`, 1,1 | `residual energy / in parent choice` tâm (0,858; 0,655) |
| 3 | định tuyến ↔ link (**hai đầu mũi tên**) | (0,670; 0,2375) → (0,715; 0,4525) | `#222222`, 1,1 | `chosen parent ↔ / link metrics` tâm (0,655; 0,345) |
| 4 | định tuyến ↔ traffic (**hai đầu**) | (0,850; 0,2375) → (0,805; 0,4525) | `#222222`, 1,1 | `route ↔ / forwarding load` tâm (0,875; 0,345) |
| 5 | traffic → năng lượng (đường thẳng đứng sát mép phải) | (0,970; 0,2375) → (0,970; 0,7525) | `#222222`, 1,1 | `TX/RX / energy` 6,0 pt, tâm (0,972; 0,500) |
| 6 | môi trường → định tuyến (**yếu**) | (0,625; 0,7525) → (0,700; 0,5475) | `#999999`, 1,0, **nét đứt** `(3 chấm, 2 trống)` | `weak: |r| ≤ 0.04 / with routing, link, / traffic` 5,9 pt, `#777777`, tâm (0,600; 0,655) |

Nhãn mũi tên cỡ 6,2 pt (trừ khi ghi khác), màu `#333333`, dòng đôi, kèm nền trắng (độ đục 0,95, đệm 0,8) để che đường nối.

Dòng chú giải đáy nửa (b): `Solid: mechanisms of the simulator; dashed: measured coupling.`, 6,0 pt, `#555555`, căn trái và căn đáy tại (0,53; 0,012).

## 5. Kiểm tra khi vẽ xong

1. (a) có năm hộp xếp dọc đúng thứ tự Routing, Link, Traffic, Energy, Environment; thanh màu đặc ở mép trái mỗi hộp; số kênh 5 + 12 + 20 + 11 + 10 = 58.
2. (b) có đúng sáu mũi tên: năm nét liền (ba mũi tên một đầu: 1, 2, 5; hai mũi tên hai đầu: 3, 4) và một nét đứt xám (6); mũi tên dày nhất là 1 (màu nâu).
3. Mũi tên 5 chạy dọc mép phải từ Traffic lên Energy, đi **ngoài** mép hộp Routing.
4. Nhãn mũi tên có nền trắng đè lên đường nối.
