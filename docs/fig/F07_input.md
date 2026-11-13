# F07 — Thiết kế đầu vào (bốn cột: bản ghi thô → view nút–thời gian → đồ thị biến đổi → đầu vào mạng)

Hình trong bài: `Paper_CERES/figures/F07_input.pdf` (mục CERES, phần thiết kế đầu vào). Mã: `Paper_CERES/figure_src/f07_input.py`. Quy ước toạ độ, màu: [README.md](README.md).

## 1. Ý hình

Kể đường đi từ sáu bảng dữ liệu thô của bộ AIRC-LABWSN tới bốn tensor đưa vào mạng:

1. **Raw records:** sáu tệp CSV (năm bảng gắn với năm view và `node_metadata`).
2. **Typed node-time views:** tại mỗi bước `t`, ghép thành ma trận `X^net_t` (40 nút × 48 kênh, chia thành 4 cụm kênh theo view) và `X^env_t` (40 nút × 10 kênh).
3. **Time-varying graph:** đồ thị mà mạng truyền thông tin trên đó: ba loại support (tĩnh theo khoảng cách, học được, và cây định tuyến tại bước `t`).
4. **Network input:** bốn tensor cuối: `X^net`, `X^env`, `π` (id cha của mỗi nút), `A^dist`.

## 2. Khung

Hình `6,4 × 4,3` in; khung `x ∈ [0, 1]`, `y ∈ [0, 1]`; 1 đơn vị x = 357 pt, 1 đơn vị y = 238 pt. Nền trắng.

Bốn tiêu đề cột, chữ đậm 8,6 pt, căn **trên-trái**:

| Tiêu đề | Vị trí (x, y trên cùng) |
|---|---|
| `1  Raw records` | (0,000; 1,000) |
| `2  Typed node-time views` | (0,225; 1,000) |
| `3  Time-varying graph` | (0,225; 0,505) |
| `4  Network input` | (0,800; 1,000) |

Bố cục: cột 1 (x 0–0,185) xếp dọc sáu bảng; cột 2 phía trên (x 0,235–0,63, y 0,62–0,92) chứa hai ma trận màu, cột 2 phía dưới (x 0,235–0,50, y 0,035–0,435) chứa đồ thị cục bộ cùng chú giải ba support ở bên phải (x 0,515–0,75); cột 4 (x 0,775–1,0) xếp dọc bốn hộp tensor.

## 3. Cột 1 — sáu bảng thô

Sáu hộp cùng cỡ `w = 0,185`, `h = 0,085`, `x = 0`, bo 0,01, viền 1,0; chữ giữa hộp, 6,6 pt, ghi nguyên tên tệp (có dấu gạch dưới `_`, ví dụ `link_quality`). Từ trên xuống, bước dọc 0,155:

| # | Chữ | y (đáy hộp) | Tâm y | Nền | Viền |
|---|---|---|---|---|---|
| 1 | `link_quality` | 0,870 | 0,9125 | `#DDEED8` | `#59A14F` |
| 2 | `traffic_congestion` | 0,715 | 0,7575 | `#FCE3C8` | `#F28E2B` |
| 3 | `energy` | 0,560 | 0,6025 | `#EBDDEA` | `#B07AA1` |
| 4 | `environment_data` | 0,405 | 0,4475 | `#E8DFD0` | `#8C6D46` |
| 5 | `routing_timeseries` | 0,250 | 0,2925 | `#D8E4F0` | `#4E79A7` |
| 6 | `node_metadata` | 0,095 | 0,1375 | `#EFEFEF` | `#777777` |

Màu nền/viền chính là màu view (bảng màu README); `node_metadata` màu xám vì không thuộc view nào.

## 4. Cột 2 phía trên — hai ma trận `X^net_t`, `X^env_t`

Mỗi ma trận là một ảnh nhiệt: **40 hàng (nút) × số kênh cột**, thang màu `RdBu_r` (đỏ = dương, xanh = âm), giá trị cắt ở ±3, độ trong suốt 0,92. Dữ liệu minh hoạ là ảnh chụp thật ở một bước của khối A (`t = 59770`) sau chuẩn hoá, nhưng khi vẽ lại bạn chỉ cần một mẫu ngẫu nhiên trông tương tự (phần lớn ô nhạt, vài hàng/cột đậm).

| Thành phần | Vị trí (x, y, w, h) |
|---|---|
| Khối `X^net` (4 cụm kênh nối liền) | x 0,235 → 0,535 (rộng 0,300), y 0,625 → 0,880 (cao 0,255) |
| Khối `X^env` | x 0,551 → 0,626 (rộng 0,075), y 0,625 → 0,880 |

`X^net` chia thành bốn cụm theo tỉ lệ số kênh 5 : 12 : 20 : 11 (tổng 48), từ trái sang phải:

| Cụm | Rộng (đơn vị x) | Thanh tiêu đề (màu đậm của view, chữ trắng đậm) |
|---|---|---|
| routing | 0,03125 | `rt` (5,6 pt) |
| link | 0,07500 | `link` (6,2 pt) |
| traffic | 0,12500 | `traffic` (6,2 pt) |
| energy | 0,06875 | `energy` (6,2 pt) |

Mỗi thanh tiêu đề là hình chữ nhật cao 0,034 (y 0,886 → 0,920), đặt ngay trên cụm, rộng bằng cụm trừ 0,002 (để có khe trắng giữa các cụm). Khối `X^env` có thanh tiêu đề màu `#8C6D46` với chữ `env` trắng đậm, cùng độ cao.

Các chữ đi kèm:

| Chữ | Cỡ | Vị trí |
|---|---|---|
| `X^net_t: 40 nodes × 48 channels` | 7,4 pt | tâm (0,385; 0,595) |
| `X^env_t` | 7,4 pt | tâm (0,5885; 0,595) |
| `nodes` (xoay 90°, xám `#555555`) | 7,0 pt | căn phải tại (0,227; 0,7525) |
| Hai dòng chú giải: `channels: 5 + 12 + 20 + 11 (network), 10 (environment); link channels describe the edge n→π_t(n);` / `log(1+x) and z-score on block-A training steps; missing values → 0` | 6,0 pt, `#333333` | căn trái tại (0,235; 0,540), hai dòng |

## 5. Cột 2 phía dưới — đồ thị cục bộ

**Khung đồ thị:** hộp (0,235; 0,035; 0,265; 0,400), bo 0,01, nền `#FBFBFB`, viền `#BBBBBB` (0,6).

**Nội dung** (lấy một nút `n` có ≥ 2 con và đã có ông bà): một mạng nhỏ 8–9 nút trong vùng lân cận, các nút đặt theo toạ độ vật lý (x_m, y_m) thu nhỏ vào khung (chừa lề 0,035 mọi phía):

- **Nút `n`**: chấm cam đỏ `#D55E00`, to hơn (s = 64), viền trắng; nhãn `n` đậm 8,5 pt cùng màu, đặt lệch phải-dưới (+0,016; −0,014) so với chấm.
- **Cha `π_t(n)`**: chấm xanh `#4E79A7` (s = 40), nhãn `π_t(n)` 7,2 pt lệch phải-trên (+0,016; +0,012).
- **Ông bà**: nút xanh `#4E79A7`, hoặc **ô vuông đen** (s = 42) nếu ông bà là sink. Trong hình hiện tại là sink, đặt ở góc dưới-trái.
- **Các con của `n`** (2 hoặc 3 chấm) và **1–2 anh/chị em** (cùng cha): chấm xanh `#4E79A7`.
- **Cạnh vật lý** (cặp nút cách nhau ≤ 25 m): đoạn thẳng xám `#CFCFCF`, 0,8 pt, nằm **dưới** mọi thứ khác (z thấp).
- **Cạnh cây định tuyến**: mũi tên navy `#08306B`, 1,4 pt, ms 7, đi **từ con đến cha** (con → `n`, `n` → cha, anh/chị em → cha, cha → ông bà), đầu mũi tên cách chấm 3,4 pt.

Khi vẽ lại không bắt buộc đúng vị trí thật; cần giữ: `n` ở giữa, cha phía "dưới" (gần sink), con phía "trên" toả ra, sink ở góc, mọi mũi tên hướng về sink.

**Chú giải ba support** (bên phải đồ thị), ba hàng ở `y = 0,385; 0,270; 0,155`:

| Hàng | Đoạn mẫu (x 0,515 → 0,55) | Tên (đậm 7,4 pt, x = 0,56) | Mô tả (6,5 pt, `#444444`, ngay dưới tên, y − 0,03) |
|---|---|---|---|
| 1 | `#BDBDBD`, 1,8 pt, **liền** | `A^dist` | `static, ≤ 25 m` |
| 2 | `#B07AA1`, 1,8 pt, **chấm** (`:`) | `A^adp` | `learned` |
| 3 | `#08306B`, 2,0 pt, **liền** | `A^up_t`, `A^down_t` | `routing tree at t` |

## 6. Cột 4 — bốn tensor đầu vào

Bốn hộp trắng cùng cỡ `x = 0,775`, `w = 0,225`, `h = 0,105`, bo 0,01, **viền 1,3 pt**. Mỗi hộp có tên đậm 8 pt tại `(x + 0,014; y + 0,069)` và hình dạng tensor 6,4 pt, `#333333`, tại `(x + 0,014; y + 0,027)`:

| Hộp | y (đáy) | Viền | Tên | Hình dạng |
|---|---|---|---|---|
| 1 | 0,795 | `#F28E2B` (cam) | `X^net` | `B × W × 40 × 48` |
| 2 | 0,655 | `#8C6D46` (nâu) | `X^env` | `B × W × 40 × 10` |
| 3 | 0,345 | `#4E79A7` (xanh) | `π` | `B × W × 40 (parent ids)` |
| 4 | 0,205 | `#999999` (xám) | `A^dist` | `40 × 40 (static)` |

Giải thích ký hiệu để chú thích hình: `B` kích thước lô, `W` độ dài cửa sổ thời gian, 40 nút cảm biến (sink không có hàng riêng); `π_{b,t,n}` nhận `−1` (không tuyến), `0` (cha là sink) hoặc `1…40` (id cha).

## 7. Mũi tên

Tất cả đầu mũi tên đặc, ms 5–6, độ dày 0,8–0,9 pt.

### Cột 1 → cột 2

Năm mũi tên từ cạnh phải các bảng (x = 0,188) về điểm gần mép trái của ma trận (x = 0,213), màu = màu đậm của view nguồn, độ dày 0,8:

| Nguồn (tâm y) | Điểm đích như đang vẽ | Ghi chú |
|---|---|---|
| `link_quality` (0,9125) | (0,213; 0,850) | |
| `traffic_congestion` (0,7575) | (0,213; 0,7575) | |
| `energy` (0,6025) | (0,213; 0,655) | |
| `environment_data` (0,4475) | (0,213; 0,655) | như đang vẽ: đáp vào mép trái khối `X^net`; **nên** vào khối `X^env` |
| `routing_timeseries` (0,2925) | (0,213; 0,655) | |

Theo nghĩa kênh: `link_quality` → cụm link; `traffic_congestion` → cụm traffic; `energy` → cụm energy; `routing_timeseries` → cụm routing; `environment_data` → `X^env`. Các mũi tên "như đang vẽ" gom về một dải hẹp ở mép trái, ngụ ý "ghép các bảng thành một ma trận"; khi vẽ lại có thể cho mỗi mũi tên đáp đúng cụm (đúng hơn) nếu có chỗ.

### Cột 1 → khung đồ thị

| Từ → Đến | Toạ độ | Màu, độ dày |
|---|---|---|
| `routing_timeseries` → khung đồ thị (cong, độ cong +0,25) | (0,188; 0,2625) → (0,231; 0,365) | `#4E79A7`, 0,9, ms 6 |
| `node_metadata` → khung đồ thị (thẳng) | (0,188; 0,1375) → (0,231; 0,155) | `#777777`, 0,9, ms 6 |

`routing_timeseries` cung cấp **cây** (cha mỗi nút ở mỗi bước); `node_metadata` cung cấp **toạ độ nút** để dựng `A^dist` và đặt nút trong hình.

### Cột 2 → cột 4

Bốn mũi tên xám `#777777`, 0,9, ms 6, thẳng:

| Từ → Đến | Toạ độ |
|---|---|
| ma trận (mép phải `X^env`, hàng trên) → hộp `X^net` | (0,630; 0,850) → (0,771; 0,848) |
| ma trận (mép phải `X^env`, hàng dưới) → hộp `X^env` | (0,630; 0,655) → (0,771; 0,708) |
| chú giải support (hàng `A^up/A^down`) → hộp `π` | (0,720; 0,300) → (0,771; 0,398) |
| chú giải support (hàng `A^dist`) → hộp `A^dist` | (0,720; 0,170) → (0,771; 0,258) |

**Như đang vẽ**, mũi tên tới hộp `X^net` bắt đầu ở mép phải khối `env`, vì khối `env` che đường đi từ khối `X^net`. **Nên vẽ:** mũi tên tới hộp `X^net` xuất phát từ mép phải khối `X^net` (x = 0,535) đi vòng trên đầu khối `env` (hoặc xuất phát từ thanh tiêu đề), mũi tên tới hộp `X^env` xuất phát từ mép phải khối `env`.

## 8. Kiểm tra khi vẽ xong

1. Cột 1 có đúng sáu hộp; năm hộp mang màu view, hộp cuối `node_metadata` xám.
2. Hai ma trận có bốn thanh màu (routing/link/traffic/energy) cho `X^net` và một thanh nâu cho `X^env`; độ rộng cụm tỉ lệ 5 : 12 : 20 : 11.
3. Đồ thị cục bộ: duy nhất một chấm cam đỏ (`n`), một hình vuông đen (sink), mũi tên navy luôn hướng về sink, cạnh xám mảnh bên dưới.
4. Chú giải ba support: xám liền / tím chấm / navy liền.
5. Cột 4: bốn hộp viền màu đúng (cam, nâu, xanh, xám), hình dạng tensor ghi rõ.
