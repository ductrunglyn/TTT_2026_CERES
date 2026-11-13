# F09 — Toán tử cây định tuyến (cây ở `t` và `t+1`, hai ma trận support)

Hình trong bài: `Paper_CERES/figures/F09_tree_operator.pdf`. Mã: `Paper_CERES/figure_src/f09_tree_operator.py` (gọi `routing_supports` trong `CERES/data/graph.py`). Quy ước chung: [README.md](README.md).

## 1. Ý hình

Một mạng đồ chơi (1 sink + 6 nút) cho thấy cách cây định tuyến của từng bước được đổi thành hai ma trận truyền, `A^up_t` (con → cha) và `A^down_t` (cha → con), và các ma trận đổi theo khi một nút đổi cha giữa `t` và `t+1`. Bốn panel, trái sang phải:

- **(a)** cây tại `t`; **(b)** cây tại `t+1`, nút 4 đổi cha từ 1 sang 2 (mũi tên đỏ cam);
- **(c)** hai ma trận `A^up_t` (trên) và `A^down_t` (dưới) tại `t`; **(d)** hai ma trận tại `t+1`.

## 2. Khung và lưới

Hình `6,4 × 3,0` in (≈ 461 × 216 pt). Lưới 2 hàng × 4 cột (`GridSpec`), `width_ratios = [1,15; 1,15; 1; 1]`, `wspace = 0,35`, `hspace = 0,55`; lề: trái 0,01, phải 0,995, trên 0,82, dưới 0,07 (phân số của hình, gốc dưới-trái). Kết quả (tính ra phân số hình):

| Panel | x từ → đến | y từ → đến | Ghi chú |
|---|---|---|---|
| (a) cột 0 | 0,010 → 0,219 | 0,070 → 0,820 (chiếm **cả hai hàng**) | cây tại `t` |
| (b) cột 1 | 0,287 → 0,496 | 0,070 → 0,820 (cả hai hàng) | cây tại `t+1` |
| (c) trên | 0,564 → 0,745 | 0,526 → 0,820 | `A^up_t` |
| (c) dưới | 0,564 → 0,745 | 0,070 → 0,364 | `A^down_t` |
| (d) trên | 0,814 → 0,995 | 0,526 → 0,820 | `A^up_{t+1}` |
| (d) dưới | 0,814 → 0,995 | 0,070 → 0,364 | `A^down_{t+1}` |

Tiêu đề: `(a) Routing tree at t` và `(b) Tree at t+1` (đậm 8,8 pt) đặt **trên** panel, căn trái theo khung panel. `(c) Supports at t` (đậm 8,8 pt) căn giữa tại (0,665; 0,99) và `(d) At t+1` tại (0,90; 0,99), tính theo phân số hình. Dòng chú thích cuối hình: `rows: sending node, columns: receiving node (sink has no row or column)`, 6,4 pt, `#555555`, căn giữa tại (0,78; 0,015). Dòng `node 4 changes parent`: 7,2 pt, `#D55E00`, căn giữa tại (0,355; 0,045).

## 3. Panel (a) và (b): cây mạng đồ chơi

Trong mỗi panel, khung vẽ là `x ∈ [−0,08; 1,08]`, `y ∈ [0,05; 1,05]`, không trục. Toạ độ nút trong khung đó:

| Nút | (x, y) | Cha tại `t` | Cha tại `t+1` | Trọng số cạnh ω |
|---|---|---|---|---|
| sink | (0,50; 0,92) | — | — | — |
| 1 | (0,18; 0,62) | sink | sink | 0,9 |
| 2 | (0,82; 0,62) | sink | sink | 0,6 |
| 3 | (0,05; 0,22) | 1 | 1 | 0,8 |
| 4 | (0,32; 0,22) | 1 | **2** | 0,5 |
| 5 | (0,68; 0,22) | 2 | 2 | 0,7 |
| 6 | (0,95; 0,22) | 2 | 2 | 0,4 |

Bố cục là hai tầng dưới sink: tầng giữa gồm nút 1 (trái), nút 2 (phải); tầng đáy gồm bốn nút 3, 4, 5, 6 từ trái sang phải.

**Ký hiệu nút.** Sink: ô vuông đen (s = 90), nhãn `sink` 7 pt đặt cạnh phải (+0,08; 0). Nút cảm biến: hình tròn `#4E79A7`, đường kính ≈ 14,5 pt (s = 210), viền trắng 0,8 pt, số nút `1…6` chữ trắng đậm 7,5 pt ở giữa.

**Cạnh (mũi tên con → cha).** Màu navy `#08306B`, độ dày `0,8 + 2,2·ω` pt (nên cạnh ω = 0,9 dày ≈ 2,8 pt, ω = 0,4 ≈ 1,7 pt), đầu mũi tên tam giác ms 7, đầu và đuôi cách tâm nút 7 pt. Ở panel (b) cạnh của nút 4 (nay đi tới nút 2) vẽ **màu `#D55E00`** thay vì navy (dày như cũ: ω = 0,5 → 1,9 pt); cạnh cũ 4 → 1 bị bỏ.

**Nhãn trọng số.** Ngay cạnh điểm giữa mỗi cạnh, dịch ngang 0,045 theo phía của nút con so với cha (nút bên trái cha → dịch sang phải của điểm giữa, ngược lại sang trái; công thức `mx + 0,045·sign(x_con − x_cha)`), chữ 6,6 pt `#555555` định dạng 1 chữ số thập phân (`0.9`, `0.6`, …) trên nền trắng để che mũi tên.

## 4. Panel (c) và (d): hai ma trận support

Mỗi ô là một lưới 6 × 6 (hàng = nút gửi 1…6 từ trên xuống, cột = nút nhận 1…6 từ trái sang), bảng màu `Blues` với `vmin = 0`, `vmax = 1` (0 = gần trắng `#F7FBFF`, 0,44 = xanh lam nhạt vừa). Nhãn chỉ số 1…6 ở **trên** (6,5 pt) và ở trái; không vẽ đường kẻ ô và khung viền. Mỗi ô khác 0 ghi giá trị bỏ chữ số 0 đứng đầu (`.35`) cỡ 5,8 pt; chữ **trắng** nếu giá trị > 0,45, ngược lại `#222222` (trong hình cả 6 giá trị lớn nhất đều ≤ 0,44 nên mọi chữ đều đen). Ô bằng 0 để trống không ghi gì.

Quy tắc tính (đã kiểm bằng `routing_supports`): `A_up[i, j] = ω_i / (Σ_{i'} ω_{i'} · 1[cha(i') = j] + 1)` nếu cha(i) = j ≠ sink, 0 nếu khác; `A_down[j, i] = ω_i / (ω_i + 1)` nếu cha(i) = j ≠ sink (mỗi nút chỉ có một cha nên tổng cột chỉ có một số hạng), 0 nếu khác. Giá trị (hàng i, cột j), làm tròn 2 chữ số:

**Tại `t` (panel c).**

`A^up_t` (khác 0):

| hàng (nút gửi) | cột (nút nhận) | giá trị |
|---|---|---|
| 3 | 1 | 0,35 |
| 4 | 1 | 0,22 |
| 5 | 2 | 0,33 |
| 6 | 2 | 0,19 |

`A^down_t` (khác 0):

| hàng | cột | giá trị |
|---|---|---|
| 1 | 3 | 0,44 |
| 1 | 4 | 0,33 |
| 2 | 5 | 0,41 |
| 2 | 6 | 0,29 |

**Tại `t+1` (panel d, nút 4 đổi cha 1 → 2).**

`A^up_{t+1}`:

| hàng | cột | giá trị |
|---|---|---|
| 3 | 1 | 0,44 |
| 4 | 2 | 0,19 |
| 5 | 2 | 0,27 |
| 6 | 2 | 0,15 |

`A^down_{t+1}`:

| hàng | cột | giá trị |
|---|---|---|
| 1 | 3 | 0,44 |
| 2 | 4 | 0,33 |
| 2 | 5 | 0,41 |
| 2 | 6 | 0,29 |

Hàng/cột của sink không có (ma trận chỉ 6 × 6); cạnh nút 1 và 2 tới sink không xuất hiện trong ma trận.

**Nhãn trục.** Chỉ panel (c) có nhãn bên trái: `A^up_t` (trên) và `A^down_t` (dưới), cỡ 8,5 pt, ngang, căn phải sát lưới. Panel (d) không có nhãn, vì tiêu đề `(d) At t+1` đã đủ nghĩa (hai ô tương ứng hàng trên/dưới của (c)).

## 5. Mũi tên

Hình này không có mũi tên "ngoài": chỉ có các mũi tên cây trong (a), (b), và khác biệt màu đỏ cam ở (b). Ý nghĩa liên hệ giữa (a)→(c) và (b)→(d) được truyền đạt bằng vị trí (cùng cột), không vẽ mũi tên.

## 6. Kiểm tra khi vẽ xong

1. (a) và (b) giống nhau trừ cạnh của nút 4: navy ở (a), đỏ cam ở (b), kèm dòng `node 4 changes parent` bên dưới (b).
2. Ở (c), ô không rỗng đúng 4 ô của `A^up_t` (cột 1, 2) và 4 ô của `A^down_t` (hàng 1, 2).
3. Ở (d), dòng nút 4 của `A^up` chuyển từ cột 1 sang cột 2; hàng `A^down` thay đổi: ô (1,4) biến mất, ô (2,4) xuất hiện.
4. Các giá trị ô đều < 0,5 vì phép chuẩn hoá chia thêm +1.
