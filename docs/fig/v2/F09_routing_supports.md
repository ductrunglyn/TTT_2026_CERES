# F09 (v2) — Từ cây định tuyến đến hai ma trận support

Bản vẽ draw.io: [drawio/F09_routing_supports.drawio](drawio/F09_routing_supports.drawio). Bản này **thay** `../F09_tree_operator.md`. Code: `data/graph.py:45–61` (`routing_supports`), `models/ceres.py:44–49, 172–175`.

## 1. Cách đọc hình

Sáu ô: **a, b** hai cây tại `t` và `t+1`; **c** cách tạo ma trận; **d, e** hai ma trận ở hai thời điểm; **f** một bước lan truyền với số liệu thật. Mạng đồ chơi: sink + 6 nút (cây hai tầng).

## 2. Logic thật của code

- **Vào:** `π ∈ Z^{B×W×N}` (−1 không tuyến, 0 sink, 1…N nút cha) và `ω ∈ (0,1)^{B×W×N}` (trọng số cạnh lên cha của từng nút, `σ(Conv1×1(32→1)(h_link))`).
- **Ma trận thô** `A[n, π(n)−1] = ω_n` nếu `π(n) ≥ 1`; nếu cha là **sink** hoặc **không có tuyến**, nút đó **không có ô nào**.
- **`A_up[i, j] = A[i, j] / (Σ_{i′} A[i′, j] + 1)`** — chia mỗi **cột** cho (tổng trọng số vào cột + 1): "trung bình có trọng số các con, làm trơn bằng +1". Ví dụ cột 1 (cha 1, hai con 3 và 4): `0,8/(0,8+0,5+1) = 0,35`, `0,5/2,3 = 0,22`.
- **`A_down = Aᵀ` chuẩn hoá cột theo cùng quy tắc.** Mỗi nút chỉ có một cha nên cột `i` của `Aᵀ` chỉ có một số: `A_down[π(i)−1, i] = ω_i/(ω_i + 1)` (ví dụ nút 3: `0,8/1,8 = 0,44`).
- **Dùng:** `x′_w = Σ_v x_v·A[v, w]` tại từng bước `t`. Với `A_up`: **cha nhận** tổng có trọng số các con. Với `A_down`: **con nhận** `ω/(ω+1)` lần giá trị của cha. Nút nối thẳng với sink (1, 2) **không nhận gì** qua `A_down`; sink không có hàng/cột nên **không phát hay nhận**; nút không có tuyến cô lập.
- Mỗi bước `t` có một cặp ma trận riêng (chiều `T` của `A_up`, `A_down`); lúc `t+1` nút 4 đổi cha 1 → 2 thì **cột 1 mất nút 4, cột 2 nhận thêm nút 4**, và các trọng số trong hai cột đổi (do chia lại).

## 3. Số liệu (kiểm bằng code, `ω = [0,9; 0,6; 0,8; 0,5; 0,7; 0,4]`)

**Tại `t`** (cha: 3→1, 4→1, 5→2, 6→2):

| Ma trận | Ô khác 0 (hàng i, cột j) = giá trị |
|---|---|
| `A_up` | (3,1)=0,35; (4,1)=0,22; (5,2)=0,33; (6,2)=0,19 |
| `A_down` | (1,3)=0,44; (1,4)=0,33; (2,5)=0,41; (2,6)=0,29 |

**Tại `t+1`** (cha: 3→1, 4→**2**, 5→2, 6→2):

| Ma trận | Ô khác 0 |
|---|---|
| `A_up` | (3,1)=0,44; (4,2)=0,19; (5,2)=0,27; (6,2)=0,15 |
| `A_down` | (1,3)=0,44; (2,4)=0,33; (2,5)=0,41; (2,6)=0,29 |

**Một bước lan truyền** (đặc trưng ví dụ của 6 nút `x = [0,2; 0,3; 1,0; 0,6; 0,8; 0,4]`):

| | Nút 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| `x` | 0,20 | 0,30 | 1,00 | 0,60 | 0,80 | 0,40 |
| `x A_up` tại `t` | **0,478** | **0,343** | 0 | 0 | 0 | 0 |
| `x A_down` tại `t` | 0 | 0 | **0,089** | **0,067** | **0,124** | **0,086** |
| `x A_up` tại `t+1` | 0,444 | 0,392 | 0 | 0 | 0 | 0 |
| `x A_down` tại `t+1` | 0 | 0 | 0,089 | 0,100 | 0,124 | 0,086 |

(Ví dụ: `0,478 = 1,0·0,348 + 0,6·0,217`; `0,089 = 0,2·0,444`.)

## 4. Khác biệt so với bản cũ

1. Thêm ô **c**: đường ống `link stem → σ → ω`, `π`, và các bước tạo `A_up`, `A_down` (chia cột, chuyển vị).
2. Thêm ô **f**: ví dụ lan truyền có số.
3. Ô nhiệt đổi sang màu **ô tô đậm** theo giá trị, kèm **viền cam** ở các ô thay đổi giữa `t` và `t+1`.
4. Ghi rõ sink và nút không tuyến không có ô trong ma trận.

## Bảng khối và mũi tên

Toạ độ px trên canvas `1600 × 1040`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| Fa | khung | 20 | 20 | 420 | 470 | `#F7F9FC` | `#C8D3E3` |  |  |
| Fb | khung | 460 | 20 | 420 | 470 | `#F7F9FC` | `#C8D3E3` |  |  |
| Fc | khung | 900 | 20 | 680 | 470 | `#FBF8F3` | `#E0D5C3` |  |  |
| Fd | khung | 20 | 510 | 420 | 510 | `#FFFFFF` | `#CCCCCC` |  |  |
| Fe | khung | 460 | 510 | 420 | 510 | `#FFFFFF` | `#CCCCCC` |  |  |
| Ff | khung | 900 | 510 | 680 | 510 | `#F7FAF7` | `#C6D8C6` |  |  |
| ha | chữ (30 px, đậm) | 40 | 30 | | | | `#222222` | | `a  cây tại t` |
| hb | chữ (30 px, đậm) | 480 | 30 | | | | `#222222` | | `b  cây tại t+1` |
| hc | chữ (30 px, đậm) | 920 | 30 | | | | `#222222` | | `c  từ cây ra ma trận` |
| hd | chữ (30 px, đậm) | 40 | 520 | | | | `#222222` | | `d  support tại t` |
| he | chữ (30 px, đậm) | 480 | 520 | | | | `#222222` | | `e  support tại t+1` |
| hf | chữ (30 px, đậm) | 920 | 520 | | | | `#222222` | | `f  một bước lan truyền` |
| Aw1 | chữ (22 px) | 107 | 153 | | | | `#555555` | | `0.9` |
| Aw2 | chữ (22 px) | 297 | 153 | | | | `#555555` | | `0.6` |
| Aw3 | chữ (22 px) | 42 | 303 | | | | `#555555` | | `0.8` |
| Aw4 | chữ (22 px) | 159 | 303 | | | | `#555555` | | `0.5` |
| Aw5 | chữ (22 px) | 245 | 303 | | | | `#555555` | | `0.7` |
| Aw6 | chữ (22 px) | 362 | 303 | | | | `#555555` | | `0.4` |
| Asink | hộp | 200 | 70 | 40 | 40 | `#111111` | `#111111` |  |  — sink |
| An1 | tròn (tâm) | 118 | 214 | r=24 | | `#4E79A7` | `white` |  | `1` |
| An2 | tròn (tâm) | 322 | 214 | r=24 | | `#4E79A7` | `white` |  | `2` |
| An3 | tròn (tâm) | 76 | 380 | r=24 | | `#4E79A7` | `white` |  | `3` |
| An4 | tròn (tâm) | 162 | 380 | r=24 | | `#4E79A7` | `white` |  | `4` |
| An5 | tròn (tâm) | 278 | 380 | r=24 | | `#4E79A7` | `white` |  | `5` |
| An6 | tròn (tâm) | 364 | 380 | r=24 | | `#4E79A7` | `white` |  | `6` |
| Bw1 | chữ (22 px) | 547 | 153 | | | | `#555555` | | `0.9` |
| Bw2 | chữ (22 px) | 737 | 153 | | | | `#555555` | | `0.6` |
| Bw3 | chữ (22 px) | 482 | 303 | | | | `#555555` | | `0.8` |
| Bw4 | chữ (22 px) | 613 | 303 | | | | `#555555` | | `0.5` |
| Bw5 | chữ (22 px) | 685 | 303 | | | | `#555555` | | `0.7` |
| Bw6 | chữ (22 px) | 802 | 303 | | | | `#555555` | | `0.4` |
| Bsink | hộp | 640 | 70 | 40 | 40 | `#111111` | `#111111` |  |  — sink |
| Bn1 | tròn (tâm) | 558 | 214 | r=24 | | `#4E79A7` | `white` |  | `1` |
| Bn2 | tròn (tâm) | 762 | 214 | r=24 | | `#4E79A7` | `white` |  | `2` |
| Bn3 | tròn (tâm) | 516 | 380 | r=24 | | `#4E79A7` | `white` |  | `3` |
| Bn4 | tròn (tâm) | 602 | 380 | r=24 | | `#4E79A7` | `white` |  | `4` |
| Bn5 | tròn (tâm) | 718 | 380 | r=24 | | `#4E79A7` | `white` |  | `5` |
| Bn6 | tròn (tâm) | 804 | 380 | r=24 | | `#4E79A7` | `white` |  | `6` |
| chg | chữ (24 px, đậm) | 520 | 440 | | | | `#D55E00` | | `nút 4 đổi cha: 1 → 2` |
| badge_L | tròn (tâm) | 944 | 120 | r=14 | | `#59A14F` | `white` | I22 | `L` — token stem LINK (B,32,N,W) |
| gate | hộp | 990 | 90 | 120 | 60 | `white` | `#59A14F` | I03 + I05 σ | `1×1 · σ` — Conv1×1(32→1) rồi sigmoid |
| om | khối tensor (dày 10) | 1140 | 100 | 60 | 40 | `#EAF4E7` | `#59A14F` |  |  — ω ∈ (0,1): (B,W,N) |
| om_t | chữ (28 px, đậm) | 1150 | 150 | | | | `#222222` | | `ω` |
| pi | khối tensor (dày 8) | 1140 | 190 | 60 | 40 | `#D8E4F0` | `#4E79A7` |  |  — π: (B,W,N) |
| pi_t | chữ (28 px, đậm) | 1150 | 240 | | | | `#222222` | | `π` |
| place | hộp | 1270 | 110 | 200 | 80 | `white` | `#08306B` | I15 cây | `ω → [con, cha]` — A[n, π(n)−1] = ω_n; sink và −1 ⇒ không có ô |
| Mraw | hộp | 1270 | 260 | 100 | 100 | `white` | `#555555` | I14b ma trận 6×6 |  — A thô: ω đặt tại [con, cha] |
| t_raw | chữ (22 px) | 1272 | 366 | | | | `#222222` | | `A thô` |
| Mup | hộp | 1470 | 260 | 100 | 100 | `white` | `#08306B` | I14b |  — A_up |
| t_up | chữ (22 px, đậm) | 1472 | 366 | | | | `#08306B` | | `A_up` |
| MrawT | hộp | 1270 | 396 | 100 | 84 | `white` | `#555555` | I14b |  — A^T (con↔cha đổi chỗ) |
| t_rawT | chữ (24 px, đậm) | 1380 | 452 | | | | `#222222` | | `A^T` |
| dMup | hộp | 130 | 575 | 168 | 168 | `#F7FBFF` | `#08306B` | I14b ma trận 6×6 |  — A_up: 6×6, hàng = nút gửi, cột = nút nhận |
| dLup | chữ (24 px, đậm) | 150 | 545 | | | | `#08306B` | | `A_up` |
| dcup31 | hộp | 132 | 633 | 24 | 24 | `#9ECAE1` | `#6BAED6` |  | `.35` — ô (3,1) = 0.35 |
| dcup41 | hộp | 132 | 661 | 24 | 24 | `#9ECAE1` | `#6BAED6` |  | `.22` — ô (4,1) = 0.22 |
| dcup52 | hộp | 160 | 689 | 24 | 24 | `#9ECAE1` | `#6BAED6` |  | `.33` — ô (5,2) = 0.33 |
| dcup62 | hộp | 160 | 717 | 24 | 24 | `#9ECAE1` | `#6BAED6` |  | `.19` — ô (6,2) = 0.19 |
| dMdown | hộp | 130 | 800 | 168 | 168 | `#F7FBFF` | `#5B8FD6` | I14b ma trận 6×6 |  — A_down: 6×6, hàng = nút gửi, cột = nút nhận |
| dLdown | chữ (24 px, đậm) | 150 | 770 | | | | `#5B8FD6` | | `A_down` |
| dcdown13 | hộp | 188 | 802 | 24 | 24 | `#6BAED6` | `#6BAED6` |  | `.44` — ô (1,3) = 0.44 |
| dcdown14 | hộp | 216 | 802 | 24 | 24 | `#9ECAE1` | `#6BAED6` |  | `.33` — ô (1,4) = 0.33 |
| dcdown25 | hộp | 244 | 830 | 24 | 24 | `#6BAED6` | `#6BAED6` |  | `.41` — ô (2,5) = 0.41 |
| dcdown26 | hộp | 272 | 830 | 24 | 24 | `#9ECAE1` | `#6BAED6` |  | `.29` — ô (2,6) = 0.29 |
| eMup | hộp | 570 | 575 | 168 | 168 | `#F7FBFF` | `#08306B` | I14b ma trận 6×6 |  — A_up: 6×6, hàng = nút gửi, cột = nút nhận |
| eLup | chữ (24 px, đậm) | 590 | 545 | | | | `#08306B` | | `A_up` |
| ecup31 | hộp | 572 | 633 | 24 | 24 | `#6BAED6` | `#D55E00` |  | `.44` — ô (3,1) = 0.44 |
| ecup42 | hộp | 600 | 661 | 24 | 24 | `#9ECAE1` | `#D55E00` |  | `.19` — ô (4,2) = 0.19 |
| ecup52 | hộp | 600 | 689 | 24 | 24 | `#9ECAE1` | `#D55E00` |  | `.27` — ô (5,2) = 0.27 |
| ecup62 | hộp | 600 | 717 | 24 | 24 | `#9ECAE1` | `#D55E00` |  | `.15` — ô (6,2) = 0.15 |
| eMdown | hộp | 570 | 800 | 168 | 168 | `#F7FBFF` | `#5B8FD6` | I14b ma trận 6×6 |  — A_down: 6×6, hàng = nút gửi, cột = nút nhận |
| eLdown | chữ (24 px, đậm) | 590 | 770 | | | | `#5B8FD6` | | `A_down` |
| ecdown13 | hộp | 628 | 802 | 24 | 24 | `#6BAED6` | `#6BAED6` |  | `.44` — ô (1,3) = 0.44 |
| ecdown24 | hộp | 656 | 830 | 24 | 24 | `#9ECAE1` | `#D55E00` |  | `.33` — ô (2,4) = 0.33 |
| ecdown25 | hộp | 684 | 830 | 24 | 24 | `#6BAED6` | `#6BAED6` |  | `.41` — ô (2,5) = 0.41 |
| ecdown26 | hộp | 712 | 830 | 24 | 24 | `#9ECAE1` | `#6BAED6` |  | `.29` — ô (2,6) = 0.29 |
| idx_note | chữ (20 px) | 40 | 985 | | | | `#555555` | | `hàng = nút gửi 1…6, cột = nút nhận 1…6; sink không có hàng/cột` |
| Ffl | khung | 910 | 570 | 330 | 400 | `white` | `#BBBBBB` |  |  |
| Ffr | khung | 1250 | 570 | 320 | 400 | `white` | `#BBBBBB` |  |  |
| tf_l | chữ (24 px, đậm) | 920 | 576 | | | | `#08306B` | | `A_up: con → cha` |
| tf_r | chữ (24 px, đậm) | 1260 | 576 | | | | `#5B8FD6` | | `A_down: cha → con` |
| Usink | hộp | 1044 | 673 | 28 | 28 | `#111111` | `#111111` |  |  — sink |
| Un1 | tròn (tâm) | 983 | 778 | r=20 | | `#4E79A7` | `white` |  | `1` |
| Un2 | tròn (tâm) | 1133 | 778 | r=20 | | `#4E79A7` | `white` |  | `2` |
| Un3 | tròn (tâm) | 951 | 901 | r=20 | | `#4E79A7` | `white` |  | `3` |
| Un4 | tròn (tâm) | 1015 | 901 | r=20 | | `#4E79A7` | `white` |  | `4` |
| Un5 | tròn (tâm) | 1101 | 901 | r=20 | | `#4E79A7` | `white` |  | `5` |
| Un6 | tròn (tâm) | 1165 | 901 | r=20 | | `#4E79A7` | `white` |  | `6` |
| Dsink | hộp | 1384 | 673 | 28 | 28 | `#111111` | `#111111` |  |  — sink |
| Dn1 | tròn (tâm) | 1323 | 778 | r=20 | | `#4E79A7` | `white` |  | `1` |
| Dn2 | tròn (tâm) | 1473 | 778 | r=20 | | `#4E79A7` | `white` |  | `2` |
| Dn3 | tròn (tâm) | 1291 | 901 | r=20 | | `#4E79A7` | `white` |  | `3` |
| Dn4 | tròn (tâm) | 1355 | 901 | r=20 | | `#4E79A7` | `white` |  | `4` |
| Dn5 | tròn (tâm) | 1441 | 901 | r=20 | | `#4E79A7` | `white` |  | `5` |
| Dn6 | tròn (tâm) | 1505 | 901 | r=20 | | `#4E79A7` | `white` |  | `6` |
| Ux1 | chữ (18 px) | 961 | 802 | | | | `#777777` | | `0.20` |
| Uy1 | chữ (18 px, đậm) | 959 | 822 | | | | `#08306B` | | `0.48` |
| Dx1 | chữ (18 px) | 1301 | 802 | | | | `#777777` | | `0.20` |
| Dy1 | chữ (18 px, đậm) | 1299 | 822 | | | | `#5B8FD6` | | `0` |
| Ux2 | chữ (18 px) | 1111 | 802 | | | | `#777777` | | `0.30` |
| Uy2 | chữ (18 px, đậm) | 1109 | 822 | | | | `#08306B` | | `0.34` |
| Dx2 | chữ (18 px) | 1451 | 802 | | | | `#777777` | | `0.30` |
| Dy2 | chữ (18 px, đậm) | 1449 | 822 | | | | `#5B8FD6` | | `0` |
| Ux3 | chữ (18 px) | 929 | 925 | | | | `#777777` | | `1.00` |
| Uy3 | chữ (18 px, đậm) | 927 | 945 | | | | `#08306B` | | `0` |
| Dx3 | chữ (18 px) | 1269 | 925 | | | | `#777777` | | `1.00` |
| Dy3 | chữ (18 px, đậm) | 1267 | 945 | | | | `#5B8FD6` | | `0.09` |
| Ux4 | chữ (18 px) | 993 | 925 | | | | `#777777` | | `0.60` |
| Uy4 | chữ (18 px, đậm) | 991 | 945 | | | | `#08306B` | | `0` |
| Dx4 | chữ (18 px) | 1333 | 925 | | | | `#777777` | | `0.60` |
| Dy4 | chữ (18 px, đậm) | 1331 | 945 | | | | `#5B8FD6` | | `0.07` |
| Ux5 | chữ (18 px) | 1079 | 925 | | | | `#777777` | | `0.80` |
| Uy5 | chữ (18 px, đậm) | 1077 | 945 | | | | `#08306B` | | `0` |
| Dx5 | chữ (18 px) | 1419 | 925 | | | | `#777777` | | `0.80` |
| Dy5 | chữ (18 px, đậm) | 1417 | 945 | | | | `#5B8FD6` | | `0.12` |
| Ux6 | chữ (18 px) | 1143 | 925 | | | | `#777777` | | `0.40` |
| Uy6 | chữ (18 px, đậm) | 1141 | 945 | | | | `#08306B` | | `0` |
| Dx6 | chữ (18 px) | 1483 | 925 | | | | `#777777` | | `0.40` |
| Dy6 | chữ (18 px, đậm) | 1481 | 945 | | | | `#5B8FD6` | | `0.09` |
| leg_f | chữ (22 px) | 920 | 980 | | | | `#555555` | | `xám: x vào · đậm: x′ = xA (tại t)` |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| Ae1 | (133,195) → (203,110) | `#08306B` · 10px | cạnh con 1 → cha sink, ω=0.9 |
| Ae2 | (307,195) → (237,110) | `#08306B` · 8px | cạnh con 2 → cha sink, ω=0.6 |
| Ae3 | (82,357) → (112,239) | `#08306B` · 9px | cạnh con 3 → cha 1, ω=0.8 |
| Ae4 | (156,357) → (125,239) | `#08306B` · 7px | cạnh con 4 → cha 1, ω=0.5 |
| Ae5 | (284,357) → (315,239) | `#08306B` · 9px | cạnh con 5 → cha 2, ω=0.7 |
| Ae6 | (358,357) → (328,239) | `#08306B` · 6px | cạnh con 6 → cha 2, ω=0.4 |
| Be1 | (573,195) → (643,110) | `#08306B` · 10px | cạnh con 1 → cha sink, ω=0.9 |
| Be2 | (747,195) → (677,110) | `#08306B` · 8px | cạnh con 2 → cha sink, ω=0.6 |
| Be3 | (522,357) → (552,239) | `#08306B` · 9px | cạnh con 3 → cha 1, ω=0.8 |
| Be4 | (619,363) → (744,233) | `#D55E00` · 7px | cạnh con 4 → cha 2, ω=0.5 |
| Be5 | (724,357) → (755,239) | `#08306B` · 9px | cạnh con 5 → cha 2, ω=0.7 |
| Be6 | (798,357) → (768,239) | `#08306B` · 6px | cạnh con 6 → cha 2, ω=0.4 |
| c1 | (960,120) → (988,120) | `#59A14F` · 3px |  |
| c2 | (1110,120) → (1138,120) | `#59A14F` · 3px |  |
| c3 | (1212,125) → (1268,140) | `#59A14F` · 3px |  |
| c4 | (1212,215) → (1268,170) | `#4E79A7` · 3px |  |
| c5 | (1370,190) → (1370,258) | `#08306B` · 3px |  |
| c6 | (1372,310) → (1468,310) | `#08306B` · 3px | **÷ (Σ cột + 1)**  |
| c7 | (1350,362) → (1350,394) | `#555555` · 3px |  |
| c8 | (1372,438) → (1468,438) | `#5B8FD6` · 3px | **÷ (Σ cột + 1)**  |
| Ue1 | (995,763) → (1044,704) | `#08306B` · 4px |  |
| Ue2 | (1121,763) → (1072,704) | `#08306B` · 4px |  |
| Ue3 | (956,882) → (977,800) | `#08306B` · 4px |  |
| Ue4 | (1010,882) → (988,800) | `#08306B` · 4px |  |
| Ue5 | (1106,882) → (1128,800) | `#08306B` · 4px |  |
| Ue6 | (1160,882) → (1139,800) | `#08306B` · 4px |  |
| De1 | (1385,702) → (1336,761) | `#5B8FD6` · 4px |  |
| De2 | (1411,702) → (1460,761) | `#5B8FD6` · 4px |  |
| De3 | (1318,798) → (1297,880) | `#5B8FD6` · 4px |  |
| De4 | (1328,798) → (1349,880) | `#5B8FD6` · 4px |  |
| De5 | (1468,798) → (1447,880) | `#5B8FD6` · 4px |  |
| De6 | (1478,798) → (1499,880) | `#5B8FD6` · 4px |  |

## Cách vẽ ma trận 6 × 6 (ô d, e)

Hình vuông 168 px, 6 × 6 ô (28 px), viền màu support, nền `#F7FBFF`. Ô khác 0 tô xanh lam (`#9ECAE1` nếu giá trị < 0,4; `#6BAED6` nếu ≥ 0,4), ghi giá trị bỏ chữ số 0 đầu (`.35`), cỡ 14 px. Ô ở ô e mà **khác** ô d (đổi vị trí hoặc giá trị) viền cam `#D55E00` dày 4 px. Hàng = nút gửi 1…6 từ trên xuống; cột = nút nhận 1…6 từ trái sang. Nút mạng đồ chơi: sink ô vuông đen 40 px; nút tròn r = 24 `#4E79A7` số trắng; cạnh navy dày `3 + 8·ω` px; cạnh đổi cha màu `#D55E00`.

## Chú thích trong hình

Bảng **Chú thích** ở dưới hình gồm bốn nhóm: *Cây* (nút 1…6, sink, cạnh con → cha dày theo `ω`, cạnh đổi cha giữa `t` và `t+1` màu cam), *Ma trận 6 × 6* (ô có giá trị đã chuẩn hoá, ô viền cam = thay đổi giữa `t` và `t+1`, `A_up` gửi từ con lên cha, `A_down` gửi từ cha xuống con), *Công thức* (`A_up[n, π(n)−1] = ω_n`; `A_down[π(i)−1, i] = ω_i/(ω_i+1)`; cột chia `(Σ cột + 1)` sau khi đặt `ω`; `x′ = x·A`) và *Nối với mô hình* (token stem link trước khi trộn view; `ω = σ(Conv1×1(32→1)(h_link))`; `π = −1` không tuyến, `0` sink).

## Kiểm tra khi vẽ xong

1. (a) và (b) giống nhau trừ cạnh nút 4 (đỏ cam ở b).
2. `A_up` có ô ở cột 1, 2 (cha), `A_down` có ô ở hàng 1, 2 (cha); ở (e) cột 1 của `A_up` còn một ô (3,1).
3. Hai cây mini ở (f): mũi tên **lên** với `A_up`, **xuống** với `A_down`; các nút 1, 2 ở `A_down` có `x′ = 0`.
