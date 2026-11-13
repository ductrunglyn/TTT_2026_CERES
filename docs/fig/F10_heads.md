# F10 — Các đầu ra của CERES: giải mã đợt, hazard rời rạc, trộn theo nguyên nhân

Hình trong bài: `Paper_CERES/figures/F10_heads.pdf` (mục "Joint heads and objective"). Mã: `Paper_CERES/figure_src/f10_heads.py`. Quy ước chung: [README.md](README.md). **Giá trị trong hình là minh hoạ** (ghi ở góc dưới phải: `illustrative values`), không phải kết quả đo.

## 1. Ý hình

Ba panel xếp ngang, mỗi panel là một đồ thị toạ độ thật (không phải sơ đồ khối):

- **(a) Episode decoding:** bốn dải băng 48 bước thời gian cho thấy cách chuỗi trạng thái từng bước được đổi thành một đợt: argmax thô → nối các khe ngắn → bỏ đoạn quá ngắn → so với nhãn thật.
- **(b) Discrete-time hazard:** 13 bin thời gian còn lại; cột là hazard `h_k`, đường là xác suất sống sót `S`.
- **(c) Cause mixture:** năm đường sống sót theo nguyên nhân và đường trộn (đen, đậm) theo xác suất nguyên nhân.

## 2. Khung

Hình `6,4 × 2,75` in (≈ 461 × 198 pt). Lưới 1 hàng × 3 cột, `width_ratios = [1,25; 1,1; 1,0]`, `wspace = 0,42`, lề trái 0,045, phải 0,995, trên 0,84, dưới 0,20. Vùng đồ thị (phân số hình, gốc dưới-trái; y từ 0,20 đến 0,84):

| Panel | x từ → đến |
|---|---|
| (a) | 0,045 → 0,322 |
| (b) | 0,426 → 0,670 |
| (c) | 0,774 → 0,995 |

Trục: bỏ khung trên và khung phải (chỉ có trái, dưới), nét 0,6 pt. Tiêu đề panel đậm 9 pt, căn trái.

## 3. Panel (a) — Episode decoding

Hệ trục dữ liệu: `x ∈ [0, 48]` (bước thời gian), `y ∈ [−0,15; 4,6]`; khung trái ẩn, không có tick y; tick x tại 0, 12, 24, 36, 48; nhãn `time step` dưới trục. Tiêu đề `(a) Episode decoding` đậm 9 pt, đặt **cao hơn** khung (pad 12) và lệch sang trái để thẳng hàng với nhãn dải.

**Bốn dải** (từ trên xuống, dải i ở `y = 3, 2, 1, 0`): mỗi dải là 48 hình chữ nhật, hình thứ t có `x ∈ [t; t+0,9]`, `y ∈ [y+0,12; y+0,88]`, viền trắng 0,3 pt (để hiện khe giữa các bước). Màu theo lớp: normal `#BDBDBD`, LD `#009E73`, INT `#CC79A7`.

| Dải | Nhãn (căn phải tại x = −1,0, 6,9 pt) | Nội dung (bước từ 0) |
|---|---|---|
| 1 (y = 3) | `state head (argmax)` | LD ở bước 8–13 và 16–25; INT ở bước 38–39; còn lại normal |
| 2 (y = 2) | `merge gaps ≤ G_c` | LD ở bước 8–25 (khe 14–15 được lấp); INT 38–39 vẫn còn; còn lại normal |
| 3 (y = 1) | `drop runs < M_c` | LD ở bước 8–25; INT 38–39 bị bỏ (thành normal); còn lại normal |
| 4 (y = 0) | `ground truth` | LD ở bước 8–26; còn lại normal |

**Hai chú giải đường dẫn** (đường thẳng mảnh 0,5 pt, màu đen, không đầu mũi tên):

| Chữ (6,6 pt) | Vị trí chữ (căn trái) | Đầu đường chỉ |
|---|---|---|
| `gap of 2 steps` | (3; 4,55) | (14,9; 3,9): khe giữa hai đoạn LD của dải 1 |
| `short blip` | (33; 4,55) | (39; 3,9): đoạn INT hai bước của dải 1 |

**Chú giải màu** dưới panel (không viền), một hàng ba mục `normal`, `LD`, `INT` (ô vuông màu đúng như trên, 6,8 pt), căn giữa dưới panel, cách trục x khoảng 0,22 chiều cao panel.

## 4. Panel (b) — Discrete-time hazard

Trục x là chỉ số bin 0…12 (13 bin); nhãn tick: `1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72, >72`, 5,8 pt, **xoay 60°**; nhãn trục x `remaining time (steps), bin edges`. Trục y `0 … 1,05`, không có nhãn trục y. Giới hạn `x ∈ [−0,6; 12,6]`.

| Bin k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nhãn cạnh | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 32 | 48 | 72 | >72 |
| Hazard `h_k` | 0,01 | 0,01 | 0,015 | 0,02 | 0,04 | 0,06 | 0,10 | 0,16 | 0,28 | 0,36 | 0,50 | 0,80 | 1,00 |
| Sống sót trước bin `S_k` | 1,000 | 0,990 | 0,980 | 0,965 | 0,946 | 0,908 | 0,854 | 0,768 | 0,645 | 0,465 | 0,297 | 0,149 | 0,030 |

(`S_k = Π_{j<k}(1 − h_j)`.)

- **Cột hazard:** màu `#D55E00`, độ trong suốt 0,85, rộng 0,7, đáy tại 0, đỉnh `h_k`. Chú giải `hazard h_k` (ô vuông cam).
- **Đường sống sót:** `#08306B`, 1,2 pt, có chấm tròn nhỏ (cỡ 2,8) ở mỗi bin. Chú giải `survival S` (đường kèm chấm).
- **Trung vị:** đường ngang chấm `#999999` 0,5 pt tại `y = 0,5` và đường đứng nét đứt `#555555` 0,7 pt tại bin đầu tiên có `S ≤ 0,5` (bin 9, nhãn 32). Chữ `median`, 6,4 pt, `#444444`, căn phải, đặt ngay trên đỉnh trục tại (8,75; 1,01).
- **Chú giải:** góc dưới-trái, không viền, đặt ở `(0,0; 0,18)` theo toạ độ trục (nằm trong vùng trống phía trái của khung).
- Tiêu đề `(b) Discrete-time hazard`, đậm 9 pt.

## 5. Panel (c) — Cause mixture

Trục x là **log**, tại các cạnh bin `h = 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72` (12 điểm); tick và nhãn `1, 3, 12, 48`; nhãn trục x `horizon h (steps)`; trục y `0 … 1,03`, nhãn `P(T_rem > h)`.

Đường sống sót theo nguyên nhân: `S_c(h) = exp(−(h / s_c)^1,5)`, với thang `s_c`; đường trộn `S(h) = Σ_c p_c · S_c(h)`:

| Nguyên nhân | Màu (đường 0,9 pt) | `p_c` | `s_c` |
|---|---|---|---|
| CB | `#E69F00` | 0,05 | 20 |
| INT | `#CC79A7` | 0,15 | 26 |
| LD | `#009E73` | 0,65 | 30 |
| NF | `#D55E00` | 0,10 | 38 |
| BD | `#0072B2` | 0,05 | 24 |
| mixture | đen, **2,0 pt** | — | — |

Giá trị của đường trộn tại 12 cạnh bin ở trên: 0,994; 0,982; 0,967; 0,949; 0,909; 0,864; 0,765; 0,662; 0,472; 0,318; 0,126; 0,025. Trung vị: đường đứng nét đứt `#555555` 0,7 pt tại cạnh bin đầu tiên có `S ≤ 0,5`, tức `h = 24`; đường ngang chấm `#999999` tại 0,5.

Chú giải (5,9 pt, không viền, xếp sát góc dưới-trái): `CB  p=0.05`, `INT  p=0.15`, `LD  p=0.65`, `NF  p=0.10`, `BD  p=0.05`, `mixture S(h)`, mỗi mục là một đoạn đường màu. Tiêu đề `(c) Cause mixture`.

Dòng chú thích cuối hình: `illustrative values`, 6,2 pt, `#777777`, căn phải tại (0,995; 0,005) (phân số hình).

## 6. Mũi tên

Hình không có mũi tên (chỉ có đường dẫn nhãn trong panel a). Quan hệ (a) → (b) → (c) là thứ tự đọc trái → phải.

## 7. Kiểm tra khi vẽ xong

1. (a): bốn dải dài bằng nhau; dải 1 có **hai** đoạn LD cách nhau khe 2 bước và một đoạn INT 2 bước; dải 2 hết khe; dải 3 hết đoạn INT; dải 4 chỉ một đoạn LD liền (bước 8–26).
2. (b): hazard tăng đơn điệu, bin cuối bằng 1; đường sống sót cắt 0,5 giữa bin 9 và 10 (đường đứng ở bin 9).
3. (c): NF (cam đỏ) cao nhất, CB (vàng cam) thấp nhất; đường đen nằm giữa; trục x log.
4. Màu nguyên nhân dùng trong (a) và (c) cùng một bảng màu (README, mục 2).
