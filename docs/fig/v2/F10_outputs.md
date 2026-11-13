# F10 (v2) — Ba đầu ra: trạng thái (T1), đợt (T2), thời gian còn lại (T3)

Bản vẽ draw.io: [drawio/F10_outputs.drawio](drawio/F10_outputs.drawio). Bản này **thay** `../F10_heads.md`. Code: `models/losses.py:20–47`, `decode/episodes.py:21–80`, `CERES/report.py` (đánh giá), `Paper_CERES/figure_src/a6_model.py:43` (hỗn hợp).

## 1. Cách đọc hình

Ba khung dọc, đọc **từ trên xuống trong mỗi khung**. Mọi giá trị trong hình là **minh hoạ** (ghi "illustrative values" ở chân hình trong bài).

## 2. Logic thật của code

**T1 — trạng thái.** `z (256)` → `Conv1×1(256→6)` → `softmax`. Mỗi (nút, bước) cho 6 xác suất (N, CB, INT, LD, NF, BD). T1 = `argmax`. Mất mát `CE_w` (trọng số lớp ∝ tần suất^(−1/2)); bước bị che (`y = −1`) bị bỏ qua.

**T2 — đợt (không tham số học).** Với **từng nút** và **từng nguyên nhân c** (CB, INT, LD, NF, BD): lấy các đoạn liền có nhãn dự đoán `= c` → **nối** hai đoạn cách nhau ≤ `G_c` bước (`khe = s − e_trước − 1`) → **bỏ** đoạn dài < `M_c` bước. `(G_c, M_c)` chọn trên tập kiểm định (mặc định `(2, 3)` trong code). Đánh giá: khớp 1–1 tham lam theo IoU ≥ 0,5 cùng nút, cùng nguyên nhân.

**T3 — thời gian còn lại.** `Conv1×1(256→65)` → 5 nguyên nhân × 13 bin; bin `k` là `(edge[k−1], edge[k]]` với `edge = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72)`, bin cuối `> 72`; **bin 0 = đúng 1 bước**. Hazard `h_k = σ(logit_k)`; **sống sót `S_k = P(T > edge_k) = Π_{j≤k}(1 − h_j)`** (`torch.cumprod(σ(−logit))`; phần tử cuối ≈ 0 không dùng). Huấn luyện: `−Σ_{j<k*} log(1−h_j) − log h_{k*}` (bỏ số hạng sự kiện nếu bị kiểm duyệt), chỉ trên nút–bước bất thường, dùng head của **nguyên nhân thật**. Suy luận: `S(h) = Σ_c p_c·S_c(h)`, `p_c` = softmax trạng thái lấy 5 nguyên nhân rồi **chuẩn hoá lại**; **trung vị** = biên bin đầu tiên có `S ≤ 0,5` (không có thì 73).

## 3. Số liệu minh hoạ (khớp với code)

**T1** — 16 bước liên tiếp của một nút (xác suất 6 lớp; mỗi hàng cộng 1):

| Bước | N | CB | INT | LD | NF | BD | argmax |
|---|---|---|---|---|---|---|---|
| 0 | 0,965 | 0,005 | 0,000 | 0,020 | 0,005 | 0,005 | **N** |
| 1 | 0,955 | 0,005 | 0,000 | 0,030 | 0,005 | 0,005 | **N** |
| 2 | 0,935 | 0,005 | 0,000 | 0,050 | 0,005 | 0,005 | **N** |
| 3 | 0,865 | 0,005 | 0,020 | 0,100 | 0,005 | 0,005 | **N** |
| 4 | 0,585 | 0,005 | 0,100 | 0,300 | 0,005 | 0,005 | **N** |
| 5 | 0,285 | 0,005 | 0,150 | 0,550 | 0,005 | 0,005 | **LD** |
| 6 | 0,135 | 0,005 | 0,050 | 0,800 | 0,005 | 0,005 | **LD** |
| 7 | 0,065 | 0,005 | 0,020 | 0,900 | 0,005 | 0,005 | **LD** |
| 8 | 0,055 | 0,005 | 0,010 | 0,920 | 0,005 | 0,005 | **LD** |
| 9 | 0,075 | 0,005 | 0,010 | 0,900 | 0,005 | 0,005 | **LD** |
| 10 | 0,125 | 0,005 | 0,010 | 0,850 | 0,005 | 0,005 | **LD** |
| 11 | 0,225 | 0,005 | 0,010 | 0,750 | 0,005 | 0,005 | **LD** |
| 12 | 0,515 | 0,005 | 0,020 | 0,450 | 0,005 | 0,005 | **N** |
| 13 | 0,765 | 0,005 | 0,020 | 0,200 | 0,005 | 0,005 | **N** |
| 14 | 0,915 | 0,005 | 0,010 | 0,060 | 0,005 | 0,005 | **N** |
| 15 | 0,945 | 0,005 | 0,010 | 0,030 | 0,005 | 0,005 | **N** |

Nhãn `argmax`: N ở bước 0–4, **LD ở bước 5–11**, N ở bước 12–15; INT chỉ nổi lên nhẹ ở bước 4–5 (đỉnh 0,15).

**T2** — bốn dải 48 bước (bước từ 0), đúng với `G_c = 2`, `M_c = 3`:

| Dải | Nội dung |
|---|---|
| argmax | LD ở bước 8–13 và 16–25; INT ở bước 38–39; còn lại N |
| nối khe | LD ở bước 8–25 (khe 14–15 dài 2 ≤ 2 được lấp); INT 38–39 còn |
| bỏ đoạn ngắn | LD 8–25; INT 38–39 bị bỏ (dài 2 < 3) |
| nhãn thật | LD ở bước 8–26 |

Đợt giải mã: `LD, t0 = 8, t1 = 25` (18 bước). IoU với nhãn thật `8–26` (19 bước): `18/19 = 0,947 ≥ 0,5` ⇒ khớp.

**T3 (i, ii)** — hazard và sống sót của nguyên nhân LD:

| Bin k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Cạnh `edge_k` | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 32 | 48 | 72 | >72 |
| Hazard LD `h_k` | 0,006 | 0,011 | 0,014 | 0,017 | 0,040 | 0,047 | 0,109 | 0,128 | 0,278 | 0,320 | 0,602 | 0,816 | 1,000 |
| Sống sót LD `S_k = P(T>edge_k)` | 0,994 | 0,983 | 0,969 | 0,952 | 0,914 | 0,871 | 0,776 | 0,677 | 0,489 | 0,332 | 0,132 | 0,024 | 0 |

**T3 (iii)** — năm đường sống sót theo nguyên nhân `S_c(h) = exp(−(h/s_c)^1,5)` tại các `h` là 12 cạnh bin, và hỗn hợp theo `p_c` (ví dụ một nút–bước bất thường):

| Nguyên nhân | `p_c` | `s_c` | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 32 | 48 | 72 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CB | 0.05 | 20 | 0,989 | 0,969 | 0,944 | 0,914 | 0,848 | 0,776 | 0,628 | 0,489 | 0,269 | 0,132 | 0,024 | 0,001 |
| INT | 0.15 | 26 | 0,992 | 0,979 | 0,962 | 0,941 | 0,895 | 0,843 | 0,731 | 0,617 | 0,412 | 0,255 | 0,081 | 0,010 |
| LD | 0.65 | 30 | 0,994 | 0,983 | 0,969 | 0,952 | 0,914 | 0,871 | 0,776 | 0,677 | 0,489 | 0,332 | 0,132 | 0,024 |
| NF | 0.10 | 38 | 0,996 | 0,988 | 0,978 | 0,966 | 0,939 | 0,908 | 0,837 | 0,761 | 0,605 | 0,462 | 0,242 | 0,074 |
| BD | 0.05 | 24 | 0,992 | 0,976 | 0,957 | 0,934 | 0,882 | 0,825 | 0,702 | 0,580 | 0,368 | 0,214 | 0,059 | 0,006 |
| **hỗn hợp** | | | **0,994** | **0,982** | **0,967** | **0,949** | **0,909** | **0,864** | **0,765** | **0,662** | **0,472** | **0,318** | **0,126** | **0,025** |

Trung vị: hỗn hợp cắt 0,5 tại cạnh **24** (`0,472 ≤ 0,5`); LD riêng cũng tại 24 (`0,489`).

## 4. Khác biệt so với bản cũ

1. Bản cũ vẽ `S` trước bin (`Π_{j<k}`) và trung vị ở 32, mâu thuẫn với panel (c) (24); v2 dùng đúng `S_k = P(T > edge_k) = Π_{j≤k}` và trung vị **24** ở cả hai.
2. Thêm panel **T1** (xác suất 6 lớp, `argmax`) là đầu vào của T2 và là nguồn `p_c` của T3.
3. T3 thể hiện chuỗi **hazard → sống sót → nhân `p_c` → hỗn hợp**, thay vì ba biểu đồ rời.
4. Bổ sung bước **so khớp IoU** (đánh giá) sau T2.

## Bảng khối và mũi tên

Toạ độ px trên canvas `1600 × 860`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| P1 | khung | 20 | 20 | 500 | 820 | `#F7FAFD` | `#C8D3E3` |  |  |
| P2 | khung | 540 | 20 | 520 | 820 | `#F7FAF7` | `#C6D8C6` |  |  |
| P3 | khung | 1080 | 20 | 500 | 820 | `#FDF8F3` | `#E5D3C0` |  |  |
| h1 | chữ (30 px, đậm) | 40 | 30 | | | | `#222222` | | `T1  trạng thái` |
| h2 | chữ (30 px, đậm) | 560 | 30 | | | | `#222222` | | `T2  đợt` |
| h3 | chữ (30 px, đậm) | 1100 | 30 | | | | `#222222` | | `T3  thời gian còn lại` |
| z | khối tensor (dày 12) | 60 | 100 | 60 | 40 | `#EEF3F9` | `#222222` |  |  — z (256) tại một nút, 16 bước liên tiếp |
| hs | hộp | 150 | 95 | 110 | 50 | `#E8F1FA` | `#0072B2` | I18 | `1×1 → 6` — head trạng thái |
| sm1 | hộp | 290 | 95 | 100 | 50 | `white` | `#222222` | I09 | `softmax` — xác suất 6 lớp mỗi bước |
| stack | hộp | 60 | 200 | 430 | 260 | `white` | `#222222` | I17 cột chồng 6 lớp × 16 bước |  — mỗi cột = 1 bước; chiều cao đoạn = xác suất lớp; màu = lớp |
| argmax | hộp | 60 | 500 | 430 | 44 | `white` | `#222222` | I17 dải màu |  — dải argmax: màu lớp có xác suất cao nhất của cột trên |
| lg1_N | hộp | 60 | 580 | 40 | 40 | `#BDBDBD` | `#BDBDBD` |  |  |
| lgt1_N | chữ (20 px) | 62 | 624 | | | | `#222222` | | `N` |
| lg1_CB | hộp | 132 | 580 | 40 | 40 | `#E69F00` | `#E69F00` |  |  |
| lgt1_CB | chữ (20 px) | 134 | 624 | | | | `#222222` | | `CB` |
| lg1_INT | hộp | 204 | 580 | 40 | 40 | `#CC79A7` | `#CC79A7` |  |  |
| lgt1_INT | chữ (20 px) | 200 | 624 | | | | `#222222` | | `INT` |
| lg1_LD | hộp | 276 | 580 | 40 | 40 | `#009E73` | `#009E73` |  |  |
| lgt1_LD | chữ (20 px) | 278 | 624 | | | | `#222222` | | `LD` |
| lg1_NF | hộp | 348 | 580 | 40 | 40 | `#D55E00` | `#D55E00` |  |  |
| lgt1_NF | chữ (20 px) | 350 | 624 | | | | `#222222` | | `NF` |
| lg1_BD | hộp | 420 | 580 | 40 | 40 | `#0072B2` | `#0072B2` |  |  |
| lgt1_BD | chữ (20 px) | 422 | 624 | | | | `#222222` | | `BD` |
| t1_note | chữ (22 px) | 60 | 690 | | | | `#555555` | | `16 bước, một nút` |
| r1 | hộp | 580 | 100 | 440 | 40 | `white` | `#222222` | I35 dải 48 bước |  — 48 ô, mỗi ô 1 bước |
| r1t | chữ (22 px) | 580 | 146 | | | | `#555555` | | `argmax` |
| r2 | hộp | 580 | 220 | 440 | 40 | `white` | `#222222` | I35 dải 48 bước |  — 48 ô, mỗi ô 1 bước |
| r2t | chữ (22 px) | 580 | 266 | | | | `#555555` | | `nối khe` |
| r3 | hộp | 580 | 340 | 440 | 40 | `white` | `#222222` | I35 dải 48 bước |  — 48 ô, mỗi ô 1 bước |
| r3t | chữ (22 px) | 580 | 386 | | | | `#555555` | | `bỏ đoạn ngắn` |
| r4 | hộp | 580 | 460 | 440 | 40 | `white` | `#222222` | I35 dải 48 bước |  — 48 ô, mỗi ô 1 bước |
| r4t | chữ (22 px) | 580 | 506 | | | | `#555555` | | `nhãn thật` |
| ch1 | hộp | 700 | 146 | 200 | 34 | `#FFFFFF` | `#009E73` | I36 kéo | `gộp khe ≤ G_c` — nối hai đoạn cùng lớp cách nhau ≤ G_c bước |
| ch2 | hộp | 700 | 266 | 200 | 34 | `#FFFFFF` | `#009E73` | I37 phễu | `bỏ đoạn < M_c` — bỏ đoạn dài < M_c bước |
| ep | hộp | 580 | 580 | 440 | 56 | `#DFF3EC` | `#009E73` | I20 đợt | `LD  t0=8 … t1=25` — bảng đợt: (nút, nguyên nhân, t0, t1) |
| iou | hộp | 580 | 660 | 440 | 56 | `white` | `#222222` | I38 IoU | `IoU = 18/19 ≥ 0,5 ⇒ khớp` — so khớp 1–1 tham lam theo IoU giảm dần (đánh giá) |
| t2_note | chữ (22 px) | 580 | 740 | | | | `#555555` | | `G_c, M_c chọn trên tập kiểm định (mặc định 2, 3)` |
| hb | hộp | 1110 | 100 | 440 | 150 | `white` | `#222222` | I39 13 cột hazard |  — 13 cột h_k = σ(logit_k) của nguyên nhân c |
| hb_t | chữ (22 px, đậm) | 1112 | 258 | | | | `#D55E00` | | `hazard  h_k` |
| sv | hộp | 1110 | 310 | 440 | 150 | `white` | `#222222` | I40 đường sống sót |  — S_k = Π_{j≤k}(1 − h_j) = P(T > edge_k) |
| sv_t | chữ (22 px, đậm) | 1112 | 468 | | | | `#08306B` | | `sống sót  S_c` |
| mixc | hộp | 1110 | 520 | 440 | 190 | `white` | `#222222` | I41 5 đường + đường đen |  — năm đường S_c và hỗn hợp S = Σ p_c·S_c; vạch trung vị |
| mix_t | chữ (22 px, đậm) | 1112 | 718 | | | | `#222222` | | `hỗn hợp  S(h)` |
| pc | hộp | 1110 | 770 | 440 | 48 | `white` | `#0072B2` | I42 5 cột p_c | `p_c  (từ softmax của T1)` — p_c = softmax(state)[1:5] chuẩn hoá lại trên 5 nguyên nhân |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| t1a | (122,120) → (148,120) | `#222222` · 3px |  |
| t1b | (260,120) → (288,120) | `#222222` · 3px |  |
| t1c | (340,147) → (340,198) | `#222222` · 3px |  |
| t1d | (275,462) → (275,498) | `#222222` · 3px | **argmax**  |
| t2a | (800,142) → (800,146) | `#222222` · 3px · không đầu mũi tên |  |
| t2b | (800,182) → (800,218) | `#222222` · 3px |  |
| t2c | (800,300) → (800,338) | `#222222` · 3px · không đầu mũi tên |  |
| t2d | (800,306) → (800,576) | `#222222` · 3px · đứt | từng nguyên nhân c, từng nút n |
| t2e | (800,638) → (800,658) | `#222222` · 3px |  |
| t3a | (1330,252) → (1330,308) | `#222222` · 3px | **cumprod**  |
| t3b | (1330,462) → (1330,518) | `#222222` · 3px | **× p_c**  |
| t3c | (1330,770) → (1330,712) | `#0072B2` · 3px |  |

## Cách vẽ từng khung

- **T1:** (trên) tấm `z` → hộp `1×1 → 6` (nền xanh nhạt `#E8F1FA`) → hộp softmax; (giữa) **cột chồng 16 cột**: mỗi cột một bước, các đoạn chồng theo xác suất, màu lớp (N xám ở đáy, các lớp khác phía trên); (dưới) dải `argmax` 16 ô màu lớp thắng; chú giải 6 ô màu.
- **T2:** bốn dải 48 ô xếp dọc (ô 9 px), giữa các dải hai hộp xanh ngọc "gộp khe ≤ G_c" và "bỏ đoạn < M_c"; dải đầu có khe 2 ô và đoạn INT 2 ô được đánh dấu bằng hai dấu chỉ; dưới cùng hộp đợt `LD t0=8 … t1=25` và hộp IoU.
- **T3:** (i) 13 cột cam đỏ (hazard); (ii) đường navy `S_k` nối 12 điểm, vạch ngang chấm 0,5, vạch đứng đứt tại bin 24; (iii) năm đường màu nguyên nhân và một **đường đen dày** (hỗn hợp), vạch đứng đứt tại `h = 24`, trục `h` log; (dưới cùng) năm cột `p_c` màu nguyên nhân; mũi tên xanh đi lên từ cột `p_c` vào khung (iii).

## Chú thích trong hình

Bảng **Chú thích** ở dưới hình gồm bốn nhóm: *Lớp trạng thái (T1)* (N bình thường, CB tắc nghẽn bùng phát, INT nhiễu, LD suy giảm liên kết, NF hỏng nút, BD cạn pin), *Nguyên nhân (T2, T3)* (năm màu CB, INT, LD, NF, BD), *Nét và khối* (luồng dữ liệu; nét đứt = chỉ để so khớp; đen dày = hỗn hợp `S(h)`; cam = hazard; mốc 0,5 và trung vị 24) và *Công thức* (`p_c = softmax(state)[1:5]` chuẩn hoá lại; `S_k = P(T > edge_k) = Π(1 − h_j)`; cạnh bin 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72; giá trị trong hình là minh hoạ khớp code).

Ghi chú trên hình: `z 256` dưới tensor vào; trục `0`/`1` của cột chồng T1 và `bước 0` … `bước 15` dưới dải argmax; `bước 0` … `bước 47` trên dải đầu của T2; `bin 0…12 · cạnh 1…72, >72` dưới nhãn hazard; `0,5` cạnh đường mốc của đồ thị sống sót; `trung vị = 24` cạnh vạch đứng của đồ thị hỗn hợp.

## Kiểm tra khi vẽ xong

1. T1: các cột cộng 1; bước 5–11 LD thắng.
2. T2: dải 2 hết khe; dải 3 hết đoạn INT; đợt cuối `8–25`.
3. T3: hazard tăng, cột cuối = 1; vạch trung vị ở cả (ii) và (iii) tại 24; NF (cam đỏ) là đường cao nhất, CB (vàng cam) thấp nhất.
