# M3 — Tích chập nhân quả giãn có cổng (một lớp)

Bản vẽ draw.io: [drawio/M3_gated_dilated_conv.drawio](drawio/M3_gated_dilated_conv.drawio). Tổng quan: [F08_overview.md](F08_overview.md). Code: `models/ceres.py:120–131` (khai báo), `179–183` (chạy).

## Logic

- **Cấu hình:** 15 lớp = 3 khối × 5 lớp, độ giãn `d = 1, 2, 4, 8, 16` lặp mỗi khối; kernel `(1, 2)` (chỉ theo trục thời gian, hai tap); `residual_channels = dilation_channels = 64`, `skip_channels = 256`.
- **Mỗi lớp:** vào `x ∈ R^{B×64×N×T}`.
  - `f = tanh(Conv2d_f(x))`, `g = σ(Conv2d_g(x))`, mỗi nhánh `Conv(64→64, kernel (1,2), dilation d)`; hai nhánh **hai bộ trọng số khác nhau**.
  - `y = f ⊙ g ∈ R^{B×64×N×(T−d)}`.
  - **Không đệm** (padding = 0) ⇒ trục thời gian ngắn đi đúng `d` bước, **mất ở đầu trục**: đầu ra tại bước `t` chỉ phụ thuộc `t` và `t − d` (nhân quả).
  - Nhánh skip: `s = Conv1×1(64→256)(y)`; cộng dồn `skip ← s + skip[..., −(T−d):]` (căn theo bước cuối).
  - `y` đi tiếp vào tích chập đồ thị (xem [M4](M4_graph_conv.md)); residual `+ x[..., −(T−d):]`, rồi BN.
- **Trường nhìn:** mỗi khối cho 32 bước (cây nhị phân 5 tầng); ba khối: `1 + 3·(1+2+4+8+16) = 94`. Với cửa sổ `W` đầu ra còn `L = W − 93` bước.

## Cách vẽ

**Nửa trái — "kim tự tháp giãn nở" của một khối.** Cây nhị phân 5 tầng (sơ đồ WaveNet). Đáy là 32 ô vuông (đầu vào, bước `t−31 … t`, ô `t` ở **bên phải**); đỉnh là một nút tô đặc (đầu ra tại `t`). Tầng ℓ = 1…5 ứng với độ giãn `d = 2^{ℓ−1} = 1, 2, 4, 8, 16` (nhãn "d = …" bên trái); tầng ℓ có `32/2^ℓ` nút. Nút (ℓ, i) nằm ở `x = 640 − 18·i`, `y = 780 − 120·ℓ`; **mỗi nút nối với hai nút ở tầng dưới: `i` và `i + 2^{ℓ−1}`** (hai tap `t` và `t − d`). Bảng khối chỉ liệt kê khung, vì 63 nút và 62 cặp đường nối sinh theo công thức này.

**Nửa phải — một đơn vị cổng.** Tấm `x` → rẽ chữ T hai nhánh song song (hai hộp chấp giãn `f` trên, `g` dưới, mỗi hộp mang biểu tượng I04) → `tanh` / `σ` → `⊙` → tấm `y` (hẹp hơn một đoạn bên trái, nhãn `64 × (T−d)`). Từ ngay sau `⊙` rẽ **nhánh skip** đứt lên hộp `1×1` rồi sang trái "→ Σ skip". Dưới cùng chú thích ô nét đứt "mất d bước đầu".

## Bảng khối và mũi tên

Toạ độ px trên canvas `1500 × 900`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| FR | khung | 10 | 10 | 1480 | 880 | `#FAFCFE` | `#C8D3E3` |  |  |
| title | chữ (32 px, đậm) | 30 | 24 | | | | `#222222` | | `Tích chập nhân quả giãn có cổng (một lớp)` |
| PY | khung | 30 | 90 | 640 | 760 | `white` | `#CCCCCC` |  |  |
| py_t | chữ (26 px, đậm) | 50 | 100 | | | | `#222222` | | `Một khối: d = 1, 2, 4, 8, 16` |
| py_d0 | chữ (22 px) | 38 | 645 | | | | `#4E79A7` | | `d = 1` |
| py_d1 | chữ (22 px) | 38 | 530 | | | | `#4E79A7` | | `d = 2` |
| py_d2 | chữ (22 px) | 38 | 410 | | | | `#4E79A7` | | `d = 4` |
| py_d3 | chữ (22 px) | 38 | 290 | | | | `#4E79A7` | | `d = 8` |
| py_d4 | chữ (22 px) | 38 | 170 | | | | `#4E79A7` | | `d = 16` |
| py_formula | chữ (22 px) | 50 | 830 | | | | `#222222` | | `RF khối = 32;  3 khối ⇒ 1 + 3·(1+2+4+8+16) = 94` |
| x_in | khối tensor (dày 16) | 760 | 440 | 120 | 70 | `#EEF3F9` | `#222222` | I01 tensor |  — x: (B,64,N,T) |
| tag_x | chữ (24 px, đậm) | 770 | 530 | | | | `#222222` | | `x  64 × T` |
| conv_f | hộp | 980 | 290 | 190 | 80 | `white` | `#222222` | I04 conv giãn (1,2) | `f` — Conv2d(64→64, kernel (1,2), dilation d), không đệm |
| conv_g | hộp | 980 | 580 | 190 | 80 | `white` | `#222222` | I04 conv giãn (1,2) | `g` — cùng cấu trúc, trọng số khác |
| tanh | tròn (tâm) | 1250 | 330 | r=28 | | `#F0F0F0` | `#222222` | I05 tanh | `tanh` |
| sigm | tròn (tâm) | 1250 | 620 | r=28 | | `#F0F0F0` | `#222222` | I05 σ | `σ` |
| mul | tròn (tâm) | 1340 | 475 | r=26 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| y | khối tensor (dày 14) | 1390 | 440 | 80 | 70 | `#EEF3F9` | `#222222` | I01 tensor |  — y: (B,64,N,T−d) |
| tag_y | chữ (22 px, đậm) | 1290 | 530 | | | | `#222222` | | `y  64 × (T−d)` |
| skip1 | hộp | 1210 | 150 | 110 | 60 | `white` | `#222222` | I03 | `1×1` — Conv1×1(64→256) → nhánh skip |
| cut | hộp nét đứt | 760 | 690 | 120 | 24 | `#DDDDDD` | `#888888` | I04b mất d bước đầu |  — phần mất ở đầu trục thời gian: d bước (không đệm ⇒ nhân quả) |
| tag_cut | chữ (22 px) | 890 | 690 | | | | `#666666` | | `mất d bước đầu` |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| a_split | (905,475) → (940,475) | `#222222` · 3px · không đầu mũi tên |  |
| a_to_f | (940,475) → (940,330) → (980,330) | `#222222` · 3px |  |
| a_to_g | (940,475) → (940,620) → (980,620) | `#222222` · 3px |  |
| a_f | (1170,330) → (1220,330) | `#222222` · 3px |  |
| a_g | (1170,620) → (1220,620) | `#222222` · 3px |  |
| a_tm | (1278,330) → (1340,330) → (1340,449) | `#222222` · 3px |  |
| a_sm | (1278,620) → (1340,620) → (1340,501) | `#222222` · 3px |  |
| a_out | (1366,475) → (1388,475) | `#222222` · 3px | y: cổng xong; nhánh skip rẽ ở đây |
| a_skip | (1377,475) → (1377,180) → (1322,180) | `#888888` · 3px · đứt | skip lấy y ngay sau cổng |
| a_skip_out | (1208,180) → (1100,180) | `#888888` · 3px · đứt | **→ Σ skip** cộng dồn, căn theo bước cuối |

## Chú thích trong hình

Bảng **Chú thích** ở dưới hình: *Kim tự tháp* (chấm rỗng = một bước thời gian, chấm đặc = đầu ra tại `t`, đường = phụ thuộc vào `t` và `t − d`), *Ký hiệu* (chập `(1,2)` giãn `d`, `tanh`, `σ`, `⊙`, tensor), *Nét* (luồng chính, nhánh skip, `d` bước đầu bị mất) và *Ghi nhớ* (`f = tanh(Conv_f x)`, `g = σ(Conv_g x)`, `y = f ⊙ g`; `RF khối = 32`, `3 khối: 1 + 3·31 = 94`).

Ghi chú trên hình: `kernel (1,2) · giãn d · không đệm` trên hộp `f`; `trọng số khác f` dưới hộp `g`; `(B,64,N,T)` trên tensor vào; `đầu ra tại t` cạnh nút gốc; `đầu vào: 32 bước t−31 … t · mỗi chấm = 1 bước thời gian` dưới kim tự tháp.

## Kiểm tra khi vẽ xong

1. Kim tự tháp có **đúng 32 lá** và 1 đỉnh; các cạnh giãn rộng dần khi lên (khoảng cách tap 1, 2, 4, 8, 16).
2. Hai hộp chập `f`, `g` **cùng kiểu, trọng số khác**; chỉ có `f` đi qua `tanh`, chỉ `g` đi qua `σ`.
3. Skip rẽ **sau** `⊙`; đầu ra `y` ngắn hơn `x` đúng `d` bước.
