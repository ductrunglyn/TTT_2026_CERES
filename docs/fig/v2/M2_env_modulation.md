# M2 — Điều biến bằng môi trường (FiLM có cổng)

Bản vẽ draw.io: [drawio/M2_env_modulation.drawio](drawio/M2_env_modulation.drawio). Tổng quan: [F08_overview.md](F08_overview.md). Code: `models/ceres.py:98–100` (khai báo), `162–165` (chạy), `139–140` (đọc cổng).

## Logic

- **Vào:** `X^env ∈ R^{B×W×N×10}`: air_temperature, air_humidity, soil_temperature, soil_humidity, ph, ec, light, missing_flag, hour_sin, hour_cos (đã chuẩn hoá).
- **Stem môi trường:** `Conv1×1(10→32) · GELU · Conv1×1(32→64)` → tách đôi theo kênh (`chunk(2, dim=1)`): `γ` (32 kênh), `β` (32 kênh); cả hai cùng cỡ với `h`.
- **Cổng:** `a` là **một** tham số vô hướng (`nn.Parameter(torch.zeros(1))`); `g = tanh(a) ∈ (−1, 1)`.
- **Điều biến:** `h′ = h ⊙ (1 + g·γ) + g·β`. `g` là **một số** nhân chung cho cả γ và β, mọi nút, mọi bước.
- **Khởi tạo:** `a₀ = 0 ⇒ g = 0 ⇒ h′ ≡ h` chính xác; môi trường chỉ được dùng khi huấn luyện đẩy `a` ra khỏi 0. Trong thí nghiệm của bài `g ≈ 0,052` (Hình R3b): môi trường ít đóng góp.
- Ablation: `--no-env` bỏ cả khối này.

## Cách vẽ

Ba hàng chồng nhau, nối bằng các mũi tên đứng:
1. **Hàng trên:** `h` đi thẳng sang phải qua `⊙` rồi `⊕` tới `h′` (hai tấm tensor ở hai đầu, cùng cỡ).
2. **Hàng γ:** `γ → ⊗(g) → ⊕(+1)` rồi đi lên vào `⊙`.
3. **Hàng β:** `β → ⊗(g)` rồi đi lên vào `⊕`.
4. **Cổng** (giữa hai hàng γ và β, chạy từ phải sang trái): hộp `a` (có nhãn `a₀ = 0`) → `tanh` → đồng hồ `g` (kim chỉ 9 giờ) → rẽ chữ T lên `⊗` của γ và xuống `⊗` của β.
5. **Hàng dưới cùng:** chuỗi môi trường `X^env → 1×1 → GELU → 1×1 → tấm 64 kênh` rồi chia đôi lên hàng γ và β (đường thẳng đứng nâu).

## Bảng khối và mũi tên

Toạ độ px trên canvas `1400 × 800`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| FR | khung | 10 | 10 | 1380 | 780 | `#FFFBF3` | `#E5D3A8` |  |  |
| title | chữ (32 px, đậm) | 30 | 24 | | | | `#222222` | | `Điều biến bằng môi trường (FiLM có cổng)` |
| h | khối tensor (dày 12) | 30 | 104 | 84 | 52 | `#EEF3F9` | `#222222` | I01 tensor |  — h: (B,32,N,W) từ view attention |
| tag_h | chữ (26 px, đậm) | 140 | 112 | | | | `#222222` | | `h  32` |
| mul | tròn (tâm) | 1000 | 130 | r=22 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| add | tròn (tâm) | 1120 | 130 | r=22 | | `white` | `#222222` | I07 ⊕ | `⊕` |
| hp | khối tensor (dày 12) | 1230 | 104 | 84 | 52 | `#EEF3F9` | `#222222` | I01 tensor |  — h′: cùng kích thước với h |
| tag_hp | chữ (26 px, đậm) | 1250 | 168 | | | | `#222222` | | `h′  32` |
| gam | khối tensor (dày 8) | 610 | 272 | 56 | 36 | `#FFF` | `#C98200` | I01 tensor |  — γ: (B,32,N,W) |
| tag_gam | chữ (28 px, đậm) | 680 | 276 | | | | `#222222` | | `γ` |
| mg | tròn (tâm) | 780 | 290 | r=20 | | `white` | `#222222` | I06 × | `⊗` — nhân với g |
| p1 | tròn (tâm) | 900 | 290 | r=22 | | `white` | `#222222` | I07 +1 | `+1` |
| bet | khối tensor (dày 8) | 610 | 432 | 56 | 36 | `#FFF` | `#C98200` | I01 tensor |  — β: (B,32,N,W) |
| tag_bet | chữ (28 px, đậm) | 680 | 436 | | | | `#222222` | | `β` |
| mb | tròn (tâm) | 780 | 450 | r=20 | | `white` | `#222222` | I06 × | `⊗` |
| a_par | hộp | 1000 | 344 | 70 | 52 | `white` | `#C98200` | I26 tham số vô hướng | `a` — nn.Parameter(1), khởi tạo 0 |
| tag_a0 | chữ (22 px) | 1004 | 400 | | | | `#8F6000` | | `a₀ = 0` |
| tanh | tròn (tâm) | 910 | 370 | r=24 | | `#F0F0F0` | `#222222` | I05 tanh | `tanh` |
| gdial | tròn (tâm) | 810 | 370 | r=28 | | `white` | `#C98200` | I10 đồng hồ cổng |  — g = tanh(a) ∈ (−1,1); a=0 ⇒ g=0 ⇒ h′ ≡ h chính xác |
| tag_g | chữ (28 px, đậm) | 770 | 346 | | | | `#222222` | | `g` |
| P_env | khối tensor (dày 12) | 30 | 614 | 84 | 52 | `#E8DFD0` | `#8C6D46` | I01 tensor |  — 10 kênh môi trường |
| tag_env | chữ (24 px) | 142 | 628 | | | | `#222222` | | `10` |
| lab_env | chữ (24 px, đậm) | 30 | 676 | | | | `#222222` | | `X^env  W×40×10` |
| st1 | hộp | 190 | 610 | 120 | 60 | `#E8DFD0` | `#8C6D46` | I03 | `1×1` — Conv1×1(10→32) |
| gelu | tròn (tâm) | 360 | 640 | r=22 | | `#F0F0F0` | `#222222` | I05 GELU | `GELU` |
| st2 | hộp | 410 | 610 | 120 | 60 | `#E8DFD0` | `#8C6D46` | I03 | `1×1` — Conv1×1(32→64) |
| o64 | khối tensor (dày 10) | 570 | 622 | 40 | 36 | `#E8DFD0` | `#8C6D46` |  |  — 64 kênh, tách đôi: chunk(2, dim=1) |
| tag_64 | chữ (22 px) | 570 | 668 | | | | `#222222` | | `64 = 32 + 32` |
| note_id | chữ (24 px) | 640 | 560 | | | | `#8F6000` | | `Khởi tạo: g = 0 ⇒ nhánh môi trường đóng góp đúng 0` |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| a_h | (140,130) → (976,130) | `#222222` · 3px | h đi thẳng vào phép nhân |
| a_mm | (1024,130) → (1096,130) | `#222222` · 3px |  |
| a_out | (1144,130) → (1228,130) | `#222222` · 3px |  |
| a_g1 | (676,290) → (758,290) | `#222222` · 3px |  |
| a_g2 | (802,290) → (876,290) | `#222222` · 3px |  |
| a_g3 | (924,290) → (1000,290) → (1000,154) | `#222222` · 3px | (1 + g·γ) nhân từng phần tử với h |
| a_b1 | (676,450) → (758,450) | `#222222` · 3px |  |
| a_b2 | (802,450) → (1120,450) → (1120,154) | `#222222` · 3px | g·β cộng vào |
| a_a_t | (1000,370) → (934,370) | `#222222` · 3px |  |
| a_t_g | (886,370) → (838,370) | `#222222` · 3px |  |
| a_gj | (782,370) → (760,370) | `#C98200` · 3px · không đầu mũi tên |  |
| a_gup | (760,370) → (760,312) | `#C98200` · 3px |  |
| a_gdn | (760,370) → (760,428) | `#C98200` · 3px |  |
| a_e1 | (150,640) → (188,640) | `#8C6D46` · 3px |  |
| a_e2 | (310,640) → (338,640) | `#8C6D46` · 3px |  |
| a_e3 | (382,640) → (408,640) | `#8C6D46` · 3px |  |
| a_e4 | (530,640) → (568,640) | `#8C6D46` · 3px |  |
| a_e5 | (630,640) → (560,640) | `#8C6D46` · 3px · không đầu mũi tên |  |
| a_split_g | (560,640) → (560,290) → (608,290) | `#8C6D46` · 3px | nửa đầu = γ |
| a_split_b | (560,450) → (608,450) | `#8C6D46` · 3px | nửa sau = β |

## Chú thích trong hình

Bảng **Chú thích** ở dưới hình: *Ký hiệu* (`⊙`, `⊕`, `⊗`, `tanh`, đồng hồ cổng với kim 9 giờ = `g = 0`), *Nét và màu* (đường chính `h`, nhánh môi trường nâu, tín hiệu cổng vàng, tensor) và *Ghi nhớ* (`a₀ = 0 → g = 0 → h′ = h` chính xác; `(γ, β)` là hai nửa 32 kênh của 64).

Ghi chú trên hình: công thức `h′ = h·(1 + g·γ) + g·β` cạnh tiêu đề; `(B,32,N,W)` cạnh `h`, `h′`, `γ`, `β`; `10 → 32` và `32 → 64` trên hai hộp 1×1 của chuỗi môi trường; `−1 < g < 1` dưới đồng hồ cổng; `1 số vô hướng` dưới tham số `a`.

## Kiểm tra khi vẽ xong

1. Hàng trên không có phép tính nào ngoài `⊙`, `⊕`; mọi tính toán môi trường ở các hàng dưới.
2. Đồng hồ `g` là **một** khối duy nhất cấp cho cả hai `⊗`.
3. Chuỗi môi trường kết thúc ở tấm `64 = 32 + 32` rồi **tách đôi**.
