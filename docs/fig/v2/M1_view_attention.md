# M1 — Chú ý theo view (multi-view fusion)

Bản vẽ draw.io: [drawio/M1_view_attention.drawio](drawio/M1_view_attention.drawio). Tổng quan: [F08_overview.md](F08_overview.md). Code: `models/ceres.py:90–93` (khai báo), `150–156` (chạy).

## Logic

- **Vào:** 4 lát của `X^net` theo cột: routing 5, link 12, traffic 20, energy 11 kênh, dạng `(B, n_v, N, W)`.
- **Stem riêng** cho mỗi view (trọng số khác nhau): `Conv1×1(n_v→32) · GELU · Conv1×1(32→32)`. Ra `h_v ∈ R^{B×32×N×W}`. Xếp chồng thành `hv ∈ R^{B×4×32×N×W}`.
- **Chấm điểm (một mạng chung):** `Conv1×1(32→32) · tanh · Conv1×1(32→1)` áp **riêng cho từng view** (cùng trọng số, `hv.flatten(0,1)`). Mỗi view cho một số `s_v(n,t)` tại mỗi (nút, bước).
- **Chuẩn hoá:** `α = softmax_v(s)` qua 4 view tại từng (nút, bước): `Σ_v α_v(n,t) = 1`.
- **Trộn:** `h(n,t) = Σ_v α_v(n,t)·h_v(n,t)` — `h ∈ R^{B×32×N×W}`.
- **Hai đầu ra phụ:** `α` trả về (`view_weights`) để giải thích (Hình R3a); `h_link` = token **link trước khi trộn** đi sang cổng cạnh `ω` (khối Supports).
- Ablation: `--fusion concat` thay toàn bộ khối này bằng một stem duy nhất trên 48 kênh ghép (α = 1/4 cố định).

Số tham số điểm: `32·32+32 + 32·1+1` (không phụ thuộc số view).

## Cách vẽ

Bốn hàng song song (mỗi view một hàng, màu theo view), mũi tên đi từ trái sang phải; **mạng chấm điểm** bọc trong một khung nét đứt ghi "cùng trọng số ×4" để người đọc hiểu bốn hàng dùng chung một mạng. Softmax vẽ **một** hộp đứng cao suốt bốn hàng (vì nó lấy cả bốn điểm cùng lúc). Từ hộp softmax, mỗi hàng ra một thanh α (độ đậm = màu view), nhân (`⊙`) với token gốc của hàng đó; token gốc đi **vòng dưới** khối chấm điểm và softmax (nét đứt, cùng màu view). Bốn tích gom vào `Σ` rồi ra `h` (32 kênh). Mũi tên đứt đi lên từ cột α với nhãn "α → R3".

## Bảng khối và mũi tên

Toạ độ px trên canvas `1500 × 820`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| FR | khung | 10 | 10 | 1480 | 800 | `#FAFAFA` | `#CCCCCC` |  |  |
| title | chữ (32 px, đậm) | 30 | 24 | | | | `#222222` | | `View attention  (B,4,32,N,W) → (B,32,N,W)` |
| P_routing | khối tensor (dày 8) | 30 | 144 | 84 | 52 | `#D8E4F0` | `#4E79A7` | I01 tensor |  — 5 kênh |
| tag_routing | chữ (24 px) | 128 | 158 | | | | `#222222` | | `5` |
| S_routing | hộp | 180 | 138 | 180 | 64 | `#D8E4F0` | `#4E79A7` | I03 > I05 GELU > I03 | `routing` — stem riêng (trọng số khác nhau cho mỗi view) |
| K_routing | khối tensor (dày 10) | 392 | 152 | 36 | 36 | `#D8E4F0` | `#4E79A7` |  |  — token view: (B,32,N,W) |
| sc1_routing | hộp | 480 | 142 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→32) |
| sct_routing | tròn (tâm) | 610 | 170 | r=22 | | `#F0F0F0` | `#222222` | I05 tanh | `tanh` |
| sc2_routing | hộp | 660 | 142 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→1) |
| s_routing | hộp | 762 | 158 | 44 | 24 | `white` | `#4E79A7` | I25 dải điểm |  — điểm s_routing(n,t): một số thực mỗi (nút, bước) |
| a_routing | hộp | 960 | 158 | 44 | 24 | `#4E79A7` | `#4E79A7` | I25 dải α |  — α_routing(n,t) ≈ 0.12 ví dụ, tổng 4 view = 1 |
| m_routing | tròn (tâm) | 1070 | 170 | r=20 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| P_link | khối tensor (dày 16) | 30 | 284 | 84 | 52 | `#DDEED8` | `#59A14F` | I01 tensor |  — 12 kênh |
| tag_link | chữ (24 px) | 136 | 298 | | | | `#222222` | | `12` |
| S_link | hộp | 180 | 278 | 180 | 64 | `#DDEED8` | `#59A14F` | I03 > I05 GELU > I03 | `link` — stem riêng (trọng số khác nhau cho mỗi view) |
| K_link | khối tensor (dày 10) | 392 | 292 | 36 | 36 | `#DDEED8` | `#59A14F` |  |  — token view: (B,32,N,W) |
| sc1_link | hộp | 480 | 282 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→32) |
| sct_link | tròn (tâm) | 610 | 310 | r=22 | | `#F0F0F0` | `#222222` | I05 tanh | `tanh` |
| sc2_link | hộp | 660 | 282 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→1) |
| s_link | hộp | 762 | 298 | 44 | 24 | `white` | `#59A14F` | I25 dải điểm |  — điểm s_link(n,t): một số thực mỗi (nút, bước) |
| a_link | hộp | 960 | 298 | 44 | 24 | `#59A14F` | `#59A14F` | I25 dải α |  — α_link(n,t) ≈ 0.40 ví dụ, tổng 4 view = 1 |
| m_link | tròn (tâm) | 1070 | 310 | r=20 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| P_traffic | khối tensor (dày 24) | 30 | 424 | 84 | 52 | `#FCE3C8` | `#F28E2B` | I01 tensor |  — 20 kênh |
| tag_traffic | chữ (24 px) | 144 | 438 | | | | `#222222` | | `20` |
| S_traffic | hộp | 180 | 418 | 180 | 64 | `#FCE3C8` | `#F28E2B` | I03 > I05 GELU > I03 | `traffic` — stem riêng (trọng số khác nhau cho mỗi view) |
| K_traffic | khối tensor (dày 10) | 392 | 432 | 36 | 36 | `#FCE3C8` | `#F28E2B` |  |  — token view: (B,32,N,W) |
| sc1_traffic | hộp | 480 | 422 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→32) |
| sct_traffic | tròn (tâm) | 610 | 450 | r=22 | | `#F0F0F0` | `#222222` | I05 tanh | `tanh` |
| sc2_traffic | hộp | 660 | 422 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→1) |
| s_traffic | hộp | 762 | 438 | 44 | 24 | `white` | `#F28E2B` | I25 dải điểm |  — điểm s_traffic(n,t): một số thực mỗi (nút, bước) |
| a_traffic | hộp | 960 | 438 | 44 | 24 | `#F28E2B` | `#F28E2B` | I25 dải α |  — α_traffic(n,t) ≈ 0.28 ví dụ, tổng 4 view = 1 |
| m_traffic | tròn (tâm) | 1070 | 450 | r=20 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| P_energy | khối tensor (dày 14) | 30 | 564 | 84 | 52 | `#EBDDEA` | `#B07AA1` | I01 tensor |  — 11 kênh |
| tag_energy | chữ (24 px) | 134 | 578 | | | | `#222222` | | `11` |
| S_energy | hộp | 180 | 558 | 180 | 64 | `#EBDDEA` | `#B07AA1` | I03 > I05 GELU > I03 | `energy` — stem riêng (trọng số khác nhau cho mỗi view) |
| K_energy | khối tensor (dày 10) | 392 | 572 | 36 | 36 | `#EBDDEA` | `#B07AA1` |  |  — token view: (B,32,N,W) |
| sc1_energy | hộp | 480 | 562 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→32) |
| sct_energy | tròn (tâm) | 610 | 590 | r=22 | | `#F0F0F0` | `#222222` | I05 tanh | `tanh` |
| sc2_energy | hộp | 660 | 562 | 80 | 56 | `white` | `#222222` | I03 | `1×1` — Conv1×1(32→1) |
| s_energy | hộp | 762 | 578 | 44 | 24 | `white` | `#B07AA1` | I25 dải điểm |  — điểm s_energy(n,t): một số thực mỗi (nút, bước) |
| a_energy | hộp | 960 | 578 | 44 | 24 | `#B07AA1` | `#B07AA1` | I25 dải α |  — α_energy(n,t) ≈ 0.20 ví dụ, tổng 4 view = 1 |
| m_energy | tròn (tâm) | 1070 | 590 | r=20 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| SH | khung nét đứt | 460 | 96 | 360 | 574 | `#F5F5F5` | `#888888` |  |  |
| SH_t | chữ (22 px, đậm) | 470 | 102 | | | | `#666666` | | `cùng trọng số ×4` |
| SM | hộp | 840 | 96 | 100 | 574 | `#FFF` | `#444444` | I09 softmax theo trục view |  — softmax qua 4 view tại mỗi (nút, bước) |
| SM_t | chữ (22 px, đậm) | 850 | 102 | | | | `#222222` | | `softmax` |
| SM_t2 | chữ (22 px) | 851 | 130 | | | | `#222222` | | `qua view` |
| sum | tròn (tâm) | 1220 | 380 | r=26 | | `white` | `#222222` | I08 Σ | `Σ` |
| h | khối tensor (dày 12) | 1330 | 360 | 60 | 40 | `#EEF3F9` | `#222222` |  |  — h: (B,32,N,W) |
| tag_h | chữ (26 px, đậm) | 1340 | 410 | | | | `#222222` | | `h  32` |
| badge_L | tròn (tâm) | 440 | 270 | r=13 | | `#59A14F` | `white` | I22 | `L` — token LINK (trước khi trộn) → cổng cạnh |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| a1_routing | (154,170) → (178,170) | `#4E79A7` · 3px |  |
| a2_routing | (360,170) → (390,170) | `#4E79A7` · 3px |  |
| a3_routing | (440,170) → (470,170) | `#4E79A7` · 3px | token → mạng chấm điểm |
| b1_routing | (560,170) → (588,170) | `#222222` · 3px |  |
| b2_routing | (632,170) → (658,170) | `#222222` · 3px |  |
| b3_routing | (740,170) → (760,170) | `#222222` · 3px |  |
| b4_routing | (806,170) → (858,170) | `#4E79A7` · 3px |  |
| b5_routing | (920,170) → (958,170) | `#4E79A7` · 3px |  |
| b6_routing | (1004,170) → (1050,170) | `#4E79A7` · 3px |  |
| t_routing | (432,170) → (432,222) → (1070,222) → (1070,192) | `#4E79A7` · 3px · đứt | token gốc đi vòng phía dưới tới phép nhân (qua dưới khối softmax) |
| c_routing | (1090,170) → (1196,380) | `#4E79A7` · 2px |  |
| a1_link | (162,310) → (178,310) | `#59A14F` · 3px |  |
| a2_link | (360,310) → (390,310) | `#59A14F` · 3px |  |
| a3_link | (440,310) → (470,310) | `#59A14F` · 3px | token → mạng chấm điểm |
| b1_link | (560,310) → (588,310) | `#222222` · 3px |  |
| b2_link | (632,310) → (658,310) | `#222222` · 3px |  |
| b3_link | (740,310) → (760,310) | `#222222` · 3px |  |
| b4_link | (806,310) → (858,310) | `#59A14F` · 3px |  |
| b5_link | (920,310) → (958,310) | `#59A14F` · 3px |  |
| b6_link | (1004,310) → (1050,310) | `#59A14F` · 3px |  |
| t_link | (432,310) → (432,362) → (1070,362) → (1070,332) | `#59A14F` · 3px · đứt | token gốc đi vòng phía dưới tới phép nhân (qua dưới khối softmax) |
| c_link | (1090,310) → (1196,380) | `#59A14F` · 2px |  |
| a1_traffic | (170,450) → (178,450) | `#F28E2B` · 3px |  |
| a2_traffic | (360,450) → (390,450) | `#F28E2B` · 3px |  |
| a3_traffic | (440,450) → (470,450) | `#F28E2B` · 3px | token → mạng chấm điểm |
| b1_traffic | (560,450) → (588,450) | `#222222` · 3px |  |
| b2_traffic | (632,450) → (658,450) | `#222222` · 3px |  |
| b3_traffic | (740,450) → (760,450) | `#222222` · 3px |  |
| b4_traffic | (806,450) → (858,450) | `#F28E2B` · 3px |  |
| b5_traffic | (920,450) → (958,450) | `#F28E2B` · 3px |  |
| b6_traffic | (1004,450) → (1050,450) | `#F28E2B` · 3px |  |
| t_traffic | (432,450) → (432,502) → (1070,502) → (1070,472) | `#F28E2B` · 3px · đứt | token gốc đi vòng phía dưới tới phép nhân (qua dưới khối softmax) |
| c_traffic | (1090,450) → (1196,380) | `#F28E2B` · 2px |  |
| a1_energy | (160,590) → (178,590) | `#B07AA1` · 3px |  |
| a2_energy | (360,590) → (390,590) | `#B07AA1` · 3px |  |
| a3_energy | (440,590) → (470,590) | `#B07AA1` · 3px | token → mạng chấm điểm |
| b1_energy | (560,590) → (588,590) | `#222222` · 3px |  |
| b2_energy | (632,590) → (658,590) | `#222222` · 3px |  |
| b3_energy | (740,590) → (760,590) | `#222222` · 3px |  |
| b4_energy | (806,590) → (858,590) | `#B07AA1` · 3px |  |
| b5_energy | (920,590) → (958,590) | `#B07AA1` · 3px |  |
| b6_energy | (1004,590) → (1050,590) | `#B07AA1` · 3px |  |
| t_energy | (432,590) → (432,642) → (1070,642) → (1070,612) | `#B07AA1` · 3px · đứt | token gốc đi vòng phía dưới tới phép nhân (qua dưới khối softmax) |
| c_energy | (1090,590) → (1196,380) | `#B07AA1` · 2px |  |
| d_out | (1246,380) → (1328,380) | `#222222` · 3px | h = Σ_v α_v ⊙ h_v |
| d_alpha | (982,96) → (982,60) | `#888888` · 3px · đứt | **α → R3** α trả ra (view_weights) để giải thích — Hình R3a |

## Chú thích trong hình

Bảng **Chú thích** ở dưới hình: *View* (bốn màu), *Nét* (luồng chính; nét đứt = token gốc đi vòng tới phép nhân; nét đứt xám = `α` trả ra cho Hình R3a), *Ký hiệu* (`⊙`, `Σ`, `tanh`, tensor) và *Khối nhỏ* (`s` = điểm của view, `α` = trọng số softmax).

Ghi chú trên hình: `(B,32,N,W)` cạnh token và cạnh `h`; `(B,1,N,W)` dưới điểm `s`; `Σ 4 view = 1` trên thanh `α`; `h = Σ_v α_v·h_v` trên tensor `h`; dòng `chung: Conv1×1(32→32) · tanh · Conv1×1(32→1)` dưới khung "cùng trọng số ×4".

## Kiểm tra khi vẽ xong

1. Bốn hàng, mỗi hàng đúng thứ tự: tấm tensor → stem → token → (chấm điểm | nhánh vòng) → α → `⊙`.
2. Khung nét đứt "cùng trọng số ×4" bọc cả bốn mạng chấm điểm; hộp softmax cao suốt bốn hàng.
3. Có đúng **một** `Σ` hội tụ bốn đường; `h` ra ở bên phải; dấu `L` ở hàng link.
