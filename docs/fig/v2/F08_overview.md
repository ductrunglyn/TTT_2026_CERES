# F08 (v2) — Tổng quan kiến trúc CERES

Bản vẽ draw.io: [drawio/F08_overview.drawio](drawio/F08_overview.drawio). Bản này **thay** `../F08_arch.md`. Biểu tượng: [ICONS.md](ICONS.md); chi tiết từng module: [M1](M1_view_attention.md) (chú ý theo view), [M2](M2_env_modulation.md) (điều biến môi trường), [M3](M3_gated_dilated_conv.md) (chập giãn có cổng), [M4](M4_graph_conv.md) (chập đồ thị); đầu vào [F07](F07_input.md), support [F09](F09_routing_supports.md), đầu ra [F10](F10_outputs.md).

## 1. Cách đọc hình

Bốn khung và hai dải phụ. **Đọc theo số**: `1 Encode` (trên-trái) → mũi tên dài đi xuống máng ngang → `2 Core layer` (một lớp mở ra, lặp ×15) → khối đọc ra bên phải (không đánh số) → mũi tên đi lên → `4 Heads` (trên-phải). `3 Supports` (dưới-giữa) cấp bốn ma trận lên khối tích chập đồ thị của lõi. `Depth` (dưới-trái) cho thấy các độ giãn và trường nhìn.

Hình ít chữ: mỗi khối chỉ có một nhãn ≤ 3 từ hoặc ký hiệu; tất cả giải thích nằm ở bảng dưới và ở các tệp module.

## 2. Logic thật của code (tên tệp : dòng, `CERES/models/ceres.py` nếu không ghi khác)

| # | Sự thật | Dòng |
|---|---|---|
| 1 | `X^net` được **cắt theo cột** thành 4 view (5, 12, 20, 11 kênh); mỗi view có stem riêng `Conv1×1(n→32) · GELU · Conv1×1(32→32)` | 85–92, 151 |
| 2 | Chú ý theo view: **một** mạng chấm điểm dùng chung cho 4 view `Conv1×1(32→32) · tanh · Conv1×1(32→1)`, điểm của từng view tính **riêng**, rồi `softmax` qua 4 view tại **từng (nút, bước)**; `h = Σ_v α_v·h_v` (32 kênh) | 93, 152–155 |
| 3 | Môi trường: `Conv1×1(10→32) · GELU · Conv1×1(32→64)` → tách đôi `(γ, β)` mỗi nửa 32 kênh; `h ← h·(1 + g·γ) + g·β`, `g = tanh(a)`, `a` là một tham số vô hướng khởi tạo **0** ⇒ lúc đầu `h′ ≡ h` | 99–100, 162–165 |
| 4 | Trọng số cạnh `ω = σ(Conv1×1(32→1)(h_link))` lấy từ **đầu ra stem link (trước khi trộn view)**; cây `π` + `ω` → `A_up_t`, `A_down_t` bằng `routing_supports` | 113, 156, 172–175; `data/graph.py:45–61` |
| 5 | Bốn support theo thứ tự `[A_dist, A_adp, A_up, A_down]`: `A_dist` = nhân Gauss `exp(−(d/σ)²)` cho cặp ≤ 25 m rồi chuẩn hoá hàng (`D⁻¹A`), **tĩnh**; `A_adp = softmax(ReLU(E₁E₂), theo hàng)`, `E₁ ∈ R^{40×10}`, `E₂ ∈ R^{10×40}` là tham số học; `A_up`, `A_down` đổi theo từng bước | 107–111, 167–175; `data/graph.py:17–33` |
| 6 | `start_conv`: `Conv1×1(32→64)` (`d_view=32` → `residual_channels=64`) | 116, 177 |
| 7 | **Một lớp** (15 lần; độ giãn 1, 2, 4, 8, 16 lặp 3 khối; kernel `(1,2)`, không đệm): `f = tanh(Conv_f(x))`, `g = σ(Conv_g(x))`, `y = f ⊙ g` (64 kênh) → **nhánh skip** `Conv1×1(64→256)` lấy `y` → tích chập đồ thị trên `y` → `+ x` (residual, căn theo bước cuối) → `BatchNorm` | 120–130, 179–186 |
| 8 | Tích chập đồ thị bậc 2: nối `[y, A·y, A²·y]` cho **cả 4 support** = `(2×4+1)×64 = 576` kênh → `Conv1×1(576→64)` → **dropout 0,3** (dropout nằm *trong* khối này, trước phép cộng residual) | 52–69 |
| 9 | Skip cộng dồn qua 15 lớp, căn theo bước cuối. **Đầu ra của lớp 15 không được dùng**; khối đọc ra chỉ lấy tổng skip | 183, 188 |
| 10 | Đọc ra: `z = ReLU(Conv1×1(256→256)(ReLU(Σ skip)))`, `z ∈ R^{256}` | 188 |
| 11 | Hai head `Conv1×1(256→6)` và `Conv1×1(256→65)` (= 5 nguyên nhân × 13 bin) | 135–136, 190–191 |
| 12 | Mất mát `L = CE_w(state) + κ·NLL_hazard`, `κ = 1`; `CE_w` trên mọi nút–bước không bị che (trọng số lớp ∝ tần suất^(−1/2)); `NLL` chỉ trên nút–bước bất thường, dùng head của **nguyên nhân thật**, có kiểm duyệt | `models/losses.py:25–33, 66–87` |
| 13 | T1 = `argmax` softmax trạng thái; T2 = giải mã không tham số theo từng (nút, nguyên nhân); T3 lúc suy luận = `S(h) = Σ_c p_c·S_c(h)` với `p_c` = softmax trạng thái lấy 5 nguyên nhân rồi chuẩn hoá lại | `decode/episodes.py:28–44`; `losses.py:36–47` |
| 14 | Nhân quả: mỗi lớp thu ngắn trục thời gian đúng `d` bước (không đệm); tổng thu ngắn `3·31 = 93`; đầu ra tại `t` chỉ nhìn `t−93 … t`; `RF = 94` | 119–131 |

## 3. Khác biệt so với bản cũ (`../F08_arch.md`) — đã sửa trong bản v2

1. Bản cũ không vẽ đường **link-stem → cổng cạnh `ω` → `A_up`, `A_down`**; v2 có (đầu nối `L` ở khung 1 và khung 3).
2. Bản cũ cho mũi tên "four supports" đáp vào ô `residual and norm`; đúng ra support đi vào **khối tích chập đồ thị** (v2 sửa).
3. Bản cũ gộp "BN, dropout" vào một ô sau tích chập đồ thị; thứ tự đúng: tích chập đồ thị **bao gồm** dropout → `⊕` residual → `BN`.
4. Bản cũ để nhánh skip mơ hồ; đúng: skip rẽ **ngay sau cổng `f ⊙ g`**, trước tích chập đồ thị.
5. Bản cũ nối "core → readout" thiếu; đúng: khối đọc ra nhận **tổng skip**, không nhận đầu ra lớp cuối.
6. `λ` → **`κ`** (đồng bộ với bài).
7. Bản cũ ghi `A_dist` "static" mà không nói nó là nhân Gauss chuẩn hoá hàng và `A_adp` từ `E₁, E₂`; v2 vẽ cả hai đường tính.
8. Bản cũ không nối `p_c` từ head trạng thái sang T3; v2 có mũi tên `p_c`.

## Bảng khối và mũi tên

Toạ độ px trên canvas `1600 × 1200`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| FR_enc | khung | 20 | 20 | 880 | 440 | `#F7F9FC` | `#C8D3E3` |  |  |
| FR_head | khung | 920 | 20 | 660 | 440 | `#FBF8F3` | `#E0D5C3` |  |  |
| FR_core | khung | 20 | 480 | 1280 | 330 | `#F6FAFE` | `#4E79A7` |  |  |
| FR_read | khung | 1320 | 480 | 260 | 330 | `#FAFAFA` | `#BBBBBB` |  |  |
| FR_stack | khung | 20 | 830 | 520 | 350 | `#F8F8F8` | `#CCCCCC` |  |  |
| FR_sup | khung | 560 | 830 | 1020 | 350 | `#FBF5F7` | `#D9BBCB` |  |  |
| H1 | chữ (32 px, đậm) | 40 | 30 | | | | `#222222` | | `1  Encode` |
| H2 | chữ (32 px, đậm) | 40 | 490 | | | | `#222222` | | `2  Core layer` |
| H3 | chữ (32 px, đậm) | 580 | 840 | | | | `#222222` | | `3  Supports` |
| H4 | chữ (32 px, đậm) | 940 | 30 | | | | `#222222` | | `4  Heads` |
| H5 | chữ (32 px, đậm) | 40 | 840 | | | | `#222222` | | `Depth` |
| P_routing | khối tensor (dày 8) | 40 | 74 | 84 | 52 | `#D8E4F0` | `#4E79A7` | I01 tensor |  — 5 kênh của view routing |
| tag_routing | chữ (24 px) | 138 | 88 | | | | `#222222` | | `5` |
| S_routing | hộp | 210 | 72 | 140 | 56 | `#D8E4F0` | `#4E79A7` | I03 1x1 > I05 GELU > I03 1x1 | `routing` — stem riêng: Conv1×1(n→32) · GELU · Conv1×1(32→32) |
| O_routing | khối tensor (dày 8) | 366 | 86 | 24 | 28 | `#D8E4F0` | `#4E79A7` | I01 tensor |  — 32 kênh |
| P_link | khối tensor (dày 16) | 40 | 144 | 84 | 52 | `#DDEED8` | `#59A14F` | I01 tensor |  — 12 kênh của view link |
| tag_link | chữ (24 px) | 146 | 158 | | | | `#222222` | | `12` |
| S_link | hộp | 210 | 142 | 140 | 56 | `#DDEED8` | `#59A14F` | I03 1x1 > I05 GELU > I03 1x1 | `link` — stem riêng: Conv1×1(n→32) · GELU · Conv1×1(32→32) |
| O_link | khối tensor (dày 8) | 366 | 156 | 24 | 28 | `#DDEED8` | `#59A14F` | I01 tensor |  — 32 kênh |
| P_traffic | khối tensor (dày 24) | 40 | 214 | 84 | 52 | `#FCE3C8` | `#F28E2B` | I01 tensor |  — 20 kênh của view traffic |
| tag_traffic | chữ (24 px) | 154 | 228 | | | | `#222222` | | `20` |
| S_traffic | hộp | 210 | 212 | 140 | 56 | `#FCE3C8` | `#F28E2B` | I03 1x1 > I05 GELU > I03 1x1 | `traffic` — stem riêng: Conv1×1(n→32) · GELU · Conv1×1(32→32) |
| O_traffic | khối tensor (dày 8) | 366 | 226 | 24 | 28 | `#FCE3C8` | `#F28E2B` | I01 tensor |  — 32 kênh |
| P_energy | khối tensor (dày 14) | 40 | 284 | 84 | 52 | `#EBDDEA` | `#B07AA1` | I01 tensor |  — 11 kênh của view energy |
| tag_energy | chữ (24 px) | 144 | 298 | | | | `#222222` | | `11` |
| S_energy | hộp | 210 | 282 | 140 | 56 | `#EBDDEA` | `#B07AA1` | I03 1x1 > I05 GELU > I03 1x1 | `energy` — stem riêng: Conv1×1(n→32) · GELU · Conv1×1(32→32) |
| O_energy | khối tensor (dày 8) | 366 | 296 | 24 | 28 | `#EBDDEA` | `#B07AA1` | I01 tensor |  — 32 kênh |
| lab_net | chữ (24 px, đậm) | 40 | 344 | | | | `#222222` | | `X^net  W×40×48` |
| P_env | khối tensor (dày 12) | 40 | 372 | 84 | 52 | `#E8DFD0` | `#8C6D46` | I01 tensor |  — 10 kênh môi trường |
| tag_env | chữ (24 px) | 142 | 386 | | | | `#222222` | | `10` |
| lab_env | chữ (24 px, đậm) | 40 | 430 | | | | `#222222` | | `X^env  W×40×10` |
| S_env | hộp | 210 | 370 | 140 | 56 | `#E8DFD0` | `#8C6D46` | I03 1x1 > I05 GELU > I03 1x1 | `env` — Conv1×1(10→32) · GELU · Conv1×1(32→64) |
| O_env | khối tensor (dày 8) | 366 | 384 | 24 | 28 | `#E8DFD0` | `#8C6D46` |  |  — 64 kênh = γ(32) + β(32) |
| badge_L | tròn (tâm) | 400 | 138 | r=13 | | `#59A14F` | `white` | I22 đầu nối ngoài trang | `L` — rẽ nhánh từ đầu ra stem LINK sang khối 3 (cổng cạnh) |
| M1 | khung | 430 | 62 | 260 | 288 | `#F3F3F3` | `#222222` |  |  |
| M1_t | chữ (22 px, đậm) | 440 | 66 | | | | `#222222` | | `view attention` |
| tok_routing | tròn (tâm) | 452 | 100 | r=9 | | `#4E79A7` | `#4E79A7` | I01 mini |  |
| al_routing | hộp | 490 | 91 | 24 | 18 | `#4E79A7` | `#4E79A7` | I09 thanh α |  — độ dài ∝ α_routing(n,t); tổng 4 thanh = 1 |
| tok_link | tròn (tâm) | 452 | 170 | r=9 | | `#59A14F` | `#59A14F` | I01 mini |  |
| al_link | hộp | 490 | 161 | 80 | 18 | `#59A14F` | `#59A14F` | I09 thanh α |  — độ dài ∝ α_link(n,t); tổng 4 thanh = 1 |
| tok_traffic | tròn (tâm) | 452 | 240 | r=9 | | `#F28E2B` | `#F28E2B` | I01 mini |  |
| al_traffic | hộp | 490 | 231 | 56 | 18 | `#F28E2B` | `#F28E2B` | I09 thanh α |  — độ dài ∝ α_traffic(n,t); tổng 4 thanh = 1 |
| tok_energy | tròn (tâm) | 452 | 310 | r=9 | | `#B07AA1` | `#B07AA1` | I01 mini |  |
| al_energy | hộp | 490 | 301 | 40 | 18 | `#B07AA1` | `#B07AA1` | I09 thanh α |  — độ dài ∝ α_energy(n,t); tổng 4 thanh = 1 |
| sum_att | tròn (tâm) | 655 | 206 | r=22 | | `white` | `#222222` | I08 Σ | `Σ` |
| alpha_t | chữ (26 px, đậm) | 580 | 88 | | | | `#222222` | | `α` |
| M2 | khung | 720 | 100 | 170 | 260 | `#FFF6E6` | `#C98200` |  |  |
| M2_t | chữ (22 px, đậm) | 730 | 106 | | | | `#222222` | | `env gate` |
| mul | tròn (tâm) | 775 | 200 | r=20 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| add | tròn (tâm) | 845 | 200 | r=20 | | `white` | `#222222` | I07 ⊕ | `⊕` |
| gate | tròn (tâm) | 810 | 310 | r=26 | | `white` | `#C98200` | I10 đồng hồ cổng |  — g = tanh(a), a₀ = 0 ⇒ g = 0 lúc khởi tạo |
| g_t | chữ (26 px, đậm) | 842 | 296 | | | | `#222222` | | `g` |
| gam_t | chữ (24 px) | 745 | 232 | | | | `#222222` | | `γ` |
| bet_t | chữ (24 px) | 852 | 232 | | | | `#222222` | | `β` |
| startconv | hộp | 50 | 570 | 110 | 64 | `white` | `#222222` | I03 1×1 | `1×1` — Conv1×1(32→64) |
| tag_start | chữ (24 px) | 50 | 642 | | | | `#222222` | | `32→64` |
| x_in | khối tensor (dày 12) | 190 | 572 | 44 | 60 | `#EEF3F9` | `#222222` | I01 tensor |  — x: (B,64,N,T) |
| tag_xin | chữ (24 px) | 190 | 650 | | | | `#222222` | | `64` |
| conv_f | hộp | 290 | 540 | 150 | 60 | `white` | `#222222` | I04 conv giãn (1,2) | `f` — Conv(1,2) giãn d, 64→64 |
| conv_g | hộp | 290 | 622 | 150 | 60 | `white` | `#222222` | I04 conv giãn (1,2) | `g` — Conv(1,2) giãn d, 64→64 |
| tanh | tròn (tâm) | 480 | 570 | r=22 | | `#F0F0F0` | `#222222` | I05 tanh | `tanh` |
| sigm | tròn (tâm) | 480 | 652 | r=22 | | `#F0F0F0` | `#222222` | I05 σ | `σ` |
| gate_mul | tròn (tâm) | 545 | 611 | r=20 | | `white` | `#222222` | I06 ⊙ | `⊙` |
| skipconv | hộp | 565 | 500 | 90 | 44 | `white` | `#222222` | I03 1×1 | `1×1` — Conv1×1(64→256) |
| tag_skip | chữ (24 px) | 662 | 512 | | | | `#222222` | | `256` |
| gconv | hộp | 780 | 540 | 300 | 200 | `white` | `#222222` | I14 khối graph conv |  — xem M4 |
| cat0 | hộp | 800 | 565 | 70 | 10 | `#555555` | `#555555` |  |  — x |
| cat1 | hộp | 800 | 579 | 70 | 10 | `#999999` | `#999999` |  |  — A_dist·x |
| cat2 | hộp | 800 | 593 | 70 | 10 | `#999999` | `#999999` |  |  — A_dist²·x |
| cat3 | hộp | 800 | 607 | 70 | 10 | `#B07AA1` | `#B07AA1` |  |  — A_adp·x |
| cat4 | hộp | 800 | 621 | 70 | 10 | `#B07AA1` | `#B07AA1` |  |  — A_adp²·x |
| cat5 | hộp | 800 | 635 | 70 | 10 | `#08306B` | `#08306B` |  |  — A_up·x |
| cat6 | hộp | 800 | 649 | 70 | 10 | `#08306B` | `#08306B` |  |  — A_up²·x |
| cat7 | hộp | 800 | 663 | 70 | 10 | `#5B8FD6` | `#5B8FD6` |  |  — A_down·x |
| cat8 | hộp | 800 | 677 | 70 | 10 | `#5B8FD6` | `#5B8FD6` |  |  — A_down²·x |
| tag_cat | chữ (24 px) | 800 | 700 | | | | `#222222` | | `9×64` |
| gc_1x1 | hộp | 900 | 590 | 90 | 50 | `white` | `#222222` | I03 1×1 | `1×1` — Conv1×1(576→64) |
| gc_drop | hộp | 1010 | 595 | 40 | 40 | `white` | `#222222` | I11 dropout |  — dropout 0,3 |
| res_add | tròn (tâm) | 1130 | 611 | r=20 | | `white` | `#222222` | I07 ⊕ | `⊕` |
| bn | hộp | 1170 | 580 | 90 | 62 | `#F0F0F0` | `#222222` | I12 BN | `BN` — BatchNorm2d(64) |
| loop_badge | hộp | 700 | 772 | 90 | 36 | `white` | `#555555` |  | `×15` |
| sum_skip | tròn (tâm) | 1400 | 522 | r=24 | | `white` | `#222222` | I08 Σ | `Σ` — tổng 15 nhánh skip (256 kênh) |
| relu1 | tròn (tâm) | 1400 | 590 | r=20 | | `#F0F0F0` | `#222222` | I05 ReLU | `R` |
| end1x1 | hộp | 1360 | 625 | 80 | 44 | `white` | `#222222` | I03 1×1 | `1×1` — Conv1×1(256→256) |
| relu2 | tròn (tâm) | 1400 | 705 | r=20 | | `#F0F0F0` | `#222222` | I05 ReLU | `R` |
| z | khối tensor (dày 12) | 1375 | 745 | 50 | 40 | `#EEF3F9` | `#222222` | I01 tensor |  — z: (B,256,N,L) |
| tag_z | chữ (24 px, đậm) | 1445 | 752 | | | | `#222222` | | `z 256` |
| H_state | hộp | 950 | 340 | 280 | 80 | `#E8F1FA` | `#0072B2` | I03 1×1 + I18 6 cột lớp |  — Conv1×1(256→6): logit 6 lớp |
| tag_hs | chữ (26 px, đậm) | 1150 | 372 | | | | `#0B4F7C` | | `6` |
| H_haz | hộp | 1310 | 340 | 260 | 80 | `#FDEBE0` | `#D55E00` | I03 1×1 + I19 lưới 5×13 |  — Conv1×1(256→65) = 5 nguyên nhân × 13 bin |
| tag_hh | chữ (26 px, đậm) | 1470 | 372 | | | | `#8F3C00` | | `5×13` |
| L_ce | hộp nét đứt | 1090 | 312 | 110 | 28 | `white` | `#888888` |  | `CE_w` — mất mát trạng thái, mọi nút–bước không bị che |
| L_nll | hộp nét đứt | 1440 | 312 | 130 | 26 | `white` | `#888888` |  | `κ·NLL` — chỉ trên nút–bước bất thường, dùng head của nguyên nhân THẬT |
| T1 | hộp | 950 | 205 | 280 | 90 | `white` | `#222222` | I17 dải trạng thái + argmax |  — T1: argmax 6 lớp theo từng bước |
| bT1 | tròn (tâm) | 975 | 240 | r=18 | | `#222222` | `#222222` |  | `T1` |
| T2 | hộp | 950 | 70 | 280 | 100 | `white` | `#222222` | I20 giải mã đợt |  — T2: nối khe ≤ G_c, bỏ đoạn < M_c (theo từng nguyên nhân, không tham số học) |
| bT2 | tròn (tâm) | 975 | 105 | r=18 | | `#222222` | `#222222` |  | `T2` |
| T3 | hộp | 1310 | 205 | 260 | 105 | `white` | `#222222` | I21 hỗn hợp sống sót |  — T3: S(h)=Σ_c p_c·S_c(h), trung vị = biên bin đầu tiên có S ≤ 0,5 |
| bT3 | tròn (tâm) | 1335 | 245 | r=18 | | `#222222` | `#222222` |  | `T3` |
| leg_N | hộp | 1310 | 80 | 36 | 36 | `#BDBDBD` | `#BDBDBD` |  |  — chú giải lớp N |
| legt_N | chữ (18 px) | 1310 | 120 | | | | `#222222` | | `N` |
| leg_CB | hộp | 1354 | 80 | 36 | 36 | `#E69F00` | `#E69F00` |  |  — chú giải lớp CB |
| legt_CB | chữ (18 px) | 1354 | 120 | | | | `#222222` | | `CB` |
| leg_INT | hộp | 1398 | 80 | 36 | 36 | `#CC79A7` | `#CC79A7` |  |  — chú giải lớp INT |
| legt_INT | chữ (18 px) | 1394 | 120 | | | | `#222222` | | `INT` |
| leg_LD | hộp | 1442 | 80 | 36 | 36 | `#009E73` | `#009E73` |  |  — chú giải lớp LD |
| legt_LD | chữ (18 px) | 1442 | 120 | | | | `#222222` | | `LD` |
| leg_NF | hộp | 1486 | 80 | 36 | 36 | `#D55E00` | `#D55E00` |  |  — chú giải lớp NF |
| legt_NF | chữ (18 px) | 1486 | 120 | | | | `#222222` | | `NF` |
| leg_BD | hộp | 1530 | 80 | 36 | 36 | `#0072B2` | `#0072B2` |  |  — chú giải lớp BD |
| legt_BD | chữ (18 px) | 1530 | 120 | | | | `#222222` | | `BD` |
| blk0 | chữ (22 px, đậm) | 34 | 920 | | | | `#222222` | | `B1` |
| dil0_0 | hộp | 80 | 900 | 56 | 56 | `white` | `#4E79A7` |  | `1` — giãn d=1 |
| dil0_1 | hộp | 152 | 900 | 56 | 56 | `white` | `#4E79A7` |  | `2` — giãn d=2 |
| dil0_2 | hộp | 224 | 900 | 56 | 56 | `white` | `#4E79A7` |  | `4` — giãn d=4 |
| dil0_3 | hộp | 296 | 900 | 56 | 56 | `white` | `#4E79A7` |  | `8` — giãn d=8 |
| dil0_4 | hộp | 368 | 900 | 56 | 56 | `white` | `#4E79A7` |  | `16` — giãn d=16 |
| blk1 | chữ (22 px, đậm) | 34 | 1000 | | | | `#222222` | | `B2` |
| dil1_0 | hộp | 80 | 980 | 56 | 56 | `white` | `#4E79A7` |  | `1` — giãn d=1 |
| dil1_1 | hộp | 152 | 980 | 56 | 56 | `white` | `#4E79A7` |  | `2` — giãn d=2 |
| dil1_2 | hộp | 224 | 980 | 56 | 56 | `white` | `#4E79A7` |  | `4` — giãn d=4 |
| dil1_3 | hộp | 296 | 980 | 56 | 56 | `white` | `#4E79A7` |  | `8` — giãn d=8 |
| dil1_4 | hộp | 368 | 980 | 56 | 56 | `white` | `#4E79A7` |  | `16` — giãn d=16 |
| blk2 | chữ (22 px, đậm) | 34 | 1080 | | | | `#222222` | | `B3` |
| dil2_0 | hộp | 80 | 1060 | 56 | 56 | `white` | `#4E79A7` |  | `1` — giãn d=1 |
| dil2_1 | hộp | 152 | 1060 | 56 | 56 | `white` | `#4E79A7` |  | `2` — giãn d=2 |
| dil2_2 | hộp | 224 | 1060 | 56 | 56 | `white` | `#4E79A7` |  | `4` — giãn d=4 |
| dil2_3 | hộp | 296 | 1060 | 56 | 56 | `white` | `#4E79A7` |  | `8` — giãn d=8 |
| dil2_4 | hộp | 368 | 1060 | 56 | 56 | `white` | `#4E79A7` |  | `16` — giãn d=16 |
| rf | hộp | 436 | 985 | 92 | 50 | `white` | `#222222` |  | `RF 94` |
| rf_formula | chữ (24 px) | 80 | 1150 | | | | `#222222` | | `1 + 3·(1+2+4+8+16) = 94` |
| A_up | hộp | 640 | 900 | 60 | 60 | `white` | `#08306B` | I14b ma trận 40×40 + mũi tên lên |  — A_up_t: con→cha |
| A_down | hộp | 740 | 900 | 60 | 60 | `white` | `#5B8FD6` | I14b ma trận + mũi tên xuống |  — A_down_t: cha→con |
| A_adp | hộp | 1060 | 900 | 60 | 60 | `white` | `#B07AA1` | I14b ma trận chấm |  — A_adp (tự học, tĩnh theo t) |
| A_dist | hộp | 1160 | 900 | 60 | 60 | `white` | `#999999` | I14b ma trận xám |  — A_dist (tĩnh) |
| lA1 | chữ (22 px) | 645 | 964 | | | | `#222222` | | `A_up` |
| lA2 | chữ (22 px) | 738 | 964 | | | | `#222222` | | `A_down` |
| lA3 | chữ (22 px) | 1065 | 964 | | | | `#222222` | | `A_adp` |
| lA4 | chữ (22 px) | 1160 | 964 | | | | `#222222` | | `A_dist` |
| tag_sup | chữ (24 px) | 948 | 846 | | | | `#222222` | | `4 × N×N` |
| tree_chip | hộp | 640 | 1000 | 180 | 56 | `white` | `#08306B` | I15 cây | `tree → A` — routing_supports(π, ω) |
| P_pi | khối tensor (dày 8) | 610 | 1095 | 56 | 40 | `#D8E4F0` | `#4E79A7` | I01 tensor số nguyên |  — π: (B,W,N) id cha; −1 không tuyến, 0 sink |
| tag_pi | chữ (26 px, đậm) | 612 | 1140 | | | | `#222222` | | `π` |
| badge_L2 | tròn (tâm) | 722 | 1130 | r=13 | | `#59A14F` | `white` | I22 | `L` — nhận từ stem link (khối 1) |
| edge_gate | hộp | 750 | 1105 | 90 | 50 | `white` | `#59A14F` | I03 1×1 + I05 σ | `1×1·σ` — Conv1×1(32→1) rồi sigmoid → ω ∈ (0,1) |
| sm_chip | hộp | 1040 | 990 | 100 | 40 | `white` | `#B07AA1` | I09 softmax theo hàng | `softmax` — softmax theo hàng (dim=1) |
| relu_ad | tròn (tâm) | 1090 | 1062 | r=18 | | `#F0F0F0` | `#222222` | I05 ReLU | `R` |
| mm | tròn (tâm) | 1090 | 1110 | r=18 | | `white` | `#222222` | I23 nhân ma trận | `@` |
| E1 | hộp | 1050 | 1140 | 36 | 36 | `white` | `#B07AA1` |  | `E₁` — 40×10, tham số học |
| E2 | hộp | 1100 | 1140 | 36 | 36 | `white` | `#B07AA1` |  | `E₂` — 10×40, tham số học |
| rownorm | hộp | 1140 | 990 | 100 | 40 | `white` | `#999999` |  | `D⁻¹` — chuẩn hoá hàng |
| gauss | hộp | 1140 | 1048 | 100 | 40 | `white` | `#999999` |  | `e^−d²` — nhân Gauss cho cặp ≤ 25 m (σ = độ lệch chuẩn các khoảng cách đó) |
| meta | hộp | 1150 | 1110 | 80 | 60 | `white` | `#999999` | I24 bản đồ nút |  — node_metadata: (x_m, y_m) của 40 nút |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| a_in_routing | (162,100) → (208,100) | `#4E79A7` · 3px | cắt đúng cột của view từ X^net |
| a_st_routing | (350,100) → (364,100) | `#4E79A7` · 3px |  |
| a_tok_routing | (398,100) → (443,100) | `#4E79A7` · 3px | token view v: (B,32,N,W) |
| a_in_link | (170,170) → (208,170) | `#59A14F` · 3px | cắt đúng cột của view từ X^net |
| a_st_link | (350,170) → (364,170) | `#59A14F` · 3px |  |
| a_tok_link | (398,170) → (443,170) | `#59A14F` · 3px | token view v: (B,32,N,W) |
| a_in_traffic | (178,240) → (208,240) | `#F28E2B` · 3px | cắt đúng cột của view từ X^net |
| a_st_traffic | (350,240) → (364,240) | `#F28E2B` · 3px |  |
| a_tok_traffic | (398,240) → (443,240) | `#F28E2B` · 3px | token view v: (B,32,N,W) |
| a_in_energy | (168,310) → (208,310) | `#B07AA1` · 3px | cắt đúng cột của view từ X^net |
| a_st_energy | (350,310) → (364,310) | `#B07AA1` · 3px |  |
| a_tok_energy | (398,310) → (443,310) | `#B07AA1` · 3px | token view v: (B,32,N,W) |
| a_in_env | (166,398) → (208,398) | `#8C6D46` · 3px |  |
| a_st_env | (350,398) → (364,398) | `#8C6D46` · 3px |  |
| a_sig_routing | (520,100) → (633,206) | `#4E79A7` · 2px | token × α → cộng |
| a_sig_link | (576,170) → (633,206) | `#59A14F` · 2px | token × α → cộng |
| a_sig_traffic | (552,240) → (633,206) | `#F28E2B` · 2px | token × α → cộng |
| a_sig_energy | (536,310) → (633,206) | `#B07AA1` · 2px | token × α → cộng |
| a_att_out | (677,206) → (718,206) | `#222222` · 3px | h = Σ_v α_v·h_v: (B,32,N,W) |
| a_h_mul | (720,200) → (755,200) | `#222222` · 3px | h vào |
| a_mul_add | (795,200) → (825,200) | `#222222` · 3px | h·(1+gγ) |
| a_film_out | (865,200) → (910,200) → (910,470) → (105,470) → (105,568) | `#222222` · 3px | h′=h·(1+gγ)+gβ đi xuống đầu lớp lõi (máng y=470) |
| a_env_gate | (398,398) → (810,398) → (810,336) | `#8C6D46` · 3px | **γ,β** (γ,β) từ stem môi trường |
| a_gate_split | (810,284) → (810,262) | `#C98200` · 3px · không đầu mũi tên |  |
| a_gate_split2 | (775,262) → (845,262) | `#C98200` · 3px · không đầu mũi tên |  |
| a_g_mul | (775,262) → (775,222) | `#C98200` · 3px | gγ → nhân |
| a_g_add | (845,262) → (845,222) | `#C98200` · 3px | gβ → cộng |
| a_start | (160,602) → (190,602) | `#222222` · 3px |  |
| a_x_split | (246,602) → (270,602) | `#222222` · 3px · không đầu mũi tên |  |
| a_x_f | (270,602) → (270,570) → (290,570) | `#222222` · 3px |  |
| a_x_g | (270,602) → (270,652) → (290,652) | `#222222` · 3px |  |
| a_f_tanh | (440,570) → (458,570) | `#222222` · 3px |  |
| a_g_sig | (440,652) → (458,652) | `#222222` · 3px |  |
| a_tanh_mul | (502,570) → (545,570) → (545,591) | `#222222` · 3px |  |
| a_sig_mul | (502,652) → (545,652) → (545,631) | `#222222` · 3px |  |
| a_mul_gc | (565,611) → (780,611) | `#222222` · 3px | x sau cổng → tích chập đồ thị |
| a_skip_up | (610,611) → (610,544) | `#222222` · 3px | nhánh skip lấy NGAY SAU cổng, TRƯỚC tích chập đồ thị |
| a_skip_bus | (655,522) → (1376,522) | `#888888` · 3px · đứt | **skip** skip: cộng dồn (căn theo bước cuối) qua 15 lớp; vào Σ của khối đọc ra |
| a_cat_1x1 | (872,615) → (898,615) | `#222222` · 3px |  |
| a_1x1_drop | (990,615) → (1008,615) | `#222222` · 3px |  |
| a_gc_add | (1080,611) → (1110,611) | `#222222` · 3px |  |
| a_res | (212,632) → (212,765) → (1130,765) → (1130,631) | `#888888` · 3px · đứt | residual: x vào cộng lại (căn theo bước cuối) |
| a_add_bn | (1150,611) → (1168,611) | `#222222` · 3px |  |
| a_loop | (1260,611) → (1285,611) → (1285,790) → (172,790) → (172,606) | `#555555` · 3px | đầu ra lớp ℓ = đầu vào lớp ℓ+1 (lặp 15 lần) |
| a_s1 | (1400,546) → (1400,570) | `#222222` · 3px |  |
| a_s2 | (1400,610) → (1400,625) | `#222222` · 3px |  |
| a_s3 | (1400,669) → (1400,685) | `#222222` · 3px |  |
| a_s4 | (1400,725) → (1400,745) | `#222222` · 3px |  |
| a_z_up | (1440,770) → (1560,770) → (1560,452) → (1090,452) | `#555555` · 3px | z đi lên rẽ vào hai head (tại x=1090 và x=1540) |
| a_z_hz | (1540,452) → (1540,420) | `#555555` · 3px |  |
| a_z_st | (1090,452) → (1090,420) | `#555555` · 3px |  |
| a_hs_t1 | (1090,340) → (1090,295) | `#222222` · 3px | softmax 6 lớp |
| a_t1_t2 | (1090,205) → (1090,170) | `#222222` · 3px | nhãn từng bước → đợt |
| a_hh_t3 | (1440,340) → (1440,315) | `#222222` · 3px | S_c = cumprod σ(−logit) cho từng nguyên nhân c |
| a_pc | (1230,380) → (1270,380) → (1270,260) → (1310,260) | `#0072B2` · 3px | **p_c** p_c = softmax(state)[1:5] chuẩn hoá lại trên 5 nguyên nhân |
| ad0_0 | (138,928) → (150,928) | `#4E79A7` · 2px |  |
| ad0_1 | (210,928) → (222,928) | `#4E79A7` · 2px |  |
| ad0_2 | (282,928) → (294,928) | `#4E79A7` · 2px |  |
| ad0_3 | (354,928) → (366,928) | `#4E79A7` · 2px |  |
| ad1_0 | (138,1008) → (150,1008) | `#4E79A7` · 2px |  |
| ad1_1 | (210,1008) → (222,1008) | `#4E79A7` · 2px |  |
| ad1_2 | (282,1008) → (294,1008) | `#4E79A7` · 2px |  |
| ad1_3 | (354,1008) → (366,1008) | `#4E79A7` · 2px |  |
| ad2_0 | (138,1088) → (150,1088) | `#4E79A7` · 2px |  |
| ad2_1 | (210,1088) → (222,1088) | `#4E79A7` · 2px |  |
| ad2_2 | (282,1088) → (294,1088) | `#4E79A7` · 2px |  |
| ad2_3 | (354,1088) → (366,1088) | `#4E79A7` · 2px |  |
| bus | (670,888) → (1190,888) | `#888888` · 6px · không đầu mũi tên | gộp bốn support |
| ab_up | (670,900) → (670,890) | `#08306B` · 4px |  |
| ab_down | (770,900) → (770,890) | `#5B8FD6` · 4px |  |
| ab_adp | (1090,900) → (1090,890) | `#B07AA1` · 4px |  |
| ab_dist | (1190,900) → (1190,890) | `#999999` · 4px |  |
| a_bus_up | (930,888) → (930,742) | `#888888` · 6px | bốn support (4×N×N; up/down có thêm trục thời gian) vào khối tích chập đồ thị mỗi lớp |
| a_t_up | (670,1000) → (670,962) | `#08306B` · 3px |  |
| a_t_dn | (770,1000) → (770,962) | `#5B8FD6` · 3px |  |
| a_pi | (640,1095) → (680,1056) | `#4E79A7` · 3px |  |
| a_L_gate | (736,1130) → (748,1130) | `#59A14F` · 3px |  |
| a_w | (800,1105) → (800,1056) | `#59A14F` · 3px | **ω** ω: (B,W,N) trọng số cạnh lên cha |
| a_mm_relu | (1090,1092) → (1090,1080) | `#222222` · 3px |  |
| a_relu_sm | (1090,1044) → (1090,1030) | `#222222` · 3px |  |
| a_sm_A | (1090,990) → (1090,962) | `#B07AA1` · 3px |  |
| a_E1 | (1068,1140) → (1082,1126) | `#222222` · 3px |  |
| a_E2 | (1118,1140) → (1100,1126) | `#222222` · 3px |  |
| a_g1 | (1190,1110) → (1190,1088) | `#222222` · 3px |  |
| a_g2 | (1190,1048) → (1190,1030) | `#222222` · 3px |  |
| a_g3 | (1190,990) → (1190,962) | `#999999` · 3px |  |

## Chú thích trong hình

Bảng **Chú thích** nằm ở dải dưới cùng của hình, gồm sáu nhóm: *View đầu vào* (màu và số kênh 5, 12, 20, 11, 10), *Support* (bốn màu `A_dist`, `A_adp`, `A_up`, `A_down`), *Nét và khối* (luồng dữ liệu, skip/residual, đường gộp support, tensor, ô mất mát), *Phép toán* (`⊙`, `⊕`, `⊗`, `Σ`, bốn hàm kích hoạt), *Lớp trạng thái* (N bình thường, CB tắc nghẽn bùng phát, INT nhiễu, LD suy giảm liên kết, NF hỏng nút, BD cạn pin) và *Kích thước* (`B`, `N = 40`, `W = 141 = 93 + 48`, `T`, `L = 48`, `RF = 94`).

Ghi chú xám trên hình (cỡ chữ 16): `token (B,32,N,W)` trên cột token của khung 1; `(B,64,N,T)` trên tensor đầu vào lõi; `15 skip` cạnh `Σ` của khối đọc ra; `(B,256,N,L)` dưới `z`; `logit (B,6,N,L)` dưới head trạng thái; `(B,65,N,L) = 5 × 13` dưới head hazard.

## Kiểm tra khi vẽ xong

1. Có **bốn** khung số (1 Encode, 2 Core layer, 3 Supports, 4 Heads), cộng khung đọc ra và khung Depth.
2. Khung 1: bốn tấm tensor tách rời (dày theo 5/12/20/11 kênh) đi vào bốn stem riêng; **một** mũi tên riêng từ `X^env` vào stem `env`; dấu `L` ở token link.
3. Khung 2: nhánh skip rẽ lên **trên** ngay sau `⊙` (cổng), đường residual nét đứt đi **dưới** các khối, đường `×15` đi vòng quanh dưới cùng.
4. Khung 3 có bốn ma trận (xám, tím, navy, xanh sáng) hội tụ vào **một** bus xám đi lên vào khối tích chập đồ thị.
5. Khối đọc ra: `Σ → ReLU → 1×1 → ReLU → z`; `z` đi **lên** (đường xám tối bên phải) rồi rẽ hai head.
6. T1 và T2 cùng nối từ head trạng thái; T3 nối từ head hazard **và** nhận `p_c` từ head trạng thái.
