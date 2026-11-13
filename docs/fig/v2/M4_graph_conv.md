# M4 — Tích chập đồ thị bậc 2 trên bốn support (một lớp)

Bản vẽ draw.io: [drawio/M4_graph_conv.drawio](drawio/M4_graph_conv.drawio). Tổng quan: [F08_overview.md](F08_overview.md); sinh support: [F09_routing_supports.md](F09_routing_supports.md). Code: `models/ceres.py:44–69` (`propagate`, `GraphConv`), `127` (khai báo), `184` (gọi).

## Logic

- **Vào:** `y ∈ R^{B×64×N×T′}` (đầu ra cổng); bốn support `[A_dist, A_adp, A_up, A_down]`.
- **Lan truyền một bước** `propagate(x, A)`: `x′_w = Σ_v x_v · A[v, w]`.
  - Support tĩnh (`A_dist`, `A_adp`): `A ∈ R^{N×N}`, dùng chung mọi bước (`einsum "bcvt,vw->bcwt"`).
  - Support theo bước (`A_up`, `A_down`): `A ∈ R^{B×T×N×N}`, mỗi bước thời gian một ma trận, **căn theo T′ bước cuối** (`einsum "bcvt,btvw->bcwt"`, `a[:, −T′:]`).
- **Bậc 2:** với mỗi support `s`: `x₁ = A_s x`, `x₂ = A_s x₁`. Danh sách nối kênh: `[y, A_dist y, A_dist² y, A_adp y, A_adp² y, A_up y, A_up² y, A_down y, A_down² y]` = **9 × 64 = 576** kênh.
- **Trộn:** `Conv1×1(576→64)` rồi **dropout 0,3** (chỉ khi huấn luyện). Kết quả cộng residual và BN ở ngoài khối (M3/F08).
- Ablation: `--no-routing` bỏ `A_up`, `A_down`; `--no-adaptive` bỏ `A_adp`; `--no-static` bỏ `A_dist` (số support giảm tương ứng, kênh nối giảm `2·64` mỗi support).

## Cách vẽ

Bốn hàng song song (mỗi hàng một support, viền/nét theo màu support), tất cả bắt đầu từ **một** tấm `x` ở bên trái (một "thân cây" xám đậm rẽ bốn nhánh). Mỗi hàng: `x → ⊗ → tấm A·x → ⊗ → tấm A²·x`; ma trận `A_s` vẽ **phía trên hàng**, hai mũi tên đứt đi xuống hai `⊗` (cùng một ma trận cho cả hai lần nhân). `A_up`, `A_down` có biểu tượng **chồng nhiều lớp** (mỗi bước thời gian một ma trận), `A_dist`, `A_adp` chỉ một lớp. Ba tấm của mỗi hàng (hoặc `x` cho tấm đầu) đi vào cột "nối kênh" gồm **9 thanh** (thanh 0 xám tối cho `x`, rồi các cặp theo màu support). Từ cột nối: `1×1 → dropout → tấm y`. Đường `x` đến thanh 0 chạy vòng phía trên; đường `A·x` rẽ từ dây nối giữa hai `⊗` và chạy phía dưới hàng; đường `A²·x` rẽ từ tấm cuối hàng (có chỗ giao nhau: vẽ cung nhảy).

## Bảng khối và mũi tên

Toạ độ px trên canvas `1500 × 900`, gốc **góc trên-trái**, `y` đi xuống. Hộp `(x, y, rộng, cao)`: góc trên-trái ở `(x, y)`. Hình tròn ghi **tâm** và bán kính `r`. Khối tensor ghi góc trên-trái của **mặt trước**; độ dày là nét lệch lên-phải. Mã biểu tượng `Ixx`: xem [ICONS.md](ICONS.md).

### Khối

| Mã | Loại | x | y | rộng | cao | Nền | Viền | Biểu tượng | Chữ / ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| FR | khung | 10 | 10 | 1480 | 880 | `#FCFAFC` | `#D9BBCB` |  |  |
| title | chữ (32 px, đậm) | 30 | 24 | | | | `#222222` | | `Tích chập đồ thị bậc 2 trên bốn support (một lớp)` |
| x | khối tensor (dày 14) | 30 | 360 | 84 | 70 | `#EEF3F9` | `#222222` | I01 tensor |  — x: (B,64,N,T′) sau cổng |
| tag_x | chữ (26 px, đậm) | 30 | 450 | | | | `#222222` | | `x  64` |
| m1_dist | tròn (tâm) | 300 | 180 | r=20 | | `white` | `#999999` | I23 nhân ma trận | `⊗` — x′_w = Σ_v x_v·A[v,w] |
| s1_dist | khối tensor (dày 10) | 380 | 158 | 60 | 44 | `white` | `#999999` | I01 tensor |  — A·x |
| m2_dist | tròn (tâm) | 520 | 180 | r=20 | | `white` | `#999999` | I23 | `⊗` |
| s2_dist | khối tensor (dày 10) | 600 | 158 | 60 | 44 | `white` | `#999999` | I01 tensor |  — A²·x |
| A_dist | hộp | 400 | 88 | 60 | 60 | `white` | `#999999` | I14b ma trận N×N |  — tĩnh, 1 ma trận |
| lA_dist | chữ (22 px, đậm) | 468 | 98 | | | | `#999999` | | `A_dist: tĩnh, 1 ma trận` |
| m1_adp | tròn (tâm) | 300 | 340 | r=20 | | `white` | `#B07AA1` | I23 nhân ma trận | `⊗` — x′_w = Σ_v x_v·A[v,w] |
| s1_adp | khối tensor (dày 10) | 380 | 318 | 60 | 44 | `white` | `#B07AA1` | I01 tensor |  — A·x |
| m2_adp | tròn (tâm) | 520 | 340 | r=20 | | `white` | `#B07AA1` | I23 | `⊗` |
| s2_adp | khối tensor (dày 10) | 600 | 318 | 60 | 44 | `white` | `#B07AA1` | I01 tensor |  — A²·x |
| A_adp | hộp | 400 | 248 | 60 | 60 | `white` | `#B07AA1` | I14b ma trận N×N |  — tự học, 1 ma trận |
| lA_adp | chữ (22 px, đậm) | 468 | 258 | | | | `#B07AA1` | | `A_adp: tự học, 1 ma trận` |
| m1_up | tròn (tâm) | 300 | 500 | r=20 | | `white` | `#08306B` | I23 nhân ma trận | `⊗` — x′_w = Σ_v x_v·A[v,w] |
| s1_up | khối tensor (dày 10) | 380 | 478 | 60 | 44 | `white` | `#08306B` | I01 tensor |  — A·x |
| m2_up | tròn (tâm) | 520 | 500 | r=20 | | `white` | `#08306B` | I23 | `⊗` |
| s2_up | khối tensor (dày 10) | 600 | 478 | 60 | 44 | `white` | `#08306B` | I01 tensor |  — A²·x |
| A_up | hộp | 400 | 408 | 60 | 60 | `white` | `#08306B` | I14b ma trận N×N + chồng theo t |  — đổi theo bước t, con→cha |
| lA_up | chữ (22 px, đậm) | 468 | 418 | | | | `#08306B` | | `A_up: đổi theo bước t, con→cha` |
| m1_down | tròn (tâm) | 300 | 660 | r=20 | | `white` | `#5B8FD6` | I23 nhân ma trận | `⊗` — x′_w = Σ_v x_v·A[v,w] |
| s1_down | khối tensor (dày 10) | 380 | 638 | 60 | 44 | `white` | `#5B8FD6` | I01 tensor |  — A·x |
| m2_down | tròn (tâm) | 520 | 660 | r=20 | | `white` | `#5B8FD6` | I23 | `⊗` |
| s2_down | khối tensor (dày 10) | 600 | 638 | 60 | 44 | `white` | `#5B8FD6` | I01 tensor |  — A²·x |
| A_down | hộp | 400 | 568 | 60 | 60 | `white` | `#5B8FD6` | I14b ma trận N×N + chồng theo t |  — đổi theo bước t, cha→con |
| lA_down | chữ (22 px, đậm) | 468 | 578 | | | | `#5B8FD6` | | `A_down: đổi theo bước t, cha→con` |
| CAT | khung | 880 | 100 | 190 | 650 | `white` | `#CCCCCC` |  |  |
| cat_t | chữ (22 px, đậm) | 890 | 108 | | | | `#222222` | | `nối kênh` |
| cat0 | hộp | 910 | 150 | 130 | 40 | `#555555` | `#555555` |  |  — x |
| cat1 | hộp | 910 | 212 | 130 | 40 | `#999999` | `#999999` |  |  — A_dist·x |
| cat2 | hộp | 910 | 274 | 130 | 40 | `#999999` | `#999999` |  |  — A_dist²·x |
| cat3 | hộp | 910 | 336 | 130 | 40 | `#B07AA1` | `#B07AA1` |  |  — A_adp·x |
| cat4 | hộp | 910 | 398 | 130 | 40 | `#B07AA1` | `#B07AA1` |  |  — A_adp²·x |
| cat5 | hộp | 910 | 460 | 130 | 40 | `#08306B` | `#08306B` |  |  — A_up·x |
| cat6 | hộp | 910 | 522 | 130 | 40 | `#08306B` | `#08306B` |  |  — A_up²·x |
| cat7 | hộp | 910 | 584 | 130 | 40 | `#5B8FD6` | `#5B8FD6` |  |  — A_down·x |
| cat8 | hộp | 910 | 646 | 130 | 40 | `#5B8FD6` | `#5B8FD6` |  |  — A_down²·x |
| tag_cat | chữ (22 px, đậm) | 900 | 712 | | | | `#222222` | | `9 × 64 = 576` |
| mix | hộp | 1130 | 390 | 100 | 70 | `white` | `#222222` | I03 | `1×1` — Conv1×1(576→64) |
| drop | hộp | 1280 | 395 | 60 | 60 | `white` | `#222222` | I11 dropout |  — dropout p = 0,3 (chỉ khi huấn luyện) |
| y | khối tensor (dày 14) | 1380 | 395 | 70 | 56 | `#EEF3F9` | `#222222` | I01 tensor |  — (B,64,N,T′) → cộng dư + BN |
| tag_y | chữ (26 px, đậm) | 1380 | 480 | | | | `#222222` | | `y  64` |

### Mũi tên

| Mã | Đường đi (x,y) | Màu · nét | Ý nghĩa theo code |
|---|---|---|---|
| x_dist | (210,395) → (210,180) → (278,180) | `#999999` · 3px |  |
| p1_dist | (322,180) → (378,180) | `#999999` · 3px |  |
| p2_dist | (442,180) → (498,180) | `#999999` · 3px |  |
| p3_dist | (542,180) → (598,180) | `#999999` · 3px |  |
| ai1_dist | (412,148) → (306,158) | `#999999` · 2px · đứt |  |
| ai2_dist | (448,148) → (514,158) | `#999999` · 2px · đứt |  |
| x_adp | (210,395) → (210,340) → (278,340) | `#B07AA1` · 3px |  |
| p1_adp | (322,340) → (378,340) | `#B07AA1` · 3px |  |
| p2_adp | (442,340) → (498,340) | `#B07AA1` · 3px |  |
| p3_adp | (542,340) → (598,340) | `#B07AA1` · 3px |  |
| ai1_adp | (412,308) → (306,318) | `#B07AA1` · 2px · đứt |  |
| ai2_adp | (448,308) → (514,318) | `#B07AA1` · 2px · đứt |  |
| x_up | (210,395) → (210,500) → (278,500) | `#08306B` · 3px |  |
| p1_up | (322,500) → (378,500) | `#08306B` · 3px |  |
| p2_up | (442,500) → (498,500) | `#08306B` · 3px |  |
| p3_up | (542,500) → (598,500) | `#08306B` · 3px |  |
| ai1_up | (412,468) → (306,478) | `#08306B` · 2px · đứt |  |
| ai2_up | (448,468) → (514,478) | `#08306B` · 2px · đứt |  |
| x_down | (210,395) → (210,660) → (278,660) | `#5B8FD6` · 3px |  |
| p1_down | (322,660) → (378,660) | `#5B8FD6` · 3px |  |
| p2_down | (442,660) → (498,660) | `#5B8FD6` · 3px |  |
| p3_down | (542,660) → (598,660) | `#5B8FD6` · 3px |  |
| ai1_down | (412,628) → (306,638) | `#5B8FD6` · 2px · đứt |  |
| ai2_down | (448,628) → (514,638) | `#5B8FD6` · 2px · đứt |  |
| trunk | (130,395) → (210,395) | `#555555` · 3px · không đầu mũi tên |  |
| c0 | (128,395) → (130,395) → (130,84) → (840,84) → (840,170) → (908,170) | `#555555` · 2px | x giữ nguyên (thanh đầu) |
| cn_dist1 | (470,180) → (470,220) → (840,220) → (840,232) → (908,232) | `#999999` · 2px | A·x → thanh 2i+1 (rẽ từ đường nối tới ⊗ thứ hai) |
| cn_dist2 | (662,180) → (790,180) → (790,294) → (908,294) | `#999999` · 2px | A²·x → thanh 2i+2 |
| cn_adp1 | (470,340) → (470,380) → (840,380) → (840,356) → (908,356) | `#B07AA1` · 2px | A·x → thanh 2i+1 (rẽ từ đường nối tới ⊗ thứ hai) |
| cn_adp2 | (662,340) → (790,340) → (790,418) → (908,418) | `#B07AA1` · 2px | A²·x → thanh 2i+2 |
| cn_up1 | (470,500) → (470,540) → (840,540) → (840,480) → (908,480) | `#08306B` · 2px | A·x → thanh 2i+1 (rẽ từ đường nối tới ⊗ thứ hai) |
| cn_up2 | (662,500) → (790,500) → (790,542) → (908,542) | `#08306B` · 2px | A²·x → thanh 2i+2 |
| cn_down1 | (470,660) → (470,700) → (840,700) → (840,604) → (908,604) | `#5B8FD6` · 2px | A·x → thanh 2i+1 (rẽ từ đường nối tới ⊗ thứ hai) |
| cn_down2 | (662,660) → (790,660) → (790,666) → (908,666) | `#5B8FD6` · 2px | A²·x → thanh 2i+2 |
| a_cat | (1070,425) → (1128,425) | `#222222` · 3px |  |
| a_mix | (1230,425) → (1278,425) | `#222222` · 3px |  |
| a_drop | (1340,425) → (1378,425) | `#222222` · 3px |  |

## Chú thích trong hình

Bảng **Chú thích** ở dưới hình: *Support* (bốn màu; `A_dist`, `A_adp` một ma trận; `A_up`, `A_down` mỗi bước một ma trận), *Ký hiệu* (`⊗` nhân ma trận `A·x` rồi `A·(A·x)`, tensor 64 kênh, chồng ma trận theo thời gian, dropout), *Nét* (`x` vào cả bốn nhánh; nét đứt = `A` được dùng ở phép nhân; thanh xám đậm = `x` giữ nguyên) và *Ghi nhớ* (9 thanh × 64 kênh = 576; bậc 2 dùng `A` và `A²`; căn theo `T′` bước cuối).

Ghi chú trên hình: công thức `x′_w = Σ_v x_v·A[v, w]` cạnh tiêu đề; **chín thanh trong khung "nối kênh" mang tên** `x`, `A_dist·x`, `A_dist²·x`, `A_adp·x`, `A_adp²·x`, `A_up·x`, `A_up²·x`, `A_down·x`, `A_down²·x`; `(B,64,N,T′)` dưới `x` và `y`; `576 → 64` trên hộp 1×1; `p = 0,3` dưới dropout.

## Kiểm tra khi vẽ xong

1. Có đúng **9 thanh** nối kênh theo thứ tự x, dist, dist², adp, adp², up, up², down, down²; màu từng cặp đúng màu support.
2. Hai hàng cuối (`A_up`, `A_down`) có biểu tượng ma trận chồng; hai hàng đầu chỉ một ma trận.
3. `A_s` chỉ vẽ **một** biểu tượng mỗi hàng nhưng nối tới **cả hai** `⊗` của hàng.
