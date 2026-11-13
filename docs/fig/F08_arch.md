# F08 — Kiến trúc CERES (hình 3 dải A / B / C)

Hình trong bài: `Paper_CERES/figures/F08_arch.pdf` (Mục CERES, đầu phần kiến trúc). Mã: `Paper_CERES/figure_src/f08_arch.py`. Quy ước toạ độ, màu: xem [README.md](README.md).

## 1. Ý hình

Một mạng duy nhất, huấn luyện một giai đoạn. Đọc từ trên xuống qua ba dải:

- **A, mã hoá nhiều view có kiểu:** đầu vào mạng `X^net` đi qua 4 stem riêng (mỗi view một stem), chú ý theo view gộp bốn view thành một biểu diễn `h`; nhánh môi trường đi riêng (stem riêng) và điều biến `h` qua một cổng.
- **B, lõi không–thời gian nhận biết định tuyến:** 15 lớp, mỗi lớp gồm tích chập nhân quả giãn có cổng, truyền trên đồ thị với bốn support, rồi cộng dư và chuẩn hoá.
- **C, các đầu chung và giải mã không tham số:** đầu đọc ra, hai head (trạng thái, hazard), ba đầu ra T1/T2/T3 và một hàm mục tiêu chung.

## 2. Khung

Hình `6,4 × 5,0` in, khung vẽ `x ∈ [0, 1]`, `y ∈ [−0,07; 1,0]`. Hệ số: 1 đơn vị x = 357 pt, 1 đơn vị y = 259 pt (xem README). Nền trắng, không có khung ngoài. Ba tiêu đề dải đặt ở `x = 0`, căn **trên-trái**, chữ đậm 8,4 pt:

| Tiêu đề | Vị trí (x, y trên cùng) |
|---|---|
| `A  Typed multi-view encoding` | (0,0; 0,995) |
| `B  Routing-aware spatio-temporal core: 15 layers, receptive field 94 steps` | (0,0; 0,565) |
| `C  Joint heads and parameter-free decoding` | (0,0; 0,215) |

## 3. Các khối (hộp)

Cột `Chữ` ghi dòng chữ (xuống dòng bằng `/`), toạ độ chữ ở tâm hộp nếu không ghi khác. Cỡ chữ theo pt.

### Dải A

| Mã | Hộp (x, y, w, h) | Nền | Viền (lw) | Chữ |
|---|---|---|---|---|
| A1 `X^net` | (0,00; 0,835; 0,13; 0,095) | trắng | `#222222` (0,9) | `X^net` / `B×W×40×48`, 6,3 pt, tâm (0,065; 0,882) |
| A2 `X^env` | (0,00; 0,690; 0,13; 0,095) | trắng | `#8C6D46` (0,9) | `X^env` / `B×W×40×10`, 6,3 pt, tâm (0,065; 0,737) |
| A3 `routing stem` | (0,18; 0,883; 0,15; 0,052) | `#D8E4F0` | `#4E79A7` (1,0) | `routing stem`, 6,4 pt |
| A4 `link stem` | (0,18; 0,820; 0,15; 0,052) | `#DDEED8` | `#59A14F` (1,0) | `link stem` |
| A5 `traffic stem` | (0,18; 0,757; 0,15; 0,052) | `#FCE3C8` | `#F28E2B` (1,0) | `traffic stem` |
| A6 `energy stem` | (0,18; 0,694; 0,15; 0,052) | `#EBDDEA` | `#B07AA1` (1,0) | `energy stem` |
| A7 `env stem` | (0,18; 0,605; 0,15; 0,052) | `#E8DFD0` | `#8C6D46` (1,0) | `env stem` |
| A8 `view attention` | (0,385; 0,750; 0,165; 0,115) | `#F3F3F3` | `#222222` (1,0) | dòng 1 `view attention` đậm 6,6 pt tại (0,4675; 0,838); dòng 2 `α_v(n,t), softmax / over the four views` 5,7 pt tại (0,4675; 0,790) |
| A9 `gated exogenous modulation` | (0,600; 0,690; 0,215; 0,180), bo 0,012 | `#FFF6E6` | `#C98200` (1,2) | `gated exogenous / modulation` đậm 6,4 pt tại (0,7075; 0,840); `h ← h(1+gγ) + gβ` 6,3 pt tại (0,7075; 0,775); `g = tanh(a),  a₀ = 0` 6,0 pt tại (0,7075; 0,725) |
| A10 `h` | (0,860; 0,750; 0,140; 0,115) | trắng | `#222222` (0,9) | `h` / `B×32×40×W`, 5,9 pt, tâm (0,93; 0,808) |

Chữ chú thích dưới các stem: `1×1 conv - GELU - 1×1 conv, 32 ch.`, 5,6 pt, xám `#555555`, tâm (0,255; 0,672). Nó nằm giữa `energy stem` và `env stem`, áp dụng cho cả năm stem.

### Dải B

| Mã | Hộp (x, y, w, h) | Nền | Viền (lw) | Chữ |
|---|---|---|---|---|
| B0 khung lõi | (0,00; 0,245; 0,755; 0,240), bo 0,015 | `#F7FAFD` | `#4E79A7` (1,2) | không |
| B1 | (0,025; 0,300; 0,215; 0,130) | trắng | `#222222` (1,0) | tiêu đề đậm 6,3 pt tại (0,1325; 0,395): `gated dilated / causal convolution`; mô tả 5,6 pt tại (0,1325; 0,332): `tanh(W_f * x) ⊙ σ(W_g * x) / dilations 1, 2, 4, 8, 16` |
| B2 | (0,275; 0,300; 0,215; 0,130) | trắng | `#222222` (1,0) | tiêu đề tại (0,3825; 0,395): `graph propagation`; mô tả tại (0,3825; 0,332): `diffusion of order 2 on / the four supports` |
| B3 | (0,525; 0,300; 0,215; 0,130) | trắng | `#222222` (1,0) | tiêu đề tại (0,6325; 0,395): `residual and norm`; mô tả tại (0,6325; 0,332): `batch norm, dropout` |
| B4 khung supports | (0,785; 0,245; 0,215; 0,240), bo 0,012 | `#FBF3F3` | `#B07AA1` (1,1) | tiêu đề `four supports` đậm 6,6 pt tại (0,8925; 0,462) |

Dòng chữ cuối khung lõi: `×15 layers  (3 blocks × 5 dilations);  skip connections from every layer`, đậm 5,9 pt, màu `#2F5D8A`, căn **trái** tại (0,025; 0,268).

Trong hộp `four supports` có bốn dòng, mỗi dòng gồm một đoạn thẳng màu dày 2,2 pt từ x 0,795 đến 0,810 (cùng y với dòng), tên đậm 6,2 pt đặt từ x 0,817, mô tả 5,6 pt xám `#444444` đặt từ x 0,890:

| y | Đoạn màu | Tên | Mô tả |
|---|---|---|---|
| 0,425 | `#999999` | `A^dist` | `static` |
| 0,385 | `#B07AA1` | `A^adp` | `learned` |
| 0,345 | `#08306B` | `A^up_t` | `child→parent` |
| 0,305 | `#08306B` | `A^down_t` | `parent→child` |

Cạnh khung lõi (nhưng ngoài các hộp B1–B3) còn một nhãn: `start conv / 32→64`, 5,6 pt, căn trái, tại (0,945; 0,600) (nằm cạnh đoạn thẳng đứng của mũi tên từ A10 xuống, xem mục 4).

### Dải C

| Mã | Hộp (x, y, w, h) | Nền | Viền (lw) | Chữ |
|---|---|---|---|---|
| C1 `readout` | (0,00; 0,015; 0,150; 0,120) | trắng | `#222222` (1,0) | `readout` đậm 6,5 pt tại (0,075; 0,105); `skip sum, ReLU, / 1×1: z_{n,t} ∈ R^256` 5,4 pt tại (0,075; 0,055) |
| C2 `state head` | (0,200; 0,085; 0,215; 0,085) | `#E8F1FA` | `#0072B2` (1,2) | `state head` đậm 6,5 pt, màu `#0B4F7C`, tại (0,3075; 0,148); `6-way softmax` 5,7 pt tại (0,3075; 0,108) |
| C3 `hazard head` | (0,200; −0,012; 0,215; 0,085) | `#FDEBE0` | `#D55E00` (1,2) | `hazard head` đậm 6,5 pt, màu `#8F3C00`, tại (0,3075; 0,052); `5 causes × 13 bins` 5,7 pt tại (0,3075; 0,012) |
| C4 `T1` | (0,500; 0,097; 0,270; 0,060) | trắng | `#222222` (1,0) | `T1  node state` đậm 6,4 pt tại (0,635; 0,137); `argmax over classes` 5,5 pt, `#444444`, tại (0,635; 0,112) |
| C5 `T2` | (0,500; 0,022; 0,270; 0,060) | trắng | `#222222` (1,0) | `T2  anomaly episodes` tại (0,635; 0,062); `merge gaps, drop short runs` tại (0,635; 0,037) |
| C6 `T3` | (0,500; −0,043; 0,270; 0,060) | trắng | `#222222` (1,0) | `T3  remaining time` tại (0,635; −0,003); `mixture of cause survival curves` tại (0,635; −0,028) |
| C7 mục tiêu | (0,800; −0,030; 0,200; 0,190), bo 0,012, **nét đứt** | `#F4F4F4` | `#999999` (0,8, đứt) | `one objective` đậm 6,4 pt tại (0,90; 0,135); `CE_w(state) / + λ NLL_hazard` 6,0 pt tại (0,90; 0,055); `single training stage` 5,6 pt, `#555555`, tại (0,90; −0,005) |

**Nhớ đổi `λ` thành `κ`** khi vẽ lại (xem README, mục 3): `CE_w(state) + κ·NLL_hazard`.

## 4. Mũi tên và đường nối

Mọi mũi tên có đầu tam giác đặc (`-|>`). "ms" là cỡ đầu mũi tên (6 là chuẩn, 4–5 là nhỏ).

### Dải A

| # | Từ → Đến | Toạ độ | Màu, độ dày |
|---|---|---|---|
| 1a–1d | A1 → từng stem A3, A4, A5, A6 (bốn mũi tên toả ra) | từ (0,132; 0,882) tới `(0,178; y_giữa)` với `y_giữa` = 0,909 / 0,846 / 0,783 / 0,720 | xám `#888888`, 0,6, ms 4 |
| 2a–2d | mỗi stem A3…A6 → A8 (bốn mũi tên hội tụ) | từ `(0,332; y_giữa)` tới cùng một điểm (0,385; 0,845) | xám `#888888`, 0,6, ms 4 |
| 3 | A2 → A7 | (0,132; 0,737) → (0,178; 0,632) | `#8C6D46`, 0,8, ms 5 |
| 4 | A8 → A9 | (0,552; 0,810) → (0,598; 0,810) | `#222222`, 1,0, ms 6 |
| 5 | A7 → A9 (đường gấp khúc, đầu mũi tên ở cuối) | (0,332; 0,631) → (0,700; 0,631) → (0,700; 0,688) | `#8C6D46`, 0,9, ms 6; nhãn `(γ, β)` 6,0 pt màu `#8C6D46` tại (0,52; 0,645) |
| 6 | A9 → A10 | (0,817; 0,810) → (0,858; 0,810) | `#222222`, 1,0, ms 6 |

Bốn mũi tên 1 có chung gốc ở cạnh phải A1 (một điểm), bốn mũi tên 2 chung đích ở cạnh trái A8 (một điểm), nên hai chùm trông như hai hình quạt. `X^env` **không** đi vào bốn stem mạng, chỉ đi vào `env stem`.

### Nối dải A → B

| # | Từ → Đến | Toạ độ | Màu, độ dày |
|---|---|---|---|
| 7 | A10 → khung lõi B0 (đường gấp ba đoạn, đầu mũi tên ở cuối) | (0,93; 0,748) ↓ (0,93; 0,505) ← (0,04; 0,505) ↓ (0,04; 0,485) | `#222222`, 1,0, ms 6; nhãn `start conv / 32→64` bên phải đoạn đứng, tại (0,945; 0,600) |

### Trong dải B

| # | Từ → Đến | Toạ độ | Màu, độ dày |
|---|---|---|---|
| 8 | B1 → B2 | (0,241; 0,365) → (0,273; 0,365) | `#222222`, 1,0, ms 6 |
| 9 | B2 → B3 | (0,491; 0,365) → (0,523; 0,365) | `#222222`, 1,0, ms 6 |
| 10 (như đang vẽ) | B4 → cạnh phải khung lõi | (0,785; 0,360) → (0,742; 0,360) | `#B07AA1`, 1,0, ms 6 |

**Mũi tên 10, như đang vẽ** đáp xuống cạnh phải của B3 (`residual and norm`). Theo kiến trúc (bài, công thức `X^(l)`), bốn support đi vào **graph propagation (B2)**. Khi vẽ lại, hãy làm một trong hai cách: (a) đi từ B4 xuống mép dưới, chạy ngang bên dưới B3 (y ≈ 0,27) rồi ngoặt lên vào đáy B2 tại (0,3825; 0,300), nét `#B07AA1` đứt; (b) đặt B4 ngay phía trên B2 và nối thẳng xuống. Cách (a) giữ nguyên bố cục hiện tại.

### Nối dải B → C (đang thiếu)

| # | Từ → Đến | Toạ độ gợi ý | Màu, độ dày |
|---|---|---|---|
| 11 (thêm) | khung lõi B0 → C1 `readout` | (0,075; 0,245) ↓ (0,075; 0,137) | `#222222`, 1,0, ms 6 |

Hình hiện tại **không có** mũi tên này; hộp `readout` đứng không có đầu vào. Đoạn đi qua tiêu đề dải C (y ≈ 0,215): hãy dịch tiêu đề C sang phải khoảng 0,12 hoặc cho mũi tên đi ở x = 0,02. Nhãn nên có trên mũi tên: `skip sum` (tổng các nhánh skip của 15 lớp).

### Trong dải C

| # | Từ → Đến | Toạ độ | Màu, độ dày |
|---|---|---|---|
| 12 | C1 → C2 | (0,152; 0,085) → (0,198; 0,125) | `#222222`, 0,8, ms 5 |
| 13 | C1 → C3 | (0,152; 0,050) → (0,198; 0,030) | `#222222`, 0,8, ms 5 |
| 14 | C2 → C4 | (0,417; 0,130) → (0,498; 0,127) | `#222222`, 1,0, ms 6 |
| 15 | C2 → C5 (cong nhẹ, độ cong −0,05) | (0,417; 0,115) → (0,498; 0,055) | `#222222`, 1,0, ms 6 |
| 16 | C3 → C6 | (0,417; 0,030) → (0,498; −0,012) | `#222222`, 1,0, ms 6 |

Hộp mục tiêu C7 (nét đứt) **không có mũi tên**; nó chỉ đứng ở góc dưới phải như chú thích.

## 5. Luồng dữ liệu (đọc nhanh)

`X^net (B×W×40×48)` → bốn stem (mỗi stem: 1×1 conv – GELU – 1×1 conv, ra 32 kênh) → view attention (softmax trên bốn view cho từng nút, từng bước) → `h`; `X^env (B×W×40×10)` → env stem → `(γ, β)` → điều biến `h ← h(1+gγ)+gβ`, `g = tanh(a)`, `a₀ = 0` → `h (B×32×40×W)` → start conv (32→64) → 15 lớp (3 khối × 5 độ giãn 1, 2, 4, 8, 16; mỗi lớp: tích chập nhân quả giãn có cổng `tanh(W_f*x) ⊙ σ(W_g*x)` → truyền trên đồ thị cấp 2 với bốn support `A^dist`, `A^adp`, `A^up_t`, `A^down_t` → chuẩn hoá batch + dropout + cộng dư; mọi lớp đóng góp một nhánh skip) → tổng skip → ReLU → 1×1 → ReLU → `z_{n,t} ∈ R^256` → hai head: state (6 lớp softmax), hazard (5 nguyên nhân × 13 bin) → T1 (argmax trạng thái), T2 (gộp khe, bỏ đoạn ngắn), T3 (trộn các đường sống sót theo xác suất nguyên nhân). Hàm mục tiêu: `CE_w(state) + κ·NLL_hazard`, một giai đoạn huấn luyện.

## 6. Kiểm tra khi vẽ xong

1. Dải A có đúng bốn mũi tên toả từ `X^net`, bốn mũi tên hội tụ vào view attention, và một nhánh riêng từ `X^env` đi qua env stem rồi vào hộp điều biến từ **dưới lên**.
2. Hộp điều biến (viền vàng nâu) là hộp duy nhất có nền vàng nhạt.
3. Đường từ `h` đi xuống vào **góc trái** của khung lõi (x = 0,04), không vào giữa.
4. Khung lõi có ba hộp trắng, hai mũi tên giữa chúng, dòng chữ `×15 layers` dưới chân; khung supports nền hồng nhạt bên phải.
5. Dải C: state head nền xanh nhạt, hazard head nền cam nhạt; T1 và T2 đều đi từ state head, T3 từ hazard head.
