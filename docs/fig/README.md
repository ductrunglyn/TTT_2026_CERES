# Mô tả các hình của bài báo CERES (để tự vẽ lại)

> **Cập nhật 2026-11-04:** bản mô tả đầy đủ, đúng logic code và dùng biểu tượng thay chữ nằm ở [v2/README.md](v2/README.md). Các tệp `F07…F10_*.md` trong thư mục này là bản cũ (còn sai lệch với code, xem `v2/README.md` mục 4), chỉ giữ để đối chiếu.


Cập nhật 2026-11-01. Bài: `ThayToan/Paper_CERES/CERES-article.tex` (EN) và `CERES-article-vi.tex` (VI). Hình đã sinh: `ThayToan/Paper_CERES/figures/`.

Thư mục này có hai loại tài liệu.

| Loại | Hình | Tệp mô tả | Cách vẽ lại |
|---|---|---|---|
| **Sơ đồ khối / khái niệm** (vẽ tay bằng toạ độ) | F08 kiến trúc, F07 thiết kế đầu vào, F09 toán tử cây định tuyến, F10 các đầu ra, F02 năm view | `F08_arch.md`, `F07_input.md`, `F09_tree_operator.md`, `F10_heads.md`, `F02_views.md` | Đọc tệp mô tả rồi vẽ bằng draw.io / PowerPoint / Inkscape / TikZ; mỗi khối, mũi tên có toạ độ, màu, cỡ chữ |
| **Hình sinh từ dữ liệu / mô hình** | F01, F03, F04, F05, F06, R1, R2, R3 | `MA_NGUON_HINH.md` | Chạy mã Python có sẵn (đường dẫn, lệnh, đầu vào được liệt kê trong tệp đó) |

Cả năm sơ đồ khối cũng có mã sinh (`Paper_CERES/figure_src/f02,f07,f08,f09,f10_*.py`). Tệp mô tả là bản "đọc được bằng mắt" của mã đó; muốn đối chiếu thì chạy mã.

## 1. Quy ước chung cho các tệp mô tả

**Hệ toạ độ.** Mỗi sơ đồ được vẽ trên một khung `matplotlib` có `xlim = 0..1`. Toạ độ trong tệp mô tả là toạ độ khung đó: gốc ở góc **dưới-trái**, `x` sang phải, `y` lên trên (khác draw.io/PowerPoint, nơi `y` đi xuống). Một hộp ghi `(x, y, w, h)` nghĩa là góc dưới-trái ở `(x, y)`, rộng `w`, cao `h`. Mũi tên ghi `(x0,y0) → (x1,y1)`, đầu mũi tên ở điểm sau.

**Đổi sang điểm ảnh/pt.** Với khung `figsize = (W, H)` inch và `ylim = (y_lo, y_hi)`, khung vẽ chiếm 77,5 % chiều rộng và 77 % chiều cao hình. Hệ số đổi (đã kiểm với kích thước trang PDF):

| Hình | figsize (in) | 1 đơn vị x | 1 đơn vị y | `y` từ mép trên = |
|---|---|---|---|---|
| F08 | 6,4 × 5,0 | 357 pt | 259 pt | `(1,0 − Y) × 259` pt |
| F07 | 6,4 × 4,3 | 357 pt | 238 pt | `(1,0 − Y) × 238` pt |
| F02 | 6,4 × 3,5 | 357 pt | 194 pt | `(1,0 − Y) × 194` pt |
| F09, F10 | lưới GridSpec | xem tệp riêng | | |

Ví dụ F08: hộp `(0,60; 0,69; 0,215; 0,18)` → trái `0,60 × 357 = 214 pt`, trên `(1,0 − 0,87) × 259 = 34 pt`, rộng `77 pt`, cao `47 pt`. Kích thước trang PDF cuối: F08 370 × 282 pt; F07 386 × 243 pt; F02 389 × 198 pt; F09 477 × 216 pt; F10 515 × 193 pt. Bản trong bài in rộng `\textwidth`, nên chỉ cần giữ **tỉ lệ**, không cần giữ pt tuyệt đối.

**Phông chữ.** DejaVu Sans (thay bằng Arial/Helvetica được). Cỡ chữ ghi theo pt của bản gốc (6–9 pt, vì hình thu vào cột bài). Công thức viết theo mathtext, bản đọc được ghi kèm.

**Hộp.** Góc bo tròn (bán kính `r` ≈ 0,01 đơn vị), nét viền `lw` (pt), màu nền `fc`, màu viền `ec`. Chữ căn giữa hộp nếu không ghi khác.

## 2. Bảng màu dùng chung (nguồn: `figure_src/figlib.py`)

**Năm view** (nền nhạt dùng để tô hộp, màu đậm để viền, mũi tên, thanh tiêu đề):

| View | Màu đậm (viền) | Nền nhạt (tô hộp) |
|---|---|---|
| routing | `#4E79A7` (xanh dương) | `#D8E4F0` |
| link | `#59A14F` (xanh lá) | `#DDEED8` |
| traffic | `#F28E2B` (cam) | `#FCE3C8` |
| energy | `#B07AA1` (tím) | `#EBDDEA` |
| environment | `#8C6D46` (nâu) | `#E8DFD0` |

**Sáu trạng thái / năm nguyên nhân** (chỉ dùng trong F10, F01, R-hình; **không trùng** với màu view):

| Lớp | Màu |
|---|---|
| normal (N) | `#BDBDBD` xám |
| congestion burst (CB) | `#E69F00` vàng cam |
| interference (INT) | `#CC79A7` hồng |
| link degradation (LD) | `#009E73` xanh ngọc |
| node failure (NF) | `#D55E00` đỏ cam |
| battery drain (BD) | `#0072B2` xanh dương đậm |

**Màu trung tính**: chữ/viền chính `#222222` (INK), xám `#7F7F7F`, xám nhạt `#E6E6E6`. **Cây định tuyến / mũi tên con → cha** dùng xanh navy `#08306B`; **việc đổi cha** tô đỏ cam `#D55E00`. **Cổng môi trường / hộp điều biến** dùng nền vàng nhạt `#FFF6E6`, viền `#C98200`.

## 3. Chỗ chưa khớp giữa hình hiện tại và bài (phát hiện khi viết mô tả)

Các điểm này ghi lại trung thực để khi vẽ lại bạn sửa luôn; chưa sửa trong `figures/`.

1. **F08, hệ số của hàm mất mát.** Hình ghi `CE_w(state) + λ·NLL_hazard`. Trong bài trọng số này là **κ** (κ = 1); λ đã dùng cho hazard rời rạc λ^c_k và cho EWC. Vẽ lại hãy dùng κ.
2. **F08, thiếu mũi tên.** Không có mũi tên từ khối lõi (B) sang khối `readout` (C), nên hình không nối hai nửa. Cần thêm (xem `F08_arch.md`, mục 4).
3. **F08, mũi tên "four supports".** Mũi tên tím từ hộp supports kết thúc ở cạnh phải của hộp `residual and norm`; theo kiến trúc nó phải đi vào `graph propagation`. Vẽ lại theo `F08_arch.md`, mục 4.
4. **F07, hai mũi tên trong cột 2 → 4.** Mũi tên tới `X^net` bắt đầu ở mép phải của ô `env` (vì `env` nằm bên phải khối mạng), thay vì mép khối `X^net`. Ngoài ra mũi tên `environment_data` đi vào mép trái khối `X^net`, đúng ra phải vào khối `env`. Mô tả ghi cả "như đang vẽ" lẫn "nên vẽ".

Ba hình còn lại (F09, F10, F02) không có sai khác đáng kể.

Hình cũ `fig1_overview.png … fig4_online.png` (Phụ lục E, mô hình nhiều giai đoạn đã bỏ) **không** nằm trong bộ mô tả này vì không phải kiến trúc hiện tại và tôi không thấy mã sinh chúng trong `figure_src/`; nếu cần, báo để mô tả riêng.
