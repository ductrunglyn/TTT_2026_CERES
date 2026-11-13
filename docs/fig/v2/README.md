# Bộ mô tả hình CERES — phiên bản v2 (ít chữ, nhiều biểu tượng, đúng logic code)

Cập nhật 2026-11-04. Bộ này **thay** các tệp `F07_input.md`, `F08_arch.md`, `F09_tree_operator.md`, `F10_heads.md` ở thư mục cha (giữ lại để đối chiếu; đừng dùng để vẽ vì có sai lệch với code, xem mục 4) và **bổ sung** bốn module trước đây chưa có hình riêng. Mỗi hình có hai phần: tệp `.md` (logic, bảng khối và mũi tên, kiểm tra) và tệp `.drawio` đã vẽ sẵn ở thư mục [drawio/](drawio/).

## 1. Danh sách

| Tệp mô tả | Bản vẽ draw.io | Nội dung |
|---|---|---|
| [F08_overview.md](F08_overview.md) | [drawio/F08_overview.drawio](drawio/F08_overview.drawio) | **Tổng quan** CERES: Encode → Core (một lớp mở ra, ×15) → Readout → Heads, thêm khung Supports và Depth |
| [M1_view_attention.md](M1_view_attention.md) | [drawio/M1_view_attention.drawio](drawio/M1_view_attention.drawio) | Chú ý theo view (4 stem, mạng chấm điểm chung, softmax, trộn) |
| [M2_env_modulation.md](M2_env_modulation.md) | [drawio/M2_env_modulation.drawio](drawio/M2_env_modulation.drawio) | Điều biến bằng môi trường (FiLM có cổng `g = tanh(a)`, `a₀ = 0`) |
| [M3_gated_dilated_conv.md](M3_gated_dilated_conv.md) | [drawio/M3_gated_dilated_conv.drawio](drawio/M3_gated_dilated_conv.drawio) | Tích chập nhân quả giãn có cổng; kim tự tháp giãn nở và trường nhìn 94 |
| [M4_graph_conv.md](M4_graph_conv.md) | [drawio/M4_graph_conv.drawio](drawio/M4_graph_conv.drawio) | Tích chập đồ thị bậc 2 trên bốn support (nối 576 kênh → 64) |
| [F07_input.md](F07_input.md) | [drawio/F07_input.drawio](drawio/F07_input.drawio) | Sáu bảng thô → ghép lưới → tensor → chuẩn hoá → cửa sổ 141 bước → mô hình |
| [F09_routing_supports.md](F09_routing_supports.md) | [drawio/F09_routing_supports.drawio](drawio/F09_routing_supports.drawio) | Cây định tuyến → `A_up`, `A_down` (hai thời điểm), ví dụ lan truyền có số |
| [F10_outputs.md](F10_outputs.md) | [drawio/F10_outputs.drawio](drawio/F10_outputs.drawio) | T1 (xác suất 6 lớp, argmax), T2 (giải mã đợt), T3 (hazard → sống sót → hỗn hợp) |
| [ICONS.md](ICONS.md) | [drawio/ICONS.drawio](drawio/ICONS.drawio) | **Thư viện biểu tượng** `I01…I42` dùng chung cho mọi hình |
| — | [drawio/CERES_tat_ca_hinh.drawio](drawio/CERES_tat_ca_hinh.drawio) | Cả chín hình trên trong **một tệp, mỗi hình một trang** (chỉ để xem nhanh; sửa ở tệp riêng của từng hình) |

Thứ tự đọc để hiểu mô hình: F08 → M1 → M2 → M3 → M4 → F09 → F07 → F10.

## 2. Nguyên tắc thiết kế (áp dụng cho mọi hình)

1. **Biểu tượng thay chữ.** Mỗi khối có một biểu tượng (ICONS.md) và nhãn ≤ 3 từ hoặc ký hiệu toán/số. Câu giải thích chuyển vào chú thích hình trong bài.
2. **Màu mang nghĩa, không trang trí.** Năm view (routing xanh dương, link xanh lá, traffic cam, energy tím, môi trường nâu), bốn support (`A_dist` xám, `A_adp` tím, `A_up` navy, `A_down` xanh sáng), sáu lớp (N xám, CB vàng cam, INT hồng, LD xanh ngọc, NF đỏ cam, BD xanh dương đậm), cổng/môi trường (vàng nâu). **Không dùng một màu cho hai nghĩa.**
3. **Hình dạng mang nghĩa.** Tensor = tấm 3D có độ dày ∝ số kênh; phép toán = hình tròn nhỏ (`⊙ ⊕ ⊗ Σ`); mạng 1×1 = hộp bo góc; hàm kích hoạt = vòng tròn có đường cong mini; ma trận = ô vuông có lưới.
4. **Mũi tên.** Nét liền = luồng dữ liệu; nét đứt = skip, residual, hoặc thứ không phải đầu vào; đường nối xa dùng **đầu nối ngoài trang** (`L`) thay cho đường dài. Giao nhau dùng cung nhảy.
5. **Đúng code.** Mọi thứ trong hình bám `CERES/models/ceres.py`, `models/losses.py`, `decode/episodes.py`, `data/*.py`; mỗi tệp mô tả có bảng "Logic thật của code" kèm số dòng.
6. **Canvas.** Mọi hình có canvas `1500–1600 px` rộng, gốc **góc trên-trái**, `y` đi xuống. Chữ tối thiểu 15 px (chú thích rất nhỏ cạnh biểu tượng), 20 px (ghi chú) và 22–26 px (nhãn).

## 3. Các tệp draw.io

**Mở:** trong VS Code mở thẳng tệp `.drawio` (cần tiện ích *Draw.io Integration*), hoặc vào https://app.diagrams.net → *File → Open from → Device*, hoặc dùng draw.io Desktop. Xuất ảnh: *File → Export as → PNG / SVG / PDF*.

**Cách vẽ (để biết khi sửa):**

- **Khối co sát chữ.** Mỗi hộp có chữ được đo bằng phông Arial thật rồi cộng đệm vừa đủ (ngang ≈ 0,3 × cỡ chữ, dọc ≈ 0,17 × cỡ chữ). Các hộp cùng loại trong một cột (bảng thô, khối ghép lưới, bước chuẩn hoá, thẻ đầu vào mô hình, hộp độ giãn) được giữ **cùng kích thước** để thẳng hàng. Khung nền bao khít nội dung (đệm 14 px).
- **Biểu tượng là hình gốc của draw.io** (hộp, elip, đường gấp khúc, chữ), không phải ảnh nhúng: bấm vào là sửa được màu, nét, kích thước. Biểu tượng nằm **trong** khối chứa nó nên kéo khối thì biểu tượng đi theo.
- **Mũi tên gắn vào khối** (có nguồn và đích): kéo khối thì mũi tên bám theo. Mũi tên bắt đầu từ điểm rẽ nhánh trên một mũi tên khác thì để tự do.
- Chỉ số dưới/trên (`A_up`, `G_c`, `X^net`, `D⁻¹`) là HTML `<sub>`/`<sup>` trong nhãn. Phông `Helvetica` (Arial trên Windows).
- Biểu đồ trong F10 (cột chồng T1, ô 48 bước của T2, cột hazard, đường sống sót, hỗn hợp, cột `p_c`) và ma trận 6 × 6 trong F09 dùng **đúng các số** trong các bảng số liệu ở `F10_outputs.md`, `F09_routing_supports.md`.
- **Chú thích:** mỗi hình có một bảng **Chú thích** ở dải dưới cùng (màu, nét, ký hiệu, công thức, kích thước) và các ghi chú xám cỡ 16 trên hình (kích thước tensor như `(B,32,N,W)`, công thức, nhãn trục biểu đồ). Nội dung từng hình ghi ở mục "Chú thích trong hình" của tệp `.md` tương ứng. Bảng chú thích là một khối riêng nằm dưới hình, xoá nó đi thì hình trở về bản không chú thích.

**Lưu ý khi đối chiếu với tệp `.md`:**

- Toạ độ trong bảng "Khối và mũi tên" của các tệp `.md` là **bố cục gốc** (hộp còn rộng). Bản `.drawio` đã co hộp sát chữ nên **kích thước hộp nhỏ hơn bảng** và mũi tên dài hơn tương ứng. Khi có chỗ khác nhau: **logic nối, màu, thứ tự** theo `.md`; **kích thước và vị trí cuối** theo `.drawio`.
- Máy này không có draw.io thật nên tôi chỉ kiểm tra bằng bộ vẽ tự viết (cùng cấu trúc XML). Khi mở bằng draw.io có thể cần chỉnh nhẹ chỗ chữ sát mép hoặc mũi tên sát khối (phông thật hơi khác phông đo).

## 4. Các điểm mô tả cũ lệch với code (đã sửa trong v2)

| # | Hình | Lệch | Đúng theo code |
|---|---|---|---|
| 1 | F08 | Không có đường từ stem link tới cổng cạnh | `ω = σ(Conv1×1(32→1)(h_link))`, `h_link` là token link **trước khi trộn view** |
| 2 | F08 | Mũi tên support đáp vào `residual and norm` | Support vào **khối tích chập đồ thị** (mỗi lớp) |
| 3 | F08 | Nối `core → readout` thiếu | Readout nhận **tổng skip**; đầu ra lớp 15 **không được dùng** |
| 4 | F08 | "BN, dropout" cùng một ô | Dropout **nằm trong** khối tích chập đồ thị (trước `⊕`); BN sau `⊕` |
| 5 | F08 | Nhánh skip không rõ vị trí | Rẽ **ngay sau cổng `f ⊙ g`**, trước tích chập đồ thị |
| 6 | F08 | `λ` | `κ` (đồng bộ với bài; `λ` đã dùng cho hazard và EWC) |
| 7 | F08 | `A_dist` "static", không nêu cách tính | Nhân Gauss `e^{−(d/σ)²}` cho cặp ≤ 25 m, chuẩn hoá hàng; `A_adp = softmax(ReLU(E₁E₂))` |
| 8 | F07 | `environment_data` vào `X^net`; thiếu bước chuẩn hoá và cửa sổ | Vào `X^env`; có `log1p → z-score → NaN→0 → ±10`; `W = 93 + 48` |
| 9 | F09 | Chỉ nêu `A_up`, `A_down` | Có chuẩn hoá cột `÷(Σ+1)`, `A_down[π(i)−1, i] = ω_i/(ω_i+1)`; sink/nút không tuyến không có ô |
| 10 | F10 | Sống sót vẽ `Π_{j<k}` và trung vị 32 (mâu thuẫn panel c: 24) | `S_k = P(T > edge_k) = Π_{j≤k}(1 − h_j)`; trung vị 24 ở cả hai |
| 11 | F10 | Không nối `p_c` từ head trạng thái sang T3 | `p_c = softmax(state)[1:5]` chuẩn hoá lại trên 5 nguyên nhân |

Hình đã xuất bản trong bài (`Paper_CERES/figures/F07…F10.pdf`) **vẫn mang các sai lệch 1–11**; nếu bạn vẽ lại theo v2 thì thay hình trong bài, hoặc báo để tôi sửa mã sinh hình `figure_src/f0x_*.py` cho khớp.
