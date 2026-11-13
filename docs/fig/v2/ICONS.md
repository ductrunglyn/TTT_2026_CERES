# Thư viện biểu tượng (icon) cho các hình CERES

Mọi hình v2 dùng **cùng một bộ biểu tượng** này, thay cho chữ. Bản đã vẽ sẵn bằng draw.io (mỗi biểu tượng kèm mã và tên, có thể sao chép sang hình khác): [drawio/ICONS.drawio](drawio/ICONS.drawio). Mỗi biểu tượng vẽ từ hình cơ bản (hình chữ nhật, tròn, đường thẳng, đường cong) nên làm được trong draw.io, PowerPoint, Inkscape hay TikZ. Tên mã `Ixx` được dùng ở cột "Biểu tượng" trong các tệp mô tả hình.

**Quy ước:** lưới biểu tượng 64 × 64 px (trên canvas 1600 px rộng), nét 3 px (nét mảnh 1,5 px), góc bo 8 px, viền `#222222` trừ khi ghi khác. Tô nền theo màu ngữ nghĩa của hình (README). Hình chiếu trong bài phải giữ chữ ≥ 24 px trên canvas 1600 px (≈ 6 pt khi in ở cột đầy trang), nên mọi nhãn chữ trong các tệp ≤ 3 từ hoặc một ký hiệu.

## 1. Dữ liệu và tensor

| Mã | Tên | Cách vẽ |
|---|---|---|
| **I01** | Khối tensor (tấm 3D) | Hình chữ nhật mặt trước `w × h`; một hình chữ nhật cùng cỡ lệch `(+d, −0,6d)`; nối bốn góc bằng bốn đường chéo, tô mặt phải và mặt trên đậm hơn 10 %. **Độ dày `d` tỉ lệ số kênh**: 5 → 8 px, 10 → 12, 11 → 14, 12 → 16, 20 → 24, 32/64/256 → 10–14 (cố định, ghi số kênh bằng chữ bên phải). Chiều ngang = thời gian, chiều dọc = nút, chiều sâu = kênh. Tô nhạt màu view, viền màu đậm view |
| **I01 mini** | Chấm token | Hình tròn bán kính 9 px, tô màu đậm của view |
| **I16** | Bảng thô | Hình chữ nhật bo góc; dải đầu cột cao 14 px tô đậm màu view (xám cho `node_metadata`); 3 đường kẻ ngang mảnh bên dưới; tên tệp ở giữa |
| **I27** | Lưới `interval × node` | Lưới 5 × 5 ô vuông 10 px, một ô tô màu; mũi tên dọc nhỏ "thời gian" bên trái, mũi tên ngang "nút" bên dưới |
| **I24** | Bản đồ nút | Hình vuông 60 px, 8–10 chấm tròn nhỏ rải đều, vài đoạn nối mảnh giữa các chấm gần nhau, một ô vuông đen (sink) ở góc |
| **I34** | Dải thời gian | Hình chữ nhật dài chia hai đoạn theo tỉ lệ (93 : 48); đoạn trái xám xanh, đoạn phải cam nhạt; ngoặc nhọn phía trên |
| **I35** | Dải 48 bước | Hình chữ nhật dài chia 48 ô (mỗi ô 9 px), viền trắng 1 px giữa ô để thấy bước |

## 2. Toán tử

| Mã | Tên | Cách vẽ |
|---|---|---|
| **I03** | Chập 1×1 | Hộp bo góc chữ `1×1`; bên trái hai cột ngắn (kênh vào), bên phải hai cột ngắn hơn hoặc dài hơn (kênh ra) theo số kênh đổi |
| **I04** | Chập giãn `(1,2)` | Trục thời gian ngang với 7 chấm; hai chấm tô đậm (`t` và `t − d`), nối bằng cung tròn nhỏ ghi `d`, cùng nối lên một chấm ở hàng trên |
| **I05** | Hàm kích hoạt | Vòng tròn Ø 44 px, nền xám nhạt `#F0F0F0`, bên trong đường cong mini: **tanh** (chữ S đối xứng qua gốc, từ −1 đến +1), **σ** (chữ S từ 0 đến 1), **ReLU** (nửa phẳng rồi dốc lên), **GELU** (như ReLU nhưng mượt quanh 0) |
| **I06** | Nhân từng phần tử | Vòng tròn Ø 40 px có chấm đặc ở tâm (`⊙`) ; dùng `⊗` (dấu nhân) khi nhân với một số vô hướng hoặc ma trận |
| **I07** | Cộng | Vòng tròn Ø 40 px có dấu `+` (`⊕`); `+1` khi cộng hằng số |
| **I08** | Tổng | Vòng tròn Ø 44 px chứa `Σ` |
| **I09** | Softmax / thanh α | Bốn thanh ngang xếp dọc, độ dài khác nhau (tổng bằng một độ dài chuẩn), mỗi thanh một màu view; với softmax theo hàng ma trận: các thanh dọc cạnh nhau |
| **I10** | Đồng hồ cổng | Nửa vòng tròn Ø 56 px, kim chỉ tại **9 giờ** (cổng đóng, `g = 0`), cung màu vàng nâu `#C98200`; hai vạch cuối cung ghi `−1` và `+1` (nhỏ) |
| **I11** | Dropout | Lưới 3 × 3 chấm, hai chấm bị gạch chéo |
| **I12** | BatchNorm | Hộp xám nhạt chữ `BN` |
| **I23** | Nhân ma trận | Vòng tròn Ø 40 px chứa `@` (hoặc `⊗`), hai mũi tên vào ở hai bên |
| **I26** | Tham số vô hướng | Hộp bo góc nhỏ viền vàng nâu chứa chữ cái tham số (`a`); phía dưới giá trị khởi tạo |
| **I22** | Đầu nối ngoài trang | Vòng tròn Ø 26 px tô màu view, chữ cái trắng đậm (`L` cho view link); hai đầu nối cùng chữ cái là một đường nối |
| **I28** | Chọn cạnh | Hai nút nối nhau bằng một mũi tên đậm; các mũi tên khác mờ |
| **I29** | Đồng hồ | Vòng tròn có hai kim, sin và cos vẽ thành hai nét ngắn bên cạnh |
| **I30–I33** | Chuẩn hoá | **I30** log: đường cong lõm lên. **I31** z-score: đường chuông có vạch ở tâm. **I32** `NaN → 0`: dấu hỏi chấm → số 0. **I33** kẹp: hai vạch ngang ±10 và đoạn đường cong bị cắt phẳng |

## 3. Đồ thị và ma trận

| Mã | Tên | Cách vẽ |
|---|---|---|
| **I14b** | Ma trận `N × N` | Hình vuông 60 px, lưới 5 × 5 mảnh, vài ô tô đậm (thưa); viền màu support: **`A_dist`** xám `#999999` (ô tô xung quanh đường chéo), **`A_adp`** tím `#B07AA1` (ô tô rải đều, nhẹ), **`A_up`** navy `#08306B` (ô tô dưới đường chéo, mũi tên ↑ nhỏ ở góc), **`A_down`** xanh sáng `#5B8FD6` (ô tô trên đường chéo, mũi tên ↓ ở góc). Với `A_up`, `A_down`: vẽ **2–3 hình vuông xếp chồng lệch** để báo "mỗi bước thời gian một ma trận" |
| **I14** | Khối tích chập đồ thị | Khung trắng chứa bốn thành phần từ trái sang phải: chín thanh ngang mảnh (nối kênh) → hộp `1×1` → biểu tượng dropout |
| **I15** | Cây định tuyến | Một ô vuông đen (sink) ở trên, hai nút tròn xanh `#4E79A7` ở giữa, bốn nút tròn ở dưới, các mũi tên navy đi từ con lên cha |

## 4. Đầu ra

| Mã | Tên | Cách vẽ |
|---|---|---|
| **I17** | Dải trạng thái / cột chồng | Dải ngang các ô vuông, mỗi ô tô màu lớp (bảng màu README); cột chồng: mỗi cột các đoạn chồng lên nhau theo xác suất, màu lớp |
| **I18** | Sáu cột lớp | Sáu cột đứng cạnh nhau, màu N, CB, INT, LD, NF, BD; một cột cao (lớp thắng) |
| **I19** | Lưới 5 × 13 | Lưới 5 hàng × 13 cột ô nhỏ; mỗi hàng màu một nguyên nhân (CB, INT, LD, NF, BD) nhạt dần sang phải |
| **I20** | Đợt | Thanh ngang có hai đầu mút (nửa vòng tròn) ghi `t0`, `t1`; màu nguyên nhân |
| **I36** | Kéo (nối khe) | Hai thanh cùng màu cách nhau một khe nhỏ, một dấu cầu `⌒` bắc qua khe |
| **I37** | Phễu (bỏ đoạn ngắn) | Phễu; thanh ngắn ở trên bị gạch chéo, thanh dài đi qua |
| **I38** | IoU | Hai thanh chồng lệch nhau, phần chung tô đậm |
| **I39** | Cột hazard | 13 cột đứng cam đỏ `#D55E00` tăng dần; cột cuối cao tới đỉnh |
| **I40** | Đường sống sót | Đường cong xanh navy giảm từ 1 xuống 0 (dạng bậc thang nối bằng chấm), vạch ngang chấm tại 0,5 |
| **I41** | Hỗn hợp theo nguyên nhân | Năm đường cong mảnh, mỗi đường màu một nguyên nhân, một đường **đen dày** ở giữa; vạch đứng nét đứt tại điểm cắt 0,5 (trung vị) |
| **I42** | Cột `p_c` | Năm cột ngắn màu nguyên nhân, độ cao ∝ xác suất, tổng bằng một độ dài chuẩn |

## 5. Mũi tên và đường nối

| Kiểu | Cách vẽ | Dùng cho |
|---|---|---|
| Luồng dữ liệu | Nét liền 3 px, đầu mũi tên tam giác đặc 12 px, màu view hoặc `#222222` | đường chính |
| Nhánh skip | Nét đứt xám `#888888` 3 px | skip, residual |
| Đầu mối ngoài trang | Hai vòng tròn cùng chữ (I22) | nối xa không vẽ đường dài |
| Đường vòng ×15 | Nét liền xám tối `#555555`, có nhãn `×15` trong hộp | lặp lớp |
| Giao nhau | Cung nhảy bán kính 6 px ở đường chạy ngang | tránh nhầm với điểm nối |
| Điểm nối (rẽ nhánh) | Chấm đặc Ø 8 px | một tín hiệu chia đôi |

## 6. Chữ

- Phông sans (DejaVu Sans/Arial). Cỡ: tiêu đề khung 30–32 px đậm; nhãn khối 24–26 px; thẻ kích thước 22–24 px (ví dụ `B×W×40×48`); chú thích nhỏ ≥ 20 px.
- **Không viết câu.** Mỗi khối chỉ có một nhãn ≤ 3 từ, hoặc ký hiệu toán (`α`, `γ`, `ω`, `A_up`, `κ`), hoặc con số (`64`, `256`, `×15`). Chú thích dài chuyển xuống chú thích của hình trong bài.
