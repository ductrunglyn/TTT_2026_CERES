# CERES — kiến trúc trên nền Graph WaveNet

Cập nhật 2026-10-28. Bài toán, dữ liệu, metric: [BAI_TOAN.md](BAI_TOAN.md). Code: `models/ceres.py`, `models/losses.py`,
`decode/episodes.py`, `train.py`.

## 1. Bốn phương pháp luận: còn dùng gì

| Phương pháp | Còn dùng? | Ở đâu trong CERES mới | Kiểm chứng bằng |
|---|---|---|---|
| **Multi-view** | **Có** | 4 view mạng (routing 5 · link 12 · traffic 20 · energy 11 cột) có stem riêng, gộp bằng chú ý theo view tại từng (nút, bước); môi trường là view ngoại sinh vào qua FiLM có cổng | ablation: gộp sớm kiểu GWNet gốc (nối mọi cột vào một stem); bỏ môi trường; trọng số view theo nguyên nhân |
| **Multi-task** | **Có** | một backbone, hai head học chung: trạng thái 6 lớp + hazard thời gian còn lại; đầu ra 2 suy ra từ head trạng thái | ablation: chỉ head trạng thái; chỉ head thời gian còn lại; đổi λ |
| **Multi-stage** | **Không** (bỏ) | huấn luyện **một giai đoạn, đầu–cuối**. Lúc suy luận chỉ có một bước hậu xử lý không học (giải mã đợt) — không gọi là "stage" và không phải đóng góp | — |
| **Continual learning** | **Có, như một thí nghiệm riêng** — không phải thành phần kiến trúc | kịch bản tự nhiên của Data_v2: khối A chạy PHY LR-WPAN đã vá, khối B chạy PHY gốc ⇒ "mạng đổi phần mềm lớp vật lý". Mô hình học trên A, thích nghi bằng 20 % đầu khối B, không được quên A | mục 6 |

Lý do bỏ multi-stage: v4 có Stage 1 → 2 → 3 → 4 với Stage 1 đóng băng, tracker, Phase A–D, C′. Lượt chạy cũ cho thấy
Stage 3 không hơn nguyên nhân sẵn có của Stage 2 (0,999 so với 0,9996), còn mỗi stage thêm một bộ siêu tham số và
một nguồn lỗi. Hai head học chung trên một backbone làm được cả hai việc nhận diện và dự báo.

## 2. Sơ đồ

```text
                 ┌ routing (5)  ─ stem ┐
x_net (W×40×48) ─┤ link (12)    ─ stem ├─ chú ý theo view α_v(n,t) ─► h (d=32)
                 ├ traffic (20) ─ stem ┤                                │
                 └ energy (11)  ─ stem ┘                                │ FiLM: h·(1+g·γ) + g·β, g = tanh(a), a₀ = 0
x_env (W×40×10) ─ stem ─► (γ, β) ───────────────────────────────────────┘
                                                                        ▼
link stem ─► trọng số cạnh w(n,t) = σ(·) ─► cây định tuyến động từ parent_id(t): A_up(t), A_down(t)
                                                                        ▼
        Graph WaveNet: 3 khối × 5 lớp TCN giãn nở có cổng (giãn nở 1,2,4,8,16; trường nhìn 94 bước ≈ 7,8 giờ)
        mỗi lớp: tích chập đồ thị khuếch tán bậc 2 trên {A_khoảng cách, A_tự học, A_up(t), A_down(t)}
                                                                        ▼
                                                  skip → ReLU → 1×1 → z(n,t) (256)
                                      ┌─────────────────────────────────┴──────────────────────────┐
                        head trạng thái: 6 logit                          head hazard: 5 nguyên nhân × 13 bin
                                      │                                                             │
                              ĐẦU RA 1 (theo bước)                                   ĐẦU RA 3: S_c(h) = Π(1 − h_k)
                                      └──► giải mã đợt (nối khe, bỏ đoạn ngắn) ──► ĐẦU RA 2
```

Mọi phép trên trục thời gian là nhân quả: đầu ra ở bước t chỉ nhìn các bước t − 93 … t (đã có test
`test_causal_in_time`). Vì mô hình tích chập theo thời gian, lúc suy luận chạy một lượt cho cả một dải dài.

## 3. So với Graph WaveNet gốc

| Thành phần | GWNet gốc (nnzhan/Graph-WaveNet) | CERES |
|---|---|---|
| Đầu vào | một tensor, một `start_conv` | 4 view có stem riêng + chú ý theo view; môi trường qua FiLM có cổng |
| Đồ thị | ma trận kề tĩnh (2 chiều chuyển) + tự học | khoảng cách (tĩnh) + tự học + **cây định tuyến theo từng bước** với trọng số cạnh học từ view liên kết |
| Tích chập đồ thị | `einsum('ncvl,vw->ncwl')`, A cố định theo thời gian | thêm nhánh `einsum('bcvt,btvw->bcwt')`, A khác nhau ở mỗi bước, căn theo bước cuối |
| Khối TCN có cổng, skip, residual, BatchNorm | có | giữ nguyên |
| Đầu ra | hồi quy 12 bước tương lai ở bước cuối | dự đoán dày theo mọi bước: phân lớp 6 lớp + hazard rời rạc |
| Loss | MAE | cross-entropy có trọng số lớp + NLL logistic-hazard có kiểm duyệt |

## 4. Loss và huấn luyện

- L = CE(trạng thái; trọng số lớp ∝ tần suất^(−1/2), bỏ nút–bước bị che) + λ · NLL_hazard (chỉ trên nút–bước bất
  thường thật, dùng head của nguyên nhân thật), λ = 1.
- Lúc suy luận đầu ra 3 trộn theo xác suất nguyên nhân: S(h) = Σ_c p(c | bất thường) · S_c(h).
- Cửa sổ huấn luyện: 93 bước ngữ cảnh + 48 bước có nhãn; lấy mẫu ngẫu nhiên trong phần train; AdamW 1e-3, cosine,
  bf16; chọn epoch theo loss val, dừng sớm sau 8 epoch không cải thiện. Seed 42.

## 5. Mô hình so sánh

Câu hỏi "có làm đúng bài toán của CERES không" chia làm hai nhóm:

**Nhóm 1 — đủ 3 đầu ra (so sánh backbone).** Các mô hình này *bản thân không* giải bài toán của CERES: MTGNN và GWNet
gốc là mô hình **dự báo** không–thời gian; TimesNet, iTransformer là backbone chuỗi thời gian tổng quát (dự báo /
phân lớp / phát hiện bất thường không giám sát). Để so sánh công bằng, ta **thay backbone** và giữ nguyên hai head,
loss, bộ giải mã đợt, dữ liệu, chia tập của CERES. Khi đó chúng làm đủ 3 đầu ra và mọi khác biệt đến từ backbone.

| Mô hình | Có đồ thị | Ghi chú |
|---|---|---|
| GWNet gốc | tĩnh + tự học | đối chứng trực tiếp: CERES trừ đi mọi nâng cấp |
| MTGNN | tự học | |
| STGCN | tĩnh | |
| TimesNet, iTransformer (Time-Series-Library) | không | mỗi nút một chuỗi |

**Nhóm 2 — đơn nhiệm.** Chỉ làm một (hoặc một phần) trong 3 đầu ra, so trên đúng đầu ra đó:

| Mô hình | Đầu ra | Ghi chú |
|---|---|---|
| GDN | một phần đầu ra 1 | phát hiện bất thường **không giám sát**, chỉ nhị phân bình thường/bất thường ⇒ so bằng PR-AUC nhị phân |
| HistGradientBoosting | đầu ra 1 | đặc trưng cửa sổ thủ công; mốc sàn mạnh |
| MS-TCN | đầu ra 1 (và 2 qua cùng bộ giải mã) | phân đoạn theo bước có giám sát, không đồ thị |
| ActionFormer | đầu ra 2 | định vị đoạn; bản gốc nhìn cả tương lai (không nhân quả) ⇒ ghi rõ là cận trên ngoại tuyến |
| Kaplan–Meier theo nguyên nhân + tuổi | đầu ra 3 | dùng tuổi THẬT của đợt (oracle) ⇒ sàn bắt buộc phải vượt |
| DeepHit | đầu ra 3 | sống sót rời rạc trên đặc trưng thủ công tại bước hiện tại |

**Cách chuyển từng baseline sang bài toán (đã code, `models/baselines/`, `baselines/`, `train_window.py`):**

| Mô hình | Nguồn | Thay đổi so với bản gốc |
|---|---|---|
| GWNet | nnzhan/Graph-WaveNet 6b162e8 (MIT) | trunk cùng cỡ CERES; đầu vào mạng + môi trường nối thẳng; đầu ra dày + hai head CERES |
| MTGNN | nnzhan/MTGNN f811746 (MIT) | 4 lớp, dilation_exponential 2 ⇒ RF 91; seq_length = RF để skip conv trượt cho đầu ra dày; LayerNorm (kênh, nút, thời gian) → (kênh, nút) tại từng bước để giữ nhân quả |
| STGCN | viết lại từ bài báo (bản PyTorch tham khảo là LGPL) | Kt = 3, Ks = 3 Chebyshev, n_his = 96 ⇒ Ko = 88 |
| TimesNet, iTransformer | thuml/Time-Series-Library 4e938a1 (MIT) | nhánh classification, thay projection bằng hai head; mỗi nút một mẫu 96 × 58, dự đoán bước cuối; chọn epoch trên val bước trượt 4 |
| MS-TCN | yabufarha/ms-tcn 33ed91c (MIT) | tích chập chỉ đệm trái (nhân quả); 3 stage × 4 lớp ⇒ RF 91; CE có trọng số lớp + 0,15 T-MSE |
| GDN | d-ailin/GDN 9853899 (MIT) | viết dạng dày không cần torch_geometric; "cảm biến" = 58 biến của một nút; chuẩn hoá sai số theo trung vị / IQR của VAL (gốc dùng chính test) |
| ActionFormer | happyharrycn/actionformer_release 61ea7eb (MIT) | chép nguyên libs/modeling; NMS 1-D viết lại bằng Python; không EMA; mỗi "video" = một nút × 2.304 bước |
| DeepHit | havakv/pycox 3eccdd7 (BSD-2) | loss DeepHitSingle (α 0,2, σ 0,1) viết lại; MLP 2 × 256 |
| HGB | scikit-learn | 348 đặc trưng cửa sổ; 800.000 nút–bước train; số vòng chọn trên val |

Công thức huấn luyện chung cho mọi mô hình học sâu có giám sát: cùng trọng số lớp, cùng AdamW/cosine, cùng cửa sổ, cùng
cấu hình chống quá khớp phần huấn luyện (weight decay, nhiễu, dropout đầu vào) đã chọn cho CERES; dropout / số kênh
của baseline giữ theo bài gốc; chọn epoch theo loss val.

## 6. Thí nghiệm continual learning (sau khi lõi chạy ổn)

- **Dữ liệu:** học trên khối A (PHY đã vá). Khối B (PHY gốc) chia: 20 % đầu = dữ liệu thích nghi (có nhãn), vùng đệm,
  80 % còn lại = **test chung cho mọi thí nghiệm** (kể cả kết quả chính).
- **Phương pháp:** (i) không thích nghi (zero-shot) · (ii) fine-tune thẳng · (iii) EWC · (iv) replay bộ đệm nhỏ cửa sổ
  của A.
- **Đo:** độ dẻo = metric trên test B; độ ổn định = metric trên val A sau khi thích nghi (mức quên).
- **Điều kiện có ý nghĩa:** chỉ đáng báo cáo nếu (i) tụt rõ so với val A. Nếu lệch PHY quá nhỏ, ghi đúng như vậy.

## 7. Ablation cho từng nâng cấp

| Ablation | Cờ `train.py` | Trả lời |
|---|---|---|
| bỏ môi trường | `--no-env` | môi trường có giúp không (kỳ vọng: không với nhận diện) |
| bỏ cây định tuyến động | `--no-routing` | đóng góp chính của CERES |
| bỏ đồ thị tự học / khoảng cách | `--no-adaptive` / `--no-static` | |
| gộp sớm thay vì chú ý theo view | `--fusion concat` | multi-view |
| chỉ head trạng thái | `--lambda-surv 0` | multi-task có giúp nhận diện không |
