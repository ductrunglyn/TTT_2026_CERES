# CERES

Mã nguồn của bài báo **"CERES: Routing-Aware Multi-View Learning for Cause Recognition and Remaining-Time Prognosis of
Anomaly Episodes in Agricultural Wireless Sensor Networks"** (Trần Tuấn Toàn, Hoàng Đức Trung, Lê Hoàng Sơn).

[English](README.md)

## Bài toán

Một mạng cảm biến không dây (WSN) nông nghiệp gồm 40 nút gửi số đo về một cổng thu (sink). Phần lớn nút không tới sink
trực tiếp mà chuyển gói tin qua một nút cha. Các liên kết cha–con tạo thành **cây định tuyến**, và cây này thay đổi theo
thời gian. Cứ 5 phút (một bước), mỗi nút báo các chỉ số vận hành theo bốn nhóm: định tuyến, liên kết, lưu lượng, năng
lượng. Nút cũng báo các biến môi trường như nhiệt độ, độ ẩm, pH, ánh sáng.

Mạng có thể gặp năm loại sự cố: nghẽn lưu lượng (CB), nhiễu (INT), suy giảm liên kết (LD), hỏng nút (NF) và cạn pin
(BD). Tại mỗi bước, với mỗi nút, cần giải ba task:

| Task | Câu hỏi | Chỉ số đánh giá |
|---|---|---|
| T1 · nhận diện trạng thái | Nút đang bình thường hay bị nguyên nhân nào? (6 lớp) | macro-F1, PR-AUC nhị phân |
| T2 · phát hiện đợt bất thường | Mỗi sự cố bắt đầu và kết thúc lúc nào? | F1 mức đợt (IoU ≥ 0,5) |
| T3 · tiên lượng thời gian còn lại | Sự cố đang diễn ra còn kéo dài bao lâu? | C-index, Brier tích phân (IBS), MAE |

Dữ liệu là benchmark mô phỏng ns-3 **AIRC-LABWSN**, gồm hai khối:

- **Khối A** (2023–2024): dùng để huấn luyện và validation.
- **Khối B** (2025): khác khối A về thư viện vô tuyến, mùa và lưu lượng. 20 % đầu khối B dùng cho thí nghiệm thích
  nghi, 80 % còn lại là tập test.

## Mô hình CERES

**CERES** (*Cause-resolved Episodes over Routing-aware Evolving Sensor graphs*) là một mạng nơ-ron học đầu–cuối, xây
trên nền Graph WaveNet. Từ một biểu diễn chung, mô hình cho ra cả ba đầu ra:

- **Mã hoá đa view:** bốn nhóm kênh mạng được mã hoá riêng. Một lớp chú ý theo view chọn nhóm kênh cần tin ở từng nút,
  từng bước.
- **Cây định tuyến động:** ở mỗi bước, mô hình dựng lại hai ma trận lan truyền có hướng (con → cha, cha → con) từ cây
  định tuyến quan sát được. Hai ma trận này đi kèm đồ thị khoảng cách và đồ thị tự học.
- **Môi trường qua cổng đóng:** biến môi trường điều biến đặc trưng mạng qua FiLM nhân với `tanh(a)`, khởi tạo `a = 0`.
- **Hai head học chung:** head trạng thái 6 lớp (T1) và head hazard rời rạc 5 nguyên nhân × 13 khoảng thời gian (T3).
  T2 nhận được bằng bộ giải mã đợt không cần học. Bộ giải mã nối các bước cùng nguyên nhân và bỏ đoạn quá ngắn.

Mô hình chạy nhân quả (chỉ dùng quá khứ), có trường nhìn 94 bước (≈ 8 giờ) và 1,15 triệu tham số.

## Yêu cầu

- Linux, Python 3.10, GPU NVIDIA có ≥ 8 GB bộ nhớ (đã thử trên RTX 5090, CUDA 12.8)
- PyTorch ≥ 2.4 và các gói trong `requirements.txt`

## Cài đặt

```bash
git clone https://github.com/ductrunglyn/TTT_2026_CERES.git
cd TTT_2026_CERES
conda create -n ceres python=3.10 -y && conda activate ceres
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # chọn bản đúng CUDA của máy
pip install -r requirements.txt
python -m pytest -q tests
```

## Dữ liệu và trọng số

Tải từ [Google Drive](https://drive.google.com/drive/folders/1MgI8TrxCZxxJGQcQZI_cJl9W2JeaQQpC) về thư mục gốc của repo
rồi giải nén:

```bash
tar -xzf CERES_cache.tar.gz      # cache/A, cache/B   — dữ liệu đã tiền xử lý (bắt buộc)
tar -xzf CERES_results.tar.gz    # results/<lượt>/    — trọng số và điểm của mọi lượt chạy trong bài
```

Muốn tự dựng lại `cache/` từ bảng gốc của AIRC-LABWSN: đặt `CERES_DATA_DIR` là thư mục chứa `block_2023_2024/` và
`block_2025/`, rồi chạy `python data/build_arrays.py`.

## Cách dùng

### Test mô hình CERES đã huấn luyện sẵn

```bash
python predict.py --name reg_r1_wd --part val
python predict.py --name reg_r1_wd --part test
python report.py --names reg_r1_wd             # điểm ở results/reg_r1_wd/report.json
```

### Huấn luyện và test CERES

```bash
python train.py --model ceres --reg r1_wd --name my_ceres
python predict.py --name my_ceres --part val
python predict.py --name my_ceres --part test
python report.py --names my_ceres
```

### Baseline

| Baseline | Huấn luyện |
|---|---|
| Graph WaveNet, MTGNN, STGCN, MS-TCN | `python train.py --model {gwnet,mtgnn,stgcn,mstcn} --reg r1_wd --name base_<mô_hình>_r1` |
| TimesNet, iTransformer | `python train_window.py --model {timesnet,itransformer} --reg r1_wd --name base_<mô_hình>_r1` |
| HistGradientBoosting, GDN, ActionFormer, DeepHit | `python baselines/{hgb,gdn,actionformer,deephit}.py --name base_<mô_hình>` |
| Kaplan–Meier | không cần huấn luyện (`python report.py --names base_km`) |

Test:

- Hai hàng đầu: chạy `predict.py --part val` và `--part test` như với CERES.
- Hàng thứ ba: chạy `python baselines/<mô_hình>.py --name base_<mô_hình> --predict-test`.
- Sau đó chấm bằng `python report.py --names <các_lượt>`.

Muốn test baseline đã huấn luyện sẵn thì bỏ qua lệnh huấn luyện.

### Tái lập toàn bộ kết quả của bài

```bash
tools/reproduce_paper.sh                                     # khoảng 3–4 giờ trên một RTX 5090
python summary.py --main reg_r1_wd --suffix _r1 --out SUMMARY_CERES_r1.md   # chỉ dựng bảng từ điểm đã có
```

Kết quả ghi vào `results/SUMMARY_CERES_r1.md`; hình và bảng LaTeX của bài ghi vào `paper/`.

## Trích dẫn

```bibtex
@article{toan2026ceres,
  title  = {CERES: Routing-Aware Multi-View Learning for Cause Recognition and Remaining-Time Prognosis of
            Anomaly Episodes in Agricultural Wireless Sensor Networks},
  author = {Tran Tuan Toan and Hoang Duc Trung and Le Hoang Son},
  year   = {2026}
}
```

Một phần mã baseline được chỉnh từ repo chính thức của từng mô hình (giấy phép MIT / BSD); nguồn ghi ở đầu mỗi tệp.
