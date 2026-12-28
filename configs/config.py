"""Cấu hình duy nhất của CERES (Data_v2). Định nghĩa bài toán: ../Paper_CERES_APIN/tai_lieu/1_nen_tang/BAI_TOAN.md; kiến trúc: …/KIEN_TRUC.md."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Thư mục dữ liệu gốc (hai thư mục block_2023_2024/ và block_2025/). Đặt biến môi trường CERES_DATA_DIR để đổi.
DATA_DIR = Path(os.environ.get("CERES_DATA_DIR", ROOT.parent / "Data_v2" / "data"))
# Đánh giá trên một khối B khác (vd. B2 = lịch sự cố độc lập) mà không đè kết quả gốc: đặt cả ba biến
#   CERES_BLOCK_B=block_2025_B2 CERES_CACHE_DIR=cache_B2moi CERES_RESULTS_DIR=results_B2moi   (xem ../Paper_CERES_APIN/tai_lieu/4_thuc_nghiem_12-2026/; B3: cache_B3, results_B3)
CACHE_DIR = Path(os.environ.get("CERES_CACHE_DIR", ROOT / "cache"))
RESULTS_DIR = Path(os.environ.get("CERES_RESULTS_DIR", ROOT / "results"))
if not CACHE_DIR.is_absolute():
    CACHE_DIR = ROOT / CACHE_DIR
if not RESULTS_DIR.is_absolute():
    RESULTS_DIR = ROOT / RESULTS_DIR


def node_metadata_path(block: str) -> Path:
    """Toạ độ nút: bản chép trong cache/<khối>/ (có sẵn trong gói cache) nếu có, nếu không thì đọc từ dữ liệu gốc."""
    p = CACHE_DIR / block / "node_metadata.csv"
    return p if p.exists() else DATA_DIR / BLOCKS[block] / "node_metadata.csv"

BLOCKS = {"A": "block_2023_2024", "B": os.environ.get("CERES_BLOCK_B", "block_2025")}  # A = train/val, B = thích nghi (CL) + test
if BLOCKS["B"] != "block_2025" and (CACHE_DIR == ROOT / "cache" or RESULTS_DIR == ROOT / "results"):
    raise RuntimeError("CERES_BLOCK_B khác block_2025 thì phải đặt cả CERES_CACHE_DIR và CERES_RESULTS_DIR riêng "
                       "(tránh ghi đè cache/ và results/ của khối B gốc)")
SEED = 42
N_NODES = 40                                               # nút cảm biến 1..40; sink (0) không là nút đồ thị

# ---------------------------------------------------------------- nhãn (đầu ra 1)
CLASSES = ("normal", "congestion_burst", "interference", "link_degradation", "node_failure", "battery_drain")
N_CLASSES = len(CLASSES)
CAUSES = CLASSES[1:]                                       # 5 nguyên nhân, chỉ số 1..5 trong CLASSES
IGNORE = -1                                                # nút–bước bị che (cạn pin / hiệu ứng vắng mặt)

# ---------------------------------------------------------------- đầu vào: 4 view mạng + môi trường
# Cột bị loại và lý do: BAI_TOAN.md §3.2 (Paper_CERES_APIN/tai_lieu/1_nen_tang). Ba cột trùng lặp cũng bỏ: packet_loss_rate (= 1 − pdr),
# dropped_packets (≡ dropped_transmissions), residual_energy_j (= soc × dung lượng).
VIEWS = {
    "routing": ("route_valid", "sink_reachable_flag", "hop_count_to_sink", "parent_change_flag", "rank"),
    "link": ("link_present", "metric_observed", "tx_attempts", "successful_deliveries", "rssi_dbm", "snr_db", "pdr",
             "etx", "retransmission_count", "one_hop_delay_ms", "one_hop_delay_missing", "degradation_flag"),
    "traffic": ("generated_packets", "forwarded_packets", "tx_attempted_packets", "successful_transmissions",
                "received_packets", "dropped_transmissions", "avg_queue_length", "max_queue_length",
                "mac_tx_drop_count", "mac_retry_count", "csma_backoff_count", "offered_load_bps", "throughput_bps",
                "source_generated_packets", "source_transmitted_packets", "delivered_source_samples",
                "network_dropped_source_samples", "dropped_source_samples", "mean_sample_age_at_delivery_s",
                "sample_age_missing"),
    "energy": ("soc", "energy_tx_j", "energy_rx_j", "energy_idle_j", "energy_sleep_j", "energy_harvested_j",
               "radio_tx_airtime_s", "radio_rx_airtime_s", "radio_awake_s", "radio_sleep_s", "low_energy_flag"),
}
ENV = ("air_temperature", "air_humidity", "soil_temperature", "soil_humidity", "ph", "ec", "light", "missing_flag",
       "hour_sin", "hour_cos")
LOCAL_TZ_HOURS = 7                                         # giờ trong ngày theo Asia/Ho_Chi_Minh (bài DIB §4.3.6)

# ---------------------------------------------------------------- đầu ra 3: bin hazard của thời gian còn lại (bước)
HAZARD_EDGES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72)  # bin k: (edge[k−1], edge[k]]; bin cuối thêm "> 72"
N_BINS = len(HAZARD_EDGES) + 1

# ---------------------------------------------------------------- chia tập
N_SPLIT_BLOCKS = 15                                        # khối A chia 15 đoạn liền
VAL_BLOCKS = (3, 8, 13)                                    # rải đều theo mùa
MAX_EPISODE = 72                                           # đợt dài nhất (trừ một ngoại lệ BD) — vùng đệm nhãn
LOOKBACK = 96                                              # độ dài đầu vào tối đa của MỌI mô hình (8 giờ)
PURGE = LOOKBACK + MAX_EPISODE                             # 168 bước = 14 giờ quanh mọi ranh giới — cố định, không theo mô hình
B_ADAPT_FRAC = 0.2                                         # 20 % đầu khối B: dữ liệu thích nghi (CL); phần còn lại: test

# ---------------------------------------------------------------- mô hình (nền Graph WaveNet)
MODEL = dict(
    d_view=32,                 # chiều mỗi view sau stem
    residual_channels=64,
    dilation_channels=64,
    skip_channels=256,
    end_channels=256,
    kernel_size=2,
    blocks=3,
    layers=5,                  # giãn nở 1, 2, 4, 8, 16 ⇒ trường nhìn 1 + 3·31 = 94 bước (> đợt dài nhất 72)
    gcn_order=2,
    adaptive_dim=10,
    dropout=0.3,
)
OUT_STEPS = 48                 # số bước có dự đoán trong mỗi cửa sổ huấn luyện (cửa sổ = trường nhìn − 1 + 48)

TRAIN = dict(
    batch_size=16,
    lr=1e-3,
    weight_decay=1e-4,
    epochs=40,
    windows_per_epoch=4000,
    patience=8,
    lambda_surv=1.0,           # trọng số loss thời gian còn lại
    grad_clip=5.0,
    input_noise=0.0,           # chống quá khớp: nhiễu Gauss trên đầu vào đã chuẩn hoá (chỉ khi train)
    feat_drop=0.0,             # chống quá khớp: dropout trên đặc trưng đầu vào (chỉ khi train)
)

# Lưới chống quá khớp cho CERES: cấu hình chọn theo macro-F1 val A (r1_wd = mô hình chính); val loss chỉ dùng để giữ
# trọng số epoch tốt nhất khi huấn luyện. Cấu hình chọn dùng cho ablation, continual learning và làm công thức huấn
# luyện chung cho mọi baseline học sâu.
REG_GRID = {
    "r0_base": dict(),
    "r1_wd": dict(weight_decay=1e-2),
    "r2_drop": dict(dropout=0.5),
    "r3_noise": dict(input_noise=0.1, feat_drop=0.1),
    "r4_small": dict(residual_channels=32, dilation_channels=32, skip_channels=128, end_channels=128),
    "r5_all": dict(weight_decay=1e-2, dropout=0.5, input_noise=0.1, feat_drop=0.1),
}
N_TEST_BLOCKS = 10                                         # ± = độ lệch chuẩn qua 10 đoạn liền của test
