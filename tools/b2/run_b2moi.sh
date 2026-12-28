#!/usr/bin/env bash
# Thực nghiệm B2 MỚI (14/12) = TOPO KHÁC ("bdoubleprime": toạ độ mới, cây tới 6–7 bước nhảy) + lịch sự cố mới với
# phân phối độ dài khác (trung vị 32 so với 24) + môi trường của B hoán vị nút. Cùng khoảng thời gian với B.
# Đồ thị cố định trong checkpoint được thay bằng đồ thị của B2 mới lúc chấm test (CERES_TEST_GRAPH=B, xem predict.py).
# Giao thức giữ nguyên bài: checkpoint huấn luyện trên A (KHÔNG huấn luyện lại), bộ giải mã đợt chỉnh trên val A
# (pred_val.npz liên kết từ results/ — val nằm trên A nên không đổi), chấm 80 % cuối khối B2 chia 10 đoạn.
# Không chọn lại cấu hình / siêu tham số nào.
#   KHOI=B3 → khối B3 (cache_B3/, results_B3/).
#   setsid nohup tools/b2/run_b2moi.sh > results_B2moi/RUN_B2.log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
PY="${PY:-$HOME/miniconda3/envs/MTL/bin/python}"
KHOI="${KHOI:-B2}"   # B2 (mặc định) hoặc B3 — cùng giao thức
case "$KHOI" in
  B2) export CERES_BLOCK_B=block_2025_B2 CERES_CACHE_DIR=cache_B2moi CERES_RESULTS_DIR=results_B2moi ;;
  B3) export CERES_BLOCK_B=block_2025_B3 CERES_CACHE_DIR=cache_B3 CERES_RESULTS_DIR=results_B3 ;;
  *) echo "KHOI phải là B2 hoặc B3"; exit 1 ;;
esac
export CERES_TEST_GRAPH=B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
SRC=results
DST=$CERES_RESULTS_DIR
log() { echo "$(date '+%F %T') $*"; }
mkdir -p "$DST"
rm -f "$DST/B2_DONE"

# 13 mô hình của bảng chính × 5 seed (42 = lượt gốc, 43–46 = hậu tố _s<seed>) + lưới 6 cấu hình CERES (seed 42)
MAIN="reg_r1_wd base_gwnet_r1 tn2_gwnet_l base_mtgnn_r1 base_stgcn_r1 base_timesnet_r1
      base_itransformer_r1 base_mstcn_r1 base_padcl_r1 base_dcrnn_r1 base_lakha_r1 base_hifinet_r1"
GRID="reg_r0_base reg_r2_drop reg_r3_noise reg_r4_small reg_r5_all"
NAMES=()
for b in $MAIN; do for s in 42 43 44 45 46; do
  n=$b; [ "$s" = 42 ] || n="${b}_s$s"; NAMES+=("$n")
done; done
NAMES+=($GRID)

log "$KHOI: dự đoán test cho ${#NAMES[@]} lượt"
OK=()
for n in "${NAMES[@]}"; do
  [ -f "$SRC/$n/model.pt" ] || { log "thiếu model.pt: $n"; continue; }
  mkdir -p "$DST/$n"
  for f in config.json model.pt pred_val.npz best.json; do
    [ -e "$SRC/$n/$f" ] && ln -sfn "../../$SRC/$n/$f" "$DST/$n/$f"
  done
  if [ ! -f "$DST/$n/pred_test.npz" ]; then
    $PY predict.py --name "$n" --part test >> "$DST/predict.log" 2>&1 || { log "lỗi dự đoán: $n"; continue; }
  fi
  OK+=("$n")
done

log "$KHOI: chấm (report.py) ${#OK[@]} lượt + KM"
$PY report.py --names "${OK[@]}" base_km > "$DST/report.log" 2>&1 || log "lỗi report"
log "$KHOI: F1 sự kiện (event_eval.py)"
$PY event_eval.py --names "${OK[@]}" > "$DST/event_eval.log" 2>&1 || log "lỗi event_eval"
log "$KHOI: XONG"
touch "$DST/B2_DONE"
