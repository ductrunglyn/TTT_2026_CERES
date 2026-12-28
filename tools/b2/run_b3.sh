#!/usr/bin/env bash
# Khối B3 (topo thứ ba "btripleprime", centered_stratified_jitter_seed_27121201) — CÙNG mọi kịch bản của B2 mới:
#   0. dựng cache_B3/B từ Data_v2/data/block_2025_B3 (cache_B3/A trỏ tới cache/A)
#   1. zero-shot: 12 mô hình × 5 seed + lưới CERES r0–r5 (seed 42)            → tools/b2/run_b2moi.sh   (KHOI=B3)
#   2. thích nghi CERES: FT/EWC10/EWC1e4/Replay 20 %, FT 5 %/1 %, scratch_B;
#      GWNet/Lakha/HiFiNet FT 20 %/5 %                                          → tools/b2/run_b2moi_cl.sh (KHOI=B3)
#   3. thích nghi mọi baseline còn lại: FT 20 %/5 %                            → tools/b2/run_cl_baselines.sh (BLOCKS=B3)
# Bước 2–3 nếu có lượt lỗi (thường là hết bộ nhớ GPU khi 3 lane trùng mô hình lớn) thì chạy lại 1 lane (bỏ qua lượt đã xong).
#   setsid nohup tools/b2/run_b3.sh > results_B3/RUN_B3.log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
export PY="${PY:-$HOME/miniconda3/envs/MTL/bin/python}"
R=results_B3
log() { echo "$(date '+%F %T') $*"; }
mkdir -p "$R" cache_B3
rm -f "$R/B3_ALL_DONE"

if [ ! -f cache_B3/B/meta.json ]; then
  [ -e cache_B3/A ] || ln -sfn ../cache/A cache_B3/A
  log "0. dựng cache_B3/B"
  CERES_BLOCK_B=block_2025_B3 CERES_CACHE_DIR=cache_B3 CERES_RESULTS_DIR=$R \
    $PY data/build_arrays.py --block B > "$R/build_cache.log" 2>&1 || { log "LỖI dựng cache"; exit 1; }
fi

log "1. zero-shot"
KHOI=B3 tools/b2/run_b2moi.sh > "$R/RUN_ZS.log" 2>&1

log "2. thích nghi CERES (+ GWNet/Lakha/HiFiNet)"
KHOI=B3 LANES=3 tools/b2/run_b2moi_cl.sh > "$R/RUN_CL.log" 2>&1
if grep -q "LỖI" "$R/RUN_CL.log"; then
  log "2b. chạy lại lượt lỗi, 1 lane"
  KHOI=B3 LANES=1 tools/b2/run_b2moi_cl.sh > "$R/RUN_CL_retry.log" 2>&1
fi

log "3. thích nghi các baseline còn lại"
BLOCKS=B3 LOGD=$R LANES=3 tools/b2/run_cl_baselines.sh > "$R/RUN_CL_BASE.log" 2>&1
if grep -q "LỖI" "$R/RUN_CL_BASE.log"; then
  log "3b. chạy lại lượt lỗi, 1 lane"
  BLOCKS=B3 LOGD=$R LANES=1 tools/b2/run_cl_baselines.sh > "$R/RUN_CL_BASE_retry.log" 2>&1
fi
log "B3: XONG"
touch "$R/B3_ALL_DONE"
