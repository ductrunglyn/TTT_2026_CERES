#!/usr/bin/env bash
# Bảng 2 (thích nghi, mọi mô hình): fine-tune 20 % và 5 % cho 12 baseline × seed 42–46 trên B gốc và B2 mới, cùng
# giao thức với CERES (train_cl.py, CL_TRAIN; test = 80 % cuối khối, chung với zero-shot).
#   B gốc  → results/        (cùng topo với A, đồ thị A)
#   B2 mới → results_B2moi/  (topo khác, CERES_TEST_GRAPH=B)
# Tên lượt: cl_finetune_<khoá>_r1[_s<seed>], cl_frac05_<khoá>_r1[_s<seed>]. Bỏ qua lượt đã có pred_test.npz.
#   BLOCKS="B3" LOGD=results_B3 → chỉ khối B3 (cache_B3/, results_B3/); mặc định BLOCKS="B B2".
#   setsid nohup tools/b2/run_cl_baselines.sh > results_B2moi/RUN_CL_BASE.log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
export PY="${PY:-$HOME/miniconda3/envs/MTL/bin/python}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
LANES="${LANES:-4}"
LOGD="${LOGD:-results_B2moi}"
BLOCKS="${BLOCKS:-B B2}"
log() { echo "$(date '+%F %T') $*"; }
rm -f "$LOGD/CL_BASE_DONE"
# khoá:init
MODELS="gwnet:base_gwnet_r1 lakha:base_lakha_r1 hifinet:base_hifinet_r1 gwnetl:tn2_gwnet_l
        mtgnn:base_mtgnn_r1 stgcn:base_stgcn_r1 dcrnn:base_dcrnn_r1 mstcn:base_mstcn_r1
        timesnet:base_timesnet_r1 itransformer:base_itransformer_r1 padcl:base_padcl_r1"
JOBS="$LOGD/cl_base_jobs.txt"; : > "$JOBS"
for blk in $BLOCKS; do for kv in $MODELS; do k="${kv%%:*}"; init="${kv#*:}"
  for s in 42 43 44 45 46; do sf=""; [ "$s" = 42 ] || sf="_s$s"
    echo "$blk|cl_finetune_${k}_r1$sf|--init $init$sf --method finetune --seed $s" >> "$JOBS"
    echo "$blk|cl_frac05_${k}_r1$sf|--init $init$sf --method finetune --adapt-frac 0.05 --seed $s" >> "$JOBS"
  done; done; done
one() {
  IFS='|' read -r blk n a <<< "$1"
  if [ "$blk" = B2 ]; then
    export CERES_BLOCK_B=block_2025_B2 CERES_CACHE_DIR=cache_B2moi CERES_RESULTS_DIR=results_B2moi CERES_TEST_GRAPH=B; D=results_B2moi
  elif [ "$blk" = B3 ]; then
    export CERES_BLOCK_B=block_2025_B3 CERES_CACHE_DIR=cache_B3 CERES_RESULTS_DIR=results_B3 CERES_TEST_GRAPH=B; D=results_B3
  else
    unset CERES_BLOCK_B CERES_CACHE_DIR CERES_RESULTS_DIR CERES_TEST_GRAPH; D=results
  fi
  if [ ! -f "$D/$n/pred_test.npz" ]; then
    $PY train_cl.py $a --name "$n" > "$D/$n.train.log" 2>&1 || { echo "$(date '+%F %T') LỖI huấn luyện $blk $n"; return; }
    for part in val test; do
      $PY predict.py --name "$n" --part $part >> "$D/predict_cl_base.log" 2>&1 || { echo "$(date '+%F %T') LỖI dự đoán $blk $n $part"; return; }
    done
  fi
  echo "$(date '+%F %T') xong $blk $n"
}
export -f one
log "CL baseline: $(wc -l < "$JOBS") lượt, $LANES lane"
tr '\n' '\0' < "$JOBS" | xargs -0 -P "$LANES" -I{} bash -c 'one "$@"' _ {}

# chấm theo khối
score() {  # $1 = khối, $2 = thư mục kết quả
  N=$(grep "^$1|" "$JOBS" | cut -d'|' -f2 | while read -r n; do [ -f "$2/$n/pred_test.npz" ] && echo "$n"; done | tr '\n' ' ')
  echo "$(date '+%F %T') chấm $1: $(echo $N | wc -w) lượt"
  $PY report.py --names $N > "$2/report_cl_base.log" 2>&1 || echo "$(date '+%F %T') lỗi report $1"
  $PY event_eval.py --names $N > "$2/event_cl_base.log" 2>&1 || echo "$(date '+%F %T') lỗi event $1"
}
export JOBS
for blk in $BLOCKS; do case "$blk" in
  B2) env CERES_BLOCK_B=block_2025_B2 CERES_CACHE_DIR=cache_B2moi CERES_RESULTS_DIR=results_B2moi bash -c "$(declare -f score); score B2 results_B2moi" ;;
  B3) env CERES_BLOCK_B=block_2025_B3 CERES_CACHE_DIR=cache_B3 CERES_RESULTS_DIR=results_B3 bash -c "$(declare -f score); score B3 results_B3" ;;
  B)  # event_eval ghi đè results/EVENTS.md của bài → sao lưu rồi khôi phục
      cp -p results/EVENTS.md results/EVENTS.md.bak_cl_base
      bash -c "$(declare -f score); score B results"
      mv -f results/EVENTS.md.bak_cl_base results/EVENTS.md ;;
esac; done
log "CL baseline: XONG"
touch "$LOGD/CL_BASE_DONE"
