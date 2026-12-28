#!/usr/bin/env bash
# Thích nghi (continual learning) trên B2 MỚI (topo khác) — cùng giao thức tab:cltest của khối B gốc:
# xuất phát từ checkpoint huấn luyện trên A, học trên 85 % đầu phần adapt (20 % đầu khối), chọn epoch theo 15 % cuối
# phần adapt, chấm trên 80 % cuối khối (cùng test với zero-shot). Đồ thị cố định theo khối của từng lô (CERES_TEST_GRAPH=B).
#   CERES:    finetune, EWC λ=10, EWC λ=1e4, replay (20 %); finetune 1 % và 5 %; scratch_B   × seed 42–46
#   baseline: GWNet, Lakha, HiFiNet — finetune 20 % và 5 %                                   × seed 42–46
#   KHOI=B3 → khối B3 (cache_B3/, results_B3/).
#   setsid nohup tools/b2/run_b2moi_cl.sh > results_B2moi/RUN_CL.log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
export PY="${PY:-$HOME/miniconda3/envs/MTL/bin/python}"
KHOI="${KHOI:-B2}"   # B2 (mặc định) hoặc B3 — cùng giao thức
case "$KHOI" in
  B2) export CERES_BLOCK_B=block_2025_B2 CERES_CACHE_DIR=cache_B2moi CERES_RESULTS_DIR=results_B2moi ;;
  B3) export CERES_BLOCK_B=block_2025_B3 CERES_CACHE_DIR=cache_B3 CERES_RESULTS_DIR=results_B3 ;;
  *) echo "KHOI phải là B2 hoặc B3"; exit 1 ;;
esac
export CERES_TEST_GRAPH=B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
D=$CERES_RESULTS_DIR
LANES="${LANES:-3}"
log() { echo "$(date '+%F %T') $*"; }
rm -f "$D/CL_DONE"
JOBS="$D/cl_jobs.txt"; : > "$JOBS"
for s in 42 43 44 45 46; do
  sf=""; [ "$s" = 42 ] || sf="_s$s"
  # scratch_B trước (lâu nhất)
  echo "cl_scratchB_r1$sf|--init reg_r1_wd$sf --method scratch_B --seed $s" >> "$JOBS"
done
for s in 42 43 44 45 46; do
  sf=""; [ "$s" = 42 ] || sf="_s$s"
  I="reg_r1_wd$sf"
  echo "cl_finetune_r1$sf|--init $I --method finetune --seed $s" >> "$JOBS"
  echo "cl_ewc_10_r1$sf|--init $I --method ewc --ewc-lambda 10 --seed $s" >> "$JOBS"
  echo "cl_ewc_10000_r1$sf|--init $I --method ewc --ewc-lambda 10000 --seed $s" >> "$JOBS"
  echo "cl_replay_r1$sf|--init $I --method replay --seed $s" >> "$JOBS"
  echo "cl_frac01_r1$sf|--init $I --method finetune --adapt-frac 0.01 --seed $s" >> "$JOBS"
  echo "cl_frac05_r1$sf|--init $I --method finetune --adapt-frac 0.05 --seed $s" >> "$JOBS"
  for b in gwnet lakha hifinet; do
    echo "cl_finetune_${b}_r1$sf|--init base_${b}_r1$sf --method finetune --seed $s" >> "$JOBS"
    echo "cl_frac05_${b}_r1$sf|--init base_${b}_r1$sf --method finetune --adapt-frac 0.05 --seed $s" >> "$JOBS"
  done
done
one() {
  n="${1%%|*}"; a="${1#*|}"
  if [ ! -f "$D/$n/pred_test.npz" ]; then
    $PY train_cl.py $a --name "$n" > "$D/$n.train.log" 2>&1 || { echo "$(date '+%F %T') LỖI huấn luyện $n"; return; }
    for part in val test; do
      $PY predict.py --name "$n" --part $part >> "$D/predict_cl.log" 2>&1 || { echo "$(date '+%F %T') LỖI dự đoán $n $part"; return; }
    done
  fi
  echo "$(date '+%F %T') xong $n"
}
export -f one; export D
log "CL: $(wc -l < "$JOBS") lượt, $LANES lane"
tr '\n' '\0' < "$JOBS" | xargs -0 -P "$LANES" -I{} bash -c 'one "$@"' _ {}
NAMES=$(cut -d'|' -f1 "$JOBS" | while read -r n; do [ -f "$D/$n/pred_test.npz" ] && echo "$n"; done | tr '\n' ' ')
log "CL: chấm $(echo $NAMES | wc -w) lượt"
$PY report.py --names $NAMES > "$D/report_cl.log" 2>&1 || log "lỗi report"
$PY event_eval.py --names $NAMES > "$D/event_cl.log" 2>&1 || log "lỗi event_eval"
log "CL: XONG"
touch "$D/CL_DONE"
