#!/usr/bin/env bash
# Chạy lại mọi lượt phụ thuộc cấu hình CERES chính với r1_wd (hậu tố _r1): ablation, continual learning,
# baseline học sâu (nhận phần huấn luyện của r1_wd = weight decay 0,01). Rồi dự đoán val + test và chấm.
#   setsid nohup tools/run_r1.sh > results/RUN_R1.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"   # đặt PY=/đường/dẫn/python để dùng môi trường khác
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=results/lanes
REG=r1_wd
MAIN=reg_r1_wd
S=_r1
log() { echo "$(date '+%F %T') $*"; }
rm -f results/R1_DONE

{
  for m in gwnet mtgnn stgcn mstcn; do printf 'base_%s%s\ttrain.py\t--model %s --reg %s\n' $m $S $m $REG; done
} > "$L/r1_b1.txt"
{
  for m in timesnet itransformer; do printf 'base_%s%s\ttrain_window.py\t--model %s --reg %s\n' $m $S $m $REG; done
} > "$L/r1_b2.txt"
{
  printf 'abl_no_routing%s\ttrain.py\t--model ceres --reg %s --no-routing\n' $S $REG
  printf 'abl_no_env%s\ttrain.py\t--model ceres --reg %s --no-env\n' $S $REG
  printf 'abl_concat%s\ttrain.py\t--model ceres --reg %s --fusion concat\n' $S $REG
  printf 'abl_state_only%s\ttrain.py\t--model ceres --reg %s --lambda-surv 0\n' $S $REG
  printf 'abl_surv_only%s\ttrain.py\t--model ceres --reg %s --lambda-state 0\n' $S $REG
  printf 'cl_finetune%s\ttrain_cl.py\t--init %s --method finetune\n' $S $MAIN
  for lam in 10 100 1000 10000; do printf 'cl_ewc_%s%s\ttrain_cl.py\t--init %s --method ewc --ewc-lambda %s\n' $lam $S $MAIN $lam; done
  printf 'cl_replay%s\ttrain_cl.py\t--init %s --method replay\n' $S $MAIN
} > "$L/r1_b3.txt"
log "R1: huấn luyện"
tools/run_lane.sh "$L/r1_b1.txt" & P1=$!
tools/run_lane.sh "$L/r1_b2.txt" & P2=$!
tools/run_lane.sh "$L/r1_b3.txt" & P3=$!
wait $P1 $P2 $P3

log "R1: dự đoán val + test"
$PY tools/zeroshot_adapt_val.py --name $MAIN >> results/predict.log 2>&1 || log "R1: lỗi zero-shot"
RUNS=$(ls -d results/*$S 2>/dev/null | xargs -n1 basename)
for n in $RUNS; do
  [ -f "results/$n/model.pt" ] || { log "R1: thiếu model.pt $n"; continue; }
  for part in val test; do
    [ -f "results/$n/pred_$part.npz" ] || $PY predict.py --name "$n" --part $part >> results/predict.log 2>&1 || log "R1: lỗi $n $part"
  done
done
log "R1: chấm"
$PY report.py --names $RUNS > results/report_r1.log 2>&1 || log "R1: lỗi report"
log "R1: XONG"
touch results/R1_DONE
