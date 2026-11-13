#!/usr/bin/env bash
# TN2 (phản biện Ý 2): đối chứng cùng số tham số và thay đồ thị định tuyến — cùng công thức r1_wd như CERES chính.
#   setsid nohup tools/run_tn2.sh > results/RUN_TN2.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"   # đặt PY=/đường/dẫn/python để dùng môi trường khác
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=results/lanes
log() { echo "$(date '+%F %T') $*"; }
W() { echo "residual_channels=$1 dilation_channels=$1 skip_channels=$2 end_channels=$2"; }
rm -f results/TN2_DONE
{
  printf 'tn2_gwnet_l\ttrain.py\t--model gwnet --reg r1_wd --arch %s\n' "$(W 73 292)"
  printf 'tn2_gwnet_s\ttrain.py\t--model gwnet --reg r1_wd --arch %s\n' "$(W 37 148)"
  printf 'tn2_ceres_s\ttrain.py\t--model ceres --reg r1_wd --arch %s\n' "$(W 32 128)"
} > "$L/tn2_a.txt"
{
  printf 'tn2_static\ttrain.py\t--model ceres --reg r1_wd --routing-mode static\n'
  printf 'tn2_undirected\ttrain.py\t--model ceres --reg r1_wd --routing-mode undirected\n'
} > "$L/tn2_b.txt"
{
  printf 'tn2_unweighted\ttrain.py\t--model ceres --reg r1_wd --routing-mode unweighted\n'
  printf 'tn2_norouting_wide\ttrain.py\t--model ceres --reg r1_wd --no-routing --arch %s\n' "$(W 72 288)"
} > "$L/tn2_c.txt"
log "TN2: huấn luyện"
# một luồng: GPU dùng chung với việc khác của người dùng (chạy song song 3 luồng đã hết bộ nhớ cuBLAS)
cat "$L/tn2_a.txt" "$L/tn2_b.txt" "$L/tn2_c.txt" > "$L/tn2_all.txt"
tools/run_lane.sh "$L/tn2_all.txt"
log "TN2: dự đoán val + test"
RUNS=$(ls -d results/tn2_* 2>/dev/null | xargs -n1 basename)
for n in $RUNS; do
  [ -f "results/$n/model.pt" ] || { log "TN2: thiếu model.pt $n"; continue; }
  for part in val test; do
    [ -f "results/$n/pred_$part.npz" ] || $PY predict.py --name "$n" --part $part >> results/predict.log 2>&1 || log "TN2: lỗi $n $part"
  done
done
log "TN2: chấm"
$PY report.py --names $RUNS > results/report_tn2.log 2>&1 || log "TN2: lỗi report"
log "TN2: XONG"
touch results/TN2_DONE
