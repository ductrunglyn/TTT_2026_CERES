#!/usr/bin/env bash
# Chạy toàn bộ thí nghiệm còn lại theo đúng quy trình: chọn mọi thứ trên val, chấm test MỘT lần ở cuối.
# Chạy tách khỏi phiên làm việc:  setsid nohup tools/run_all.sh > results/RUN_ALL.log 2>&1 &
# Lượt đã có best.json được bỏ qua ⇒ chạy lại script sau khi bị ngắt sẽ tiếp tục từ chỗ dừng.
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"   # đặt PY=/đường/dẫn/python để dùng môi trường khác
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=results/lanes
mkdir -p "$L"
log() { echo "$(date '+%F %T') $*"; }
rm -f results/ALL_DONE

# ---------------------------------------------------------------- HGB (CPU) chạy song song suốt bước A–B
(
  if [ ! -f results/base_hgb/best.json ]; then
    mkdir -p results/base_hgb
    OMP_NUM_THREADS=12 $PY baselines/hgb.py --name base_hgb > results/base_hgb/train.log 2>&1
  fi
) &
HGB=$!

# ---------------------------------------------------------------- A. lưới chống quá khớp còn thiếu
log "A: lưới chống quá khớp"
printf 'reg_r4_small\ttrain.py\t--model ceres --reg r4_small\n' > "$L/a1.txt"
printf 'reg_r5_all\ttrain.py\t--model ceres --reg r5_all\n' > "$L/a2.txt"
tools/run_lane.sh "$L/a1.txt" & P1=$!
tools/run_lane.sh "$L/a2.txt" & P2=$!
wait $P1 $P2
REG=$($PY - <<'EOF'
import glob, json
best = min((json.load(open(f))["val_loss"], f.split("/")[1]) for f in glob.glob("results/reg_*/best.json"))
print(best[1].removeprefix("reg_"))
EOF
)
CERES="reg_$REG"
log "A: chọn cấu hình chống quá khớp = $REG (CERES chính = $CERES)"
printf '{"ceres": "%s", "reg": "%s"}\n' "$CERES" "$REG" > results/CHOSEN.json

# ---------------------------------------------------------------- B. baseline + ablation + continual learning
log "B: baseline nhóm 1, MS-TCN, ActionFormer, ablation, continual learning"
{
  for m in gwnet mtgnn stgcn mstcn; do printf 'base_%s\ttrain.py\t--model %s --reg %s\n' $m $m "$REG"; done
} > "$L/b1.txt"
{
  for m in timesnet itransformer; do printf 'base_%s\ttrain_window.py\t--model %s --reg %s\n' $m $m "$REG"; done
  printf 'base_actionformer\tbaselines/actionformer.py\t\n'
} > "$L/b2.txt"
{
  printf 'abl_no_routing\ttrain.py\t--model ceres --reg %s --no-routing\n' "$REG"
  printf 'abl_no_env\ttrain.py\t--model ceres --reg %s --no-env\n' "$REG"
  printf 'abl_concat\ttrain.py\t--model ceres --reg %s --fusion concat\n' "$REG"
  printf 'abl_state_only\ttrain.py\t--model ceres --reg %s --lambda-surv 0\n' "$REG"
  printf 'abl_surv_only\ttrain.py\t--model ceres --reg %s --lambda-state 0\n' "$REG"
  printf 'cl_finetune\ttrain_cl.py\t--init %s --method finetune\n' "$CERES"
  for lam in 10 100 1000 10000; do printf 'cl_ewc_%s\ttrain_cl.py\t--init %s --method ewc --ewc-lambda %s\n' $lam "$CERES" $lam; done
  printf 'cl_replay\ttrain_cl.py\t--init %s --method replay\n' "$CERES"
} > "$L/b3.txt"
tools/run_lane.sh "$L/b1.txt" & P1=$!
tools/run_lane.sh "$L/b2.txt" & P2=$!
tools/run_lane.sh "$L/b3.txt" & P3=$!
wait $P1 $P2 $P3 $HGB
log "B: xong"

# ---------------------------------------------------------------- C. chọn λ của EWC trên val (dẻo + ổn định)
$PY - <<'EOF'
import glob, json
c = json.load(open("results/CHOSEN.json"))
runs = [(json.load(open(f))["select_score"], f.split("/")[1]) for f in glob.glob("results/cl_ewc_*/best.json")]
if runs:
    c["ewc"] = min(runs)[1]
    c["ewc_lambda"] = c["ewc"].removeprefix("cl_ewc_")
json.dump(c, open("results/CHOSEN.json", "w"))
print("CHOSEN", c)
EOF

# ---------------------------------------------------------------- D. dự đoán val + chỉnh bộ giải mã đợt (chỉ val)
log "D: dự đoán val"
DEEP=$(ls -d results/reg_* results/base_gwnet results/base_mtgnn results/base_stgcn results/base_mstcn \
       results/base_timesnet results/base_itransformer results/abl_* results/cl_* 2>/dev/null | xargs -n1 basename)
for n in $DEEP; do
  [ -f "results/$n/model.pt" ] || { log "D: thiếu model.pt $n"; continue; }
  [ -f "results/$n/pred_val.npz" ] || $PY predict.py --name "$n" --part val >> results/predict.log 2>&1 || log "D: lỗi $n"
done
$PY report.py --val-only > results/report_val.log 2>&1
log "D: xong"

# ---------------------------------------------------------------- E. test — MỘT lần, sau khi mọi lựa chọn đã chốt
log "E: dự đoán test"
CERES=$($PY -c "import json;print(json.load(open('results/CHOSEN.json'))['ceres'])")
TEST_DEEP="$CERES base_gwnet base_mtgnn base_stgcn base_mstcn base_timesnet base_itransformer \
           $(ls -d results/abl_* results/cl_* 2>/dev/null | xargs -n1 basename)"
for n in $TEST_DEEP; do
  [ -f "results/$n/model.pt" ] || continue
  [ -f "results/$n/pred_test.npz" ] || $PY predict.py --name "$n" --part test >> results/predict.log 2>&1 || log "E: lỗi $n"
done
for b in hgb deephit gdn actionformer; do
  if [ -f "results/base_$b/best.json" ] && ! ls results/base_$b/pred_test.* >/dev/null 2>&1; then
    $PY baselines/$b.py --name base_$b --predict-test >> results/predict.log 2>&1 || log "E: lỗi base_$b"
  fi
done
log "E: chấm test"
$PY report.py > results/report_test.log 2>&1
$PY summary.py > /dev/null 2>&1 || log "E: lỗi summary"
log "TẤT CẢ XONG"
touch results/ALL_DONE
