#!/usr/bin/env bash
# Kiểm chứng giả thuyết "nhớ nút hay bị nhiễu" (KET_QUA_B2_B3.md mục 4.2): CERES bỏ support thích nghi
# softmax(ReLU(E1E2)) — thành phần DUY NHẤT gắn với chỉ số nút — giữ nguyên mọi thứ khác (r1_wd, 5 seed 42–46).
#   1. huấn luyện trên khối A (train.py --no-adaptive), giữ epoch có val loss nhỏ nhất (như CERES chính)
#   2. chưa thích nghi: dự đoán val + test khối B (results/), test B2 (results_B2moi/), test B3 (results_B3/)
#   3. thích nghi: tinh chỉnh 20 % đầu khối B, B2, B3 (train_cl.py, cùng công thức như mọi mô hình)
#   4. chấm (report.py, event_eval.py) từng khối
#   setsid nohup tools/b2/run_no_adaptive.sh > results/RUN_NO_ADAPTIVE.log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
export PY="${PY:-$HOME/miniconda3/envs/MTL/bin/python}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
BASE=abl_no_adaptive_r1
log() { echo "$(date '+%F %T') $*"; }
name() { [ "$1" = 42 ] && echo "$2" || echo "$2_s$1"; }
rm -f results/NO_ADAPTIVE_DONE

# ---- 1. huấn luyện (3 lượt song song, mỗi lượt vài phút)
log "1. huấn luyện"
for s in 42 43 44 45 46; do
  n=$(name $s $BASE)
  if [ ! -f "results/$n/model.pt" ]; then
    $PY train.py --model ceres --reg r1_wd --no-adaptive --seed $s --name "$n" > "results/$n.train.log" 2>&1 &
  fi
  [ $s = 44 ] && wait
done
wait
for s in 42 43 44 45 46; do n=$(name $s $BASE); [ -f "results/$n/model.pt" ] || log "LỖI huấn luyện $n"; done

# ---- 2. chưa thích nghi
log "2. dự đoán khối B (val + test)"
ZS=""
for s in 42 43 44 45 46; do
  n=$(name $s $BASE); ZS="$ZS $n"
  for part in val test; do
    [ -f "results/$n/pred_$part.npz" ] || $PY predict.py --name "$n" --part $part >> results/predict_noadp.log 2>&1 || log "LỖI $n $part"
  done
done
for K in B2 B3; do
  case $K in
    B2) BLK=block_2025_B2; C=cache_B2moi; R=results_B2moi ;;
    B3) BLK=block_2025_B3; C=cache_B3; R=results_B3 ;;
  esac
  log "2. dự đoán test $K"
  for n in $ZS; do
    mkdir -p "$R/$n"
    for f in config.json model.pt pred_val.npz best.json; do
      [ -e "results/$n/$f" ] && ln -sfn "../../results/$n/$f" "$R/$n/$f"
    done
    [ -f "$R/$n/pred_test.npz" ] || CERES_BLOCK_B=$BLK CERES_CACHE_DIR=$C CERES_RESULTS_DIR=$R CERES_TEST_GRAPH=B \
      $PY predict.py --name "$n" --part test >> "$R/predict_noadp.log" 2>&1 || log "LỖI $K $n"
  done
done

# ---- 3. thích nghi: tinh chỉnh 20 % (3 khối × 5 seed, 3 lượt song song)
log "3. tinh chỉnh 20 %"
one() {
  K=$1 s=$2
  case $K in
    B)  unset CERES_BLOCK_B CERES_CACHE_DIR CERES_RESULTS_DIR CERES_TEST_GRAPH; R=results ;;
    B2) export CERES_BLOCK_B=block_2025_B2 CERES_CACHE_DIR=cache_B2moi CERES_RESULTS_DIR=results_B2moi CERES_TEST_GRAPH=B; R=results_B2moi ;;
    B3) export CERES_BLOCK_B=block_2025_B3 CERES_CACHE_DIR=cache_B3 CERES_RESULTS_DIR=results_B3 CERES_TEST_GRAPH=B; R=results_B3 ;;
  esac
  sf=""; [ "$s" = 42 ] || sf="_s$s"
  n="cl_finetune_noadp_r1$sf"
  if [ ! -f "$R/$n/pred_test.npz" ]; then
    $PY train_cl.py --init "abl_no_adaptive_r1$sf" --method finetune --seed $s --name "$n" > "$R/$n.train.log" 2>&1 \
      || { echo "$(date '+%F %T') LỖI huấn luyện $K $n"; return; }
    for part in val test; do
      $PY predict.py --name "$n" --part $part >> "$R/predict_noadp.log" 2>&1 || { echo "$(date '+%F %T') LỖI $K $n $part"; return; }
    done
  fi
  echo "$(date '+%F %T') xong $K $n"
}
export -f one
for K in B B2 B3; do for s in 42 43 44 45 46; do echo "$K $s"; done; done | xargs -P 3 -L 1 bash -c 'one "$@"' _

# ---- 4. chấm
CL=""; for s in 42 43 44 45 46; do CL="$CL $(name $s cl_finetune_noadp_r1)"; done
log "4. chấm khối B (event_eval ghi đè results/EVENTS.md của bài → sao lưu rồi khôi phục)"
cp -p results/EVENTS.md results/EVENTS.md.bak_noadp
$PY report.py --names $ZS $CL > results/report_noadp.log 2>&1 || log "lỗi report B"
$PY event_eval.py --names $ZS $CL > results/event_noadp.log 2>&1 || log "lỗi event B"
mv -f results/EVENTS.md.bak_noadp results/EVENTS.md
for K in B2 B3; do
  case $K in
    B2) E="CERES_BLOCK_B=block_2025_B2 CERES_CACHE_DIR=cache_B2moi CERES_RESULTS_DIR=results_B2moi"; R=results_B2moi ;;
    B3) E="CERES_BLOCK_B=block_2025_B3 CERES_CACHE_DIR=cache_B3 CERES_RESULTS_DIR=results_B3"; R=results_B3 ;;
  esac
  log "4. chấm $K"
  env $E $PY report.py --names $ZS $CL > "$R/report_noadp.log" 2>&1 || log "lỗi report $K"
  env $E $PY event_eval.py --names $ZS $CL > "$R/event_noadp.log" 2>&1 || log "lỗi event $K"
done
log "XONG"
touch results/NO_ADAPTIVE_DONE
