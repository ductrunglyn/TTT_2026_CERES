#!/usr/bin/env bash
# Chạy tuần tự một hàng đợi; mỗi dòng: tên<TAB>script<TAB>đối số. Với mỗi lượt: huấn luyện (bỏ qua nếu đã có
# best.json; thử lại một lần nếu lỗi, ví dụ hết bộ nhớ GPU vì việc khác), dự đoán val + test, chấm (report.py).
# Nhờ vậy kết quả có dần theo thứ tự ưu tiên của hàng đợi.
#   setsid nohup tools/run_queue.sh results/lanes/<hàng đợi>.txt > results/QUEUE_<tên>.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "$(date '+%F %T') $*"; }
while IFS=$'\t' read -r name script args; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue ;; esac
  mkdir -p "results/$name"
  # nếu một tiến trình khác (ví dụ của runner trước) còn đang chạy lượt này thì đợi nó xong
  while pgrep -f -- "--names? $name( |$)" > /dev/null; do sleep 30; done
  for try in 1 2; do
    [ -f "results/$name/best.json" ] && break
    log "train $name (lần $try)"
    OMP_NUM_THREADS=8 $PY "${script:-train.py}" --name "$name" $args > "results/$name/train.log" 2>&1 \
      || { log "lỗi train $name"; sleep 60; }
  done
  [ -f "results/$name/best.json" ] || { log "BỎ $name (huấn luyện không xong)"; continue; }
  for part in val test; do
    [ -f "results/$name/pred_$part.npz" ] || $PY predict.py --name "$name" --part $part >> results/predict.log 2>&1 \
      || log "lỗi predict $name $part"
  done
  [ -f "results/$name/report.json" ] || $PY report.py --names "$name" >> results/report_queue.log 2>&1 \
    || log "lỗi report $name"
  log "xong $name"
done < "$1"
log "HÀNG ĐỢI XONG"
