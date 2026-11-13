#!/usr/bin/env bash
# Chạy tuần tự một danh sách lượt huấn luyện. Mỗi dòng: tên<TAB>script<TAB>đối số (script mặc định train.py).
# Lượt đã có results/<tên>/best.json thì bỏ qua. Log: results/<tên>/train.log
# Dùng: tools/run_lane.sh <tệp danh sách>
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"   # đặt PY=/đường/dẫn/python để dùng môi trường khác
while IFS=$'\t' read -r name script args; do
  [ -z "$name" ] && continue
  if [ -f "results/$name/best.json" ]; then echo "bỏ qua $name (đã xong)"; continue; fi
  mkdir -p "results/$name"
  echo "$(date '+%F %T') bắt đầu $name"
  OMP_NUM_THREADS=8 $PY ${script:-train.py} --name "$name" $args > "results/$name/train.log" 2>&1
  echo "$(date '+%F %T') xong $name (mã $?)"
done < "$1"
