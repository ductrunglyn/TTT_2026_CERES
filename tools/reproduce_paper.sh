#!/usr/bin/env bash
# Reproduce every experiment of the CERES paper, in order, with the main configuration r1_wd.
# Each stage can be run on its own; finished training runs (results/<name>/best.json) and existing prediction files
# are skipped, so the script can be restarted after an interruption.
#
#   tools/reproduce_paper.sh                 # all stages
#   tools/reproduce_paper.sh grid r1 report  # selected stages
#   PY=/path/to/python tools/reproduce_paper.sh ...
#
# Stages: data grid single r1 tn2 predict report stream bench   (+ paper: analyses/figures, only if paper/ exists)
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
export PY PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=results/lanes
mkdir -p "$L"
log() { echo "$(date '+%F %T') $*"; }
STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(data grid single r1 tn2 predict report stream bench paper)
[ -d paper ] || STAGES=("${STAGES[@]/paper}")   # paper/ is not part of the public repository
want() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

predict_both() {   # predict val + test for the given runs (deep models with model.pt)
  local n part
  for n in "$@"; do
    [ -f "results/$n/model.pt" ] || { log "skip $n (no model.pt)"; continue; }
    for part in val test; do
      [ -f "results/$n/pred_$part.npz" ] || $PY predict.py --name "$n" --part $part >> results/predict.log 2>&1 \
        || log "predict failed: $n $part"
    done
  done
}

# ------------------------------------------------------------------ 0. raw CSV -> cache/ arrays (needs the dataset)
if want data; then
  if [ -f cache/A/x_net.npy ] && [ -f cache/B/x_net.npy ]; then log "data: cache/ exists, skipped"
  else log "data: building cache/"; $PY data/build_arrays.py || exit 1; fi
fi

# ------------------------------------------------------------------ 1. CERES regularisation grid (Table "Sensitivity")
if want grid; then
  log "grid: six CERES configurations"
  : > "$L/grid.txt"
  for r in r0_base r1_wd r2_drop r3_noise r4_small r5_all; do
    printf 'reg_%s\ttrain.py\t--model ceres --reg %s\n' $r $r >> "$L/grid.txt"
  done
  tools/run_lane.sh "$L/grid.txt"
fi

# ------------------------------------------------------------------ 2. single-task baselines (no regularisation grid)
if want single; then
  log "single: HGB, DeepHit, GDN, ActionFormer"
  printf 'base_hgb\tbaselines/hgb.py\t\nbase_deephit\tbaselines/deephit.py\t\nbase_gdn\tbaselines/gdn.py\t\nbase_actionformer\tbaselines/actionformer.py\t\n' > "$L/single.txt"
  tools/run_lane.sh "$L/single.txt"
  for b in hgb deephit gdn actionformer; do
    ls results/base_$b/pred_test.* >/dev/null 2>&1 || $PY baselines/$b.py --name base_$b --predict-test >> results/predict.log 2>&1 \
      || log "predict failed: base_$b"
  done
fi

# ------------------------------------------------------------------ 3. multi-task baselines, ablations, adaptation (_r1)
if want r1; then
  log "r1: baselines + ablations + adaptation with r1_wd"
  tools/run_r1.sh
fi

# ------------------------------------------------------------------ 4. capacity and routing-graph controls (TN2)
if want tn2; then
  log "tn2: equal-capacity and routing-graph controls"
  tools/run_tn2.sh
fi

# ------------------------------------------------------------------ 5. predictions of the grid on val + test
if want predict; then
  log "predict: regularisation grid"
  predict_both reg_r0_base reg_r1_wd reg_r2_drop reg_r3_noise reg_r4_small reg_r5_all
fi

# ------------------------------------------------------------------ 6. scoring + result tables
if want report; then
  log "report: scoring every run (decoder tuned on validation, test scored once)"
  $PY report.py > results/report_full.log 2>&1 || log "report failed"
  $PY summary.py --main reg_r1_wd --suffix _r1 --out SUMMARY_CERES_r1.md || log "summary failed"
  $PY tools/tn2_tables.py || log "tn2 tables failed"
fi

# ------------------------------------------------------------------ 7. streaming evaluation (TN5)
if want stream; then
  log "stream: causal alerts, alert delay, false alarms"
  $PY stream_eval.py > results/stream_eval.log 2>&1 || log "stream_eval failed"
fi

# ------------------------------------------------------------------ 8. cost table (parameters, time, latency)
if want bench; then
  log "bench: timing every model (run alone on the GPU)"
  $PY tools/benchmark.py reg_r1_wd reg_r4_small base_gwnet_r1 base_mtgnn_r1 base_stgcn_r1 base_timesnet_r1 \
      base_itransformer_r1 base_hgb base_mstcn_r1 base_gdn base_actionformer base_km base_deephit > results/BENCH.log 2>&1 \
    || log "benchmark failed"
  $PY summary.py --main reg_r1_wd --suffix _r1 --out SUMMARY_CERES_r1.md || log "summary failed"
fi

# ------------------------------------------------------------------ 9. data analyses, figures and LaTeX tables
if want paper; then
  log "paper: analyses (Section 3), figures and tables"
  for s in data_tables a1_propagation a2_effect a3_multihop a4_auc a5_misc a7_triggered a8_reach a10_tn1_children a6_model \
           gen_tables f01_example f04_propagation f05_signals f06_env_shift fr_results; do
    $PY paper/$s.py > "results/paper_$s.log" 2>&1 || log "paper script failed: $s (see results/paper_$s.log)"
  done
fi
log "done"
