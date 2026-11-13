#!/usr/bin/env bash
# Build the archives that are published on Google Drive next to this repository.
#
#   tools/pack_release.sh [OUT_DIR] [cache] [results] [predictions]     (default: release/ cache results)
#
#   CERES_cache.tar.gz        cache/A, cache/B: preprocessed arrays (+ node coordinates) built by data/build_arrays.py
#   CERES_results.tar.gz      results/<run>/ of every run reported in the paper: weights (model.pt / model.pkl),
#                             config.json, best.json, history.json, report*.json, efficiency.json, train.log
#                             + results/SUMMARY_CERES_r1.md, TN2.md, STREAM_T5.{md,json}
#                             + pred_val.* of HGB, DeepHit, GDN, ActionFormer (needed to score them without retraining)
#   CERES_predictions.tar.gz  results/<run>/pred_{val,test}.* of the same runs (about 3.8 GB before compression)
# A SHA256SUMS.txt is written next to the archives.
set -eu
cd "$(dirname "$0")/.." || exit 1
OUT="${1:-release}"; shift || true
WHAT=("$@"); [ ${#WHAT[@]} -eq 0 ] && WHAT=(cache results)
mkdir -p "$OUT"
GZ="gzip"; command -v pigz >/dev/null && GZ="pigz"

RUNS=(reg_r0_base reg_r1_wd reg_r2_drop reg_r3_noise reg_r4_small reg_r5_all
      base_gwnet_r1 base_mtgnn_r1 base_stgcn_r1 base_mstcn_r1 base_timesnet_r1 base_itransformer_r1
      base_hgb base_deephit base_gdn base_actionformer base_km
      abl_no_routing_r1 abl_no_env_r1 abl_concat_r1 abl_state_only_r1 abl_surv_only_r1
      cl_finetune_r1 cl_ewc_10_r1 cl_ewc_100_r1 cl_ewc_1000_r1 cl_ewc_10000_r1 cl_replay_r1
      tn2_gwnet_l tn2_gwnet_s tn2_ceres_s tn2_static tn2_undirected tn2_unweighted tn2_norouting_wide)

for w in "${WHAT[@]}"; do
  case $w in
    cache)
      echo "packing cache/ ..."
      tar -I "$GZ" -cf "$OUT/CERES_cache.tar.gz" cache/A cache/B ;;
    results)
      echo "packing results (weights + reports) ..."
      LIST=$(mktemp)
      for r in "${RUNS[@]}"; do
        [ -d "results/$r" ] || { echo "missing results/$r" >&2; exit 1; }
        find "results/$r" -maxdepth 1 -type f ! -name 'pred_*' >> "$LIST"
      done
      ls results/SUMMARY_CERES_r1.md results/TN2.md results/STREAM_T5.md results/STREAM_T5.json >> "$LIST"
      # validation predictions of the task-specific baselines are written during training only: ship them (~23 MB)
      ls results/base_{hgb,deephit,gdn,actionformer}/pred_val.* >> "$LIST"
      tar -I "$GZ" -cf "$OUT/CERES_results.tar.gz" -T "$LIST"; rm -f "$LIST" ;;
    predictions)
      echo "packing predictions ..."
      LIST=$(mktemp)
      for r in "${RUNS[@]}"; do find "results/$r" -maxdepth 1 -type f -name 'pred_*' >> "$LIST"; done
      tar -I "$GZ" -cf "$OUT/CERES_predictions.tar.gz" -T "$LIST"; rm -f "$LIST" ;;
    *) echo "unknown archive: $w" >&2; exit 1 ;;
  esac
done
(cd "$OUT" && sha256sum CERES_*.tar.gz > SHA256SUMS.txt && cat SHA256SUMS.txt && ls -la CERES_*.tar.gz)
