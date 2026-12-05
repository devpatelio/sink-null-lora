#!/bin/bash
# 2026-12-02: cold-expert damping kill-test + fixed-text routing-shift check (GPUs 2,3).
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=2,3
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs
D="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/offline_lora_diag.py"
log() { echo "[$(date '+%F %T')] damp_chain: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL
log start
$D damp --run e2_perexp_r48n_a32_s42 --step 30 --devices cuda:0,cuda:1 > $O/damp_perexp_r6.log 2>&1; log "damp r6 rc=$?"
$D routeshift --adapters e2_perexp_r48n_a32_s42:30 e4_shared_r48_a90_s42:30 e3_shared_r768_a256_s42:30 --devices cuda:0,cuda:1 > $O/routeshift.log 2>&1; log "routeshift rc=$?"
$D damp --run e4_perexp_r48_a32_s42 --step 30 --devices cuda:0,cuda:1 > $O/damp_perexp_r48.log 2>&1; log "damp r48 rc=$?"
