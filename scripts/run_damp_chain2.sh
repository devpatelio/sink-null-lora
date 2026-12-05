#!/bin/bash
# 2026-12-02: after run_damp_chain.sh, the same post-hoc per-expert gating on SHARED adapters (route-gated shared / hot-group probe).
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=2,3
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs
D="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/offline_lora_diag.py"
log() { echo "[$(date '+%F %T')] damp_chain2: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL
while pgrep -f run_damp_chain.sh >/dev/null; do sleep 30; done
$D damp --run e4_shared_r48_a90_s42 --step 30 --devices cuda:0,cuda:1 > $O/damp_shared_r48_a90.log 2>&1; log "damp shared r48 a90 rc=$?"
$D damp --run e3_shared_r768_a256_s42 --step 30 --devices cuda:0,cuda:1 > $O/damp_shared_r768_a256.log 2>&1; log "damp shared r768 a256 rc=$?"
