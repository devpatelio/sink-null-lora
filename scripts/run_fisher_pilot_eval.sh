#!/bin/bash
# 2026-12-02 online Fisher-excluded gate pilot: offline eval once the pilot scheduler exits.
# KL (wiki/code, same data as kl_setA / Gate 1, with the gate) on GPUs 0,1 || teacher-forced verify (logprob gap) on GPUs 2,3.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1
unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs; G=/home/dev_patel/lora_research/results/gates/posthoc_costx2_e4shared_s42_s30.npz
D="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/offline_lora_diag.py"
log() { echo "[$(date '+%F %T')] fisher_pilot_eval: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL
log "queued behind fisher pilot"
while pgrep -f "scheduler_pinned.py .*experiments_fisher_pilot" > /dev/null; do sleep 60; done
log start
( CUDA_VISIBLE_DEVICES=0,1,2,3 $D kl --adapters gate_costx2_r48_a90_s42:30 gate_costx2_r48_a90_s7:30 --gate $G --tag fisher_pilot --devices cuda:0,cuda:1 > $O/kl_fisher_pilot.log 2>&1; log "kl rc=$?" ) &
( for s in 42 7; do CUDA_VISIBLE_DEVICES=0,1,2,3 $D verify --run gate_costx2_r48_a90_s$s --step 30 --n_gen 0 --gate $G --devices cuda:2,cuda:3 > $O/verify_gate_costx2_r48_a90_s$s.log 2>&1; log "verify s$s rc=$?"; done ) &
wait
log done
