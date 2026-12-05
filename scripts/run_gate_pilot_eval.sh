#!/bin/bash
# 2026-12-02 Gate-1 pilot offline eval: waits for the pilot scheduler, then KL (gated) + teacher-forced NLL verify at step 30.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1,2,3
unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs; G=/home/dev_patel/lora_research/results/gates
D="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/offline_lora_diag.py"
log() { echo "[$(date '+%F %T')] gate_pilot_eval: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL
while pgrep -f "scheduler_pinned.py .*experiments_gate_pilot" > /dev/null; do sleep 60; done
log start
# Task 4 Step 4 (folded in so GPUs stay on training): gated offline KL on the smoke step-5 adapter vs ungated e4 step 5.
$D kl --adapters gate_smoke_top64_r48_a90:5 --gate $G/top64_e4shared_s42_st1-5.npz --tag gate_smoke --devices cuda:0,cuda:1 > $O/kl_gate_smoke.log 2>&1; log "kl smoke rc=$?"
$D kl --adapters e4_shared_r48_a90_s42:5 --tag gate_smoke --devices cuda:0,cuda:1 > $O/kl_gate_smoke_ungated.log 2>&1; log "kl smoke-ungated rc=$?"
$D kl --adapters gate_top64_r48_a90_s42:30 gate_top64_r48_a125_s42:30 --gate $G/top64_e4shared_s42_st1-5.npz --tag gate_pilot --devices cuda:0,cuda:1 > $O/kl_gate_pilot_top64.log 2>&1; log "kl top64 rc=$?"
$D kl --adapters gate_minu_r48_a90_s42:30 --gate $G/minu_e4shared_s42_st1-5.npz --tag gate_pilot --devices cuda:0,cuda:1 > $O/kl_gate_pilot_minu.log 2>&1; log "kl minu rc=$?"
$D kl --adapters e4_shared_r48_a90_s7:30 --tag gate_pilot --devices cuda:0,cuda:1 > $O/kl_gate_pilot_u90s7.log 2>&1; log "kl u90 s7 rc=$?"
for x in "gate_top64_r48_a90_s42 top64" "gate_top64_r48_a125_s42 top64" "gate_minu_r48_a90_s42 minu"; do
  set -- $x; $D verify --run $1 --step 30 --n_gen 0 --gate $G/$2_e4shared_s42_st1-5.npz --devices cuda:0,cuda:1 > $O/verify_$1.log 2>&1; log "verify $1 rc=$?"
done
$D verify --run e4_shared_r48_a90_s7 --step 30 --n_gen 0 --devices cuda:0,cuda:1 > $O/verify_e4_shared_r48_a90_s7.log 2>&1; log "verify u90 s7 rc=$?"
log done
