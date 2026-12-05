#!/bin/bash
# Post-sweep offline diagnostics (2026-12-01). Waits for the shared-rank sweep scheduler to exit and for all GPUs to be
# empty, then runs 4 lanes of 2 GPUs each (HF model split over 2 GPUs):
#   lane 0 (GPU 0,1): verify merge (NLL + greedy acc, 64 prompts) for shared r48 a90 and per-expert r6; then D1 at base (step 0)
#   lane 1 (GPU 2,3): KL/NLL, adapter set A
#   lane 2 (GPU 4,5): KL/NLL, adapter set B
#   lane 3 (GPU 6,7): D1 for e4_shared_r48_a32_s42 and e4_perexp_r48_a32_s42 at step 10
# Usage (inside the container): nohup scripts/run_offline_diag.sh <sweep scheduler pid> &
source /home/dev_patel/lora_research/env.sh
export HF_HUB_OFFLINE=1
R=$LORA_ROOT/runs; O=/home/dev_patel/lora_research/results/offline_diag; mkdir -p $O
D="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/offline_lora_diag.py"
log() { echo "[$(date '+%F %T')] offline_diag: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL

alive() { [ -d /proc/$1 ] && ! grep -q '^State:.*Z' /proc/$1/status 2>/dev/null; }
while alive "$1"; do sleep 60; done
busy() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{b=1} END{exit !b}'; }
while busy; do sleep 30; done
log "start (sweep scheduler $1 exited, GPUs empty)"

A="e4_shared_r48_a90_s42:30 e2_perexp_r48n_a32_s42:30 e3_shared_r768_a256_s42:30 e3_outer_r16_a52_s42:30 cliff_shared_r1_a13_s42:30 cliff_shared_r16_a52_s42:30 e4_perexp_r48_a32_s42:30"
B="e4_shared_r48_a32_s42:30 e3_shared_r768_a362_s42:30 e2_shared_r768_a32_s42:30 cliff_shared_r4_a26_s42:30 cliff_shared_r8_a37_s42:30 e4_shared_r48_a32_s7:30 e4_perexp_r48_a32_s7:30"
DEV="--devices cuda:0,cuda:1"

( export CUDA_VISIBLE_DEVICES=0,1
  $D verify --run e4_shared_r48_a90_s42 --step 30 --n_nll 64 --n_gen 64 $DEV > $O/verify_shared_r48_a90.log 2>&1
  $D verify --run e2_perexp_r48n_a32_s42 --step 30 --n_nll 64 --n_gen 64 $DEV > $O/verify_perexp_r6.log 2>&1
  $D d1 --run e4_shared_r48_a32_s42 --step 0 --grad_ckpt $DEV > $O/d1_base_step0.log 2>&1
  log "lane0 done" ) &
( export CUDA_VISIBLE_DEVICES=2,3
  $D kl --adapters $A --tag setA $DEV > $O/kl_setA.log 2>&1; log "lane1 (KL set A) done rc=$?" ) &
sleep 120
( export CUDA_VISIBLE_DEVICES=4,5
  $D kl --adapters $B --tag setB $DEV > $O/kl_setB.log 2>&1; log "lane2 (KL set B) done rc=$?" ) &
( export CUDA_VISIBLE_DEVICES=6,7
  $D d1 --run e4_shared_r48_a32_s42 --step 10 --grad_ckpt $DEV > $O/d1_shared_r48_a32_s10.log 2>&1
  $D d1 --run e4_perexp_r48_a32_s42 --step 10 --grad_ckpt $DEV > $O/d1_perexp_r48_a32_s10.log 2>&1
  log "lane3 (D1) done" ) &
wait
log "all lanes finished"
