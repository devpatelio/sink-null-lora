#!/bin/bash
# Pre-registered super-experts-only online gate (spec: sensitivity-probe.md, last section). Runs inside skyrl-lora.
# Round 2 of the downstream lm-eval was deferred (user call, 2026-12-03 ~10:05 UTC). Each seed starts as soon as its own
# 4 GPUs are empty: s42 on GPUs 1-4 (end of round-1 lm-eval), s7 on GPUs 0,5,6,7 (GPU 0 runs the r768 a362 lm-eval
# first). Then KL (wiki/code/in-domain) with the SE3 gate. The container cannot see host PIDs, so readiness = GPU memory.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
R=$LORA_ROOT/runs; O=/home/dev_patel/lora_research/results/offline_diag; S=/home/dev_patel/lora_research/scripts
GATE=/home/dev_patel/lora_research/results/gates/superexperts3.npz
log() { echo "[$(date '+%F %T')] se3: $*" >> $R/scheduler.log; }
gpus_empty() { local busy; busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
  | awk -F', ' -v want=",$1," 'index(want, ","$1",") && $2>2000' | wc -l); [ "$busy" = 0 ]; }
seed_job() { local seed=$1 gpus=$2 slot=$3
  until gpus_empty $gpus; do sleep 60; done; sleep 30
  log "launch s$seed on GPUs $gpus"
  ALLOWED_GPUS=$gpus FIRST_SLOT=$slot STAGGER_S=30 uv run --no-sync --extra megatron python -u $S/scheduler_pinned.py \
    $S/experiments_se3_s$seed.json >> $R/scheduler_se3_s$seed.stdout 2>&1
  log "s$seed training finished"
  if [ -f $R/gate_se3_r48_a90_s$seed/DONE ]; then local kg=${gpus%,*,*}   # first two of the 4 GPUs
    CUDA_VISIBLE_DEVICES=$kg uv run --no-sync --extra megatron python -u $S/offline_lora_diag.py kl \
      --adapters gate_se3_r48_a90_s$seed:30 --gate $GATE --tag se3_gate_se3_r48_a90_s$seed --devices cuda:0,cuda:1 \
      > $O/kl_se3online_s$seed.log 2>&1; log "kl s$seed rc=$?"
  else log "skip kl s$seed (no DONE)"; fi; }
log "queued per-seed (s42: GPUs 1-4, s7: GPUs 0,5,6,7)"
cd /home/dev_patel/lora_research/SkyRL
seed_job 42 1,2,3,4 2 &
sleep 120
seed_job 7 0,5,6,7 5 &
wait
log done
