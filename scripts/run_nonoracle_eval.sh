#!/bin/bash
# KL (wiki/code/in-domain, kl_setA data) for each non-oracle-queue run as soon as it is DONE, on GPUs the queue no longer needs.
# Runs after the scheduler exits (GPUs 0-7 free): 4 lanes x 2 GPUs.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs; MASK=$1
G=/home/dev_patel/lora_research/results/gates/nonoracle_${MASK}_wikix2.npz
D="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/offline_lora_diag.py"
log() { echo "[$(date '+%F %T')] nonoracle_eval: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL
log "queued behind nonoracle scheduler"
while pgrep -f "scheduler_pinned.py .*experiments_nonoracle" > /dev/null; do sleep 60; done
log start
lane() { local gpus=$1; shift; for run in "$@"; do
  if [[ $run == e2_perexp* ]]; then gate=""; elif [[ $run == gate_rand* ]]; then gate="--gate ${G/${MASK}_wikix2/rand_wikix2}"; else gate="--gate $G"; fi
  CUDA_VISIBLE_DEVICES=$gpus $D kl --adapters $run:30 $gate --tag nonoracle_$run --devices cuda:0,cuda:1 > $O/kl_nonoracle_$run.log 2>&1; log "kl $run rc=$?"
done; }
lane 0,1 gate_${MASK}x2_r48_a125_s42 e2_perexp_r48n_a32_s7 &
lane 2,3 gate_${MASK}x2_r48_a125_s7 gate_randx2_r48_a125_s7 &
lane 4,5 gate_${MASK}x2_r48_a90_s42 gate_randx2_r48_a125_s42 &
lane 6,7 gate_${MASK}x2_r48_a90_s7 &
wait
log done
