#!/bin/bash
# Pre-registered (a) replication on seed 7 (spec: sensitivity-probe.md last section). Runs inside skyrl-lora.
# GPUs 4-7: train e3_shared_r768_a256_s7. Then GPU 4: MMLU unmasked, GPU 5: MMLU SE3-masked, GPUs 6,7: DAPO eval-only x2.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
R=$LORA_ROOT/runs; S=/home/dev_patel/lora_research/scripts
OUT=/home/dev_patel/lora_research/results/downstream; GATE=/home/dev_patel/lora_research/results/gates/superexperts3.npz
RUN=e3_shared_r768_a256_s7
log() { echo "[$(date '+%F %T')] r768s7: $*" >> $R/scheduler.log; }
lmeval() { # gpu name [gate args...]
  local g=$1 n=$2; shift 2
  ( export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
      TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
    CUDA_VISIBLE_DEVICES=$g /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u $S/lmeval_gated.py --run $RUN --step 30 \
      "$@" --tasks mmlu --num_fewshot mmlu=5 --log_samples --batch_size 4 --devices cuda:0 --out $OUT/$n.json \
      > $OUT/$n.log 2>&1; log "mmlu $n rc=$?" ); }
log start
cd /home/dev_patel/lora_research/SkyRL
ALLOWED_GPUS=4,5,6,7 FIRST_SLOT=6 STAGGER_S=30 uv run --no-sync --extra megatron python -u $S/scheduler_pinned.py \
  $S/experiments_r768_s7.json >> $R/scheduler_r768s7.stdout 2>&1
log "training finished"
if [ ! -f $R/$RUN/DONE ]; then log "no DONE; stopping"; exit 1; fi
lmeval 4 r768a256_s7 &
lmeval 5 r768a256se3post_s7 --gate $GATE &
( ALLOWED_GPUS=6,7 FIRST_SLOT=6 STAGGER_S=30 uv run --no-sync --extra megatron python -u $S/scheduler_pinned.py \
    $S/experiments_r768_s7_evalonly.json >> $R/scheduler_r768s7evalonly.stdout 2>&1; log "evalonly finished" ) &
wait; log done
