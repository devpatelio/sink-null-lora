#!/bin/bash
# Pre-registered r768 recovery (a) and prevention (b) tests (spec: sensitivity-probe.md, "r768 MMLU recovery" section).
# Runs inside skyrl-lora. GPUs 0-3: (b) training, then KL (0,1) and MMLU (2). GPUs 4,5: (a) masked MMLU for a256 / a362.
# GPUs 6,7: (a) DAPO eval-only, ungated vs SE3, for both checkpoints.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
R=$LORA_ROOT/runs; O=/home/dev_patel/lora_research/results/offline_diag; S=/home/dev_patel/lora_research/scripts
OUT=/home/dev_patel/lora_research/results/downstream; GATE=/home/dev_patel/lora_research/results/gates/superexperts3.npz
log() { echo "[$(date '+%F %T')] r768test: $*" >> $R/scheduler.log; }
lmeval() { # gpu run name
  ( export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
      TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
    CUDA_VISIBLE_DEVICES=$1 /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u $S/lmeval_gated.py --run $2 --step 30 \
      --gate $GATE --tasks mmlu --num_fewshot mmlu=5 --log_samples --batch_size 4 --devices cuda:0 --out $OUT/$3.json \
      > $OUT/$3.log 2>&1; log "mmlu $3 rc=$?" ); }
log start
cd /home/dev_patel/lora_research/SkyRL
lmeval 4 e3_shared_r768_a256_s42 r768a256se3post_s42 &
lmeval 5 e3_shared_r768_a362_s42 r768a362se3post_s42 &
( ALLOWED_GPUS=6,7 FIRST_SLOT=5 STAGGER_S=30 uv run --no-sync --extra megatron python -u $S/scheduler_pinned.py \
    $S/experiments_r768_evalonly.json >> $R/scheduler_r768evalonly.stdout 2>&1; log "evalonly finished" ) &
( ALLOWED_GPUS=0,1,2,3 FIRST_SLOT=2 STAGGER_S=30 uv run --no-sync --extra megatron python -u $S/scheduler_pinned.py \
    $S/experiments_r768se3.json >> $R/scheduler_r768se3.stdout 2>&1; log "(b) training finished"
  if [ -f $R/gate_se3_r768_a256_s42/DONE ]; then
    ( CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync --extra megatron python -u $S/offline_lora_diag.py kl \
        --adapters gate_se3_r768_a256_s42:30 --gate $GATE --tag r768se3online --devices cuda:0,cuda:1 \
        > $O/kl_r768se3online.log 2>&1; log "(b) kl rc=$?" ) &
    lmeval 2 gate_se3_r768_a256_s42 r768a256se3online_s42 &
    wait
  else log "(b) no DONE; skipping KL/MMLU"; fi ) &
wait; log done
