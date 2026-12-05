#!/bin/bash
# Pre-registered (b) replication, seed 7 (spec: sensitivity-probe.md, last section). Runs inside skyrl-lora on GPUs 0-3.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
R=$LORA_ROOT/runs; O=/home/dev_patel/lora_research/results/offline_diag; S=/home/dev_patel/lora_research/scripts
OUT=/home/dev_patel/lora_research/results/downstream; GATE=/home/dev_patel/lora_research/results/gates/superexperts3.npz
RUN=gate_se3_r768_a256_s7
log() { echo "[$(date '+%F %T')] r768se3s7: $*" >> $R/scheduler.log; }
log start
cd /home/dev_patel/lora_research/SkyRL
ALLOWED_GPUS=0,1,2,3 FIRST_SLOT=2 STAGGER_S=30 uv run --no-sync --extra megatron python -u $S/scheduler_pinned.py \
  $S/experiments_r768se3_s7.json >> $R/scheduler_r768se3s7.stdout 2>&1
log "training finished"
if [ ! -f $R/$RUN/DONE ]; then log "no DONE; stopping"; exit 1; fi
( export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
    TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
  CUDA_VISIBLE_DEVICES=0 /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u $S/lmeval_gated.py --run $RUN --step 30 \
    --gate $GATE --tasks mmlu --num_fewshot mmlu=5 --log_samples --batch_size 4 --devices cuda:0 \
    --out $OUT/r768a256se3online_s7.json > $OUT/r768a256se3online_s7.log 2>&1; log "mmlu rc=$?" ) &
( CUDA_VISIBLE_DEVICES=1,2 uv run --no-sync --extra megatron python -u $S/offline_lora_diag.py kl \
    --adapters $RUN:30 --gate $GATE --tag r768se3online_s7 --devices cuda:0,cuda:1 \
    > $O/kl_r768se3online_s7.log 2>&1; log "kl rc=$?" ) &
wait; log done
