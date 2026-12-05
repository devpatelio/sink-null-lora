#!/bin/bash
# Exploratory KL→forgetting check (user-approved 2026-12-03 ~10:05 UTC): MMLU 5-shot + ARC-C 25-shot on the high-drift
# shared r768 checkpoints (step 30). a362 (wiki KL 0.122) on GPU 0 once the base lm-eval exits; a256 (0.095) on GPU 4 once
# se3 s42 training has finished (its KL uses GPUs 1,2). Host-side (lm-eval venv).
source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1; R=$LORA_ROOT/runs
export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
unset HF_TOKEN
OUT=/home/dev_patel/lora_research/results/downstream
PY="/mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u /home/dev_patel/lora_research/scripts/lmeval_gated.py"
TASKS="--tasks mmlu,arc_challenge --num_fewshot mmlu=5,arc_challenge=25 --log_samples --batch_size 4 --devices cuda:0"
log() { echo "[$(date '+%F %T')] r768_lmeval: $*" >> $R/scheduler.log; }
log "re-queued (a362 when GPU 0 is empty; a256 after se3 s42 training)"
# Wait on GPU 0 memory, not the PID: the base eval became a zombie after its lane loop was killed, and kill -0 succeeds on zombies.
( until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 30; done; log "start a362 on GPU 0"
  CUDA_VISIBLE_DEVICES=0 $PY --run e3_shared_r768_a362_s42 --step 30 $TASKS --out $OUT/r768a362_s42.json > $OUT/r768a362_s42.log 2>&1
  log "a362 rc=$?" ) &
( until grep -q 'se3: s42 training finished' $R/scheduler.log; do sleep 60; done; log "start a256 on GPU 4"
  CUDA_VISIBLE_DEVICES=4 $PY --run e3_shared_r768_a256_s42 --step 30 $TASKS --out $OUT/r768a256_s42.json > $OUT/r768a256_s42.log 2>&1
  log "a256 rc=$?" ) &
wait; log done
