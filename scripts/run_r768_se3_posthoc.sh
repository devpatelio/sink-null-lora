#!/bin/bash
# Exploratory (user-approved 2026-12-03 ~10:30 UTC): do the 3 super experts carry the drift of high-step-size shared r768?
# Post-hoc SE3 gate vs no gate on e3_shared_r768_a362_s42 steps 20 (its dip) and 30, and SE3 on a256 step 30 (ungated
# a256 is already in kl_setA). dapo_shared_r768_a768_s42 (the collapse) saved no adapter, so it cannot be checked.
# Runs inside skyrl-lora on GPUs the SE3 queue has released: gated on 1,2 after SE3 s42 KL; ungated on 6,7 after SE3 s7 training.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
R=$LORA_ROOT/runs; O=/home/dev_patel/lora_research/results/offline_diag; S=/home/dev_patel/lora_research/scripts
GATE=/home/dev_patel/lora_research/results/gates/superexperts3.npz
D="uv run --no-sync --extra megatron python -u $S/offline_lora_diag.py kl --devices cuda:0,cuda:1"
log() { echo "[$(date '+%F %T')] r768_se3: $*" >> $R/scheduler.log; }
empty() { [ "$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v w=",$1," 'index(w,","$1",") && $2>2000' | wc -l)" = 0 ]; }
cd /home/dev_patel/lora_research/SkyRL; log queued
( until grep -qE 'se3: (kl s42 rc=|skip kl s42)' $R/scheduler.log && empty 1,2; do sleep 60; done; log "gated start GPUs 1,2"
  CUDA_VISIBLE_DEVICES=1,2 $D --adapters e3_shared_r768_a362_s42:30 e3_shared_r768_a362_s42:20 e3_shared_r768_a256_s42:30 \
    --gate $GATE --tag r768_se3_posthoc > $O/kl_r768_se3_posthoc.log 2>&1; log "gated rc=$?" ) &
( until grep -q 'se3: s7 training finished' $R/scheduler.log && empty 6,7; do sleep 60; done; log "ungated start GPUs 6,7"
  CUDA_VISIBLE_DEVICES=6,7 $D --adapters e3_shared_r768_a362_s42:30 e3_shared_r768_a362_s42:20 \
    --tag r768_nogate > $O/kl_r768_nogate.log 2>&1; log "ungated rc=$?" ) &
wait; log done
