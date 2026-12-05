#!/bin/bash
# Post-hoc: is the Fisher-hub drift just the 3 published super experts (arXiv 2507.23279: L1E68, L2E92, L3E82, 0-based)?
# Same data as kl_setA. U-90 s42 step 30 under (a) super-experts-only exclusion, (b) costx2 (oracle top-2/layer).
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs; G=/home/dev_patel/lora_research/results/gates
D="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/offline_lora_diag.py"
log() { echo "[$(date '+%F %T')] superexpert_ablation: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL
log "queued behind nonoracle_eval"
until grep -q "nonoracle_eval: done" $R/scheduler.log; do sleep 60; done
log start
CUDA_VISIBLE_DEVICES=0,1 $D kl --adapters e4_shared_r48_a90_s42:30 --gate $G/superexperts3.npz --tag se3_posthoc --devices cuda:0,cuda:1 > $O/kl_se3_posthoc.log 2>&1 & 
CUDA_VISIBLE_DEVICES=2,3 $D kl --adapters e4_shared_r48_a90_s42:30 --gate $G/posthoc_costx2_e4shared_s42_s30.npz --tag costx2_posthoc --devices cuda:0,cuda:1 > $O/kl_costx2_posthoc.log 2>&1 &
wait
log done
