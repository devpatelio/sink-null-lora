#!/bin/bash
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1; unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
O=/home/dev_patel/lora_research/results/offline_diag
P="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/sensitivity_probe.py"
cd /home/dev_patel/lora_research/SkyRL
CUDA_VISIBLE_DEVICES=4,5 $P score-grpo --half a --limit 8 --suffix _smoke --devices cuda:0,cuda:1 > $O/sens_smoke_grpo.log 2>&1 &
CUDA_VISIBLE_DEVICES=6,7 $P score-fisher --limit 4 --suffix _smoke --devices cuda:0,cuda:1 > $O/sens_smoke_fisher.log 2>&1 &
wait
echo SMOKE_DONE >> $O/sens_smoke_fisher.log
