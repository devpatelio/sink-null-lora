#!/bin/bash
# Rank-6 capture job (RESEARCH_PROPOSAL.md, first GPU experiment, steps 1-2), on the job's 4 pinned GPUs:
#  1) 8 steps of the private rank-6 policy (per-expert r48 normalized, alpha 32, seed 42), with
#     - torch.profiler on all 4 trainer ranks for one warm step (step 7),
#     - per-call expert row counts + dispatch path recorded (SKYRL_RECORD_EXPERT_SPLITS),
#     - every training batch dumped (trainer.dump_data_batch) for later replay;
#  2) replay the recorded real shapes on 4 GPUs in parallel, logical rank 3 / 6 / 8 / 16.
set -uo pipefail
OUT=/mnt/work/dev_patel/lora_research/runs/$RUN_NAME
mkdir -p $OUT
export SKYRL_RECORD_EXPERT_SPLITS=$OUT/expert_splits
export SKYRL_ADAPTER_SNAPSHOT_INTERVAL=2   # also flushes the split recorder
export EXTRA="trainer.dump_data_batch=true trainer.policy.torch_profiler_config.enable=true \
trainer.policy.torch_profiler_config.ranks=[0,1,2,3] trainer.policy.torch_profiler_config.save_path=$OUT/profile \
trainer.policy.torch_profiler_config.skip_first=5 trainer.policy.torch_profiler_config.warmup=1 \
trainer.policy.torch_profiler_config.active=1 trainer.policy.torch_profiler_config.repeat=1 ${EXTRA:-}"
bash /home/dev_patel/lora_research/scripts/run_dapo_arm.sh || exit $?

source /home/dev_patel/lora_research/env.sh
cd /home/dev_patel/lora_research/SkyRL
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
i=0
for r in 3 6 8 16; do
  CUDA_VISIBLE_DEVICES=${G[$i]} uv run --no-sync --extra megatron python -I /home/dev_patel/lora_research/scripts/replay_rank_padding.py \
    $OUT/expert_splits --rank $r --out $OUT/replay_rank$r.json > $OUT/replay_rank$r.log 2>&1 &
  i=$((i+1))
done
wait
echo "replay done"; ls $OUT/replay_rank*.json
