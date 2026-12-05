#!/bin/bash
# Start the scale-matched ablation queue only after the main scheduler exits (no GPU double-booking).
source /home/dev_patel/lora_research/env.sh
cd /home/dev_patel/lora_research/SkyRL
while pgrep -f "scheduler.py /home/dev_patel/lora_research/scripts/experiments.json" >/dev/null; do sleep 60; done
echo "[$(date '+%F %T')] main queue exited; starting ablation queue" >> $LORA_ROOT/runs/scheduler.log
exec uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/scheduler.py \
  /home/dev_patel/lora_research/scripts/experiments_ablation.json > $LORA_ROOT/runs/scheduler_ablation.stdout 2>&1
