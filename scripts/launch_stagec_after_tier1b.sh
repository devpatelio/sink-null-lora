#!/bin/bash
# Stage C relaunch (after the LCB spawn fix) once Tier 1b has released the GPUs.
source /home/dev_patel/lora_research/env.sh; R=$LORA_ROOT/runs
log() { echo "[$(date '+%F %T')] stagec: $*" >> $R/scheduler.log; }
log "relaunch queued behind tier1b"
while pgrep -f "run_tier1b_after_stagec.sh|sensitivity_probe.py" > /dev/null; do sleep 30; done
sleep 30
log "relaunching scheduler (LCB fork-context fix)"
cd /home/dev_patel/lora_research/SkyRL
exec uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/scheduler_pinned.py /home/dev_patel/lora_research/scripts/experiments_stagec.json >> $R/scheduler_stagec.stdout 2>&1
