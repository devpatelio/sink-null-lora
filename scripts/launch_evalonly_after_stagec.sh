#!/bin/bash
# Post-hoc gate accuracy check (eval-only, no training) once Stage C has released the GPUs.
source /home/dev_patel/lora_research/env.sh; R=$LORA_ROOT/runs
log() { echo "[$(date '+%F %T')] evalonly: $*" >> $R/scheduler.log; }
log "queued behind Stage C"
while pgrep -f "experiments_stagec.json|launch_stagec_after_tier1b.sh" > /dev/null; do sleep 60; done
sleep 60
log "launching scheduler experiments_gate_evalonly.json"
cd /home/dev_patel/lora_research/SkyRL
uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/scheduler_pinned.py /home/dev_patel/lora_research/scripts/experiments_gate_evalonly.json > $R/scheduler_evalonly.stdout 2>&1
log "done rc=$?"
