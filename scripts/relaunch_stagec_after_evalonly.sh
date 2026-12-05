#!/bin/bash
# Stage C relaunch after the weights-only resume fix (optimizer main params now reloaded after a weights-only load).
# The first attempt's runs were moved to runs/seqcode_*_BUGreset (invalid: adapter reset to init after step 1).
source /home/dev_patel/lora_research/env.sh; R=$LORA_ROOT/runs
log() { echo "[$(date '+%F %T')] stagec-v2: $*" >> $R/scheduler.log; }
log "queued behind eval-only gate check"
while pgrep -f "experiments_gate_evalonly.json|launch_evalonly_after_stagec.sh" > /dev/null; do sleep 60; done
sleep 60
log "relaunching scheduler experiments_stagec.json"
cd /home/dev_patel/lora_research/SkyRL
uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/scheduler_pinned.py /home/dev_patel/lora_research/scripts/experiments_stagec.json >> $R/scheduler_stagec.stdout 2>&1
log "done rc=$?"
