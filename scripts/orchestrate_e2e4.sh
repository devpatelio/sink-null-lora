#!/bin/bash
# Smoke-test 2-GPU pinned runs on the first free GPUs, then run E2-E4 at 2 GPUs/run if the smoke passes.
# If the smoke fails, stop and leave a note (the failure may be in the new logging code, so don't blindly fall back).
# Usage: orchestrate_e2e4.sh <pid holding GPUs 0-3> <pid holding GPUs 4-7>
source /home/dev_patel/lora_research/env.sh
S=/home/dev_patel/lora_research/scripts; R=$LORA_ROOT/runs
log() { echo "[$(date '+%F %T')] orchestrate: $*" >> $R/scheduler.log; }
PY="uv run --no-sync --extra megatron python -u"
cd /home/dev_patel/lora_research/SkyRL
log "smoke start"
$PY $S/scheduler_pinned.py $S/experiments_smoke.json --hold 0,1,2,3:$1 --hold 4,5,6,7:$2 > $R/scheduler_smoke.stdout 2>&1
ok=1
for n in smoke_perexp_r48_2g smoke_shared_r768_2g; do
  [ -f $R/$n/DONE ] || { ok=0; log "smoke $n: no DONE"; }
  ls $R/$n/exports/route_stats/step_00001.npz >/dev/null 2>&1 || { ok=0; log "smoke $n: no route_stats"; }
  [ -n "$(ls $R/$n/exports/adapter_snapshots/step_00003/ 2>/dev/null)" ] || { ok=0; log "smoke $n: no adapter snapshot"; }
done
if [ $ok != 1 ]; then log "smoke FAILED; not starting E2-E4"; exit 1; fi
log "smoke passed; starting E2-E4 at 2 GPUs/run"
HOLD=""; kill -0 $2 2>/dev/null && HOLD="--hold 4,5,6,7:$2"
$PY $S/scheduler_pinned.py $S/experiments_e2e4_2gpu.json $HOLD > $R/scheduler_e2e4.stdout 2>&1
log "E2-E4 queue exited rc=$?"
