#!/bin/bash
# One 4-GPU run at a time on GPUs 4-7 (GPUs 0-3 left free on request, 2026-11-30).
# 1) wait for PR per-expert to finish  2) smoke test (local Ray, route stats, snapshots)
# 3) PR #1884 shared re-run (PR venv)  4) E2-E4, only if the smoke passed.
# Usage: orchestrate_4gpu.sh <pid of the PR per-expert job>
source /home/dev_patel/lora_research/env.sh
export ALLOWED_GPUS=4,5,6,7
S=/home/dev_patel/lora_research/scripts; R=$LORA_ROOT/runs
log() { echo "[$(date '+%F %T')] orchestrate4: $*" >> $R/scheduler.log; }
PY="uv run --no-sync --extra megatron python -u"
cd /home/dev_patel/lora_research/SkyRL
HOLD=""; kill -0 $1 2>/dev/null && HOLD="--hold 4,5,6,7:$1"
log "smoke start (after PR per-expert)"
$PY $S/scheduler_pinned.py $S/experiments_smoke.json $HOLD > $R/scheduler_smoke.stdout 2>&1
n=smoke_perexp_r48_4g; ok=1
[ -f $R/$n/DONE ] || { ok=0; log "smoke: no DONE"; }
ls $R/$n/exports/route_stats/step_00001.npz >/dev/null 2>&1 || { ok=0; log "smoke: no route_stats"; }
[ -n "$(ls $R/$n/exports/adapter_snapshots/step_00003/ 2>/dev/null)" ] || { ok=0; log "smoke: no adapter snapshot"; }
log "smoke ok=$ok; starting PR #1884 shared re-run"
$PY $S/scheduler_pinned.py $S/experiments_pr1884_shared_rerun.json > $R/scheduler_pr1884_rerun.stdout 2>&1
log "PR #1884 shared re-run exited rc=$?"
if [ $ok != 1 ]; then log "smoke FAILED earlier; not starting E2-E4"; exit 1; fi
log "starting E2-E4 (4 GPUs/run, one at a time)"
$PY $S/scheduler_pinned.py $S/experiments_e2e4_4gpu.json > $R/scheduler_e2e4.stdout 2>&1
log "E2-E4 queue exited rc=$?"
