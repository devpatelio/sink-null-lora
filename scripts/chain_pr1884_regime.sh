#!/bin/bash
# 1) PR #1884-head rerun (Ray head from the PR venv), then 2) recipe-regime runs on main (Ray head from the main venv).
# Phases run back to back; the Ray head is swapped only while no job is running.
source /home/dev_patel/lora_research/env.sh
S=/home/dev_patel/lora_research/scripts
PR_DIR=$LORA_ROOT/src/SkyRL-pr1884
PR_VENV=$LORA_ROOT/venv/skyrl-megatron-pr1884
log() { echo "[$(date '+%F %T')] chain: $*" >> $LORA_ROOT/runs/scheduler.log; }
sched() { cd /home/dev_patel/lora_research/SkyRL && uv run --no-sync --extra megatron python -u $S/scheduler.py "$1" > "$2" 2>&1; }

if [ -z "${SKIP_PR:-}" ]; then
  SYNC_LOG=$LORA_ROOT/uv_sync_pr1884.log
  until grep -q "^EXIT=" $SYNC_LOG 2>/dev/null; do sleep 60; done
  if ! grep -q "^EXIT=0" $SYNC_LOG; then log "PR venv build failed; skipping PR phase"; else
  log "starting Ray head from PR venv"
  SKYRL_DIR=$PR_DIR VENV=$PR_VENV bash $S/ray_up.sh > $LORA_ROOT/runs/ray_up_pr1884.out 2>&1 || { log "ray_up (PR) failed"; exit 1; }
  log "PR #1884 queue start"; sched $S/experiments_pr1884.json $LORA_ROOT/runs/scheduler_pr1884.stdout; log "PR #1884 queue exited rc=$?"
  fi
fi
log "restarting Ray head from main venv"
bash $S/ray_up.sh > $LORA_ROOT/runs/ray_up_main.out 2>&1 || { log "ray_up (main) failed"; exit 1; }
log "regime queue start"; sched $S/experiments_regime.json $LORA_ROOT/runs/scheduler_regime.stdout; log "regime queue exited rc=$?"
