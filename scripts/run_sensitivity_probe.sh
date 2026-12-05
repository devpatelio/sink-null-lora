#!/bin/bash
# 2026-12-02 sensitivity probe Tiers 1+3 (pre-reg: docs/superpowers/specs/2026-12-02-sensitivity-probe.md).
# Pairs: A=4,5  B=6,7  C=2,3 (C waits for the Gate-1 pilot training to release GPUs 2,3). GPUs 0,1 stay with the Gate-1 eval chain.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1; unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs
P="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/sensitivity_probe.py"
log() { echo "[$(date '+%F %T')] sens_probe: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research/SkyRL
run() { local gpus=$1 name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpus $P "$@" --devices cuda:0,cuda:1 > $O/sens_$name.log 2>&1; local rc=$?; log "$name rc=$rc"; return $rc; }
log start
run 4,5 grpo_a score-grpo --half a --bs 1 & pa=$!
run 6,7 grpo_b score-grpo --half b --bs 1 & pb=$!
( while pgrep -f "scheduler_pinned.py .*experiments_gate_pilot" > /dev/null; do sleep 30; done
  run 2,3 fisher score-fisher ) & pc=$!
wait $pa; ra=$?; wait $pb; rb=$?; wait $pc; rc=$?
if [ $ra -ne 0 ] || [ $rb -ne 0 ] || [ $rc -ne 0 ]; then log "FAILED scoring ($ra $rb $rc)"; exit 1; fi
run 4,5 ablate0 ablate --part 0 --nparts 3 & pa=$!
run 6,7 ablate1 ablate --part 1 --nparts 3 & pb=$!
run 2,3 ablate2 ablate --part 2 --nparts 3 & pc=$!
wait $pa; ra=$?; wait $pb; rb=$?; wait $pc; rc=$?
if [ $ra -ne 0 ] || [ $rb -ne 0 ] || [ $rc -ne 0 ]; then log "FAILED ablate ($ra $rb $rc)"; exit 1; fi
CUDA_VISIBLE_DEVICES="" $P report > $O/sens_report.log 2>&1; log "report rc=$?"
log done
