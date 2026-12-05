#!/bin/bash
# 2026-12-02 Tier 1b (exploratory addendum, docs/superpowers/specs/2026-12-02-sensitivity-probe.md): runs after Stage C
# releases the GPUs (4 pairs), then the report on CPU.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1; unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs
P="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/sensitivity_probe.py"
log() { echo "[$(date '+%F %T')] tier1b: $*" >> $R/scheduler.log; }
log waiting
until grep -q "after_probe: launching Stage C" $R/scheduler.log; do sleep 60; done
sleep 120
while pgrep -f "experiments_stagec.json|run_dapo_arm.sh|after_probe_chain.sh" > /dev/null; do sleep 60; done
sleep 60
cd /home/dev_patel/lora_research/SkyRL
log start
run() { local gpus=$1 name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpus $P "$@" --devices cuda:0,cuda:1 > $O/sens_$name.log 2>&1; local rc=$?; log "$name rc=$rc"; return $rc; }
run 0,1 t1b_ablate0 ablate1b --part 0 --nparts 4 & p0=$!
run 2,3 t1b_ablate1 ablate1b --part 1 --nparts 4 & p1=$!
run 4,5 t1b_ablate2 ablate1b --part 2 --nparts 4 & p2=$!
run 6,7 t1b_ablate3 ablate1b --part 3 --nparts 4 & p3=$!
wait $p0 $p1 $p2 $p3
CUDA_VISIBLE_DEVICES="" $P report1b > $O/sens_report1b.log 2>&1; log "report1b rc=$?"
log done
