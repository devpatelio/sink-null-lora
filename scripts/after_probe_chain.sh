#!/bin/bash
# After the Tier-1 probe and the Gate-1 eval chain finish, run the Tier-2 rank-wise ablation and report, then Stage C.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1; unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
O=/home/dev_patel/lora_research/results/offline_diag; R=$LORA_ROOT/runs
P="uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/sensitivity_probe.py"
log() { echo "[$(date '+%F %T')] after_probe: $*" >> $R/scheduler.log; }
log waiting
while pgrep -f "run_sensitivity_probe.sh|run_gate_pilot_eval.sh|offline_lora_diag.py" > /dev/null; do sleep 60; done
cd /home/dev_patel/lora_research/SkyRL
if grep -q "sens_probe: done" $R/scheduler.log; then
  run() { local gpus=$1 name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpus $P "$@" --devices cuda:0,cuda:1 > $O/sens_$name.log 2>&1; local rc=$?; log "$name rc=$rc"; return $rc; }
  run 0,1 t2_ablate0 ablate2 --part 0 --nparts 4 & p0=$!
  run 2,3 t2_ablate1 ablate2 --part 1 --nparts 4 & p1=$!
  run 4,5 t2_ablate2 ablate2 --part 2 --nparts 4 & p2=$!
  run 6,7 t2_ablate3 ablate2 --part 3 --nparts 4 & p3=$!
  wait $p0 $p1 $p2 $p3
  CUDA_VISIBLE_DEVICES="" $P report2 > $O/sens_report2.log 2>&1; log "report2 rc=$?"
else
  log "Tier 1 did not finish cleanly; skipping Tier 2"
fi
log "launching Stage C (scheduler_pinned experiments_stagec.json)"
cd /home/dev_patel/lora_research/scripts
cd /home/dev_patel/lora_research/SkyRL; exec uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/scheduler_pinned.py /home/dev_patel/lora_research/scripts/experiments_stagec.json > $R/scheduler_stagec.stdout 2>&1
