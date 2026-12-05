#!/bin/bash
# Smoke test on this job's pinned GPUs: per_expert r48 (heaviest arm, ~1.9B adapter params), private local Ray,
# route stats + adapter snapshots every step, checkpoint every step; then relaunch to 3 steps, which must RESUME
# from the step-2 checkpoint. Writes runs/smoke_ok only if everything checks out (gate for E2-E4).
set -uo pipefail
R=/mnt/work/dev_patel/lora_research/runs; OUT=$R/$RUN_NAME
rm -f $R/smoke_ok
export SKYRL_ADAPTER_SNAPSHOT_INTERVAL=1 CKPT_INTERVAL=1 RESUME_MODE=latest
export EXTRA="generator.inference_engine.enable_return_routed_experts=true ${EXTRA:-}"
STEPS=2 bash /home/dev_patel/lora_research/scripts/run_dapo_arm.sh || { echo "SMOKE: first leg failed"; exit 1; }
cat $OUT/ckpt/latest_ckpt_global_step.txt 2>/dev/null || { echo "SMOKE: no checkpoint written"; exit 1; }
du -sh $OUT/ckpt
STEPS=3 bash /home/dev_patel/lora_research/scripts/run_dapo_arm.sh || { echo "SMOKE: resume leg failed"; exit 1; }
ok=1
[ "$(cat $OUT/ckpt/latest_ckpt_global_step.txt)" = 3 ] || { echo "SMOKE: resume leg did not reach step 3"; ok=0; }
grep -q "Resuming from global_step: 2" $R/$RUN_NAME.log || { echo "SMOKE: resume leg did not resume from step 2"; ok=0; }
for s in 1 2 3; do ls $OUT/exports/route_stats/step_0000$s.npz >/dev/null 2>&1 || { echo "SMOKE: no route_stats step $s"; ok=0; }; done
[ -n "$(ls $OUT/exports/adapter_snapshots/step_00003/ 2>/dev/null)" ] || { echo "SMOKE: no adapter snapshot at step 3"; ok=0; }
grep -E "peak_mem_allocated_gb_max'?: [0-9.]+" -o $R/$RUN_NAME.log | tail -1
[ $ok = 1 ] && touch $R/smoke_ok && echo "SMOKE: OK"
[ $ok = 1 ]
