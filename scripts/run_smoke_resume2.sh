#!/bin/bash
# Smoke + stop/resume test on this job's pinned GPUs: per_expert r48 (heaviest arm, ~1.9B adapter params),
# private local Ray, route stats + adapter snapshots + checkpoint every step, 3 steps.
# Leg 1 is stopped with stop_job.sh right after the step-2 checkpoint (the real stop procedure) and must free
# its GPUs; leg 2 (identical settings) must log "Resuming from global_step: 2" and finish step 3.
# Writes runs/smoke_ok only if every check passes (gate for E2-E4).
set -uo pipefail
R=/mnt/work/dev_patel/lora_research/runs; OUT=$R/$RUN_NAME; S=/home/dev_patel/lora_research/scripts
rm -f $R/smoke_ok
export SKYRL_ADAPTER_SNAPSHOT_INTERVAL=1 CKPT_INTERVAL=1 RESUME_MODE=latest STEPS=3
export EXTRA="generator.inference_engine.enable_return_routed_experts=true ${EXTRA:-}"
bash $S/run_dapo_arm.sh & J=$!
until [ "$(cat $OUT/ckpt/latest_ckpt_global_step.txt 2>/dev/null)" = 2 ]; do
  kill -0 $J 2>/dev/null || { echo "SMOKE: leg 1 exited before the step-2 checkpoint"; exit 1; }; sleep 10; done
du -sh $OUT/ckpt
bash $S/stop_job.sh $J $CUDA_VISIBLE_DEVICES || { echo "SMOKE: stop_job did not free the GPUs"; exit 1; }
wait $J 2>/dev/null
bash $S/run_dapo_arm.sh || { echo "SMOKE: resume leg failed"; exit 1; }
ok=1
grep -q "Resuming from global_step: 2" $R/$RUN_NAME.log || { echo "SMOKE: did not resume from step 2"; ok=0; }
[ "$(cat $OUT/ckpt/latest_ckpt_global_step.txt)" = 3 ] || { echo "SMOKE: resume leg did not reach step 3"; ok=0; }
for s in 1 2 3; do ls $OUT/exports/route_stats/step_0000$s.npz >/dev/null 2>&1 || { echo "SMOKE: no route_stats step $s"; ok=0; }; done
[ -n "$(ls $OUT/exports/adapter_snapshots/step_00003/ 2>/dev/null)" ] || { echo "SMOKE: no adapter snapshot at step 3"; ok=0; }
grep -oE "peak_mem_allocated_gb_max'?: [0-9.]+" $R/$RUN_NAME.log | tail -1
[ $ok = 1 ] && touch $R/smoke_ok && echo "SMOKE: OK"
[ $ok = 1 ]
