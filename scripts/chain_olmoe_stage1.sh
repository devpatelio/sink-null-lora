#!/bin/bash
# Waits for stage0b, applies the pre-registered recipe rule (lock), then runs stage 1 if a recipe qualifies. Inside skyrl-lora.
L=/home/dev_patel/lora_research/scripts/launch_sg_lora_olmoe_gpu.sh
OUT=/home/dev_patel/lora_research/results/sg_lora_gpu
LOG=/mnt/work/dev_patel/lora_research/runs/scheduler.log
log() { echo "[$(date '+%F %T')] olmoe-chain: $*" >> $LOG; }
log "waiting for stage0b"
until grep -q "olmoe-stage0b: ALL DONE" $LOG; do sleep 60; done
bash $L lock > $OUT/lock.out 2>&1
if [ -f $OUT/stage0/LOCK ]; then log "LOCK written: $(tr -d '\n ' < $OUT/stage0/LOCK | cut -c1-160)"; bash $L stage1 > $OUT/stage1_launcher.out 2>&1
elif [ -f $OUT/stage0/NO_STRESS_TEST ]; then log "no stress test on either model; stage 1 not run"
else log "lock FAILED (see $OUT/lock.out); stage 1 not run"; fi
log done
