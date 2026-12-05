#!/bin/bash
# Pre-registered OLMoE Sink-Null transfer test (spec: sensitivity-probe.md, detector + OLMoE transfer). Inside skyrl-lora.
# Waits for the Qwen Sink-Null pipeline ("sinknull: done"), then runs 12 jobs in order: first the training-time arm
# (online, seeds 42/7/13), then the post-hoc arms (sn, mask, rand). One job per GPU in GPUS (default "0 1 2"); each GPU
# worker takes the next unclaimed job. Jobs whose output JSON exists are skipped, so relaunching is safe.
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN
R=$LORA_ROOT/runs; S=/home/dev_patel/lora_research/scripts; OUT=/home/dev_patel/lora_research/results/sg_lora_gpu/sinknull
GPUS=${GPUS:-"0 1 2"}
mkdir -p $OUT
log() { echo "[$(date '+%F %T')] olmoe-sinknull: $*" >> $R/scheduler.log; }
until grep -q 'sinknull: done' $R/scheduler.log; do sleep 60; done
log "start on gpus $GPUS"
cd /home/dev_patel/lora_research/SkyRL
JOBS=()
for v in online sn mask rand; do for s in 42 7 13; do JOBS+=("$v $s"); done; done
CLAIMS=$OUT/.claims; rm -rf $CLAIMS; mkdir -p $CLAIMS
worker() { # gpu
  for spec in "${JOBS[@]}"; do
    read -r v s <<< "$spec"
    [ -f $OUT/${v}_s$s.json ] && continue
    mkdir $CLAIMS/${v}_s$s 2>/dev/null || continue
    CUDA_VISIBLE_DEVICES=$1 uv run --no-sync --extra megatron python -u $S/olmoe_sinknull_eval.py --seed $s --variant $v \
      > $OUT/${v}_s$s.log 2>&1
    log "${v}_s$s rc=$? (gpu $1)"
  done
}
for g in $GPUS; do worker $g & sleep 5; done
wait
log done
