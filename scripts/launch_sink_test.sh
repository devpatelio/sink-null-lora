#!/bin/bash
# Pre-registered sink-token test (spec: sensitivity-probe.md, "Sink-token test"). Runs inside skyrl-lora.
# Usage: launch_sink_test.sh RUN SUFFIX GPU_POS0 GPU_POSGT0   e.g. e3_shared_r768_a256_s42 s42 1 2
# MMLU pos0 / posgt0 on one GPU each (in parallel), then KL for both scopes on the two GPUs.
RUN=$1; SUF=$2; G0=$3; G1=$4
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
R=$LORA_ROOT/runs; O=/home/dev_patel/lora_research/results/offline_diag; S=/home/dev_patel/lora_research/scripts
OUT=/home/dev_patel/lora_research/results/downstream; GATE=/home/dev_patel/lora_research/results/gates/superexperts3.npz
log() { echo "[$(date '+%F %T')] sink_$SUF: $*" >> $R/scheduler.log; }
mmlu() { # gpu scope
  ( export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
      TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
    CUDA_VISIBLE_DEVICES=$1 /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u $S/lmeval_gated.py --run $RUN --step 30 \
      --gate $GATE --gate_scope $2 --tasks mmlu --num_fewshot mmlu=5 --log_samples --batch_size 4 --devices cuda:0 \
      --out $OUT/r768a256se3$2_$SUF.json > $OUT/r768a256se3$2_$SUF.log 2>&1; log "mmlu $2 rc=$?" ); }
log "start $RUN on GPUs $G0,$G1"
mmlu $G0 pos0 & mmlu $G1 posgt0 & wait
cd /home/dev_patel/lora_research/SkyRL
for sc in pos0 posgt0; do
  CUDA_VISIBLE_DEVICES=$G0,$G1 uv run --no-sync --extra megatron python -u $S/offline_lora_diag.py kl \
    --adapters $RUN:30 --gate $GATE --gate_scope $sc --tag sink_${sc}_$SUF --devices cuda:0,cuda:1 \
    > $O/kl_sink_${sc}_$SUF.log 2>&1; log "kl $sc rc=$?"
done
log done
