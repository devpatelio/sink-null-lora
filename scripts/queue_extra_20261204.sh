#!/bin/bash
# Extra runs requested 2026-12-04 ~20:00 UTC. Run INSIDE skyrl-lora (nohup). Waits for the overnight Qwen train queue to
# finish (token0_se3_r768_a256_s7 is its last job), then:
#   1. DeepSeek s1c post-hoc ablations of the 3 ungated adapters, in parallel on GPUs 1,2,3 (same command as
#      launch_dsv2_grpo.sh stage1lean's final block; --run_name lets that launcher see them as already running).
#   2. Qwen: training-time random rank-1 control (s42, s13) and a same-seed rerun of ungated s42, on GPUs 1-4 through
#      overnight_qwen.sh train. Their MMLU tasks are in qwen_mmlu_tasks.txt for the existing MMLU workers.
set -uo pipefail
source /home/dev_patel/lora_research/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$LORA_ROOT/runs
S=/home/dev_patel/lora_research/scripts
OUT=/home/dev_patel/lora_research/results/dsv2_grpo
PY=$UV_PROJECT_ENVIRONMENT/bin/python
log() { echo "[$(date '+%F %T')] extra-20261204: $*" | tee -a "$R/scheduler.log" >> "$OUT/launcher.log"; }
idle() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }

log "waiting for token0_se3_r768_a256_s7 and the overnight Qwen train worker to finish"
until [ -e "$R/token0_se3_r768_a256_s7/DONE" ] || [ -e "$R/token0_se3_r768_a256_s7/FAILED" ]; do sleep 60; done
while pgrep -f "overnight_qwen.sh train" >/dev/null; do sleep 30; done
until idle 1 && idle 2 && idle 3 && idle 4; do sleep 30; done
sleep 60

log "DeepSeek post-hoc on GPUs 1,2,3"
pids=()
for pair in "42 1" "7 2" "13 3"; do
  read -r s g <<< "$pair"
  name=s1c_posthoc_s$s
  ad=$OUT/s1c_ungated_s$s/final.adapter.pt
  pj=$OUT/s1c_ungated_s$s/posthoc.json
  [ -f "$pj" ] && { log "$name already done"; continue; }
  mkdir -p "$OUT/$name"
  ( CUDA_VISIBLE_DEVICES=$g "$PY" -u "$S/dsv2_grpo.py" --run_name "$name" --mode posthoc --adapter "$ad" --out "$pj" \
      --mmlu_mode full > "$OUT/$name/train.log" 2>&1
    log "$name rc=$? (gpu $g)" ) &
  pids+=($!)
  sleep 20
done
for p in "${pids[@]}"; do wait "$p"; done
log "DeepSeek post-hoc finished"

for n in gate_sinkrand_r768_a256_s42 e3_shared_r768_a256_s42_rep gate_sinkrand_r768_a256_s13; do
  grep -qx "$n" "$R/qwen_queue.txt" || echo "$n" >> "$R/qwen_queue.txt"
done
log "Qwen extra train jobs queued; starting overnight_qwen.sh train on GPUs 1,2,3,4"
QWEN_GPUS=1,2,3,4 bash "$S/overnight_qwen.sh" train >> "$R/overnight_qwen_train.out" 2>&1
log "done"
