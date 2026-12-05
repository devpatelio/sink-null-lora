#!/bin/bash
# KL (wiki / code / in-domain) for training-time Sink-Null and step-size adapters on GPU 6, then hand GPU 6 back to the MMLU worker.
# Run inside the skyrl-lora container: sudo docker exec -d skyrl-lora bash scripts/kl_gpu6_20261204.sh (2026-12-04, fills an idle GPU 6).
S=/home/dev_patel/lora_research/scripts; O=/home/dev_patel/lora_research/results/offline_diag
R=/mnt/work/dev_patel/lora_research/runs; GD=/home/dev_patel/lora_research/results/gates/sinknull
log() { echo "[$(date '+%F %T')] kl-gpu6: $*" >> $R/scheduler.log; }
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 LD_LIBRARY_PATH=/usr/local/cuda-compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; unset HF_TOKEN
cd /home/dev_patel/lora_research/SkyRL
run_kl() { # tag gate-or-- adapters...
  local tag=$1 gate=$2; shift 2; local g=(); [ "$gate" != - ] && g=(--gate "$gate")
  log "start $tag"
  CUDA_VISIBLE_DEVICES=6 uv run --no-sync --extra megatron python -u $S/offline_lora_diag.py kl --adapters "$@" "${g[@]}" \
     --tag $tag --devices cuda:0 > $O/kl_$tag.log 2>&1
  log "$tag rc=$?"
}
(
  run_kl sinknull_online_3seeds $GD/sinknull_k1.npz gate_sinknull_r768_a256_s42:30 gate_sinknull_r768_a256_s13:30 gate_sinknull_r768_a256_s7:30
  run_kl stepsize_and_ungated - e3_shared_r768_a128_s42:30 e3_shared_r768_a128_s13:30 e3_shared_r768_a192_s42:30 e3_shared_r768_a256_s13:30
  log "all done"
) &
# restart the GPU-6 MMLU worker only once the KL job holds GPU 6, so its startup idle-check waits for KL to finish
for i in $(seq 1 60); do
  m=$(nvidia-smi -i 6 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$m" -gt 20000 ] && break; sleep 10
done
log "GPU 6 memory ${m} MiB; restarting MMLU worker (EVAL_GPU=6), it will wait for GPU 6 to be idle"
cd /home/dev_patel/lora_research/SkyRL && EVAL_GPU=6 setsid nohup bash /home/dev_patel/lora_research/scripts/overnight_qwen.sh mmlu \
  >> $R/overnight_qwen_mmlu_g6.out 2>&1 < /dev/null &
wait
