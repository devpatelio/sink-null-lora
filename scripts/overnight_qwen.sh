#!/bin/bash
# Overnight Qwen queue (2026-12-04, lora-research-b9). Run INSIDE skyrl-lora.
#   train : runs the jobs named in $R/qwen_queue.txt (specs in scripts/experiments_qwen_overnight.json), one at a time on
#           QWEN_GPUS (4 GPUs) through scheduler_pinned. Both files are re-read before every job, so jobs can be added.
#   mmlu  : eval worker on EVAL_GPU: for each "run tag gate|-" line of $R/qwen_mmlu_tasks.txt whose run is DONE and whose
#           step-30 snapshot exists, runs the full 5-shot MMLU (lmeval_gated.py) -> results/downstream/<tag>.json.
# Both modes first wait until the OLMoE stage-1 launcher has exited and their GPUs are idle.
set -uo pipefail
MODE=${1:?train|mmlu}
source /home/dev_patel/lora_research/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 WANDB_MODE=${WANDB_MODE:-offline}
unset HF_TOKEN
R=$LORA_ROOT/runs
S=/home/dev_patel/lora_research/scripts
DS=/home/dev_patel/lora_research/results/downstream
log() { echo "[$(date '+%F %T')] overnight-qwen-$MODE: $*" | tee -a "$R/scheduler.log"; }
idle() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }
wait_gpus() {
  while pgrep -f "launch_sg_lora_olmoe_gpu.sh" >/dev/null; do sleep 60; done
  while true; do
    local ok=1; for g in ${1//,/ }; do idle "$g" || ok=0; done
    [ $ok = 1 ] && { sleep 60; ok=1; for g in ${1//,/ }; do idle "$g" || ok=0; done; [ $ok = 1 ] && return; }
    sleep 60
  done
}
cd /home/dev_patel/lora_research/SkyRL

if [ "$MODE" = train ]; then
  GPUS=${QWEN_GPUS:-1,2,3,4}
  log "waiting for GPUs $GPUS"; wait_gpus "$GPUS"; log "GPUs $GPUS free; starting queue"
  while true; do
    next=""
    while read -r n; do
      [ -z "$n" ] && continue
      [ -e "$R/$n/DONE" ] || [ -e "$R/$n/FAILED" ] || { next=$n; break; }
    done < "$R/qwen_queue.txt"
    [ -z "$next" ] && break
    cfg=$R/tmp_qwen_${next}.json
    python3 -c "import json,sys;d=json.load(open('$S/experiments_qwen_overnight.json'));json.dump({'phases':[{'name':'qwen_overnight','jobs':[d['jobs']['$next']]}]},open('$cfg','w'),indent=1)" 2>/dev/null \
      || uv run --no-sync --extra megatron python -c "import json,sys;d=json.load(open('$S/experiments_qwen_overnight.json'));json.dump({'phases':[{'name':'qwen_overnight','jobs':[d['jobs']['$next']]}]},open('$cfg','w'),indent=1)"
    log "train $next on GPUs $GPUS"
    ALLOWED_GPUS=$GPUS FIRST_SLOT=2 STAGGER_S=10 uv run --no-sync --extra megatron python -u "$S/scheduler_pinned.py" "$cfg" \
      >> "$R/scheduler_qwen_overnight.stdout" 2>&1
    [ -e "$R/$next/DONE" ] && log "$next DONE" || { log "$next did not finish (marking FAILED)"; [ -e "$R/$next/FAILED" ] || echo fail > "$R/$next/FAILED"; }
  done
  log "queue empty"; exit 0
fi

if [ "$MODE" = mmlu ]; then
  G=${EVAL_GPU:-7}
  log "waiting for GPU $G"; wait_gpus "$G"; log "GPU $G free"
  export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_EVALUATE_OFFLINE=1 TMPDIR=/mnt/work/dev_patel/lora_research/tmp
  while true; do
    pending=0; ran=0
    while read -r run tag gate scope; do
      [ -z "$run" ] && continue
      [ -f "$DS/$tag.json" ] || [ -f "$DS/$tag.failed.log" ] && continue
      [ -d "$DS/.lock_$tag" ] && continue
      [ -e "$R/$run/FAILED" ] && continue
      pending=1
      [ -e "$R/$run/DONE" ] && [ -d "$R/$run/exports/adapter_snapshots/step_00030" ] || continue
      mkdir "$DS/.lock_$tag" 2>/dev/null || continue
      log "mmlu $tag ($run, gate $gate) on gpu $G"
      gargs=(); [ "$gate" != - ] && gargs=(--gate "$gate"); [ -n "${scope:-}" ] && gargs+=(--gate_scope "$scope")
      CUDA_VISIBLE_DEVICES=$G LD_LIBRARY_PATH=/usr/local/cuda-compat /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u \
        "$S/lmeval_gated.py" --run "$run" --step 30 "${gargs[@]}" --tasks mmlu --num_fewshot mmlu=5 --log_samples \
        --batch_size 4 --devices cuda:0 --out "$DS/$tag.json" > "$DS/$tag.log" 2>&1
      rc=$?; log "mmlu $tag rc=$rc"; [ $rc = 0 ] || mv "$DS/$tag.log" "$DS/$tag.failed.log"; rmdir "$DS/.lock_$tag"; ran=1; break
    done < "$R/qwen_mmlu_tasks.txt"
    if [ $pending = 0 ] && ! pgrep -f "overnight_qwen.sh train" >/dev/null; then log "all MMLU tasks done"; exit 0; fi
    [ $ran = 0 ] && sleep 120
  done
fi
echo "usage: $0 train|mmlu" >&2; exit 1
