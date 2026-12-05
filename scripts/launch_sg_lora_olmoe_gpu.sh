#!/bin/bash
# OLMoE SG-LoRA pipeline (spec: docs/superpowers/specs/2026-12-04-sg-lora-gpu.md, Addendum A). Run INSIDE skyrl-lora.
#   stage0  : 6 ungated (lr, epochs) configs, seed 42, screen sets only. Each job takes the next idle GPU in
#             ALLOWED_GPUS (default 3,4,5,6,7; idle = <2 GB used on two checks 60 s apart). Gate-blind.
#   stage1  : profiling + gated arms. Refuses to run until results/sg_lora_gpu/stage0/LOCK exists.
set -uo pipefail
MODE=${1:-}
source /home/dev_patel/lora_research/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN
S=/home/dev_patel/lora_research/scripts
GATES=/home/dev_patel/lora_research/results/gates/sg_olmoe_gpu
OUT=/home/dev_patel/lora_research/results/sg_lora_gpu
LOG=$LORA_ROOT/runs/scheduler.log
log() { echo "[$(date '+%F %T')] olmoe-$MODE: $*" | tee -a "$LOG"; }
cd /home/dev_patel/lora_research/SkyRL

if [ "$MODE" = stage0 ] || [ "$MODE" = stage0b ]; then
  # stage0 : original Instruct ladder (Addendum A).
  # stage0b: Addendum B: re-score the 6 saved Instruct adapters with the corrected GSM8K metric (no retraining),
  #          plus the same 6-config ladder on the base model with the plain prompt format.
  ALLOWED=${ALLOWED_GPUS:-3,4,5,6,7}
  INSTR=allenai/OLMoE-1B-7B-0125-Instruct; BASE=allenai/OLMoE-1B-7B-0125
  LADDER=("5e-4 1" "1e-3 1" "2e-3 1" "4e-3 1" "2e-3 2" "4e-3 2")
  JOBS=()  # "dir model fmt lr ep rescore_path|-"
  for c in "${LADDER[@]}"; do read -r lr ep <<< "$c"
    if [ "$MODE" = stage0 ]; then JOBS+=("$OUT/stage0 $INSTR chat $lr $ep -")
    else JOBS+=("$OUT/stage0/rescored $INSTR chat $lr $ep $OUT/stage0/lr${lr}_ep${ep}.adapter.pt"); fi
  done
  if [ "$MODE" = stage0b ]; then for c in "${LADDER[@]}"; do read -r lr ep <<< "$c"; JOBS+=("$OUT/stage0_base $BASE plain $lr $ep -"); done; fi
  declare -A BUSY=()
  idle() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }
  pick_gpu() {
    while true; do
      for g in ${ALLOWED//,/ }; do
        if [ -z "${BUSY[$g]:-}" ] || ! kill -0 "${BUSY[$g]}" 2>/dev/null; then
          if idle "$g"; then sleep 60; if idle "$g"; then echo "$g"; return; fi; fi
        fi
      done
      sleep 30
    done
  }
  log "start: ${#JOBS[@]} ungated stage-0 jobs on GPUs $ALLOWED"
  declare -A FIRST=()
  for spec in "${JOBS[@]}"; do
    read -r dir model fmt lr ep rescore <<< "$spec"
    mkdir -p "$dir"; name=lr${lr}_ep${ep}
    if [ -f "$dir/$name.json" ]; then log "$dir/$name already done"; continue; fi
    extra=(); [ "$rescore" != - ] && extra=(--rescore "$rescore")
    g=$(pick_gpu)
    ( CUDA_VISIBLE_DEVICES=$g uv run --no-sync --extra megatron python -u "$S/sg_lora_olmoe_gpu.py" --task stage0 \
        --model "$model" --prompt_format "$fmt" --seed 42 --sft_lr "$lr" --epochs "$ep" "${extra[@]}" \
        --out "$dir/$name.json" > "$dir/$name.log" 2>&1
      log "$dir/$name rc=$? (gpu $g)" ) &
    BUSY[$g]=$!
    log "launched $dir/$name on gpu $g"
    # The first job of each group computes and caches that group's base screen evals; wait for it.
    if [ -z "${FIRST[$dir]:-}" ]; then
      FIRST[$dir]=1
      while [ ! -f "$dir/base_screen_v2.json" ] && kill -0 "${BUSY[$g]}" 2>/dev/null; do sleep 20; done
    fi
  done
  wait
  log "ALL DONE"
  exit 0
fi

if [ "$MODE" = lock ]; then
  uv run --no-sync --extra megatron python -u "$S/sg_lora_olmoe_gpu.py" --task lock
  exit $?
fi

if [ "$MODE" = stage1 ]; then
  LOCKF=$OUT/stage0/LOCK
  if [ ! -f "$LOCKF" ]; then echo "stage0 recipe not locked ($LOCKF missing); refusing" >&2; exit 1; fi
  MODEL=$(uv run --no-sync --extra megatron python -c "import json;print(json.load(open('$LOCKF'))['model'])")
  FMT=$(uv run --no-sync --extra megatron python -c "import json;print(json.load(open('$LOCKF'))['prompt_format'])")
  ALLOWED=${ALLOWED_GPUS:-3,4,5,6,7}
  SEEDS=(42 7 13)
  ST1=$OUT/stage1; mkdir -p "$ST1" "$GATES"
  declare -A BUSY=()
  idle() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }
  pick_gpu() {
    while true; do
      for g in ${ALLOWED//,/ }; do
        if [ -z "${BUSY[$g]:-}" ] || ! kill -0 "${BUSY[$g]}" 2>/dev/null; then
          if idle "$g"; then sleep 60; if idle "$g"; then echo "$g"; return; fi; fi
        fi
      done
      sleep 30
    done
  }
  log "model=$MODEL format=$FMT gpus=$ALLOWED"
  # 1. frozen-model profile (Fisher gates at the locked tau/lambda, the published activation rule, random). Synchronous.
  if [ ! -f "$GATES/profile_summary.json" ]; then
    g=$(pick_gpu)
    log "profiling on gpu $g"
    CUDA_VISIBLE_DEVICES=$g uv run --no-sync --extra megatron python -u "$S/sg_lora_gpu_profile.py" \
      --model "$MODEL" --devices cuda:0 --rank 8 --tau 100 --strength 0.01 --out "$GATES" > "$ST1/profile.log" 2>&1 \
      || { log "profile FAILED"; exit 1; }
  fi
  # 2. arms: base once; full per seed first (post-hoc arms wait on it); then other preventive arms; then post-hoc.
  ARMS=("base 0")
  for s in "${SEEDS[@]}"; do ARMS+=("full $s"); done
  for a in sg_hard sg_hard_t1000 sg_soft activation random lr_quarter lr_half rank1 rank2 rank4; do
    for s in "${SEEDS[@]}"; do ARMS+=("$a $s"); done; done
  for a in post_repair_hard post_base_hard post_activation post_random post_shrink_0.25 post_shrink_0.5 post_shrink_0.75; do
    for s in "${SEEDS[@]}"; do ARMS+=("$a $s"); done; done
  log "${#ARMS[@]} jobs"
  for spec in "${ARMS[@]}"; do
    read -r arm seed <<< "$spec"
    if [ -f "$ST1/${arm}_s${seed}.json" ]; then continue; fi
    g=$(pick_gpu)
    ( CUDA_VISIBLE_DEVICES=$g uv run --no-sync --extra megatron python -u "$S/sg_lora_olmoe_gpu.py" --task stage1 \
        --model "$MODEL" --prompt_format "$FMT" --arm "$arm" --seed "$seed" --gates_dir "$GATES" \
        > "$ST1/${arm}_s${seed}.log" 2>&1
      log "${arm}_s${seed} rc=$? (gpu $g)" ) &
    BUSY[$g]=$!
    log "launched ${arm}_s${seed} on gpu $g"
  done
  wait
  log "ALL DONE"
  exit 0
fi

echo "usage: $0 stage0|stage0b|lock|stage1" >&2
exit 1
