#!/bin/bash
# DeepSeek-V2-Lite GRPO pipeline launcher. Run INSIDE skyrl-lora.
# Usage:
#   bash scripts/launch_dsv2_grpo.sh stage0
#   ALPHA=256 LR=1e-4 STEPS=40 bash scripts/launch_dsv2_grpo.sh stage1
set -uo pipefail
MODE=${1:-}
source /home/dev_patel/lora_research/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=$UV_PROJECT_ENVIRONMENT/bin/python
SCRIPT=/home/dev_patel/lora_research/scripts/dsv2_grpo.py
OUT=/home/dev_patel/lora_research/results/dsv2_grpo
LOG=$OUT/launcher.log
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] dsv2-$MODE: $*" | tee -a "$LOG"; }

ALLOWED=${ALLOWED_GPUS:-0,3,4,5,6,7}
declare -A BUSY=()

idle() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }
pick_gpu() {
  while true; do
    local pool="0"
    if ! pgrep -f "launch_sg_lora_olmoe_gpu.sh" >/dev/null 2>&1; then
      pool="$ALLOWED"
    fi
    for g in ${pool//,/ }; do
      if [ -z "${BUSY[$g]:-}" ] || ! kill -0 "${BUSY[$g]}" 2>/dev/null; then
        if idle "$g"; then
          sleep 30
          if idle "$g"; then echo "$g"; return; fi
        fi
      fi
    done
    sleep 30
  done
}

launch_job() {
  local name="$1"; shift
  local out_json="$1"; shift
  if [ -f "$out_json" ]; then
    log "$name already done ($out_json)"
    return
  fi
  if pgrep -f "run_name $name " >/dev/null 2>&1 || pgrep -f "run_name $name$" >/dev/null 2>&1; then
    log "$name already running"
    return
  fi
  mkdir -p "$OUT/$name"
  local g
  g=$(pick_gpu)
  ( CUDA_VISIBLE_DEVICES=$g "$PY" -u "$SCRIPT" "$@" > "$OUT/$name/train.log" 2>&1
    log "$name rc=$? (gpu $g)" ) &
  BUSY[$g]=$!
  log "launched $name on gpu $g"
  sleep 15  # allow VRAM allocation before next GPU poll
}

if [ "$MODE" = stage0 ]; then
  # Gate-blind ungated step-size screen (seed 42): alpha in {256, 512, 128}
  for a in 256 512 128; do
    launch_job "stage0_a${a}" "$OUT/stage0_a${a}/result.json" \
      --mode train --run_name "stage0_a${a}" --seed 42 --layout shared --rank 256 --alpha "$a" \
      --gate ungated --lr 1e-4 --steps 40 --eval_steps 20 --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode screen
  done
  wait
  log "stage0 ALL DONE"
  exit 0
fi

if [ "$MODE" = stage1 ]; then
  ALPHA=${ALPHA:?Set ALPHA (locked from stage0)}
  LR=${LR:-1e-4}
  STEPS=${STEPS:-40}
  HALF_A=$(python3 -c "print($ALPHA / 2.0)")
  QUARTER_A=$(python3 -c "print($ALPHA / 4.0)")
  HALF_LR=$(python3 -c "print($LR / 2.0)")
  QUARTER_LR=$(python3 -c "print($LR / 4.0)")
  PE_ALPHA=$(python3 -c "print($ALPHA / 8.0)")
  SEEDS=(42 7 13)

  # 1. Core 3-seed: ungated, Dual-Side Sink-Null reparam, fc2-only ablation, online_L3E54, online_L3E0
  for s in "${SEEDS[@]}"; do
    launch_job "s1_ungated_s${s}" "$OUT/s1_ungated_s${s}/result.json" \
      --mode train --run_name "s1_ungated_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$ALPHA" \
      --gate ungated --reparam none --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_sinknull_dual_s${s}" "$OUT/s1_sinknull_dual_s${s}/result.json" \
      --mode train --run_name "s1_sinknull_dual_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$ALPHA" \
      --gate ungated --reparam sinknull_dual --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_sinknull_fc2_s${s}" "$OUT/s1_sinknull_fc2_s${s}/result.json" \
      --mode train --run_name "s1_sinknull_fc2_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$ALPHA" \
      --gate ungated --reparam sinknull_fc2 --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_online_L3E54_s${s}" "$OUT/s1_online_L3E54_s${s}/result.json" \
      --mode train --run_name "s1_online_L3E54_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$ALPHA" \
      --gate L3E54 --reparam none --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_online_L3E0_s${s}" "$OUT/s1_online_L3E0_s${s}/result.json" \
      --mode train --run_name "s1_online_L3E0_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$ALPHA" \
      --gate L3E0 --reparam none --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done

  # 2. Smaller-step family (alpha/2, alpha/4, lr/2, lr/4) + parameter- & alpha/sqrt(r)-matched per-expert r=4
  for s in "${SEEDS[@]}"; do
    launch_job "s1_shrink_half_s${s}" "$OUT/s1_shrink_half_s${s}/result.json" \
      --mode train --run_name "s1_shrink_half_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$HALF_A" \
      --gate ungated --reparam none --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_shrink_quarter_s${s}" "$OUT/s1_shrink_quarter_s${s}/result.json" \
      --mode train --run_name "s1_shrink_quarter_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$QUARTER_A" \
      --gate ungated --reparam none --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_lr_half_s${s}" "$OUT/s1_lr_half_s${s}/result.json" \
      --mode train --run_name "s1_lr_half_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$ALPHA" \
      --gate ungated --reparam none --lr "$HALF_LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_lr_quarter_s${s}" "$OUT/s1_lr_quarter_s${s}/result.json" \
      --mode train --run_name "s1_lr_quarter_s${s}" --seed "$s" --layout shared --rank 256 --alpha "$ALPHA" \
      --gate ungated --reparam none --lr "$QUARTER_LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done
  for s in "${SEEDS[@]}"; do
    launch_job "s1_per_expert_s${s}" "$OUT/s1_per_expert_s${s}/result.json" \
      --mode train --run_name "s1_per_expert_s${s}" --seed "$s" --layout per_expert --rank 4 --alpha "$PE_ALPHA" \
      --gate ungated --reparam none --lr "$LR" --steps "$STEPS" --eval_steps "" --batch_prompts 12 --group_size 8 \
      --micro_bs 4 --mmlu_mode full
  done

  wait
  # 3. Same-seed post-hoc ablations on all 3 ungated adapters (mask L3E54, pos0, posgt0, Sink-Null k=1, rand1, L3E0, shrink 0.5/0.75)
  for s in "${SEEDS[@]}"; do
    launch_job "s1_posthoc_s${s}" "$OUT/s1_ungated_s${s}/posthoc.json" \
      --mode posthoc --adapter "$OUT/s1_ungated_s${s}/final.adapter.pt" \
      --out "$OUT/s1_ungated_s${s}/posthoc.json" --mmlu_mode full
  done

  # 4. Longer GRPO horizon (2x steps, seed 42): ungated vs online_sinknull_dual vs online_L3E54
  LONG_STEPS=$((STEPS * 2))
  launch_job "s1_long_ungated_s42" "$OUT/s1_long_ungated_s42/result.json" \
    --mode train --run_name "s1_long_ungated_s42" --seed 42 --layout shared --rank 256 --alpha "$ALPHA" \
    --gate ungated --reparam none --lr "$LR" --steps "$LONG_STEPS" --eval_steps "$STEPS" --batch_prompts 12 --group_size 8 \
    --micro_bs 4 --mmlu_mode full
  launch_job "s1_long_sinknull_dual_s42" "$OUT/s1_long_sinknull_dual_s42/result.json" \
    --mode train --run_name "s1_long_sinknull_dual_s42" --seed 42 --layout shared --rank 256 --alpha "$ALPHA" \
    --gate ungated --reparam sinknull_dual --lr "$LR" --steps "$LONG_STEPS" --eval_steps "$STEPS" --batch_prompts 12 --group_size 8 \
    --micro_bs 4 --mmlu_mode full
  launch_job "s1_long_online_L3E54_s42" "$OUT/s1_long_online_L3E54_s42/result.json" \
    --mode train --run_name "s1_long_online_L3E54_s42" --seed 42 --layout shared --rank 256 --alpha "$ALPHA" \
    --gate L3E54 --reparam none --lr "$LR" --steps "$LONG_STEPS" --eval_steps "$STEPS" --batch_prompts 12 --group_size 8 \
    --micro_bs 4 --mmlu_mode full

  wait
  log "stage1 ALL DONE"
  exit 0
fi

if [ "$MODE" = stage1lean ]; then
  # Overnight 2026-12-04 (lora-research-b9; user: "just run these things"): priority-ordered stage 1 at the regime that
  # already forgets (stage0_a512: GSM8K +16.2, MMLU-screen -0.99). Not the stage-0 lock rule (-1.5): logged as a deviation.
  # Seed-major so that complete (ungated, Sink-Null, L3E54) seed triples land first. Same arm names as stage1.
  ALPHA=${ALPHA:-512}; LR=${LR:-1e-4}; STEPS=${STEPS:-40}; P=${PREFIX:-s1c}
  # s1c (11:30 UTC): the first s1_ s42 runs showed late GRPO collapse (reward -> 0 by step 35) in 2/3 arms, so step-40-only
  # numbers confound collapse with forgetting. Checkpoint evals (GSM8K + MMLU-screen + adapter) at 10/20/30 allow
  # pre-collapse comparisons; collapse incidence per arm is itself reported.
  ALLOWED=${ALLOWED_GPUS:-0,5,6}
  while pgrep -f "launch_sg_lora_olmoe_gpu.sh" >/dev/null; do sleep 60; done
  pick_gpu() {
    while true; do
      for g in ${ALLOWED//,/ }; do
        if [ -z "${BUSY[$g]:-}" ] || ! kill -0 "${BUSY[$g]}" 2>/dev/null; then
          if idle "$g"; then sleep 30; if idle "$g"; then echo "$g"; return; fi; fi
        fi
      done
      sleep 30
    done
  }
  HALF_A=$(awk "BEGIN{print $ALPHA/2}"); HALF_LR=$(awk "BEGIN{print $LR/2}")
  log "start: alpha=$ALPHA lr=$LR steps=$STEPS prefix=$P gpus=$ALLOWED"
  common=(--layout shared --rank 256 --steps "$STEPS" --eval_steps "${EVAL_STEPS:-10,20,30}" --batch_prompts 12 --group_size 8 --micro_bs 4 --mmlu_mode full)
  arm() { # name seed alpha lr gate reparam
    launch_job "${P}_$1_s$2" "$OUT/${P}_$1_s$2/result.json" --mode train --run_name "${P}_$1_s$2" --seed "$2" \
      --alpha "$3" --lr "$4" --gate "$5" --reparam "$6" "${common[@]}"
  }
  for s in 42 7 13; do
    arm ungated "$s" "$ALPHA" "$LR" ungated none
    arm sinknull_fc2 "$s" "$ALPHA" "$LR" ungated sinknull_fc2
    arm sinknull_fc2_rand "$s" "$ALPHA" "$LR" ungated sinknull_fc2_rand
    arm online_L3E54 "$s" "$ALPHA" "$LR" L3E54 none
  done
  for s in 42 7 13; do arm sinknull_dual "$s" "$ALPHA" "$LR" ungated sinknull_dual; done
  for s in 42 7 13; do
    arm shrink_half "$s" "$HALF_A" "$LR" ungated none
    arm lr_half "$s" "$ALPHA" "$HALF_LR" ungated none
  done
  arm sinknull_dual_rand 42 "$ALPHA" "$LR" ungated sinknull_dual_rand
  arm online_L3E0 42 "$ALPHA" "$LR" L3E0 none
  wait
  for s in 42 7 13; do
    [ -f "$OUT/${P}_ungated_s$s/final.adapter.pt" ] && launch_job "${P}_posthoc_s$s" "$OUT/${P}_ungated_s$s/posthoc.json" \
      --mode posthoc --adapter "$OUT/${P}_ungated_s$s/final.adapter.pt" --out "$OUT/${P}_ungated_s$s/posthoc.json" --mmlu_mode full
  done
  wait
  log "stage1lean ALL DONE"
  exit 0
fi

echo "usage: $0 stage0|stage1|stage1lean" >&2
exit 1
