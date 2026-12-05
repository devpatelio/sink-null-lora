#!/bin/bash
# Pre-registered Exp 1, 2 & Addendum A (docs/superpowers/specs/2026-12-04-sg-lora-gpu.md):
# Full-scale GPU SG-LoRA profiling, post-hoc MMLU/DAPO/KL repair (incl. learned_soft, tau=1000,
# and post-hoc uniform shrink family 0.25/0.50/0.75), and optional online preventive SG-LoRA on Qwen3-30B-A3B.
# Run INSIDE the skyrl-lora container on a machine with 8 free H100-80GB GPUs. Runbook: docs/runbooks/qwen_sg_posthoc_nodeB.md
# Seed 7 failed its forgetting precondition (ungated 81.07 vs base 81.01 MMLU), so --seed7 is NOT used.
#
# Usage:
#   bash scripts/launch_sg_lora_qwen.sh [--online] [--seed7]
set -euo pipefail
source /home/dev_patel/lora_research/env.sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN

RUN_ONLINE=0
RUN_SEED7=0
for arg in "$@"; do
  case "$arg" in
    --online) RUN_ONLINE=1 ;;
    --seed7)  RUN_SEED7=1 ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

R=$LORA_ROOT/runs
S=/home/dev_patel/lora_research/scripts
GATES=/home/dev_patel/lora_research/results/gates/sg_qwen_gpu
OUT=/home/dev_patel/lora_research/results/downstream
DIAG=/home/dev_patel/lora_research/results/offline_diag
log() { echo "[$(date '+%F %T')] sg_qwen: $*" | tee -a "$R/scheduler.log"; }

lmeval_one() { # gpu run tag gate_npz
  local g=$1 run=$2 tag=$3 gate=$4
  (
    export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
      TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
    CUDA_VISIBLE_DEVICES=$g /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u "$S/lmeval_gated.py" \
      --run "$run" --step 30 ${gate:+--gate "$gate"} --tasks mmlu --num_fewshot mmlu=5 --log_samples \
      --batch_size 4 --devices cuda:0 --out "$OUT/${tag}.json" > "$OUT/${tag}.log" 2>&1
    log "mmlu $tag rc=$?"
  )
}

log "stage 1: GPU 128x256 WikiText profiling (base + learned + shrink + controls)"
cd /home/dev_patel/lora_research/SkyRL
CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync --extra megatron python -u "$S/sg_lora_gpu_profile.py" \
  --model Qwen/Qwen3-30B-A3B-Base --devices cuda:0,cuda:1 --rank 48 \
  --adapter_run e3_shared_r768_a256_s42 --adapter_step 30 --out "$GATES" \
  > "$DIAG/sg_qwen_profile.log" 2>&1
log "stage 1 finished"

log "stage 2a: full MMLU 5-shot post-hoc repair on s42 — wave 1 (8 GPUs: SG-LoRA + random)"
lmeval_one 0 e3_shared_r768_a256_s42 r768a256_sgbasehard_s42         "$GATES/base_hard.npz"          &
lmeval_one 1 e3_shared_r768_a256_s42 r768a256_sgbasehardt1000_s42    "$GATES/base_hard_t1000.npz"    &
lmeval_one 2 e3_shared_r768_a256_s42 r768a256_sgbasesoft_s42         "$GATES/base_soft.npz"          &
lmeval_one 3 e3_shared_r768_a256_s42 r768a256_sglearnedhard_s42      "$GATES/learned_hard.npz"       &
lmeval_one 4 e3_shared_r768_a256_s42 r768a256_sglearnedhardt1000_s42 "$GATES/learned_hard_t1000.npz" &
lmeval_one 5 e3_shared_r768_a256_s42 r768a256_sglearnedsoft_s42      "$GATES/learned_soft.npz"       &
lmeval_one 6 e3_shared_r768_a256_s42 r768a256_sgrand_s42             "$GATES/random.npz"             &
lmeval_one 7 e3_shared_r768_a256_s42 r768a256_sgunifsoft_s42         "$GATES/uniform_soft.npz"       &
wait
log "stage 2a wave 1 finished"

log "stage 2b: full MMLU 5-shot post-hoc shrink family (0.25/0.50/0.75) on s42 (3 GPUs)"
lmeval_one 0 e3_shared_r768_a256_s42 r768a256_shrink025_s42 "$GATES/shrink_025.npz" &
lmeval_one 1 e3_shared_r768_a256_s42 r768a256_shrink050_s42 "$GATES/shrink_050.npz" &
lmeval_one 2 e3_shared_r768_a256_s42 r768a256_shrink075_s42 "$GATES/shrink_075.npz" &
# Cross-node control (2026-12-04): re-score unmasked and SE3 on this machine, so every s42 comparison is
# also available within one machine. "" = no gate. Compare to results/downstream/r768a256_s42.json / r768a256se3post_s42.json.
lmeval_one 3 e3_shared_r768_a256_s42 r768a256_s42_nodeB        ""                                                       &
lmeval_one 4 e3_shared_r768_a256_s42 r768a256se3post_s42_nodeB "/home/dev_patel/lora_research/results/gates/superexperts3.npz" &
if [ "$RUN_SEED7" -eq 1 ]; then
  log "stage 2b (parallel): full MMLU 5-shot post-hoc repair + shrink on s7 (GPUs 3-7)"
  lmeval_one 3 e3_shared_r768_a256_s7 r768a256_sgbasehardt1000_s7 "$GATES/base_hard_t1000.npz" &
  lmeval_one 4 e3_shared_r768_a256_s7 r768a256_sgbasesoft_s7      "$GATES/base_soft.npz"       &
  lmeval_one 5 e3_shared_r768_a256_s7 r768a256_shrink025_s7       "$GATES/shrink_025.npz"      &
  lmeval_one 6 e3_shared_r768_a256_s7 r768a256_shrink050_s7       "$GATES/shrink_050.npz"      &
  lmeval_one 7 e3_shared_r768_a256_s7 r768a256_shrink075_s7       "$GATES/shrink_075.npz"      &
fi
wait
log "stage 2 MMLU finished"

log "stage 3: DAPO mean@8 eval-only (GPUs 0-5, 3 concurrent 2-GPU slots) + held-out KL (GPUs 6-7)"
(
  ALLOWED_GPUS=0,1,2,3,4,5 FIRST_SLOT=0 STAGGER_S=30 uv run --no-sync --extra megatron python -u "$S/scheduler_pinned.py" \
    "$S/experiments_sg_qwen_evalonly.json" >> "$R/scheduler_sg_evalonly.stdout" 2>&1
  log "stage 3 DAPO eval-only finished"
) &
(
  for gname in base_hard base_hard_t1000 base_soft learned_hard learned_hard_t1000 learned_soft random uniform_soft shrink_025 shrink_050 shrink_075; do
    CUDA_VISIBLE_DEVICES=6,7 uv run --no-sync --extra megatron python -u "$S/offline_lora_diag.py" kl \
      --adapters e3_shared_r768_a256_s42:30 --gate "$GATES/${gname}.npz" \
      --tag "sg_r768s42_${gname}" --devices cuda:0,cuda:1 \
      > "$DIAG/kl_sg_r768s42_${gname}.log" 2>&1
  done
  log "stage 3 KL finished"
) &
wait

if [ "$RUN_ONLINE" -eq 1 ]; then
  log "stage 4: online preventive SG-LoRA (gate_sgbasehard_r768_a256_s42) on GPUs 0-3"
  ALLOWED_GPUS=0,1,2,3 FIRST_SLOT=0 STAGGER_S=30 uv run --no-sync --extra megatron python -u "$S/scheduler_pinned.py" \
    "$S/experiments_sg_qwen_online.json" >> "$R/scheduler_sg_online.stdout" 2>&1
  if [ -f "$R/gate_sgbasehard_r768_a256_s42/DONE" ]; then
    lmeval_one 0 gate_sgbasehard_r768_a256_s42 r768a256_sgbasehard_online_s42 "$GATES/base_hard.npz" &
    (
      CUDA_VISIBLE_DEVICES=1,2 uv run --no-sync --extra megatron python -u "$S/offline_lora_diag.py" kl \
        --adapters gate_sgbasehard_r768_a256_s42:30 --gate "$GATES/base_hard.npz" \
        --tag sg_r768s42_online_base_hard --devices cuda:0,cuda:1 \
        > "$DIAG/kl_sg_r768s42_online_base_hard.log" 2>&1
    ) &
    wait
    log "stage 4 online SG-LoRA + eval finished"
  else
    log "stage 4 online SG-LoRA missing DONE marker"
  fi
fi

log "ALL DONE"
