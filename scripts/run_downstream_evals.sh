#!/bin/bash
# Downstream capability retention (exploratory): MMLU 5-shot, ARC-C 25-shot, HellaSwag 0-shot with per-doc logging,
# for base + every step-30 checkpoint (gated ones with their gate). Starts after the nonoracle queue, its KL chain and the
# super-expert ablation. Smoke test first on one GPU; 8 single-GPU lanes if it fits, else 4 two-GPU lanes.
source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1; R=$LORA_ROOT/runs
export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
unset HF_TOKEN
G=/home/dev_patel/lora_research/results/gates; OUT=/home/dev_patel/lora_research/results/downstream
PY="/mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u /home/dev_patel/lora_research/scripts/lmeval_gated.py"
TASKS="--tasks mmlu,arc_challenge,hellaswag --num_fewshot mmlu=5,arc_challenge=25,hellaswag=0 --log_samples"
log() { echo "[$(date '+%F %T')] downstream: $*" >> $R/scheduler.log; }
cd /home/dev_patel/lora_research; mkdir -p $OUT
log "queued behind superexpert_ablation"
until grep -q "superexpert_ablation: done" $R/scheduler.log; do sleep 60; done
# name|args  (gated runs evaluated WITH their training gate)
MODELS=(
 "base|--base"
 "u90_s42|--run e4_shared_r48_a90_s42 --step 30"
 "costx2_s42|--run gate_costx2_r48_a90_s42 --step 30 --gate $G/posthoc_costx2_e4shared_s42_s30.npz"
 "p_s42|--run e2_perexp_r48n_a32_s42 --step 30"
 "s5a125_s42|--run gate_s5x2_r48_a125_s42 --step 30 --gate $G/nonoracle_s5_wikix2.npz"
 "u90_s7|--run e4_shared_r48_a90_s7 --step 30"
 "costx2_s7|--run gate_costx2_r48_a90_s7 --step 30 --gate $G/posthoc_costx2_e4shared_s42_s30.npz"
 "p_s7|--run e2_perexp_r48n_a32_s7 --step 30"
 "s5a125_s7|--run gate_s5x2_r48_a125_s7 --step 30 --gate $G/nonoracle_s5_wikix2.npz"
 "randa125_s42|--run gate_randx2_r48_a125_s42 --step 30 --gate $G/nonoracle_rand_wikix2.npz"
 "randa125_s7|--run gate_randx2_r48_a125_s7 --step 30 --gate $G/nonoracle_rand_wikix2.npz"
 "s5a90_s42|--run gate_s5x2_r48_a90_s42 --step 30 --gate $G/nonoracle_s5_wikix2.npz"
 "s5a90_s7|--run gate_s5x2_r48_a90_s7 --step 30 --gate $G/nonoracle_s5_wikix2.npz"
)
log "smoke (1 GPU, mmlu limit 8, batch 4)"
CUDA_VISIBLE_DEVICES=0 $PY --base --tasks mmlu --num_fewshot mmlu=5 --limit 8 --batch_size 4 --devices cuda:0 --out $OUT/_smoke.json > $OUT/_smoke.log 2>&1
if [ $? = 0 ]; then LANES=(0 1 2 3 4 5 6 7); BS=4; log "smoke ok: 8 single-GPU lanes"
else
  log "smoke 1-GPU failed (see _smoke.log); trying 2-GPU"
  CUDA_VISIBLE_DEVICES=0,1 $PY --base --tasks mmlu --num_fewshot mmlu=5 --limit 8 --batch_size 8 --devices cuda:0,cuda:1 --out $OUT/_smoke.json > $OUT/_smoke2.log 2>&1 \
    || { log "smoke 2-GPU FAILED; aborting (see _smoke2.log)"; exit 1; }
  LANES=(0,1 2,3 4,5 6,7); BS=8; log "smoke ok: 4 two-GPU lanes"
fi
lane() { local gpus=$1; shift
  local devs=$(echo $gpus | awk -F, '{for(i=1;i<=NF;i++) printf "%scuda:%d", (i>1?",":""), i-1}')
  for i in "$@"; do IFS='|' read name args <<< "${MODELS[$i]}"
    CUDA_VISIBLE_DEVICES=$gpus $PY $args $TASKS --batch_size $BS --devices $devs --out $OUT/$name.json > $OUT/$name.log 2>&1
    log "$name rc=$?"; done; }
n=${#LANES[@]}
for k in $(seq 0 $((n-1))); do idx=(); for i in $(seq $k $n $((${#MODELS[@]}-1))); do idx+=($i); done; lane ${LANES[$k]} "${idx[@]}" & done
wait
log done
