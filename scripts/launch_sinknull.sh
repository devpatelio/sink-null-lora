#!/bin/bash
# Pre-registered Sink-Null test (spec: sensitivity-probe.md, "Sink-Null projection"). Runs inside skyrl-lora.
# Needs results/gates/sinknull/{sinknull,random}_k{1,4,16}.npz from sink_subspace.py. GPUs 0,1,2.
#  1. k screen: wiki KL for k in 1,4,16 on GPUs 1,2 (sequential); pick k by the pre-registered rule -> chosen_k.json
#  2. GPU 0: MMLU SN_k s42.  GPUs 1,2: DAPO eval-only SN_k on s7 then s42, then MMLU RAND_k (GPU 1), then KL RAND_k (1,2).
PY=/mnt/work/dev_patel/lora_research/venv/lmeval/bin/python
source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN
R=$LORA_ROOT/runs; O=/home/dev_patel/lora_research/results/offline_diag; S=/home/dev_patel/lora_research/scripts
OUT=/home/dev_patel/lora_research/results/downstream; GD=/home/dev_patel/lora_research/results/gates/sinknull
RUN=e3_shared_r768_a256_s42
log() { echo "[$(date '+%F %T')] sinknull: $*" >> $R/scheduler.log; }
kl() { # gates-file tag gpus
  ( cd /home/dev_patel/lora_research/SkyRL && CUDA_VISIBLE_DEVICES=$3 uv run --no-sync --extra megatron python -u \
      $S/offline_lora_diag.py kl --adapters $RUN:30 --gate $1 --tag $2 --devices cuda:0,cuda:1 > $O/kl_$2.log 2>&1
    log "kl $2 rc=$?" ); }
mmlu() { # gpu name gate
  ( export HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
      TMPDIR=/mnt/work/dev_patel/lora_research/tmp LD_LIBRARY_PATH=/usr/local/cuda-compat
    CUDA_VISIBLE_DEVICES=$1 /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u $S/lmeval_gated.py --run $RUN --step 30 \
      --gate $3 --tasks mmlu --num_fewshot mmlu=5 --log_samples --batch_size 4 --devices cuda:0 \
      --out $OUT/$2.json > $OUT/$2.log 2>&1; log "mmlu $2 rc=$?" ); }

if [ ! -f $GD/chosen_k.json ]; then
  log "screen start"
  for k in 1 4 16; do kl $GD/sinknull_k$k.npz sinknull_k${k}_s42 1,2; done
  $PY - <<PY || { log "screen selection failed"; exit 1; }
import json, re
def wiki(k):
    for l in open("$O/kl_sinknull_k%d_s42.log" % k):
        if l.startswith("[kl]") and "wikitext103_test:" in l:
            return float(re.search(r"kl_ab=([0-9.]+)", l).group(1))
kls = {k: wiki(k) for k in (1, 4, 16)}
thr = 0.0947 - 0.8 * (0.0947 - 0.0280)
ok = [k for k in (1, 4, 16) if kls[k] is not None and kls[k] <= thr]
chosen = min(ok) if ok else min(kls, key=lambda k: kls[k])
json.dump({"wiki_kl": kls, "threshold": thr, "passed": ok, "chosen_k": chosen, "screen_pass": bool(ok)},
          open("$GD/chosen_k.json", "w"), indent=1)
PY
  log "screen done: $(cat $GD/chosen_k.json | tr -d '\n ')"
fi
K=$($PY -c "import json;print(json.load(open('$GD/chosen_k.json'))['chosen_k'])")
log "eval start k=$K"
$PY - <<PY
import json
base = json.load(open("$S/experiments_r768_s7_evalonly.json"))["phases"][0]["jobs"][1]
jobs = []
for seed in (7, 42):
    j = dict(base); j["env"] = dict(base["env"])
    j["name"] = f"evalonly_sn{$K}_r768a256s{seed}s30"; j["seed"] = seed
    j["extra"] = f"trainer.resume_path=/mnt/work/dev_patel/lora_research/runs/e3_shared_r768_a256_s{seed}/ckpt/global_step_30"
    j["env"]["SKYRL_MOE_LORA_GATE"] = "$GD/sinknull_k$K.npz"
    jobs.append(j)
json.dump({"_comment": "Sink-Null DAPO eval-only (pre-registered)", "phases": [{"name": "sinknull_evalonly", "jobs": jobs}]},
          open("$S/experiments_sinknull_evalonly.json", "w"), indent=1)
PY
mmlu 0 r768a256sn${K}_s42 $GD/sinknull_k$K.npz &
( cd /home/dev_patel/lora_research/SkyRL && ALLOWED_GPUS=1,2 FIRST_SLOT=6 STAGGER_S=30 uv run --no-sync --extra megatron python -u \
    $S/scheduler_pinned.py $S/experiments_sinknull_evalonly.json >> $R/scheduler_sinknull.stdout 2>&1; log "evalonly finished"
  mmlu 1 r768a256rand${K}_s42 $GD/random_k$K.npz
  kl $GD/random_k$K.npz random_k${K}_s42 1,2 ) &
wait; log done
