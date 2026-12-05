# Runbook: Qwen3-30B-A3B post-hoc SG-LoRA + shrink curve (node B)

**Written:** 2026-12-04, about 06:00 UTC.
**Who it's for:** a person, or an agent session, on a fresh 8×H100 machine ("node B") with no prior context.
**What it does:** evaluates gates applied *after training* to one trained Qwen adapter. There is no training, only profiling and evaluation.
**Expected wall time:** about 1 h to copy files, then 5–6 h of GPU work.

---

## 0. What this experiment is (read once)

- **The adapter.** It's an existing LoRA on Qwen3-30B-A3B-Base:
  - experts only, shared across experts;
  - rank 768, α = 256;
  - trained with GRPO on DAPO math for 30 steps, seed 42;
  - run name `e3_shared_r768_a256_s42`.
- **The finding being tested.** This adapter loses about 0.9 points of MMLU (base 81.01 → 80.15). Zeroing its update on 3 "super experts" (L1E68, L2E92, L3E82, called **SE3**) brings MMLU back. But SE3 also costs some DAPO accuracy.
- **The question.** Does gating the experts chosen by a frozen-model sensitivity probe (**SG-LoRA**), or by SE3, keep more MMLU than **uniformly shrinking the whole adapter** (×0.25, ×0.5, ×0.75), *at the same DAPO accuracy*?
  - The shrink arms trace out a task-vs-retention curve.
  - SG and SE3 are compared against that curve.
- **Pre-registration.** `docs/superpowers/specs/2026-12-04-sg-lora-gpu.md` (Experiment 1 and Addendum A). The thresholds are **locked**: τ = 100 (primary), τ = 1000 (secondary), λ = 0.01.
- **Seed 7 is not run.** Seed 7 failed its pre-registered forgetting precondition: its ungated adapter scored 81.07 on MMLU vs base 81.01. **Do not pass `--seed7`.**

## Rules (binding; especially for an agent)

1. **Do not change anything that decides a result:**
   - τ, λ, the gate files, the shrink values, the eval settings (MMLU 5-shot, DAPO mean@8 on the held-out 500, step 30);
   - the list of arms.
   
   If something fails, rerun it unchanged. Do not "fix" it by changing a setting. Write down what happened (section 7).
2. **Do not analyze or draw conclusions here.** Copy the results back (section 6). Analysis happens on node A.
3. **Never run `ray stop`.** Never `pkill -f` with a pattern that also appears in your own command line (it kills your own shell).
4. **Never copy, print or write any token or key file.** That includes `hf/token` and `.wandb_key`. Everything runs offline (`HF_HUB_OFFLINE=1`, `WANDB_MODE=offline`).
5. Only touch node B's GPUs. Node A is still running other jobs.

---

## 1. Check node B

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
df -h /            # need ~130 GB free on whatever disk you use below
docker --version   # docker + NVIDIA container toolkit required (docker run --gpus all must work)
```

- You need **8 GPUs with 80 GB each, all with <2 GB used**.
- If there are fewer than 8 GPUs, stop and report back. The launcher hard-codes GPUs 0–7.
- Write down `driver_version`. It decides one mount in section 3.

## 2. Copy everything from node A

**Node A:** `10.148.0.7` (`instance-20260127-6.c.nv-berkeleyscal-20260108223834.internal`), user `dev_patel`.

**Where files go on node B.** Inside the container, all paths must be the same as on node A. On the node B *host*, pick any big disk and set:

```bash
export B=/path/on/big/disk/lora_nodeB          # choose this; ~110 GB will land here
mkdir -p $B/work $B/repo $B/skyrl_git $B/cuda_compat
A=dev_patel@10.148.0.7
W=/mnt/work/dev_patel/lora_research            # node A work dir
```

Copy only the listed paths, about 101 GB in total. **Do not copy `hf/token` or `.wandb_key`.**

```bash
RS="rsync -a --info=progress2"
# 1. code (repo without secrets), SkyRL worktree + its git dir
$RS --exclude .wandb_key --exclude 'results/sg_lora_gpu/' --exclude '__pycache__' \
    $A:/home/dev_patel/lora_research/ $B/repo/
$RS $A:/home/dev_patel/SkyRL/.git/ $B/skyrl_git/
# 2. python: the uv-managed interpreter + the two venvs (paths are absolute; they resolve inside the container)
$RS $A:$W/home/.local/share/uv/python/ $B/work/home/.local/share/uv/python/
$RS $A:$W/venv/skyrl-megatron/ $B/work/venv/skyrl-megatron/      # 21 GB
$RS $A:$W/venv/lmeval/         $B/work/venv/lmeval/              # 6 GB
$RS -l $A:$W/cuda13/ $B/work/cuda13/                             # symlinks into the venv
# 3. model + datasets (HF cache layout). NOT hf/token.
$RS $A:$W/hf/hub/models--Qwen--Qwen3-30B-A3B-Base $B/work/hf/hub/  # 57 GB
$RS $A:$W/hf/datasets/ $B/work/hf/datasets/
$RS $A:$W/hf/modules/  $B/work/hf/modules/
# 4. data: DAPO held-out + AIME eval parquet, off-domain KL tensors
$RS $A:$W/data/dapo/      $B/work/data/dapo/
$RS $A:$W/data/offdomain/ $B/work/data/offdomain/
# 5. the trained adapter: checkpoint (for DAPO eval) + adapter snapshot (for MMLU, KL, profiling)
R=runs/e3_shared_r768_a256_s42
mkdir -p $B/work/$R/ckpt $B/work/$R/exports/adapter_snapshots
$RS $A:$W/$R/ckpt/global_step_30 $B/work/$R/ckpt/                # 13 GB
$RS $A:$W/$R/ckpt/latest_ckpt_global_step.txt $B/work/$R/ckpt/
$RS $A:$W/$R/exports/adapter_snapshots/step_00030 $B/work/$R/exports/adapter_snapshots/   # 1.8 GB
# 6. CUDA forward-compat libs (only used if node B's driver is < 580; small, copy anyway)
$RS $A:/usr/local/cuda-13.0/compat/ $B/cuda_compat/
# 7. container image (484 MB)
ssh $A 'sudo docker save skyrl-lora:v1' | sudo docker load
```

**If node B can't ssh to node A,** do the reverse from node A: `rsync ... <local path> <nodeB>:$B/...`, with the same list. Or ask the user.

**Sanity check:**

```bash
ls $B/work/hf/hub/models--Qwen--Qwen3-30B-A3B-Base/snapshots/*/ | grep -c safetensors   # >0
ls $B/work/runs/e3_shared_r768_a256_s42/exports/adapter_snapshots/step_00030/            # rank_*.pt
ls $B/repo/results/gates/superexperts3.npz
test ! -e $B/work/hf/token && test ! -e $B/repo/.wandb_key && echo "no secrets copied"
```

## 3. Start the container

```bash
COMPAT=""
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
# Driver < 580 needs the CUDA 13 forward-compat libcuda (node A has driver 550). Driver >= 580: do NOT mount it.
[ "$DRV" -lt 580 ] && COMPAT="-v $B/cuda_compat:/usr/local/cuda-compat:ro"
sudo docker run -d --name skyrl-lora --gpus all --network host --ipc host --shm-size 64g \
  -v $B/work:/mnt/work/dev_patel/lora_research \
  -v $B/repo:/home/dev_patel/lora_research \
  -v $B/skyrl_git:/home/dev_patel/SkyRL/.git \
  $COMPAT skyrl-lora:v1 sleep infinity
```

From here on, every command runs through this wrapper:

```bash
X() { sudo docker exec -e WANDB_MODE=offline skyrl-lora bash -c \
  "source /home/dev_patel/lora_research/env.sh; export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline; unset HF_TOKEN; cd /home/dev_patel/lora_research/SkyRL; $1"; }
```

**Notes on the environment:**
- `env.sh` sets every cache path under `/mnt/work/...`.
- `python3` is **not** on the container PATH. Use `uv run --no-sync --extra megatron python` for SkyRL code, and `/mnt/work/dev_patel/lora_research/venv/lmeval/bin/python` for lm-eval.

**Smoke checks** (≈1 min):

```bash
X 'uv run --no-sync --extra megatron python -c "import torch,vllm;print(torch.cuda.device_count(), torch.__version__, vllm.__version__)"'
# expect: 8 2.14... 0.33...
X '/mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -c "import lm_eval,torch;print(lm_eval.__version__, torch.cuda.is_available())"'
X 'mkdir -p /mnt/work/dev_patel/lora_research/runs /home/dev_patel/lora_research/results/downstream /home/dev_patel/lora_research/results/offline_diag'
```

**If CUDA fails to initialise:**
- With driver ≥ 580, make sure you did *not* mount compat.
- With driver < 580, make sure you did.
- Stop and report anything else.

## 4. Profiler smoke test (about 10 min, 2 GPUs)

This runs the real profiler on 2+2 sequences into a scratch directory, including the learned-adapter path. It checks that the full run won't crash about 30 minutes in.

```bash
X 'CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/sg_lora_gpu_profile.py \
   --model Qwen/Qwen3-30B-A3B-Base --devices cuda:0,cuda:1 --rank 48 --n_per_half 2 \
   --adapter_run e3_shared_r768_a256_s42 --adapter_step 30 --out /mnt/work/dev_patel/lora_research/tmp/sg_qwen_smoke 2>&1 | tail -20'
```

**Pass:** the output directory contains `base_hard.npz`, `base_hard_t1000.npz`, `base_soft.npz`, `learned_hard.npz`, `shrink_025.npz`, `shrink_050.npz`, `shrink_075.npz`, `random.npz`, `uniform_soft.npz` and `profile_summary.json`.

**Do not read anything into the smoke gates.** They come from 4 sequences, and the scratch directory is never used again. Delete it:

```bash
X 'rm -rf /mnt/work/dev_patel/lora_research/tmp/sg_qwen_smoke'
```

## 5. Launch the full run (5–6 h, all 8 GPUs)

```bash
X 'nohup bash /home/dev_patel/lora_research/scripts/launch_sg_lora_qwen.sh > /mnt/work/dev_patel/lora_research/runs/sg_qwen_launcher.out 2>&1 &'
```

No flags. Specifically, **not** `--seed7` and **not** `--online`.

**What the launcher does, in order** (each stage waits for the one before):

| Stage | GPUs | What | Expected time | Outputs |
|---|---|---|---|---|
| 1 | 0,1 | Frozen-model Fisher profile (128 WikiText seqs) + learned-direction profile of the s42 adapter → all gate files | 30–90 min | `results/gates/sg_qwen_gpu/*.npz`, `profile_summary.json`; log `results/offline_diag/sg_qwen_profile.log` |
| 2a | 0–7 | MMLU 5-shot (14,042 items), one GPU per gate: base_hard, base_hard_t1000, base_soft, learned_hard, learned_hard_t1000, learned_soft, random, uniform_soft | ~75–100 min | `results/downstream/r768a256_<gate>_s42.json` (+ `.samples.jsonl`, `.log`) |
| 2b | 0–4 | MMLU: shrink 0.25 / 0.50 / 0.75, plus same-machine controls: unmasked (`r768a256_s42_nodeB`) and SE3 (`r768a256se3post_s42_nodeB`) | ~75–100 min | `results/downstream/r768a256_shrink0{25,50,75}_s42.json`, `*_nodeB.json` |
| 3 | 0–5 | DAPO held-out-500 mean@8, eval-only, 11 jobs in three 2-GPU slots (9 gates + unmasked/SE3 `_nodeB` controls) | ~60 min | `/mnt/work/.../runs/evalonly_*_r768a256s42s30*/` |
| 3 | 6,7 | Wiki/code KL for 11 gates (diagnostic only) | 1–2 h | `results/offline_diag/kl_sg_r768s42_*.json` |

**Monitoring.** Check progress with:

```bash
X 'tail -30 /mnt/work/dev_patel/lora_research/runs/scheduler.log; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader'
```

- Each finished MMLU job logs `sg_qwen: mmlu <tag> rc=0`.
- Each finished DAPO job logs `DONE evalonly_... rc=0`.
- The run is finished when the log shows **`sg_qwen: ALL DONE`**.

**If a job fails** (rc ≠ 0), read its log, then rerun that one job alone, unchanged, once the launcher has finished or moved past that GPU:
- **MMLU:**
  ```bash
  CUDA_VISIBLE_DEVICES=<g> /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -u scripts/lmeval_gated.py --run e3_shared_r768_a256_s42 --step 30 --gate <gate.npz> --tasks mmlu --num_fewshot mmlu=5 --log_samples --batch_size 4 --devices cuda:0 --out results/downstream/<tag>.json
  ```
  Use the same command as `lmeval_one` in the launcher, with HF_HOME and the other variables as set there.
- **DAPO:** put only the failed job into a copy of `scripts/experiments_sg_qwen_evalonly.json`. Run it with `ALLOWED_GPUS=0,1 FIRST_SLOT=0 uv run --no-sync --extra megatron python -u scripts/scheduler_pinned.py <that json>`.
- **Common transient causes:**
  - A port clash (`Address already in use`) when two jobs start together. Just rerun.
  - Stale zombie processes. Check with `ps -eo pid,stat,cmd | grep ' Z'`.
- **Out of memory on stage 1** (profile on 2 GPUs): stop and report it. Don't change the sequence count.

## 6. Copy results back to node A

Copy only new files, into the same paths on node A. Do not overwrite anything that already exists there; `--ignore-existing` guarantees that.

```bash
RB="rsync -a --ignore-existing"
$RB $B/repo/results/gates/sg_qwen_gpu/            $A:/home/dev_patel/lora_research/results/gates/sg_qwen_gpu/
$RB $B/repo/results/downstream/                    $A:/home/dev_patel/lora_research/results/downstream/
$RB $B/repo/results/offline_diag/                  $A:/home/dev_patel/lora_research/results/offline_diag/
for d in $B/work/runs/evalonly_*; do
  n=$(basename $d)
  $RB --exclude 'ckpt/' --exclude '*.pt' $d/ $A:$W/runs/$n/        # keeps exports/dumped_evals + logs, ~small
done
scp $B/work/runs/scheduler.log        $A:$W/runs/scheduler_nodeB.log
scp $B/work/runs/sg_qwen_launcher.out $A:$W/runs/sg_qwen_launcher_nodeB.out
```

**Check on node A:**
- `ls results/downstream/*shrink*_s42.json results/downstream/*_nodeB.json` shows 5 files.
- `ls $W/runs/ | grep -c 'evalonly_.*r768a256s42s30'` goes up by 11.

## 7. Report back

Send the user or node A a short note with:
- **When it ran:** start and end times, and node B's driver version.
- **Problems:** any job that failed or was rerun, with the reason, plus anything else that didn't go to plan.
- **Profile summary:** `cat results/gates/sg_qwen_gpu/profile_summary.json | head -60`. Gate sizes only, no evaluation.
- **Confirmation:** that no setting in section 0 or the launcher was changed.

That's all. The paired analysis (shrink curve vs SG/SE3, per-item bootstrap) happens on node A.
